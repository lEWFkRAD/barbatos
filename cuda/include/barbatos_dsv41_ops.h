// barbatos_dsv41_ops.h - DeepSeek-V4.1-Flash-1214 non-MoE Blackwell CUDA kernels.
//
// Self-contained CUDA module (no Basalt or Barbatos header dependency) porting the exact math of
// MIT Basalt 0.6 (src/models/deepseek41/kernels/* and src/kernels/cuda/mhc.cu) and generalising
// every kernel to flat multi-session continuous-batching batches:
//
//   n_rows tokens (1..256) belonging to arbitrary concurrent slots.
//   Per row:  slot_ids[row]  (int32 device array), positions[row] (int32 device array).
//   Per slot: slot_swa_ptrs[slot] (uint64 device array -> SWA-128 ring base)
//             slot_kv_ptrs[slot]  (uint64 device array -> FP8/FP16 compressed KV base)
//             slot_ik_ptrs[slot]  (uint64 device array -> FP8/FP16 index-key base)
//             slot_state_kv_ptrs[slot], slot_state_score_ptrs[slot] (compressor partial-group state)
//
// All pointer tables and index arrays are device pointers so one captured CUDA graph serves any
// lane set and any slot permutation. All activation pointers are fp32 device pointers.
//
// Contents:
//   1. 20-iteration Sinkhorn mHC (hc_mult = 4, hc_eps = 1e-6): mixes, collapse (pre), expand (post).
//   2. Engram GPU residual gating: IQ4_NL/F32 prefetched-row decode, BF16 projection helper, and
//      the exact engram_apply gate + residual add (layers 1 and 14).
//   3. SWA-128 ring write + compressed KV cache write (ratio 2 for layers 2/8/14, ratio 1 for
//      layer 20) + indexer key write.
//   4. Lightning indexer: query RoPE/FP4 rounding, score, Level-1 candidate block max, Level-2
//      block mask, and top-K selection (top-512 rows, top-2048 candidate blocks).
//   5. Sparse MQA decode (64 heads x 512 dims, last 64 rotated): SWA-128 window + top-512
//      compressed FP8 KV entries + learned attn_sinks + inverse RoPE, plus the grouped (o_groups=8)
//      low-rank output projection helpers.
//
// Every entry point returns 0 on success, DSV41_OPS_ERR_ARG (1) on an invalid argument, or a
// positive cudaError_t from the last launch. `stream` may be any cudaStream_t (cast to void*).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Geometry constants ------------------------------------------------------------------------

#define BARBATOS_DSV41_OPS_N_EMBD 5120
#define BARBATOS_DSV41_OPS_N_LAYERS 40
#define BARBATOS_DSV41_OPS_N_HEAD 64
#define BARBATOS_DSV41_OPS_HEAD_DIM 512
#define BARBATOS_DSV41_OPS_QK_ROPE_HEAD_DIM 64
#define BARBATOS_DSV41_OPS_Q_LORA_RANK 1280
#define BARBATOS_DSV41_OPS_O_GROUPS 8
#define BARBATOS_DSV41_OPS_O_LORA_RANK 1024
#define BARBATOS_DSV41_OPS_O_GROUP_IN 4096
#define BARBATOS_DSV41_OPS_SLIDING_WINDOW 128
#define BARBATOS_DSV41_OPS_WINDOW_SLOTS 136
#define BARBATOS_DSV41_OPS_LATENT 512

#define BARBATOS_DSV41_OPS_WIN_ROW_BYTES_FP8 528
#define BARBATOS_DSV41_OPS_WIN_ROW_BYTES_FP16 1024
#define BARBATOS_DSV41_OPS_COMP_ROW_BYTES_FP8 288
#define BARBATOS_DSV41_OPS_COMP_ROW_BYTES_FP16 1024
#define BARBATOS_DSV41_OPS_IDX_HEADS 32
#define BARBATOS_DSV41_OPS_IDX_DIM 128
#define BARBATOS_DSV41_OPS_IDX_TOP_K 512
#define BARBATOS_DSV41_OPS_IDX_ROW_BYTES_FP8 80
#define BARBATOS_DSV41_OPS_IDX_ROW_BYTES_FP16 256
#define BARBATOS_DSV41_OPS_CAND_BLOCKS 2048
#define BARBATOS_DSV41_OPS_CAND_BLOCK_SIZE 8

#define BARBATOS_DSV41_OPS_HC_MULT 4
#define BARBATOS_DSV41_OPS_HC_COEF 24
#define BARBATOS_DSV41_OPS_HC_SPLITS 8
#define BARBATOS_DSV41_OPS_HC_SINKHORN_ITERS 20
#define BARBATOS_DSV41_OPS_HC_EPS 1e-6f

#define BARBATOS_DSV41_OPS_ENGRAM_COLS 24
#define BARBATOS_DSV41_OPS_ENGRAM_ROW_VALUES 256
#define BARBATOS_DSV41_OPS_ENGRAM_IQ4_NL_ROW_BYTES 144
#define BARBATOS_DSV41_OPS_ENGRAM_F32_ROW_BYTES 1024

#define BARBATOS_DSV41_OPS_MAX_ROWS 256

// Error codes
#define DSV41_OPS_OK 0
#define DSV41_OPS_ERR_ARG 1

// GGML type ids used by the Engram row decoder.
typedef enum Dsv41EngramRowType {
    DSV41_ENGRAM_TYPE_F32 = 0,
    DSV41_ENGRAM_TYPE_IQ4_NL = 20
} Dsv41EngramRowType;

// Latent/cache formats for the sparse MQA reader (mirrors Basalt LatentType pairs).
typedef enum Dsv41LatentFormat {
    DSV41_LATENT_FP8_FP4 = 0,   // window: 528 B packed E4M3, compressed: 288 B packed E2M1
    DSV41_LATENT_F16_F16 = 1,   // both fp16 (1024 B rows)
    DSV41_LATENT_F16_F32 = 2,   // window fp16, compressed fp32
    DSV41_LATENT_F32_F32 = 3    // both fp32 (2048 B rows)
} Dsv41LatentFormat;

// ---- Workspace sizing helpers ------------------------------------------------------------------

// Floats of `ws` required by dsv41_hc_mixes_f32 for n_rows rows (n_rows * 8 * 25).
uint64_t dsv41_ops_hc_mixes_workspace_floats(int32_t n_rows);

// Floats of `workspace` required by dsv41_sparse_mqa_f32 for n_rows rows and n_sel selected rows.
uint64_t dsv41_ops_sparse_mqa_workspace_floats(int32_t n_rows, int32_t n_sel);

// Bytes of per-row compressor scratch: comp_pre [n_rows][512] f32 + row_of [n_rows] i32.
uint64_t dsv41_ops_compress_workspace_bytes(int32_t n_rows);

// Bytes of indexer score workspace: scores [n_rows][score_cap] f32.
uint64_t dsv41_ops_indexer_scores_bytes(int32_t n_rows, int32_t score_cap);

// ---- 1. Manifold-constrained hyper-connections (mHC) -------------------------------------------

// coef[n_rows][24] from streams x[n_rows][4][n_embd]:
//   rs = rsqrt(mean(x_flat^2) + rms_eps) over 4*n_embd values
//   mix[m] = (hc_fn[m] . x_flat) * rs, m = 0..23
//   pre[i]  = sigmoid(mix[i]   * scale[0] + base[i])     + hc_eps   (i = 0..3)
//   post[i] = 2 * sigmoid(mix[4+i] * scale[1] + base[4+i])            (i = 0..3)
//   comb[src*4 + dst]: row-wise softmax over dst (+hc_eps), then a column normalisation,
//                      then sinkhorn_iters - 1 rounds of row then column normalisation (+hc_eps).
// hc_fn: [24][4*n_embd] fp32 (widened from BF16 if needed by the caller), hc_scale: [3],
// hc_base: [24]. `ws` holds dsv41_ops_hc_mixes_workspace_floats(n_rows) floats.
int32_t dsv41_hc_mixes_f32(
    const float* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* ws,
    float* coef,
    int32_t n_rows,
    int32_t n_embd,
    float rms_eps,
    float hc_eps,
    int32_t sinkhorn_iters,
    void* stream
);

// out[r][d] = sum_{s=0..3} pre[r*pre_stride + s] * x[r][s][d].
// `pre` may point into a coef buffer written by another sublayer (pre_stride = 24).
int32_t dsv41_hc_pre_f32(
    const float* x,
    const float* pre,
    int32_t pre_stride,
    float* out,
    int32_t n_rows,
    int32_t n_embd,
    void* stream
);

// out[r][dst][d] = post[dst] * f[r][d] + sum_{src=0..3} comb[src*4 + dst] * x[r][src][d].
// post is coef[r*coef_stride + 4 + dst], comb is coef[r*coef_stride + 8 + src*4 + dst].
// `out` must not alias `x` or `f` (the streams ping-pong between two buffers).
int32_t dsv41_hc_post_f32(
    const float* f,
    const float* x,
    const float* coef,
    int32_t coef_stride,
    float* out,
    int32_t n_rows,
    int32_t n_embd,
    void* stream
);

// x[r][s][d] = emb[r][d] for s = 0..3 (layer-0 embedding into four identical streams).
int32_t dsv41_hc_expand_f32(
    const float* emb,
    float* x,
    int32_t n_rows,
    int32_t n_embd,
    void* stream
);

// ---- 2. Engram residual gating (layers 1 and 14) -----------------------------------------------

// Decode prefetched Engram rows to fp32 [n_rows][256].
// type_id: DSV41_ENGRAM_TYPE_IQ4_NL (20) with row_bytes = 144 (8 blocks of 18 B / 32 values),
//          or DSV41_ENGRAM_TYPE_F32 (0) with row_bytes = 1024 (copy).
int32_t dsv41_engram_rows_to_f32(
    const void* rows,
    int32_t row_bytes,
    int32_t type_id,
    int32_t n_rows,
    float* out_f32,
    void* stream
);

// Project decoded rows to the per-token Engram key/value rows:
//   kv_out[r][o] = dot(engram_kv[o][0..24*256), rows_f32[r][0..24*256))
// engram_kv_bf16 is row-major [5*n_embd][24*256] bf16; kv_out is [n_rows][5*n_embd] fp32
// (copies 0..3 are the four key copies, copy 4 is the value).
int32_t dsv41_engram_project_bf16_f32(
    const float* rows_f32,
    const uint16_t* engram_kv_bf16,
    float* kv_out,
    int32_t n_rows,
    int32_t n_embd,
    void* stream
);

// Exact port of Basalt engram_apply over n_rows rows, in place on x[n_rows][4][n_embd].
// kv: [n_rows][5][n_embd] (keys 0..3, value 4); gate_w: [4][n_embd];
// keep: [n_rows] (1 text / 0 embedding token) or NULL (all 1).
// For each row and stream c:
//   dot = sum_d rms(x_c)[d] * rms(key_c)[d] * gate_w[c][d] / sqrt(n_embd)
//   gate = keep / (1 + exp(-copysign(sqrt(max(|dot|, 1e-6)), dot)))
//   x_c += gate * value
int32_t dsv41_engram_gate_add_f32(
    const float* kv,
    const float* gate_w,
    const float* keep,
    float* x,
    int32_t n_rows,
    int32_t n_embd,
    float rms_eps,
    void* stream
);

// ---- 3. SWA-128 ring write, compressed KV write, indexer key write -----------------------------

// kv = rope(rms_norm(kv_raw) * norm_w) per row, written to the row's slot ring at
// slot pos % 136. Ring row layout (fp8 = 1): 512 E4M3 codes + 16 UE8M0 scale bytes = 528 B;
// fp8 = 0: 512 fp16 = 1024 B. kv_raw: [n_rows][512], norm_w: [512], rope_freq: [32] angular steps.
// slot_swa_ptrs: device uint64[n_slots] -> per-slot ring base (136 rows each).
// kv_out: [n_rows][512] fp32 pre-rounding (may be NULL).
int32_t dsv41_kv_window_write_f32(
    const float* kv_raw,
    const float* norm_w,
    const int32_t* slot_ids,
    const int32_t* positions,
    const uint64_t* slot_swa_ptrs,
    int32_t n_rows,
    float rms_eps,
    const float* rope_freq,
    float* kv_out,
    int32_t fp8,
    void* stream
);

// Compressed KV cache writer for KV-source layers 2, 8, 14 (ratio = 2) and 20 (ratio = 1).
// One block per slot processes that slot's rows in ascending position order, so a group closed
// inside the call sees earlier rows of the call and the carried partial-group state.
// For a row at position p closing a group ((p+1) % ratio == 0):
//   comp = softmax-weighted mean of the group's ratio (kv, score) rows
//   y = rms_norm(comp) * norm_w; row p/ratio of the slot's comp_kv gets rope(y) (last 64 dims)
//   comp_pre[row][512] receives y; row_of[row] receives p/ratio (else -1).
// ckv/csc: [n_rows][512] projected compressor kv / gate scores (csc may be NULL for ratio 1).
// slot_state_kv_ptrs / slot_state_score_ptrs: device uint64[n_slots] -> [ratio][512] fp32 state.
// comp_kv row bytes: fp8 = 1 -> 288 (256 B E2M1 codes + 32 E4M3 scales), fp8 = 0 -> 1024 fp16.
int32_t dsv41_compress_kv_write_f32(
    const float* ckv,
    const float* csc,
    const float* norm_w,
    const int32_t* slot_ids,
    const int32_t* positions,
    const uint64_t* slot_kv_ptrs,
    const uint64_t* slot_state_kv_ptrs,
    const uint64_t* slot_state_score_ptrs,
    float* comp_pre,
    int32_t* row_of,
    int32_t n_rows,
    int32_t n_slots,
    int32_t ratio,
    float rms_eps,
    const float* rope_freq,
    int32_t fp8,
    void* stream
);

// Index key writer for rows that closed a group (row_of[row] >= 0):
//   y = rms_norm(w_idx_k . comp_pre[row]) * idx_k_norm_w
//   key = rope(y, pos + 1 - ratio) over the last 64 dims
//   written to slot_ik_ptrs[slot] at row_of[row] (fp8 = 1: 80 B = 64 B E2M1 codes +
//   4 UE8M0 scales + 12 B zero padding; fp8 = 0: 256 B fp16).
// w_idx_k: [128][512], bf16 when w_idx_k_bf16 != 0, else fp32.
int32_t dsv41_index_key_write_f32(
    const float* comp_pre,
    const int32_t* row_of,
    const int32_t* slot_ids,
    const int32_t* positions,
    const uint64_t* slot_ik_ptrs,
    const void* w_idx_k,
    int32_t w_idx_k_bf16,
    const float* idx_k_norm_w,
    int32_t n_rows,
    int32_t ratio,
    float rms_eps,
    const float* rope_freq,
    int32_t fp8,
    void* stream
);

// ---- 3b. Q latent RoPE ------------------------------------------------------------------------

// Rotate the last rope_dim dims (adjacent interleaved pairs) of every head of q_full at
// positions[row], in place. q_full: [n_rows][n_head][head_dim] fp32 contiguous.
// Angle per (row, pair p): theta = positions[row] * rope_freq[p];
//   x0' = x0 * cos(theta) - x1 * sin(theta);
//   x1' = x0 * sin(theta) + x1 * cos(theta);
// rope_freq: [rope_dim / 2] angular steps. Matches barbatos-core forward.rs rotate_q_inplace.
int32_t dsv41_q_rope_inplace_f32(
    float* q_full,
    const int32_t* positions,
    const float* rope_freq,
    int32_t n_rows,
    int32_t n_head,
    int32_t head_dim,
    int32_t rope_dim,
    void* stream
);

// ---- 4. Lightning indexer ----------------------------------------------------------------------

// Rotate the last 64 dims of each of the 32 query heads at positions[row], then (fp8 != 0)
// round each head the way an index key is rounded (E2M1 with per-32 power-of-two scale), in place.
// iq: [n_rows][32][128] fp32; rope_freq: [32] angular steps.
int32_t dsv41_idx_rope_round_f32(
    float* iq,
    const int32_t* positions,
    int32_t n_rows,
    const float* rope_freq,
    int32_t fp8,
    void* stream
);

// score(row, j) = sum_h relu(iq[row][h] . ik[j]) * iw[row][h] / sqrt(32 * 128),
// over visible compressed rows j < min(score_cap, (pos+1)/ratio); -inf where j is not visible or
// its candidate block is masked (blk_ok != NULL). scores: [n_rows][score_cap] fp32.
// slot_ik_ptrs: device uint64[n_slots] -> per-slot index-key base (fp8 ? 80 : 256 B rows).
int32_t dsv41_idx_score_f32(
    const float* iq,
    const float* iw,
    const int32_t* positions,
    const int32_t* slot_ids,
    const uint64_t* slot_ik_ptrs,
    int32_t n_rows,
    int32_t score_cap,
    int32_t ratio,
    int32_t block_size,
    const uint8_t* blk_ok,
    int32_t blk_ld,
    float w_scale,
    float* scores,
    int32_t fp8,
    void* stream
);

// Level-2 candidate block mask: blk_ok[row][b] = 1 for blocks listed in cand_ids[row][0..cand_n),
// cleared over the blocks visible to the row. cand_ids stride is BARBATOS_DSV41_OPS_CAND_BLOCKS.
int32_t dsv41_idx_mark_blocks_f32(
    const int32_t* cand_ids,
    const int32_t* cand_n,
    int32_t n_rows,
    int32_t n_blk,
    const int32_t* positions,
    int32_t score_cap,
    int32_t ratio,
    int32_t block_size,
    uint8_t* blk_ok,
    void* stream
);

// Level-1 block score: best row score per block, plus +1e30 on the block holding the newest
// visible row (a finite pin, never +inf). bscore: [n_rows][n_blk].
int32_t dsv41_idx_block_max_f32(
    const float* scores,
    const int32_t* positions,
    int32_t n_rows,
    int32_t score_cap,
    int32_t ratio,
    int32_t block_size,
    float* bscore,
    void* stream
);

// Top-K selection per row: K highest finite scores, ties to the lower index, output sorted by
// index ascending and padded with -1 to out_ld. out_n[row] receives the count.
// block_size = 0 selects over rows (scores capacity = score_cap); block_size > 0 selects over
// blocks (scores = bscore, score_cap = n_blk, visible rows = min(n_blk*block_size, (pos+1)/ratio)).
int32_t dsv41_idx_topk_f32(
    const float* scores,
    int32_t score_cap,
    int32_t k,
    int32_t* out_ids,
    int32_t out_ld,
    int32_t* out_n,
    const int32_t* positions,
    int32_t n_rows,
    int32_t ratio,
    int32_t block_size,
    void* stream
);

// ---- 5. Sparse MQA decode + grouped output -----------------------------------------------------

// Sparse MQA over the slot's SWA-128 ring and the selected compressed KV rows, with learned
// attn_sinks, inverse RoPE on the last 64 dims and the softmax merge across all chunks.
// q / out: [n_rows][64][512] fp32. sinks: [64]. sel: [n_rows][n_sel] int32 (NULL or n_sel = 0
// for window-only layers). comp_limit: [n_rows] visible compressed rows, or NULL to use
// (positions[row] + 1) / ratio. rope_step: [32], rope_mscale multiplies cos/sin (Basalt's
// compressed table has mscale = 1).
// fmt selects the latent pair (DSV41_LATENT_FP8_FP4 is the production FP8 cache).
int32_t dsv41_sparse_mqa_f32(
    const float* q,
    const uint64_t* slot_swa_ptrs,
    const uint64_t* slot_kv_ptrs,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* sel,
    const int32_t* comp_limit,
    int32_t n_rows,
    int32_t n_sel,
    int32_t ratio,
    const float* sinks,
    float scale,
    const float* rope_step,
    float rope_mscale,
    float* out,
    float* workspace,
    int32_t fmt,
    void* stream
);

// Grouped low-rank attention output projection (o_groups = 8):
//   wo_a: [8][1024][4096], block g maps attn[row][g*4096 .. (g+1)*4096] -> oa[row][g*1024 ..]
//   wo_b: [5120][8192], out[row] = wo_b . oa[row]
// weights are fp32 or bf16 per the *_bf16 flag; oa: [n_rows][8192] fp32.
int32_t dsv41_attn_out_grouped_a_f32(
    const float* attn,
    const void* wo_a,
    int32_t wo_a_bf16,
    float* oa,
    int32_t n_rows,
    void* stream
);
int32_t dsv41_attn_out_grouped_b_f32(
    const float* oa,
    const void* wo_b,
    int32_t wo_b_bf16,
    float* out,
    int32_t n_rows,
    void* stream
);
int32_t dsv41_attn_out_grouped_f32(
    const float* attn,
    const void* wo_a,
    int32_t wo_a_bf16,
    const void* wo_b,
    int32_t wo_b_bf16,
    float* oa,
    float* out,
    int32_t n_rows,
    void* stream
);

// Grouped output-A projection with Q8_0 SoA weights (o_groups = 8, NT = 16 token reuse):
//   wo_a_q8_0_soa holds the [8*1024][4096] matrix in the shared Q8_0 SoA layout
//   `[8*1024*4096] int8 codes` followed by `[8*1024*128] uint16 (f16) block scales`
//   (same layout as f32_to_q8_0_soa and dense_gemv.cu). Each warp owns one output row and
//   reuses every int8 weight load across up to 16 rows of attn; attn is quantized on the fly
//   per 32-element block (d = amax / 127, round-to-nearest, clamp +-127).
// attn: [n_rows][8*4096] fp32; oa: [n_rows][8*1024] fp32.
int32_t dsv41_attn_out_grouped_a_q8_0_soa_f32(
    const float* attn,
    const void* wo_a_q8_0_soa,
    float* oa,
    int32_t n_rows,
    void* stream
);

// ---- 6. Dense elementwise / F32 GEMM helpers ---------------------------------------------------

// Clamped SwiGLU (Basalt dense_ops.cu):
//   gv = fminf(g, limit); uv = fminf(fmaxf(u, -limit), limit);
//   out[i] = (gv / (1 + expf(-gv))) * uv;
// gate, up, out are [n_elems] fp32 (out must not alias gate/up).
int32_t dsv41_swiglu_clamped_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n_elems,
    float limit,
    void* stream
);

// Exact fp32 GEMM: y[r][o] = sum_c w[o][c] * x[r][c].
// w: [out_dim][in_dim] fp32; x: [n_rows][in_dim] fp32; y: [n_rows][out_dim] fp32.
// Warp per output row, NT = 16 token reuse (single weight pass for n_rows <= 16).
int32_t dsv41_gemm_f32_f32(
    const float* w_f32,
    const float* x_f32,
    float* y_f32,
    int32_t n_rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

#ifdef __cplusplus
}
#endif
