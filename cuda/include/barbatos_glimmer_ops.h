// barbatos_glimmer_ops.h - Muse Glimmer 1.5 30B dense-decoder CUDA C-ABI.
//
// Implements the exact C-ABI of CONTRACT.md Section 2 (cuda/src/glimmer_ops.cu):
//   embed gather + weightless RMSNorm, weight-applied RMSNorm, fused
//   ablate + post-RMSNorm + residual add, QK weightless RMSNorm + NEOX RoPE +
//   KV ring/global write (BF16 or QAD unit-scale NVFP4), causal GQA attention
//   with fused sigmoid output gate (online FlashAttention softmax in FP32),
//   in-place logit softcap, greedy argmax, and a fused NVFP4 gate/up + SwiGLU
//   wrapper built on the proven qwen4 NVFP4 dense GEMM kernels.
//
// All GPU entry points are `extern "C"` and return `int32_t`:
//   0   success
//   -1  invalid argument (nothing launched)
//   > 0 cudaError_t from the launch / underlying call
//
// Argument checks performed on every entry point (see glimmer_ops.cu):
//   * all pointer arguments must be non-NULL (except ablate_v / ablate_s when
//     ablate_rank == 0, and scratch for the rows <= 3 path of the GEMM, which
//     is still required to be non-NULL by the qwen4 dense entry point);
//   * rows == 0 is a no-op that returns 0;
//   * float4-vectorized entry points require 16-byte aligned f32 pointers
//     (all CUDA allocations and 6656-float rows satisfy this);
//   * dim / n_embd constraints listed on each function.
//
// NVFP4 formats
// -------------
// 1. Weight / embedding 36-byte blocks (identical to qwen4_nvfp4_dense.cu):
//    64 values -> 36 bytes. Bytes 0..3: four UE4M3 subblock scales (one per 16
//    values). Bytes 4..35: 4 subblocks x 8 code bytes; byte 4 + 8*sb + j holds
//    low nibble = value[16*sb + j], high nibble = value[16*sb + j + 8].
//    value = E2M1(nibble) * UE4M3(scale) * global_scale.
//
// 2. QAD unit-scale NVFP4 KV head (72 bytes per 128-dim head, global_scale=1):
//    Bytes 0..7   : 8 UE4M3 subblock scales, scale[sb] covers values 16*sb..16*sb+15.
//    Bytes 8..71  : 8 E2M1 subblocks x 8 code bytes (split-half like the weight blocks);
//                   byte 8 + 8*sb + j holds low nibble = value[16*sb + j] and
//                   high nibble = value[16*sb + j + 8] for j = 0..7.
//    value = E2M1(nibble) * UE4M3(scale[e >> 4]).
//    Quantizer: amax per 16-value subblock, scale = clamp(amax / 6, 2^-9, 448)
//    encoded as UE4M3 (round-nearest-even), elements quantized nearest E2M1 using
//    the decoded scale. Byte-for-byte identical between the CUDA path
//    (barbatos_glimmer_qk_norm_rope_kv_write_f32) and the host reference path
//    (barbatos_glimmer_host_nvfp4_kv_encode_f32).
//
// KV cache addressing (contract Section 2 item 4/5):
//   idx = is_swa ? (pos % kv_cap) : pos
//   entry offset = (idx * n_head_kv + kv_head) * entry_bytes
//     kv_nvfp4 == 0 : entry_bytes = head_dim * 2   (BF16, uint16_t)
//     kv_nvfp4 != 0 : entry_bytes = 72             (head_dim must be 128)

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BARBATOS_GLIMMER_OK 0
#define BARBATOS_GLIMMER_ERR_ARG (-1)

// Model geometry (Muse Glimmer 1.5 30B).
#define BARBATOS_GLIMMER_N_LAYERS 52
#define BARBATOS_GLIMMER_N_EMBD 6656
#define BARBATOS_GLIMMER_N_FF 19968
#define BARBATOS_GLIMMER_N_VOCAB 202048
#define BARBATOS_GLIMMER_N_HEAD 32
#define BARBATOS_GLIMMER_N_HEAD_KV 2
#define BARBATOS_GLIMMER_HEAD_DIM 128
#define BARBATOS_GLIMMER_SLIDING_WINDOW 2048
#define BARBATOS_GLIMMER_RMS_NORM_EPS 1e-5f
#define BARBATOS_GLIMMER_POST_NORM_EPS 1e-8f
#define BARBATOS_GLIMMER_QK_SCALE_FACTOR 3.87f
#define BARBATOS_GLIMMER_OUTPUT_MULTIPLIER 0.19611613513818404f
#define BARBATOS_GLIMMER_FINAL_LOGIT_SOFTCAP 20.0f

// NVFP4 block geometry.
#define BARBATOS_GLIMMER_NVFP4_BLOCK_ELEMS 64
#define BARBATOS_GLIMMER_NVFP4_BLOCK_BYTES 36
#define BARBATOS_GLIMMER_KV_NVFP4_SUBBLOCK_ELEMS 16
#define BARBATOS_GLIMMER_KV_NVFP4_SUBBLOCKS 8
#define BARBATOS_GLIMMER_KV_NVFP4_HEAD_BYTES 72

// FlashDecoding Split-K GQA partial stride (floats per (row, head, split)):
//   o[0..127] (128 floats), m at 128, l at 129, padded to 136 floats (544 B)
// so every partial is 16-byte aligned for vectorized float4 writes/reads.
#define BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS 136

// ---- 1. Embedding gather + weightless RMSNorm ------------------------------------------------

// embd_nvfp4: [n_vocab][n_embd/64][36] NVFP4; embd_gscale: f32 weight_scale_2;
// token_ids: [rows] i32; out_f32: [rows][n_embd].
// out[row] = (emb[token_ids[row]] * embd_gscale) rsqrt(mean(emb^2) + eps).
// Requires n_embd > 0, n_embd % 64 == 0, n_embd <= 12288, rows >= 0.
int32_t barbatos_glimmer_embed_rmsnorm_f32(
    const void* embd_nvfp4,
    float embd_gscale,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    int32_t n_vocab,
    float eps,
    void* stream
);

// ---- 2. Weight-applied RMSNorm (pre-shifted 1+w or final w) ---------------------------------

// out[row, j] = x[row, j] * rsqrt(mean(x[row]^2) + eps) * weight_f32[j].
// PDL-enabled. Requires dim > 0, dim % 4 == 0, 16-byte aligned x/weight_f32/out.
int32_t barbatos_glimmer_rmsnorm_f32(
    const float* x,
    const float* weight_f32,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
);

// ---- 3. Fused ablate + post-RMSNorm + residual add ------------------------------------------

// For each row, with y = sublayer_out[row]:
//   for r in 0..ablate_rank-1 (only when ablate_v && ablate_s are non-NULL):
//       dot = sum_j ablate_v[r, j] * y[j]
//       y[j] -= ablate_s[r] * dot * ablate_v[r, j]
//   inv_rms = rsqrt(mean(y^2) + post_eps)
//   residual_inout[row, j] += y[j] * inv_rms * post_norm_w[j]
// ablate_rank must be 0, 1 or 2. Requires dim > 0, dim % 4 == 0, dim <= 12288.
int32_t barbatos_glimmer_post_ablate_rmsnorm_add_f32(
    const float* sublayer_out,
    const float* post_norm_w,
    const float* ablate_v,
    const float* ablate_s,
    int32_t ablate_rank,
    float* residual_inout,
    int32_t rows,
    int32_t dim,
    float post_eps,
    void* stream
);

// Same fused rank-0/1/2 ablation + centered post-RMSNorm + residual add, but
// reads `sublayer_out_bf16` directly as BF16 (e.g. cublasLt BF16 O_proj / Down
// output) and widens to FP32 in shared memory during the single load pass.
// Requires dim % 4 == 0, dim <= 12288, 8-byte aligned sublayer_out_bf16.
int32_t barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
    const uint16_t* sublayer_out_bf16,
    const float* post_norm_w,
    const float* ablate_v,
    const float* ablate_s,
    int32_t ablate_rank,
    float* residual_inout,
    int32_t rows,
    int32_t dim,
    float post_eps,
    void* stream
);

// ---- 4. QK RMSNorm + RoPE + KV cache write --------------------------------------------------

// q_inout  : [rows][n_head][head_dim]      weightless RMSNorm, * qk_scale_factor, RoPE (in place)
// k_inout  : [rows][n_head_kv][head_dim]   weightless RMSNorm, * 1.0, RoPE (in place)
// v_in     : [rows][n_head_kv][head_dim]   written unmodified to the V cache
// Per head: weightless FP32 RMSNorm (eps = rms_eps). If rope_theta > 0:
// NEOX half-split RoPE pairing (j, j + head_dim/2) with
// inv_freq[j] = powf(rope_theta, -2*j/head_dim), angle = pos * inv_freq[j].
// If rope_theta <= 0: NoPE (no rotation).
// K and V are stored at idx = is_swa ? (pos % kv_cap) : pos into
// slot_k_ptrs[slot_ids[row]] / slot_v_ptrs[slot_ids[row]]:
//   kv_nvfp4 == 0 -> BF16 uint16_t[kv_cap][n_head_kv][head_dim]
//   kv_nvfp4 != 0 -> QAD unit-scale NVFP4 [kv_cap][n_head_kv][72] (head_dim == 128)
// Requires head_dim <= 128, head_dim even; when is_swa != 0: kv_cap > 0 (kv_cap is
// unused for global layers).
int32_t barbatos_glimmer_qk_norm_rope_kv_write_f32(
    float* q_inout,
    float* k_inout,
    const float* v_in,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float rms_eps,
    float qk_scale_factor,
    float rope_theta,
    int32_t is_swa,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

// Fused single-launch split of a row-major `[rows, 8704]` QKVG projection
// buffer into Q, K, V and gate, with the full QK-norm + RoPE + KV cache write:
//   row layout = [q: n_head*head_dim][k: n_head_kv*head_dim]
//                [v: n_head_kv*head_dim][gate: n_head*head_dim]
// For n_head=32, n_head_kv=2, head_dim=128 this is
//   q[0..4096], k[4096..4352], v[4352..4608], gate[4608..8704].
// Q heads: weightless FP32 RMSNorm * qk_scale_factor then optional NEOX RoPE,
//          written contiguously to q_out[row][n_head*head_dim].
// K heads: weightless FP32 RMSNorm * 1.0 then optional NEOX RoPE, written to
//          slot_k_ptrs[slot] at idx = is_swa ? pos % kv_cap : pos.
// V heads: copied unmodified from the fused buffer into slot_v_ptrs[slot].
// Gate   : copied unmodified to gate_out[row][n_head*head_dim].
// `_f32` reads the fused buffer as FP32; `_bf16` reads it as BF16 and widens to
// FP32 for all math. Both write FP32 q_out / gate_out.
int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
    const float* qkvg_f32,
    float* q_out,
    float* gate_out,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float rms_eps,
    float qk_scale_factor,
    float rope_theta,
    int32_t is_swa,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
    const uint16_t* qkvg_bf16,
    float* q_out,
    float* gate_out,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float rms_eps,
    float qk_scale_factor,
    float rope_theta,
    int32_t is_swa,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

// ---- 2b. BF16 -> FP32 conversion helper ----------------------------------------------------

// out_f32[i] = bf16_to_f32(in_bf16[i]) for n elements (128-bit vectorized).
// Requires 16-byte aligned pointers; n < 0 returns -1, n == 0 is a no-op.
int32_t barbatos_glimmer_bf16_to_f32(
    const uint16_t* in_bf16,
    float* out_f32,
    int64_t n,
    void* stream
);

// ---- 5. Causal GQA attention with fused sigmoid output gate ---------------------------------

// q    : [rows][n_head][head_dim] (already qk-normalized, scaled and RoPE'd)
// gate : [rows][n_head][head_dim] (attn gate pre-activation)
// out  : [rows][n_head][head_dim]
// kv head group: kv_head = q_head / (n_head / n_head_kv).
// Causal range: is_swa ? [max(0, pos - sliding_window + 1), pos] with ring index
// t % kv_cap; otherwise [0, pos] with linear index t.
// Online FP32 softmax over the KV range; out = (acc / l) * sigmoid(gate).
// Requires head_dim == 128, n_head % n_head_kv == 0; when is_swa != 0: sliding_window >= 1
// and kv_cap >= 1 (kv_cap is unused for global layers).
// High-occupancy paths: multi-warp split over KV positions for decode
// (rows <= 8 or gqa > 16), 16-warp per-(row, kv_head) block with shared-memory
// K/V chunk staging reused by all 16 Q heads for prefill.
int32_t barbatos_glimmer_gqa_attn_gate_f32(
    const float* q,
    const float* gate,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    float* out,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

// FlashDecoding Split-K multi-SM GQA attention: same math/arguments as
// barbatos_glimmer_gqa_attn_gate_f32 plus a caller-provided FP32 split scratch
// (sized with barbatos_glimmer_gqa_splitk_scratch_bytes) and a split cap.
// Each CTA owns one (row, kv_head, split) contiguous KV range and computes
// partial (m, l, o[head_dim]) for ALL Q heads of that KV head group (K/V staged
// once per CTA), then a fast merge kernel combines partials in strict FP32 and
// applies fused sigmoid(gate). The split count is a pure function of
// (rows, n_head_kv, max_splits), so it is 100% CUDA-Graph capture safe; KV range
// lengths are read from positions[row] only inside the kernels.
// Falls back to the standard kernel when the computed split count is 1 (e.g.
// max_splits == 1, rows * n_head_kv >= 376, or gqa > 16); in that case
// split_scratch may be NULL.
int32_t barbatos_glimmer_gqa_attn_gate_splitk_f32(
    const float* q,
    const float* gate,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    float* out,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* split_scratch,
    int32_t max_splits,
    void* stream
);

// ---- 6. In-place logit softcap --------------------------------------------------------------

// v = softcap * tanhf((v * output_multiplier) / softcap), or v *= output_multiplier
// when softcap <= 0. Vectorized float4 when the pointer is 16-byte aligned.
int32_t barbatos_glimmer_logits_softcap_f32(
    float* logits_inout,
    int32_t rows,
    int32_t n_vocab,
    float output_multiplier,
    float softcap,
    void* stream
);

// ---- 6b. Fused logit softcap + sample (read-only logits; BF16 or F32 input) -----------------

// Fused final-logit softcap + greedy argmax / temperature+min_p+top_k+top_p sampling.
// `sample_params_dev` is NULL (greedy) or a 16-byte-aligned array of 32-byte parameter
// structs (binary-compatible with BarbatosTopKpParams):
//     { float inv_temp; float min_p; float top_p; int32_t top_k;
//       uint64_t seed; uint32_t per_row; uint32_t pad; }
// When params[0].per_row != 0, params[row] is used; otherwise params[0] is shared by all rows.
// Greedy when params is NULL, inv_temp <= 0, or top_k == 1.
// Every logit is transformed in registers as v = softcap * tanhf((v * output_multiplier) /
// softcap) (or v * output_multiplier when softcap <= 0) with strict IEEE tanhf, so logits are
// NEVER modified in global memory and ties/saturation match the softcap_f32 path bit-for-bit.
// `_f32` reads FP32 logits [rows, n_vocab]; `_bf16` reads BF16 logits [rows, n_vocab]
// (same math after widening, halving LM-head read traffic: 414 MB -> 207 MB at B=512).
// CUDA-Graph capturable, zero host sync.
int32_t barbatos_glimmer_softcap_and_sample_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t n_vocab,
    float output_multiplier,
    float softcap,
    const void* sample_params_dev,
    void* stream
);

int32_t barbatos_glimmer_softcap_and_sample_bf16(
    const void* logits_bf16,
    int32_t* out_ids,
    int32_t rows,
    int32_t n_vocab,
    float output_multiplier,
    float softcap,
    const void* sample_params_dev,
    void* stream
);

// Apply per-row sparse presence/frequency penalties in post-softcap logit space
// directly onto `[rows, n_vocab]` logits (`_bf16` before softcap_and_sample_bf16,
// `_f32` after logits_softcap_f32 with mult=1, softcap=0). Graph-capturable:
// rows with counts[r] <= 0 return immediately.
int32_t barbatos_glimmer_apply_penalties_bf16(
    void* logits_bf16,
    const int32_t* counts,
    const int32_t* token_ids,
    const float* penalties,
    int32_t rows,
    int32_t n_vocab,
    int32_t max_per_row,
    float output_multiplier,
    float softcap,
    void* stream
);

int32_t barbatos_glimmer_apply_penalties_f32(
    float* logits_f32,
    const int32_t* counts,
    const int32_t* token_ids,
    const float* penalties,
    int32_t rows,
    int32_t n_vocab,
    int32_t max_per_row,
    void* stream
);

// ---- 7. Greedy argmax ---------------------------------------------------------------------

// out_ids[row] = argmax_j logits[row, j] (ties resolved to the smallest index).
int32_t barbatos_glimmer_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t n_vocab,
    void* stream
);

// ---- 8. Fused NVFP4 gate/up GEMM + SwiGLU --------------------------------------------------

// out[rows][n_ff] = silu(W_gate . x) * (W_up . x), where each matrix is a
// 36-byte-block NVFP4 [n_ff][in_dim] matrix with its own global scale, and
// silu(g) = g / (1 + exp(-g)) (same definition as
// barbatos_qwen4_nvfp4_dense_swiglu_f32).
// scratch: MUST be sized with barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes,
//   layout [up_tmp: align256(rows*n_ff*4)][qwen4 dense gemm scratch].
//   NOTE: this is larger than barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim) alone
//   because the full [rows][n_ff] up projection is staged there (the gate projection lands in
//   out_f32 and is overwritten in place by silu(gate) * up).
// Requires in_dim > 0, in_dim % 64 == 0, in_dim <= 16384, n_ff > 0, rows >= 0.
int32_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32(
    const void* w_gate_nvfp4,
    float gs_gate,
    const void* w_up_nvfp4,
    float gs_up,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* scratch,
    void* stream
);

// ---- Size helpers --------------------------------------------------------------------------

// Scratch bytes required by barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32.
// Returns 0 for invalid geometry.
size_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
);

// Bytes per KV cache token (all n_head_kv heads): BF16 -> n_head_kv*head_dim*2,
// NVFP4 -> n_head_kv*72. Returns 0 for invalid geometry.
size_t barbatos_glimmer_kv_row_bytes(
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t kv_nvfp4
);

// Scratch bytes required by barbatos_glimmer_gqa_attn_gate_splitk_f32:
//   rows * n_head * max_splits * BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS * 4
// rounded up to 256 bytes; returns 0 for invalid geometry.
size_t barbatos_glimmer_gqa_splitk_scratch_bytes(
    int32_t rows,
    int32_t n_head,
    int32_t max_splits
);

// ---- 9. Host-CPU reference helpers (for GPU-free parity tests) ------------------------------

// Same math and argument validation as the GPU kernels, executed on the CPU.
// All pointers are plain host pointers.

// Mirrors barbatos_glimmer_embed_rmsnorm_f32 (36-byte NVFP4 embedding gather + weightless RMSNorm).
int32_t barbatos_glimmer_host_embed_rmsnorm_f32(
    const void* embd_nvfp4,
    float embd_gscale,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    int32_t n_vocab,
    float eps
);

// Mirrors barbatos_glimmer_rmsnorm_f32.
int32_t barbatos_glimmer_host_rmsnorm_f32(
    const float* x,
    const float* weight_f32,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps
);

// Mirrors barbatos_glimmer_post_ablate_rmsnorm_add_f32 (never reads the stream arg).
int32_t barbatos_glimmer_host_post_ablate_rmsnorm_add_f32(
    const float* sublayer_out,
    const float* post_norm_w,
    const float* ablate_v,
    const float* ablate_s,
    int32_t ablate_rank,
    float* residual_inout,
    int32_t rows,
    int32_t dim,
    float post_eps
);

// Mirrors barbatos_glimmer_gqa_attn_gate_f32. slot_k_ptrs / slot_v_ptrs hold
// plain host addresses (uint64_t cast of the buffer pointer).
int32_t barbatos_glimmer_host_gqa_attn_gate_f32(
    const float* q,
    const float* gate,
    const int32_t* slot_ids,
    const int32_t* positions,
    uint64_t const* slot_k_ptrs,
    uint64_t const* slot_v_ptrs,
    float* out,
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4
);

// Encodes in_f32[n_head_kv][head_dim] (head_dim == 128) into out_bytes as
// n_head_kv consecutive 72-byte QAD unit-scale NVFP4 heads.
int32_t barbatos_glimmer_host_nvfp4_kv_encode_f32(
    const float* in_f32,
    void* out_bytes,
    int32_t n_head_kv,
    int32_t head_dim
);

// Round trip: encodes in_f32 to the 72-byte NVFP4 head format and decodes back
// into out_f32[n_head_kv][head_dim].
int32_t barbatos_glimmer_host_nvfp4_kv_roundtrip_f32(
    const float* in_f32,
    float* out_f32,
    int32_t n_head_kv,
    int32_t head_dim
);

// Mirrors barbatos_glimmer_logits_softcap_f32 in place.
int32_t barbatos_glimmer_host_logits_softcap_f32(
    float* logits_inout,
    int32_t rows,
    int32_t n_vocab,
    float output_multiplier,
    float softcap
);

// Mirrors barbatos_glimmer_argmax_f32.
int32_t barbatos_glimmer_host_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t n_vocab
);

#ifdef __cplusplus
}
#endif
