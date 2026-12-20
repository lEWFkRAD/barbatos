// barbatos_dsv41_dspark.h - DeepSeek-V4.1-Flash DSpark drafter Blackwell CUDA kernels.
//
// Self-contained CUDA module (no Basalt or Barbatos header dependency) implementing the
// DSpark block-5 drafter pieces needed by Barbatos Phase 2:
//
//   1. Top-K (default 32, <= 128) NVFP4 routed MoE:
//        - fused Gate+Up+ClampedSwiGLU  (n_embd=5120, n_ff=2304, k=3, rows=1..16)
//        - Down projection accumulating into fp32 scratch
//      Weight layout is the exact byte layout emitted by
//      tools/pack_deepseek41_basalt.py::nvfp4_matrix() / write_dspark_nvfp4():
//        64-value / 36-byte blocks:
//          bytes 0..3   : four positive UE4M3 subblock scales (one per 16-value subblock)
//          bytes 4..35  : 32 code bytes; byte 4 + 8*s + j has low nibble = value[16*s + j]
//                         and high nibble = value[16*s + j + 8]
//        E2M1 nibble magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 is the sign.
//        value = E2M1(nibble) * UE4M3(scale) * global_scale[expert].
//        The per-expert global scales {s_gate, s_up, s_down} come from the 16-byte
//        <4f tail of each 19,906,576-byte expert blob in dspark/experts.
//      Activations are Q8_1 rows: 36 bytes per 32 values (fp16 d, fp16 sum, 32 int8).
//   2. Latent RMSNorm + interleaved RoPE on the trailing 64 dims, writing the sliding
//      window ring (136 x 512 fp16) and/or an fp32 contiguous blockkv row (T=5).
//   3. 5-token (block=5) self+window MQA attention over the ring (fp16 rows), the
//      bidirectional 5-row blockkv buffer (fp16 or fp32), attn_sinks and inverse RoPE.
//   4. Markov low-rank bigram head (markov_w1/markov_w2 BF16 rank-256) + top-1 argmax
//      + confidence sigmoid for all draft positions in a single C call.
//
// All entry points return 0 on success, 1 on an invalid argument, or a positive
// cudaError_t from the last launch. `stream` may be any cudaStream_t (cast to void*).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Geometry constants ------------------------------------------------------------------------

#define BARBATOS_DSPARK_N_EMBD 5120
#define BARBATOS_DSPARK_N_FF 2304
#define BARBATOS_DSPARK_N_EXPERT_DEFAULT 32
#define BARBATOS_DSPARK_N_EXPERT_MAX 128
#define BARBATOS_DSPARK_TOP_K 3
#define BARBATOS_DSPARK_BLOCK 5
#define BARBATOS_DSPARK_LATENT 512
#define BARBATOS_DSPARK_ROPE_DIM 64
#define BARBATOS_DSPARK_ROPE_PAIRS 32
#define BARBATOS_DSPARK_WINDOW_SLOTS 136
#define BARBATOS_DSPARK_HEADS 64
#define BARBATOS_DSPARK_MARKOV_RANK 256
#define BARBATOS_DSPARK_SWIGLU_LIMIT 10.0f

#define BARBATOS_DSPARK_NVFP4_BLOCK_ELEMS 64
#define BARBATOS_DSPARK_NVFP4_BLOCK_BYTES 36

#define BARBATOS_DSPARK_ROLE_BYTES 6635520ull   // 2304 * 80 * 36 == 5120 * 36 * 36
#define BARBATOS_DSPARK_EXPERT_BLOB_BYTES 19906576ull
#define BARBATOS_DSPARK_EXPERT_TAIL_OFFSET 19906560ull

// Q8_1 activation block size (matches block_q8_1 in dsv41_iq_moe.cu).
#define BARBATOS_DSPARK_Q8_1_BLOCK_ELEMS 32
#define BARBATOS_DSPARK_Q8_1_BLOCK_BYTES 36

// Error codes (same convention as barbatos_dsv41_ops.h).
#define DSPARK_OK 0
#define DSPARK_ERR_ARG 1

// ---- 1. Top-K NVFP4 routed MoE ----------------------------------------------------------------

// Fused Gate+Up+ClampedSwiGLU over Top-K NVFP4 experts.
//   gate_w / up_w : [n_expert][n_ff][n_in/64*36] bytes (expert stride n_ff * row_bytes)
//   gate_gs/up_gs : [n_expert] f32 global scales (tail s_gate / s_up)
//   x_q8_1        : [n_tokens][n_in/32] Q8_1 blocks
//   ids           : [n_tokens * k] int32 packed expert indices in 0..n_expert-1
//   h             : [n_tokens * k][n_ff] f32 output (pair p = t*k + j)
//   live_rows     : optional device pointer to one int32; tokens t >= *live_rows are skipped
//                   (their h rows are left untouched, matching Basalt).
// Geometry: n_in and n_ff multiples of 64, n_in <= 6144, n_ff % 16 == 0.
int32_t dspark_moe_gate_up_nvfp4_f32(
    const void* gate_w,
    const void* up_w,
    const float* gate_gs,
    const float* up_gs,
    int32_t n_in,
    int32_t n_ff,
    const void* x_q8_1,
    const int32_t* ids,
    int32_t n_tokens,
    int32_t k,
    float clamp,
    const int32_t* live_rows,
    float* h,
    void* stream
);

// NVFP4 down projection.
//   down_w  : [n_expert][n_out][n_ff/64*36] bytes (expert stride n_out * row_bytes)
//   down_gs : [n_expert] f32 global scales (tail s_down)
//   h_q8_1  : [n_tokens * k][n_ff/32] Q8_1 blocks
//   d       : [n_tokens * k][n_out] f32 output
//   live_rows: optional device pointer to one int32; pairs for tokens t >= *live_rows get zeros.
// Geometry: n_ff and n_out multiples of 64, n_ff <= 6144, n_out % 32 == 0.
int32_t dspark_moe_down_nvfp4_f32(
    const void* down_w,
    const float* down_gs,
    int32_t n_ff,
    int32_t n_out,
    const void* h_q8_1,
    const int32_t* ids,
    int32_t n_tokens,
    int32_t k,
    const int32_t* live_rows,
    float* d,
    void* stream
);

// ---- 2. Latent RMSNorm + RoPE ----------------------------------------------------------------

// kv = rope(rms_norm(raw) * norm_w) for rows of 512; interleaved RoPE on the trailing 64 dims.
//   raw       : [n_tokens][512] f32
//   norm_w    : [512] f32
//   pos       : [n_tokens] int32 absolute positions
//   rope_freq : [32] f32 angular steps (theta_scale^i, base 10000)
//   kv_out    : [n_tokens][512] f32 (may be NULL; used for the block's blockkv buffer)
//   ring      : [ring_slots][512] uint16 fp16 (may be NULL); row pos % ring_slots written
//   ring_slots: ring capacity (136 for DSpark), required > 0 when ring != NULL
int32_t dspark_kv_rope_f16_f32(
    const float* raw,
    const float* norm_w,
    const int32_t* pos,
    int32_t n_tokens,
    float eps,
    const float* rope_freq,
    float* kv_out,
    uint16_t* ring,
    int32_t ring_slots,
    void* stream
);

// ---- 3. Block MQA attention -------------------------------------------------------------------

// Lightweight T-token MQA attention (T=5) over the sliding-window ring and the bidirectional
// blockkv rows, with learned attn_sinks and inverse RoPE on the trailing 64 dims.
//   q          : [n_tokens][64][512] f32 (RoPE already applied to trailing 64 dims)
//   ring       : [ring_slots][512] uint16 fp16 window rows (may be NULL if win_n is 0)
//   win_start  : [n_tokens] int32 first absolute position of the window (may be NULL if no ring)
//   win_n      : [n_tokens] int32 window rows, at most 128 (may be NULL)
//   blockkv    : [n_rows][512] float32 when blockkv_f16 == 0, uint16 fp16 when != 0
//   sel        : [n_tokens][n_sel] int32 row ids into blockkv (may be NULL when n_sel == 0)
//   comp_limit : [n_tokens] int32 visible blockkv rows (may be NULL = unlimited)
//   positions  : [n_tokens] int32 absolute positions for inverse RoPE
//   sinks      : [64] f32 attention sink per head (joins softmax denominator, no value)
//   scale      : attention scale (512^-0.5 = 0.044194174f)
//   rope_freq  : [32] f32 angular steps; rope_mscale multiplies cos/sin (1.0 for window flavour)
//   out        : [n_tokens][64][512] f32 attention output with inverse RoPE applied
int32_t dspark_mqa_block_f32(
    const float* q,
    const uint16_t* ring,
    int32_t ring_slots,
    const int32_t* win_start,
    const int32_t* win_n,
    const void* blockkv,
    int32_t blockkv_f16,
    const int32_t* sel,
    int32_t n_sel,
    const int32_t* comp_limit,
    const int32_t* positions,
    const float* sinks,
    float scale,
    const float* rope_freq,
    float rope_mscale,
    int32_t n_tokens,
    float* out,
    void* stream
);

// ---- 4. Markov head + argmax + confidence -----------------------------------------------------

// Fused Markov bigram head over n_tokens draft positions (block size 5).
// For each row i in 0..n_tokens-1, with previous token prev (anchor_tok for i=0, the argmax
// of row i-1 thereafter):
//   w1p[r] = bf16(markov_w1[prev][r])                            r = 0..255
//   col[v] = logits[i][v] + dot(markov_w2[v][0..255], w1p)       v = 0..n_vocab-1
//   out_tokens[i] = argmax_v col[v] (ties to the lower index)
//   out_conf[i]   = sigmoid(dot(conf_w[0..n_embd], h[i]) + dot(conf_w[n_embd..n_embd+256], w1p))
// All vocab rows run in parallel; each row is one fused GPU pass (gather + bias + argmax +
// confidence), with the packed top-1 key handed to the next row on the same stream.
//   markov_w1 : [n_vocab][256] uint16 bf16
//   markov_w2 : [n_vocab][256] uint16 bf16
//   logits    : [n_tokens][n_vocab] f32
//   conf_w    : [n_embd + 256] f32
//   h         : [n_tokens][n_embd] f32 (pre-out_norm hcout rows)
//   out_tokens: [n_tokens] int32
//   out_conf  : [n_tokens] f32
//   key_workspace : device scratch of dspark_markov_select_workspace_bytes(n_tokens) bytes;
//                   may be NULL to use an internal 16-entry device buffer (serialized).
int32_t dspark_markov_select_f32(
    const uint16_t* markov_w1,
    const uint16_t* markov_w2,
    const float* logits,
    const float* conf_w,
    const float* h,
    int32_t n_tokens,
    int32_t n_vocab,
    int32_t n_embd,
    int32_t anchor_tok,
    int32_t* out_tokens,
    float* out_conf,
    uint64_t* key_workspace,
    void* stream
);

uint64_t dspark_markov_select_workspace_bytes(int32_t n_tokens);

// Quantize `x` [n_tokens][dim] f32 into 36-byte Q8_1 blocks ([n_tokens][dim/32] Q81)
// in the exact layout the NVFP4 MoE kernels stage. dim must be a multiple of 32.
int32_t dspark_quantize_q8_1_f32(
    const float* x,
    void* out,
    int32_t n_tokens,
    int32_t dim,
    void* stream
);

// out[t][i] = sh_out[t][i] + sum_j rw[t*k+j] * moe_d[(t*k+j)][i].
int32_t dspark_moe_combine_f32(
    const float* moe_d,
    const float* rw,
    const float* sh_out,
    int32_t n_tokens,
    int32_t k,
    int32_t n_out,
    float* out,
    void* stream
);

// ---- Fused DSpark hidden-state tap (Basalt k_hc_mean) -----------------------------------------
// x is [rows][4][n_embd] f32 (four mHC residual streams per row). For each
// row r and column i, writes out[r*out_stride + target_slot*n_embd + i] =
// (x[r][0][i] + x[r][1][i] + x[r][2][i] + x[r][3][i]) * 0.25f. One kernel per
// target layer replaces the temporary collapse plus per-row D2D copy loop.
int32_t barbatos_dspark_tap_hc_mean_f32(
    const float* x_4streams,
    int32_t rows,
    int32_t n_embd,
    float* out_tap,
    int32_t out_stride_floats,
    int32_t target_slot,
    void* stream
);

// ---- Host reference decode (parity tests; no GPU required) -------------------------------------

// Decodes a packed NVFP4 matrix [rows][cols/64][36] with its global scale into
// out_f32 [rows][cols]. Returns 0 on success, 1 on invalid arguments.
int32_t dspark_nvfp4_decode_matrix_f32(
    const void* packed,
    int32_t rows,
    int32_t cols,
    float global_scale,
    float* out_f32
);

#ifdef __cplusplus
}
#endif
