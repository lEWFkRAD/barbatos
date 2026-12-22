#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Qwen3-Embedding encode-only kernels (MOD-1075). All activations are F32;
// positions are the row indices of a single sequence (position = row).

// Per-head RMSNorm (q_norm / k_norm over head_dim) + rotate-half RoPE, in
// place. x layout: [rows, heads * head_dim]. Launch twice (Q and K) with the
// matching head count and norm weight. theta is the RoPE base (1e6).
int32_t barbatos_qwen3_qk_norm_rope_f32(
    float* x,
    const float* norm_w,
    int32_t rows,
    int32_t heads,
    int32_t head_dim,
    float eps,
    double theta,
    void* stream);

// [rows, heads*head_dim] -> [heads, rows, head_dim]
int32_t barbatos_qwen3_split_heads_f32(
    const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream);

// [heads, rows, head_dim] -> [rows, heads*head_dim]
int32_t barbatos_qwen3_merge_heads_f32(
    const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream);

// Transpose a [rows, cols] matrix into [cols, rows].
int32_t barbatos_qwen3_transpose_f32(
    const float* x, float* out, int32_t rows, int32_t cols, void* stream);

// In-place causal softmax over scores [heads, rows, rows] (q_len == kv_len):
// out-of-causal-range entries (col > row) become 0; scale multiplies logits.
int32_t barbatos_qwen3_causal_softmax_f32(
    float* scores, int32_t heads, int32_t rows, float scale, void* stream);

// out[i] = silu(gate[i]) * up[i] over rows * n_ff elements.
int32_t barbatos_qwen3_swiglu_f32(
    const float* gate, const float* up, float* out, int32_t n, void* stream);

#ifdef __cplusplus
}
#endif
