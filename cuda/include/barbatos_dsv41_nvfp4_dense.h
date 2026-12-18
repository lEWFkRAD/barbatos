// barbatos_dsv41_nvfp4_dense.h - Native Blackwell NVFP4 dense-layer kernels for
// DeepSeek-V4.1-Flash.
//
// Self-contained CUDA module (no Basalt or Barbatos header dependency). The weight
// format is byte-for-byte identical to tools/pack_deepseek41_basalt.py::nvfp4_matrix()
// and the verified dsv41_dspark.cu NVFP4 decoder:
//
//   64-value / 36-byte blocks, row-major [rows][cols/64][36]:
//     bytes 0..3  : four positive UE4M3 subblock scales (one per 16-value subblock)
//     bytes 4..35 : 32 code bytes; byte 4 + 8*s + j has low nibble = value[16*s + j]
//                   and high nibble = value[16*s + j + 8]
//   E2M1 nibble magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}; bit 3 is the sign.
//   value = E2M1(nibble) * UE4M3(scale) * global_scale.
//   The single f32 global_scale per matrix is passed by value.
//
// Activations are GGML block_q8_1 rows: 36 bytes per 32 values
//   { fp16 d, fp16 sum, 32 int8 q } (fp16 d is the per-block scale).
//
// All kernels are strict IEEE FP32 (never compiled with --use_fast_math) and use
// the exact duplicated-E2M1 dp4a math verified in dsv41_dspark.cu.
//
// Entry points return 0 on success, 1 on an invalid argument, or a positive
// cudaError_t from the last launch. `stream` may be any cudaStream_t (cast to void*).

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BARBATOS_NVFP4_DENSE_BLOCK_ELEMS 64
#define BARBATOS_NVFP4_DENSE_BLOCK_BYTES 36
#define BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_ELEMS 32
#define BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_BYTES 36
#define BARBATOS_NVFP4_DENSE_MAX_IN_DIM 8192

#define DSV41_NVFP4_OK 0
#define DSV41_NVFP4_ERR_ARG 1

// Dense GEMM: out_f32[rows, out_dim] = W_nvfp4[out_dim, in_dim] * dequant(x_q8_1_36b[rows, in_dim])
//   w_nvfp4 : [out_dim][in_dim/64 * 36] bytes
//   x_q8_1_36b : [rows][in_dim/32 * 36] bytes (block_q8_1)
// Geometry: in_dim multiple of 64 and <= 8192 (solo vector path requires
// in_dim % 256 == 0; the tiled fallback handles every multiple of 64).
int32_t dsv41_nvfp4_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
);

// Grouped low-rank attention output-A projection (o_groups = 8):
//   wo_a_nvfp4 : [8*1024][4096/64*36] bytes, flattened row-major [8][1024][4096]
//   attn       : [rows][8*4096] f32; group g slice quantized in shared memory once per CTA
//   oa         : [rows][8*1024] f32
int32_t dsv41_nvfp4_attn_out_grouped_a_f32(
    const float* attn,
    const void* wo_a_nvfp4,
    float w_gscale,
    float* oa,
    int32_t rows,
    void* stream
);

// Fused Gate + Up + ClampedSwiGLU over NVFP4 shared-expert weights:
//   gv = fminf(gate, clamp_limit); uv = fminf(fmaxf(up, -clamp_limit), clamp_limit);
//   out[r, o] = (gv / (1 + expf(-gv))) * uv
//   w_gate_nvfp4 / w_up_nvfp4 : [out_dim][in_dim/64 * 36] bytes
//   x_q8_1_36b                : [rows][in_dim/32 * 36] bytes
//   out_f32                   : [rows][out_dim] f32
int32_t dsv41_nvfp4_swiglu_f32(
    const void* w_gate_nvfp4,
    float g_gscale,
    const void* w_up_nvfp4,
    float u_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    float clamp_limit,
    void* stream
);

// Quantize x_f32[rows, dim] into 36-byte GGML block_q8_1 rows:
//   dst[rows][dim/32][36] = { fp16 d, fp16 sum, 32 int8 qs }, d = amax / 127.
// dim must be a multiple of 32.
int32_t dsv41_quantize_q8_1_36b_f32(
    const float* x_f32,
    void* x_q8_1_36b,
    int32_t rows,
    int32_t dim,
    void* stream
);

// ---- Host-only reference functions (no GPU required) -------------------------------------------

// Decodes one row of a packed NVFP4 matrix [rows][cols/64][36] with its global scale
// into out_f32[cols]. Exact match for Rust `nvfp4_dequant_row`.
int32_t dsv41_nvfp4_dequant_row_f32(
    const void* packed,
    int32_t rows,
    int32_t cols,
    int32_t row,
    float global_scale,
    float* out_f32
);

// Host emulation of the kernel's duplicated-E2M1 dp4a GEMM math (parity tests; no GPU required).
int32_t dsv41_nvfp4_host_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
);

#ifdef __cplusplus
}
#endif
