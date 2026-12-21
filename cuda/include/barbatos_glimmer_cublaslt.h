// barbatos_glimmer_cublaslt.h - Native Blackwell SM 12.0 cublasLt NVFP4 W4A4 engine
// for Muse Glimmer 1.5 30B on Barbatos.
//
// Replaces the custom NVFP4 dense GEMM with native SM 12.0 FP4 Tensor Core GEMMs via
// cublasLt `CUDA_R_4F_E2M1` + `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` (measured
// 1,851 TFLOPS at 8192^3 on RTX PRO 6000 Blackwell, hw_ceilings.txt).
//
// 100% CUDA Graph capture safe:
//   * every (rows, out_dim, in_dim, out_bf16) bucket is prewarmed BEFORE capture
//     (`barbatos_glimmer_lt_prewarm`); inside capture no heap allocation, no
//     cublasLt heuristic query and no host synchronization ever happens;
//   * the per-matrix global scale is passed to cublasLt through DEVICE pointers
//     (`CUBLASLT_POINTER_MODE_DEVICE` alpha = d_alpha_tmp, beta = device zero), so
//     quantize -> GEMM never reads a scale back to the host;
//   * `cudaMemsetAsync` + kernels only inside capture (all capturable).
//
// Weight format conversion (load time only):
//   input  : Barbatos 36-byte split-half blocks [out_dim][in_dim/64][36]
//            bytes 0..3 = 4 UE4M3 subblock scales (one per 16 values);
//            byte 4 + 8*sb + j : lo nibble = val[16*sb + j], hi nibble = val[16*sb + j + 8]
//   output : linear E2M1 codes  [out_dim, in_dim/2]  (byte t: lo = val[2t], hi = val[2t+1])
//            128x4 swizzled UE4M3 block scales
//            [round_up(out_dim,128) * round_up(in_dim/16,4)] bytes
//
// Swizzled block-scale layout (NVIDIA SfAtom 128x4 tile, shared by cuBLASLt and
// CUTLASS SM100 block-scaled MMA; verified against cutlass/quack packer):
//   logical scale matrix is [MN = out_dim (or rows), SFK = K/16]
//   tile_r = r / 128, tile_k = kb / 4, r_in = r % 128, r_32 = r_in % 32,
//   r_4 = r_in / 32, k_4 = kb % 4, num_k_tiles = SFK_pad / 4
//   offset = ((tile_r * num_k_tiles + tile_k) * 512) + (r_32 * 16) + (r_4 * 4) + k_4
//   Total bytes = round_up(MN,128) * round_up(SFK,4); padding entries are 0.
//
// NVFP4 global-scale convention (both weights and activations):
//   value = E2M1(nibble) * UE4M3(block_scale) * global_scale
//   activations (dynamic): global_scale = tensor_amax / (6.0 * 448.0) = tensor_amax / 2688.0
//                          block_scale   = UE4M3(clamp(block_amax / (6.0 * global_scale),
//                                                    2^-9, 448.0))
//   activations (static, ModelOpt calibrated): Meta's `*.input_scale` (`meta.mlp_input_scales`
//                in the .basalt pack) IS `global_scale` directly, stored as
//                `calibrated_amax / 2688.0` -- the same reciprocal unit as `weight_scale_2`
//                (verified in the shipped NVFP4 safetensors + .basalt pack: e.g. layer 0
//                gate_proj input_scale = 0.0455729179 == 122.5 / 2688 exactly; .basalt
//                meta.mlp_input_scales matches `*.input_scale` bit-for-bit). Pass it as
//                `static_a_gscale > 0.0f` for single-pass quantization.
//   GEMM result = alpha * sum_k(dequant_A * dequant_B), alpha = a_gscale * w_gscale
//                computed on the GPU into d_alpha_tmp (device pointer alpha).
//
// All entry points are `extern "C"` and return `int32_t`:
//    0   BARBATOS_GLIMMER_LT_OK
//   -1   BARBATOS_GLIMMER_LT_ERR_ARG             invalid argument (nothing launched)
//   -2   BARBATOS_GLIMMER_LT_ERR_NOT_PREWARMED   GEMM bucket used inside graph capture
//                                                without a prior prewarm() outside capture
//   -3   BARBATOS_GLIMMER_LT_ERR_CUBLAS          cublasLt returned an error
//   -4   BARBATOS_GLIMMER_LT_ERR_CUDA            CUDA error (launch / allocation)

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BARBATOS_GLIMMER_LT_OK 0
#define BARBATOS_GLIMMER_LT_ERR_ARG (-1)
#define BARBATOS_GLIMMER_LT_ERR_NOT_PREWARMED (-2)
#define BARBATOS_GLIMMER_LT_ERR_CUBLAS (-3)
#define BARBATOS_GLIMMER_LT_ERR_CUDA (-4)

// Maximum rows/cols for a single GEMM bucket (sanity bounds).
#define BARBATOS_GLIMMER_LT_MAX_DIM 262144
#define BARBATOS_GLIMMER_LT_DEFAULT_WORKSPACE_BYTES (128ull << 20)

typedef struct BarbatosGlimmerLtCtx BarbatosGlimmerLtCtx;

// ---- 1. Context ------------------------------------------------------------------------------

// Creates a cublasLt handle, preallocated device workspace (`workspace_bytes`, 0 selects the
// default 64 MiB), a device zero scalar (beta) and an internal alpha slot. Warms the cuBLASLt
// NVFP4 path once eagerly so later graph-captured launches need no internal initialization.
// Returns NULL on failure.
BarbatosGlimmerLtCtx* barbatos_glimmer_lt_create(size_t workspace_bytes);

// Destroys the context (plans, per-plan temporary buffers, workspace and handle).
void barbatos_glimmer_lt_destroy(BarbatosGlimmerLtCtx* ctx);

// Builds and caches the cublasLt descriptors / layouts / heuristic algorithm for the bucket
// (rows, out_dim, in_dim, out_bf16). MUST be called for every bucket the engine will execute
// inside a CUDA Graph BEFORE capture begins. Idempotent. `out_bf16` is 0 (out_f32) or 1
// (out_bf16). Returns 0 on success.
int32_t barbatos_glimmer_lt_prewarm(
    BarbatosGlimmerLtCtx* ctx,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t out_bf16);

// Prewarms a BF16xBF16->F32 cublasLt Tensor Core GEMM bucket (for DFlash-2 conv
// kernel projections and rank-256 selector). Call before CUDA Graph capture.
int32_t barbatos_glimmer_lt_bf16_prewarm(
    BarbatosGlimmerLtCtx* ctx,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim);

// Converts x_f32 [rows, in_dim] -> x_bf16_scratch [rows, in_dim] BF16, then computes
// out_f32[rows, out_dim] = x_bf16 @ w_bf16[out_dim, in_dim]^T via BF16 Tensor Cores.
int32_t barbatos_glimmer_lt_bf16_gemm_f32(
    BarbatosGlimmerLtCtx* ctx,
    const uint16_t* w_bf16,
    const float* x_f32,
    uint16_t* x_bf16_scratch,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

// ---- 2. Weight conversion (load time) ---------------------------------------------------------

// Linear E2M1 code bytes needed for a converted [out_dim, in_dim] weight: out_dim * (in_dim / 2).
size_t barbatos_glimmer_lt_weight_codes_bytes(int32_t out_dim, int32_t in_dim);

// Swizzled UE4M3 scale bytes: round_up(out_dim, 128) * round_up(in_dim / 16, 4).
size_t barbatos_glimmer_lt_weight_scales_bytes(int32_t out_dim, int32_t in_dim);

// Converts Barbatos 36-byte split-half blocks [out_dim][in_dim/64][36] into:
//   dst_codes           [out_dim, in_dim/2] linear E2M1 (lo = even k, hi = odd k)
//   dst_swizzled_scales 128x4 swizzled UE4M3 scales (padding rows/k-blocks zeroed)
// Requires in_dim > 0, in_dim % 64 == 0, out_dim > 0. Runs entirely on `stream` (async).
int32_t barbatos_glimmer_lt_convert_weight(
    const void* w_36b_nvfp4,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

// ---- 3. Activation quantization (CUDA-Graph safe, zero host sync) ------------------------------

// Canonical activation scratch layout for `max_rows` rows and `max_k` columns (max_k % 16 == 0,
// use the largest in_dim / out_dim that will share this scratch):
//   [codes      : max_rows * max_k / 2 bytes]
//   [scales     : round_up(max_rows,128) * round_up(max_k/16,4) bytes]   (128x4 swizzled)
//   [gscale pair: 2 floats]  [0] = final a_gscale, [1] = internal amax temp
//   [alpha      : 1 float]   device alpha = a_gscale * w_gscale
//   [bf16 tmp   : max_rows * max_k * 2 bytes]  (optional BF16 output temp)
// Each region is 256-byte aligned.
size_t barbatos_glimmer_lt_act_scratch_bytes(int32_t max_rows, int32_t max_k);

// Returns the byte offsets of the canonical scratch regions (any output pointer may be NULL).
// `offsets[0]`=codes, `offsets[1]`=scales, `offsets[2]`=gscale pair, `offsets[3]`=alpha,
// `offsets[4]`=bf16 temp.
void barbatos_glimmer_lt_scratch_layout(
    int32_t max_rows,
    int32_t max_k,
    size_t* codes_off,
    size_t* scales_off,
    size_t* gscale_off,
    size_t* alpha_off,
    size_t* bf16_off);

// Quantizes f32 activations x_f32 [rows, k] (k % 64 == 0) to NVFP4:
//   dst_codes           [rows, k/2] linear E2M1
//   dst_swizzled_scales [round_up(rows,128) * k/16] 128x4 swizzled UE4M3 (padding rows zeroed)
//   dst_a_gscale_dev    MUST point to 2 device floats (e.g. scratch gscale pair):
//                       on return [0] = amax / (6*448), [1] = scratch.
// Zero host synchronization; fully CUDA-Graph capturable.
int32_t barbatos_glimmer_lt_quant_f32(
    const float* x_f32,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_a_gscale_dev,
    int32_t rows,
    int32_t k,
    void* stream);

// Fused SwiGLU + NVFP4 quantize from the F32 output of a fused GateUp GEMM:
//   gate_up_f32 [rows, 2*n_ff]: columns [0..n_ff) = gate, [n_ff..2*n_ff) = up;
//   m = silu(gate) * up computed in registers (no [rows, n_ff] FP32 intermediate write).
// Writes dst_codes [rows, n_ff/2], dst_swizzled_scales (128x4) and dst_gscale_dev (2 floats).
// n_ff % 64 == 0. Zero host sync, CUDA-Graph safe.
int32_t barbatos_glimmer_lt_swiglu_quant_f32(
    const float* gate_up_f32,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream);

// Same as barbatos_glimmer_lt_swiglu_quant_f32 but reads BF16 GateUp output
// ([rows, 2*n_ff] bfloat16) - pairs with barbatos_glimmer_lt_gemm_prequant_bf16.
int32_t barbatos_glimmer_lt_swiglu_quant_bf16(
    const void* gate_up_bf16,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream);

// Fused RMSNorm + NVFP4 quantize from raw F32 hidden states x_f32 [rows, k]:
//     y[row, j] = (x[row, j] * rsqrt(mean_j(x[row, j]^2) + eps)) * norm_w_f32[j]
// `norm_w_f32` is the EFFECTIVE norm weight (a pre-shifted `1.0 + w` is the caller's job);
// it is multiplied directly. Writes dst_codes [rows, k/2], dst_swizzled_scales (128x4,
// padded rows zeroed inline) and dst_a_gscale_dev (>= 2 device floats: [0] = a_gscale,
// [1] = amax scratch or 0.0f).
//   static_a_gscale > 0.0f  (Meta `input_scale` = calibrated_amax / 2688.0):
//       ONE kernel launch, ONE global read of x (resident in SMEM for k <= 12288),
//       NO x_norm write/read, NO amax pass, NO cudaMemsetAsync. dst_a_gscale_dev[0] is
//       written with static_a_gscale. `x_norm_scratch_opt` is ignored (may be NULL).
//   static_a_gscale <= 0.0f (dynamic tensor amax):
//       Launch 0 resets the pair, Launch 1 writes RMSNorm y to `x_norm_scratch_opt`
//       (REQUIRED, rows*k floats) while atomicMax-ing |y| into dst_a_gscale_dev[1],
//       Launch 2 quantizes x_norm_scratch_opt (padding zero inline, NO memset);
//       dst_a_gscale_dev[0] = amax / 2688.0.
// k % 64 == 0. Zero host sync; fully CUDA-Graph capturable.
int32_t barbatos_glimmer_lt_rmsnorm_quant_f32(
    const float* x_f32,
    const float* norm_w_f32,
    float eps,
    float static_a_gscale,
    float* x_norm_scratch_opt,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_a_gscale_dev,
    int32_t rows,
    int32_t k,
    void* stream);

// SwiGLU + NVFP4 quantize from BF16 GateUp output [rows, 2*n_ff] with a calibrated static
// MLP input scale (`meta.mlp_input_scales[tensor]`, i.e. Meta `input_scale` =
// calibrated_amax / 2688.0):
//   static_a_gscale > 0.0f: ONE kernel launch reads gate_up EXACTLY ONCE, computes
//       silu(gate) * up in registers, quantizes 16-element blocks with gscale =
//       static_a_gscale (block scale clamped to [2^-9, 448.0], E2M1 clamped to [-6, 6]),
//       zeroes padded-row scales inline, and writes dst_gscale_dev[0] = static_a_gscale
//       (and [1] = 0.0f). No amax pass, no cudaMemsetAsync.
//   static_a_gscale <= 0.0f: delegates to barbatos_glimmer_lt_swiglu_quant_bf16 (dynamic,
//       memset-free).
// dst_gscale_dev MUST point to >= 2 device floats. n_ff % 64 == 0. Zero host sync,
// CUDA-Graph capturable.
int32_t barbatos_glimmer_lt_swiglu_quant_bf16_ex(
    const void* gate_up_bf16,
    float static_a_gscale,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream);

// Fused BF16 sublayer post-processing + next-sublayer RMSNorm + NVFP4 quantize in ONE
// shared-memory pass (pairs with a BF16 cublasLt O_proj / Down output):
//   1. load sublayer_bf16 [rows, k] -> FP32 SMEM, apply rank-0/1/2 ablation (exact same math
//      as barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32);
//   2. inv_post = 1 / sqrt(mean(y^2) + post_eps);
//      residual_inout_f32[row, j] += y[j] * inv_post * post_norm_w_f32[j]  (IN-PLACE), and
//      the updated residual x_new is kept in SMEM (ZERO global re-read);
//   3. inv_next = rsqrt(mean(x_new^2) + next_eps);
//      y_next[j] = (x_new[j] * inv_next) * next_norm_w_f32[j];
//   4. static_next_gscale > 0.0f: ONE kernel launch total, quantizes y_next directly from
//      SMEM to dst_codes [rows, k/2] + 128x4 swizzled UE4M3 dst_swizzled_scales (padded rows
//      zeroed inline, no cudaMemsetAsync) and writes dst_a_gscale_dev[0] = static_next_gscale
//      ([1] = 0.0f). x_norm_scratch_opt is ignored (may be NULL).
//      static_next_gscale <= 0.0f: dynamic tensor amax; writes y_next to x_norm_scratch_opt
//      (REQUIRED, rows*k floats) with fused atomicMax of |y_next| into dst_a_gscale_dev[1],
//      then quantizes via k_lt_quant_f32; dst_a_gscale_dev[0] = amax / 2688.0.
// Ablate_rank must be 0, 1 or 2 (NULL ablate_v/s with rank > 0 is treated as rank 0).
// Requires k % 64 == 0, k <= 12288, 8-byte aligned sublayer_bf16, 16-byte aligned norm/residual
// vectors. Outputs (residual_inout_f32, codes, scales, gscale) are bit-identical to
// post_ablate_rmsnorm_add_bf16_in_f32 -> lt_rmsnorm_quant_f32. Zero host sync; CUDA-Graph safe.
int32_t barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
    const void* sublayer_bf16,
    const float* post_norm_w_f32,
    const float* ablate_v_f32,
    const float* ablate_s_f32,
    int32_t ablate_rank,
    float post_eps,
    float* residual_inout_f32,
    const float* next_norm_w_f32,
    float next_eps,
    float static_next_gscale,
    float* x_norm_scratch_opt,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_a_gscale_dev,
    int32_t rows,
    int32_t k,
    void* stream);

// ---- 4. GEMM entry points (CUDA-Graph safe) ----------------------------------------------------

// C[M, N] = alpha * B[N, K] * A[K, M]^T style row-major GEMM:
//   out[row, n] = (a_gscale * w_gscale) * sum_k dequant(x[row, k]) * dequant(w[n, k])
// using pre-quantized NVFP4 operands (codes linear, scales 128x4 swizzled):
//   w_codes  [out_dim, in_dim/2]          w_scales     [round_up(out_dim,128) * round_up(in_dim/16,4)]
//   x_codes  [rows, in_dim/2]             x_scales     [round_up(rows,128) * round_up(in_dim/16,4)]
//   w_gscale             host float weight global scale (metadata, weight_scale_2)
//   x_gscale_dev         device float[2]  from quantizer ([0] = a_gscale)
//   d_alpha_tmp          device float[1]  alpha = x_gscale_dev[0] * w_gscale is computed on GPU;
//                        if NULL the context-internal alpha slot is used (single-stream only).
// out_f32 / out_bf16 are row-major [rows, out_dim].
// The bucket (rows, out_dim, in_dim, out_bf16) MUST have been prewarmed before CUDA Graph
// capture; outside capture a missing plan is created lazily.
// Returns 0 on success, -2 if a missing plan is used during capture, -3/-4 on errors.
int32_t barbatos_glimmer_lt_gemm_prequant_f32(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const uint8_t* x_codes,
    const uint8_t* x_scales,
    const float* x_gscale_dev,
    float* out_f32,
    float* d_alpha_tmp,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

int32_t barbatos_glimmer_lt_gemm_prequant_bf16(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const uint8_t* x_codes,
    const uint8_t* x_scales,
    const float* x_gscale_dev,
    void* out_bf16,
    float* d_alpha_tmp,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

// Convenience: quantize x_f32 [rows, in_dim] then run the prequant GEMM.
// `scratch` MUST be laid out for exactly (rows, in_dim):
//   barbatos_glimmer_lt_act_scratch_bytes(rows, in_dim) bytes at least.
int32_t barbatos_glimmer_lt_gemm_f32(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const float* x_f32,
    float* out_f32,
    void* scratch,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

int32_t barbatos_glimmer_lt_gemm_bf16(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const float* x_f32,
    void* out_bf16,
    void* scratch,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream);

#ifdef __cplusplus
}
#endif
