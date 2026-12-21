// glimmer_cublaslt.cu - Native Blackwell SM 12.0 cublasLt NVFP4 W4A4 engine.
// See barbatos_glimmer_cublaslt.h for the full contract, scale layout and graph-safety notes.

#include "barbatos_glimmer_cublaslt.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include "barbatos_pdl.cuh"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <sys/stat.h>

// ================================================================================================
// Small host/device helpers
// ================================================================================================

static __host__ __device__ __forceinline__ int32_t lt_round_up_i32(int32_t x, int32_t a) {
    return ((x + a - 1) / a) * a;
}

static __host__ __device__ __forceinline__ size_t lt_align256(size_t x) {
    return (x + 255u) & ~(size_t)255u;
}

// 128x4 swizzled block-scale offset (NVIDIA SfAtom layout shared by CUTLASS SM100 and cuBLASLt).
// Logical scale matrix is [MN, SFK] with SFK = K/16 (padded to a multiple of 4).
static __host__ __device__ __forceinline__ size_t lt_scale_offset(int32_t mn, int32_t kb, int32_t sfk_pad) {
    const int32_t num_k_tiles = sfk_pad >> 2;
    const int32_t tile_r = mn >> 7;
    const int32_t tile_k = kb >> 2;
    const int32_t r_in = mn & 127;
    const int32_t r_32 = r_in & 31;
    const int32_t r_4 = r_in >> 5;
    const int32_t k_4 = kb & 3;
    return ((size_t)(tile_r * num_k_tiles + tile_k) * 512u) +
           (size_t)(r_32 * 16 + r_4 * 4 + k_4);
}

// ================================================================================================
// Device code
// ================================================================================================

__device__ __forceinline__ uint8_t lt_cvt_ue4m3(float v) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return (uint8_t)s;
}

__device__ __forceinline__ float lt_ue4m3_to_f32(uint8_t b) {
    const uint32_t e = (uint32_t)(b >> 3) & 0xFu;
    const uint32_t m = (uint32_t)(b & 7u);
    if (e == 0u) return (float)m * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void lt_atomic_max_f32(float* addr, float v) {
    if (v > 0.0f) {
        atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(v));
    }
}

__device__ __forceinline__ float lt_silu(float g) {
    return g / (1.0f + expf(-g));
}

__device__ __forceinline__ void lt_unpack_bf16x2(uint32_t p, float& lo, float& hi) {
    lo = __uint_as_float(p << 16);
    hi = __uint_as_float(p & 0xFFFF0000u);
}

// Block-wide (256-thread) max reduction + single atomicMax into *slot.
__device__ __forceinline__ void lt_block_reduce_amax(float m, float* slot) {
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    }
    __shared__ float sh[32];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    if (lane == 0) sh[wid] = m;
    __syncthreads();
    const int nwarps = (int)(blockDim.x >> 5);
    if (wid == 0) {
        m = (lane < nwarps) ? sh[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        }
        if (lane == 0) lt_atomic_max_f32(slot, m);
    }
}

// Block-wide (256-thread) sum reduction (deterministic ordering: used identically by both
// the static and dynamic fused RMSNorm kernels so their inv_rms bits match exactly).
__device__ __forceinline__ float lt_block_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    __shared__ float sh[32];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = (int)(blockDim.x >> 5);
        v = (lane < nwarps) ? sh[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

// ModelOpt NVFP4 block-scale encoding for one 16-element block:
//   block_scale = UE4M3(clamp(bmax / (6 * gscale), 2^-9, 448.0))
// `inv` is the E2M1 pre-scale 1 / (dequant(block_scale) * gscale) so quantized values land
// in [-6, 6]. Returns 0 for an all-zero block (or gscale <= 0).
__device__ __forceinline__ uint8_t lt_quant_block_scale(float bmax, float gscale, float& inv) {
    inv = 0.0f;
    if (bmax <= 0.0f || gscale <= 0.0f) return 0u;
    float sb_f = bmax / (6.0f * gscale);
    const float k_min = 1.0f / 512.0f;  // 2^-9, smallest positive E4M3 subnormal
    if (sb_f < k_min) sb_f = k_min;
    if (sb_f > 448.0f) sb_f = 448.0f;
    const uint8_t sb = lt_cvt_ue4m3(sb_f);
    const float sb_dec = lt_ue4m3_to_f32(sb);
    if (sb_dec > 0.0f) inv = 1.0f / (sb_dec * gscale);
    return sb;
}

// Quantizes 16 values in registers to linear E2M1 codes (8 bytes) + 128x4 swizzled UE4M3
// scale using an explicit global scale `gscale` (activations: amax/2688 or Meta input_scale).
__device__ __forceinline__ void lt_quant_store16_gscale(
    const float v[16],
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    int32_t row,
    int32_t kb,
    int32_t k,
    float gscale) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    float inv = 0.0f;
    const uint8_t sb = lt_quant_block_scale(bmax, gscale, inv);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        float a = v[2 * t] * inv;
        float b = v[2 * t + 1] * inv;
        a = fminf(fmaxf(a, -6.0f), 6.0f);
        b = fminf(fmaxf(b, -6.0f), 6.0f);
        const float2 p = make_float2(a, b);
        const uint32_t byte = (uint32_t)__nv_cvt_float2_to_fp4x2(p, __NV_E2M1, cudaRoundNearest);
        if (t < 4) w0 |= (byte & 0xFFu) << (8 * t);
        else w1 |= (byte & 0xFFu) << (8 * (t - 4));
    }
    uint8_t* dst = codes + (int64_t)row * (int64_t)(k >> 1) + ((int64_t)kb << 3);
    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    const int32_t sfk_pad = k >> 4;  // k % 64 == 0 -> already a multiple of 4
    scales[lt_scale_offset(row, kb, sfk_pad)] = sb;
}

// Dynamic wrapper: `amax` is the global tensor amax, `gpair` is the 2-float pair
// ([0] = a_gscale, [1] = amax temp).
__device__ __forceinline__ void lt_quant_store16(
    const float v[16],
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    int32_t row,
    int32_t kb,
    int32_t k,
    float amax,
    float* __restrict__ gpair,
    bool write_gscale) {
    const float gscale = amax * (1.0f / 2688.0f);
    lt_quant_store16_gscale(v, codes, scales, row, kb, k, gscale);
    if (write_gscale && gpair) gpair[0] = gscale;
}

// Zeroes one padded-row swizzled scale byte (inline padding, replaces cudaMemsetAsync).
__device__ __forceinline__ void lt_zero_scale_byte(
    uint8_t* __restrict__ scales, int32_t row, int32_t kb, int32_t k) {
    scales[lt_scale_offset(row, kb, k >> 4)] = 0u;
}

// ---- scalar resets -----------------------------------------------------------------------------

__global__ void k_lt_reset_pair(float* g) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        g[0] = 0.0f;
        g[1] = 0.0f;
    }
}

__global__ void k_lt_alpha(float* d_alpha, const float* x_gscale_dev, float w_gscale) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_alpha[0] = x_gscale_dev[0] * w_gscale;
    }
}

// ---- activation amax (F32) ---------------------------------------------------------------------

__global__ void k_lt_amax_f32(const float* __restrict__ x, int64_t n4, float* __restrict__ slot) {
    float m = 0.0f;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    for (; i < n4; i += stride) {
        const float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lt_block_reduce_amax(m, slot);
}

// ---- activation quantize (F32 -> NVFP4) --------------------------------------------------------

__global__ void k_lt_quant_f32(
    const float* __restrict__ x,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    int32_t rows,
    int32_t k) {
    const int32_t nkb = k >> 4;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * nkb;
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total) return;
    const int32_t row = (int32_t)(bi / nkb);
    const int32_t kb = (int32_t)(bi % nkb);
    if (row >= rows) {
        lt_zero_scale_byte(scales, row, kb, k);
        return;
    }
    const float* src = x + (int64_t)row * (int64_t)k + ((int64_t)kb << 4);
    const float4 a = reinterpret_cast<const float4*>(src)[0];
    const float4 b = reinterpret_cast<const float4*>(src)[1];
    const float4 c = reinterpret_cast<const float4*>(src)[2];
    const float4 d = reinterpret_cast<const float4*>(src)[3];
    const float v[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                         c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
    const float amax = gpair[1];
    lt_quant_store16(v, codes, scales, row, kb, k, amax, gpair, bi == 0);
}

// ---- fused SwiGLU amax / quantize --------------------------------------------------------------

__global__ void k_lt_swiglu_amax_f32(
    const float* __restrict__ gate_up, int64_t rows, int32_t n_ff, float* __restrict__ slot) {
    const int32_t cols4 = n_ff >> 2;
    const int64_t total4 = rows * (int64_t)cols4;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float m = 0.0f;
    for (; i < total4; i += stride) {
        const int64_t row = i / cols4;
        const int64_t col4 = i % cols4;
        const float* g = gate_up + row * (int64_t)(2 * n_ff) + (col4 << 2);
        const float* u = g + n_ff;
        const float4 gv = *reinterpret_cast<const float4*>(g);
        const float4 uv = *reinterpret_cast<const float4*>(u);
        m = fmaxf(m, fabsf(lt_silu(gv.x) * uv.x));
        m = fmaxf(m, fabsf(lt_silu(gv.y) * uv.y));
        m = fmaxf(m, fabsf(lt_silu(gv.z) * uv.z));
        m = fmaxf(m, fabsf(lt_silu(gv.w) * uv.w));
    }
    lt_block_reduce_amax(m, slot);
}

__global__ void k_lt_swiglu_amax_bf16(
    const uint16_t* __restrict__ gate_up, int64_t rows, int32_t n_ff, float* __restrict__ slot) {
    const int32_t cols4 = n_ff >> 2;
    const int64_t total4 = rows * (int64_t)cols4;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float m = 0.0f;
    for (; i < total4; i += stride) {
        const int64_t row = i / cols4;
        const int64_t col4 = i % cols4;
        const uint16_t* gp = gate_up + row * (int64_t)(2 * n_ff) + (col4 << 2);
        const uint2 gv = *reinterpret_cast<const uint2*>(gp);
        const uint2 uv = *reinterpret_cast<const uint2*>(gp + n_ff);
        float g0, g1, g2, g3, u0, u1, u2, u3;
        lt_unpack_bf16x2(gv.x, g0, g1);
        lt_unpack_bf16x2(gv.y, g2, g3);
        lt_unpack_bf16x2(uv.x, u0, u1);
        lt_unpack_bf16x2(uv.y, u2, u3);
        m = fmaxf(m, fabsf(lt_silu(g0) * u0));
        m = fmaxf(m, fabsf(lt_silu(g1) * u1));
        m = fmaxf(m, fabsf(lt_silu(g2) * u2));
        m = fmaxf(m, fabsf(lt_silu(g3) * u3));
    }
    lt_block_reduce_amax(m, slot);
}

__global__ void k_lt_swiglu_quant_f32(
    const float* __restrict__ gate_up,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    int32_t rows,
    int32_t n_ff) {
    const int32_t nkb = n_ff >> 4;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * nkb;
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total) return;
    const int32_t row = (int32_t)(bi / nkb);
    const int32_t kb = (int32_t)(bi % nkb);
    if (row >= rows) {
        lt_zero_scale_byte(scales, row, kb, n_ff);
        return;
    }
    const float* g = gate_up + (int64_t)row * (int64_t)(2 * n_ff) + ((int64_t)kb << 4);
    const float* u = g + n_ff;
    const float4 ga = reinterpret_cast<const float4*>(g)[0];
    const float4 gb = reinterpret_cast<const float4*>(g)[1];
    const float4 gc = reinterpret_cast<const float4*>(g)[2];
    const float4 gd = reinterpret_cast<const float4*>(g)[3];
    const float4 ua = reinterpret_cast<const float4*>(u)[0];
    const float4 ub = reinterpret_cast<const float4*>(u)[1];
    const float4 uc = reinterpret_cast<const float4*>(u)[2];
    const float4 ud = reinterpret_cast<const float4*>(u)[3];
    const float v[16] = {
        lt_silu(ga.x) * ua.x, lt_silu(ga.y) * ua.y, lt_silu(ga.z) * ua.z, lt_silu(ga.w) * ua.w,
        lt_silu(gb.x) * ub.x, lt_silu(gb.y) * ub.y, lt_silu(gb.z) * ub.z, lt_silu(gb.w) * ub.w,
        lt_silu(gc.x) * uc.x, lt_silu(gc.y) * uc.y, lt_silu(gc.z) * uc.z, lt_silu(gc.w) * uc.w,
        lt_silu(gd.x) * ud.x, lt_silu(gd.y) * ud.y, lt_silu(gd.z) * ud.z, lt_silu(gd.w) * ud.w};
    const float amax = gpair[1];
    lt_quant_store16(v, codes, scales, row, kb, n_ff, amax, gpair, bi == 0);
}

__global__ void k_lt_swiglu_quant_bf16(
    const uint16_t* __restrict__ gate_up,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    int32_t rows,
    int32_t n_ff) {
    const int32_t nkb = n_ff >> 4;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * nkb;
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total) return;
    const int32_t row = (int32_t)(bi / nkb);
    const int32_t kb = (int32_t)(bi % nkb);
    if (row >= rows) {
        lt_zero_scale_byte(scales, row, kb, n_ff);
        return;
    }
    const uint16_t* g = gate_up + (int64_t)row * (int64_t)(2 * n_ff) + ((int64_t)kb << 4);
    const uint16_t* u = g + n_ff;
    const uint4 ga = reinterpret_cast<const uint4*>(g)[0];
    const uint4 gb = reinterpret_cast<const uint4*>(g)[1];
    const uint4 ua = reinterpret_cast<const uint4*>(u)[0];
    const uint4 ub = reinterpret_cast<const uint4*>(u)[1];
    float v[16];
    const uint32_t gwords[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
    const uint32_t uwords[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g0, g1, u0, u1;
        lt_unpack_bf16x2(gwords[i], g0, g1);
        lt_unpack_bf16x2(uwords[i], u0, u1);
        v[2 * i] = lt_silu(g0) * u0;
        v[2 * i + 1] = lt_silu(g1) * u1;
    }
    const float amax = gpair[1];
    lt_quant_store16(v, codes, scales, row, kb, n_ff, amax, gpair, bi == 0);
}

// ---- 1-pass static-scale SwiGLU + NVFP4 quantize (BF16 GateUp, calibrated input_scale) --------
// Reads gate_up EXACTLY ONCE, computes silu(gate) * up in registers, quantizes with the
// calibrated static global scale, and zeroes padded-row scales inline (no memset, no amax).

__global__ void k_lt_swiglu_quant_bf16_static(
    const uint16_t* __restrict__ gate_up,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    float gscale,
    int32_t rows,
    int32_t n_ff) {
    const int32_t nkb = n_ff >> 4;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * nkb;
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total) return;
    const int32_t row = (int32_t)(bi / nkb);
    const int32_t kb = (int32_t)(bi % nkb);
    if (row >= rows) {
        lt_zero_scale_byte(scales, row, kb, n_ff);
        return;
    }
    const uint16_t* g = gate_up + (int64_t)row * (int64_t)(2 * n_ff) + ((int64_t)kb << 4);
    const uint16_t* u = g + n_ff;
    const uint4 ga = reinterpret_cast<const uint4*>(g)[0];
    const uint4 gb = reinterpret_cast<const uint4*>(g)[1];
    const uint4 ua = reinterpret_cast<const uint4*>(u)[0];
    const uint4 ub = reinterpret_cast<const uint4*>(u)[1];
    float v[16];
    const uint32_t gwords[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
    const uint32_t uwords[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g0, g1, u0, u1;
        lt_unpack_bf16x2(gwords[i], g0, g1);
        lt_unpack_bf16x2(uwords[i], u0, u1);
        v[2 * i] = lt_silu(g0) * u0;
        v[2 * i + 1] = lt_silu(g1) * u1;
    }
    lt_quant_store16_gscale(v, codes, scales, row, kb, n_ff, gscale);
    if (bi == 0) {
        gpair[0] = gscale;
        gpair[1] = 0.0f;
    }
}

// ---- Fused RMSNorm + quantize kernels -----------------------------------------------------------
// One block (256 threads) per row. For USE_SMEM (k <= 12288) the row is loaded into dynamic
// shared memory once; for larger k the row is re-read from global (still one launch, zero
// x_norm traffic). Static and dynamic kernels share identical load/reduction order so their
// inv_rms bits match exactly.

template <bool USE_SMEM>
__device__ __forceinline__ float lt_rmsnorm_load_and_inv_rms(
    const float* __restrict__ x,
    int32_t row,
    int32_t k,
    float eps,
    float* __restrict__ s_x) {
    float ss = 0.0f;
    const float* xr = x + (int64_t)row * (int64_t)k;
    for (int32_t j = (int32_t)threadIdx.x; j < k; j += (int32_t)blockDim.x) {
        const float v = xr[j];
        if constexpr (USE_SMEM) s_x[j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = lt_block_reduce_sum(ss);
    return rsqrtf(ss * (1.0f / (float)k) + eps);
}

template <bool USE_SMEM>
__global__ void k_lt_rmsnorm_quant_f32_static(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    float gscale,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    int32_t rows,
    int32_t k) {
    extern __shared__ float s_x[];
    const int32_t row = (int32_t)blockIdx.x;
    const int32_t nkb = k >> 4;
    const int32_t total_rows = (int32_t)gridDim.x;  // == rows_pad
    if (row >= total_rows) return;
    if (row >= rows) {
        for (int32_t kb = (int32_t)threadIdx.x; kb < nkb; kb += (int32_t)blockDim.x) {
            lt_zero_scale_byte(scales, row, kb, k);
        }
        return;
    }
    const float inv_rms = lt_rmsnorm_load_and_inv_rms<USE_SMEM>(x, row, k, eps, s_x);
    const float* xr = x + (int64_t)row * (int64_t)k;
    for (int32_t kb = (int32_t)threadIdx.x; kb < nkb; kb += (int32_t)blockDim.x) {
        float v[16];
        const int32_t j0 = kb << 4;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int32_t j = j0 + i;
            float xv;
            if constexpr (USE_SMEM) xv = s_x[j];
            else xv = xr[j];
            v[i] = (xv * inv_rms) * w[j];
        }
        lt_quant_store16_gscale(v, codes, scales, row, kb, k, gscale);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        gpair[0] = gscale;
        gpair[1] = 0.0f;
    }
}

// Exact replica of the glimmer_ops `block_sum<8>` reduction (xor warp shuffle + sequential
// sum over 8 warp partials from 0.0f) so the post-RMSNorm inv_rms of the fused kernel is
// bit-identical to `barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32`.
__device__ __forceinline__ float lt_gl_block_sum8(float v, float* __restrict__ red, int tid) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += red[i];
    __syncthreads();
    return total;
}

// ---- Fused post-ablate-RMSNorm-add (BF16 in) + next-sublayer RMSNorm + NVFP4 quant ------------
// One block of 256 threads per row (grid = round_up(rows,128)); the entire row lives in dynamic
// shared memory for both normalization passes, so the next sublayer's RMSNorm+quant reads the
// updated residual from SMEM with ZERO global re-read.
// Load/ablation/post-RMSNorm/residual-add math matches glimmer_ops
// `k_glimmer_post_ablate_rmsnorm_add_bf16` instruction-for-instruction (same float4 loop order,
// same block_sum<8> reduction, same strict 1/sqrtf); the next RMSNorm + quantize matches
// `k_lt_rmsnorm_quant_f32_static<true>` / `k_lt_rmsnorm_amax_f32<true>` exactly (same scalar
// load loop + lt_block_reduce_sum + rsqrtf, same kb quantization loop), giving bit-identical
// residual_inout, codes and swizzled scales.
template <bool STATIC_NEXT>
__global__ void __launch_bounds__(256) k_lt_post_add_rmsnorm_quant_bf16(
    const uint16_t* __restrict__ sublayer_bf16,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ ablate_v,
    const float* __restrict__ ablate_s,
    int ablate_rank,
    float post_eps,
    float* __restrict__ residual,
    const float* __restrict__ next_norm_w,
    float next_eps,
    float gscale,
    float* __restrict__ x_norm,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    float* __restrict__ gpair,
    int32_t rows,
    int32_t k) {
    extern __shared__ float s_buf[];
    __shared__ float s_red[8];
    const int32_t row = (int32_t)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int32_t nkb = k >> 4;
    if (row >= rows) {
        if constexpr (STATIC_NEXT) {
            for (int32_t kb = tid; kb < nkb; kb += 256) {
                lt_zero_scale_byte(scales, row, kb, k);
            }
        }
        return;
    }
    const int n4 = k >> 2;
    const uint2* src = reinterpret_cast<const uint2*>(
        sublayer_bf16 + (int64_t)row * (int64_t)k);
    float4* sm = reinterpret_cast<float4*>(s_buf);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const uint2 raw = src[i];
        const float4 v = make_float4(
            __uint_as_float((uint32_t)(raw.x & 0xFFFFu) << 16),
            __uint_as_float(raw.x & 0xFFFF0000u),
            __uint_as_float((uint32_t)(raw.y & 0xFFFFu) << 16),
            __uint_as_float(raw.y & 0xFFFF0000u));
        sm[i] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    for (int r = 0; r < ablate_rank; ++r) {
        const float4* v4 = reinterpret_cast<const float4*>(
            ablate_v + (size_t)r * (size_t)k);
        float d = 0.0f;
        for (int i = tid; i < n4; i += 256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            d = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, d))));
        }
        const float dot = lt_gl_block_sum8(d, s_red, tid);
        const float s = ablate_s[r] * dot;
        ss = 0.0f;
        for (int i = tid; i < n4; i += 256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            const float4 y = make_float4(a.x - s * b.x, a.y - s * b.y,
                                         a.z - s * b.z, a.w - s * b.w);
            sm[i] = y;
            ss = fmaf(y.x, y.x, ss);
            ss = fmaf(y.y, y.y, ss);
            ss = fmaf(y.z, y.z, ss);
            ss = fmaf(y.w, y.w, ss);
        }
    }
    const float total = lt_gl_block_sum8(ss, s_red, tid);
    const float inv = 1.0f / sqrtf(total / (float)k + post_eps);
    float4* res = reinterpret_cast<float4*>(
        residual + (int64_t)row * (int64_t)k);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < n4; i += 256) {
        const float4 a = sm[i];
        const float4 wv = w4[i];
        float4 rv = res[i];
        rv.x += a.x * inv * wv.x;
        rv.y += a.y * inv * wv.y;
        rv.z += a.z * inv * wv.z;
        rv.w += a.w * inv * wv.w;
        res[i] = rv;
        sm[i] = rv;  // s_buf now holds the updated residual x_new
    }
    // Cross-thread visibility: the next RMSNorm reduction uses the scalar j = tid loop order.
    __syncthreads();
    float ss2 = 0.0f;
    for (int32_t j = tid; j < k; j += 256) {
        const float v = s_buf[j];
        ss2 = fmaf(v, v, ss2);
    }
    ss2 = lt_block_reduce_sum(ss2);
    const float inv_next = rsqrtf(ss2 * (1.0f / (float)k) + next_eps);

    if constexpr (STATIC_NEXT) {
        for (int32_t kb = tid; kb < nkb; kb += 256) {
            float v[16];
            const int32_t j0 = kb << 4;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int32_t j = j0 + i;
                v[i] = (s_buf[j] * inv_next) * next_norm_w[j];
            }
            lt_quant_store16_gscale(v, codes, scales, row, kb, k, gscale);
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            gpair[0] = gscale;
            gpair[1] = 0.0f;
        }
    } else {
        float* yr = x_norm + (int64_t)row * (int64_t)k;
        float local_max = 0.0f;
        for (int32_t j = tid; j < k; j += 256) {
            const float y = (s_buf[j] * inv_next) * next_norm_w[j];
            yr[j] = y;
            local_max = fmaxf(local_max, fabsf(y));
        }
        lt_block_reduce_amax(local_max, gpair + 1);
    }
}

template <bool USE_SMEM>
__global__ void k_lt_rmsnorm_amax_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    float* __restrict__ x_norm,
    float* __restrict__ amax_slot,
    int32_t rows,
    int32_t k) {
    extern __shared__ float s_x[];
    const int32_t row = (int32_t)blockIdx.x;
    if (row >= rows) return;
    const float inv_rms = lt_rmsnorm_load_and_inv_rms<USE_SMEM>(x, row, k, eps, s_x);
    const float* xr = x + (int64_t)row * (int64_t)k;
    float* yr = x_norm + (int64_t)row * (int64_t)k;
    float local_max = 0.0f;
    for (int32_t j = (int32_t)threadIdx.x; j < k; j += (int32_t)blockDim.x) {
        float xv;
        if constexpr (USE_SMEM) xv = s_x[j];
        else xv = xr[j];
        const float y = (xv * inv_rms) * w[j];
        yr[j] = y;
        local_max = fmaxf(local_max, fabsf(y));
    }
    lt_block_reduce_amax(local_max, amax_slot);
}

// ---- weight conversion: Barbatos 36-byte split-half -> linear E2M1 + 128x4 swizzled UE4M3 -------

__global__ void k_lt_convert_weight(
    const uint8_t* __restrict__ src36,
    uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales,
    int32_t out_dim,
    int32_t in_dim) {
    const int32_t nblk_row = in_dim >> 6;
    const int64_t nblk = (int64_t)out_dim * nblk_row;
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nblk) return;
    const int32_t row = (int32_t)(bi / nblk_row);
    const int32_t blk = (int32_t)(bi % nblk_row);
    const uint8_t* p = src36 + bi * 36;
    uint8_t out8[32];
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const uint8_t* q = p + 4 + 8 * sb;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint8_t lo = (uint8_t)(q[2 * t] & 0xFu);
            const uint8_t hi = (uint8_t)(q[2 * t + 1] & 0xFu);
            out8[8 * sb + t] = (uint8_t)(lo | (hi << 4));
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint8_t lo = (uint8_t)(q[2 * t] >> 4);
            const uint8_t hi = (uint8_t)(q[2 * t + 1] >> 4);
            out8[8 * sb + 4 + t] = (uint8_t)(lo | (hi << 4));
        }
    }
    uint8_t* dst = codes + (int64_t)row * (int64_t)(in_dim >> 1) + ((int64_t)blk << 5);
    uint4 u0, u1;
    memcpy(&u0, out8, 16);
    memcpy(&u1, out8 + 16, 16);
    reinterpret_cast<uint4*>(dst)[0] = u0;
    reinterpret_cast<uint4*>(dst)[1] = u1;
    const int32_t kb0 = blk << 2;
    const size_t soff = lt_scale_offset(row, kb0, in_dim >> 4);
    uint32_t sc4;
    memcpy(&sc4, p, 4);
    *reinterpret_cast<uint32_t*>(scales + soff) = sc4;
}

// ---- output conversion / copy / padding --------------------------------------------------------

__global__ void k_lt_copy_bytes(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nbytes) {
    const int64_t n16 = nbytes >> 4;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else if (i == n16) {
        for (int64_t j = n16 << 4; j < nbytes; ++j) dst[j] = src[j];
    }
}

__global__ void k_lt_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint2 v = reinterpret_cast<const uint2*>(src)[i];
        float4 o;
        o.x = __uint_as_float((uint32_t)(v.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(v.x & 0xFFFF0000u);
        o.z = __uint_as_float((uint32_t)(v.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(v.y & 0xFFFF0000u);
        reinterpret_cast<float4*>(dst)[i] = o;
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) dst[j] = __uint_as_float((uint32_t)src[j] << 16);
    }
}

__global__ void k_lt_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        uint2 o;
        o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(v.x)) |
              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(v.y)) << 16);
        o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16(v.z)) |
              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(v.w)) << 16);
        reinterpret_cast<uint2*>(dst)[i] = o;
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) {
            dst[j] = __bfloat16_as_ushort(__float2bfloat16(src[j]));
        }
    }
}

// Copies rows*row_bytes of x codes into the padded buffer and zeroes pad rows.
__global__ void k_lt_pad_x_codes(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t src_bytes,
    int64_t total_bytes) {
    const int64_t n16 = total_bytes >> 4;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if ((i << 4) < src_bytes) v = reinterpret_cast<const uint4*>(src)[i];
        reinterpret_cast<uint4*>(dst)[i] = v;
    } else if (i == n16) {
        for (int64_t j = n16 << 4; j < total_bytes; ++j) {
            dst[j] = (j < src_bytes) ? src[j] : (uint8_t)0;
        }
    }
}

// ---- SM 12.0 Warp-Specialized Low-M (M=1..8) NVFP4 GEMV directly on GlimmerLtWeight ------------
// Reads linear E2M1 codes [out_dim, in_dim/2] via 128-bit coalesced loads and 128x4 swizzled UE4M3
// scales via contiguous 4-byte loads (4 consecutive subblocks = 64 elements per tile_k).
// 4 warps/CTA = 4 output rows/CTA; each warp strides across tile_k (32 lanes x 64 elems = 2048/step)
// and accumulates each 16-element subblock in FP16x2 via SM 12.0 __nv_cvt_fp4x2_to_halfraw2 + __hfma2,
// scaling once per subblock in strict FP32. Single launch, PDL-enabled, CUDA-Graph safe, zero padding.

__device__ __forceinline__ __half2 lt_fp4x2_to_h2(uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(uint8_t)byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t lo = byte & 0x0Fu;
    const uint32_t hi = (byte >> 4) & 0x0Fu;
    const float a = (lo & 8u) ? -kMag[lo & 7u] : kMag[lo & 7u];
    const float b = (hi & 8u) ? -kMag[hi & 7u] : kMag[hi & 7u];
    return __floats2half2_rn(a, b);
#endif
}

__device__ __forceinline__ float lt_dot16_e2m1(uint32_t w0, uint32_t w1, uint32_t x0, uint32_t x1) {
    __half2 acc = __floats2half2_rn(0.0f, 0.0f);
    acc = __hfma2(lt_fp4x2_to_h2(w0), lt_fp4x2_to_h2(x0), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w0 >> 8), lt_fp4x2_to_h2(x0 >> 8), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w0 >> 16), lt_fp4x2_to_h2(x0 >> 16), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w0 >> 24), lt_fp4x2_to_h2(x0 >> 24), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w1), lt_fp4x2_to_h2(x1), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w1 >> 8), lt_fp4x2_to_h2(x1 >> 8), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w1 >> 16), lt_fp4x2_to_h2(x1 >> 16), acc);
    acc = __hfma2(lt_fp4x2_to_h2(w1 >> 24), lt_fp4x2_to_h2(x1 >> 24), acc);
    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

template <bool OUT_BF16, int MAX_M>
__global__ void __launch_bounds__(128) k_lt_nvfp4_gemv(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float w_gscale,
    const uint8_t* __restrict__ x_codes,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_gscale_dev,
    void* __restrict__ out_ptr,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim) {
    barbatos_pdl_wait();
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int32_t n = (int32_t)(blockIdx.x * 4u + (uint32_t)warp);
    if (n >= out_dim) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int32_t k_bytes = in_dim >> 1;
    const int32_t num_k_tiles = in_dim >> 6;
    const uint8_t* w_row = w_codes + (size_t)n * (size_t)k_bytes;

    const int32_t w_tile_r = n >> 7;
    const int32_t w_r_in = n & 127;
    const int32_t w_r_off = (w_r_in & 31) * 16 + (w_r_in >> 5) * 4;
    const size_t w_sc_row_base = (size_t)w_tile_r * (size_t)num_k_tiles * 512u + (size_t)w_r_off;

    int32_t x_r_off[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        x_r_off[m] = (m & 31) * 16 + (m >> 5) * 4;
    }

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int32_t tk = lane; tk < num_k_tiles; tk += 32) {
        const size_t code_off = (size_t)tk << 5;
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_row + code_off);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_row + code_off + 16u);
        const uint32_t w_sc4 = *reinterpret_cast<const uint32_t*>(
            w_scales + w_sc_row_base + (size_t)tk * 512u);
        const float ws0 = lt_ue4m3_to_f32((uint8_t)(w_sc4 & 0xFFu));
        const float ws1 = lt_ue4m3_to_f32((uint8_t)((w_sc4 >> 8) & 0xFFu));
        const float ws2 = lt_ue4m3_to_f32((uint8_t)((w_sc4 >> 16) & 0xFFu));
        const float ws3 = lt_ue4m3_to_f32((uint8_t)((w_sc4 >> 24) & 0xFFu));
        const size_t x_tk_base = (size_t)tk * 512u;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= rows) break;
            const uint8_t* x_row = x_codes + (size_t)m * (size_t)k_bytes + code_off;
            const uint4 x0 = *reinterpret_cast<const uint4*>(x_row);
            const uint4 x1 = *reinterpret_cast<const uint4*>(x_row + 16u);
            const uint32_t x_sc4 = *reinterpret_cast<const uint32_t*>(
                x_scales + x_tk_base + (size_t)x_r_off[m]);
            const float xs0 = lt_ue4m3_to_f32((uint8_t)(x_sc4 & 0xFFu));
            const float xs1 = lt_ue4m3_to_f32((uint8_t)((x_sc4 >> 8) & 0xFFu));
            const float xs2 = lt_ue4m3_to_f32((uint8_t)((x_sc4 >> 16) & 0xFFu));
            const float xs3 = lt_ue4m3_to_f32((uint8_t)((x_sc4 >> 24) & 0xFFu));

            float sum = 0.0f;
            sum = fmaf(lt_dot16_e2m1(w0.x, w0.y, x0.x, x0.y), ws0 * xs0, sum);
            sum = fmaf(lt_dot16_e2m1(w0.z, w0.w, x0.z, x0.w), ws1 * xs1, sum);
            sum = fmaf(lt_dot16_e2m1(w1.x, w1.y, x1.x, x1.y), ws2 * xs2, sum);
            sum = fmaf(lt_dot16_e2m1(w1.z, w1.w, x1.z, x1.w), ws3 * xs3, sum);
            acc[m] += sum;
        }
    }

    const float alpha = x_gscale_dev[0] * w_gscale;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= rows) break;
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const float val = v * alpha;
            const size_t dst_idx = (size_t)m * (size_t)out_dim + (size_t)n;
            if constexpr (OUT_BF16) {
                reinterpret_cast<uint16_t*>(out_ptr)[dst_idx] =
                    __bfloat16_as_ushort(__float2bfloat16(val));
            } else {
                reinterpret_cast<float*>(out_ptr)[dst_idx] = val;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

static inline int32_t lt_gemv_max_m() {
    static int32_t cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("BARBATOS_GLIMMER_LT_GEMV_MAX_M");
        if (!env || !*env) {
            cached = 2;
        } else {
            int v = std::atoi(env);
            if (v < 0) v = 0;
            if (v > 8) v = 8;
            cached = v;
        }
    }
    return cached;
}

static inline bool lt_autotune_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("BARBATOS_GLIMMER_LT_AUTOTUNE");
        if (!env || !*env) {
            cached = 0;
        } else {
            cached = (std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
                      std::strcmp(env, "off") != 0 && std::strcmp(env, "no") != 0) ? 1 : 0;
        }
    }
    return cached != 0;
}

static int32_t lt_launch_gemv(
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const uint8_t* x_codes,
    const uint8_t* x_scales,
    const float* x_gscale_dev,
    void* out_ptr,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t out_bf16,
    cudaStream_t s) {
    const unsigned blocks = (unsigned)((out_dim + 3) / 4);
    cudaError_t err = cudaErrorInvalidValue;
    if (out_bf16) {
        if (rows == 1) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<true, 1>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else if (rows == 2) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<true, 2>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else if (rows <= 4) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<true, 4>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<true, 8>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        }
    } else {
        if (rows == 1) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<false, 1>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else if (rows == 2) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<false, 2>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else if (rows <= 4) {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<false, 4>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        } else {
            err = barbatos_launch_pdl(k_lt_nvfp4_gemv<false, 8>, dim3(blocks), dim3(128), 0, s,
                w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev, out_ptr, rows, out_dim, in_dim);
        }
    }
    return (err == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

// ================================================================================================
// Host side: plans, context, cublasLt (with 32-algo empirical SM 12.0 autotuner + disk cache)
// ================================================================================================

struct LtPlan {
    int32_t rows;
    int32_t out_dim;
    int32_t in_dim;
    int32_t out_bf16;      // requested output dtype (1 = bf16)
    int32_t actual_bf16;   // dtype selected for the cublasLt kernel
    int32_t m_cublas;      // M passed to cublasLt (>= rows)
    int32_t need_pad;
    int32_t need_convert;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA;
    cublasLtMatrixLayout_t lB;
    cublasLtMatrixLayout_t lC;
    cublasLtMatmulAlgo_t algo;
    size_t ws_used;
    void* tmp_out;
    void* pad_x_codes;
    LtPlan* next;
};

struct Bf16Plan {
    int32_t rows;
    int32_t out_dim;
    int32_t in_dim;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA;
    cublasLtMatrixLayout_t lB;
    cublasLtMatrixLayout_t lC;
    cublasLtMatmulAlgo_t algo;
    size_t ws_used;
    Bf16Plan* next;
};

struct BarbatosGlimmerLtCtx {
    cublasLtHandle_t lt;
    void* workspace;
    size_t workspace_bytes;
    float* d_zero;   // device 0.0f (beta)
    float* d_one;    // device 1.0f (alpha for BF16 GEMM)
    float* d_alpha;  // internal alpha slot (used when caller passes d_alpha_tmp == NULL)
    LtPlan* plans;
    Bf16Plan* bf16_plans;
};

static void bf16_plan_free(Bf16Plan* p) {
    if (!p) return;
    if (p->desc) cublasLtMatmulDescDestroy(p->desc);
    if (p->lA) cublasLtMatrixLayoutDestroy(p->lA);
    if (p->lB) cublasLtMatrixLayoutDestroy(p->lB);
    if (p->lC) cublasLtMatrixLayoutDestroy(p->lC);
    delete p;
}

static Bf16Plan* bf16_plan_find(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim) {
    for (Bf16Plan* p = ctx->bf16_plans; p; p = p->next) {
        if (p->rows == rows && p->out_dim == out_dim && p->in_dim == in_dim) return p;
    }
    return nullptr;
}

static Bf16Plan* bf16_plan_build(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim) {
    Bf16Plan tmp;
    memset(&tmp, 0, sizeof(tmp));
    cublasStatus_t st = cublasLtMatmulDescCreate(&tmp.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    int32_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescDestroy(tmp.desc);
        return nullptr;
    }
    st = cublasLtMatrixLayoutCreate(&tmp.lA, CUDA_R_16BF, in_dim, out_dim, in_dim);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&tmp.lB, CUDA_R_16BF, in_dim, rows, in_dim);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&tmp.lC, CUDA_R_32F, out_dim, rows, out_dim);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (tmp.lA) cublasLtMatrixLayoutDestroy(tmp.lA);
        if (tmp.lB) cublasLtMatrixLayoutDestroy(tmp.lB);
        cublasLtMatmulDescDestroy(tmp.desc);
        return nullptr;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws_bytes = ctx->workspace_bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, tmp.desc, tmp.lA, tmp.lB, tmp.lC, tmp.lC, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned == 0 || heur.state != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatrixLayoutDestroy(tmp.lC);
        cublasLtMatrixLayoutDestroy(tmp.lB);
        cublasLtMatrixLayoutDestroy(tmp.lA);
        cublasLtMatmulDescDestroy(tmp.desc);
        return nullptr;
    }
    Bf16Plan* p = new Bf16Plan(tmp);
    p->rows = rows;
    p->out_dim = out_dim;
    p->in_dim = in_dim;
    p->algo = heur.algo;
    p->ws_used = heur.workspaceSize;
    p->next = ctx->bf16_plans;
    ctx->bf16_plans = p;
    return p;
}

static void lt_plan_free(LtPlan* p) {
    if (!p) return;
    if (p->desc) cublasLtMatmulDescDestroy(p->desc);
    if (p->lA) cublasLtMatrixLayoutDestroy(p->lA);
    if (p->lB) cublasLtMatrixLayoutDestroy(p->lB);
    if (p->lC) cublasLtMatrixLayoutDestroy(p->lC);
    if (p->tmp_out) cudaFree(p->tmp_out);
    if (p->pad_x_codes) cudaFree(p->pad_x_codes);
    delete p;
}

static LtPlan* lt_plan_find(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim, int32_t out_bf16) {
    for (LtPlan* p = ctx->plans; p; p = p->next) {
        if (p->rows == rows && p->out_dim == out_dim && p->in_dim == in_dim && p->out_bf16 == out_bf16) {
            return p;
        }
    }
    return nullptr;
}

// ---- 32-algo empirical SM 12.0 autotuner + disk cache ------------------------------------------
struct LtTuneEntry {
    uint32_t magic;
    int32_t m_cublas;
    int32_t out_dim;
    int32_t in_dim;
    int32_t actual_bf16;
    uint32_t sm_ver;
    cublasLtMatmulAlgo_t algo;
};
static constexpr uint32_t kLtTuneMagic = 0x474C5432u;  // "GLT2"

static uint32_t lt_device_sm_ver() {
    static uint32_t sm = 0;
    if (sm == 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            sm = (uint32_t)(prop.major * 10 + prop.minor);
        } else {
            sm = 120;
        }
    }
    return sm;
}

static bool lt_tune_cache_path(char* buf, size_t cap) {
    const char* env = std::getenv("BARBATOS_GLIMMER_LT_CACHE");
    if (env && *env) {
        std::snprintf(buf, cap, "%s", env);
        return true;
    }
    const char* home = std::getenv("HOME");
    if (!home || !*home) return false;
    char dir1[384], dir2[448];
    std::snprintf(dir1, sizeof(dir1), "%s/.cache", home);
    mkdir(dir1, 0755);
    std::snprintf(dir2, sizeof(dir2), "%s/.cache/barbatos", home);
    mkdir(dir2, 0755);
    std::snprintf(buf, cap, "%s/glimmer_lt_autotune_sm%u.bin", dir2, lt_device_sm_ver());
    return true;
}

static bool lt_tune_cache_lookup(
    int32_t m_c, int32_t out_dim, int32_t in_dim, int32_t actual_bf16,
    cublasLtMatmulAlgo_t* out_algo) {
    char path[512];
    if (!lt_tune_cache_path(path, sizeof(path))) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    const uint32_t sm = lt_device_sm_ver();
    LtTuneEntry e{};
    bool found = false;
    while (std::fread(&e, sizeof(e), 1, f) == 1) {
        if (e.magic == kLtTuneMagic && e.sm_ver == sm &&
            e.m_cublas == m_c && e.out_dim == out_dim &&
            e.in_dim == in_dim && e.actual_bf16 == actual_bf16) {
            *out_algo = e.algo;
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
}

static void lt_tune_cache_store(
    int32_t m_c, int32_t out_dim, int32_t in_dim, int32_t actual_bf16,
    const cublasLtMatmulAlgo_t& algo) {
    char path[512];
    if (!lt_tune_cache_path(path, sizeof(path))) return;
    FILE* f = std::fopen(path, "ab");
    if (!f) return;
    LtTuneEntry e{};
    e.magic = kLtTuneMagic;
    e.m_cublas = m_c;
    e.out_dim = out_dim;
    e.in_dim = in_dim;
    e.actual_bf16 = actual_bf16;
    e.sm_ver = lt_device_sm_ver();
    e.algo = algo;
    std::fwrite(&e, sizeof(e), 1, f);
    std::fclose(f);
}

static bool lt_select_best_algo(
    BarbatosGlimmerLtCtx* ctx,
    const LtPlan& tmp,
    int32_t m_c,
    int32_t out_dim,
    int32_t in_dim,
    int32_t actual_bf16,
    cublasLtMatmulHeuristicResult_t* cands,
    int n_cands,
    cublasLtMatmulAlgo_t* best_algo,
    size_t* best_ws) {
    if (n_cands <= 0) return false;
    *best_algo = cands[0].algo;
    *best_ws = cands[0].workspaceSize;
    if (n_cands == 1 || !lt_autotune_enabled()) return true;
    // Only empirically autotune fixed hot decode/verify tiles (M in {16,32,48,64} BF16),
    // never dynamic unbucketed commit/prefill shapes that would stall live requests.
    if (!actual_bf16 || (m_c & 15) != 0 || m_c <= 0 || m_c > 64) return true;

    // Skip tuning for huge LMHead-sized outputs only if memory is tight; otherwise tune everything.
    cublasLtMatmulAlgo_t cached{};
    if (lt_tune_cache_lookup(m_c, out_dim, in_dim, actual_bf16, &cached)) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(ctx->lt, tmp.desc, tmp.lA, tmp.lB, tmp.lC, tmp.lC, &cached, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= ctx->workspace_bytes) {
            *best_algo = cached;
            *best_ws = chk.workspaceSize;
            return true;
        }
    }

    // Allocate temporary zeroed buffers for empirical timing on an isolated stream.
    const size_t a_bytes = (size_t)out_dim * (size_t)(in_dim >> 1);
    const size_t b_bytes = (size_t)m_c * (size_t)(in_dim >> 1);
    const size_t c_bytes = (size_t)m_c * (size_t)out_dim * (actual_bf16 ? 2u : 4u);
    const size_t sa_bytes = (size_t)lt_round_up_i32(out_dim, 128) * (size_t)lt_round_up_i32(in_dim >> 4, 4);
    const size_t sb_bytes = (size_t)lt_round_up_i32(m_c, 128) * (size_t)lt_round_up_i32(in_dim >> 4, 4);

    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dSA = nullptr, *dSB = nullptr;
    float *dAlpha = nullptr, *dBeta = nullptr;
    cudaStream_t ts = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    bool alloc_ok =
        cudaMalloc(&dA, a_bytes) == cudaSuccess &&
        cudaMalloc(&dB, b_bytes) == cudaSuccess &&
        cudaMalloc(&dC, c_bytes) == cudaSuccess &&
        cudaMalloc(&dSA, sa_bytes) == cudaSuccess &&
        cudaMalloc(&dSB, sb_bytes) == cudaSuccess &&
        cudaMalloc(&dAlpha, 4) == cudaSuccess &&
        cudaMalloc(&dBeta, 4) == cudaSuccess &&
        cudaStreamCreateWithFlags(&ts, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreate(&ev0) == cudaSuccess &&
        cudaEventCreate(&ev1) == cudaSuccess;

    if (!alloc_ok) {
        if (ev1) cudaEventDestroy(ev1);
        if (ev0) cudaEventDestroy(ev0);
        if (ts) cudaStreamDestroy(ts);
        if (dBeta) cudaFree(dBeta);
        if (dAlpha) cudaFree(dAlpha);
        if (dSB) cudaFree(dSB);
        if (dSA) cudaFree(dSA);
        if (dC) cudaFree(dC);
        if (dB) cudaFree(dB);
        if (dA) cudaFree(dA);
        return true;  // gracefully fall back to heuristic #0
    }

    const float one = 1.0f, zero = 0.0f;
    cudaMemsetAsync(dA, 0x35, a_bytes, ts);
    cudaMemsetAsync(dB, 0x24, b_bytes, ts);
    cudaMemsetAsync(dSA, 0x38, sa_bytes, ts);  // 1.0 in UE4M3
    cudaMemsetAsync(dSB, 0x38, sb_bytes, ts);
    cudaMemcpyAsync(dAlpha, &one, 4, cudaMemcpyHostToDevice, ts);
    cudaMemcpyAsync(dBeta, &zero, 4, cudaMemcpyHostToDevice, ts);

    cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
    cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));

    float best_ms = 1e30f;
    int best_idx = 0;
    const int n_eval = (n_cands < 32) ? n_cands : 32;
    for (int i = 0; i < n_eval; ++i) {
        if (cands[i].workspaceSize > ctx->workspace_bytes) continue;
        // 1 warmup + 4 timed iterations
        cublasStatus_t st = cublasLtMatmul(
            ctx->lt, tmp.desc, dAlpha, dA, tmp.lA, dB, tmp.lB, dBeta,
            dC, tmp.lC, dC, tmp.lC, &cands[i].algo,
            ctx->workspace, ctx->workspace_bytes, ts);
        if (st != CUBLAS_STATUS_SUCCESS) continue;
        cudaEventRecord(ev0, ts);
        bool ok = true;
        for (int it = 0; it < 4; ++it) {
            if (cublasLtMatmul(
                    ctx->lt, tmp.desc, dAlpha, dA, tmp.lA, dB, tmp.lB, dBeta,
                    dC, tmp.lC, dC, tmp.lC, &cands[i].algo,
                    ctx->workspace, ctx->workspace_bytes, ts) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
        }
        cudaEventRecord(ev1, ts);
        if (!ok || cudaEventSynchronize(ev1) != cudaSuccess) continue;
        float ms = 1e30f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best_idx = i;
        }
    }

    // Restore dummy scale pointer before returning
    void* dummy = ctx->workspace;
    cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy));
    cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy));

    *best_algo = cands[best_idx].algo;
    *best_ws = cands[best_idx].workspaceSize;
    lt_tune_cache_store(m_c, out_dim, in_dim, actual_bf16, *best_algo);

    cudaEventDestroy(ev1);
    cudaEventDestroy(ev0);
    cudaStreamDestroy(ts);
    cudaFree(dBeta);
    cudaFree(dAlpha);
    cudaFree(dSB);
    cudaFree(dSA);
    cudaFree(dC);
    cudaFree(dB);
    cudaFree(dA);
    return true;
}

// Tries to create a plan for (rows,out_dim,in_dim,out_bf16). Outside CUDA Graph capture only.
static LtPlan* lt_plan_build(BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim, int32_t out_bf16) {
    // Candidate M values: exact M first, then padded multiples (only up to round_up(rows,128),
    // so the caller's 128-padded activation scale tensor always covers the padded M).
    int32_t m_cands[8];
    int32_t n_mc = 0;
    m_cands[n_mc++] = rows;
    const int32_t m_pad_max = lt_round_up_i32(rows, 128);
    const int32_t aligns[4] = {16, 32, 64, 128};
    for (int a = 0; a < 4; ++a) {
        const int32_t mp = lt_round_up_i32(rows, aligns[a]);
        if (mp <= rows || mp > m_pad_max) continue;
        bool dup = false;
        for (int k = 0; k < n_mc; ++k) if (m_cands[k] == mp) dup = true;
        if (!dup) m_cands[n_mc++] = mp;
    }
    int32_t dtypes[2] = {out_bf16 ? 1 : 0, out_bf16 ? 0 : 1};

    for (int mi = 0; mi < n_mc; ++mi) {
        const int32_t m_c = m_cands[mi];
        for (int di = 0; di < 2; ++di) {
            const int32_t actual_bf16 = dtypes[di];
            const cudaDataType_t out_dt = actual_bf16 ? CUDA_R_16BF : CUDA_R_32F;

            LtPlan tmp;
            memset(&tmp, 0, sizeof(tmp));
            cublasStatus_t st = cublasLtMatmulDescCreate(&tmp.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
            int32_t pm = CUBLASLT_POINTER_MODE_DEVICE;
            void* dummy_scale = ctx->workspace;
            st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale));
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(tmp.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
            if (st != CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescDestroy(tmp.desc);
                continue;
            }
            st = cublasLtMatrixLayoutCreate(&tmp.lA, CUDA_R_4F_E2M1, in_dim, out_dim, in_dim);
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&tmp.lB, CUDA_R_4F_E2M1, in_dim, m_c, in_dim);
            if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&tmp.lC, out_dt, out_dim, m_c, out_dim);
            if (st != CUBLAS_STATUS_SUCCESS) {
                if (tmp.lA) cublasLtMatrixLayoutDestroy(tmp.lA);
                if (tmp.lB) cublasLtMatrixLayoutDestroy(tmp.lB);
                cublasLtMatmulDescDestroy(tmp.desc);
                continue;
            }
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws_bytes = ctx->workspace_bytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t cands[32];
            memset(cands, 0, sizeof(cands));
            int returned = 0;
            st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, tmp.desc, tmp.lA, tmp.lB, tmp.lC, tmp.lC, pref, 32, cands, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
                cublasLtMatmulDescDestroy(tmp.desc);
                cublasLtMatrixLayoutDestroy(tmp.lA);
                cublasLtMatrixLayoutDestroy(tmp.lB);
                cublasLtMatrixLayoutDestroy(tmp.lC);
                continue;
            }
            cublasLtMatmulAlgo_t best_algo{};
            size_t best_ws = 0;
            lt_select_best_algo(ctx, tmp, m_c, out_dim, in_dim, actual_bf16, cands, returned, &best_algo, &best_ws);

            LtPlan* p = new LtPlan();
            *p = tmp;
            p->rows = rows;
            p->out_dim = out_dim;
            p->in_dim = in_dim;
            p->out_bf16 = out_bf16;
            p->actual_bf16 = actual_bf16;
            p->m_cublas = m_c;
            p->need_pad = (m_c != rows) ? 1 : 0;
            p->need_convert = (actual_bf16 != out_bf16) ? 1 : 0;
            p->algo = best_algo;
            p->ws_used = best_ws;
            p->next = nullptr;

            const size_t out_elem = actual_bf16 ? 2u : 4u;
            if (p->need_pad || p->need_convert) {
                const size_t tmp_bytes = (size_t)m_c * (size_t)out_dim * out_elem;
                if (cudaMalloc(&p->tmp_out, tmp_bytes) != cudaSuccess) {
                    lt_plan_free(p);
                    continue;
                }
            }
            if (p->need_pad) {
                const size_t pad_bytes = (size_t)m_c * (size_t)(in_dim >> 1);
                if (cudaMalloc(&p->pad_x_codes, pad_bytes) != cudaSuccess) {
                    lt_plan_free(p);
                    continue;
                }
            }
            p->next = ctx->plans;
            ctx->plans = p;
            return p;
        }
    }
    return nullptr;
}

// Eager tiny warm-up GEMM so cuBLASLt internal state is initialized before any graph capture.
static void lt_warmup(BarbatosGlimmerLtCtx* ctx) {
    LtPlan* p = lt_plan_build(ctx, 128, 128, 64, 1);
    if (!p) return;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dScA = nullptr, *dScB = nullptr;
    const size_t szA = 128u * 32u, szB = 128u * 32u, szC = 128u * 128u * 2u;
    const size_t szSc = 128u * 4u;
    float* dAlpha = nullptr;
    if (cudaMalloc(&dA, szA) != cudaSuccess) return;
    if (cudaMalloc(&dB, szB) != cudaSuccess) { cudaFree(dA); return; }
    if (cudaMalloc(&dC, szC) != cudaSuccess) { cudaFree(dA); cudaFree(dB); return; }
    if (cudaMalloc(&dScA, szSc) != cudaSuccess) { cudaFree(dA); cudaFree(dB); cudaFree(dC); return; }
    if (cudaMalloc(&dScB, szSc) != cudaSuccess) { cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dScA); return; }
    if (cudaMalloc(&dAlpha, 4u) != cudaSuccess) {
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dScA); cudaFree(dScB); return;
    }
    cudaMemset(dA, 0, szA);
    cudaMemset(dB, 0, szB);
    cudaMemset(dScA, 0, szSc);
    cudaMemset(dScB, 0, szSc);
    float one = 1.0f;
    cudaMemcpy(dAlpha, &one, 4u, cudaMemcpyHostToDevice);

    void* scA = dScA;
    void* scB = dScB;
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scA, sizeof(scA));
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scB, sizeof(scB));
    for (int i = 0; i < 2; ++i) {
        cublasLtMatmul(ctx->lt, p->desc, dAlpha, dA, p->lA, dB, p->lB, ctx->d_zero, dC, p->lC, dC, p->lC,
                       &p->algo, ctx->workspace, ctx->workspace_bytes, nullptr);
    }
    cudaDeviceSynchronize();
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dScA); cudaFree(dScB); cudaFree(dAlpha);
}

// ================================================================================================
// Public API
// ================================================================================================

extern "C" {

BarbatosGlimmerLtCtx* barbatos_glimmer_lt_create(size_t workspace_bytes) {
    if (workspace_bytes == 0) workspace_bytes = BARBATOS_GLIMMER_LT_DEFAULT_WORKSPACE_BYTES;
    if (workspace_bytes < 1024u) workspace_bytes = 1024u;
    BarbatosGlimmerLtCtx* ctx = new BarbatosGlimmerLtCtx();
    memset(ctx, 0, sizeof(*ctx));
    ctx->workspace_bytes = workspace_bytes;
    if (cudaMalloc(&ctx->workspace, workspace_bytes) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    if (cudaMemset(ctx->workspace, 0, workspace_bytes) != cudaSuccess) {
        cudaFree(ctx->workspace);
        delete ctx;
        return nullptr;
    }
    if (cudaMalloc(&ctx->d_zero, 4u) != cudaSuccess ||
        cudaMalloc(&ctx->d_one, 4u) != cudaSuccess ||
        cudaMalloc(&ctx->d_alpha, 4u) != cudaSuccess) {
        if (ctx->d_zero) cudaFree(ctx->d_zero);
        if (ctx->d_one) cudaFree(ctx->d_one);
        if (ctx->d_alpha) cudaFree(ctx->d_alpha);
        cudaFree(ctx->workspace);
        delete ctx;
        return nullptr;
    }
    const float zero = 0.0f;
    const float one = 1.0f;
    cudaMemcpy(ctx->d_zero, &zero, 4u, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_one, &one, 4u, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_alpha, &zero, 4u, cudaMemcpyHostToDevice);
    if (cublasLtCreate(&ctx->lt) != CUBLAS_STATUS_SUCCESS) {
        cudaFree(ctx->d_zero);
        cudaFree(ctx->d_one);
        cudaFree(ctx->d_alpha);
        cudaFree(ctx->workspace);
        delete ctx;
        return nullptr;
    }
    lt_warmup(ctx);
    return ctx;
}

void barbatos_glimmer_lt_destroy(BarbatosGlimmerLtCtx* ctx) {
    if (!ctx) return;
    LtPlan* p = ctx->plans;
    while (p) {
        LtPlan* n = p->next;
        lt_plan_free(p);
        p = n;
    }
    Bf16Plan* bp = ctx->bf16_plans;
    while (bp) {
        Bf16Plan* n = bp->next;
        bf16_plan_free(bp);
        bp = n;
    }
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    if (ctx->d_zero) cudaFree(ctx->d_zero);
    if (ctx->d_one) cudaFree(ctx->d_one);
    if (ctx->d_alpha) cudaFree(ctx->d_alpha);
    if (ctx->workspace) cudaFree(ctx->workspace);
    delete ctx;
}

int32_t barbatos_glimmer_lt_bf16_prewarm(
    BarbatosGlimmerLtCtx* ctx,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim) {
    if (!ctx || rows <= 0 || out_dim <= 0 || in_dim <= 0 ||
        rows > BARBATOS_GLIMMER_LT_MAX_DIM || out_dim > BARBATOS_GLIMMER_LT_MAX_DIM ||
        in_dim > BARBATOS_GLIMMER_LT_MAX_DIM) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (bf16_plan_find(ctx, rows, out_dim, in_dim)) return BARBATOS_GLIMMER_LT_OK;
    return bf16_plan_build(ctx, rows, out_dim, in_dim) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUBLAS;
}

int32_t barbatos_glimmer_lt_bf16_gemm_f32(
    BarbatosGlimmerLtCtx* ctx,
    const uint16_t* w_bf16,
    const float* x_f32,
    uint16_t* x_bf16_scratch,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream) {
    if (!ctx || !w_bf16 || !x_f32 || !x_bf16_scratch || !out_f32 ||
        rows <= 0 || out_dim <= 0 || in_dim <= 0 ||
        rows > BARBATOS_GLIMMER_LT_MAX_DIM || out_dim > BARBATOS_GLIMMER_LT_MAX_DIM ||
        in_dim > BARBATOS_GLIMMER_LT_MAX_DIM) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    cudaStream_t s = (cudaStream_t)stream;
    Bf16Plan* p = bf16_plan_find(ctx, rows, out_dim, in_dim);
    if (!p) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(s, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return BARBATOS_GLIMMER_LT_ERR_NOT_PREWARMED;
        }
        p = bf16_plan_build(ctx, rows, out_dim, in_dim);
        if (!p) return BARBATOS_GLIMMER_LT_ERR_CUBLAS;
    }
    const int64_t n_elems = (int64_t)rows * (int64_t)in_dim;
    const int64_t n4 = n_elems >> 2;
    const unsigned blocks = (unsigned)((n4 + 1 + 255) / 256);
    k_lt_f32_to_bf16<<<blocks, 256, 0, s>>>(x_f32, x_bf16_scratch, n_elems);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return BARBATOS_GLIMMER_LT_ERR_CUDA;
    cublasStatus_t st = cublasLtMatmul(
        ctx->lt, p->desc,
        ctx->d_one,
        w_bf16, p->lA,
        x_bf16_scratch, p->lB,
        ctx->d_zero,
        out_f32, p->lC,
        out_f32, p->lC,
        &p->algo,
        ctx->workspace, p->ws_used, s);
    return (st == CUBLAS_STATUS_SUCCESS) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUBLAS;
}

int32_t barbatos_glimmer_lt_prewarm(
    BarbatosGlimmerLtCtx* ctx, int32_t rows, int32_t out_dim, int32_t in_dim, int32_t out_bf16) {
    if (!ctx || rows < 0 || out_dim <= 0 || in_dim <= 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if ((in_dim & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    if (rows > BARBATOS_GLIMMER_LT_MAX_DIM || out_dim > BARBATOS_GLIMMER_LT_MAX_DIM ||
        in_dim > BARBATOS_GLIMMER_LT_MAX_DIM) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows <= lt_gemv_max_m()) return BARBATOS_GLIMMER_LT_OK;
    if (lt_plan_find(ctx, rows, out_dim, in_dim, out_bf16 ? 1 : 0)) return BARBATOS_GLIMMER_LT_OK;
    LtPlan* p = lt_plan_build(ctx, rows, out_dim, in_dim, out_bf16 ? 1 : 0);
    return p ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUBLAS;
}

size_t barbatos_glimmer_lt_weight_codes_bytes(int32_t out_dim, int32_t in_dim) {
    if (out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0) return 0;
    return (size_t)out_dim * (size_t)(in_dim >> 1);
}

size_t barbatos_glimmer_lt_weight_scales_bytes(int32_t out_dim, int32_t in_dim) {
    if (out_dim <= 0 || in_dim <= 0) return 0;
    const int32_t mn_pad = lt_round_up_i32(out_dim, 128);
    const int32_t sfk_pad = lt_round_up_i32(in_dim >> 4, 4);
    return (size_t)mn_pad * (size_t)sfk_pad;
}

int32_t barbatos_glimmer_lt_convert_weight(
    const void* w_36b_nvfp4,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    int32_t out_dim,
    int32_t in_dim,
    void* stream) {
    if (!w_36b_nvfp4 || !dst_codes || !dst_swizzled_scales) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    cudaStream_t s = (cudaStream_t)stream;
    const size_t sc_bytes = barbatos_glimmer_lt_weight_scales_bytes(out_dim, in_dim);
    if (cudaMemsetAsync(dst_swizzled_scales, 0, sc_bytes, s) != cudaSuccess) return BARBATOS_GLIMMER_LT_ERR_CUDA;
    const int64_t nblk = (int64_t)out_dim * (int64_t)(in_dim >> 6);
    const int64_t blocks = (nblk + 255) / 256;
    k_lt_convert_weight<<<(unsigned)blocks, 256, 0, s>>>(
        reinterpret_cast<const uint8_t*>(w_36b_nvfp4), dst_codes, dst_swizzled_scales, out_dim, in_dim);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

size_t barbatos_glimmer_lt_act_scratch_bytes(int32_t max_rows, int32_t max_k) {
    if (max_rows <= 0 || max_k <= 0) return 0;
    const size_t codes_bytes = (size_t)max_rows * (size_t)(max_k >> 1);
    const size_t scales_bytes = (size_t)lt_round_up_i32(max_rows, 128) *
                                (size_t)lt_round_up_i32(max_k >> 4, 4);
    const size_t off_scales = lt_align256(codes_bytes);
    const size_t off_gscale = lt_align256(off_scales + scales_bytes);
    const size_t off_alpha = lt_align256(off_gscale + 8u);
    const size_t off_bf16 = lt_align256(off_alpha + 4u);
    const size_t bf16_bytes = (size_t)max_rows * (size_t)max_k * 2u;
    return lt_align256(off_bf16 + bf16_bytes);
}

void barbatos_glimmer_lt_scratch_layout(
    int32_t max_rows,
    int32_t max_k,
    size_t* codes_off,
    size_t* scales_off,
    size_t* gscale_off,
    size_t* alpha_off,
    size_t* bf16_off) {
    size_t co = 0, so = 0, go = 0, ao = 0, bo = 0;
    if (max_rows > 0 && max_k > 0) {
        const size_t codes_bytes = (size_t)max_rows * (size_t)(max_k >> 1);
        const size_t scales_bytes = (size_t)lt_round_up_i32(max_rows, 128) *
                                    (size_t)lt_round_up_i32(max_k >> 4, 4);
        co = 0;
        so = lt_align256(codes_bytes);
        go = lt_align256(so + scales_bytes);
        ao = lt_align256(go + 8u);
        bo = lt_align256(ao + 4u);
    }
    if (codes_off) *codes_off = co;
    if (scales_off) *scales_off = so;
    if (gscale_off) *gscale_off = go;
    if (alpha_off) *alpha_off = ao;
    if (bf16_off) *bf16_off = bo;
}

int32_t barbatos_glimmer_lt_quant_f32(
    const float* x_f32,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_a_gscale_dev,
    int32_t rows,
    int32_t k,
    void* stream) {
    if (!x_f32 || !dst_codes || !dst_swizzled_scales || !dst_a_gscale_dev) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows < 0 || k <= 0 || (k & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    cudaStream_t s = (cudaStream_t)stream;
    // Padded-row scale bytes are zeroed inline by k_lt_quant_f32 -> NO cudaMemsetAsync.
    k_lt_reset_pair<<<1, 1, 0, s>>>(dst_a_gscale_dev);
    const int64_t n4 = (int64_t)rows * (int64_t)(k >> 2);
    int64_t blocks = (n4 + 255) / 256;
    if (blocks > 2048) blocks = 2048;
    if (blocks < 1) blocks = 1;
    k_lt_amax_f32<<<(unsigned)blocks, 256, 0, s>>>(x_f32, n4, dst_a_gscale_dev + 1);
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * (int64_t)(k >> 4);
    const int64_t qblocks = (total + 255) / 256;
    k_lt_quant_f32<<<(unsigned)qblocks, 256, 0, s>>>(
        x_f32, dst_codes, dst_swizzled_scales, dst_a_gscale_dev, rows, k);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

int32_t barbatos_glimmer_lt_swiglu_quant_f32(
    const float* gate_up_f32,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream) {
    if (!gate_up_f32 || !dst_codes || !dst_swizzled_scales || !dst_gscale_dev) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows < 0 || n_ff <= 0 || (n_ff & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    cudaStream_t s = (cudaStream_t)stream;
    // Padded-row scale bytes are zeroed inline by k_lt_swiglu_quant_f32 -> NO cudaMemsetAsync.
    k_lt_reset_pair<<<1, 1, 0, s>>>(dst_gscale_dev);
    const int64_t total4 = (int64_t)rows * (int64_t)(n_ff >> 2);
    int64_t blocks = (total4 + 255) / 256;
    if (blocks > 2048) blocks = 2048;
    if (blocks < 1) blocks = 1;
    k_lt_swiglu_amax_f32<<<(unsigned)blocks, 256, 0, s>>>(gate_up_f32, (int64_t)rows, n_ff, dst_gscale_dev + 1);
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * (int64_t)(n_ff >> 4);
    const int64_t qblocks = (total + 255) / 256;
    k_lt_swiglu_quant_f32<<<(unsigned)qblocks, 256, 0, s>>>(
        gate_up_f32, dst_codes, dst_swizzled_scales, dst_gscale_dev, rows, n_ff);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

int32_t barbatos_glimmer_lt_swiglu_quant_bf16(
    const void* gate_up_bf16,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream) {
    if (!gate_up_bf16 || !dst_codes || !dst_swizzled_scales || !dst_gscale_dev) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows < 0 || n_ff <= 0 || (n_ff & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    cudaStream_t s = (cudaStream_t)stream;
    // Padded-row scale bytes are zeroed inline by k_lt_swiglu_quant_bf16 -> NO cudaMemsetAsync.
    k_lt_reset_pair<<<1, 1, 0, s>>>(dst_gscale_dev);
    const uint16_t* gu = reinterpret_cast<const uint16_t*>(gate_up_bf16);
    const int64_t total4 = (int64_t)rows * (int64_t)(n_ff >> 2);
    int64_t blocks = (total4 + 255) / 256;
    if (blocks > 2048) blocks = 2048;
    if (blocks < 1) blocks = 1;
    k_lt_swiglu_amax_bf16<<<(unsigned)blocks, 256, 0, s>>>(gu, (int64_t)rows, n_ff, dst_gscale_dev + 1);
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * (int64_t)(n_ff >> 4);
    const int64_t qblocks = (total + 255) / 256;
    k_lt_swiglu_quant_bf16<<<(unsigned)qblocks, 256, 0, s>>>(
        gu, dst_codes, dst_swizzled_scales, dst_gscale_dev, rows, n_ff);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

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
    void* stream) {
    if (!x_f32 || !norm_w_f32 || !dst_codes || !dst_swizzled_scales || !dst_a_gscale_dev) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows < 0 || k <= 0 || (k & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (k > BARBATOS_GLIMMER_LT_MAX_DIM || rows > BARBATOS_GLIMMER_LT_MAX_DIM) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    cudaStream_t s = (cudaStream_t)stream;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const bool use_smem = ((int64_t)k * 4 <= 48 * 1024);
    const size_t smem_bytes = use_smem ? (size_t)k * sizeof(float) : 0u;

    if (static_a_gscale > 0.0f) {
        // ONE LAUNCH: RMSNorm + quantize from shared memory (single global read of x),
        // inline padded-row scale zeroing, no x_norm traffic, no amax pass, no memset.
        if (use_smem) {
            k_lt_rmsnorm_quant_f32_static<true><<<(unsigned)rows_pad, 256, smem_bytes, s>>>(
                x_f32, norm_w_f32, eps, static_a_gscale, dst_codes, dst_swizzled_scales,
                dst_a_gscale_dev, rows, k);
        } else {
            k_lt_rmsnorm_quant_f32_static<false><<<(unsigned)rows_pad, 256, 0, s>>>(
                x_f32, norm_w_f32, eps, static_a_gscale, dst_codes, dst_swizzled_scales,
                dst_a_gscale_dev, rows, k);
        }
        cudaError_t e = cudaGetLastError();
        return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
    }

    // Dynamic tensor amax path (requires x_norm_scratch_opt).
    if (!x_norm_scratch_opt) return BARBATOS_GLIMMER_LT_ERR_ARG;
    k_lt_reset_pair<<<1, 1, 0, s>>>(dst_a_gscale_dev);
    if (use_smem) {
        k_lt_rmsnorm_amax_f32<true><<<(unsigned)rows, 256, smem_bytes, s>>>(
            x_f32, norm_w_f32, eps, x_norm_scratch_opt, dst_a_gscale_dev + 1, rows, k);
    } else {
        k_lt_rmsnorm_amax_f32<false><<<(unsigned)rows, 256, 0, s>>>(
            x_f32, norm_w_f32, eps, x_norm_scratch_opt, dst_a_gscale_dev + 1, rows, k);
    }
    const int64_t total = (int64_t)rows_pad * (int64_t)(k >> 4);
    const int64_t qblocks = (total + 255) / 256;
    k_lt_quant_f32<<<(unsigned)qblocks, 256, 0, s>>>(
        x_norm_scratch_opt, dst_codes, dst_swizzled_scales, dst_a_gscale_dev, rows, k);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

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
    void* stream) {
    if (!sublayer_bf16 || !post_norm_w_f32 || !residual_inout_f32 || !next_norm_w_f32 ||
        !dst_codes || !dst_swizzled_scales || !dst_a_gscale_dev) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows < 0 || k <= 0 || (k & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (k > 12288 || rows > BARBATOS_GLIMMER_LT_MAX_DIM) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (ablate_rank < 0 || ablate_rank > 2) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (((reinterpret_cast<uintptr_t>(sublayer_bf16) & 7u) != 0) ||
        ((reinterpret_cast<uintptr_t>(post_norm_w_f32) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(next_norm_w_f32) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(residual_inout_f32) & 15u) != 0)) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    const int rank = (ablate_rank > 0 && ablate_v_f32 && ablate_s_f32) ? ablate_rank : 0;
    if (rank > 0 && ((reinterpret_cast<uintptr_t>(ablate_v_f32) & 15u) != 0)) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    const bool use_static = (static_next_gscale > 0.0f);
    if (!use_static && !x_norm_scratch_opt) return BARBATOS_GLIMMER_LT_ERR_ARG;

    cudaStream_t s = (cudaStream_t)stream;
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const size_t smem_bytes = (size_t)k * sizeof(float);
    const uint16_t* sub = reinterpret_cast<const uint16_t*>(sublayer_bf16);

    if (use_static) {
        // ONE LAUNCH: BF16 sublayer -> ablation -> post-RMSNorm + residual add (in-place) ->
        // next RMSNorm + NVFP4 quantize directly from SMEM (single global read of sublayer,
        // zero x re-read, zero x_norm traffic, inline padded-row scale zeroing, no memset).
        k_lt_post_add_rmsnorm_quant_bf16<true><<<(unsigned)rows_pad, 256, smem_bytes, s>>>(
            sub, post_norm_w_f32, ablate_v_f32, ablate_s_f32, rank, post_eps,
            residual_inout_f32, next_norm_w_f32, next_eps, static_next_gscale, nullptr,
            dst_codes, dst_swizzled_scales, dst_a_gscale_dev, rows, k);
    } else {
        // Dynamic tensor amax: reset pair -> fused post+add+next-RMSNorm/amax -> quantize.
        k_lt_reset_pair<<<1, 1, 0, s>>>(dst_a_gscale_dev);
        k_lt_post_add_rmsnorm_quant_bf16<false><<<(unsigned)rows_pad, 256, smem_bytes, s>>>(
            sub, post_norm_w_f32, ablate_v_f32, ablate_s_f32, rank, post_eps,
            residual_inout_f32, next_norm_w_f32, next_eps, 0.0f, x_norm_scratch_opt,
            dst_codes, dst_swizzled_scales, dst_a_gscale_dev, rows, k);
        const int64_t total = (int64_t)rows_pad * (int64_t)(k >> 4);
        const int64_t qblocks = (total + 255) / 256;
        k_lt_quant_f32<<<(unsigned)qblocks, 256, 0, s>>>(
            x_norm_scratch_opt, dst_codes, dst_swizzled_scales, dst_a_gscale_dev, rows, k);
    }
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

int32_t barbatos_glimmer_lt_swiglu_quant_bf16_ex(
    const void* gate_up_bf16,
    float static_a_gscale,
    uint8_t* dst_codes,
    uint8_t* dst_swizzled_scales,
    float* dst_gscale_dev,
    int32_t rows,
    int32_t n_ff,
    void* stream) {
    if (!gate_up_bf16 || !dst_codes || !dst_swizzled_scales || !dst_gscale_dev) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows < 0 || n_ff <= 0 || (n_ff & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    if (!(static_a_gscale > 0.0f)) {
        // Dynamic amax path (memset-free).
        return barbatos_glimmer_lt_swiglu_quant_bf16(
            gate_up_bf16, dst_codes, dst_swizzled_scales, dst_gscale_dev, rows, n_ff, stream);
    }
    // ONE LAUNCH static-scale path: read gate_up once, quantize with calibrated input_scale,
    // zero padded-row scales inline, write dst_gscale_dev[0] = static_a_gscale.
    cudaStream_t s = (cudaStream_t)stream;
    const uint16_t* gu = reinterpret_cast<const uint16_t*>(gate_up_bf16);
    const int32_t rows_pad = lt_round_up_i32(rows, 128);
    const int64_t total = (int64_t)rows_pad * (int64_t)(n_ff >> 4);
    const int64_t qblocks = (total + 255) / 256;
    k_lt_swiglu_quant_bf16_static<<<(unsigned)qblocks, 256, 0, s>>>(
        gu, dst_codes, dst_swizzled_scales, dst_gscale_dev, static_a_gscale, rows, n_ff);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? BARBATOS_GLIMMER_LT_OK : BARBATOS_GLIMMER_LT_ERR_CUDA;
}

// Shared prequantized GEMM driver. `out_ptr` is either float* (out_bf16=0) or bf16 (out_bf16=1).
static int32_t lt_gemm_prequant(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const uint8_t* x_codes,
    const uint8_t* x_scales,
    const float* x_gscale_dev,
    void* out_ptr,
    float* d_alpha_tmp,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t out_bf16,
    void* stream) {
    if (!ctx || !w_codes || !w_scales || !x_codes || !x_scales || !x_gscale_dev || !out_ptr) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows < 0 || out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    if (rows > BARBATOS_GLIMMER_LT_MAX_DIM || out_dim > BARBATOS_GLIMMER_LT_MAX_DIM ||
        in_dim > BARBATOS_GLIMMER_LT_MAX_DIM) return BARBATOS_GLIMMER_LT_ERR_ARG;

    cudaStream_t s = (cudaStream_t)stream;
    if (rows <= lt_gemv_max_m()) {
        return lt_launch_gemv(
            w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev,
            out_ptr, rows, out_dim, in_dim, out_bf16, s);
    }
    LtPlan* p = lt_plan_find(ctx, rows, out_dim, in_dim, out_bf16);
    if (!p) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(s, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return BARBATOS_GLIMMER_LT_ERR_NOT_PREWARMED;
        }
        p = lt_plan_build(ctx, rows, out_dim, in_dim, out_bf16);
        if (!p) return BARBATOS_GLIMMER_LT_ERR_CUBLAS;
    }

    float* d_alpha = d_alpha_tmp ? d_alpha_tmp : ctx->d_alpha;
    // Device-side alpha = a_gscale * w_gscale (zero host sync, graph safe).
    k_lt_alpha<<<1, 1, 0, s>>>(d_alpha, x_gscale_dev, w_gscale);

    const uint8_t* xc = x_codes;
    const uint8_t* xs = x_scales;
    if (p->need_pad) {
        const int64_t row_bytes = (int64_t)(in_dim >> 1);
        const int64_t src_bytes = (int64_t)rows * row_bytes;
        const int64_t total_bytes = (int64_t)p->m_cublas * row_bytes;
        const int64_t n16 = total_bytes >> 4;
        const unsigned blocks = (unsigned)((n16 + 1 + 255) / 256);
        k_lt_pad_x_codes<<<blocks, 256, 0, s>>>(
            x_codes, reinterpret_cast<uint8_t*>(p->pad_x_codes), src_bytes, total_bytes);
        xc = reinterpret_cast<const uint8_t*>(p->pad_x_codes);
    }

    void* scA = const_cast<void*>(reinterpret_cast<const void*>(w_scales));
    void* scB = const_cast<void*>(reinterpret_cast<const void*>(xs));
    cublasStatus_t st = cublasLtMatmulDescSetAttribute(
        p->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scA, sizeof(scA));
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(
            p->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scB, sizeof(scB));
    }
    if (st != CUBLAS_STATUS_SUCCESS) return BARBATOS_GLIMMER_LT_ERR_CUBLAS;

    void* out_dev = out_ptr;
    if (p->need_pad || p->need_convert) out_dev = p->tmp_out;

    st = cublasLtMatmul(
        ctx->lt, p->desc, d_alpha, w_codes, p->lA, xc, p->lB, ctx->d_zero,
        out_dev, p->lC, out_dev, p->lC, &p->algo,
        ctx->workspace, ctx->workspace_bytes, s);
    if (st != CUBLAS_STATUS_SUCCESS) return BARBATOS_GLIMMER_LT_ERR_CUBLAS;

    if (p->need_pad || p->need_convert) {
        const int64_t n = (int64_t)rows * (int64_t)out_dim;
        const int32_t src_bf16 = p->actual_bf16;
        const int32_t dst_bf16 = out_bf16;
        if (src_bf16 == dst_bf16) {
            const int64_t elem = src_bf16 ? 2 : 4;
            const int64_t nbytes = n * elem;
            const int64_t n16 = nbytes >> 4;
            const unsigned blocks = (unsigned)((n16 + 1 + 255) / 256);
            k_lt_copy_bytes<<<blocks, 256, 0, s>>>(
                reinterpret_cast<const uint8_t*>(p->tmp_out),
                reinterpret_cast<uint8_t*>(out_ptr), nbytes);
        } else if (src_bf16 && !dst_bf16) {
            const int64_t n4 = n >> 2;
            const unsigned blocks = (unsigned)((n4 + 1 + 255) / 256);
            k_lt_bf16_to_f32<<<blocks, 256, 0, s>>>(
                reinterpret_cast<const uint16_t*>(p->tmp_out),
                reinterpret_cast<float*>(out_ptr), n);
        } else {
            const int64_t n4 = n >> 2;
            const unsigned blocks = (unsigned)((n4 + 1 + 255) / 256);
            k_lt_f32_to_bf16<<<blocks, 256, 0, s>>>(
                reinterpret_cast<const float*>(p->tmp_out),
                reinterpret_cast<uint16_t*>(out_ptr), n);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return BARBATOS_GLIMMER_LT_ERR_CUDA;
    }
    return BARBATOS_GLIMMER_LT_OK;
}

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
    void* stream) {
    return lt_gemm_prequant(ctx, w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev,
                            out_f32, d_alpha_tmp, rows, out_dim, in_dim, 0, stream);
}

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
    void* stream) {
    return lt_gemm_prequant(ctx, w_codes, w_scales, w_gscale, x_codes, x_scales, x_gscale_dev,
                            out_bf16, d_alpha_tmp, rows, out_dim, in_dim, 1, stream);
}

static int32_t lt_gemm_full(
    BarbatosGlimmerLtCtx* ctx,
    const uint8_t* w_codes,
    const uint8_t* w_scales,
    float w_gscale,
    const float* x_f32,
    void* out_ptr,
    void* scratch,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    int32_t out_bf16,
    void* stream) {
    if (!ctx || !w_codes || !w_scales || !x_f32 || !out_ptr || !scratch) {
        return BARBATOS_GLIMMER_LT_ERR_ARG;
    }
    if (rows < 0 || out_dim <= 0 || in_dim <= 0 || (in_dim & 63) != 0) return BARBATOS_GLIMMER_LT_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_LT_OK;
    size_t co = 0, so = 0, go = 0, ao = 0, bo = 0;
    barbatos_glimmer_lt_scratch_layout(rows, in_dim, &co, &so, &go, &ao, &bo);
    uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
    uint8_t* codes = base + co;
    uint8_t* scales = base + so;
    float* gpair = reinterpret_cast<float*>(base + go);
    float* alpha = reinterpret_cast<float*>(base + ao);
    int32_t rc = barbatos_glimmer_lt_quant_f32(x_f32, codes, scales, gpair, rows, in_dim, stream);
    if (rc != 0) return rc;
    return lt_gemm_prequant(ctx, w_codes, w_scales, w_gscale, codes, scales, gpair,
                            out_ptr, alpha, rows, out_dim, in_dim, out_bf16, stream);
}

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
    void* stream) {
    return lt_gemm_full(ctx, w_codes, w_scales, w_gscale, x_f32, out_f32, scratch,
                        rows, out_dim, in_dim, 0, stream);
}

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
    void* stream) {
    return lt_gemm_full(ctx, w_codes, w_scales, w_gscale, x_f32, out_bf16, scratch,
                        rows, out_dim, in_dim, 1, stream);
}

}  // extern "C"
