// dsv41_ops.cu - DeepSeek-V4.1-Flash-1214 non-MoE Blackwell CUDA kernels (multi-session).
//
// Ported from MIT Basalt 0.6:
//   src/models/deepseek41/kernels/engram.cu        (MIT, Copyright (c) 2023-2026 The ggml authors)
//   src/models/deepseek41/kernels/attn_mqa.cu      (MIT, Copyright (c) 2023-2026 The ggml authors)
//   src/models/deepseek41/kernels/attn_index.cu    (MIT, Copyright (c) 2023-2026 The ggml authors)
//   src/models/deepseek41/kernels/attn_out_grouped.cu (MIT, Copyright (c) 2023-2026 The ggml authors)
//   src/models/deepseek41/kernels/q_path.cu        (MIT, Copyright (c) 2023-2026 The ggml authors)
//   src/models/deepseek41/kernels/cache_rows.cuh   (MIT, Copyright (c) 2026 Peasant Smith / Project
//                                                   Maya contributors; Niko1221 / Strata contributors)
//   src/kernels/cuda/mhc.cu                        (MIT, Copyright (c) 2023-2026 The ggml authors)
//   include/basalt/kernels/mqa_chunk.cuh           (MIT, Copyright (c) 2023-2026 The ggml authors)
//
// Generalised to flat multi-session batches: n_rows (1..256) tokens of arbitrary concurrent slots,
// per-row slot_ids and positions, per-slot ring / compressed-KV / index-key / compressor-state
// pointer tables, all read on device so one CUDA graph serves any lane permutation.
//
// Compile without --use_fast_math to keep IEEE FP32 parity across the 40-layer chain.

#include "barbatos_dsv41_ops.h"
#include "barbatos_dsv41_dense_cta.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

// ---- shared device helpers ---------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Fixed-order block sum (warp tree, then warps in order); every thread gets the result.
// `red` must hold at least blockDim.x / 32 floats. All threads of the block must call it.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += red[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }

inline int check_launch_host() {
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? DSV41_OPS_OK : (int) e;
}

// ---- packed cache row codecs (cache_rows.cuh) ---------------------------------------------------

// 2^ceil(log2(x)) for a positive normal x
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

__device__ __forceinline__ uint32_t e4m3_code(float v) {
    return (uint32_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float e4m3_value(uint32_t q) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3)));
}

// nearest E2M1 code (magnitudes 0 .5 1 1.5 2 3 4 6 as 0..7, bit 3 the sign), ties to even
__device__ __forceinline__ uint32_t e2m1_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

// E2M1 code's value times 2^-14, exact in fp16
__device__ __forceinline__ float e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}

// UE8M0 scale byte's value: the byte is the fp32 exponent, 2^(b - 127)
__device__ __forceinline__ float ue8m0_value(uint32_t b) { return __uint_as_float(b << 23); }

// Largest magnitude over `group` consecutive lanes (group a power of two up to 32).
__device__ __forceinline__ float group_amax(float v, int group) {
    float a = fabsf(v);
    for (int o = group / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

// Window row: E4M3 with a power-of-two scale per 32. Codes at row[c], scales at row[d + c / 32].
__device__ __forceinline__ void put_fp8(float v, int c, int d, uint8_t* row) {
    const float s = pow2_ceil(fmaxf(group_amax(v, 32), 1e-4f) * (1.0f / 448.0f));
    row[c] = (uint8_t) e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f));
    if ((c & 31) == 0) row[d + c / 32] = (uint8_t) (__float_as_uint(s) >> 23);
}

// E2M1 code pairs: the even value in the low nibble of byte c / 2
__device__ __forceinline__ void put_e2m1(uint32_t code, int c, uint8_t* row) {
    const uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);
    if ((c & 1) == 0) row[c / 2] = (uint8_t) (code | (hi << 4));
}

// Compressed row: E2M1 with an E4M3 scale per 16. Codes at row[c / 2], scales at row[d / 2 + c / 16].
__device__ __forceinline__ void put_fp4(float v, int c, int d, uint8_t* row) {
    const uint32_t sc = e4m3_code(fmaxf(group_amax(v, 16), 6.0f * 0.001953125f) / 6.0f);
    const float s = e4m3_value(sc);
    put_e2m1(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)), c, row);
    if ((c & 15) == 0) row[d / 2 + c / 16] = (uint8_t) sc;
}

// Power-of-two scale per 32 of an E2M1 group (index keys and queries).
__device__ __forceinline__ float fp4p_scale(float v) {
    return pow2_ceil(fmaxf(group_amax(v, 32), 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
}

// Index key row: E2M1 with a power-of-two scale per 32. Codes at row[c / 2], scales at row[d / 2 + c / 32].
__device__ __forceinline__ void put_fp4p(float v, int c, int d, uint8_t* row) {
    const float s = fp4p_scale(v);
    put_e2m1(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)), c, row);
    if ((c & 31) == 0) row[d / 2 + c / 32] = (uint8_t) (__float_as_uint(s) >> 23);
}

// The value an index key's rounding gives, for the queries (which stay fp32).
__device__ __forceinline__ float round_fp4p(float v) {
    const float s = fp4p_scale(v);
    return e2m1_value14(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f))) * 16384.0f * s;
}

// E4M3 codes with a UE8M0 scale (window rows): n of 2 or 4 values.
template <int n>
__device__ __forceinline__ void fp8_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = ue8m0_value(scale);
#pragma unroll
    for (int i = 0; i < n; i += 2) {
        const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) ((codes >> (8 * i)) & 0xffffu), __NV_E4M3));
        const float2 f = __half22float2(h);
        k[i] = f.x * s;
        k[i + 1] = f.y * s;
    }
}

// E2M1 codes with an E4M3 scale (compressed rows): n of 2, 4 or 8 values.
template <int n>
__device__ __forceinline__ void fp4_values(uint32_t codes, uint32_t scale, float* k) {
    const __half2 s = __half2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale, __NV_E4M3)));
    const uint32_t lo = codes & 0x0f0f0f0fu, hi = (codes >> 4) & 0x0f0f0f0fu;   // even and odd values
    const uint32_t l = ((lo & 0x07070707u) << 1) | ((lo & 0x08080808u) << 4);
    const uint32_t h = ((hi & 0x07070707u) << 1) | ((hi & 0x08080808u) << 4);
    const uint32_t a = __byte_perm(l, h, 0x5140), b = __byte_perm(l, h, 0x7362);   // values 0..3, 4..7
#pragma unroll
    for (int p = 0; p < n / 2; ++p) {
        const uint32_t bits = __byte_perm(p < 2 ? a : b, 0u, (p & 1) ? 0x3424 : 0x1404);
        const float2 f = __half22float2(__hmul2(__hmul2(*reinterpret_cast<const __half2*>(&bits), __float2half2_rn(16384.0f)), s));
        k[2 * p] = f.x;
        k[2 * p + 1] = f.y;
    }
}

// E2M1 codes with a UE8M0 scale (index keys): n of up to 8 values.
template <int n>
__device__ __forceinline__ void fp4p_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = ue8m0_value(scale) * 16384.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) k[i] = e2m1_value14(codes >> (4 * i)) * s;
}

// Interleaved rotation of the pair (x0, x1) at pair index `pair`, no magnitude scaling.
__device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float freq) {
    float s, c;
    sincosf(pos * freq, &s, &c);
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// Rotation with Basalt's RopeTable mscale and optional inverse (attention output).
__device__ __forceinline__ void rotate_pair_rope(float& x0, float& x1, float pos, float step, float mscale,
                                                 bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// =================================================================================================
// 1. Manifold-constrained hyper-connections (mHC) - port of src/kernels/cuda/mhc.cu
// =================================================================================================

constexpr int kHcMult = BARBATOS_DSV41_OPS_HC_MULT;
constexpr int kHcCoef = BARBATOS_DSV41_OPS_HC_COEF;
constexpr int kHcSplits = BARBATOS_DSV41_OPS_HC_SPLITS;
constexpr int kHcSlots = kHcCoef + 1;   // per partial: 24 dot products and the sum of squares
constexpr int kHcThreads = 256;

__device__ void hc_partial(const float* __restrict__ x, const float* __restrict__ fn, int flat, int split, int mix,
                           float* __restrict__ part, float* red) {
    const int len = flat / kHcSplits;
    const int base = split * len;
    const float4* xv = reinterpret_cast<const float4*>(x + base);
    const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
    float dot = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < len / 4; i += kHcThreads) {
        const float4 a = xv[i], w = wv[i];
        dot = fmaf(a.x, w.x, dot); dot = fmaf(a.y, w.y, dot); dot = fmaf(a.z, w.z, dot); dot = fmaf(a.w, w.w, dot);
        if (mix == 0) { ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss); ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss); }
    }
    dot = block_sum(dot, red);
    if (mix == 0) ss = block_sum(ss, red);
    if (threadIdx.x == 0) {
        part[mix] = dot;
        if (mix == 0) part[kHcCoef] = ss;
    }
}

__global__ void hc_partial_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat,
                                  float* __restrict__ ws) {
    __shared__ float red[kHcThreads / 32];
    const int split = blockIdx.x, mix = blockIdx.y, t = blockIdx.z;
    hc_partial(x + (size_t) t * flat, fn, flat, split, mix, ws + ((size_t) t * kHcSplits + split) * kHcSlots, red);
}

// Same partials as hc_partial_kernel, every mix and kHcTok tokens a block, identical summation order.
constexpr int kHcTok = 8;
constexpr int kHcMaxV = 3;
constexpr int kHcTokMin = 64;
__global__ void __launch_bounds__(kHcThreads) hc_partial_tok_kernel(const float* __restrict__ x,
                                                                    const float* __restrict__ fn, int flat,
                                                                    float* __restrict__ ws) {
    __shared__ float red[kHcSlots][kHcTok][kHcThreads / 32];
    const int split = blockIdx.x, t0 = blockIdx.y * kHcTok;
    const int len = flat / kHcSplits, base = split * len, n4 = len / 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 xv[kHcTok][kHcMaxV];
    float ss[kHcTok];
#pragma unroll
    for (int t = 0; t < kHcTok; ++t) {
        ss[t] = 0.f;
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = threadIdx.x + c * kHcThreads;
            if (i < n4) {
                const float4 a = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * flat + base)[i];
                xv[t][c] = a;
                ss[t] = fmaf(a.x, a.x, ss[t]); ss[t] = fmaf(a.y, a.y, ss[t]);
                ss[t] = fmaf(a.z, a.z, ss[t]); ss[t] = fmaf(a.w, a.w, ss[t]);
            }
        }
        const float s = warp_sum(ss[t]);
        if (lane == 0) red[kHcCoef][t][warp] = s;
    }
    for (int mix = 0; mix < kHcCoef; ++mix) {
        const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
        float4 w[kHcMaxV];
#pragma unroll
        for (int c = 0; c < kHcMaxV; ++c) {
            const int i = threadIdx.x + c * kHcThreads;
            if (i < n4) w[c] = wv[i];
        }
#pragma unroll
        for (int t = 0; t < kHcTok; ++t) {
            float dot = 0.f;
#pragma unroll
            for (int c = 0; c < kHcMaxV; ++c) {
                const int i = threadIdx.x + c * kHcThreads;
                if (i < n4) {
                    const float4 a = xv[t][c];
                    dot = fmaf(a.x, w[c].x, dot); dot = fmaf(a.y, w[c].y, dot);
                    dot = fmaf(a.z, w[c].z, dot); dot = fmaf(a.w, w[c].w, dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) red[mix][t][warp] = dot;
        }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < kHcSlots * kHcTok; k += kHcThreads) {
        const int t = k / kHcSlots, mix = k % kHcSlots;
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < kHcThreads / 32; ++i) r += red[mix][t][i];
        ws[((size_t) (t0 + t) * kHcSplits + split) * kHcSlots + mix] = r;
    }
}

// One token, one warp. Lanes 0..23 own a mix; lanes 0..15 (mirrored on 16..31) run Sinkhorn on comb.
__device__ void hc_coef_token(const float* __restrict__ ws, const float* __restrict__ scale,
                              const float* __restrict__ base, int flat, float rms_eps, float hc_eps, int iters,
                              float* __restrict__ coef) {
    __shared__ float mix_s[32];
    const int lane = threadIdx.x & 31;
    float ss = 0.f;
    for (int s = 0; s < kHcSplits; ++s) ss += ws[(size_t) s * kHcSlots + kHcCoef];
    const float rs = rsqrtf(ss / (float) flat + rms_eps);
    float m = 0.f;
    if (lane < kHcCoef) {
        for (int s = 0; s < kHcSplits; ++s) m += ws[(size_t) s * kHcSlots + lane];
        m *= rs;
    }
    mix_s[lane] = m;
    __syncwarp();
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    if (lane < 4) coef[lane] = sigmoidf_(mix_s[lane] * sc0 + base[lane]) + hc_eps;
    else if (lane < 8) coef[lane] = 2.f * sigmoidf_(mix_s[lane] * sc1 + base[lane]);
    const int e = lane & 15;   // comb element e = src*4 + dst
    float v = mix_s[8 + e] * sc2 + base[8 + e];
    float mx = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    v = expf(v - mx);
    float sm = v + __shfl_xor_sync(0xffffffffu, v, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    v = v / sm + hc_eps;
    for (int it = 0; it < iters; ++it) {
        if (it > 0) {
            float r = v + __shfl_xor_sync(0xffffffffu, v, 1);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            v = v / (r + hc_eps);
        }
        float c = v + __shfl_xor_sync(0xffffffffu, v, 4);
        c += __shfl_xor_sync(0xffffffffu, c, 8);
        v = v / (c + hc_eps);
    }
    if (lane < 16) coef[8 + e] = v;
}

__global__ void hc_coef_kernel(const float* __restrict__ ws, const float* __restrict__ scale,
                               const float* __restrict__ base, int flat, float rms_eps, float hc_eps, int iters,
                               float* __restrict__ coef) {
    const int t = blockIdx.x;
    hc_coef_token(ws + (size_t) t * kHcSplits * kHcSlots, scale, base, flat, rms_eps, hc_eps, iters,
                  coef + (size_t) t * kHcCoef);
}

__device__ __forceinline__ void hc_pre_col(const float* __restrict__ x, const float* __restrict__ pre, int n_embd,
                                           int i, float* __restrict__ out) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    const int n4 = n_embd >> 2;
    float4 acc = xv[i];
    acc.x *= pre[0]; acc.y *= pre[0]; acc.z *= pre[0]; acc.w *= pre[0];
#pragma unroll
    for (int s = 1; s < kHcMult; ++s) {
        const float4 v = xv[(size_t) s * n4 + i];
        acc.x = fmaf(v.x, pre[s], acc.x); acc.y = fmaf(v.y, pre[s], acc.y);
        acc.z = fmaf(v.z, pre[s], acc.z); acc.w = fmaf(v.w, pre[s], acc.w);
    }
    reinterpret_cast<float4*>(out)[i] = acc;
}

__global__ void hc_pre_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride, int n_embd,
                              float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    hc_pre_col(x + (size_t) t * kHcMult * n_embd, p, n_embd, i, out + (size_t) t * n_embd);
}

__device__ __forceinline__ void hc_post_col(const float* __restrict__ f, const float* __restrict__ x,
                                            const float* __restrict__ coef, int n_embd, int i,
                                            float* __restrict__ out) {
    const int n4 = n_embd >> 2;
    const float4 fv = reinterpret_cast<const float4*>(f)[i];
    float4 xs[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) xs[s] = reinterpret_cast<const float4*>(x)[(size_t) s * n4 + i];
#pragma unroll
    for (int d = 0; d < kHcMult; ++d) {
        const float post = coef[4 + d];
        float4 o = make_float4(fv.x * post, fv.y * post, fv.z * post, fv.w * post);
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            const float c = coef[8 + s * 4 + d];
            o.x = fmaf(xs[s].x, c, o.x); o.y = fmaf(xs[s].y, c, o.y);
            o.z = fmaf(xs[s].z, c, o.z); o.w = fmaf(xs[s].w, c, o.w);
        }
        reinterpret_cast<float4*>(out)[(size_t) d * n4 + i] = o;
    }
}

__global__ void hc_post_kernel(const float* __restrict__ f, const float* __restrict__ x,
                               const float* __restrict__ coef, int coef_stride, int n_embd, float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    hc_post_col(f + (size_t) t * n_embd, x + (size_t) t * kHcMult * n_embd, coef + (size_t) t * coef_stride, n_embd,
                i, out + (size_t) t * kHcMult * n_embd);
}

__global__ void hc_expand_kernel(const float* __restrict__ emb, float* __restrict__ x, int n_embd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_embd >> 2;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(emb + (size_t) t * n_embd)[i];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) reinterpret_cast<float4*>(x + ((size_t) t * kHcMult + s) * n_embd)[i] = v;
}

// =================================================================================================
// 2. Engram residual gating - port of engram.cu (+ IQ4_NL row decode)
// =================================================================================================

constexpr int kEngramThreads = 256;
__device__ __constant__ int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,  38,  53,  69,  89,  113};

__global__ void engram_dequant_iq4nl_kernel(const uint8_t* __restrict__ rows, float* __restrict__ out, int n_rows) {
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    if (r >= n_rows || i >= 256) return;
    const int blk = i >> 5, j = i & 31;
    const uint8_t* b = rows + (size_t) r * 144 + (size_t) blk * 18;
    const __half d = *reinterpret_cast<const __half*>(b);
    const uint8_t q = b[2 + (j & 15)];
    const int nib = (j < 16) ? (q & 0x0f) : (q >> 4);
    out[(size_t) r * 256 + i] = __half2float(d) * (float) kIq4Nl[nib];
}

__global__ void engram_copy_f32_kernel(const float* __restrict__ rows, float* __restrict__ out, int n_rows) {
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    if (r >= n_rows || i >= 256) return;
    out[(size_t) r * 256 + i] = rows[(size_t) r * 256 + i];
}

// Engram projection: kv_out[r][o] = dot(engram_kv[o][0..6144), rows_f32[r][0..6144)).
// One warp per output row, NT tokens per weight read; weights are bf16 [5*n_embd][6144].
template <int NT>
__global__ void engram_project_kernel(const float* __restrict__ rows_f32, const uint16_t* __restrict__ w,
                                      float* __restrict__ kv_out, int n_rows, int n_embd) {
    constexpr int kIn = BARBATOS_DSV41_OPS_ENGRAM_COLS * BARBATOS_DSV41_OPS_ENGRAM_ROW_VALUES;   // 6144
    const int out_dim = 5 * n_embd;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    if (o >= out_dim) return;
    const int r0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    const uint16_t* wr = w + (size_t) o * kIn;
    for (int c = lane; c < kIn; c += 32) {
        const float wv = bf16_to_f32(wr[c]);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int r = r0 + t;
            if (r < n_rows) acc[t] = fmaf(wv, rows_f32[(size_t) r * kIn + c], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        const int r = r0 + t;
        if (lane == 0 && r < n_rows) kv_out[(size_t) r * out_dim + o] = s;
    }
}

// One (row, stream copy): reads its stream, key copy and gate row; adds gate * value to its stream.
__device__ void engram_copy(const float* __restrict__ key, const float* __restrict__ value,
                            const float* __restrict__ gate_w, float keep, int n_embd, float rms_eps,
                            float* __restrict__ x, float* red) {
    const int n4 = n_embd >> 2;
    float xx = 0.f, kk = 0.f, xkg = 0.f;
    for (int i = threadIdx.x; i < n4; i += kEngramThreads) {
        const float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 b = reinterpret_cast<const float4*>(key)[i];
        const float4 g = reinterpret_cast<const float4*>(gate_w)[i];
        xx = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, xx))));
        kk = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, kk))));
        xkg = fmaf(a.x * b.x, g.x, fmaf(a.y * b.y, g.y, fmaf(a.z * b.z, g.z, fmaf(a.w * b.w, g.w, xkg))));
    }
    xx = block_sum(xx, red);
    kk = block_sum(kk, red);
    xkg = block_sum(xkg, red);
    const float rx = rsqrtf(xx / (float) n_embd + rms_eps);
    const float rk = rsqrtf(kk / (float) n_embd + rms_eps);
    const float dot = xkg * rx * rk * rsqrtf((float) n_embd);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = keep / (1.f + expf(-copysignf(mag, dot)));
    for (int i = threadIdx.x; i < n4; i += kEngramThreads) {
        float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 v = reinterpret_cast<const float4*>(value)[i];
        a.x = fmaf(v.x, gate, a.x); a.y = fmaf(v.y, gate, a.y);
        a.z = fmaf(v.z, gate, a.z); a.w = fmaf(v.w, gate, a.w);
        reinterpret_cast<float4*>(x)[i] = a;
    }
}

__global__ void engram_gate_add_kernel(const float* __restrict__ kv, const float* __restrict__ gate_w,
                                       const float* __restrict__ keep, int n_embd, float rms_eps,
                                       float* __restrict__ x) {
    __shared__ float red[kEngramThreads / 32];
    const int t = blockIdx.x / kHcMult, c = blockIdx.x % kHcMult;
    const float* kvt = kv + (size_t) t * (kHcMult + 1) * n_embd;
    engram_copy(kvt + (size_t) c * n_embd, kvt + (size_t) kHcMult * n_embd, gate_w + (size_t) c * n_embd,
                keep ? keep[t] : 1.f, n_embd, rms_eps, x + ((size_t) t * kHcMult + c) * n_embd, red);
}

// =================================================================================================
// 3. SWA-128 ring write, compressed KV write, indexer key write (attn_index.cu)
// =================================================================================================

constexpr int kLatent = BARBATOS_DSV41_OPS_LATENT;
constexpr int kRopeDim = BARBATOS_DSV41_OPS_QK_ROPE_HEAD_DIM;
constexpr int kWindowSlots = BARBATOS_DSV41_OPS_WINDOW_SLOTS;
constexpr int kWinRowBytes = BARBATOS_DSV41_OPS_WIN_ROW_BYTES_FP8;
constexpr int kCompRowBytes = BARBATOS_DSV41_OPS_COMP_ROW_BYTES_FP8;
constexpr int kIdxDim = BARBATOS_DSV41_OPS_IDX_DIM;
constexpr int kIdxRowBytes = BARBATOS_DSV41_OPS_IDX_ROW_BYTES_FP8;
constexpr int kIdxHeads = BARBATOS_DSV41_OPS_IDX_HEADS;
constexpr int kTopK = BARBATOS_DSV41_OPS_IDX_TOP_K;
constexpr int kMaxCandBlocks = BARBATOS_DSV41_OPS_CAND_BLOCKS;
constexpr int kNoRow = -1;

__device__ __forceinline__ void put_win(float o, int c, uint8_t* ring, size_t r, bool packed) {
    if (packed) put_fp8(o, c, kLatent, ring + r * kWinRowBytes);
    else reinterpret_cast<__half*>(ring)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_comp(float o, int c, uint8_t* rows, size_t r, bool packed) {
    if (packed) put_fp4(o, c, kLatent, rows + r * kCompRowBytes);
    else reinterpret_cast<__half*>(rows)[r * kLatent + c] = __float2half(o);
}
__device__ __forceinline__ void put_idx(float o, int c, uint8_t* rows, size_t r, bool packed) {
    if (!packed) {
        reinterpret_cast<__half*>(rows)[r * kIdxDim + c] = __float2half(o);
        return;
    }
    uint8_t* dst = rows + r * kIdxRowBytes;
    put_fp4p(o, c, kIdxDim, dst);
    if (c < kIdxRowBytes - kIdxDim / 2 - kIdxDim / 32) dst[kIdxDim / 2 + kIdxDim / 32 + c] = 0;   // padding
}

// One block per row: kv = rope(rms_norm(kv_raw) * norm_w), written to the row's slot ring.
__global__ void kv_window_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                 const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
                                 const uint64_t* __restrict__ slot_swa_ptrs, float eps,
                                 const float* __restrict__ freq, float* __restrict__ kv_out, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int row = blockIdx.x, c = threadIdx.x;
    const int pos = positions[row];
    const int slot = slot_ids[row];
    uint8_t* ring = reinterpret_cast<uint8_t*>((uintptr_t) slot_swa_ptrs[slot]);
    const float v = raw[(size_t) row * kLatent + c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int p = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * p], x1 = sh[kLatent - kRopeDim + 2 * p + 1];
        rotate_pair(x0, x1, (float) pos, freq[p]);
        o = (c & 1) ? x1 : x0;
    }
    if (kv_out) kv_out[(size_t) row * kLatent + c] = o;
    put_win(o, c, ring, (size_t) ((uint32_t) pos % kWindowSlots), packed);
}

// One block per slot (512 threads, a channel each): processes that slot's rows in ascending
// position order so a group closed inside the call sees earlier rows and the carried state.
__global__ void compress_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
                                const uint64_t* __restrict__ slot_kv_ptrs,
                                const uint64_t* __restrict__ slot_state_kv_ptrs,
                                const uint64_t* __restrict__ slot_state_score_ptrs,
                                int n_rows, int ratio, float eps, const float* __restrict__ norm_w,
                                const float* __restrict__ freq, float* __restrict__ comp_pre,
                                int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    __shared__ int s_idx[BARBATOS_DSV41_OPS_MAX_ROWS];
    __shared__ int s_cnt;
    const int slot = blockIdx.x;
    if (threadIdx.x == 0) {
        int cnt = 0;
        for (int r = 0; r < n_rows; ++r) {
            if (slot_ids[r] != slot) continue;
            const int p = positions[r];
            int i = cnt;
            while (i > 0 && positions[s_idx[i - 1]] > p) {
                s_idx[i] = s_idx[i - 1];
                --i;
            }
            s_idx[i] = r;
            ++cnt;
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt == 0) return;

    float* state_kv = reinterpret_cast<float*>((uintptr_t) slot_state_kv_ptrs[slot]);
    float* state_score = reinterpret_cast<float*>((uintptr_t) slot_state_score_ptrs[slot]);
    uint8_t* comp_kv = reinterpret_cast<uint8_t*>((uintptr_t) slot_kv_ptrs[slot]);
    const int c = threadIdx.x;
    float kv[2], sc[2];
    kv[0] = state_kv[c];
    sc[0] = state_score[c];
    kv[1] = ratio > 1 ? state_kv[kLatent + c] : 0.f;
    sc[1] = ratio > 1 ? state_score[kLatent + c] : 0.f;

    for (int k = 0; k < cnt; ++k) {
        const int row = s_idx[k];
        const int p = positions[row];
        const int sp = p % ratio;
        const float nkv = ckv[(size_t) row * kLatent + c];
        const float nsc = csc ? csc[(size_t) row * kLatent + c] : 0.f;
        if (sp == 0) { kv[0] = nkv; sc[0] = nsc; } else { kv[1] = nkv; sc[1] = nsc; }
        const bool close = (p + 1) % ratio == 0;
        if (c == 0) row_of[row] = close ? p / ratio : kNoRow;
        if (!close) continue;
        float m = sc[0];
        if (ratio > 1) m = fmaxf(m, sc[1]);
        float den = 0.f, num = 0.f;
        for (int j = 0; j < ratio; ++j) {
            const float e = expf(sc[j] - m);
            den += e;
            num += kv[j] * e;
        }
        const float comp = num / den;
        const float ss = block_sum(comp * comp, red);
        const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
        comp_pre[(size_t) row * kLatent + c] = y;
        sh[c] = y;
        __syncthreads();
        float o = y;
        if (c >= kLatent - kRopeDim) {
            const int pr = (c - (kLatent - kRopeDim)) >> 1;
            float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
            rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
            o = (c & 1) ? x1 : x0;
        }
        put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
        __syncthreads();
    }
    state_kv[c] = kv[0];
    state_score[c] = sc[0];
    if (ratio > 1) {
        state_kv[kLatent + c] = kv[1];
        state_score[kLatent + c] = sc[1];
    }
}

// Index key of a closed group: rms_norm(w_idx_k . comp_pre) * norm_w, rotated at the group's
// first position (pos + 1 - ratio). One block of 128 threads per row; thread c owns dim c.
template <bool kBf16>
__global__ void __launch_bounds__(128) index_key_kernel(const float* __restrict__ comp_pre,
                                                        const int32_t* __restrict__ row_of,
                                                        const int32_t* __restrict__ slot_ids,
                                                        const int32_t* __restrict__ positions,
                                                        const uint64_t* __restrict__ slot_ik_ptrs,
                                                        const void* __restrict__ w_idx_k,
                                                        const float* __restrict__ norm_w, int ratio, float eps,
                                                        const float* __restrict__ freq, bool packed) {
    __shared__ float x[kLatent];
    __shared__ float y[kIdxDim];
    __shared__ float red[32];
    const int row = blockIdx.x;
    const int row_id = row_of[row];
    if (row_id < 0) return;
    const int slot = slot_ids[row];
    uint8_t* ik = reinterpret_cast<uint8_t*>((uintptr_t) slot_ik_ptrs[slot]);
    for (int i = threadIdx.x; i < kLatent; i += 128) x[i] = comp_pre[(size_t) row * kLatent + i];
    __syncthreads();
    const int o = threadIdx.x;
    float acc = 0.f;
    if constexpr (kBf16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_idx_k) + (size_t) o * kLatent;
#pragma unroll 4
        for (int c = 0; c < kLatent; ++c) acc = fmaf(bf16_to_f32(wr[c]), x[c], acc);
    } else {
        const float* wr = reinterpret_cast<const float*>(w_idx_k) + (size_t) o * kLatent;
#pragma unroll 4
        for (int c = 0; c < kLatent; ++c) acc = fmaf(wr[c], x[c], acc);
    }
    const float v = acc;
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kIdxDim + eps);
    y[o] = v * r * norm_w[o];
    __syncthreads();
    float outv = y[o];
    if (o >= kIdxDim - kRopeDim) {
        const int pr = (o - (kIdxDim - kRopeDim)) >> 1;
        float x0 = y[kIdxDim - kRopeDim + 2 * pr], x1 = y[kIdxDim - kRopeDim + 2 * pr + 1];
        rotate_pair(x0, x1, (float) (positions[row] + 1 - ratio), freq[pr]);
        outv = (o & 1) ? x1 : x0;
    }
    put_idx(outv, o, ik, (size_t) row_id, packed);
}

// =================================================================================================
// 4. Lightning indexer - port of attn_index.cu (score, block max/mask, top-k)
// =================================================================================================

// Q latent RoPE: one block per row computes cos/sin once per pair in shared memory, then applies
// the interleaved rotation across every head. Matches forward.rs rotate_q_inplace bit-for-bit.
__global__ void q_rope_inplace_kernel(float* __restrict__ q_full, const int32_t* __restrict__ positions,
                                      const float* __restrict__ freq, int n_head, int head_dim,
                                      int rope_dim) {
    extern __shared__ float2 cs[];
    const int row = blockIdx.x;
    const int half = rope_dim >> 1;
    const int nope = head_dim - rope_dim;
    const float pos = (float) positions[row];
    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        float s, c;
        sincosf(pos * freq[p], &s, &c);
        cs[p] = make_float2(c, s);
    }
    __syncthreads();
    float* qrow = q_full + (size_t) row * n_head * head_dim + nope;
    const int total = n_head * half;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int h = idx / half;
        const int p = idx - h * half;
        float* qp = qrow + (size_t) h * head_dim + 2 * p;
        const float2 c = cs[p];
        const float x0 = qp[0], x1 = qp[1];
        qp[0] = x0 * c.x - x1 * c.y;
        qp[1] = x0 * c.y + x1 * c.x;
    }
}

// Rotates the last 64 dims of every query head at its row's position, then (round) rounds each head
// as an index key, in place. Block (row, head), 128 threads (one dim per thread).
__global__ void idx_rope_round_kernel(float* __restrict__ iq, const int32_t* __restrict__ positions,
                                      const float* __restrict__ freq, bool round) {
    const int row = blockIdx.x, c = threadIdx.x;
    float* v = iq + ((size_t) row * kIdxHeads + blockIdx.y) * kIdxDim;
    const float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    float r = o;
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) positions[row], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        r = (c & 1) ? x1 : x0;
    }
    v[c] = round ? round_fp4p(r) : r;
}

// score[row][j] over j < n_eff; -inf where the row is not visible or its block is not a candidate.
template <bool kPacked>
__global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                 const int32_t* __restrict__ positions, const int32_t* __restrict__ slot_ids,
                                 const uint64_t* __restrict__ slot_ik_ptrs, int score_cap, int ratio, int block_size,
                                 const uint8_t* __restrict__ blk_ok, int blk_ld, float w_scale,
                                 float* __restrict__ scores) {
    __shared__ __align__(16) float q[kIdxHeads * kIdxDim];
    __shared__ float w[kIdxHeads];
    const int row = blockIdx.y;
    const int pos = positions[row];
    const int nv = (pos + 1) / ratio;
    const int n_eff = min(score_cap, nv);
    if (blockIdx.x * blockDim.x >= n_eff) return;
    const int slot = slot_ids[row];
    const uint8_t* ik = reinterpret_cast<const uint8_t*>((uintptr_t) slot_ik_ptrs[slot]);
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x)
        q[i] = iq[(size_t) row * kIdxHeads * kIdxDim + i];
    if (threadIdx.x < kIdxHeads) w[threadIdx.x] = iw[(size_t) row * kIdxHeads + threadIdx.x];
    __syncthreads();
    const int row_bytes = kPacked ? kIdxRowBytes : kIdxDim * 2;
    for (int base = blockIdx.x * blockDim.x; base < n_eff; base += gridDim.x * blockDim.x) {
        const int j = base + threadIdx.x;
        if (j >= n_eff) continue;
        float* out = scores + (size_t) row * score_cap + j;
        if (j >= nv || (blk_ok && !blk_ok[(size_t) row * blk_ld + j / block_size])) {
            *out = -INFINITY;
            continue;
        }
        float acc[kIdxHeads];
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        const uint8_t* rp = ik + (size_t) j * row_bytes;
        const uint32_t sw = kPacked ? *reinterpret_cast<const uint32_t*>(rp + kIdxDim / 2) : 0u;
        for (int c = 0; c < kIdxDim / 8; ++c) {
            float k[8];
            if (kPacked) {
                fp4p_values<8>(reinterpret_cast<const uint32_t*>(rp)[c], (sw >> (8 * (c / 4))) & 0xffu, k);
            } else {
                const uint4 u = reinterpret_cast<const uint4*>(rp)[c];
                const __half2* hp = reinterpret_cast<const __half2*>(&u);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(hp[i]);
                    k[2 * i] = f.x;
                    k[2 * i + 1] = f.y;
                }
            }
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8 + 4]);
                acc[h] += k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y +
                          k[6] * b.z + k[7] * b.w;
            }
        }
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[h], 0.f) * (w[h] * w_scale);
        *out = s;
    }
}

// Best score per block, plus 1e30 on the block holding the newest visible row.
__global__ void block_max_kernel(const float* __restrict__ scores, const int32_t* __restrict__ positions,
                                 int score_cap, int ratio, int block_size, float* __restrict__ bscore) {
    const int row = blockIdx.y;
    const int n_blk = (score_cap + block_size - 1) / block_size;
    const int pos = positions[row];
    const int nv = (pos + 1) / ratio;
    const int n_eff = min(score_cap, nv);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_eff + block_size - 1) / block_size) return;
    float m = -INFINITY;
    for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j)
        m = fmaxf(m, scores[(size_t) row * score_cap + j]);
    if (nv > 0 && (nv - 1) / block_size == b) m += 1e30f;
    bscore[(size_t) row * n_blk + b] = m;
}

__global__ void mark_blocks_kernel(const int32_t* __restrict__ cand, const int32_t* __restrict__ cand_n, int n_blk,
                                   const int32_t* __restrict__ positions, int score_cap, int ratio, int block_size,
                                   uint8_t* __restrict__ ok) {
    const int row = blockIdx.x;
    const int pos = positions[row];
    const int n_eff = (min(score_cap, (pos + 1) / ratio) + block_size - 1) / block_size;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) ok[(size_t) row * n_blk + i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cand_n[row]; i += blockDim.x) {
        const int b = cand[(size_t) row * kMaxCandBlocks + i];
        if (b >= 0 && b < n_eff) ok[(size_t) row * n_blk + b] = 1;
    }
}

// ---- top-k (topk_one from attn_index.cu: 4 x 8-bit histogram passes, per-warp histograms) -------

constexpr int kOneThreads = 1024;
constexpr int kOneWarps = kOneThreads / 32;

__device__ __forceinline__ uint32_t order_key(float f) {
    if (f == 0.f) f = 0.f;   // -0 and +0 tie
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ int one_scan(int v, int& total, int* ws) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kOneWarps ? ws[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        if (lane < kOneWarps) ws[lane] = w;
    }
    __syncthreads();
    total = ws[kOneWarps - 1];
    return (warp ? ws[warp - 1] : 0) + x - v;
}

__device__ __forceinline__ int pick_bin(int c, int need, uint32_t prefix, int shift, uint32_t& s_prefix, int& s_need,
                                        int* ws) {
    const int b = threadIdx.x, lane = b & 31, warp = b >> 5;
    int above = c;
    if (b < 256) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, above, o);
            if (lane + o < 32) above += y;
        }
        if (lane == 0) ws[warp] = above;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (b < 256 && w > warp) above += ws[w];
        total += ws[w];
    }
    const int n_hit = __syncthreads_count(b < 256 && above >= need);
    if (b < 256 && (n_hit == 0 ? b == 0 : b == n_hit - 1)) {
        s_prefix = prefix | ((uint32_t) (n_hit == 0 ? 0 : b) << shift);
        s_need = need - (n_hit == 0 ? above : above - c);
    }
    __syncthreads();
    return total;
}

__device__ void topk_one(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld,
                         int32_t* __restrict__ out_n) {
    __shared__ uint32_t wh[kOneWarps][256];
    __shared__ int ws[kOneWarps];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need, s_all, s_cnt;
    const int warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) {
        s_prefix = 0;
        s_need = K;
        s_all = 0;
    }
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < kOneWarps * 256; i += kOneThreads) (&wh[0][0])[i] = 0;
        __syncthreads();
        if (s_all) break;
        const uint32_t prefix = s_prefix;
#pragma unroll 4
        for (int i = threadIdx.x; i < n; i += kOneThreads) {
            const float v = s[i];
            if (!(v > -INFINITY)) continue;
            const uint32_t key = order_key(v);
            if (pass == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8)))
                atomicAdd(&wh[warp][(key >> shift) & 255], 1u);
        }
        __syncthreads();
        int c = 0;
        if (threadIdx.x < 256)
            for (int w = 0; w < kOneWarps; ++w) c += (int) wh[w][threadIdx.x];
        const int rows = pick_bin(c, s_need, prefix, shift, s_prefix, s_need, ws);
        if (pass == 0 && threadIdx.x == 0 && rows <= K) s_all = 1;
    }
    const bool all = s_all != 0;
    const uint32_t thr = s_prefix;
    const int need_eq = all ? 0 : s_need;
    const int run = (n + kOneThreads - 1) / kOneThreads;
    const int r0 = min(n, (int) threadIdx.x * run), r1 = min(n, r0 + run);
    int gt = 0, eq = 0;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) ++gt;
        else if (key == thr) ++eq;
    }
    int gt_total, eq_total;
    const int gt_before = one_scan(gt, gt_total, ws);
    const int eq_before = one_scan(eq, eq_total, ws);
    int o = gt_before + min(eq_before, need_eq), r = eq_before;
#pragma unroll 4
    for (int i = r0; i < r1; ++i) {
        const float v = s[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t key = order_key(v);
        if (all || key > thr) out[o++] = i;
        else if (key == thr) {
            if (r < need_eq) out[o++] = i;
            ++r;
        }
    }
    if (threadIdx.x == 0) s_cnt = gt_total + min(eq_total, need_eq);
    __syncthreads();
    const int cnt = s_cnt;
    for (int i = cnt + threadIdx.x; i < out_ld; i += kOneThreads) out[i] = -1;
    if (threadIdx.x == 0) *out_n = cnt;
}

__global__ void __launch_bounds__(kOneThreads) idx_topk_kernel(const float* __restrict__ scores, int score_cap,
                                                               int K, int32_t* __restrict__ out, int out_ld,
                                                               int32_t* __restrict__ out_n,
                                                               const int32_t* __restrict__ positions, int ratio,
                                                               int block_size) {
    const int row = blockIdx.x;
    const int pos = positions[row];
    const int nv = (pos + 1) / ratio;
    const int n_eff = min(score_cap * (block_size ? block_size : 1), nv);
    const int n = block_size ? (n_eff + block_size - 1) / block_size : min(score_cap, nv);
    topk_one(scores + (size_t) row * score_cap, n, K, out + (size_t) row * out_ld, out_ld, out_n + row);
}

// =================================================================================================
// 5. Sparse MQA decode - port of attn_mqa.cu + mqa_chunk.cuh, multi-session
// =================================================================================================

constexpr int kAttnHeads = BARBATOS_DSV41_OPS_N_HEAD;
constexpr int kAttnHeadDim = BARBATOS_DSV41_OPS_HEAD_DIM;
constexpr int kAttnNopeDim = kAttnHeadDim - kRopeDim;
constexpr int kAttnWindow = BARBATOS_DSV41_OPS_SLIDING_WINDOW;
constexpr int kAttnChunk = 64;
constexpr int kMqaThreads = 256;
constexpr int kMqaScoreRows = kAttnChunk / (kMqaThreads / 32);
constexpr int kMqaScoreKeys = 4;
constexpr int kMqaPvBatch = 16;

struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    static constexpr int kRowBytes = kAttnHeadDim * 4;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    static constexpr int kRowBytes = kAttnHeadDim * 2;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y;
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
        k[0] = f.x; k[1] = f.y;
    }
};
// window rows: 512 E4M3 codes then 16 UE8M0 scale bytes (528 B)
struct RowFp8 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    static constexpr int kRowBytes = kWinRowBytes;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) {
        return make_uint2(reinterpret_cast<const uint32_t*>(r)[i], r[kLatent + i / 8]);
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) {
        return (uint32_t) reinterpret_cast<const uint16_t*>(r)[i] | ((uint32_t) r[kLatent + i / 16] << 16);
    }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { fp8_values<4>(v.x, v.y, k); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { fp8_values<2>(v & 0xffffu, v >> 16, k); }
};
// compressed rows: 256 B E2M1 codes then 32 E4M3 scales (288 B)
struct RowFp4 {
    using Raw4 = uint32_t;
    using Raw2 = uint32_t;
    static constexpr int kRowBytes = kCompRowBytes;
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) {
        return (uint32_t) reinterpret_cast<const uint16_t*>(r)[i] | ((uint32_t) r[kLatent / 2 + i / 4] << 16);
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) {
        return (uint32_t) r[i] | ((uint32_t) r[kLatent / 2 + i / 8] << 8);
    }
    static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) { fp4_values<4>(v & 0xffffu, v >> 16, k); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { fp4_values<2>(v & 0xffu, v >> 8, k); }
};

template <class R>
__device__ __forceinline__ void mqa_score_keys(const uint8_t* base, const int* rowid, int i0, float (*kv)[4][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    typename R::Raw4 raw[kMqaScoreKeys][4];
#pragma unroll
    for (int u = 0; u < kMqaScoreKeys; ++u) {
        const int row = rowid[warp + (i0 + u) * (kMqaThreads / 32)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            raw[u][j] = typename R::Raw4{};
            if (row >= 0) raw[u][j] = R::load4(base + (size_t) row * R::kRowBytes, lane + 32 * j);
        }
    }
#pragma unroll
    for (int u = 0; u < kMqaScoreKeys; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j) R::cvt4(raw[u][j], kv[u][j]);
}

template <class R>
__device__ __forceinline__ void mqa_pv_rows(const uint8_t* base, const int* rowid, int k0, float (*k2)[2]) {
    typename R::Raw2 r2[kMqaPvBatch];
#pragma unroll
    for (int i = 0; i < kMqaPvBatch; ++i) {
        const int row = rowid[k0 + i];
        r2[i] = typename R::Raw2{};
        if (row >= 0) r2[i] = R::load2(base + (size_t) row * R::kRowBytes, threadIdx.x);
    }
#pragma unroll
    for (int i = 0; i < kMqaPvBatch; ++i) R::cvt2(r2[i], k2[i]);
}

template <int N>
__device__ __forceinline__ void halve_heads(float* v, int lane, int off) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float send = (lane & off) ? v[i] : v[i + N];
        const float keep = (lane & off) ? v[i + N] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
    }
}

// The chunk's scores, softmax statistics and weighted sum; rows are of type W (window) or C.
template <class W, class C, int HB>
__device__ __forceinline__ void mqa_chunk(bool window, const uint8_t* base, float scale, const float4* qs,
                                          float (*sc)[kAttnChunk], const int* rowid, float* mlp0, size_t ml_head,
                                          float* o_part0, size_t o_head) {
    constexpr int QS = kAttnHeadDim / 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll 1
    for (int i0 = 0; i0 < kMqaScoreRows; i0 += kMqaScoreKeys) {
        float kv[kMqaScoreKeys][4][4];
        if (window) mqa_score_keys<W>(base, rowid, i0, kv);
        else mqa_score_keys<C>(base, rowid, i0, kv);
        float v[kMqaScoreKeys][HB];
#pragma unroll
        for (int u = 0; u < kMqaScoreKeys; ++u)
#pragma unroll
            for (int h = 0; h < HB; ++h) v[u][h] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int h = 0; h < HB; ++h) {
                const float4 q4 = qs[h * QS + lane + 32 * j];
#pragma unroll
                for (int u = 0; u < kMqaScoreKeys; ++u) {
                    v[u][h] = fmaf(q4.x, kv[u][j][0], v[u][h]);
                    v[u][h] = fmaf(q4.y, kv[u][j][1], v[u][h]);
                    v[u][h] = fmaf(q4.z, kv[u][j][2], v[u][h]);
                    v[u][h] = fmaf(q4.w, kv[u][j][3], v[u][h]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kMqaScoreKeys; ++u) {
            const int kk = warp + (i0 + u) * (kMqaThreads / 32);
            static_assert(HB == 8 || HB == 16, "8 or 16 heads a block");
            halve_heads<HB / 2>(v[u], lane, 16);
            halve_heads<HB / 4>(v[u], lane, 8);
            halve_heads<HB / 8>(v[u], lane, 4);
            if constexpr (HB == 16) halve_heads<1>(v[u], lane, 2);
            else v[u][0] += __shfl_xor_sync(0xffffffffu, v[u][0], 2);
            v[u][0] += __shfl_xor_sync(0xffffffffu, v[u][0], 1);
            const int head = HB == 16
                                 ? ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1)
                                 : ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
            if ((lane & (32 / HB - 1)) == 0) sc[head][kk] = rowid[kk] >= 0 ? v[u][0] * scale : -INFINITY;
        }
    }
    __syncthreads();

    for (int h = warp; h < HB; h += kMqaThreads / 32) {
        const float s0 = sc[h][lane], s1 = sc[h][lane + 32];
        float m = fmaxf(s0, s1);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float p0 = s0 == -INFINITY ? 0.f : expf(s0 - m);
        const float p1 = s1 == -INFINITY ? 0.f : expf(s1 - m);
        sc[h][lane] = p0;
        sc[h][lane + 32] = p1;
        float l = p0 + p1;
#pragma unroll
        for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) {
            float* mlp = mlp0 + (size_t) h * ml_head;
            mlp[0] = m;
            mlp[1] = l;
        }
    }
    __syncthreads();

    float acc[HB][2];
#pragma unroll
    for (int h = 0; h < HB; ++h) acc[h][0] = acc[h][1] = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < kAttnChunk; k0 += kMqaPvBatch) {
        float k2[kMqaPvBatch][2];
        if (window) mqa_pv_rows<W>(base, rowid, k0, k2);
        else mqa_pv_rows<C>(base, rowid, k0, k2);
#pragma unroll
        for (int i4 = 0; i4 < kMqaPvBatch; i4 += 4) {
#pragma unroll
            for (int h = 0; h < HB; ++h) {
                const float4 p4 = *reinterpret_cast<const float4*>(&sc[h][k0 + i4]);
                const float pu[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[h][0] = fmaf(pu[u], k2[i4 + u][0], acc[h][0]);
                    acc[h][1] = fmaf(pu[u], k2[i4 + u][1], acc[h][1]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < HB; ++h) {
        float2* o = reinterpret_cast<float2*>(o_part0 + (size_t) h * o_head);
        o[tid] = make_float2(acc[h][0], acc[h][1]);
    }
}

template <class W, class C, int HB>
__global__ void __launch_bounds__(kMqaThreads) mqa_partial_kernel(
    const float* __restrict__ q, const uint64_t* __restrict__ slot_swa_ptrs,
    const uint64_t* __restrict__ slot_kv_ptrs, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ sel,
    const int32_t* __restrict__ comp_limit, int n_sel, int ratio, float scale, int n_win, int n_chunks_total,
    float* __restrict__ o_part, float* __restrict__ ml) {
    const int slot = blockIdx.x;
    const bool kWindow = slot < n_win;
    const int c = kWindow ? slot : slot - n_win;
    const int g = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;

    __shared__ float4 qs[HB * kAttnHeadDim / 4];
    __shared__ __align__(16) float sc[HB][kAttnChunk];
    __shared__ int rowid[kAttnChunk];

    const int pos = positions[t];
    int r = -1;
    if (tid < kAttnChunk) {
        const int j = c * kAttnChunk + tid;
        if (kWindow) {
            const int win_n = min(pos + 1, kAttnWindow);
            if (j < win_n) {
                const int win_start = pos + 1 - win_n;
                r = (win_start + j) % kWindowSlots;
                if (r < 0) r += kWindowSlots;
            }
        } else if (j < n_sel) {
            const int id = sel[(size_t) t * n_sel + j];
            const int limit = comp_limit ? comp_limit[t] : (pos + 1) / ratio;
            if (id >= 0 && id < limit) r = id;
        }
        rowid[tid] = r;
    }
    const bool any = __syncthreads_or(tid < kAttnChunk && r >= 0) != 0;
    const int head0 = g * HB;
    float* mlp0 = ml + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * 2;
    if (!any) {
        if (tid < HB) {
            float* m = mlp0 + (size_t) tid * n_chunks_total * 2;
            m[0] = -INFINITY;
            m[1] = 0.f;
        }
        return;
    }

    const float4* qg = reinterpret_cast<const float4*>(q + ((size_t) t * kAttnHeads + head0) * kAttnHeadDim);
    for (int i = tid; i < HB * kAttnHeadDim / 4; i += kMqaThreads) qs[i] = qg[i];
    __syncthreads();

    const int slot_id = slot_ids[t];
    const uint64_t base_addr = kWindow ? slot_swa_ptrs[slot_id] : slot_kv_ptrs[slot_id];
    const uint8_t* base = reinterpret_cast<const uint8_t*>((uintptr_t) base_addr);
    float* o0 = o_part + (((size_t) t * kAttnHeads + head0) * n_chunks_total + slot) * kAttnHeadDim;
    mqa_chunk<W, C, HB>(kWindow, base, scale, qs, sc, rowid, mlp0, (size_t) n_chunks_total * 2, o0,
                        (size_t) n_chunks_total * kAttnHeadDim);
}

__global__ void __launch_bounds__(256) mqa_merge_kernel(const float* __restrict__ o_part,
                                                        const float* __restrict__ ml, int n_chunks,
                                                        const float* __restrict__ sinks,
                                                        const int32_t* __restrict__ positions,
                                                        const float* __restrict__ rope_step, float rope_mscale,
                                                        float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t head = (size_t) t * kAttnHeads + h;
    const float* op = o_part + head * n_chunks * kAttnHeadDim;
    const float* mlp = ml + head * n_chunks * 2;
    const float sink = sinks[h];
    float M = sink;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, mlp[2 * c]);
    float denom = expf(sink - M);
    float acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const float m = mlp[2 * c];
        if (m == -INFINITY) continue;
        const float e = expf(m - M);
        denom = fmaf(mlp[2 * c + 1], e, denom);
        const float2 v = *reinterpret_cast<const float2*>(op + (size_t) c * kAttnHeadDim + 2 * tid);
        acc0 = fmaf(v.x, e, acc0);
        acc1 = fmaf(v.y, e, acc1);
    }
    const float inv = 1.0f / denom;
    acc0 *= inv;
    acc1 *= inv;
    const int d = 2 * tid;
    if (d >= kAttnNopeDim)
        rotate_pair_rope(acc0, acc1, (float) positions[t], rope_step[(d - kAttnNopeDim) / 2], rope_mscale, true);
    reinterpret_cast<float2*>(out + head * kAttnHeadDim)[tid] = make_float2(acc0, acc1);
}

// =================================================================================================
// 6. Grouped low-rank attention output (o_groups = 8) - attn_out_grouped.cu structure, f32/bf16
// =================================================================================================

constexpr int kAttnGroups = BARBATOS_DSV41_OPS_O_GROUPS;
constexpr int kAttnGroupIn = BARBATOS_DSV41_OPS_O_GROUP_IN;
constexpr int kAttnOutRank = BARBATOS_DSV41_OPS_O_LORA_RANK;
constexpr int kAttnOutWidth = kAttnGroups * kAttnOutRank;   // 8192

template <bool kBf16, int NT>
__global__ void __launch_bounds__(256) attn_out_a_kernel(const float* __restrict__ attn,
                                                         const void* __restrict__ wo_a, float* __restrict__ oa,
                                                         int n_rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;   // output row within the group: 0..1023
    if (row >= kAttnOutRank) return;
    const int g = blockIdx.y;
    const int r0 = blockIdx.z * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    const float* wf = reinterpret_cast<const float*>(wo_a);
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(wo_a);
    const size_t wbase = ((size_t) g * kAttnOutRank + row) * kAttnGroupIn;
    for (int c = lane; c < kAttnGroupIn; c += 32) {
        const float wv = kBf16 ? bf16_to_f32(wb[wbase + c]) : wf[wbase + c];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int r = r0 + t;
            if (r < n_rows)
                acc[t] = fmaf(wv, attn[(size_t) r * kAttnGroupIn * kAttnGroups + (size_t) g * kAttnGroupIn + c],
                              acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        const int r = r0 + t;
        if (lane == 0 && r < n_rows)
            oa[(size_t) r * kAttnOutWidth + (size_t) g * kAttnOutRank + row] = s;
    }
}

template <bool kBf16, int NT>
__global__ void __launch_bounds__(256) attn_out_b_kernel(const float* __restrict__ oa,
                                                         const void* __restrict__ wo_b, float* __restrict__ out,
                                                         int n_rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;   // output row 0..5119
    if (row >= BARBATOS_DSV41_OPS_N_EMBD) return;
    const int r0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    const float* wf = reinterpret_cast<const float*>(wo_b);
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(wo_b);
    const size_t wbase = (size_t) row * kAttnOutWidth;
    for (int c = lane; c < kAttnOutWidth; c += 32) {
        const float wv = kBf16 ? bf16_to_f32(wb[wbase + c]) : wf[wbase + c];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int r = r0 + t;
            if (r < n_rows) acc[t] = fmaf(wv, oa[(size_t) r * kAttnOutWidth + c], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        const int r = r0 + t;
        if (lane == 0 && r < n_rows) out[(size_t) r * BARBATOS_DSV41_OPS_N_EMBD + row] = s;
    }
}

// ---- Q8_0 SoA grouped output-A projection ------------------------------------------------------

__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
    return __half2float(__ushort_as_half(b));
}

__device__ __forceinline__ int32_t q8_round_clamp(float v, float inv) {
    return max(-127, min(127, __float2int_rn(v * inv)));
}

__device__ __forceinline__ int32_t pack_q8x4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const uint32_t u = ((uint32_t) a & 0xffu) | (((uint32_t) b & 0xffu) << 8) |
                       (((uint32_t) c & 0xffu) << 16) | (((uint32_t) d & 0xffu) << 24);
    return (int32_t) u;
}

// Solo path (n_rows < 4): the CTA quantises the NT token blocks of the group slice into shared
// memory ONCE (Q8_0 layout: 32-element blocks, d = amax / 127, rn, clamp), then each of the 8
// warps owns one output row and accumulates with 128-bit int4 weight loads + __dp4a. Lane pairs
// (2j, 2j+1) are not needed here because the quantisation is shared across all 8 warps.
template <int NT>
__global__ void __launch_bounds__(256) attn_out_a_q8_0_soa_solo_kernel(const float* __restrict__ attn,
                                                                       const int8_t* __restrict__ w_qs,
                                                                       const uint16_t* __restrict__ w_ds,
                                                                       float* __restrict__ oa, int n_rows) {
    constexpr int kBlocks = kAttnGroupIn / 32;   // 128
    constexpr int kChunks4 = kAttnGroupIn / 16;  // 256 int4 chunks of 16 int8 weights
    __shared__ alignas(16) int32_t xs[NT * kBlocks * 8];
    __shared__ float xd[NT * kBlocks];

    const int tid = threadIdx.x;
    const int g = blockIdx.y;
    const size_t row_stride = (size_t) kAttnGroupIn * kAttnGroups;
    const size_t group_off = (size_t) g * kAttnGroupIn;

    for (int idx = tid; idx < NT * kBlocks; idx += 256) {
        const int t = idx / kBlocks;
        const int b = idx - t * kBlocks;
        const int r = t;
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < n_rows) {
            const float* xp = attn + (size_t) r * row_stride + group_off + (size_t) b * 32;
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __ldg(reinterpret_cast<const float4*>(xp + k * 4));
        }
        float amax = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)),
                                     fmaxf(fabsf(v[k].z), fabsf(v[k].w))));
        }
        const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
        int32_t* dst = &xs[idx * 8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst[k] = pack_q8x4(q8_round_clamp(v[k].x, inv), q8_round_clamp(v[k].y, inv),
                               q8_round_clamp(v[k].z, inv), q8_round_clamp(v[k].w, inv));
        }
        xd[idx] = amax * (1.0f / 127.0f);
    }
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= kAttnOutRank) return;
    const int wrow = g * kAttnOutRank + row;
    const int4* wq4 = reinterpret_cast<const int4*>(w_qs + (size_t) wrow * kAttnGroupIn);
    const uint16_t* wd_row = w_ds + (size_t) wrow * kBlocks;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    for (int i = lane; i < kChunks4; i += 32) {
        const int4 w16 = __ldg(&wq4[i]);
        const int b = i >> 1;
        const int boff = (i & 1) << 2;
        const float dw = f16_bits_to_f32(__ldg(&wd_row[b]));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int32_t* xb = &xs[(t * kBlocks + b) * 8 + boff];
            int32_t dot = __dp4a(w16.x, xb[0], 0);
            dot = __dp4a(w16.y, xb[1], dot);
            dot = __dp4a(w16.z, xb[2], dot);
            dot = __dp4a(w16.w, xb[3], dot);
            acc[t] = fmaf(dw * xd[t * kBlocks + b], (float) dot, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        const int r = t;
        if (lane == 0 && r < n_rows)
            oa[(size_t) r * kAttnOutWidth + (size_t) g * kAttnOutRank + row] = s;
    }
}

// Tensor Core path (n_rows >= 4): SM 12.0 INT8 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
// CTA = 256 threads (8 warps): 4 row tiles of 16 output rows (each 2 warps split K 64/64) x up to
// N_TILES = 8 token tiles of 8 tokens. For every 32-element Q8_0 block b, two threads per token
// quantise the activation block into shared memory (d = amax/127, rn, clamp -> symmetric int8 with
// zero offset), then each warp runs one m16n8k32 per token tile using its 16x32 int8 weight tile
// from w_qs (EXACT 1:1 match with Q8_0's 32-element block, same fragment mapping as dense_gemv.cu).
// int32 products are scaled by d_w[m]*d_x[n] and accumulated in fp32.
template <int N_TILES>
__global__ void __launch_bounds__(256) attn_out_a_q8_0_soa_mma_kernel(const float* __restrict__ attn,
                                                                      const int8_t* __restrict__ w_qs,
                                                                      const uint16_t* __restrict__ w_ds,
                                                                      float* __restrict__ oa, int n_rows) {
    constexpr int kBlocks = kAttnGroupIn / 32;          // 128
    constexpr int kBlocksHalf = kBlocks / 2;            // 64
    constexpr int kTok = N_TILES * 8;
    __shared__ int32_t xs[2][kTok][8];
    __shared__ float xd[2][kTok];
    __shared__ float sm_red[4][N_TILES][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int kh = warp >> 2;        // 0 or 1: K half
    const int rt = warp & 3;         // row tile 0..3
    const int grp = lane >> 2;       // 0..7
    const int tg = lane & 3;         // 0..3
    const int g = blockIdx.y;
    const int m0 = (blockIdx.x * 4 + rt) * 16;
    const int r0 = blockIdx.z * kTok;

    const size_t row_stride = (size_t) kAttnGroupIn * kAttnGroups;
    const size_t group_off = (size_t) g * kAttnGroupIn;

    const int wrow0 = g * kAttnOutRank + m0 + grp;
    const int wrow1 = wrow0 + 8;
    const int32_t* wq0 = reinterpret_cast<const int32_t*>(w_qs + (size_t) wrow0 * kAttnGroupIn);
    const int32_t* wq1 = reinterpret_cast<const int32_t*>(w_qs + (size_t) wrow1 * kAttnGroupIn);
    const uint16_t* wd0 = w_ds + (size_t) wrow0 * kBlocks;
    const uint16_t* wd1 = w_ds + (size_t) wrow1 * kBlocks;

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f;
    }

    const int tid_loc = tid & 127;
    const int qt = tid_loc >> 1;
    const int qhalf = tid_loc & 1;
    const bool q_warp = ((rt * 32) < (kTok * 2));

    for (int it = 0; it < kBlocksHalf; ++it) {
        const int b = kh * kBlocksHalf + it;

        if (q_warp) {
            const bool active = (qt < kTok);
            const unsigned mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const int r = r0 + qt;
                float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v1 = v0, v2 = v0, v3 = v0;
                if (r < n_rows) {
                    const float* xp = attn + (size_t) r * row_stride + group_off +
                                      (size_t) b * 32 + qhalf * 16;
                    v0 = __ldg(reinterpret_cast<const float4*>(xp));
                    v1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                    v2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
                    v3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
                }
                float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
                amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
                const float d = amax * (1.0f / 127.0f);
                const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
                int32_t* dst = &xs[kh][qt][qhalf * 4];
                dst[0] = pack_q8x4(q8_round_clamp(v0.x, inv), q8_round_clamp(v0.y, inv),
                                   q8_round_clamp(v0.z, inv), q8_round_clamp(v0.w, inv));
                dst[1] = pack_q8x4(q8_round_clamp(v1.x, inv), q8_round_clamp(v1.y, inv),
                                   q8_round_clamp(v1.z, inv), q8_round_clamp(v1.w, inv));
                dst[2] = pack_q8x4(q8_round_clamp(v2.x, inv), q8_round_clamp(v2.y, inv),
                                   q8_round_clamp(v2.z, inv), q8_round_clamp(v2.w, inv));
                dst[3] = pack_q8x4(q8_round_clamp(v3.x, inv), q8_round_clamp(v3.y, inv),
                                   q8_round_clamp(v3.z, inv), q8_round_clamp(v3.w, inv));
                if (qhalf == 0) xd[kh][qt] = d;
            }
        }
        __syncthreads();

        const int off = b * 8 + tg;
        const int32_t a0 = __ldg(&wq0[off]);
        const int32_t a1 = __ldg(&wq1[off]);
        const int32_t a2 = __ldg(&wq0[off + 4]);
        const int32_t a3 = __ldg(&wq1[off + 4]);
        const float dw0 = f16_bits_to_f32(__ldg(&wd0[b]));
        const float dw1 = f16_bits_to_f32(__ldg(&wd1[b]));

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int32_t b0 = xs[kh][nt * 8 + grp][tg];
            const int32_t b1 = xs[kh][nt * 8 + grp][tg + 4];
            int32_t d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            const int t0 = nt * 8 + tg * 2;
            const float dx0 = xd[kh][t0];
            const float dx1 = xd[kh][t0 + 1];
            acc[nt][0] = fmaf(dw0 * dx0, (float) d0, acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d1, acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d2, acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d3, acc[nt][3]);
        }
        __syncthreads();
    }

    if (kh == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float* dst = &sm_red[rt][nt][lane * 4];
            dst[0] = acc[nt][0];
            dst[1] = acc[nt][1];
            dst[2] = acc[nt][2];
            dst[3] = acc[nt][3];
        }
    }
    __syncthreads();
    if (kh == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const float* src = &sm_red[rt][nt][lane * 4];
            const float y0 = acc[nt][0] + src[0];
            const float y1 = acc[nt][1] + src[1];
            const float y2 = acc[nt][2] + src[2];
            const float y3 = acc[nt][3] + src[3];
            const int rn0 = r0 + nt * 8 + tg * 2;
            const int rn1 = rn0 + 1;
            if (rn0 < n_rows) {
                oa[(size_t) rn0 * kAttnOutWidth + (size_t) g * kAttnOutRank + row_m0] = y0;
                oa[(size_t) rn0 * kAttnOutWidth + (size_t) g * kAttnOutRank + row_m1] = y2;
            }
            if (rn1 < n_rows) {
                oa[(size_t) rn1 * kAttnOutWidth + (size_t) g * kAttnOutRank + row_m0] = y1;
                oa[(size_t) rn1 * kAttnOutWidth + (size_t) g * kAttnOutRank + row_m1] = y3;
            }
        }
    }
}

// ---- Dense elementwise / F32 GEMM helpers ------------------------------------------------------

// gv = fminf(g, limit); uv = fminf(fmaxf(u, -limit), limit); out = silu(gv) * uv
// (Basalt dense_ops.cu ClampedSwiGLU, exact fp32).
__global__ void __launch_bounds__(256) swiglu_clamped_kernel(const float* __restrict__ gate,
                                                             const float* __restrict__ up,
                                                             float* __restrict__ out, int n_elems, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float gv = fminf(gate[i], limit);
    const float uv = fminf(fmaxf(up[i], -limit), limit);
    out[i] = (gv / (1.0f + expf(-gv))) * uv;
}

// Exact fp32 GEMM y[r][o] = sum_c w[o][c] * x[r][c].
// kRows * 64-thread CTA (2 warps per output row) computes kRows output rows x NT tokens:
// two warps per output row split K in half, x is staged once per 256-float K chunk in
// shared memory and reused by all rows, and weight reads are 128-bit coalesced __ldg
// (scalar fallback when alignment/vec4 fails). kRows=4 is the baseline (256 threads);
// kRows=2 gives a 128-thread variant with twice as many CTAs for narrow out_dim.
template <int NT, bool kVec4, int kRows>
__global__ void __launch_bounds__(kRows * 64) gemm_f32_f32_kernel(const float* __restrict__ w,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ y,
                                                                 int n_rows, int out_dim, int in_dim) {
    constexpr int kC = 256;
    constexpr int kThreads = kRows * 64;
    __shared__ alignas(16) float xs[NT][kC];
    __shared__ float red[kRows][2][NT];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row_local = warp >> 1;   // 0..kRows-1
    const int kh = warp & 1;           // 0..1 K half
    const int row0 = blockIdx.x * kRows;
    const int r0 = blockIdx.y * NT;
    const int row = row0 + row_local;
    const bool v_row = (row < out_dim);
    const int row_safe = v_row ? row : (out_dim - 1);

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    const float* wrow = w + (size_t) row_safe * in_dim;

    for (int k0 = 0; k0 < in_dim; k0 += kC) {
        const int rem = in_dim - k0;
        const int klen = rem < kC ? rem : kC;
        if constexpr (kVec4) {
            const int n4k = klen >> 2;
            constexpr int kTotal4 = NT * (kC >> 2);
            for (int idx = tid; idx < kTotal4; idx += kThreads) {
                const int t = idx >> 6;
                const int c4 = idx & 63;
                const int r = r0 + t;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r < n_rows && (c4 << 2) < klen)
                    v = __ldg(reinterpret_cast<const float4*>(x + (size_t) r * in_dim + k0 + (c4 << 2)));
                *reinterpret_cast<float4*>(&xs[t][c4 << 2]) = v;
            }
            __syncthreads();
            const int j0 = (n4k * kh) >> 1;
            const int j1 = (n4k * (kh + 1)) >> 1;
            const float4* w4 = reinterpret_cast<const float4*>(wrow + k0);
            for (int j = j0 + lane; j < j1; j += 32) {
                const float4 wv = __ldg(&w4[j]);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float4 xv = *reinterpret_cast<const float4*>(&xs[t][j << 2]);
                    acc[t] = fmaf(wv.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv.w, xv.w, acc[t]);
                }
            }
            __syncthreads();
        } else {
            constexpr int kTotal = NT * kC;
            for (int idx = tid; idx < kTotal; idx += kThreads) {
                const int t = idx >> 8;
                const int c = idx & (kC - 1);
                const int r = r0 + t;
                float v = 0.f;
                if (r < n_rows && c < klen) v = __ldg(&x[(size_t) r * in_dim + k0 + c]);
                xs[t][c] = v;
            }
            __syncthreads();
            const int c0 = (klen * kh) >> 1;
            const int c1 = (klen * (kh + 1)) >> 1;
            for (int c = c0 + lane; c < c1; c += 32) {
                const float wv = __ldg(&wrow[k0 + c]);
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = fmaf(wv, xs[t][c], acc[t]);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0) red[row_local][kh][t] = s;
    }
    __syncthreads();
    if (tid < kRows * NT) {
        const int rl = tid / NT;
        const int t = tid - rl * NT;
        const int r = r0 + t;
        const int rr = row0 + rl;
        if (r < n_rows && rr < out_dim)
            y[(size_t) r * out_dim + rr] = red[rl][0][t] + red[rl][1][t];
    }
}

// ---- launch helpers ----------------------------------------------------------------------------

inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }

// F10: cache the per-device SM count so the MQA hot path never calls cudaDeviceGetAttribute.
int device_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 1;
    constexpr int kMaxDevices = 64;
    static std::atomic<int> cache[kMaxDevices];
    if (dev < kMaxDevices) {
        int sms = cache[dev].load(std::memory_order_relaxed);
        if (sms > 0) return sms;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
            sms = 1;
        cache[dev].store(sms, std::memory_order_relaxed);
        return sms;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 1;
    return sms;
}

int launch_mqa_partial(const float* q, const uint64_t* slot_swa_ptrs, const uint64_t* slot_kv_ptrs,
                       const int32_t* slot_ids, const int32_t* positions, const int32_t* sel,
                       const int32_t* comp_limit, int n_rows, int n_sel, int ratio, float scale, int n_win,
                       int n_chunks, float* o_part, float* ml, int fmt, cudaStream_t s) {
    const int sms = device_sm_count();
    const bool small = (long long) n_chunks * (kAttnHeads / 8) * n_rows <= (long long) sms;
    const bool sparse = sel != nullptr && n_sel > 0;
    const int eff_fmt = sparse ? fmt : (fmt == DSV41_LATENT_FP8_FP4 ? DSV41_LATENT_FP8_FP4
                                          : fmt == DSV41_LATENT_F16_F16 ? DSV41_LATENT_F16_F16
                                          : fmt == DSV41_LATENT_F16_F32 ? DSV41_LATENT_F16_F16
                                                                        : DSV41_LATENT_F32_F32);
    auto run = [&](auto wk, auto ck) {
        using W = decltype(wk);
        using C = decltype(ck);
        (void) wk; (void) ck;
        if (small) {
            mqa_partial_kernel<W, C, 8><<<dim3(n_chunks, kAttnHeads / 8, n_rows), kMqaThreads, 0, s>>>(
                q, slot_swa_ptrs, slot_kv_ptrs, slot_ids, positions, sel, comp_limit, n_sel, ratio, scale, n_win,
                n_chunks, o_part, ml);
        } else {
            mqa_partial_kernel<W, C, 16><<<dim3(n_chunks, kAttnHeads / 16, n_rows), kMqaThreads, 0, s>>>(
                q, slot_swa_ptrs, slot_kv_ptrs, slot_ids, positions, sel, comp_limit, n_sel, ratio, scale, n_win,
                n_chunks, o_part, ml);
        }
    };
    switch (eff_fmt) {
        case DSV41_LATENT_FP8_FP4: run(RowFp8{}, RowFp4{}); break;
        case DSV41_LATENT_F16_F16: run(RowF16{}, RowF16{}); break;
        case DSV41_LATENT_F16_F32: run(RowF16{}, RowF32{}); break;
        case DSV41_LATENT_F32_F32: run(RowF32{}, RowF32{}); break;
        default: return DSV41_OPS_ERR_ARG;
    }
    return check_launch_host();
}

}   // namespace

// =================================================================================================
// C ABI launchers
// =================================================================================================

extern "C" {

uint64_t dsv41_ops_hc_mixes_workspace_floats(int32_t n_rows) {
    if (n_rows <= 0) return 0;
    return (uint64_t) n_rows * kHcSplits * kHcSlots;
}

uint64_t dsv41_ops_sparse_mqa_workspace_floats(int32_t n_rows, int32_t n_sel) {
    if (n_rows <= 0) return 0;
    const int n_chunks = 2 + (n_sel > 0 ? (n_sel + kAttnChunk - 1) / kAttnChunk : 0);
    return (uint64_t) n_rows * kAttnHeads * (uint64_t) n_chunks * (kAttnHeadDim + 2);
}

uint64_t dsv41_ops_compress_workspace_bytes(int32_t n_rows) {
    if (n_rows <= 0) return 0;
    return (uint64_t) n_rows * (kLatent * sizeof(float) + sizeof(int32_t));
}

uint64_t dsv41_ops_indexer_scores_bytes(int32_t n_rows, int32_t score_cap) {
    if (n_rows <= 0 || score_cap <= 0) return 0;
    return (uint64_t) n_rows * (uint64_t) score_cap * sizeof(float);
}

// ---- 1. mHC ------------------------------------------------------------------------------------

int32_t dsv41_hc_mixes_f32(const float* x, const float* hc_fn, const float* hc_scale, const float* hc_base,
                           float* ws, float* coef, int32_t n_rows, int32_t n_embd, float rms_eps, float hc_eps,
                           int32_t sinkhorn_iters, void* stream) {
    if (!x || !hc_fn || !hc_scale || !hc_base || !ws || !coef) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 4 || (n_embd % 4) != 0) return DSV41_OPS_ERR_ARG;
    const int flat = kHcMult * n_embd;
    if ((flat % (kHcSplits * 4)) != 0 || sinkhorn_iters < 1) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    if (n_rows >= kHcTokMin && flat / kHcSplits / 4 <= kHcMaxV * kHcThreads) {
        const int full = n_rows / kHcTok, rem = n_rows - full * kHcTok;
        hc_partial_tok_kernel<<<dim3(kHcSplits, full), kHcThreads, 0, s>>>(x, hc_fn, flat, ws);
        if (rem)
            hc_partial_kernel<<<dim3(kHcSplits, kHcCoef, rem), kHcThreads, 0, s>>>(
                x + (size_t) full * kHcTok * flat, hc_fn, flat,
                ws + (size_t) full * kHcTok * kHcSplits * kHcSlots);
    } else {
        hc_partial_kernel<<<dim3(kHcSplits, kHcCoef, n_rows), kHcThreads, 0, s>>>(x, hc_fn, flat, ws);
    }
    hc_coef_kernel<<<n_rows, 32, 0, s>>>(ws, hc_scale, hc_base, flat, rms_eps, hc_eps, sinkhorn_iters, coef);
    return check_launch_host();
}

int32_t dsv41_hc_pre_f32(const float* x, const float* pre, int32_t pre_stride, float* out, int32_t n_rows,
                         int32_t n_embd, void* stream) {
    if (!x || !pre || !out) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 4 || (n_embd % 4) != 0 || pre_stride < kHcMult)
        return DSV41_OPS_ERR_ARG;
    const int n4 = n_embd / 4;
    hc_pre_kernel<<<dim3((n4 + 127) / 128, n_rows), 128, 0, as_stream(stream)>>>(x, pre, pre_stride, n_embd, out);
    return check_launch_host();
}

int32_t dsv41_hc_post_f32(const float* f, const float* x, const float* coef, int32_t coef_stride, float* out,
                          int32_t n_rows, int32_t n_embd, void* stream) {
    if (!f || !x || !coef || !out) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 4 || (n_embd % 4) != 0 || coef_stride < kHcCoef)
        return DSV41_OPS_ERR_ARG;
    const int n4 = n_embd / 4;
    hc_post_kernel<<<dim3((n4 + 127) / 128, n_rows), 128, 0, as_stream(stream)>>>(f, x, coef, coef_stride, n_embd,
                                                                                 out);
    return check_launch_host();
}

int32_t dsv41_hc_expand_f32(const float* emb, float* x, int32_t n_rows, int32_t n_embd, void* stream) {
    if (!emb || !x) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 4 || (n_embd % 4) != 0) return DSV41_OPS_ERR_ARG;
    const int n4 = n_embd / 4;
    hc_expand_kernel<<<dim3((n4 + 127) / 128, n_rows), 128, 0, as_stream(stream)>>>(emb, x, n_embd);
    return check_launch_host();
}

// ---- 2. Engram ---------------------------------------------------------------------------------

int32_t dsv41_engram_rows_to_f32(const void* rows, int32_t row_bytes, int32_t type_id, int32_t n_rows,
                                 float* out_f32, void* stream) {
    if (!rows || !out_f32) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS * 24) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    if (type_id == DSV41_ENGRAM_TYPE_IQ4_NL) {
        if (row_bytes != BARBATOS_DSV41_OPS_ENGRAM_IQ4_NL_ROW_BYTES) return DSV41_OPS_ERR_ARG;
        engram_dequant_iq4nl_kernel<<<n_rows, 256, 0, s>>>(static_cast<const uint8_t*>(rows), out_f32, n_rows);
    } else if (type_id == DSV41_ENGRAM_TYPE_F32) {
        if (row_bytes != BARBATOS_DSV41_OPS_ENGRAM_F32_ROW_BYTES) return DSV41_OPS_ERR_ARG;
        engram_copy_f32_kernel<<<n_rows, 256, 0, s>>>(static_cast<const float*>(rows), out_f32, n_rows);
    } else {
        return DSV41_OPS_ERR_ARG;
    }
    return check_launch_host();
}

int32_t dsv41_engram_project_bf16_f32(const float* rows_f32, const uint16_t* engram_kv_bf16, float* kv_out,
                                      int32_t n_rows, int32_t n_embd, void* stream) {
    if (!rows_f32 || !engram_kv_bf16 || !kv_out) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 1) return DSV41_OPS_ERR_ARG;
    const int out_dim = 5 * n_embd;
    const int nt = n_rows > 8 ? 16 : 8;
    cudaStream_t s = as_stream(stream);
    dim3 grid((out_dim + 7) / 8, (n_rows + nt - 1) / nt);
    if (nt == 16)
        engram_project_kernel<16><<<grid, 256, 0, s>>>(rows_f32, engram_kv_bf16, kv_out, n_rows, n_embd);
    else
        engram_project_kernel<8><<<grid, 256, 0, s>>>(rows_f32, engram_kv_bf16, kv_out, n_rows, n_embd);
    return check_launch_host();
}

int32_t dsv41_engram_gate_add_f32(const float* kv, const float* gate_w, const float* keep, float* x, int32_t n_rows,
                                  int32_t n_embd, float rms_eps, void* stream) {
    if (!kv || !gate_w || !x) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_embd < 4 || (n_embd % 4) != 0) return DSV41_OPS_ERR_ARG;
    engram_gate_add_kernel<<<n_rows * kHcMult, kEngramThreads, 0, as_stream(stream)>>>(kv, gate_w, keep, n_embd,
                                                                                      rms_eps, x);
    return check_launch_host();
}

// ---- 3. Cache writes ---------------------------------------------------------------------------

int32_t dsv41_kv_window_write_f32(const float* kv_raw, const float* norm_w, const int32_t* slot_ids,
                                  const int32_t* positions, const uint64_t* slot_swa_ptrs, int32_t n_rows,
                                  float rms_eps, const float* rope_freq, float* kv_out, int32_t fp8, void* stream) {
    if (!kv_raw || !norm_w || !slot_ids || !positions || !slot_swa_ptrs || !rope_freq) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    kv_window_kernel<<<n_rows, kLatent, 0, as_stream(stream)>>>(kv_raw, norm_w, slot_ids, positions, slot_swa_ptrs,
                                                                rms_eps, rope_freq, kv_out, fp8 != 0);
    return check_launch_host();
}

int32_t dsv41_compress_kv_write_f32(const float* ckv, const float* csc, const float* norm_w, const int32_t* slot_ids,
                                    const int32_t* positions, const uint64_t* slot_kv_ptrs,
                                    const uint64_t* slot_state_kv_ptrs, const uint64_t* slot_state_score_ptrs,
                                    float* comp_pre, int32_t* row_of, int32_t n_rows, int32_t n_slots,
                                    int32_t ratio, float rms_eps, const float* rope_freq, int32_t fp8,
                                    void* stream) {
    if (!ckv || !norm_w || !slot_ids || !positions || !slot_kv_ptrs || !slot_state_kv_ptrs ||
        !slot_state_score_ptrs || !comp_pre || !row_of || !rope_freq)
        return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_slots < 1) return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    if (ratio > 1 && !csc) return DSV41_OPS_ERR_ARG;
    compress_kernel<<<n_slots, kLatent, 0, as_stream(stream)>>>(
        ckv, csc, slot_ids, positions, slot_kv_ptrs, slot_state_kv_ptrs, slot_state_score_ptrs, n_rows, ratio,
        rms_eps, norm_w, rope_freq, comp_pre, row_of, fp8 != 0);
    return check_launch_host();
}

int32_t dsv41_index_key_write_f32(const float* comp_pre, const int32_t* row_of, const int32_t* slot_ids,
                                  const int32_t* positions, const uint64_t* slot_ik_ptrs, const void* w_idx_k,
                                  int32_t w_idx_k_bf16, const float* idx_k_norm_w, int32_t n_rows, int32_t ratio,
                                  float rms_eps, const float* rope_freq, int32_t fp8, void* stream) {
    if (!comp_pre || !row_of || !slot_ids || !positions || !slot_ik_ptrs || !w_idx_k || !idx_k_norm_w || !rope_freq)
        return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || (ratio != 1 && ratio != 2)) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    if (w_idx_k_bf16)
        index_key_kernel<true><<<n_rows, 128, 0, s>>>(comp_pre, row_of, slot_ids, positions, slot_ik_ptrs, w_idx_k,
                                                      idx_k_norm_w, ratio, rms_eps, rope_freq, fp8 != 0);
    else
        index_key_kernel<false><<<n_rows, 128, 0, s>>>(comp_pre, row_of, slot_ids, positions, slot_ik_ptrs, w_idx_k,
                                                       idx_k_norm_w, ratio, rms_eps, rope_freq, fp8 != 0);
    return check_launch_host();
}

// ---- 3b. Q latent RoPE ------------------------------------------------------------------------

int32_t dsv41_q_rope_inplace_f32(float* q_full, const int32_t* positions, const float* rope_freq,
                                 int32_t n_rows, int32_t n_head, int32_t head_dim, int32_t rope_dim,
                                 void* stream) {
    if (!q_full || !positions || !rope_freq) return DSV41_OPS_ERR_ARG;
    if (n_rows <= 0 || n_head <= 0 || head_dim <= 0 || rope_dim <= 0) return DSV41_OPS_ERR_ARG;
    if (rope_dim > head_dim || (rope_dim & 1) != 0) return DSV41_OPS_ERR_ARG;
    const int half = rope_dim >> 1;
    const size_t shmem = (size_t) half * sizeof(float2);
    q_rope_inplace_kernel<<<dim3((unsigned) n_rows), 256, shmem, as_stream(stream)>>>(
        q_full, positions, rope_freq, n_head, head_dim, rope_dim);
    return check_launch_host();
}

// ---- 4. Indexer --------------------------------------------------------------------------------

int32_t dsv41_idx_rope_round_f32(float* iq, const int32_t* positions, int32_t n_rows, const float* rope_freq,
                                 int32_t fp8, void* stream) {
    if (!iq || !positions || !rope_freq) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    idx_rope_round_kernel<<<dim3(n_rows, kIdxHeads), kIdxDim, 0, as_stream(stream)>>>(iq, positions, rope_freq,
                                                                                     fp8 != 0);
    return check_launch_host();
}

int32_t dsv41_idx_score_f32(const float* iq, const float* iw, const int32_t* positions, const int32_t* slot_ids,
                            const uint64_t* slot_ik_ptrs, int32_t n_rows, int32_t score_cap, int32_t ratio,
                            int32_t block_size, const uint8_t* blk_ok, int32_t blk_ld, float w_scale, float* scores,
                            int32_t fp8, void* stream) {
    if (!iq || !iw || !positions || !slot_ids || !slot_ik_ptrs || !scores) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || score_cap < 1) return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    if (blk_ok && block_size <= 0) return DSV41_OPS_ERR_ARG;
    const int gx = std::min((score_cap + 127) / 128, 1360);
    dim3 grid(gx, n_rows);
    cudaStream_t s = as_stream(stream);
    if (fp8)
        idx_score_kernel<true><<<grid, 128, 0, s>>>(iq, iw, positions, slot_ids, slot_ik_ptrs, score_cap, ratio,
                                                    block_size, blk_ok, blk_ld, w_scale, scores);
    else
        idx_score_kernel<false><<<grid, 128, 0, s>>>(iq, iw, positions, slot_ids, slot_ik_ptrs, score_cap, ratio,
                                                     block_size, blk_ok, blk_ld, w_scale, scores);
    return check_launch_host();
}

int32_t dsv41_idx_mark_blocks_f32(const int32_t* cand_ids, const int32_t* cand_n, int32_t n_rows, int32_t n_blk,
                                  const int32_t* positions, int32_t score_cap, int32_t ratio, int32_t block_size,
                                  uint8_t* blk_ok, void* stream) {
    if (!cand_ids || !cand_n || !positions || !blk_ok) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || n_blk < 1 || score_cap < 1 || block_size < 1)
        return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    mark_blocks_kernel<<<n_rows, 256, 0, as_stream(stream)>>>(cand_ids, cand_n, n_blk, positions, score_cap, ratio,
                                                              block_size, blk_ok);
    return check_launch_host();
}

int32_t dsv41_idx_block_max_f32(const float* scores, const int32_t* positions, int32_t n_rows, int32_t score_cap,
                                int32_t ratio, int32_t block_size, float* bscore, void* stream) {
    if (!scores || !positions || !bscore) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || score_cap < 1 || block_size < 1) return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    const int n_blk = (score_cap + block_size - 1) / block_size;
    dim3 grid((n_blk + 127) / 128, n_rows);
    block_max_kernel<<<grid, 128, 0, as_stream(stream)>>>(scores, positions, score_cap, ratio, block_size, bscore);
    return check_launch_host();
}

int32_t dsv41_idx_topk_f32(const float* scores, int32_t score_cap, int32_t k, int32_t* out_ids, int32_t out_ld,
                           int32_t* out_n, const int32_t* positions, int32_t n_rows, int32_t ratio, int32_t block_size,
                           void* stream) {
    if (!scores || !out_ids || !out_n || !positions) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || score_cap < 1) return DSV41_OPS_ERR_ARG;
    if (k < 1 || out_ld < k) return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    if (block_size < 0) return DSV41_OPS_ERR_ARG;
    idx_topk_kernel<<<n_rows, kOneThreads, 0, as_stream(stream)>>>(scores, score_cap, k, out_ids, out_ld, out_n,
                                                                   positions, ratio, block_size);
    return check_launch_host();
}

// ---- 5. Sparse MQA + grouped output ------------------------------------------------------------

int32_t dsv41_sparse_mqa_f32(const float* q, const uint64_t* slot_swa_ptrs, const uint64_t* slot_kv_ptrs,
                             const int32_t* slot_ids, const int32_t* positions, const int32_t* sel,
                             const int32_t* comp_limit, int32_t n_rows, int32_t n_sel, int32_t ratio,
                             const float* sinks, float scale, const float* rope_step, float rope_mscale, float* out,
                             float* workspace, int32_t fmt, void* stream) {
    if (!q || !slot_swa_ptrs || !slot_kv_ptrs || !slot_ids || !positions || !sinks || !rope_step || !out || !workspace)
        return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    if (n_sel < 0 || n_sel > kTopK) return DSV41_OPS_ERR_ARG;
    if (fmt < DSV41_LATENT_FP8_FP4 || fmt > DSV41_LATENT_F32_F32) return DSV41_OPS_ERR_ARG;
    if (ratio != 1 && ratio != 2) return DSV41_OPS_ERR_ARG;
    const bool sparse = sel != nullptr && n_sel > 0;
    const int n_win = (kAttnWindow + kAttnChunk - 1) / kAttnChunk;
    const int n_chunks = n_win + (sparse ? (n_sel + kAttnChunk - 1) / kAttnChunk : 0);
    float* o_part = workspace;
    float* ml = workspace + (size_t) n_rows * kAttnHeads * n_chunks * kAttnHeadDim;
    cudaStream_t s = as_stream(stream);
    const int err = launch_mqa_partial(q, slot_swa_ptrs, slot_kv_ptrs, slot_ids, positions, sel, comp_limit, n_rows,
                                       n_sel, ratio, scale, n_win, n_chunks, o_part, ml, fmt, s);
    if (err != DSV41_OPS_OK) return err;
    mqa_merge_kernel<<<dim3(kAttnHeads, n_rows), 256, 0, s>>>(o_part, ml, n_chunks, sinks, positions, rope_step,
                                                              rope_mscale, out);
    return check_launch_host();
}

int32_t dsv41_attn_out_grouped_a_f32(const float* attn, const void* wo_a, int32_t wo_a_bf16, float* oa,
                                     int32_t n_rows, void* stream) {
    if (!attn || !wo_a || !oa) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    const int nt = n_rows > 8 ? 16 : (n_rows >= 4 ? 8 : 1);
    const dim3 grid(kAttnOutRank / 8, kAttnGroups, (n_rows + nt - 1) / nt);
    if (wo_a_bf16) {
        if (nt == 16) attn_out_a_kernel<true, 16><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
        else if (nt == 8) attn_out_a_kernel<true, 8><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
        else attn_out_a_kernel<true, 1><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
    } else {
        if (nt == 16) attn_out_a_kernel<false, 16><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
        else if (nt == 8) attn_out_a_kernel<false, 8><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
        else attn_out_a_kernel<false, 1><<<grid, 256, 0, s>>>(attn, wo_a, oa, n_rows);
    }
    return check_launch_host();
}

int32_t dsv41_attn_out_grouped_a_q8_0_soa_f32(const float* attn, const void* wo_a_q8_0_soa, float* oa,
                                              int32_t n_rows, void* stream) {
    if (!attn || !wo_a_q8_0_soa || !oa) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    const int8_t* w_qs = reinterpret_cast<const int8_t*>(wo_a_q8_0_soa);
    const uint16_t* w_ds = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(wo_a_q8_0_soa) + (size_t) kAttnGroups * kAttnOutRank * kAttnGroupIn);
    if (n_rows >= 4) {
        const int n_tiles = n_rows <= 8 ? 1 : (n_rows <= 16 ? 2 : (n_rows <= 32 ? 4 : 8));
        const int k_tok = n_tiles * 8;
        const dim3 grid(kAttnOutRank / 64, kAttnGroups, (n_rows + k_tok - 1) / k_tok);
        if (n_tiles == 1)
            attn_out_a_q8_0_soa_mma_kernel<1><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
        else if (n_tiles == 2)
            attn_out_a_q8_0_soa_mma_kernel<2><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
        else if (n_tiles == 4)
            attn_out_a_q8_0_soa_mma_kernel<4><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
        else
            attn_out_a_q8_0_soa_mma_kernel<8><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
    } else {
        const dim3 grid(kAttnOutRank / 8, kAttnGroups, 1);
        if (n_rows == 1)
            attn_out_a_q8_0_soa_solo_kernel<1><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
        else if (n_rows == 2)
            attn_out_a_q8_0_soa_solo_kernel<2><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
        else
            attn_out_a_q8_0_soa_solo_kernel<3><<<grid, 256, 0, s>>>(attn, w_qs, w_ds, oa, n_rows);
    }
    return check_launch_host();
}

int32_t dsv41_attn_out_grouped_b_f32(const float* oa, const void* wo_b, int32_t wo_b_bf16, float* out, int32_t n_rows,
                                     void* stream) {
    if (!oa || !wo_b || !out) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    const int nt = n_rows > 8 ? 16 : (n_rows >= 4 ? 8 : 1);
    const dim3 grid(BARBATOS_DSV41_OPS_N_EMBD / 8, (n_rows + nt - 1) / nt);
    if (wo_b_bf16) {
        if (nt == 16) attn_out_b_kernel<true, 16><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
        else if (nt == 8) attn_out_b_kernel<true, 8><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
        else attn_out_b_kernel<true, 1><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
    } else {
        if (nt == 16) attn_out_b_kernel<false, 16><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
        else if (nt == 8) attn_out_b_kernel<false, 8><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
        else attn_out_b_kernel<false, 1><<<grid, 256, 0, s>>>(oa, wo_b, out, n_rows);
    }
    return check_launch_host();
}

int32_t dsv41_attn_out_grouped_f32(const float* attn, const void* wo_a, int32_t wo_a_bf16, const void* wo_b,
                                   int32_t wo_b_bf16, float* oa, float* out, int32_t n_rows, void* stream) {
    if (!oa) return DSV41_OPS_ERR_ARG;
    int32_t err = dsv41_attn_out_grouped_a_f32(attn, wo_a, wo_a_bf16, oa, n_rows, stream);
    if (err != DSV41_OPS_OK) return err;
    return dsv41_attn_out_grouped_b_f32(oa, wo_b, wo_b_bf16, out, n_rows, stream);
}

// ---- 6. Dense elementwise / F32 GEMM helpers ---------------------------------------------------

int32_t dsv41_swiglu_clamped_f32(const float* gate, const float* up, float* out, int32_t n_elems, float limit,
                                 void* stream) {
    if (!gate || !up || !out) return DSV41_OPS_ERR_ARG;
    if (n_elems < 0) return DSV41_OPS_ERR_ARG;
    if (n_elems == 0) return DSV41_OPS_OK;
    const int grid = (n_elems + 255) / 256;
    swiglu_clamped_kernel<<<grid, 256, 0, as_stream(stream)>>>(gate, up, out, n_elems, limit);
    return check_launch_host();
}

int32_t dsv41_gemm_f32_f32(const float* w_f32, const float* x_f32, float* y_f32, int32_t n_rows, int32_t out_dim,
                           int32_t in_dim, void* stream) {
    if (!w_f32 || !x_f32 || !y_f32) return DSV41_OPS_ERR_ARG;
    if (n_rows < 1 || n_rows > BARBATOS_DSV41_OPS_MAX_ROWS || out_dim < 1 || in_dim < 1) return DSV41_OPS_ERR_ARG;
    cudaStream_t s = as_stream(stream);
    const int nt = n_rows <= 1 ? 1 : (n_rows <= 4 ? 4 : 16);
    // Opt-in: narrow router out_dim (384) gives only 96 CTAs at 4 rows/CTA; a
    // 2-row 128-thread CTA doubles that to 192 CTAs without changing F32 math.
    const int rows_per_cta = (barbatos_dsv41_dense_cta_fix_enabled() && ((out_dim + 3) / 4) < 188) ? 2 : 4;
    const dim3 grid((out_dim + rows_per_cta - 1) / rows_per_cta, (n_rows + nt - 1) / nt);
    const bool aligned = ((uintptr_t) w_f32 & 15u) == 0u && ((uintptr_t) x_f32 & 15u) == 0u && (in_dim & 3) == 0;
#define DSV41_LAUNCH_GEMM_F32(NT, VEC, ROWS) \
    gemm_f32_f32_kernel<NT, VEC, ROWS><<<grid, ROWS * 64, 0, s>>>(w_f32, x_f32, y_f32, n_rows, out_dim, in_dim)
    if (aligned) {
        if (rows_per_cta == 2) {
            if (nt == 16) DSV41_LAUNCH_GEMM_F32(16, true, 2);
            else if (nt == 4) DSV41_LAUNCH_GEMM_F32(4, true, 2);
            else DSV41_LAUNCH_GEMM_F32(1, true, 2);
        } else if (nt == 16) {
            DSV41_LAUNCH_GEMM_F32(16, true, 4);
        } else if (nt == 4) {
            DSV41_LAUNCH_GEMM_F32(4, true, 4);
        } else {
            DSV41_LAUNCH_GEMM_F32(1, true, 4);
        }
    } else {
        if (rows_per_cta == 2) {
            if (nt == 16) DSV41_LAUNCH_GEMM_F32(16, false, 2);
            else if (nt == 4) DSV41_LAUNCH_GEMM_F32(4, false, 2);
            else DSV41_LAUNCH_GEMM_F32(1, false, 2);
        } else if (nt == 16) {
            DSV41_LAUNCH_GEMM_F32(16, false, 4);
        } else if (nt == 4) {
            DSV41_LAUNCH_GEMM_F32(4, false, 4);
        } else {
            DSV41_LAUNCH_GEMM_F32(1, false, 4);
        }
    }
#undef DSV41_LAUNCH_GEMM_F32
    return check_launch_host();
}

}   // extern "C"
