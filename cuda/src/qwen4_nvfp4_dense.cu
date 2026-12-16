// qwen4_nvfp4_dense.cu - Native Blackwell NVFP4 dense-layer kernels for Qwen4-35B-A3B.
//
// Self-contained strict-IEEE-FP32 CUDA module (no Basalt/Barbatos header dependency).
// Weight format is byte-for-byte identical to Barbatos's proven 36-byte NVFP4 dense
// layout (dsv41_nvfp4_dense.cu / moe_mxf4.cu):
//
//   64-value / 36-byte blocks, row-major [out_dim][in_dim/64][36]:
//     bytes 0..3  : four positive UE4M3 subblock scales (one per 16-value subblock)
//     bytes 4..35 : 32 code bytes; byte 4 + 8*s + j has low nibble = value[16*s + j]
//                   and high nibble = value[16*s + j + 8]
//   E2M1 nibble magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}; bit 3 is the sign.
//   value = E2M1(nibble) * UE4M3(scale) * w_global_scale (one f32 per matrix).
//
// Weight bytes per element: 36/64 = 0.5625 B/param vs Q8_0 SoA 34/32 = 1.0625 B/param
// => 9/17 = 0.529x weight bytes (~-1.2 GB off every Qwen4 decode step).
//
// Two GEMM paths (FP32 and pre-quantized 48-byte SmemQ8_1 inputs):
//   * rows 1..=3   : single-launch direct vectorized NVFP4 GEMV (zero quant launch!):
//                    FP32 input uses SM 12.0 hardware cvt.rn.f16x2.e2m1x2 + FP32 FMA with
//                    aligned 128-bit weight loads; SmemQ8_1 input consumes 48-byte
//                    Barbatos SmemQ8_1 blocks directly via coalesced uint4 + dp4a.
//   * rows 4..=64  : online vectorized split-half NVFP4 activation quantizer + Weight-in-A
//                    (M=16 weight rows x N=8*NT_SUB tokens) 4-warp Split-K native Blackwell
//                    OMMA.SF.16864 Tensor Core GEMM with 100% coalesced 128-bit cp.async.cg
//                    double-buffered SMEM weight streaming (exact 9 L2 sectors per 288B slice).
//   * rows >= 65   : large-batch OMMA.SF.16864 Tensor Core GEMM (MW=1..2, M_TILE=128..256).
//                    Compiled for __CUDA_ARCH__ < 1200 with a compile-clean software
//                    emulation fallback so the module builds on every arch.
//
// Scratch requirement for barbatos_qwen4_nvfp4_dense_gemm_f32 / _q8_1_f32:
//   rows <= 3  : 0 bytes (scratch_bytes returns >= 256 for backward compatibility)
//   rows >= 4  : align256(rows*4) + rows * (in_dim/64) * 36 bytes
//                (row global scales + split-half NVFP4 activation blocks)
//   Use barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim) for a safe upper bound.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#include <cuda_fp4.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kNvfp4BlockElems = 64;
constexpr int kNvfp4BlockBytes = 36;
constexpr int kQ81BlockElems = 32;
constexpr int kQ81BlockBytes = 36;
constexpr int kMaxSoloBlocks = 128;   // 8192 values
constexpr int kTileBlocks = 32;       // 2048 values per K tile
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTileThreads = 256;
constexpr int kTileWarps = kTileThreads / 32;

// ---- Decode path (rows 1..=16): NVFP4 x Q8_1 dp4a, adapted from dsv41 ------------

// Compact 36-byte Q8_1 block with exact FP32 scale (used for rows <= 3 FP32 input staging).
struct CompactQ81_36 {
    float d;
    int32_t qs[8];
};
static_assert(sizeof(CompactQ81_36) == kQ81BlockBytes, "CompactQ81_36 size");

// Production Barbatos 48-byte SmemQ8_1 block layout (shared by QSA, GDN, HC, quantize_q8_1).
struct __align__(16) BarbatosSmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};
static_assert(sizeof(BarbatosSmemQ8_1) == 48, "BarbatosSmemQ8_1 size");

// Exact positive E4M3 (UE4M3) decode for codes 0..126. Code 0x7F is NaN and never emitted.
__host__ __device__ __forceinline__ float nv_ue4m3_f32(uint8_t code) {
    const unsigned e = (unsigned) (code >> 3) & 15u;
    const unsigned m = (unsigned) code & 7u;
    if (e == 0u) return (float) m * 0.001953125f;   // m * 2^-9
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

__device__ __forceinline__ __half2 mxf4_fp4x2_to_half2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t lo = byte & 0xFu;
    const uint32_t hi = (byte >> 4) & 0xFu;
    const float fl = (lo & 8u) ? -kMag[lo & 7u] : kMag[lo & 7u];
    const float fh = (hi & 8u) ? -kMag[hi & 7u] : kMag[hi & 7u];
    return __floats2half2_rn(fl, fh);
#endif
}

__device__ __forceinline__ void mxf4_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

// E2M1 magnitudes doubled as signed int8 (the per-subblock scale supplies the
// other factor of two), by magnitude code. Shared with Basalt's MXFP4 table.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;   //  0  1  2  3 |  4  6  8 12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;   //  0 -1 -2 -3 | -4 -6 -8 -12

// Four nibbles in the low 16 bits of `q` as int8 doubled values, in nibble order.
__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q);
    const uint32_t neg = __byte_perm(kNeg0, kNeg1, q);
    return (int) __byte_perm(pos, neg, 0x3210 | ((q & 0x8888u) >> 1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Activation staging buffer. [token][subblock 0..3][word 0..3][block 0..NB-1]
// gives conflict-free consecutive-block lane reads.
template <int NT, int NB>
struct Stage {
    int32_t v[NT][4][4][NB];
    float d[NT][2][NB];   // per 32-value Q8_1 block: [token][half][block]
};

// One 16-value NVFP4 subblock dotted against the staged activation for all NT tokens.
template <int NT, int NB>
__device__ __forceinline__ void accum_sub(
    const Stage<NT, NB>& st,
    int lb,
    int sub,
    int half,
    uint32_t cw0,
    uint32_t cw1,
    float h,
    float (&acc)[NT]
) {
    const int e0 = e2m1x4(cw0);
    const int e1 = e2m1x4(cw0 >> 16);
    const int e2 = e2m1x4(cw1);
    const int e3 = e2m1x4(cw1 >> 16);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        int s = __dp4a(e0, st.v[t][sub][0][lb], 0);
        s = __dp4a(e1, st.v[t][sub][1][lb], s);
        s = __dp4a(e2, st.v[t][sub][2][lb], s);
        s = __dp4a(e3, st.v[t][sub][3][lb], s);
        acc[t] += h * (st.d[t][half][lb] * (float) s);
    }
}

// Accumulates one 64-value NVFP4 block (9 uint32 words) against all NT staged tokens.
template <int NT, int NB>
__device__ __forceinline__ void accum_block(
    const Stage<NT, NB>& st,
    int lb,
    float gs,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3,
    uint32_t w4,
    uint32_t w5,
    uint32_t w6,
    uint32_t w7,
    uint32_t w8,
    float (&acc)[NT]
) {
    accum_sub<NT, NB>(st, lb, 0, 0, w1, w2,
                      0.5f * nv_ue4m3_f32((uint8_t) (w0 & 0xffu)) * gs, acc);
    accum_sub<NT, NB>(st, lb, 1, 0, w3, w4,
                      0.5f * nv_ue4m3_f32((uint8_t) ((w0 >> 8) & 0xffu)) * gs, acc);
    accum_sub<NT, NB>(st, lb, 2, 1, w5, w6,
                      0.5f * nv_ue4m3_f32((uint8_t) ((w0 >> 16) & 0xffu)) * gs, acc);
    accum_sub<NT, NB>(st, lb, 3, 1, w7, w8,
                      0.5f * nv_ue4m3_f32((uint8_t) (w0 >> 24)) * gs, acc);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// ---- Fast 1-pass FP32 -> CompactQ81_36 quantizer (rows = 1..3) -----------------
__global__ void __launch_bounds__(kThreads) k_qw4_quantize_f32_to_c36(
    const float* __restrict__ src,
    CompactQ81_36* __restrict__ dst,
    int rows,
    int dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = dim >> 5;
    const long long gb = (long long) blockIdx.x * kWarps + warp;
    const long long total = (long long) rows * nb32;
    if (gb >= total) return;
    const long long row = gb / nb32;
    const int blk = (int) (gb % nb32);
    const float xi = __ldg(src + (size_t) row * dim + (size_t) blk * 32 + lane);
    const float amax = warp_max_f32(fabsf(xi));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xi * inv_d))) & 0xFF;
    const int32_t q1 = __shfl_down_sync(0xffffffffu, q, 1);
    const int32_t q2 = __shfl_down_sync(0xffffffffu, q, 2);
    const int32_t q3 = __shfl_down_sync(0xffffffffu, q, 3);
    CompactQ81_36* out = dst + (size_t) row * nb32 + blk;
    if ((lane & 3) == 0) {
        out->qs[lane >> 2] = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) out->d = d;
}

template <int NT, int NB, int THREADS>
__device__ __forceinline__ void stage_c36(
    const CompactQ81_36* __restrict__ x,
    int rows,
    int nb32,
    int kt,
    int nb_tile,
    Stage<NT, NB>& st,
    int tid
) {
    const int total = NT * nb_tile * 2;
#pragma unroll 1
    for (int idx = tid; idx < total; idx += THREADS) {
        const int t = idx / (nb_tile * 2);
        const int j = idx - t * (nb_tile * 2);
        const int lb = j >> 1;
        const int half = j & 1;
        const int s0 = half * 2;
        if (t >= rows) {
            st.v[t][s0][0][lb] = 0; st.v[t][s0][1][lb] = 0;
            st.v[t][s0][2][lb] = 0; st.v[t][s0][3][lb] = 0;
            st.v[t][s0 + 1][0][lb] = 0; st.v[t][s0 + 1][1][lb] = 0;
            st.v[t][s0 + 1][2][lb] = 0; st.v[t][s0 + 1][3][lb] = 0;
            st.d[t][half][lb] = 0.0f;
            continue;
        }
        const CompactQ81_36* xb = x + (size_t) t * nb32 + (size_t) (kt + lb) * 2 + half;
        const float dx = __ldg(&xb->d);
        const int a0 = __ldg(&xb->qs[0]), a1 = __ldg(&xb->qs[1]);
        const int a2 = __ldg(&xb->qs[2]), a3 = __ldg(&xb->qs[3]);
        const int b0 = __ldg(&xb->qs[4]), b1 = __ldg(&xb->qs[5]);
        const int b2 = __ldg(&xb->qs[6]), b3 = __ldg(&xb->qs[7]);
        st.v[t][s0][0][lb] = (int32_t) __byte_perm((unsigned) a0, (unsigned) a2, 0x5140u);
        st.v[t][s0][1][lb] = (int32_t) __byte_perm((unsigned) a0, (unsigned) a2, 0x7362u);
        st.v[t][s0][2][lb] = (int32_t) __byte_perm((unsigned) a1, (unsigned) a3, 0x5140u);
        st.v[t][s0][3][lb] = (int32_t) __byte_perm((unsigned) a1, (unsigned) a3, 0x7362u);
        st.v[t][s0 + 1][0][lb] = (int32_t) __byte_perm((unsigned) b0, (unsigned) b2, 0x5140u);
        st.v[t][s0 + 1][1][lb] = (int32_t) __byte_perm((unsigned) b0, (unsigned) b2, 0x7362u);
        st.v[t][s0 + 1][2][lb] = (int32_t) __byte_perm((unsigned) b1, (unsigned) b3, 0x5140u);
        st.v[t][s0 + 1][3][lb] = (int32_t) __byte_perm((unsigned) b1, (unsigned) b3, 0x7362u);
        st.d[t][half][lb] = dx;
    }
}

template <int NT, int NB, int THREADS>
__device__ __forceinline__ void stage_smemq81_t(
    const BarbatosSmemQ8_1* __restrict__ x,
    int rows,
    int nb32,
    int kt,
    int nb_tile,
    Stage<NT, NB>& st,
    int tid
) {
    const int total = NT * nb_tile * 2;
#pragma unroll 1
    for (int idx = tid; idx < total; idx += THREADS) {
        const int t = idx / (nb_tile * 2);
        const int j = idx - t * (nb_tile * 2);
        const int lb = j >> 1;
        const int half = j & 1;
        const int s0 = half * 2;
        if (t >= rows) {
            st.v[t][s0][0][lb] = 0; st.v[t][s0][1][lb] = 0;
            st.v[t][s0][2][lb] = 0; st.v[t][s0][3][lb] = 0;
            st.v[t][s0 + 1][0][lb] = 0; st.v[t][s0 + 1][1][lb] = 0;
            st.v[t][s0 + 1][2][lb] = 0; st.v[t][s0 + 1][3][lb] = 0;
            st.d[t][half][lb] = 0.0f;
            continue;
        }
        const BarbatosSmemQ8_1* xb = x + (size_t) t * nb32 + (size_t) (kt + lb) * 2 + half;
        const int4 qa = __ldg(reinterpret_cast<const int4*>(&xb->qs[0]));
        const int4 qb = __ldg(reinterpret_cast<const int4*>(&xb->qs[4]));
        const float dx = __ldg(&xb->d);
        st.v[t][s0][0][lb] = (int32_t) __byte_perm((unsigned) qa.x, (unsigned) qa.z, 0x5140u);
        st.v[t][s0][1][lb] = (int32_t) __byte_perm((unsigned) qa.x, (unsigned) qa.z, 0x7362u);
        st.v[t][s0][2][lb] = (int32_t) __byte_perm((unsigned) qa.y, (unsigned) qa.w, 0x5140u);
        st.v[t][s0][3][lb] = (int32_t) __byte_perm((unsigned) qa.y, (unsigned) qa.w, 0x7362u);
        st.v[t][s0 + 1][0][lb] = (int32_t) __byte_perm((unsigned) qb.x, (unsigned) qb.z, 0x5140u);
        st.v[t][s0 + 1][1][lb] = (int32_t) __byte_perm((unsigned) qb.x, (unsigned) qb.z, 0x7362u);
        st.v[t][s0 + 1][2][lb] = (int32_t) __byte_perm((unsigned) qb.y, (unsigned) qb.w, 0x5140u);
        st.v[t][s0 + 1][3][lb] = (int32_t) __byte_perm((unsigned) qb.y, (unsigned) qb.w, 0x7362u);
        st.d[t][half][lb] = dx;
    }
}

// 4-warp (128-thread, 6-CTA/SM) solo GEMV with aligned uint4 weight loads + 0-way SMEM conflicts.
template <int NT, int NB_MAX, bool IS_SMEM_Q8>
__global__ void __launch_bounds__(128, NB_MAX <= 64 ? 6 : 4) k_qw4_nvfp4_gemv_solo(
    const uint8_t* __restrict__ w,
    float gs,
    const void* __restrict__ x_ptr,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim
) {
    __shared__ Stage<NT, NB_MAX> st;
    const int nb = in_dim / kNvfp4BlockElems;
    const int nb32 = in_dim / kQ81BlockElems;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * 4 + warp;
    const bool active = o < out_dim;

    if constexpr (IS_SMEM_Q8) {
        stage_smemq81_t<NT, NB_MAX, 128>(
            static_cast<const BarbatosSmemQ8_1*>(x_ptr), rows, nb32, 0, nb, st, tid);
    } else {
        stage_c36<NT, NB_MAX, 128>(
            static_cast<const CompactQ81_36*>(x_ptr), rows, nb32, 0, nb, st, tid);
    }
    __syncthreads();

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (active) {
        const uint8_t* row = w + (size_t) o * (size_t) nb * kNvfp4BlockBytes;
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            const int sh = b & 3;
            const uint4* p = reinterpret_cast<const uint4*>(
                row + (size_t) b * kNvfp4BlockBytes - (size_t) sh * 4);
            const uint4 c0 = __ldg(p + 0), c1 = __ldg(p + 1), c2 = __ldg(p + 2);
            const uint32_t a0 = c0.x, a1 = c0.y, a2 = c0.z, a3 = c0.w;
            const uint32_t b0 = c1.x, b1 = c1.y, b2 = c1.z, b3 = c1.w;
            const uint32_t d0 = c2.x, d1 = c2.y, d2 = c2.z, d3 = c2.w;
            const uint32_t w0 = sh == 0 ? a0 : (sh == 1 ? a1 : (sh == 2 ? a2 : a3));
            const uint32_t w1 = sh == 0 ? a1 : (sh == 1 ? a2 : (sh == 2 ? a3 : b0));
            const uint32_t w2 = sh == 0 ? a2 : (sh == 1 ? a3 : (sh == 2 ? b0 : b1));
            const uint32_t w3 = sh == 0 ? a3 : (sh == 1 ? b0 : (sh == 2 ? b1 : b2));
            const uint32_t w4 = sh == 0 ? b0 : (sh == 1 ? b1 : (sh == 2 ? b2 : b3));
            const uint32_t w5 = sh == 0 ? b1 : (sh == 1 ? b2 : (sh == 2 ? b3 : d0));
            const uint32_t w6 = sh == 0 ? b2 : (sh == 1 ? b3 : (sh == 2 ? d0 : d1));
            const uint32_t w7 = sh == 0 ? b3 : (sh == 1 ? d0 : (sh == 2 ? d1 : d2));
            const uint32_t w8 = sh == 0 ? d0 : (sh == 1 ? d1 : (sh == 2 ? d2 : d3));
            accum_block<NT, NB_MAX>(st, b, gs, w0, w1, w2, w3, w4, w5, w6, w7, w8, acc);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && active && t < rows) out[(size_t) t * out_dim + o] = s;
    }
}

// Generic K-tiled fallback for rows <= 3 when (nb & 3) != 0 (e.g., in_dim = 64, 128, 192).
template <int NT, bool IS_SMEM_Q8>
__global__ void __launch_bounds__(128, 6) k_qw4_nvfp4_gemv_tiled(
    const uint8_t* __restrict__ w,
    float gs,
    const void* __restrict__ x_ptr,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim
) {
    __shared__ Stage<NT, kTileBlocks> st;
    const int nb = in_dim / kNvfp4BlockElems;
    const int nb32 = in_dim / kQ81BlockElems;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * 4 + warp;
    const bool active = o < out_dim;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint8_t* row = active ? (w + (size_t) o * (size_t) nb * kNvfp4BlockBytes) : nullptr;
    for (int kt = 0; kt < nb; kt += kTileBlocks) {
        const int nb_tile = min(kTileBlocks, nb - kt);
        if constexpr (IS_SMEM_Q8) {
            stage_smemq81_t<NT, kTileBlocks, 128>(
                static_cast<const BarbatosSmemQ8_1*>(x_ptr), rows, nb32, kt, nb_tile, st, tid);
        } else {
            stage_c36<NT, kTileBlocks, 128>(
                static_cast<const CompactQ81_36*>(x_ptr), rows, nb32, kt, nb_tile, st, tid);
        }
        __syncthreads();
        if (active && lane < nb_tile) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(
                row + (size_t) (kt + lane) * kNvfp4BlockBytes);
            accum_block<NT, kTileBlocks>(st, lane, gs,
                __ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3), __ldg(p + 4),
                __ldg(p + 5), __ldg(p + 6), __ldg(p + 7), __ldg(p + 8), acc);
        }
        if (kt + kTileBlocks < nb) __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && active && t < rows) out[(size_t) t * out_dim + o] = s;
    }
}

// ---- Prefill path (rows >= 17): split-half NVFP4 activation quantize + OMMA -----

__device__ __forceinline__ float mxf4_e4m3_byte_to_f32(uint32_t b) {
    const uint32_t exp = (b >> 3) & 15u;
    const uint32_t mant = b & 7u;
    if (exp == 0u) {
        return (float) mant * (1.0f / 512.0f); // subnormal: mant * 2^-9
    }
    if (exp == 15u && mant == 7u) {
        return 448.0f; // satfinite positive max
    }
    return (1.0f + (float) mant * 0.125f) * ldexpf(1.0f, (int) exp - 7);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ float mxf4_e2m1_nib_to_f32(uint32_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
// Software E2M1 encoder for the non-Blackwell fallback (round-to-nearest, satfinite).
__device__ __forceinline__ uint32_t mxf4_e2m1_encode_sw(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fminf(fabsf(x), 6.0f);
    uint32_t code;
    if (ax < 0.25f) code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax < 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax < 2.5f) code = 4u;
    else if (ax < 3.5f) code = 5u;
    else if (ax < 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

// Software E4M3 encoder for the non-Blackwell fallback (positive / satfinite).
__device__ __forceinline__ uint32_t mxf4_e4m3_encode_sw(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int exp = 0;
    const float frac = frexpf(x, &exp); // x = frac * 2^exp, frac in [0.5, 1)
    int e = (exp - 1) + 7;
    const float m = (frac * 2.0f - 1.0f) * 8.0f;
    if (e <= 0) {
        const float sm = x * 512.0f;
        return (uint32_t) fminf(fmaxf(sm + 0.5f, 0.0f), 7.0f);
    }
    uint32_t mant = (uint32_t) (m + 0.5f);
    if (mant >= 8u) {
        mant = 0u;
        e += 1;
    }
    if (e >= 15) {
        return 0x7Eu;
    }
    return ((uint32_t) e << 3) | mant;
}
#endif

__device__ __forceinline__ uint16_t mxf4_cvt_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out;
    // PTX operand order: last source goes to the low nibble, first source to the high nibble.
    asm("{ .reg .b8 __$mxf4_t; cvt.rn.satfinite.e2m1x2.f32 __$mxf4_t, %2, %1; mov.b16 %0, {__$mxf4_t, 0}; }"
        : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    const uint32_t l = mxf4_e2m1_encode_sw(lo);
    const uint32_t h = mxf4_e2m1_encode_sw(hi);
    return (uint16_t) ((l & 0xFu) | ((h & 0xFu) << 4));
#endif
}

__device__ __forceinline__ uint32_t mxf4_cvt_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return (uint32_t) out;
#else
    return mxf4_e4m3_encode_sw(lo) | (mxf4_e4m3_encode_sw(hi) << 8);
#endif
}

// Software emulation of OMMA.SF.16864 for __CUDA_ARCH__ < 1200 (compile-clean fallback).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ void mxf4_mma_fallback(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    float out[4];
#pragma unroll
    for (int rsel = 0; rsel < 2; ++rsel) {
#pragma unroll
        for (int csel = 0; csel < 2; ++csel) {
            const int j = t4 * 2 + csel;
            const uint32_t sa_lane = __shfl_sync(0xffffffffu, sa, group * 4 + rsel);
            const uint32_t sb_lane = __shfl_sync(0xffffffffu, sb, j * 4);
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float sc_a = mxf4_e4m3_byte_to_f32((sa_lane >> (s * 8)) & 0xFFu);
                const float sc_b = mxf4_e4m3_byte_to_f32((sb_lane >> (s * 8)) & 0xFFu);
                if (sc_a != 0.0f && sc_b != 0.0f) {
                    float sub = 0.0f;
#pragma unroll
                    for (int by = 0; by < 8; ++by) {
                        const int q = s * 2 + (by >> 2);
                        const int sh = (by & 3) * 8;
                        uint32_t wa;
                        if (rsel == 0) {
                            wa = __shfl_sync(0xffffffffu, (s < 2 ? a0 : a2), group * 4 + q);
                        } else {
                            wa = __shfl_sync(0xffffffffu, (s < 2 ? a1 : a3), group * 4 + q);
                        }
                        const uint32_t wb = __shfl_sync(0xffffffffu, (s < 2 ? b0 : b1), j * 4 + q);
                        const uint32_t ba = (wa >> sh) & 0xFFu;
                        const uint32_t bb = (wb >> sh) & 0xFFu;
                        sub = fmaf(mxf4_e2m1_nib_to_f32(ba & 0xFu), mxf4_e2m1_nib_to_f32(bb & 0xFu), sub);
                        sub = fmaf(mxf4_e2m1_nib_to_f32(ba >> 4), mxf4_e2m1_nib_to_f32(bb >> 4), sub);
                    }
                    acc = fmaf(sub, sc_a * sc_b, acc);
                }
            }
            out[rsel * 2 + csel] = acc;
        }
    }
    d0 += out[0];
    d1 += out[1];
    d2 += out[2];
    d3 += out[3];
}
#endif

// Native Blackwell OMMA.SF.16864 (mxf4nvf4) block-scaled MMA.
// Warp fragment layout (verified on sm_120a):
//   A[16,64] row-major: a0=(group, payload t4*4), a1=(group+8, payload t4*4),
//                       a2=(group, payload 16+t4*4), a3=(group+8, payload 16+t4*4)
//   B[8,64] col-major:  b0=(row group, payload t4*4), b1=(row group, payload 16+t4*4)
//   SA: t4==0 -> scales of row group, t4==1 -> scales of row group+8, else 0
//   SB: t4==0 -> scales of weight row group, else 0
//   C[16,8]: d0=(group,t4*2), d1=(group,t4*2+1), d2=(group+8,t4*2), d3=(group+8,t4*2+1)
__device__ __forceinline__ void mxf4_mma(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, "
        "{%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sa), "n"(0), "n"(0),
          "r"(sb), "n"(0), "n"(0)
    );
#else
    mxf4_mma_fallback(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
#endif
}

__device__ __forceinline__ void mxf4_cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void mxf4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void mxf4_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void mxf4_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

// Register-resident 3-candidate MSE-optimal UE4M3 scale + E2M1 sub-block quantizer.
// Tests {c0, c0-1, c0-2} in registers using hardware cvt.rn.f16x2.e2m1x2 to minimize L2
// activation quantization error on both Gaussian and Uniform distributions.
__device__ __forceinline__ void mxf4_quant_sub16_opt(
    const float (&v)[16],
    float smax,
    float row_scale,
    float inv_row6,
    uint8_t& out_sbyte,
    uint64_t& out_packed
) {
    if (!(smax > 0.0f)) {
        out_sbyte = 0;
        out_packed = 0;
        return;
    }
    float s_raw = smax * inv_row6;
    if (s_raw > 448.0f) s_raw = 448.0f;
    const int c0 = (int) (mxf4_cvt_e4m3x2(s_raw, 0.0f) & 0xFFu);
    int best_c = c0;
    float best_err = 1e38f;
    uint64_t best_packed = 0;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        const int c = c0 - d;
        if (c <= 0) break;
        const float sd = row_scale * mxf4_e4m3_byte_to_f32((uint32_t) c);
        if (!(sd > 0.0f)) continue;
        const float inv = __frcp_rn(sd);
        float err = 0.0f;
        uint64_t packed = 0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint16_t pair = mxf4_cvt_e2m1x2(v[b] * inv, v[b + 8] * inv);
            const uint8_t pb = (uint8_t) (pair & 0xFFu);
            packed |= ((uint64_t) pb) << (b * 8);
            const float2 f = __half22float2(mxf4_fp4x2_to_half2(pb));
            const float e0 = fmaf(f.x, sd, -v[b]);
            const float e1 = fmaf(f.y, sd, -v[b + 8]);
            err = fmaf(e0, e0, fmaf(e1, e1, err));
        }
        if (err < best_err) {
            best_err = err;
            best_c = c;
            best_packed = packed;
        }
    }
    if (best_err < 1e37f) {
        out_sbyte = (uint8_t) best_c;
        out_packed = best_packed;
    } else {
        out_sbyte = 0;
        out_packed = 0;
    }
}

// ---- Split-half NVFP4 activation quantizer: [rows, dim] F32 -> [rows, dim/64] 36B
//      blocks + per-row FP32 global scale (vectorized float4 loads + 3-cand MSE opt) ----
__global__ void __launch_bounds__(kTileThreads) k_qw4_quant_split_nvfp4(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_blocks,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[kTileWarps];
    const float* __restrict__ row = src + (size_t) r * dim;
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(row);
    const int n4 = dim >> 2;

    float local_max = 0.0f;
    for (int i = tid; i < n4; i += kTileThreads) {
        const float4 q = row4[i];
        local_max = fmaxf(local_max,
            fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kTileWarps) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_wmax[0] = v;
    }
    __syncthreads();

    const float row_max = s_wmax[0];
    const float row_scale = (row_max > 1e-30f) ? (row_max * (1.0f / (6.0f * 448.0f))) : 1.0f;
    const float inv_row6 = __frcp_rn(row_scale * 6.0f);
    if (tid == 0) dst_scale[r] = row_scale;

    const int n_blocks = dim >> 6;
    const int n_sub = dim >> 4;
    for (int sb = tid; sb < n_sub; sb += kTileThreads) {
        const int blk = sb >> 2;
        const int s = sb & 3;
        const float4* __restrict__ p4 = reinterpret_cast<const float4*>(row + (size_t) blk * 64 + s * 16);
        const float4 q0 = p4[0], q1 = p4[1], q2 = p4[2], q3 = p4[3];
        const float v[16] = {
            q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
            q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w
        };
        float smax = fmaxf(
            fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
            fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w)))
        );
        smax = fmaxf(smax, fmaxf(
            fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q2.z), fabsf(q2.w))),
            fmaxf(fmaxf(fabsf(q3.x), fabsf(q3.y)), fmaxf(fabsf(q3.z), fabsf(q3.w)))
        ));

        uint8_t sbyte = 0;
        uint64_t packed = 0;
        mxf4_quant_sub16_opt(v, smax, row_scale, inv_row6, sbyte, packed);

        uint8_t* ob = dst_blocks + ((size_t) r * n_blocks + blk) * 36;
        ob[s] = sbyte;
        *reinterpret_cast<uint32_t*>(ob + 4 + s * 8) = (uint32_t) (packed & 0xFFFFFFFFu);
        *reinterpret_cast<uint32_t*>(ob + 8 + s * 8) = (uint32_t) (packed >> 32);
    }
}

// ---- SmemQ8_1 (48B) -> split-half NVFP4 activation quantizer --------------------
__global__ void __launch_bounds__(kTileThreads) k_qw4_quant_smemq81_to_split_nvfp4(
    const BarbatosSmemQ8_1* __restrict__ src,
    uint8_t* __restrict__ dst_blocks,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[kTileWarps];
    const int nb32 = dim >> 5;
    const BarbatosSmemQ8_1* __restrict__ row_q = src + (size_t) r * nb32;

    // Each SmemQ8_1 block has d = amax / 127.0f, so max(|v|) <= 127.0f * d.
    float local_max = 0.0f;
    for (int b32 = tid; b32 < nb32; b32 += kTileThreads) {
        local_max = fmaxf(local_max, fabsf(row_q[b32].d) * 127.0f);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kTileWarps) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_wmax[0] = v;
    }
    __syncthreads();

    const float row_max = s_wmax[0];
    const float row_scale = (row_max > 1e-30f) ? (row_max * (1.0f / (6.0f * 448.0f))) : 1.0f;
    const float inv_row6 = __frcp_rn(row_scale * 6.0f);
    if (tid == 0) dst_scale[r] = row_scale;

    const int n_blocks = dim >> 6;
    const int n_sub = dim >> 4;
    for (int sb = tid; sb < n_sub; sb += kTileThreads) {
        const int blk = sb >> 2;
        const int s = sb & 3;
        const int b32 = blk * 2 + (s >> 1);
        const int half16 = s & 1;
        const BarbatosSmemQ8_1* xb = row_q + b32;
        const float d = __ldg(&xb->d);
        const int4 q4 = __ldg(reinterpret_cast<const int4*>(&xb->qs[half16 * 4]));
        const uint32_t words[4] = {
            (uint32_t) q4.x, (uint32_t) q4.y, (uint32_t) q4.z, (uint32_t) q4.w
        };
        float v[16];
        float smax = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t ww = words[w];
            const float v0 = (float) (int8_t) (ww & 0xFFu) * d;
            const float v1 = (float) (int8_t) ((ww >> 8) & 0xFFu) * d;
            const float v2 = (float) (int8_t) ((ww >> 16) & 0xFFu) * d;
            const float v3 = (float) (int8_t) (ww >> 24) * d;
            v[w * 4 + 0] = v0; v[w * 4 + 1] = v1; v[w * 4 + 2] = v2; v[w * 4 + 3] = v3;
            smax = fmaxf(smax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }

        uint8_t sbyte = 0;
        uint64_t packed = 0;
        mxf4_quant_sub16_opt(v, smax, row_scale, inv_row6, sbyte, packed);

        uint8_t* ob = dst_blocks + ((size_t) r * n_blocks + blk) * 36;
        ob[s] = sbyte;
        *reinterpret_cast<uint32_t*>(ob + 4 + s * 8) = (uint32_t) (packed & 0xFFFFFFFFu);
        *reinterpret_cast<uint32_t*>(ob + 8 + s * 8) = (uint32_t) (packed >> 32);
    }
}

// ---- Weight-in-A, Coalesced 128-bit 8-Warp Split-K OMMA.SF.16864 GEMM (rows = 4..64) ---
// Each CTA owns M = 16 weight rows x N = NT_SUB * 8 tokens, split across 8 warps in K
// (1 NVFP4 block per warp per 512-elem slice -> 2x warp occupancy on out_dim=2048,
// 1.125 cp.async.cg.16 loads/thread, half the weight registers, zero dummy warps!).
template <int NT_SUB>
__global__ void __launch_bounds__(256, NT_SUB <= 4 ? 4 : 2) k_qw4_nvfp4_gemm_omma_wt(
    const uint8_t* __restrict__ a_nvfp4,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_nvfp4,
    float w_gscale,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim
) {
    constexpr int SLICE_B = 288; // 8 NVFP4 blocks (512 elems) = 18 uint4
    constexpr int K_WARPS = 8;
    __shared__ union {
        __align__(16) uint8_t s_w[2][16][SLICE_B];
        float red[K_WARPS][NT_SUB][32][4];
    } sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;

    const int out_base = blockIdx.x * 16;
    const int n_base = blockIdx.y * (NT_SUB * 8);
    const int nb = in_dim >> 6;
    const size_t row_b = (size_t) nb * 36;
    const int n_iters = nb >> 3; // in_dim / 512

    const int r0_ld = tid / 18, u0_ld = tid % 18;
    const int r1_ld = (tid + 256) / 18, u1_ld = (tid + 256) % 18;
    const int o0_ld = min(out_base + r0_ld, out_dim - 1);
    const int o1_ld = min(out_base + r1_ld, out_dim - 1);
    const uint8_t* src0 = b_nvfp4 + (size_t) o0_ld * row_b + (size_t) u0_ld * 16;
    const uint8_t* src1 = (tid < 32) ? (b_nvfp4 + (size_t) o1_ld * row_b + (size_t) u1_ld * 16) : nullptr;

    auto issue_w_slice = [&](int buf, int it) {
        const size_t off = (size_t) it * SLICE_B;
        uint4* dst = reinterpret_cast<uint4*>(&sm.s_w[buf][0][0]);
        mxf4_cp_async_cg_16(dst + tid, src0 + off);
        if (tid < 32) mxf4_cp_async_cg_16(dst + tid + 256, src1 + off);
        mxf4_cp_async_commit();
    };

    issue_w_slice(0, 0);

    float acc[NT_SUB][4];
#pragma unroll
    for (int ns = 0; ns < NT_SUB; ++ns) {
        acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0.0f;
    }

    const int w_off = warp * 36;
#pragma unroll 1
    for (int it = 0; it < n_iters; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        mxf4_cp_async_wait_0();
        __syncthreads();
        if (it + 1 < n_iters) {
            issue_w_slice(nxt, it + 1);
        }

        // Load this warp's 1 weight K-block for rows (group, group+8) ONCE
        // and reuse across all NT_SUB token tiles!
        const uint8_t* w0 = &sm.s_w[cur][group][w_off];
        const uint8_t* w8 = &sm.s_w[cur][group + 8][w_off];
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0 + 4 + t4 * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w8 + 4 + t4 * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w0 + 20 + t4 * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w8 + 20 + t4 * 4);
        const uint32_t sa = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(w0)
                          : ((t4 == 1) ? *reinterpret_cast<const uint32_t*>(w8) : 0u);

        const size_t x_koff = (size_t) (it * 8 + warp) * 36;
#pragma unroll
        for (int ns = 0; ns < NT_SUB; ++ns) {
            const int tok = n_base + ns * 8 + group;
            uint32_t b0 = 0u, b1 = 0u, sb = 0u;
            if (tok < rows) {
                const uint8_t* xp = a_nvfp4 + (size_t) tok * row_b + x_koff;
                b0 = __ldg(reinterpret_cast<const uint32_t*>(xp + 4 + t4 * 4));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(xp + 20 + t4 * 4));
                sb = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(xp)) : 0u;
            }
            mxf4_mma(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3],
                     a0, a1, a2, a3, b0, b1, sa, sb);
        }
    }
    __syncthreads();

#pragma unroll
    for (int ns = 0; ns < NT_SUB; ++ns) {
#pragma unroll
        for (int v = 0; v < 4; ++v) sm.red[warp][ns][lane][v] = acc[ns][v];
    }
    __syncthreads();

    const int o0 = out_base + group;
    const int o8 = o0 + 8;
    if (warp < NT_SUB) {
        const int ns = warp;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ww = 0; ww < K_WARPS; ++ww) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += sm.red[ww][ns][lane][v];
        }
        const int tok0 = n_base + ns * 8 + t4 * 2;
        const int tok1 = tok0 + 1;
        if (tok0 < rows) {
            const float sc0 = __ldg(&a_scale[tok0]) * w_gscale;
            if (o0 < out_dim) out[(size_t) tok0 * out_dim + o0] = s[0] * sc0;
            if (o8 < out_dim) out[(size_t) tok0 * out_dim + o8] = s[2] * sc0;
        }
        if (tok1 < rows) {
            const float sc1 = __ldg(&a_scale[tok1]) * w_gscale;
            if (o0 < out_dim) out[(size_t) tok1 * out_dim + o0] = s[1] * sc1;
            if (o8 < out_dim) out[(size_t) tok1 * out_dim + o8] = s[3] * sc1;
        }
    }
}

// ---- Native OMMA.SF.16864 dense GEMM (rows >= 17) --------------------------------
// CTA tile: M_TILE = MW * 8 * 16 rows (MW m-subtiles of 16 rows per warp, 8 warps)
//           x N_TILE = 16 output columns (2 col subtiles of 8 per warp).
// Warp w handles m-subtiles [w*MW, w*MW+MW) and both n-subtiles 0..1.
// Weight (B) blocks are staged once per CTA in shared memory (shared by all 8 warps)
// with cp.async double buffering; activations (A) likewise.
template <int MW>
__global__ void __launch_bounds__(kTileThreads) k_qw4_nvfp4_gemm_omma(
    const uint8_t* __restrict__ a_nvfp4,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_nvfp4,
    float w_gscale,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim
) {
    constexpr int M_TILE = MW * 8 * 16;
    constexpr int N_TILE = 16;
    __shared__ __align__(16) uint32_t s_a[2][M_TILE * 9];
    __shared__ __align__(16) uint32_t s_b[2][N_TILE * 9];
    __shared__ float s_scale[M_TILE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int nb = in_dim >> 6;
    const int m_base_tile = blockIdx.y * M_TILE;
    const int n_base = blockIdx.x * N_TILE;
    const int m0 = m_base_tile;

    if (tid < M_TILE) {
        const int rr = m0 + tid;
        s_scale[tid] = (rr < rows) ? a_scale[rr] : 0.0f;
    }

    // Prologue: async load K-block 0 into buffer 0.
    {
        const int total_a = M_TILE * 9;
        for (int idx = tid; idx < total_a; idx += kTileThreads) {
            const int m = idx / 9;
            const int w = idx - m * 9;
            int rr = m0 + m;
            if (rr >= rows) rr = rows - 1;
            const uint8_t* src = a_nvfp4 + ((size_t) rr * nb) * 36 + w * 4;
            mxf4_cp_async_ca_4(&s_a[0][idx], src);
        }
        const int total_b = N_TILE * 9;
        for (int idx = tid; idx < total_b; idx += kTileThreads) {
            const int j = idx / 9;
            const int w = idx - j * 9;
            int cc = n_base + j;
            if (cc >= out_dim) cc = out_dim - 1;
            const uint8_t* src = b_nvfp4 + ((size_t) cc * nb) * 36 + w * 4;
            mxf4_cp_async_ca_4(&s_b[0][idx], src);
        }
    }
    mxf4_cp_async_commit();

    float acc[MW][2][4];
#pragma unroll
    for (int ms = 0; ms < MW; ++ms) {
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            acc[ms][ns][0] = 0.0f;
            acc[ms][ns][1] = 0.0f;
            acc[ms][ns][2] = 0.0f;
            acc[ms][ns][3] = 0.0f;
        }
    }

    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (b + 1 < nb);
        if (has_next) {
            const int bn = b + 1;
            const int total_a = M_TILE * 9;
            for (int idx = tid; idx < total_a; idx += kTileThreads) {
                const int m = idx / 9;
                const int w = idx - m * 9;
                int rr = m0 + m;
                if (rr >= rows) rr = rows - 1;
                const uint8_t* src = a_nvfp4 + ((size_t) rr * nb + bn) * 36 + w * 4;
                mxf4_cp_async_ca_4(&s_a[nxt][idx], src);
            }
            const int total_b = N_TILE * 9;
            for (int idx = tid; idx < total_b; idx += kTileThreads) {
                const int j = idx / 9;
                const int w = idx - j * 9;
                int cc = n_base + j;
                if (cc >= out_dim) cc = out_dim - 1;
                const uint8_t* src = b_nvfp4 + ((size_t) cc * nb + bn) * 36 + w * 4;
                mxf4_cp_async_ca_4(&s_b[nxt][idx], src);
            }
            mxf4_cp_async_commit();
            mxf4_cp_async_wait_1();
        } else {
            mxf4_cp_async_wait_0();
        }
        __syncthreads();

#pragma unroll
        for (int ms = 0; ms < MW; ++ms) {
            const int sub = warp * MW + ms;
            const int row0 = sub * 16 + group;
            const int row8 = row0 + 8;
            const uint32_t* sa_row0 = &s_a[cur][row0 * 9];
            const uint32_t* sa_row8 = &s_a[cur][row8 * 9];
            const uint32_t a0 = sa_row0[1 + t4];
            const uint32_t a1 = sa_row8[1 + t4];
            const uint32_t a2 = sa_row0[5 + t4];
            const uint32_t a3 = sa_row8[5 + t4];
            const uint32_t sa = (t4 == 0) ? sa_row0[0] : ((t4 == 1) ? sa_row8[0] : 0u);
#pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int bw = ns * 8 + group;
                const uint32_t* sb_row = &s_b[cur][bw * 9];
                const uint32_t b0 = sb_row[1 + t4];
                const uint32_t b1 = sb_row[5 + t4];
                const uint32_t sb = (t4 == 0) ? sb_row[0] : 0u;
                mxf4_mma(acc[ms][ns][0], acc[ms][ns][1], acc[ms][ns][2], acc[ms][ns][3],
                         a0, a1, a2, a3, b0, b1, sa, sb);
            }
        }
        __syncthreads();
    }

    // Epilogue: out[r, o] = raw_mma * a_scale[r] * w_gscale.
#pragma unroll
    for (int ms = 0; ms < MW; ++ms) {
        const int sub = warp * MW + ms;
        const int r0 = m_base_tile + sub * 16 + group;
        const int r8 = r0 + 8;
        const float sc0 = (r0 < rows) ? s_scale[sub * 16 + group] * w_gscale : 0.0f;
        const float sc8 = (r8 < rows) ? s_scale[sub * 16 + group + 8] * w_gscale : 0.0f;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int col = n_base + ns * 8 + t4 * 2;
            if (r0 < rows) {
                if (col < out_dim)
                    out[(size_t) r0 * out_dim + col] = acc[ms][ns][0] * sc0;
                if (col + 1 < out_dim)
                    out[(size_t) r0 * out_dim + col + 1] = acc[ms][ns][1] * sc0;
            }
            if (r8 < rows) {
                if (col < out_dim)
                    out[(size_t) r8 * out_dim + col] = acc[ms][ns][2] * sc8;
                if (col + 1 < out_dim)
                    out[(size_t) r8 * out_dim + col + 1] = acc[ms][ns][3] * sc8;
            }
        }
    }
}

// Host-only reference helpers ------------------------------------------------------
float nv_e2m1_host_f32(uint8_t c) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = mag[c & 7u];
    return (c & 8u) ? -v : v;
}

int nv_e2m1_host_dbl(uint8_t c) {
    static const int tbl[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return tbl[c & 15u];
}

float half_bits_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int exp = 127 - 14;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0u) {
                mm <<= 1;
                --exp;
            }
            mm &= 0x3ffu;
            bits = s | ((uint32_t) exp << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline size_t qw4_align256(size_t v) {
    return (v + 255u) & ~(size_t) 255u;
}

__global__ void __launch_bounds__(256) k_qw4_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t n
) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

template <bool IS_SMEM_Q8>
static inline int32_t launch_qw4_nvfp4_gemv_small(
    const uint8_t* w,
    float w_gscale,
    const void* x_ptr,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    cudaStream_t s
) {
    const int nb = in_dim / kNvfp4BlockElems;
    const unsigned gx = (unsigned) ((out_dim + 3) / 4);
    if ((nb & 3) == 0 && nb <= 64) {
        if (rows == 1)
            k_qw4_nvfp4_gemv_solo<1, 64, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else if (rows == 2)
            k_qw4_nvfp4_gemv_solo<2, 64, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else
            k_qw4_nvfp4_gemv_solo<3, 64, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
    } else if ((nb & 3) == 0 && nb <= kMaxSoloBlocks) {
        if (rows == 1)
            k_qw4_nvfp4_gemv_solo<1, kMaxSoloBlocks, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else if (rows == 2)
            k_qw4_nvfp4_gemv_solo<2, kMaxSoloBlocks, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else
            k_qw4_nvfp4_gemv_solo<3, kMaxSoloBlocks, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
    } else {
        if (rows == 1)
            k_qw4_nvfp4_gemv_tiled<1, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else if (rows == 2)
            k_qw4_nvfp4_gemv_tiled<2, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
        else
            k_qw4_nvfp4_gemv_tiled<3, IS_SMEM_Q8><<<dim3(gx, 1), 128, 0, s>>>(
                w, w_gscale, x_ptr, out_f32, rows, out_dim, in_dim);
    }
    return (int32_t) cudaGetLastError();
}

static inline int32_t launch_qw4_nvfp4_omma_dispatch(
    const uint8_t* x_blocks,
    const float* x_scale,
    const uint8_t* w,
    float w_gscale,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    cudaStream_t s
) {
    const int nb = in_dim / kNvfp4BlockElems;
    if (rows <= 64 && (nb & 7) == 0) {
        const unsigned gx = (unsigned) ((out_dim + 15) / 16);
        if (rows <= 8) {
            k_qw4_nvfp4_gemm_omma_wt<1><<<dim3(gx, 1), 256, 0, s>>>(
                x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 16) {
            k_qw4_nvfp4_gemm_omma_wt<2><<<dim3(gx, 1), 256, 0, s>>>(
                x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 32) {
            k_qw4_nvfp4_gemm_omma_wt<4><<<dim3(gx, 1), 256, 0, s>>>(
                x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
        } else if (out_dim <= 2048) {
            // For out_dim <= 2048 (gx <= 128), gy = 2 gives 256 CTAs (> 188 SMs) while weights stay hot in L2!
            const unsigned gy = (unsigned) ((rows + 31) / 32);
            k_qw4_nvfp4_gemm_omma_wt<4><<<dim3(gx, gy), 256, 0, s>>>(
                x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
        } else {
            k_qw4_nvfp4_gemm_omma_wt<8><<<dim3(gx, 1), 256, 0, s>>>(
                x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
        }
        return (int32_t) cudaGetLastError();
    }

    constexpr int kWT = 16;   // output columns per CTA
    const unsigned gx = (unsigned) ((out_dim + kWT - 1) / kWT);
    if (rows <= 128) {
        constexpr int kM1 = 8 * 16;   // MW = 1 -> 128 rows per CTA
        const unsigned gy = (unsigned) ((rows + kM1 - 1) / kM1);
        k_qw4_nvfp4_gemm_omma<1><<<dim3(gx, gy), kTileThreads, 0, s>>>(
            x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
    } else {
        constexpr int kM2 = 2 * 8 * 16;   // MW = 2 -> 256 rows per CTA
        const unsigned gy = (unsigned) ((rows + kM2 - 1) / kM2);
        k_qw4_nvfp4_gemm_omma<2><<<dim3(gx, gy), kTileThreads, 0, s>>>(
            x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim);
    }
    return (int32_t) cudaGetLastError();
}

}  // namespace

extern "C" {

#define BARBATOS_QWEN4_NVFP4_DENSE_BLOCK_ELEMS 64
#define BARBATOS_QWEN4_NVFP4_DENSE_BLOCK_BYTES 36
#define BARBATOS_QWEN4_NVFP4_DENSE_MAX_IN_DIM 16384
#define BARBATOS_QWEN4_NVFP4_OK 0
#define BARBATOS_QWEN4_NVFP4_ERR_ARG 1

size_t barbatos_qwen4_nvfp4_dense_scratch_bytes(int32_t rows, int32_t in_dim) {
    if (rows <= 0 || in_dim <= 0) return 0;
    if (rows <= 3) {
        return qw4_align256((size_t) rows * (size_t) (in_dim / 32) * 36u);
    }
    const size_t scales = qw4_align256((size_t) rows * sizeof(float));
    const size_t blocks = (size_t) rows * (size_t) (in_dim / 64) * 36u;
    return qw4_align256(scales + blocks);
}

// out_f32[rows, out_dim] = W_nvfp4[out_dim, in_dim] * x_f32[rows, in_dim]
//   w_nvfp4    : [out_dim][in_dim/64 * 36] bytes, 36-byte NVFP4 blocks
//   w_gscale   : single f32 global weight scale
//   x_f32      : [rows][in_dim] row-major f32 activations
//   rows       : 1..=3 direct 1-launch hardware-FP4 GEMV; >=4 split-half NVFP4 + OMMA.SF.16864
//   in_dim     : positive multiple of 64, <= 8192
//   scratch    : see barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim)
int32_t barbatos_qwen4_nvfp4_dense_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* scratch,
    void* stream
) {
    if (!w_nvfp4 || !x_f32 || !out_f32 || !scratch) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0 || in_dim > BARBATOS_QWEN4_NVFP4_DENSE_MAX_IN_DIM)
        return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (((uintptr_t) w_nvfp4 & 3u) != 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    const uint8_t* w = static_cast<const uint8_t*>(w_nvfp4);
    const cudaStream_t s = (cudaStream_t) stream;
    cudaError_t err;

    if (rows <= 3) {
        // ---- Low-M GEMV (rows = 1..3): 1-pass FP32->36B Q8_1 + 4-warp coalesced uint4 GEMV ----
        const int nb32 = in_dim / kQ81BlockElems;
        CompactQ81_36* xq = static_cast<CompactQ81_36*>(scratch);
        const long long blocks = (long long) rows * nb32;
        const unsigned gridq = (unsigned) ((blocks + kWarps - 1) / kWarps);
        k_qw4_quantize_f32_to_c36<<<gridq, kThreads, 0, s>>>(x_f32, xq, rows, in_dim);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int32_t) err;
        return launch_qw4_nvfp4_gemv_small<false>(
            w, w_gscale, xq, out_f32, rows, out_dim, in_dim, s);
    }

    // ---- Native Blackwell OMMA.SF.16864 path (rows >= 4) ----
    uint8_t* sc = static_cast<uint8_t*>(scratch);
    const size_t scales_bytes = qw4_align256((size_t) rows * sizeof(float));
    float* x_scale = reinterpret_cast<float*>(sc);
    uint8_t* x_blocks = sc + scales_bytes;

    k_qw4_quant_split_nvfp4<<<(unsigned) rows, kTileThreads, 0, s>>>(
        x_f32, x_blocks, x_scale, rows, in_dim);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t) err;

    return launch_qw4_nvfp4_omma_dispatch(
        x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim, s);
}

// Pre-quantized Barbatos SmemQ8_1 (48-byte) input entry point: enables 100% CUDA-Graph-safe
// fused QSA (Single/Batch/BatchSpec/PackedSpec/Mixed/MixedSpec) and fused GDN norm-gate!
int32_t barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* scratch,
    void* stream
) {
    if (!w_nvfp4 || !x_q8_1 || !out_f32 || !scratch) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0 || in_dim > BARBATOS_QWEN4_NVFP4_DENSE_MAX_IN_DIM)
        return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (((uintptr_t) w_nvfp4 & 3u) != 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    const uint8_t* w = static_cast<const uint8_t*>(w_nvfp4);
    const auto* xq = static_cast<const BarbatosSmemQ8_1*>(x_q8_1);
    const cudaStream_t s = (cudaStream_t) stream;

    if (rows <= 3) {
        return launch_qw4_nvfp4_gemv_small<true>(
            w, w_gscale, xq, out_f32, rows, out_dim, in_dim, s);
    }

    uint8_t* sc = static_cast<uint8_t*>(scratch);
    const size_t scales_bytes = qw4_align256((size_t) rows * sizeof(float));
    float* x_scale = reinterpret_cast<float*>(sc);
    uint8_t* x_blocks = sc + scales_bytes;

    k_qw4_quant_smemq81_to_split_nvfp4<<<(unsigned) rows, kTileThreads, 0, s>>>(
        xq, x_blocks, x_scale, rows, in_dim);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t) err;

    return launch_qw4_nvfp4_omma_dispatch(
        x_blocks, x_scale, w, w_gscale, out_f32, rows, out_dim, in_dim, s);
}

// Host-only reference: decode one row of packed NVFP4 [rows][cols/64][36] -> out_f32[cols].
int32_t barbatos_qwen4_nvfp4_dequant_row_f32(
    const void* packed,
    int32_t rows,
    int32_t cols,
    int32_t row,
    float global_scale,
    float* out_f32
) {
    if (!packed || !out_f32 || rows <= 0 || cols <= 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if ((cols % kNvfp4BlockElems) != 0 || row < 0 || row >= rows) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    const int nb = cols / kNvfp4BlockElems;
    const uint8_t* p = static_cast<const uint8_t*>(packed) +
                       (size_t) row * (size_t) nb * kNvfp4BlockBytes;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + (size_t) b * kNvfp4BlockBytes;
        float* out = out_f32 + (size_t) b * kNvfp4BlockElems;
        for (int sb = 0; sb < 4; ++sb) {
            const float sc = nv_ue4m3_f32(blk[sb]) * global_scale;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = blk[4 + 8 * sb + j];
                out[16 * sb + j] = nv_e2m1_host_f32(byte & 15u) * sc;
                out[16 * sb + j + 8] = nv_e2m1_host_f32(byte >> 4) * sc;
            }
        }
    }
    return BARBATOS_QWEN4_NVFP4_OK;
}

// Host emulation of the decode-path duplicated-E2M1 dp4a GEMM math (parity tests; no GPU).
// `x_q8_1_36b` is [rows][in_dim/32][36] GGML block_q8_1 rows as produced by the decoder path.
int32_t barbatos_qwen4_nvfp4_host_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    if (!w_nvfp4 || !x_q8_1_36b || !out_f32) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    const int nb = in_dim / kNvfp4BlockElems;
    const int nb32 = in_dim / kQ81BlockElems;
    const uint8_t* w = static_cast<const uint8_t*>(w_nvfp4);
    const uint8_t* x = static_cast<const uint8_t*>(x_q8_1_36b);
    const size_t wrow_bytes = (size_t) nb * kNvfp4BlockBytes;
    const size_t xrow_bytes = (size_t) nb32 * kQ81BlockBytes;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* xrow = x + (size_t) r * xrow_bytes;
        for (int o = 0; o < out_dim; ++o) {
            const uint8_t* wrow = w + (size_t) o * wrow_bytes;
            float acc = 0.f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = wrow + (size_t) b * kNvfp4BlockBytes;
                for (int sb = 0; sb < 4; ++sb) {
                    const float h = 0.5f * nv_ue4m3_f32(blk[sb]) * w_gscale;
                    const uint8_t* xb = xrow + (size_t) (b * 2 + (sb >> 1)) * kQ81BlockBytes;
                    const float dx = half_bits_f32_host((uint16_t) (xb[0] | ((uint16_t) xb[1] << 8)));
                    const int qoff = (sb & 1) * 16;
                    int dot = 0;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t cb = blk[4 + 8 * sb + j];
                        const int lo = nv_e2m1_host_dbl(cb & 15u);
                        const int hi = nv_e2m1_host_dbl(cb >> 4);
                        const int qlo = (int) (int8_t) xb[4 + qoff + j];
                        const int qhi = (int) (int8_t) xb[4 + qoff + j + 8];
                        dot += lo * qlo + hi * qhi;
                    }
                    acc += h * (dx * (float) dot);
                }
            }
            out_f32[(size_t) r * out_dim + o] = acc;
        }
    }
    return BARBATOS_QWEN4_NVFP4_OK;
}

int32_t barbatos_qwen4_nvfp4_dense_swiglu_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n,
    void* stream
) {
    if (!gate || !up || !out || n < 0) return BARBATOS_QWEN4_NVFP4_ERR_ARG;
    if (n == 0) return BARBATOS_QWEN4_NVFP4_OK;
    const unsigned grid = (unsigned) (((int64_t) n + 255) / 256);
    k_qw4_swiglu_f32<<<grid, 256, 0, (cudaStream_t) stream>>>(gate, up, out, (int64_t) n);
    return (int32_t) cudaGetLastError();
}

}  // extern "C"
