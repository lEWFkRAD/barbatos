// dsv41_nvfp4_dense.cu - Native Blackwell NVFP4 dense-layer kernels for
// DeepSeek-V4.1-Flash.
//
// Self-contained strict-FP32 CUDA module. The 64-value / 36-byte NVFP4 block
// layout and the duplicated-E2M1 dp4a math match the verified dsv41_dspark.cu
// decoder and tools/pack_deepseek41_basalt.py::nvfp4_matrix() byte for byte.
//
// Two GEMM paths:
//   * rows <= 3  : full-row activation staging + aligned uint4 __ldg weight
//                  loads (4 NVFP4 blocks == 144 B == 9 uint4 per lane group),
//                  one warp per output row.
//   * rows >= 4  : K-tiled (32 NVFP4 blocks = 2048 values per tile) shared
//                  activation staging with 8-token register reuse per weight
//                  load (NT = 8), one warp per output row.
//
// Shared-memory staging is laid out as [token][subblock][word][block] so the
// 32 lanes reading consecutive blocks hit consecutive banks (no conflicts).

#include "barbatos_dsv41_nvfp4_dense.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <cstdint>

namespace {

constexpr int kNvfp4BlockElems = BARBATOS_NVFP4_DENSE_BLOCK_ELEMS;
constexpr int kNvfp4BlockBytes = BARBATOS_NVFP4_DENSE_BLOCK_BYTES;
constexpr int kQ81BlockElems = BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_ELEMS;
constexpr int kQ81BlockBytes = BARBATOS_NVFP4_DENSE_Q8_1_BLOCK_BYTES;
constexpr int kMaxSoloBlocks = 128;   // 8192 values
constexpr int kTileBlocks = 32;       // 2048 values per K tile
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

// Q8_1 activation block as the native quantizer writes it: fp16 (d, sum), 32 int8.
struct Q81 {
    __half2 ds;
    int8_t qs[kQ81BlockElems];
};
static_assert(sizeof(Q81) == kQ81BlockBytes, "Q81 size");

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

// The E2M1 magnitudes doubled as signed int8 (the per-subblock scale supplies the
// other factor of two), by magnitude code. Shared with Basalt's MXFP4 e2m1x4 table.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;   //  0  1  2  3 |  4  6  8  12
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

// Activation staging buffer. The last dimension is the NVFP4 block index within
// the staged window; [token][subblock 0..3][word 0..3][block 0..NB-1] gives
// conflict-free consecutive-block lane reads.
template <int NT, int NB>
struct Stage {
    int32_t v[NT][4][4][NB];
    float d[NT][2][NB];   // per 32-value Q8_1 block: [token][half][block]
};

// Stages Q8_1 blocks of `rows` tokens starting at token `r0`, NVFP4 blocks
// [kt, kt + nb_tile) (all <= NB) into shared memory in NVFP4 nibble order.
// For each 32-value Q8_1 block, lo holds the first 16-value subblock ordered
// (0,8),(1,9),...,(7,15) and hi holds the second subblock in the same order.
template <int NT, int NB>
__device__ __forceinline__ void stage_q81(
    const Q81* __restrict__ x,
    int rows,
    int r0,
    int nb32,
    int kt,
    int nb_tile,
    Stage<NT, NB>& st,
    int tid
) {
    const int total = NT * nb_tile * 2;
#pragma unroll 1
    for (int idx = tid; idx < total; idx += kThreads) {
        const int t = idx / (nb_tile * 2);
        const int j = idx - t * (nb_tile * 2);
        const int lb = j >> 1;
        const int half = j & 1;
        const int r = r0 + t;
        const int s0 = half * 2;
        if (r >= rows) {
            st.v[t][s0][0][lb] = 0;
            st.v[t][s0][1][lb] = 0;
            st.v[t][s0][2][lb] = 0;
            st.v[t][s0][3][lb] = 0;
            st.v[t][s0 + 1][0][lb] = 0;
            st.v[t][s0 + 1][1][lb] = 0;
            st.v[t][s0 + 1][2][lb] = 0;
            st.v[t][s0 + 1][3][lb] = 0;
            st.d[t][half][lb] = 0.f;
            continue;
        }
        const int* p = reinterpret_cast<const int*>(
            x + (size_t) r * nb32 + (size_t)(kt + lb) * 2 + half);
        const uint32_t dsw = (uint32_t) __ldg(p + 0);
        const int a0 = __ldg(p + 1), a1 = __ldg(p + 2), a2 = __ldg(p + 3), a3 = __ldg(p + 4);
        const int b0 = __ldg(p + 5), b1 = __ldg(p + 6), b2 = __ldg(p + 7), b3 = __ldg(p + 8);
        st.v[t][s0][0][lb] = (int32_t) __byte_perm((unsigned) a0, (unsigned) a2, 0x5140u);
        st.v[t][s0][1][lb] = (int32_t) __byte_perm((unsigned) a0, (unsigned) a2, 0x7362u);
        st.v[t][s0][2][lb] = (int32_t) __byte_perm((unsigned) a1, (unsigned) a3, 0x5140u);
        st.v[t][s0][3][lb] = (int32_t) __byte_perm((unsigned) a1, (unsigned) a3, 0x7362u);
        st.v[t][s0 + 1][0][lb] = (int32_t) __byte_perm((unsigned) b0, (unsigned) b2, 0x5140u);
        st.v[t][s0 + 1][1][lb] = (int32_t) __byte_perm((unsigned) b0, (unsigned) b2, 0x7362u);
        st.v[t][s0 + 1][2][lb] = (int32_t) __byte_perm((unsigned) b1, (unsigned) b3, 0x5140u);
        st.v[t][s0 + 1][3][lb] = (int32_t) __byte_perm((unsigned) b1, (unsigned) b3, 0x7362u);
        st.d[t][half][lb] = __half2float(__ushort_as_half((uint16_t) (dsw & 0xffffu)));
    }
}

// Quantizes the [r0.., group] f32 attention slice into shared Q8_1 blocks in
// NVFP4 nibble order. `attn` is [rows][8][4096]; group in 0..7.
template <int NT, int NB>
__device__ __forceinline__ void stage_attn_f32(
    const float* __restrict__ attn,
    int rows,
    int r0,
    int group,
    int kt,
    int nb_tile,
    Stage<NT, NB>& st,
    int tid
) {
    constexpr int kGroups = 8;
    constexpr int kGroupIn = 4096;
    const int total = NT * nb_tile * 2;
    const size_t row_stride = (size_t) kGroups * kGroupIn;
    const size_t group_off = (size_t) group * kGroupIn;
    for (int idx = tid; idx < total; idx += kThreads) {
        const int t = idx / (nb_tile * 2);
        const int j = idx - t * (nb_tile * 2);
        const int lb = j >> 1;
        const int half = j & 1;
        const int r = r0 + t;
        const int s0 = half * 2;
        if (r >= rows) {
            st.v[t][s0][0][lb] = 0;
            st.v[t][s0][1][lb] = 0;
            st.v[t][s0][2][lb] = 0;
            st.v[t][s0][3][lb] = 0;
            st.v[t][s0 + 1][0][lb] = 0;
            st.v[t][s0 + 1][1][lb] = 0;
            st.v[t][s0 + 1][2][lb] = 0;
            st.v[t][s0 + 1][3][lb] = 0;
            st.d[t][half][lb] = 0.f;
            continue;
        }
        const float* xp = attn + (size_t) r * row_stride + group_off +
                          (size_t)(kt + lb) * 64 + (size_t) half * 32;
        const float4* xp4 = reinterpret_cast<const float4*>(xp);
        float amax = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 f = __ldg(xp4 + k);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
        const float d = amax / 127.0f;
        const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
        uint32_t words[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) words[k] = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 f = __ldg(xp4 + w);
            const int q0 = max(-127, min(127, __float2int_rn(f.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(f.y * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(f.z * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(f.w * inv)));
            words[w] = (uint32_t) (q0 & 0xff) | ((uint32_t) (q1 & 0xff) << 8) |
                       ((uint32_t) (q2 & 0xff) << 16) | ((uint32_t) (q3 & 0xff) << 24);
        }
        const uint32_t a0 = words[0], a1 = words[1], a2 = words[2], a3 = words[3];
        const uint32_t b0 = words[4], b1 = words[5], b2 = words[6], b3 = words[7];
        st.v[t][s0][0][lb] = (int32_t) __byte_perm(a0, a2, 0x5140u);
        st.v[t][s0][1][lb] = (int32_t) __byte_perm(a0, a2, 0x7362u);
        st.v[t][s0][2][lb] = (int32_t) __byte_perm(a1, a3, 0x5140u);
        st.v[t][s0][3][lb] = (int32_t) __byte_perm(a1, a3, 0x7362u);
        st.v[t][s0 + 1][0][lb] = (int32_t) __byte_perm(b0, b2, 0x5140u);
        st.v[t][s0 + 1][1][lb] = (int32_t) __byte_perm(b0, b2, 0x7362u);
        st.v[t][s0 + 1][2][lb] = (int32_t) __byte_perm(b1, b3, 0x5140u);
        st.v[t][s0 + 1][3][lb] = (int32_t) __byte_perm(b1, b3, 0x7362u);
        st.d[t][half][lb] = d;
    }
}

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

// Accumulates one 64-value NVFP4 block (9 uint32 words: word 0 = 4 scale bytes,
// words 1..8 = 32 code bytes) against all NT staged tokens.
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

// ---- Solo / low-batch GEMM (rows <= 3, nb divisible by 4, nb <= 128) ---------
// Full-row activation staging, one warp per output row, aligned uint4 weight loads.
template <int NT>
__global__ void __launch_bounds__(kThreads, 4) k_nvfp4_gemm_solo_vec(
    const uint8_t* __restrict__ w,
    float gs,
    const Q81* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim
) {
    __shared__ Stage<NT, kMaxSoloBlocks> st;
    const int nb = in_dim / kNvfp4BlockElems;
    const int nb32 = in_dim / kQ81BlockElems;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * kWarps + warp;
    const bool active = o < out_dim;

    stage_q81<NT, kMaxSoloBlocks>(x, rows, 0, nb32, 0, nb, st, tid);
    __syncthreads();

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    if (active) {
        const uint8_t* row = w + (size_t) o * (size_t) nb * kNvfp4BlockBytes;
#pragma unroll 1
        for (int b = lane; b < nb; b += 32) {
            // Every 16-byte tab is aligned (row_bytes is a multiple of 16 when nb % 4 == 0).
            // Three aligned uint4 loads cover a 36-byte block; select the block's 9 words.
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
            accum_block<NT, kMaxSoloBlocks>(st, b, gs, w0, w1, w2, w3, w4, w5, w6, w7, w8, acc);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && active && t < rows) out[(size_t) t * out_dim + o] = s;
    }
}

// ---- Tiled GEMM (batch rows >= 4, and generic fallback) -----------------------
// K-tiled shared activation staging (32 NVFP4 blocks per tile), one warp per
// output row, scalar uint32 __ldg block loads, NT-token register reuse.
template <int NT>
__global__ void __launch_bounds__(kThreads, 4) k_nvfp4_gemm_tile(
    const uint8_t* __restrict__ w,
    float gs,
    const Q81* __restrict__ x,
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
    const int o = blockIdx.x * kWarps + warp;
    const int r0 = blockIdx.y * NT;
    const bool active = o < out_dim;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    const uint8_t* row = active ? w + (size_t) o * (size_t) nb * kNvfp4BlockBytes : nullptr;
    for (int kt = 0; kt < nb; kt += kTileBlocks) {
        const int nb_tile = min(kTileBlocks, nb - kt);
        stage_q81<NT, kTileBlocks>(x, rows, r0, nb32, kt, nb_tile, st, tid);
        __syncthreads();
        if (active && lane < nb_tile) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(
                row + (size_t) (kt + lane) * kNvfp4BlockBytes);
            accum_block<NT, kTileBlocks>(st, lane, gs,
                __ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3), __ldg(p + 4),
                __ldg(p + 5), __ldg(p + 6), __ldg(p + 7), __ldg(p + 8), acc);
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && active && r0 + t < rows) out[(size_t) (r0 + t) * out_dim + o] = s;
    }
}

// ---- Fused Gate + Up + ClampedSwiGLU ------------------------------------------
template <int NT>
__global__ void __launch_bounds__(kThreads, 4) k_nvfp4_swiglu(
    const uint8_t* __restrict__ wg,
    float g_gs,
    const uint8_t* __restrict__ wu,
    float u_gs,
    const Q81* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int out_dim,
    int in_dim,
    float clamp_limit
) {
    __shared__ Stage<NT, kTileBlocks> st;
    const int nb = in_dim / kNvfp4BlockElems;
    const int nb32 = in_dim / kQ81BlockElems;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * kWarps + warp;
    const int r0 = blockIdx.y * NT;
    const bool active = o < out_dim;
    const size_t row_bytes = (size_t) nb * kNvfp4BlockBytes;

    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] = 0.f;
        au[t] = 0.f;
    }

    const uint8_t* gr = active ? wg + (size_t) o * row_bytes : nullptr;
    const uint8_t* ur = active ? wu + (size_t) o * row_bytes : nullptr;
    for (int kt = 0; kt < nb; kt += kTileBlocks) {
        const int nb_tile = min(kTileBlocks, nb - kt);
        stage_q81<NT, kTileBlocks>(x, rows, r0, nb32, kt, nb_tile, st, tid);
        __syncthreads();
        if (active && lane < nb_tile) {
            const size_t off = (size_t) (kt + lane) * kNvfp4BlockBytes;
            const uint32_t* pg = reinterpret_cast<const uint32_t*>(gr + off);
            accum_block<NT, kTileBlocks>(st, lane, g_gs,
                __ldg(pg + 0), __ldg(pg + 1), __ldg(pg + 2), __ldg(pg + 3), __ldg(pg + 4),
                __ldg(pg + 5), __ldg(pg + 6), __ldg(pg + 7), __ldg(pg + 8), ag);
            asm volatile("" ::: "memory");
            const uint32_t* pu = reinterpret_cast<const uint32_t*>(ur + off);
            accum_block<NT, kTileBlocks>(st, lane, u_gs,
                __ldg(pu + 0), __ldg(pu + 1), __ldg(pu + 2), __ldg(pu + 3), __ldg(pu + 4),
                __ldg(pu + 5), __ldg(pu + 6), __ldg(pu + 7), __ldg(pu + 8), au);
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float g = warp_sum(ag[t]);
        const float u = warp_sum(au[t]);
        if (lane == 0 && active && r0 + t < rows) {
            const float gv = fminf(g, clamp_limit);
            const float uv = fminf(fmaxf(u, -clamp_limit), clamp_limit);
            out[(size_t) (r0 + t) * out_dim + o] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// ---- Grouped attention output-A (o_groups = 8, [8][1024][4096]) ----------------
template <int NT>
__global__ void __launch_bounds__(kThreads, 4) k_nvfp4_attn_out_a(
    const float* __restrict__ attn,
    const uint8_t* __restrict__ wo_a,
    float gs,
    float* __restrict__ oa,
    int rows
) {
    constexpr int kGroups = 8;
    constexpr int kOutRank = 1024;
    constexpr int kGroupIn = 4096;
    constexpr int kNb = kGroupIn / kNvfp4BlockElems;          // 64
    constexpr int kOutWidth = kGroups * kOutRank;             // 8192
    __shared__ Stage<NT, kTileBlocks> st;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarps + warp;
    const int g = blockIdx.y;
    const int r0 = blockIdx.z * NT;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;

    const uint8_t* wrow = wo_a +
        (size_t) (g * kOutRank + row) * (size_t) kNb * kNvfp4BlockBytes;
    for (int kt = 0; kt < kNb; kt += kTileBlocks) {
        const int nb_tile = min(kTileBlocks, kNb - kt);
        stage_attn_f32<NT, kTileBlocks>(attn, rows, r0, g, kt, nb_tile, st, tid);
        __syncthreads();
        if (lane < nb_tile) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(
                wrow + (size_t) (kt + lane) * kNvfp4BlockBytes);
            accum_block<NT, kTileBlocks>(st, lane, gs,
                __ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3), __ldg(p + 4),
                __ldg(p + 5), __ldg(p + 6), __ldg(p + 7), __ldg(p + 8), acc);
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = warp_sum(acc[t]);
        if (lane == 0 && r0 + t < rows) {
            oa[(size_t) (r0 + t) * kOutWidth + (size_t) g * kOutRank + row] = s;
        }
    }
}

// ---- Quantize f32 activations to 36-byte GGML block_q8_1 -----------------------
__device__ __forceinline__ float q8_1_finite(float v) {
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

__device__ __forceinline__ int8_t q8_1_quant(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
}

__global__ void __launch_bounds__(kThreads) k_quantize_q8_1_36b(
    const float* __restrict__ src,
    Q81* __restrict__ dst,
    int rows,
    int dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = dim >> 5;
    const long long gb = (long long) blockIdx.x * kWarps + warp;
    const long long total = (long long) rows * nb;
    if (gb >= total) return;
    const long long row = gb / nb;
    const int blk = (int) (gb % nb);
    const float xi = src[(size_t) row * dim + blk * 32 + lane];
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    Q81* out = dst + (size_t) row * nb + blk;
    out->qs[lane] = q;
    if (lane == 0) {
        out->ds = make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
    }
}

// ---- Host-only reference helpers ---------------------------------------------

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

}  // namespace

extern "C" {

int32_t dsv41_nvfp4_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (!w_nvfp4 || !x_q8_1_36b || !out_f32) return DSV41_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return DSV41_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0 || in_dim > BARBATOS_NVFP4_DENSE_MAX_IN_DIM)
        return DSV41_NVFP4_ERR_ARG;
    const int nb = in_dim / kNvfp4BlockElems;
    const uint8_t* w = static_cast<const uint8_t*>(w_nvfp4);
    const Q81* x = static_cast<const Q81*>(x_q8_1_36b);
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((out_dim + kWarps - 1) / kWarps);

    if (rows <= 3 && (nb & 3) == 0) {
        if (rows == 1)
            k_nvfp4_gemm_solo_vec<1><<<dim3(gx, 1), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
        else if (rows == 2)
            k_nvfp4_gemm_solo_vec<2><<<dim3(gx, 1), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
        else
            k_nvfp4_gemm_solo_vec<3><<<dim3(gx, 1), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
    } else if (rows <= 3) {
        const unsigned gy = 1;
        if (rows == 1)
            k_nvfp4_gemm_tile<1><<<dim3(gx, gy), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
        else if (rows == 2)
            k_nvfp4_gemm_tile<2><<<dim3(gx, gy), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
        else
            k_nvfp4_gemm_tile<3><<<dim3(gx, gy), kThreads, 0, s>>>(
                w, w_gscale, x, out_f32, rows, out_dim, in_dim);
    } else {
        const unsigned gy = (unsigned) ((rows + 7) / 8);
        k_nvfp4_gemm_tile<8><<<dim3(gx, gy), kThreads, 0, s>>>(
            w, w_gscale, x, out_f32, rows, out_dim, in_dim);
    }
    return (int32_t) cudaGetLastError();
}

int32_t dsv41_nvfp4_attn_out_grouped_a_f32(
    const float* attn,
    const void* wo_a_nvfp4,
    float w_gscale,
    float* oa,
    int32_t rows,
    void* stream
) {
    if (!attn || !wo_a_nvfp4 || !oa || rows <= 0) return DSV41_NVFP4_ERR_ARG;
    const uint8_t* w = static_cast<const uint8_t*>(wo_a_nvfp4);
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned gx = 1024 / kWarps;   // 128
    if (rows == 1) {
        k_nvfp4_attn_out_a<1><<<dim3(gx, 8, 1), kThreads, 0, s>>>(attn, w, w_gscale, oa, rows);
    } else if (rows == 2) {
        k_nvfp4_attn_out_a<2><<<dim3(gx, 8, 1), kThreads, 0, s>>>(attn, w, w_gscale, oa, rows);
    } else if (rows == 3) {
        k_nvfp4_attn_out_a<3><<<dim3(gx, 8, 1), kThreads, 0, s>>>(attn, w, w_gscale, oa, rows);
    } else {
        const unsigned gz = (unsigned) ((rows + 7) / 8);
        k_nvfp4_attn_out_a<8><<<dim3(gx, 8, gz), kThreads, 0, s>>>(attn, w, w_gscale, oa, rows);
    }
    return (int32_t) cudaGetLastError();
}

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
) {
    if (!w_gate_nvfp4 || !w_up_nvfp4 || !x_q8_1_36b || !out_f32) return DSV41_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return DSV41_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0 || in_dim > BARBATOS_NVFP4_DENSE_MAX_IN_DIM)
        return DSV41_NVFP4_ERR_ARG;
    const uint8_t* wg = static_cast<const uint8_t*>(w_gate_nvfp4);
    const uint8_t* wu = static_cast<const uint8_t*>(w_up_nvfp4);
    const Q81* x = static_cast<const Q81*>(x_q8_1_36b);
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((out_dim + kWarps - 1) / kWarps);
    if (rows == 1) {
        k_nvfp4_swiglu<1><<<dim3(gx, 1), kThreads, 0, s>>>(
            wg, g_gscale, wu, u_gscale, x, out_f32, rows, out_dim, in_dim, clamp_limit);
    } else if (rows == 2) {
        k_nvfp4_swiglu<2><<<dim3(gx, 1), kThreads, 0, s>>>(
            wg, g_gscale, wu, u_gscale, x, out_f32, rows, out_dim, in_dim, clamp_limit);
    } else if (rows == 3) {
        k_nvfp4_swiglu<3><<<dim3(gx, 1), kThreads, 0, s>>>(
            wg, g_gscale, wu, u_gscale, x, out_f32, rows, out_dim, in_dim, clamp_limit);
    } else {
        const unsigned gy = (unsigned) ((rows + 3) / 4);
        k_nvfp4_swiglu<4><<<dim3(gx, gy), kThreads, 0, s>>>(
            wg, g_gscale, wu, u_gscale, x, out_f32, rows, out_dim, in_dim, clamp_limit);
    }
    return (int32_t) cudaGetLastError();
}

int32_t dsv41_quantize_q8_1_36b_f32(
    const float* x_f32,
    void* x_q8_1_36b,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    if (!x_f32 || !x_q8_1_36b || rows <= 0 || dim <= 0 || (dim % kQ81BlockElems) != 0)
        return DSV41_NVFP4_ERR_ARG;
    const long long blocks = (long long) rows * (dim >> 5);
    const long long grid = (blocks + kWarps - 1) / kWarps;
    if (grid > 2147483647LL) return DSV41_NVFP4_ERR_ARG;
    k_quantize_q8_1_36b<<<(unsigned) grid, kThreads, 0, (cudaStream_t) stream>>>(
        x_f32, static_cast<Q81*>(x_q8_1_36b), rows, dim);
    return (int32_t) cudaGetLastError();
}

int32_t dsv41_nvfp4_dequant_row_f32(
    const void* packed,
    int32_t rows,
    int32_t cols,
    int32_t row,
    float global_scale,
    float* out_f32
) {
    if (!packed || !out_f32 || rows <= 0 || cols <= 0) return DSV41_NVFP4_ERR_ARG;
    if ((cols % kNvfp4BlockElems) != 0 || row < 0 || row >= rows) return DSV41_NVFP4_ERR_ARG;
    const int nb = cols / kNvfp4BlockElems;
    const uint8_t* p = static_cast<const uint8_t*>(packed) +
                       (size_t) row * (size_t) nb * kNvfp4BlockBytes;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = p + (size_t) b * kNvfp4BlockBytes;
        float* out = out_f32 + (size_t) b * kNvfp4BlockElems;
        for (int s = 0; s < 4; ++s) {
            const float sc = nv_ue4m3_f32(blk[s]) * global_scale;
            for (int j = 0; j < 8; ++j) {
                const uint8_t byte = blk[4 + 8 * s + j];
                out[16 * s + j] = nv_e2m1_host_f32(byte & 15u) * sc;
                out[16 * s + j + 8] = nv_e2m1_host_f32(byte >> 4) * sc;
            }
        }
    }
    return DSV41_NVFP4_OK;
}

int32_t dsv41_nvfp4_host_gemm_f32(
    const void* w_nvfp4,
    float w_gscale,
    const void* x_q8_1_36b,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    if (!w_nvfp4 || !x_q8_1_36b || !out_f32) return DSV41_NVFP4_ERR_ARG;
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) return DSV41_NVFP4_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0) return DSV41_NVFP4_ERR_ARG;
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
                for (int s = 0; s < 4; ++s) {
                    const float h = 0.5f * nv_ue4m3_f32(blk[s]) * w_gscale;
                    const uint8_t* xb = xrow + (size_t) (b * 2 + (s >> 1)) * kQ81BlockBytes;
                    const float dx = half_bits_f32_host((uint16_t) (xb[0] | ((uint16_t) xb[1] << 8)));
                    const int qoff = (s & 1) * 16;
                    int dot = 0;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t cb = blk[4 + 8 * s + j];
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
    return DSV41_NVFP4_OK;
}

}  // extern "C"
