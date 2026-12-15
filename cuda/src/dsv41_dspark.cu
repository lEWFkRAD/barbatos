// dsv41_dspark.cu - DeepSeek-V4.1-Flash DSpark drafter Blackwell CUDA kernels.
//
// Portions adapted from MIT Basalt 0.6:
//   src/models/deepseek41/dspark_kernels.cu  (MXFP4 MoE kernels, kv/rope, Markov head)
//   src/models/deepseek41/dspark.cpp         (DSpark block graph, MQA call geometry)
//   src/models/deepseek41/kernels/attn_mqa.cu (sparse MQA + inverse RoPE)
//   include/basalt/kernels/mqa_chunk.cuh     (chunked MQA math)
// MIT License
// Copyright (c) 2023 DeepSeek
// Copyright (c) 2023-2026 The ggml authors
//
// The NVFP4 Top-32 expert kernels use the exact 64-value / 36-byte block layout emitted by
// tools/pack_deepseek41_basalt.py::nvfp4_matrix() / write_dspark_nvfp4().

#include "barbatos_dsv41_dspark.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace {

constexpr int kRowsPerBlock = 8;        // one warp per output row (down)
constexpr int kRowGroups = 4;           // rows per warp in expert kernels sharing one staged activation
constexpr int kNvfp4BlockElems = 64;
constexpr int kNvfp4BlockBytes = 36;
constexpr int kLatentW = 512;
constexpr int kRopeW = 64;
constexpr int kHeads = 64;
constexpr int kMarkovRank = 256;
constexpr int kMarkovMaxTokens = 16;
constexpr int kMqaMaxKeys = 192;        // 128 window rows + up to 64 selected block rows

// q8_1 activations as the native quantizer writes them: fp16 (d, sum), then 32 int8.
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "Q81 size");

// One q8_1 block in shared memory with its bytes in NVFP4 subblock nibble order and its scale.
// 48 bytes, so 16-byte lane reads of distinct blocks do not share a bank.
struct XBlock {
    int4 lo, hi;
    float d;
    float pad[3];
};
static_assert(sizeof(XBlock) == 48, "XBlock size");

// Exact positive E4M3 (UE4M3) decode for codes 0..126. Code 0x7F is NaN and never emitted.
__host__ __device__ __forceinline__ float dspark_ue4m3_f32(uint8_t code) {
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

// The E2M1 values doubled as int8 (the per-subblock scale supplies the other factor of two),
// by magnitude code. Shared with Basalt's MXFP4 e2m1x4 table.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;   //  0  1  2  3 |  4  6  8  12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;   //  0 -1 -2 -3 | -4 -6 -8 -12

// Four nibbles in the low 16 bits of `q` as int8 doubled values, in nibble order.
__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q), neg = __byte_perm(kNeg0, kNeg1, q);
    return (int) __byte_perm(pos, neg, 0x3210 | ((q & 0x8888u) >> 1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Stages q8_1 blocks into shared memory in the NVFP4 nibble order. For each 32-value q8_1
// block (two 16-value NVFP4 subblocks), lo holds the first subblock's 16 values ordered
// (0,8),(1,9),...,(7,15), and hi holds the second subblock's 16 values in the same order.
__device__ __forceinline__ void stage_q8_nvfp4(const Q81* __restrict__ x, int nb32, XBlock* xs) {
    for (int b = threadIdx.x; b < nb32; b += blockDim.x) {
        const int* src = reinterpret_cast<const int*>(x[b].qs);
        const int a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
        const int b0 = src[4], b1 = src[5], b2 = src[6], b3 = src[7];
        int4 lo, hi;
        lo.x = (int) __byte_perm(a0, a2, 0x5140);   // x0,  x8, x1,  x9
        lo.y = (int) __byte_perm(a0, a2, 0x7362);   // x2, x10, x3, x11
        lo.z = (int) __byte_perm(a1, a3, 0x5140);   // x4, x12, x5, x13
        lo.w = (int) __byte_perm(a1, a3, 0x7362);   // x6, x14, x7, x15
        hi.x = (int) __byte_perm(b0, b2, 0x5140);   // x16, x24, x17, x25
        hi.y = (int) __byte_perm(b0, b2, 0x7362);   // x18, x26, x19, x27
        hi.z = (int) __byte_perm(b1, b3, 0x5140);   // x20, x28, x21, x29
        hi.w = (int) __byte_perm(b1, b3, 0x7362);   // x22, x30, x23, x31
        xs[b].lo = lo;
        xs[b].hi = hi;
        xs[b].d = __low2float(x[b].ds);
    }
}

// Loads the 9 uint32 words (36 bytes) of each lane's NVFP4 blocks lane, lane+32, ...
// Rows are 4-byte aligned (36-byte blocks), with no overread past the final block.
template <int ITERS>
__device__ __forceinline__ void row_load_nvfp4(const unsigned char* row, int nb, int lane,
                                               uint32_t (&w)[ITERS][9]) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b < nb) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + (size_t) b * kNvfp4BlockBytes);
#pragma unroll
            for (int k = 0; k < 9; ++k) w[it][k] = __ldg(p + k);
        }
    }
}

// One 16-value NVFP4 subblock: two code words (8 bytes = 16 nibbles = 16 values) dotted
// against four staged activation words.
__device__ __forceinline__ int sub_dot(uint32_t cw0, uint32_t cw1, int4 a) {
    int s = 0;
    s = __dp4a(e2m1x4(cw0), a.x, s);
    s = __dp4a(e2m1x4(cw0 >> 16), a.y, s);
    s = __dp4a(e2m1x4(cw1), a.z, s);
    s = __dp4a(e2m1x4(cw1 >> 16), a.w, s);
    return s;
}

// Dot of a row row_load_nvfp4 fetched with staged q8_1 activations; every lane gets the sum.
template <int ITERS>
__device__ __forceinline__ float row_dot_nvfp4(const uint32_t (&w)[ITERS][9], const XBlock* xs,
                                               int nb, int lane, float gs) {
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const uint32_t sw = w[it][0];
        const float h0 = 0.5f * dspark_ue4m3_f32((uint8_t) (sw & 0xffu)) * gs;
        const float h1 = 0.5f * dspark_ue4m3_f32((uint8_t) ((sw >> 8) & 0xffu)) * gs;
        const float h2 = 0.5f * dspark_ue4m3_f32((uint8_t) ((sw >> 16) & 0xffu)) * gs;
        const float h3 = 0.5f * dspark_ue4m3_f32((uint8_t) (sw >> 24)) * gs;
        const XBlock& x0 = xs[2 * b];
        const XBlock& x1 = xs[2 * b + 1];
        const int s0 = sub_dot(w[it][1], w[it][2], x0.lo);
        const int s1 = sub_dot(w[it][3], w[it][4], x0.hi);
        const int s2 = sub_dot(w[it][5], w[it][6], x1.lo);
        const int s3 = sub_dot(w[it][7], w[it][8], x1.hi);
        acc += h0 * (x0.d * (float) s0);
        acc += h1 * (x0.d * (float) s1);
        acc += h2 * (x1.d * (float) s2);
        acc += h3 * (x1.d * (float) s3);
    }
    return warp_sum(acc);
}

// Grid (n_ff / 16, n_tokens * k): the block's 8 warps are 4 rows x (gate, up), kRowGroups
// times over the activation row it staged once.
template <int ITERS>
__global__ void __launch_bounds__(256) k_gate_up_nvfp4(
    const unsigned char* __restrict__ gw,
    const unsigned char* __restrict__ uw,
    const float* __restrict__ g_gs,
    const float* __restrict__ u_gs,
    int n_in,
    int n_ff,
    const Q81* __restrict__ x,
    const int32_t* __restrict__ ids,
    int k,
    float clamp,
    const int32_t* __restrict__ live,
    float* __restrict__ h) {
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float res[kRowGroups][8];
    const int nb64 = n_in / kNvfp4BlockElems;
    const int nb32 = n_in / 32;
    const size_t row_bytes = (size_t) nb64 * kNvfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y;
    const int t = pair / k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (live && t >= *live) return;   // a row nothing reads
    const int e = ids[pair];
    const float gs = (warp & 1) ? u_gs[e] : g_gs[e];
    const int r0 = blockIdx.x * kRowGroups * (kRowsPerBlock / 2);
    const unsigned char* w0 =
        ((warp & 1) ? uw : gw) + ((size_t) e * n_ff + r0 + (warp >> 1)) * row_bytes;
    const size_t step = (size_t) (kRowsPerBlock / 2) * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][9];
    row_load_nvfp4<ITERS>(w0, nb64, lane, w[0]);
    stage_q8_nvfp4(x + (size_t) t * nb32, nb32, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load_nvfp4<ITERS>(w0 + (size_t) (q + 1) * step, nb64, lane, w[(q + 1) & 1]);
        const float v = row_dot_nvfp4<ITERS>(w[q & 1], xs, nb64, lane, gs);
        if (lane == 0) res[q][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < kRowGroups * (kRowsPerBlock / 2)) {
        const int q = threadIdx.x / (kRowsPerBlock / 2);
        const int i = threadIdx.x % (kRowsPerBlock / 2);
        const float g = fminf(res[q][2 * i], clamp);
        const float u = fminf(fmaxf(res[q][2 * i + 1], -clamp), clamp);
        h[(size_t) pair * n_ff + r0 + threadIdx.x] = g / (1.f + __expf(-g)) * u;
    }
}

// Grid (n_out / 32, n_tokens * k): one warp per output row, kRowGroups rows per warp.
template <int ITERS>
__global__ void __launch_bounds__(256) k_down_nvfp4(
    const unsigned char* __restrict__ dw,
    const float* __restrict__ d_gs,
    int n_ff,
    int n_out,
    const Q81* __restrict__ hq,
    const int32_t* __restrict__ ids,
    int k,
    const int32_t* __restrict__ live,
    float* __restrict__ d) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb64 = n_ff / kNvfp4BlockElems;
    const int nb32 = n_ff / 32;
    const size_t row_bytes = (size_t) nb64 * kNvfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * kRowGroups * kRowsPerBlock + warp;
    if (live && pair / k >= *live) {   // a row nothing reads: zeros keep later sums finite
        if (lane == 0)
            for (int q = 0; q < kRowGroups; ++q) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = 0.f;
        return;
    }
    const int e = ids[pair];
    const float gs = d_gs[e];
    const unsigned char* w0 = dw + ((size_t) e * n_out + r0) * row_bytes;
    const size_t step = (size_t) kRowsPerBlock * row_bytes;
    uint32_t w[2][ITERS][9];
    row_load_nvfp4<ITERS>(w0, nb64, lane, w[0]);
    stage_q8_nvfp4(hq + (size_t) pair * nb32, nb32, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load_nvfp4<ITERS>(w0 + (size_t) (q + 1) * step, nb64, lane, w[(q + 1) & 1]);
        const float v = row_dot_nvfp4<ITERS>(w[q & 1], xs, nb64, lane, gs);
        if (lane == 0) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = v;
    }
}

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

// RMSNorm + interleaved RoPE on the trailing 64 dims of a 512-wide latent row.
__global__ void k_kv_rope(const float* __restrict__ raw, const float* __restrict__ norm_w,
                          const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                          float* __restrict__ kv_out, __half* __restrict__ ring, int ring_slots) {
    __shared__ float sh[kLatentW];
    __shared__ float red[32];
    const int t = blockIdx.x;
    const int c = threadIdx.x;
    const float v = raw[(size_t) t * kLatentW + c];
    const float ss = block_sum(v * v, red);
    const float y = v * (1.0f / sqrtf(ss / (float) kLatentW + eps)) * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatentW - kRopeW) {
        const int p = (c - (kLatentW - kRopeW)) >> 1;
        const float x0 = sh[kLatentW - kRopeW + 2 * p];
        const float x1 = sh[kLatentW - kRopeW + 2 * p + 1];
        float s, co;
        sincosf((float) pos[t] * freq[p], &s, &co);
        o = (c & 1) ? x0 * s + x1 * co : x0 * co - x1 * s;
    }
    if (kv_out) kv_out[(size_t) t * kLatentW + c] = o;
    if (ring && ring_slots > 0) {
        int slot = pos[t] % ring_slots;
        if (slot < 0) slot += ring_slots;
        ring[(size_t) slot * kLatentW + c] = __float2half(o);
    }
}

// ---- Block MQA attention ------------------------------------------------------------------------
// Grid (64 heads, n_tokens), block 256: one block per (token, head). Keys are the token's window
// rows from the ring plus the selected bidirectional blockkv rows, in both cases 512-wide latents.
__global__ void __launch_bounds__(256) k_mqa_block(
    const float* __restrict__ q,
    int32_t n_tokens,
    const uint16_t* __restrict__ ring,
    int32_t ring_slots,
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_n,
    const void* __restrict__ blockkv,
    int32_t blockkv_f16,
    const int32_t* __restrict__ sel,
    int32_t n_sel,
    const int32_t* __restrict__ comp_limit,
    const int32_t* __restrict__ positions,
    const float* __restrict__ sinks,
    float scale,
    const float* __restrict__ rope_freq,
    float rope_mscale,
    float* __restrict__ out) {
    __shared__ int row_id[kMqaMaxKeys];
    __shared__ uint8_t row_is_win[kMqaMaxKeys];
    __shared__ float scores[kMqaMaxKeys];
    __shared__ float out_sh[kLatentW];
    __shared__ int nkeys_sh;
    __shared__ float denom_sh;

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= kHeads || t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) {
        int nk = 0;
        const int wn = (win_n && ring && ring_slots > 0) ? win_n[t] : 0;
        if (wn > 0) {
            const int ws = win_start ? win_start[t] : 0;
            const int capped = wn > 128 ? 128 : wn;
            for (int j = 0; j < capped && nk < kMqaMaxKeys; ++j) {
                int slot = (ws + j) % ring_slots;
                if (slot < 0) slot += ring_slots;
                row_id[nk] = slot;
                row_is_win[nk] = 1;
                ++nk;
            }
        }
        if (sel && blockkv && n_sel > 0) {
            const int lim = comp_limit ? comp_limit[t] : 0x7fffffff;
            for (int j = 0; j < n_sel && nk < kMqaMaxKeys; ++j) {
                const int id = sel[(size_t) t * n_sel + j];
                if (id >= 0 && id < lim) {
                    row_id[nk] = id;
                    row_is_win[nk] = 0;
                    ++nk;
                }
            }
        }
        nkeys_sh = nk;
    }
    __syncthreads();
    const int nk = nkeys_sh;
    if (nk <= 0) {
        float* oh = out + ((size_t) t * kHeads + h) * kLatentW;
        for (int d = tid; d < kLatentW; d += blockDim.x) oh[d] = 0.f;
        return;
    }

    const float* qh = q + ((size_t) t * kHeads + h) * kLatentW;
    // Scores: each warp handles keys warp, warp+8, ...
    for (int k = warp; k < nk; k += 8) {
        float s = 0.f;
        if (row_is_win[k] != 0) {
            const __half* row = reinterpret_cast<const __half*>(ring + (size_t) row_id[k] * kLatentW);
            for (int d = lane; d < kLatentW; d += 32)
                s = fmaf(qh[d], __half2float(row[d]), s);
        } else if (blockkv_f16) {
            const __half* row = reinterpret_cast<const __half*>(
                static_cast<const uint16_t*>(blockkv) + (size_t) row_id[k] * kLatentW);
            for (int d = lane; d < kLatentW; d += 32)
                s = fmaf(qh[d], __half2float(row[d]), s);
        } else {
            const float* row = static_cast<const float*>(blockkv) + (size_t) row_id[k] * kLatentW;
            for (int d = lane; d < kLatentW; d += 32) s = fmaf(qh[d], row[d], s);
        }
        s = warp_sum(s);
        if (lane == 0) scores[k] = s * scale;
    }
    __syncthreads();

    // Softmax over keys + attention sink (sink joins the denominator, has no value).
    if (warp == 0) {
        const float sink = sinks[h];
        float m = -INFINITY;
        for (int k = lane; k < nk; k += 32) m = fmaxf(m, scores[k]);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        m = fmaxf(m, sink);
        float l = 0.f;
        for (int k = lane; k < nk; k += 32) {
            const float s = scores[k];
            const float e = (s == -INFINITY) ? 0.f : expf(s - m);
            scores[k] = e;
            l += e;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) denom_sh = l + expf(sink - m);
    }
    __syncthreads();
    const float inv_denom = 1.0f / denom_sh;
    for (int k = tid; k < nk; k += blockDim.x) scores[k] *= inv_denom;
    __syncthreads();

    // Weighted sum of the values (latents), two dims per thread.
    float a0 = 0.f, a1 = 0.f;
    for (int k = 0; k < nk; ++k) {
        const float w = scores[k];
        if (row_is_win[k] != 0) {
            const __half* row = reinterpret_cast<const __half*>(ring + (size_t) row_id[k] * kLatentW);
            a0 = fmaf(w, __half2float(row[tid]), a0);
            a1 = fmaf(w, __half2float(row[tid + 256]), a1);
        } else if (blockkv_f16) {
            const __half* row = reinterpret_cast<const __half*>(
                static_cast<const uint16_t*>(blockkv) + (size_t) row_id[k] * kLatentW);
            a0 = fmaf(w, __half2float(row[tid]), a0);
            a1 = fmaf(w, __half2float(row[tid + 256]), a1);
        } else {
            const float* row = static_cast<const float*>(blockkv) + (size_t) row_id[k] * kLatentW;
            a0 = fmaf(w, row[tid], a0);
            a1 = fmaf(w, row[tid + 256], a1);
        }
    }
    out_sh[tid] = a0;
    out_sh[tid + 256] = a1;
    __syncthreads();

    // Inverse RoPE on the trailing 64 dims.
    if (tid < kRopeW / 2) {
        const int base = (kLatentW - kRopeW) + 2 * tid;
        const float x0 = out_sh[base];
        const float x1 = out_sh[base + 1];
        float s, co;
        sincosf((float) positions[t] * rope_freq[tid], &s, &co);
        s *= rope_mscale;
        co *= rope_mscale;
        s = -s;
        out_sh[base] = x0 * co - x1 * s;
        out_sh[base + 1] = x0 * s + x1 * co;
    }
    __syncthreads();
    float* oh = out + ((size_t) t * kHeads + h) * kLatentW;
    oh[tid] = out_sh[tid];
    oh[tid + 256] = out_sh[tid + 256];
}

// ---- Markov head + argmax + confidence ---------------------------------------------------------
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// One fused pass over the vocab for one draft position: gather w1[prev] into shared, compute the
// Markov-biased logits over all vocab rows (8 warps = 8 vocab rows per block), atomically keep the
// block's best key, and (block 0) the confidence sigmoid for the position.
__global__ void __launch_bounds__(256) k_markov_row(
    const uint16_t* __restrict__ w1,
    const uint16_t* __restrict__ w2,
    const float* __restrict__ logits,
    const float* __restrict__ conf_w,
    const float* __restrict__ h,
    int n_vocab,
    int n_embd,
    int32_t prev_tok,
    const unsigned long long* prev_key,
    unsigned long long* dest_key,
    float* __restrict__ conf_out) {
    __shared__ float p[kMarkovRank];
    __shared__ float bval[8];
    __shared__ int bidx[8];
    __shared__ float cred[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int32_t ptok = prev_tok;
    if (prev_key) {
        const unsigned long long pk = *prev_key;
        ptok = (int32_t) ~(uint32_t) (pk & 0xffffffffull);
    }
    p[tid] = bf16f(w1[(size_t) ptok * kMarkovRank + (size_t) tid]);
    __syncthreads();

    if (lane == 0) {
        bval[warp] = -INFINITY;
        bidx[warp] = 0x7fffffff;
    }
    const int v = (int) blockIdx.x * 8 + warp;
    if (v < n_vocab) {
        const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) v * kMarkovRank + lane * 8);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s += __uint_as_float(words[j] << 16) * p[lane * 8 + 2 * j];
            s += __uint_as_float(words[j] & 0xffff0000u) * p[lane * 8 + 2 * j + 1];
        }
        s = warp_sum(s);
        if (lane == 0) {
            bval[warp] = logits[v] + s;
            bidx[warp] = v;
        }
    }

    if (blockIdx.x == 0) {
        float s = 0.f;
        for (int i = tid; i < n_embd; i += blockDim.x) s += conf_w[i] * h[i];
        for (int i = tid; i < kMarkovRank; i += blockDim.x) s += conf_w[n_embd + i] * p[i];
        s = warp_sum(s);
        if (lane == 0) cred[warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = lane < 8 ? bval[lane] : -INFINITY;
        int bi = lane < 8 ? bidx[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0 && bi != 0x7fffffff) {
            const uint32_t bits = __float_as_uint(bv);
            const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
            const unsigned long long key =
                ((unsigned long long) ord << 32) | (unsigned long long) (uint32_t) ~bi;
            atomicMax(dest_key, key);
        }
        if (blockIdx.x == 0) {
            float cs = lane < 8 ? cred[lane] : 0.f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) cs += __shfl_down_sync(0xffffffffu, cs, o);
            if (lane == 0) *conf_out = 1.0f / (1.0f + expf(-cs));
        }
    }
}

__global__ void k_markov_unpack(const unsigned long long* __restrict__ keys, int32_t n,
                                int32_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (int32_t) ~(uint32_t) (keys[i] & 0xffffffffull);
}

// Global device symbol used when callers pass a NULL key_workspace to dspark_markov_select_f32.
}  // namespace

__device__ unsigned long long barbatos_dspark_markov_keys[kMarkovMaxTokens];

// Q8_1 quantization into the 36-byte Q81 layout the NVFP4 expert kernels consume.
// One block of 32 threads per 32-value block; grid (dim/32, n_tokens).
__global__ void k_quant_q8_1(const float* __restrict__ x, Q81* __restrict__ out, int dim) {
    const int row = blockIdx.y;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const float v = x[(size_t) row * dim + (size_t) b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
    int q = (int) lrintf(v * inv);
    q = max(-127, min(127, q));
    Q81* dst = out + (size_t) row * (dim >> 5) + b;
    dst->qs[lane] = (int8_t) q;
    if (lane == 0) {
        dst->ds = __halves2half2(__float2half(d), __float2half(0.f));
    }
}

// Weighted sum of the top-k routed expert outputs plus the shared branch, in fixed order.
__global__ void k_moe_combine(const float* __restrict__ moe_d, const float* __restrict__ rw,
                              const float* __restrict__ sh_out, int n_tokens, int k, int n_out,
                              float* __restrict__ out) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n_tokens * n_out;
    if (idx >= total) return;
    const int t = (int) (idx / n_out);
    float s = sh_out[idx];
    for (int j = 0; j < k; ++j) s += rw[(size_t) t * k + j] * moe_d[((size_t) t * k + j) * n_out + (idx % n_out)];
    out[idx] = s;
}

namespace {

// Host-only reference decode helpers.
static inline float nvfp4_e2m1_host(uint8_t c) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = mag[c & 7u];
    return (c & 8u) ? -v : v;
}

// Fused hidden-state tap: mean of the four mHC residual streams written
// straight into the drafter feature buffer at `target_slot`.
__global__ void k_tap_hc_mean(const float* __restrict__ x, int rows, int n_embd,
                              float* __restrict__ out, int out_stride, int target_slot) {
    const size_t total = (size_t) rows * (size_t) n_embd;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / (size_t) n_embd;
    const int c = (int) (i - r * (size_t) n_embd);
    const float* p = x + r * 4 * (size_t) n_embd + (size_t) c;
    const float v = (p[0] + p[n_embd] + p[2 * n_embd] + p[3 * n_embd]) * 0.25f;
    out[r * (size_t) out_stride + (size_t) target_slot * n_embd + (size_t) c] = v;
}

}  // namespace

extern "C" {

int32_t barbatos_dspark_tap_hc_mean_f32(
    const float* x_4streams,
    int32_t rows,
    int32_t n_embd,
    float* out_tap,
    int32_t out_stride_floats,
    int32_t target_slot,
    void* stream) {
    if (!x_4streams || !out_tap) return DSPARK_ERR_ARG;
    if (rows <= 0 || n_embd <= 0) return DSPARK_ERR_ARG;
    if (target_slot < 0 || target_slot >= 3) return DSPARK_ERR_ARG;
    if (out_stride_floats < 3 * n_embd) return DSPARK_ERR_ARG;
    const size_t total = (size_t) rows * (size_t) n_embd;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    k_tap_hc_mean<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        x_4streams, rows, n_embd, out_tap, out_stride_floats, target_slot);
    return (int32_t) cudaGetLastError();
}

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
    void* stream) {
    if (!gate_w || !up_w || !gate_gs || !up_gs || !x_q8_1 || !ids || !h) return DSPARK_ERR_ARG;
    if (n_in <= 0 || n_in > 6144 || (n_in % kNvfp4BlockElems) != 0) return DSPARK_ERR_ARG;
    if (n_ff <= 0 || (n_ff % (kRowGroups * kRowsPerBlock / 2)) != 0) return DSPARK_ERR_ARG;
    if (n_tokens <= 0 || k <= 0 || (long long) n_tokens * k > 65535) return DSPARK_ERR_ARG;
    const int iters = (n_in / kNvfp4BlockElems + 31) / 32;
    if (iters <= 0 || iters > 3) return DSPARK_ERR_ARG;
    const size_t smem = (size_t) (n_in / 32) * sizeof(XBlock);
    const dim3 grid((unsigned) (n_ff / (kRowGroups * kRowsPerBlock / 2)), (unsigned) (n_tokens * k));
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned char* gw = static_cast<const unsigned char*>(gate_w);
    const unsigned char* uw = static_cast<const unsigned char*>(up_w);
    const Q81* xq = static_cast<const Q81*>(x_q8_1);
    if (iters == 1) {
        k_gate_up_nvfp4<1><<<grid, 256, smem, s>>>(gw, uw, gate_gs, up_gs, n_in, n_ff, xq, ids, k, clamp,
                                                    live_rows, h);
    } else if (iters == 2) {
        k_gate_up_nvfp4<2><<<grid, 256, smem, s>>>(gw, uw, gate_gs, up_gs, n_in, n_ff, xq, ids, k, clamp,
                                                    live_rows, h);
    } else {
        k_gate_up_nvfp4<3><<<grid, 256, smem, s>>>(gw, uw, gate_gs, up_gs, n_in, n_ff, xq, ids, k, clamp,
                                                    live_rows, h);
    }
    return (int32_t) cudaGetLastError();
}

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
    void* stream) {
    if (!down_w || !down_gs || !h_q8_1 || !ids || !d) return DSPARK_ERR_ARG;
    if (n_ff <= 0 || n_ff > 6144 || (n_ff % kNvfp4BlockElems) != 0) return DSPARK_ERR_ARG;
    if (n_out <= 0 || (n_out % (kRowGroups * kRowsPerBlock)) != 0) return DSPARK_ERR_ARG;
    if (n_tokens <= 0 || k <= 0 || (long long) n_tokens * k > 65535) return DSPARK_ERR_ARG;
    const int iters = (n_ff / kNvfp4BlockElems + 31) / 32;
    if (iters <= 0 || iters > 3) return DSPARK_ERR_ARG;
    const size_t smem = (size_t) (n_ff / 32) * sizeof(XBlock);
    const dim3 grid((unsigned) (n_out / (kRowGroups * kRowsPerBlock)), (unsigned) (n_tokens * k));
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned char* dw = static_cast<const unsigned char*>(down_w);
    const Q81* hq = static_cast<const Q81*>(h_q8_1);
    if (iters == 1) {
        k_down_nvfp4<1><<<grid, 256, smem, s>>>(dw, down_gs, n_ff, n_out, hq, ids, k, live_rows, d);
    } else if (iters == 2) {
        k_down_nvfp4<2><<<grid, 256, smem, s>>>(dw, down_gs, n_ff, n_out, hq, ids, k, live_rows, d);
    } else {
        k_down_nvfp4<3><<<grid, 256, smem, s>>>(dw, down_gs, n_ff, n_out, hq, ids, k, live_rows, d);
    }
    return (int32_t) cudaGetLastError();
}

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
    void* stream) {
    if (!raw || !norm_w || !pos || !rope_freq) return DSPARK_ERR_ARG;
    if (n_tokens <= 0) return DSPARK_ERR_ARG;
    if (ring && ring_slots <= 0) return DSPARK_ERR_ARG;
    if (!kv_out && !ring) return DSPARK_ERR_ARG;
    k_kv_rope<<<(unsigned) n_tokens, kLatentW, 0, (cudaStream_t) stream>>>(
        raw, norm_w, pos, eps, rope_freq, kv_out, reinterpret_cast<__half*>(ring), ring_slots);
    return (int32_t) cudaGetLastError();
}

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
    void* stream) {
    if (!q || !positions || !sinks || !rope_freq || !out) return DSPARK_ERR_ARG;
    if (n_tokens <= 0 || n_tokens > 16) return DSPARK_ERR_ARG;
    if (n_sel < 0 || n_sel > 64) return DSPARK_ERR_ARG;
    if (ring && ring_slots <= 0) return DSPARK_ERR_ARG;
    if (n_sel > 0 && (!sel || !blockkv)) return DSPARK_ERR_ARG;
    if (ring && win_n && !win_start) return DSPARK_ERR_ARG;
    const dim3 grid(kHeads, (unsigned) n_tokens);
    k_mqa_block<<<grid, 256, 0, (cudaStream_t) stream>>>(
        q, n_tokens, ring, ring_slots, win_start, win_n, blockkv, blockkv_f16, sel, n_sel, comp_limit,
        positions, sinks, scale, rope_freq, rope_mscale, out);
    return (int32_t) cudaGetLastError();
}

uint64_t dspark_markov_select_workspace_bytes(int32_t n_tokens) {
    return (n_tokens > 0 && n_tokens <= kMarkovMaxTokens) ? (uint64_t) n_tokens * sizeof(uint64_t) : 0;
}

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
    void* stream) {
    if (!markov_w1 || !markov_w2 || !logits || !conf_w || !h || !out_tokens || !out_conf) return DSPARK_ERR_ARG;
    if (n_tokens <= 0 || n_tokens > kMarkovMaxTokens || n_vocab <= 0 || n_embd <= 0) return DSPARK_ERR_ARG;
    const cudaStream_t s = (cudaStream_t) stream;
    unsigned long long* ws = reinterpret_cast<unsigned long long*>(key_workspace);
    if (!ws) {
        void* sym = nullptr;
        const cudaError_t e = cudaGetSymbolAddress(&sym, barbatos_dspark_markov_keys);
        if (e != cudaSuccess) return (int32_t) e;
        ws = reinterpret_cast<unsigned long long*>(sym);
    }
    cudaError_t e = cudaMemsetAsync(ws, 0, (size_t) n_tokens * sizeof(unsigned long long), s);
    if (e != cudaSuccess) return (int32_t) e;
    const int blocks = (n_vocab + 7) / 8;
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t prev_tok = i == 0 ? anchor_tok : 0;
        const unsigned long long* prev_key = i == 0 ? nullptr : ws + (i - 1);
        k_markov_row<<<blocks, 256, 0, s>>>(
            markov_w1, markov_w2, logits + (size_t) i * n_vocab, conf_w, h + (size_t) i * n_embd,
            n_vocab, n_embd, prev_tok, prev_key, ws + i, out_conf + i);
        e = cudaGetLastError();
        if (e != cudaSuccess) return (int32_t) e;
    }
    k_markov_unpack<<<(n_tokens + 31) / 32, 32, 0, s>>>(ws, n_tokens, out_tokens);
    return (int32_t) cudaGetLastError();
}

int32_t dspark_quantize_q8_1_f32(
    const float* x,
    void* out,
    int32_t n_tokens,
    int32_t dim,
    void* stream) {
    if (!x || !out || n_tokens <= 0 || dim <= 0 || (dim % 32) != 0) return DSPARK_ERR_ARG;
    const dim3 grid((unsigned) (dim / 32), (unsigned) n_tokens);
    k_quant_q8_1<<<grid, 32, 0, (cudaStream_t) stream>>>(x, static_cast<Q81*>(out), dim);
    return (int32_t) cudaGetLastError();
}

int32_t dspark_moe_combine_f32(
    const float* moe_d,
    const float* rw,
    const float* sh_out,
    int32_t n_tokens,
    int32_t k,
    int32_t n_out,
    float* out,
    void* stream) {
    if (!moe_d || !rw || !sh_out || !out || n_tokens <= 0 || k <= 0 || n_out <= 0) return DSPARK_ERR_ARG;
    const size_t total = (size_t) n_tokens * n_out;
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    k_moe_combine<<<blocks, 256, 0, (cudaStream_t) stream>>>(moe_d, rw, sh_out, n_tokens, k, n_out, out);
    return (int32_t) cudaGetLastError();
}

int32_t dspark_nvfp4_decode_matrix_f32(
    const void* packed,
    int32_t rows,
    int32_t cols,
    float global_scale,
    float* out_f32) {
    if (!packed || !out_f32 || rows <= 0 || cols <= 0 || (cols % kNvfp4BlockElems) != 0)
        return DSPARK_ERR_ARG;
    const uint8_t* p = static_cast<const uint8_t*>(packed);
    const int nb = cols / kNvfp4BlockElems;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = p + ((size_t) r * nb + b) * kNvfp4BlockBytes;
            float* out = out_f32 + (size_t) r * cols + (size_t) b * kNvfp4BlockElems;
            for (int s = 0; s < 4; ++s) {
                const float sc = dspark_ue4m3_f32(blk[s]) * global_scale;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = blk[4 + 8 * s + j];
                    out[16 * s + j] = nvfp4_e2m1_host(byte & 15u) * sc;
                    out[16 * s + j + 8] = nvfp4_e2m1_host(byte >> 4) * sc;
                }
            }
        }
    }
    return DSPARK_OK;
}

}  // extern "C"
