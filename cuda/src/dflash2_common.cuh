#pragma once

// Shared device helpers, types, and Top-16 / Bilinear Select launchers
// shared between Inkling-2 DFlash2 (`dflash2.cu`) and Qwen4 DFlash2 (`qwen4_dflash2.cu`).

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace barbatos_df2 {

constexpr int kBlock = 8;
constexpr int kHeadDim = 128;
constexpr int kConvGroup = 16;
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr int kTopChunk = 4096;

struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float bf16f(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float softcap_val(float v, float cap) {
    return cap > 0.0f ? cap * fast_tanh(v / cap) : v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += red[j];
    __syncthreads();
    return s;
}

__device__ __forceinline__ void warp_quantize_q8_1(float v, int lane, SmemQ8_1* dst) {
    const float amax = warp_max(fabsf(v));
    const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
    const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
    const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
    const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
    if (lane == 0 || lane == 16) {
        *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
    }
    if (lane == 0) dst->d = d;
}

__device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

__device__ __forceinline__ bool is_token_id(int32_t id) {
    return id >= 0 && id != 0x7fffffff;
}

__device__ __forceinline__ float4 load_fp16x4_f32(const uint16_t* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

struct RopeFreq {
    double inv[kHeadDim / 2];
};

inline RopeFreq make_rope_freq(float rope_base) {
    thread_local float s_last_base = -1.0f;
    thread_local RopeFreq s_cached{};
    if (s_last_base != rope_base) {
        for (int i = 0; i < kHeadDim / 2; ++i) {
            s_cached.inv[i] = std::pow((double)rope_base, -2.0 * (double)i / (double)kHeadDim);
        }
        s_last_base = rope_base;
    }
    return s_cached;
}

// Single compiled copy of Top-16 + Bilinear Select kernels (defined in qwen4_dflash2.cu,
// reused by dflash2.cu so SASS is never duplicated in `.nv_fatbin`).
int32_t launch_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
);

int32_t launch_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
);

} // namespace barbatos_df2
