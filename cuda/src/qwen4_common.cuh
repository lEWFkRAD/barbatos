#pragma once

// Shared device primitives for the Qwen4 / MoE / GEMV / device CUDA units.
//
// Every helper here is header-inline and preserves the exact arithmetic of the
// per-unit copies it replaced (e.g. XOR-butterfly reductions, IEEE `fmaxf`,
// hardware E4M3 conversion). Units compiled WITHOUT `--use_fast_math` keep
// their strict IEEE FP32 semantics because no approximation is introduced.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace barbatos_cuda {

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

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    __nv_fp8_e4m3 v(x);
    return *reinterpret_cast<const uint8_t*>(&v);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = b;
    return (float)v;
}

}  // namespace barbatos_cuda
