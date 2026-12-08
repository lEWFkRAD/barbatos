#pragma once

// SM-portable FP8 (E4M3FN), FP4 (E2M1), and vector-atomic PTX compatibility helpers.
//
// - SM 12.0+ (Blackwell): native hardware `cvt.rn.f16x2.e2m1x2` (`__nv_cvt_fp4x2_to_halfraw2`),
//   native `cvt.rn.f16x2.e4m3x2`, and `red.relaxed.gpu.global.add.v2.f32`.
// - SM 8.9..11.x (Ada / Hopper): native `cvt.rn.f16x2.e4m3x2` + exact bit-unpack FP4 E2M1 fallback.
// - SM 8.0..8.6 (Ampere): exact bit-exact software FP8 E4M3FN & FP4 E2M1 decode to IEEE FP16
//   plus scalar `atomicAdd` fallback — zero unsupported PTX instructions under `ptxas`.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#include <cuda_fp4.h>
#endif
#include <cstdint>

namespace barbatos_ptx {

// Bit-exact software OCP FP8 E4M3FN (1s 4e 3m, bias=7, no inf, NaN=0x7F/0xFF) -> IEEE FP16 bits.
__device__ __forceinline__ uint16_t e4m3_to_f16_bits_sw(uint8_t b) {
    const uint16_t sign = (uint16_t)(b & 0x80u) << 8;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return sign;
        }
        // Subnormal E4M3: mant * 2^-9 -> exact normal FP16!
        // mant in 1..7:
        //   1 -> exp=6, mant=0
        //   2..3 -> exp=7, mant=(mant-2)<<9
        //   4..7 -> exp=8, mant=(mant-4)<<8
        if (mant < 2u) {
            return (uint16_t)(sign | (6u << 10));
        } else if (mant < 4u) {
            return (uint16_t)(sign | (7u << 10) | ((mant - 2u) << 9));
        } else {
            return (uint16_t)(sign | (8u << 10) | ((mant - 4u) << 8));
        }
    }
    if (exp == 15u && mant == 7u) {
        return (uint16_t)(sign | 0x7E00u); // Canonical quiet FP16 NaN
    }
    return (uint16_t)(sign | ((exp + 8u) << 10) | (mant << 7));
}

// Bit-exact software OCP FP4 E2M1 nibble (1s 2e 1m, bias=1) -> IEEE FP16 bits.
// Magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
__device__ __forceinline__ uint16_t e2m1_to_f16_bits_sw(uint8_t nib) {
    static constexpr uint16_t kMagLut[8] = {
        0x0000u, // 0.0
        0x3800u, // 0.5
        0x3C00u, // 1.0
        0x3E00u, // 1.5
        0x4000u, // 2.0
        0x4200u, // 3.0
        0x4400u, // 4.0
        0x4600u, // 6.0
    };
    const uint16_t sign = (uint16_t)(nib & 0x08u) << 12;
    return (uint16_t)(sign | kMagLut[nib & 0x07u]);
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
    return *reinterpret_cast<const __half2*>(&out);
#else
    const uint16_t lo = e4m3_to_f16_bits_sw((uint8_t)(raw2 & 0xFFu));
    const uint16_t hi = e4m3_to_f16_bits_sw((uint8_t)(raw2 >> 8));
    const uint32_t out = (uint32_t)lo | ((uint32_t)hi << 16);
    return *reinterpret_cast<const __half2*>(&out);
#endif
}

__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    const uint16_t lo = e2m1_to_f16_bits_sw(byte & 0x0Fu);
    const uint16_t hi = e2m1_to_f16_bits_sw((byte >> 4) & 0x0Fu);
    const uint32_t out = (uint32_t)lo | ((uint32_t)hi << 16);
    return *reinterpret_cast<const __half2*>(&out);
#endif
}

__device__ __forceinline__ void f16x2_from_e2m1x4_sm120(uint32_t w, uint32_t (&b)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = fp4x2_to_half2((uint8_t)(w >> (i * 8)));
        b[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

__device__ __forceinline__ void atomic_add_f32x2(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
        :: "l"(addr), "f"(v0), "f"(v1)
    );
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

} // namespace barbatos_ptx
