#ifndef BARBATOS_MXF4_COMMON_CUH
#define BARBATOS_MXF4_COMMON_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Shared Blackwell sm_120a OMMA.SF.16864 (`mxf4nvf4`) block-scaled FP4 primitives
// and SM < 12.0 compile-clean software fallbacks used by both `moe_mxf4.cu`
// and `qwen4_nvfp4_dense.cu`.

__device__ __forceinline__ float mxf4_e4m3_byte_to_f32(uint32_t b) {
    const uint32_t exp = (b >> 3) & 15u;
    const uint32_t mant = b & 7u;
    if (exp == 0u) {
        return (float)mant * (1.0f / 512.0f); // subnormal: mant * 2^-9
    }
    if (exp == 15u && mant == 7u) {
        return 448.0f; // satfinite positive max
    }
    return (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, (int)exp - 7);
}

__device__ __forceinline__ float mxf4_e2m1_nib_to_f32(uint32_t nib) {
    static constexpr float kMag[8] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
    };
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
// Software E2M1 encoder for the non-Blackwell fallback (round-to-nearest-even, satfinite).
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
    int e = (exp - 1) + 7;              // unbiased exponent + bias 7
    const float m = (frac * 2.0f - 1.0f) * 8.0f;
    if (e <= 0) {
        const float sm = x * 512.0f;
        return (uint32_t)fminf(fmaxf(sm + 0.5f, 0.0f), 7.0f);
    }
    uint32_t mant = (uint32_t)(m + 0.5f);
    if (mant >= 8u) {
        mant = 0u;
        e += 1;
    }
    if (e >= 15) {
        return 0x7Eu;
    }
    return ((uint32_t)e << 3) | mant;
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
    return (uint16_t)((l & 0xFu) | ((h & 0xFu) << 4));
#endif
}

__device__ __forceinline__ uint32_t mxf4_cvt_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(out)
        : "f"(lo), "f"(hi));
    return (uint32_t)out;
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

#endif // BARBATOS_MXF4_COMMON_CUH
