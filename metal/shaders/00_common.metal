#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// ============================================================================
// Shared Math, Quantization, & Reduction Helpers (strict IEEE FP32)
// ============================================================================

inline float bf16_to_f32(uint16_t h) {
    return as_type<float>(uint32_t(h) << 16);
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = as_type<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
    return uint16_t((u + rounding_bias) >> 16);
}

inline float f16_to_f32(uint16_t h) {
    return float(as_type<half>(h));
}

inline uint16_t f32_to_f16(float f) {
    return as_type<uint16_t>(half(f));
}

// Accurate log1p(x) for |x| < 0.5 down to 2^-64 without catastrophic cancellation.
inline float log1p_exact(float x) {
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

// Exact 64-bit Gumbel(0,1) from uniform 64-bit hash (matches device.cu gumbel_from_u64).
inline float gumbel_from_u64(uint64_t z) {
    int lz = int(clz(z));
    if (lz > 41) lz = 41;
    uint32_t m = uint32_t((z >> (41 - lz)) & 0x7FFFFFu);
    float v = ldexp(float(m) + 0.5f, -(23 + lz));
    float e = (v < 0.5f) ? -log1p_exact(-v) : -log(1.0f - v);
    return -log(e);
}

// FP4 E2M1 nibble [0..15] -> exact float32 value.
constant float kFp4E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// FP8 E4M3 (unsigned / signed) -> exact float32 value.
inline float fp8_e4m3_to_f32(uint8_t b) {
    float sign = (b & 0x80u) ? -1.0f : 1.0f;
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) return NAN;
    if (exp == 0u) return sign * (float(mant) * 0.125f) * 0.015625f; // 2^-6
    return sign * (1.0f + float(mant) * 0.125f) * ldexp(1.0f, int(exp) - 7);
}

inline float ue4m3_to_f32(uint8_t b) {
    uint32_t exp = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) return 0.0f;
    if (exp == 0u) return (float(mant) * 0.125f) * 0.015625f;
    return (1.0f + float(mant) * 0.125f) * ldexp(1.0f, int(exp) - 7);
}

inline uint8_t f32_to_fp8_e4m3(float x) {
    if (isnan(x)) return 0x7Fu;
    uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabs(x);
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax < 0.001953125f) { // < 2^-9 -> subnormal/zero
        uint32_t m = uint32_t(rint(ax * 512.0f));
        if (m == 0u) return sign;
        if (m >= 8u) return sign | 0x08u;
        return sign | uint8_t(m);
    }
    int e = 0;
    float frac = frexp(ax, e); // ax = frac * 2^e, frac in [0.5, 1.0)
    int exp_unbiased = e - 1;
    int exp_biased = exp_unbiased + 7;
    if (exp_biased <= 0) {
        uint32_t m = uint32_t(rint(ax * 512.0f));
        if (m >= 8u) return sign | 0x08u;
        return sign | uint8_t(m);
    }
    float scaled = (frac * 2.0f - 1.0f) * 8.0f;
    uint32_t mant = uint32_t(rint(scaled));
    if (mant >= 8u) {
        mant = 0u;
        exp_biased += 1;
    }
    if (exp_biased >= 15 && mant >= 7u) {
        exp_biased = 15;
        mant = 6u;
    }
    return sign | uint8_t((exp_biased << 3) | (mant & 0x7u));
}

// SIMDGroup argmax reduction (tie-break: lower index wins).
inline void simd_argmax_reduce(thread float& val, thread int32_t& idx) {
    for (ushort m = 16; m > 0; m >>= 1) {
        float ov = simd_shuffle_xor(val, m);
        int32_t oi = simd_shuffle_xor(idx, m);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

inline float simd_sum_f32(float v) {
    return simd_sum(v);
}

inline float simd_max_f32(float v) {
    return simd_max(v);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}
