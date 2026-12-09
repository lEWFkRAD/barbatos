#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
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

// FP4 E2M1 nibble [0..15] -> exact float32 / half value.
constant float kFp4E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant half kFp4E2M1Half[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

// FP8 E4M3 (unsigned / signed) -> exact float32 value (branchless bit-pack, no ldexp).
inline float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = uint32_t(b & 0x80u) << 24;
    uint32_t u = uint32_t(b & 0x7Fu);
    if (u == 0x7Fu) return NAN;
    uint32_t exp = u >> 3;
    uint32_t mant = u & 0x07u;
    if (exp == 0u) {
        float mag = float(mant) * 0.001953125f; // 2^-9
        return (b & 0x80u) ? -mag : mag;
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

inline float ue4m3_to_f32(uint8_t b) {
    uint32_t u = uint32_t(b) & 0x7Fu;
    if (u == 0x7Fu) return 0.0f;
    uint32_t exp = u >> 3;
    uint32_t mant = u & 0x07u;
    if (exp == 0u) return float(mant) * 0.001953125f; // 2^-9
    return as_type<float>(((exp + 120u) << 23) | (mant << 20));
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

struct SmemQ8_1 {
    int8_t qs[32];
    float d;
    float _pad[3];
};

// Helper: dot product of 4 signed bytes packed as char4
inline int32_t dp4a_char4(char4 a, char4 b) {
    return int32_t(a.x) * int32_t(b.x)
         + int32_t(a.y) * int32_t(b.y)
         + int32_t(a.z) * int32_t(b.z)
         + int32_t(a.w) * int32_t(b.w);
}

// Helper: SIMDGroup dot product for one Q8_0 SoA weight row vs one Q8_1 activation row.
inline float simd_dot_q8_0_soa(
    device const int8_t* w_qs_row,
    device const uint16_t* w_ds_row,
    device const SmemQ8_1* xq,
    int32_t n_blocks,
    uint lane
) {
    uint sub_blk = lane >> 1; // 0..15
    uint half_b = lane & 1u;  // 0 (0..15) or 1 (16..31)
    device const char4* wq4 = reinterpret_cast<device const char4*>(w_qs_row);
    float acc = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            ulong base4 = ulong(b) * 8ul + ulong(half_b) * 4ul;
            device const char4* xq4 = reinterpret_cast<device const char4*>(xq[b].qs) + ulong(half_b) * 4ul;
            int32_t dot = dp4a_char4(wq4[base4 + 0], xq4[0])
                        + dp4a_char4(wq4[base4 + 1], xq4[1])
                        + dp4a_char4(wq4[base4 + 2], xq4[2])
                        + dp4a_char4(wq4[base4 + 3], xq4[3]);
            float dw = f16_to_f32(w_ds_row[b]);
            acc = fma(dw * xq[b].d, float(dot), acc);
        }
    }
    return simd_sum(acc);
}

// Helper: SIMDGroup dot product for one Q8_0 SoA weight row vs float32 activation row.
inline float simd_dot_q8_0_soa_f32(
    device const int8_t* w_qs_row,
    device const uint16_t* w_ds_row,
    device const float* x_row,
    int32_t n_blocks,
    uint lane
) {
    uint sub_blk = lane >> 1;
    uint half_b = lane & 1u;
    device const char4* wq4 = reinterpret_cast<device const char4*>(w_qs_row);
    float acc = 0.0f;
    for (int32_t b0 = 0; b0 < n_blocks; b0 += 16) {
        int32_t b = b0 + int32_t(sub_blk);
        if (b < n_blocks) {
            float dw = f16_to_f32(w_ds_row[b]);
            ulong base4 = ulong(b) * 8ul + ulong(half_b) * 4ul;
            int32_t xbase = (b << 5) + int32_t(half_b << 4);
            float sub = 0.0f;
            for (int k = 0; k < 4; ++k) {
                char4 w4 = wq4[base4 + k];
                int32_t xi = xbase + (k << 2);
                sub = fma(float(w4.x), x_row[xi + 0], sub);
                sub = fma(float(w4.y), x_row[xi + 1], sub);
                sub = fma(float(w4.z), x_row[xi + 2], sub);
                sub = fma(float(w4.w), x_row[xi + 3], sub);
            }
            acc = fma(dw, sub, acc);
        }
    }
    return simd_sum(acc);
}
