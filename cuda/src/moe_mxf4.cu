// Native Blackwell (SM 12.0a) OMMA.SF.16864 (mxf4nvf4) NVFP4 MoE prefill kernels.
//
// OPT-IN via BARBATOS_QWEN4_PREFILL_FP4=1 (default OFF). When enabled, large-batch NVFP4
// MoE prefill (rows > 64) quantizes activations into Barbatos's EXACT 36-byte split-half
// NVFP4 block layout and streams the NVFP4 expert weights directly into the hardware
// `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
// instruction (zero weight bit-shuffling, 4x tensor-core throughput vs m16n8k16 f16).
//
// Data layout compatibility (cuda/src/moe_overlay.cu:62-77):
//   36-byte block = [4x ue4m3 scales (bytes 0..3)] + [4 sub-blocks of 8 bytes (bytes 4..35)].
//   Sub-block s (16 elements) byte i holds elem i in the low nibble and elem i+8 in the high nibble.
//   Because dot products inside each 16-element sub-block are permutation-invariant, activations are
//   quantized into the identical split-half layout, eliminating all weight shuffle work.
//
// Activation dynamic range: every activation row r gets an FP32 global row scale
//   row_scale[r] = max_abs(row) / (6.0 * 448.0),
// and each 16-element sub-block gets a ue4m3 local scale <= 448 (saturating cvt.rn.satfinite),
// so the epilogue multiplies the raw MMA accumulator by row_scale * expert_tail_scale.

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"
#include "barbatos_ptx_compat.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

// Must stay layout-identical to MoeExpertBuckets in moe_overlay.cu (126,992 bytes <= 128 KiB slot).
struct __align__(16) MoeExpertBucketsM {
    int32_t n_tiles;
    int32_t _pad[3];
    int32_t tile_exp[1024];
    int32_t tile_off[1024];
    int32_t tile_cnt[1024];
    int32_t sorted_pairs[28672];
};

__device__ __forceinline__ float mxf4_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float mxf4_fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float mxf4_swiglu_softcap(
    float g_val, float u_val, float gate_softcap, float up_softcap
) {
    const float g_act = (gate_softcap > 0.0f)
        ? (gate_softcap * mxf4_fast_tanh(g_val / gate_softcap) * mxf4_sigmoid(g_val))
        : (g_val * mxf4_sigmoid(g_val));
    const float u_act = (up_softcap > 0.0f)
        ? (up_softcap * mxf4_fast_tanh(u_val / up_softcap))
        : u_val;
    return g_act * u_act;
}

// ---- Exact scalar helpers (also used by the SM < 12 fallback path) ----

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
    float m = (frac * 2.0f - 1.0f) * 8.0f;
    if (e <= 0) {
        // Subnormal: value = mant * 2^-9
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
__device__ __forceinline__ void mxf4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void mxf4_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// ---- Expert bucketing (identical semantics/ABI to moe_bucket_experts_kernel) ----
__global__ void __launch_bounds__(256) mxf4_bucket_experts_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t total_pairs,
    int32_t m_tile,
    MoeExpertBucketsM* __restrict__ bkt
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wcnt[8];
    __shared__ int32_t s_wtile[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    barbatos_pdl_wait();
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int c_e = s_cnt[tid];
    const int nt_e = (c_e > 0) ? ((c_e + m_tile - 1) / m_tile) : 0;
    int c_inc = c_e;
    int t_inc = nt_e;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int cv = __shfl_up_sync(0xffffffffu, c_inc, off);
        const int tv = __shfl_up_sync(0xffffffffu, t_inc, off);
        if (lane >= off) {
            c_inc += cv;
            t_inc += tv;
        }
    }
    if (lane == 31) {
        s_wcnt[warp] = c_inc;
        s_wtile[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? s_wcnt[lane] : 0;
        int wt = (lane < 8) ? s_wtile[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int wcv = __shfl_up_sync(0xffffffffu, wc, off);
            const int wtv = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off && lane < 8) {
                wc += wcv;
                wt += wtv;
            }
        }
        if (lane < 8) {
            const int orig_c = s_wcnt[lane];
            const int orig_t = s_wtile[lane];
            s_wcnt[lane] = wc - orig_c;
            s_wtile[lane] = wt - orig_t;
            if (lane == 7) {
                bkt->n_tiles = (wt < 1024) ? wt : 1024;
            }
        }
    }
    __syncthreads();

    const int pair_off0 = s_wcnt[warp] + (c_inc - c_e);
    const int tile_off0 = s_wtile[warp] + (t_inc - nt_e);
    s_cur[tid] = pair_off0;

    if (c_e > 0 && tile_off0 < 1024) {
        int rem = c_e;
        int cur = pair_off0;
        int nt = tile_off0;
        while (rem > 0 && nt < 1024) {
            const int take = rem < m_tile ? rem : m_tile;
            bkt->tile_exp[nt] = tid;
            bkt->tile_off[nt] = cur;
            bkt->tile_cnt[nt] = take;
            cur += take;
            rem -= take;
            ++nt;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            bkt->sorted_pairs[dst] = i;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ---- Split-half NVFP4 activation quantizer: [rows, dim] F32 -> [rows, dim/64] 36B blocks + row_scale ----
// Each 36B block stores 4 ue4m3 per-16 scales (bytes 0..3) followed by 4 sub-blocks of 8 bytes.
// Inside sub-block s, byte i holds elem i in the low nibble and elem i+8 in the high nibble
// (identical to Barbatos's NVFP4 weight layout, so zero weight bit-shuffling is needed).
__global__ void __launch_bounds__(256) moe_quant_split_nvfp4_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_blocks,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t dim
) {
    barbatos_pdl_wait();
    const int r = blockIdx.x;
    if (r >= rows) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[8];
    const float* __restrict__ row = src + (size_t)r * dim;

    float local_max = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        local_max = fmaxf(local_max, fabsf(row[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_wmax[0] = v;
    }
    __syncthreads();

    const float row_max = s_wmax[0];
    const float row_scale = (row_max > 1e-30f) ? (row_max / (6.0f * 448.0f)) : 1.0f;
    if (tid == 0) dst_scale[r] = row_scale;

    const int n_blocks = dim >> 6;
    const int n_sub = dim >> 4;
    for (int sb = tid; sb < n_sub; sb += 256) {
        const int blk = sb >> 2;
        const int s = sb & 3;
        const float* __restrict__ p = row + (size_t)blk * 64 + s * 16;

        float v[16];
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = p[i];
            smax = fmaxf(smax, fabsf(v[i]));
        }

        uint8_t sbyte = 0;
        uint64_t packed = 0;
        if (smax > 0.0f) {
            float s_raw = smax / (row_scale * 6.0f);
            if (s_raw > 448.0f) s_raw = 448.0f;
            sbyte = (uint8_t)(mxf4_cvt_e4m3x2(s_raw, 0.0f) & 0xFFu);
            // Re-decode the rounded e4m3 scale so values are quantized against the exact stored scale.
            const float s_dec = mxf4_e4m3_byte_to_f32(sbyte);
            if (s_dec > 0.0f) {
                const float inv = 1.0f / (row_scale * s_dec);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint16_t pair = mxf4_cvt_e2m1x2(v[b] * inv, v[b + 8] * inv);
                    packed |= ((uint64_t)(pair & 0xFFu)) << (b * 8);
                }
            } else {
                sbyte = 0;
                packed = 0;
            }
        }

        uint8_t* ob = dst_blocks + ((size_t)r * n_blocks + blk) * 36;
        ob[s] = sbyte;
        *reinterpret_cast<uint32_t*>(ob + 4 + s * 8) = (uint32_t)(packed & 0xFFFFFFFFu);
        *reinterpret_cast<uint32_t*>(ob + 8 + s * 8) = (uint32_t)(packed >> 32);
    }
    barbatos_pdl_launch_dependents();
}

// ---- Stage 1: gate+up NVFP4 OMMA.SF.16864 + softcapped SwiGLU -> FP32 h[total_pairs, n_ff] ----
template <int M_TILE>
__global__ void __launch_bounds__(256) moe_gate_up_swiglu_mxf4_kernel(
    const uint8_t* __restrict__ x_nvfp4,
    const float* __restrict__ x_scale,
    const MoeExpertBucketsM* __restrict__ bkt,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_f32_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    constexpr int N_MT = M_TILE >> 4;
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4;
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[M_TILE];
    __shared__ int32_t s_rows[M_TILE];
    __shared__ float s_xscale[M_TILE];
    __shared__ __align__(16) uint32_t s_a[2][M_TILE * 9];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;

    if (tid < M_TILE) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        const int row = p / k;
        s_pairs[tid] = p;
        s_rows[tid] = row;
        s_xscale[tid] = x_scale[row];
    }
    __syncthreads();

    const int j_base = blockIdx.x * 64 + warp * 8;
    const int j_w = j_base + group;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_embd >> 6;
    const size_t row_bytes = (size_t)n_blocks * 36;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const size_t d_row_bytes = (size_t)(n_ff >> 6) * 36;
    const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const float tg = tail[0];
    const float tu = tail[1];
    const uint8_t* gate_row = blob + (size_t)j_w * row_bytes;
    const uint8_t* up_row = blob + gu_bytes + (size_t)j_w * row_bytes;

    // Prologue: async load K-block 0 into stage 0 + prefetch weight fragments for block 0.
    {
        const int total_words = m_lim * 9;
        for (int idx = tid; idx < total_words; idx += 256) {
            const int m = idx / 9;
            const int w = idx - m * 9;
            const int row = s_rows[m];
            const uint8_t* src = x_nvfp4 + (((size_t)row * n_blocks) * 36) + w * 4;
            mxf4_cp_async_ca_4(&s_a[0][idx], src);
        }
    }
    mxf4_cp_async_commit();

    uint32_t g0 = 0, g1 = 0, gs = 0;
    uint32_t u0 = 0, u1 = 0, us = 0;
    {
        const uint8_t* gblk = gate_row;
        const uint8_t* ublk = up_row;
        g0 = __ldg(reinterpret_cast<const uint32_t*>(gblk + 4 + t4 * 4));
        g1 = __ldg(reinterpret_cast<const uint32_t*>(gblk + 20 + t4 * 4));
        gs = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(gblk)) : 0u;
        u0 = __ldg(reinterpret_cast<const uint32_t*>(ublk + 4 + t4 * 4));
        u1 = __ldg(reinterpret_cast<const uint32_t*>(ublk + 20 + t4 * 4));
        us = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(ublk)) : 0u;
    }
    mxf4_cp_async_wait_0();
    __syncthreads();

    float cg[N_MT][4], cu[N_MT][4];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        cg[mt][0] = cg[mt][1] = cg[mt][2] = cg[mt][3] = 0.0f;
        cu[mt][0] = cu[mt][1] = cu[mt][2] = cu[mt][3] = 0.0f;
    }

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        uint32_t ng0 = 0, ng1 = 0, ngs = 0, nu0 = 0, nu1 = 0, nus = 0;
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
            const int total_words = m_lim * 9;
            for (int idx = tid; idx < total_words; idx += 256) {
                const int m = idx / 9;
                const int w = idx - m * 9;
                const int row = s_rows[m];
                const uint8_t* src = x_nvfp4 + (((size_t)row * n_blocks + bn) * 36) + w * 4;
                mxf4_cp_async_ca_4(&s_a[nxt][idx], src);
            }
            mxf4_cp_async_commit();
            const uint8_t* gblk = gate_row + (size_t)bn * 36;
            const uint8_t* ublk = up_row + (size_t)bn * 36;
            ng0 = __ldg(reinterpret_cast<const uint32_t*>(gblk + 4 + t4 * 4));
            ng1 = __ldg(reinterpret_cast<const uint32_t*>(gblk + 20 + t4 * 4));
            ngs = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(gblk)) : 0u;
            nu0 = __ldg(reinterpret_cast<const uint32_t*>(ublk + 4 + t4 * 4));
            nu1 = __ldg(reinterpret_cast<const uint32_t*>(ublk + 20 + t4 * 4));
            nus = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(ublk)) : 0u;
        }

#pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) {
            if (mt < n_mt) {
                const int mg = mt * 16 + group;
                const int mg8 = mg + 8;
                const uint32_t* sa_row0 = &s_a[cur][mg * 9];
                const uint32_t* sa_row8 = &s_a[cur][mg8 * 9];
                const uint32_t a0 = sa_row0[1 + t4];
                const uint32_t a1 = sa_row8[1 + t4];
                const uint32_t a2 = sa_row0[5 + t4];
                const uint32_t a3 = sa_row8[5 + t4];
                const uint32_t sa = (t4 == 0) ? sa_row0[0] : ((t4 == 1) ? sa_row8[0] : 0u);
                mxf4_mma(cg[mt][0], cg[mt][1], cg[mt][2], cg[mt][3],
                         a0, a1, a2, a3, g0, g1, sa, gs);
                mxf4_mma(cu[mt][0], cu[mt][1], cu[mt][2], cu[mt][3],
                         a0, a1, a2, a3, u0, u1, sa, us);
            }
        }

        if (b + 1 < n_blocks) {
            mxf4_cp_async_wait_0();
            __syncthreads();
            g0 = ng0; g1 = ng1; gs = ngs;
            u0 = nu0; u1 = nu1; us = nus;
        }
    }

    const int n0 = j_base + t4 * 2;
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        if (mt < n_mt) {
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                const int p = s_pairs[m0];
                const float xs = s_xscale[m0];
                const float y0 = mxf4_swiglu_softcap(cg[mt][0] * (xs * tg), cu[mt][0] * (xs * tu), gate_softcap, up_softcap);
                const float y1 = mxf4_swiglu_softcap(cg[mt][1] * (xs * tg), cu[mt][1] * (xs * tu), gate_softcap, up_softcap);
                *reinterpret_cast<float2*>(h_f32_out + (size_t)p * n_ff + n0) = make_float2(y0, y1);
            }
            if (m0 + 8 < chunk) {
                const int p8 = s_pairs[m0 + 8];
                const float xs = s_xscale[m0 + 8];
                const float y2 = mxf4_swiglu_softcap(cg[mt][2] * (xs * tg), cu[mt][2] * (xs * tu), gate_softcap, up_softcap);
                const float y3 = mxf4_swiglu_softcap(cg[mt][3] * (xs * tg), cu[mt][3] * (xs * tu), gate_softcap, up_softcap);
                *reinterpret_cast<float2*>(h_f32_out + (size_t)p8 * n_ff + n0) = make_float2(y2, y3);
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ---- Stage 2: down projection NVFP4 OMMA.SF.16864 + weighted atomic accumulation ----
template <int M_TILE>
__global__ void __launch_bounds__(256) moe_down_sum_mxf4_kernel(
    const uint8_t* __restrict__ h_nvfp4,
    const float* __restrict__ h_scale,
    const MoeExpertBucketsM* __restrict__ bkt,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    constexpr int N_MT = M_TILE >> 4;
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4;
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[M_TILE];
    __shared__ int32_t s_rows[M_TILE];
    __shared__ float s_ew[M_TILE];
    __shared__ float s_hscale[M_TILE];
    __shared__ __align__(16) uint32_t s_a[2][M_TILE * 9];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;

    const int c_base0 = blockIdx.x * 128 + warp * 16;
    const int c_w0 = min(c_base0 + group, n_embd - 1);
    const int c_w1 = min(c_base0 + 8 + group, n_embd - 1);

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_ff >> 6;
    const size_t gu_row_bytes = (size_t)(n_embd >> 6) * 36;
    const size_t d_row_bytes = (size_t)n_blocks * 36;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
    const float td = *reinterpret_cast<const float*>(blob + tail_off + 8);
    const uint8_t* d_row0 = blob + down_off + (size_t)c_w0 * d_row_bytes;
    const uint8_t* d_row1 = blob + down_off + (size_t)c_w1 * d_row_bytes;

    if (tid < M_TILE) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_ew[tid] = (tid < chunk) ? (expert_weights[p] * td) : 0.0f;
        s_hscale[tid] = h_scale[p];
    }
    __syncthreads();

    // Prologue: async load K-block 0 of h_nvfp4 + prefetch down weight fragments for block 0.
    {
        const int total_words = m_lim * 9;
        for (int idx = tid; idx < total_words; idx += 256) {
            const int m = idx / 9;
            const int w = idx - m * 9;
            const int p = s_pairs[m];
            const uint8_t* src = h_nvfp4 + (((size_t)p * n_blocks) * 36) + w * 4;
            mxf4_cp_async_ca_4(&s_a[0][idx], src);
        }
    }
    mxf4_cp_async_commit();

    uint32_t b00 = 0, b01 = 0, sb0 = 0;
    uint32_t b10 = 0, b11 = 0, sb1 = 0;
    {
        b00 = __ldg(reinterpret_cast<const uint32_t*>(d_row0 + 4 + t4 * 4));
        b01 = __ldg(reinterpret_cast<const uint32_t*>(d_row0 + 20 + t4 * 4));
        sb0 = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(d_row0)) : 0u;
        b10 = __ldg(reinterpret_cast<const uint32_t*>(d_row1 + 4 + t4 * 4));
        b11 = __ldg(reinterpret_cast<const uint32_t*>(d_row1 + 20 + t4 * 4));
        sb1 = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(d_row1)) : 0u;
    }
    mxf4_cp_async_wait_0();
    __syncthreads();

    float c0[N_MT][4], c1[N_MT][4];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0.0f;
        c1[mt][0] = c1[mt][1] = c1[mt][2] = c1[mt][3] = 0.0f;
    }

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        uint32_t nb00 = 0, nb01 = 0, nsb0 = 0, nb10 = 0, nb11 = 0, nsb1 = 0;
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
            const int total_words = m_lim * 9;
            for (int idx = tid; idx < total_words; idx += 256) {
                const int m = idx / 9;
                const int w = idx - m * 9;
                const int p = s_pairs[m];
                const uint8_t* src = h_nvfp4 + (((size_t)p * n_blocks + bn) * 36) + w * 4;
                mxf4_cp_async_ca_4(&s_a[nxt][idx], src);
            }
            mxf4_cp_async_commit();
            const uint8_t* dblk0 = d_row0 + (size_t)bn * 36;
            const uint8_t* dblk1 = d_row1 + (size_t)bn * 36;
            nb00 = __ldg(reinterpret_cast<const uint32_t*>(dblk0 + 4 + t4 * 4));
            nb01 = __ldg(reinterpret_cast<const uint32_t*>(dblk0 + 20 + t4 * 4));
            nsb0 = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(dblk0)) : 0u;
            nb10 = __ldg(reinterpret_cast<const uint32_t*>(dblk1 + 4 + t4 * 4));
            nb11 = __ldg(reinterpret_cast<const uint32_t*>(dblk1 + 20 + t4 * 4));
            nsb1 = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(dblk1)) : 0u;
        }

#pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) {
            if (mt < n_mt) {
                const int mg = mt * 16 + group;
                const int mg8 = mg + 8;
                const uint32_t* sa_row0 = &s_a[cur][mg * 9];
                const uint32_t* sa_row8 = &s_a[cur][mg8 * 9];
                const uint32_t a0 = sa_row0[1 + t4];
                const uint32_t a1 = sa_row8[1 + t4];
                const uint32_t a2 = sa_row0[5 + t4];
                const uint32_t a3 = sa_row8[5 + t4];
                const uint32_t sa = (t4 == 0) ? sa_row0[0] : ((t4 == 1) ? sa_row8[0] : 0u);
                mxf4_mma(c0[mt][0], c0[mt][1], c0[mt][2], c0[mt][3],
                         a0, a1, a2, a3, b00, b01, sa, sb0);
                mxf4_mma(c1[mt][0], c1[mt][1], c1[mt][2], c1[mt][3],
                         a0, a1, a2, a3, b10, b11, sa, sb1);
            }
        }

        if (b + 1 < n_blocks) {
            mxf4_cp_async_wait_0();
            __syncthreads();
            b00 = nb00; b01 = nb01; sb0 = nsb0;
            b10 = nb10; b11 = nb11; sb1 = nsb1;
        }
    }

    const int n0 = c_base0 + t4 * 2;
    const int n1 = c_base0 + 8 + t4 * 2;
    const bool v0 = (n0 + 1 < n_embd);
    const bool v1 = (n1 + 1 < n_embd);
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        if (mt < n_mt) {
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                const float sc = s_ew[m0] * s_hscale[m0];
                float* row_out = out_f32 + (size_t)s_rows[m0] * n_embd;
                if (v0) barbatos_ptx::atomic_add_f32x2(row_out + n0, sc * c0[mt][0], sc * c0[mt][1]);
                if (v1) barbatos_ptx::atomic_add_f32x2(row_out + n1, sc * c1[mt][0], sc * c1[mt][1]);
            }
            if (m0 + 8 < chunk) {
                const float sc = s_ew[m0 + 8] * s_hscale[m0 + 8];
                float* row_out = out_f32 + (size_t)s_rows[m0 + 8] * n_embd;
                if (v0) barbatos_ptx::atomic_add_f32x2(row_out + n0, sc * c0[mt][2], sc * c0[mt][3]);
                if (v1) barbatos_ptx::atomic_add_f32x2(row_out + n1, sc * c1[mt][2], sc * c1[mt][3]);
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ---- Direct single-tile test kernel (used by verify_moe_mxf4 delta/identity test) ----
__global__ void __launch_bounds__(32) mxf4_matmul_test_kernel(
    const uint8_t* __restrict__ a_nvfp4,
    const float* __restrict__ a_scale,
    const uint8_t* __restrict__ b_nvfp4,
    const float* __restrict__ b_row_tail,
    float* __restrict__ out,
    int32_t rows,
    int32_t n_out,
    int32_t k_dim
) {
    barbatos_pdl_wait();
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int n_base = blockIdx.x * 8;
    const int m_base = blockIdx.y * 16;
    const int j = n_base + group;
    const int n_blocks = k_dim >> 6;

    const int j_c = min(j, n_out - 1);
    const int r0_c = min(m_base + group, rows - 1);
    const int r1_c = min(m_base + group + 8, rows - 1);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* abl0 = a_nvfp4 + ((size_t)r0_c * n_blocks + b) * 36;
        const uint8_t* abl1 = a_nvfp4 + ((size_t)r1_c * n_blocks + b) * 36;
        const uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(abl0 + 4 + t4 * 4));
        const uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(abl1 + 4 + t4 * 4));
        const uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(abl0 + 20 + t4 * 4));
        const uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(abl1 + 20 + t4 * 4));
        const uint32_t sa = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(abl0))
                          : ((t4 == 1) ? __ldg(reinterpret_cast<const uint32_t*>(abl1)) : 0u);
        const uint8_t* bbl = b_nvfp4 + ((size_t)j_c * n_blocks + b) * 36;
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(bbl + 4 + t4 * 4));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(bbl + 20 + t4 * 4));
        const uint32_t sb = (t4 == 0) ? __ldg(reinterpret_cast<const uint32_t*>(bbl)) : 0u;
        mxf4_mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb);
    }

    if (j < n_out) {
        const float tail = b_row_tail ? b_row_tail[j] : 1.0f;
        const int c0 = n_base + t4 * 2;
        if (m_base + group < rows) {
            const float sc = a_scale[r0_c] * tail;
            out[(size_t)(m_base + group) * n_out + c0] = d0 * sc;
            out[(size_t)(m_base + group) * n_out + c0 + 1] = d1 * sc;
        }
        if (m_base + group + 8 < rows) {
            const float sc = a_scale[r1_c] * tail;
            out[(size_t)(m_base + group + 8) * n_out + c0] = d2 * sc;
            out[(size_t)(m_base + group + 8) * n_out + c0 + 1] = d3 * sc;
        }
    }
    barbatos_pdl_launch_dependents();
}

__host__ __forceinline__ size_t mxf4_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace

extern "C" {

int32_t barbatos_moe_prefill_fp4_enabled(void) {
    static const int32_t enabled = []() -> int32_t {
        const char* v = std::getenv("BARBATOS_QWEN4_PREFILL_FP4");
        if (!v || v[0] == '\0') return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0) ? 1 : 0;
    }();
    return enabled;
}

// Opt-in batched-decode OMMA.SF.16864 access: lowers the native mxf4nvf4 MoE
// threshold from rows > 64 to rows >= 32 (m_tile = 32 for <= 4096 expert pairs).
int32_t barbatos_moe_prefill_fp4_decode_enabled(void) {
    static const int32_t enabled = []() -> int32_t {
        const char* v = std::getenv("BARBATOS_QWEN4_MOE_FP4_DECODE");
        if (!v || v[0] == '\0') return 0;
        return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0) ? 1 : 0;
    }();
    return enabled;
}

// Standalone prefill entry point: native Blackwell OMMA.SF.16864 NVFP4 MoE.
// scratch must provide 36 MiB; scratch_h_f32 must hold [rows * k * n_ff] floats (moe_scratch_gu).
int32_t barbatos_moe_prefill_mxf4_f32(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_h_f32,
    float* out_f32,
    void* scratch_aux,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (n_embd <= 0 || n_ff <= 0 || k <= 0) return (int32_t)cudaErrorInvalidValue;
    if ((n_embd & 63) != 0 || (n_ff & 63) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!x_f32 || !expert_ids || !expert_weights || !expert_ptrs
        || !scratch_h_f32 || !out_f32 || !scratch_aux) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int64_t total_pairs64 = (int64_t)rows * k;
    if (total_pairs64 <= 0 || total_pairs64 > 28672) return (int32_t)cudaErrorInvalidValue;
    const int32_t total_pairs = (int32_t)total_pairs64;

    const int32_t n_blocks_x = n_embd >> 6;
    const int32_t n_blocks_h = n_ff >> 6;
    const size_t x_blocks_bytes = (size_t)rows * n_blocks_x * 36;
    const size_t x_scale_bytes = (size_t)rows * sizeof(float);
    const size_t h_blocks_bytes = (size_t)total_pairs * n_blocks_h * 36;
    const size_t h_scale_bytes = (size_t)total_pairs * sizeof(float);

    const size_t off_bkt = 0;
    const size_t off_x_blocks = mxf4_align_up(off_bkt + 131072, 256);
    const size_t off_x_scale = mxf4_align_up(off_x_blocks + x_blocks_bytes, 256);
    const size_t off_h_blocks = mxf4_align_up(off_x_scale + x_scale_bytes, 256);
    const size_t off_h_scale = mxf4_align_up(off_h_blocks + h_blocks_bytes, 256);
    const size_t needed = mxf4_align_up(off_h_scale + h_scale_bytes, 256);
    if (needed > scratch_bytes) return (int32_t)cudaErrorInvalidValue;

    uint8_t* aux = static_cast<uint8_t*>(scratch_aux);
    auto* bkt = reinterpret_cast<MoeExpertBucketsM*>(aux + off_bkt);
    auto* x_nvfp4 = reinterpret_cast<uint8_t*>(aux + off_x_blocks);
    auto* x_scale = reinterpret_cast<float*>(aux + off_x_scale);
    auto* h_nvfp4 = reinterpret_cast<uint8_t*>(aux + off_h_blocks);
    auto* h_scale = reinterpret_cast<float*>(aux + off_h_scale);

    const int32_t m_tile = (total_pairs <= 4096) ? 32 : ((total_pairs <= 8192) ? 64 : 128);

    cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
    if (err != cudaSuccess) return (int32_t)err;

    err = barbatos_launch_pdl(mxf4_bucket_experts_kernel, dim3(1), dim3(256), 0, stream,
        expert_ids, total_pairs, m_tile, bkt);
    if (err != cudaSuccess) return (int32_t)err;

    err = barbatos_launch_pdl(moe_quant_split_nvfp4_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        x_f32, x_nvfp4, x_scale, rows, n_embd);
    if (err != cudaSuccess) return (int32_t)err;

    const int32_t raw_tiles = 256 + (total_pairs + m_tile - 1) / m_tile;
    const int32_t max_tiles = raw_tiles < 1024 ? raw_tiles : 1024;
    const dim3 g1(n_ff / 64, max_tiles);
    const dim3 g2((n_embd + 127) / 128, max_tiles);

    if (m_tile == 32) {
        err = barbatos_launch_pdl(moe_gate_up_swiglu_mxf4_kernel<32>, g1, dim3(256), 0, stream,
            x_nvfp4, x_scale, bkt, expert_ptrs, scratch_h_f32, n_embd, n_ff, k, gate_softcap, up_softcap);
    } else if (m_tile == 64) {
        err = barbatos_launch_pdl(moe_gate_up_swiglu_mxf4_kernel<64>, g1, dim3(256), 0, stream,
            x_nvfp4, x_scale, bkt, expert_ptrs, scratch_h_f32, n_embd, n_ff, k, gate_softcap, up_softcap);
    } else {
        err = barbatos_launch_pdl(moe_gate_up_swiglu_mxf4_kernel<128>, g1, dim3(256), 0, stream,
            x_nvfp4, x_scale, bkt, expert_ptrs, scratch_h_f32, n_embd, n_ff, k, gate_softcap, up_softcap);
    }
    if (err != cudaSuccess) return (int32_t)err;

    err = barbatos_launch_pdl(moe_quant_split_nvfp4_kernel, dim3((uint32_t)total_pairs), dim3(256), 0, stream,
        scratch_h_f32, h_nvfp4, h_scale, total_pairs, n_ff);
    if (err != cudaSuccess) return (int32_t)err;

    if (m_tile == 32) {
        return (int32_t)barbatos_launch_pdl(moe_down_sum_mxf4_kernel<32>, g2, dim3(256), 0, stream,
            h_nvfp4, h_scale, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
    } else if (m_tile == 64) {
        return (int32_t)barbatos_launch_pdl(moe_down_sum_mxf4_kernel<64>, g2, dim3(256), 0, stream,
            h_nvfp4, h_scale, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
    }
    return (int32_t)barbatos_launch_pdl(moe_down_sum_mxf4_kernel<128>, g2, dim3(256), 0, stream,
        h_nvfp4, h_scale, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
}

// Direct single-tile diagnostic: out[rows, n_out] = quant(A)[rows, k_dim] @ B_nvfp4[n_out, k_dim]^T.
// B is in Barbatos's 36-byte NVFP4 layout (per-16 ue4m3 scales + split-half nibbles);
// b_row_tail[n_out] (optional) multiplies each output column's result.
int32_t barbatos_moe_mxf4_matmul_test_f32(
    const float* a_f32,
    int32_t rows,
    int32_t k_dim,
    const uint8_t* b_nvfp4,
    const float* b_row_tail,
    float* out_f32,
    int32_t n_out,
    void* stream
) {
    if (rows <= 0 || k_dim <= 0 || n_out <= 0 || (k_dim & 63) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!a_f32 || !b_nvfp4 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    const size_t a_blocks_bytes = (size_t)rows * (k_dim >> 6) * 36;
    const size_t a_scale_bytes = (size_t)rows * sizeof(float);
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, a_blocks_bytes + a_scale_bytes) != cudaSuccess) {
        return (int32_t)cudaErrorMemoryAllocation;
    }
    uint8_t* a_nvfp4 = tmp;
    float* a_scale = reinterpret_cast<float*>(tmp + a_blocks_bytes);

    cudaError_t err = barbatos_launch_pdl(moe_quant_split_nvfp4_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        a_f32, a_nvfp4, a_scale, rows, k_dim);
    if (err != cudaSuccess) {
        cudaFree(tmp);
        return (int32_t)err;
    }
    const dim3 grid((n_out + 7) / 8, (rows + 15) / 16);
    err = barbatos_launch_pdl(mxf4_matmul_test_kernel, grid, dim3(32), 0, stream,
        a_nvfp4, a_scale, b_nvfp4, b_row_tail, out_f32, rows, n_out, k_dim);
    cudaError_t free_err = cudaFree(tmp);
    if (err != cudaSuccess) return (int32_t)err;
    return (int32_t)free_err;
}

} // extern "C"
