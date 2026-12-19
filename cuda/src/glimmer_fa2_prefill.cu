// glimmer_fa2_prefill.cu - Muse Glimmer 1.5 native Blackwell SM 12.0 Tensor Core
// FlashAttention-2 prefill kernel (SWA-2048 BF16 + Global NoPE BF16 / NVFP4 KV).
//
// Kernel design (head_dim = 128, GQA = 16:1, 32 Q heads / 2 KV heads):
//   * CTA = 256 threads = 8 warps. Grid = (ceil(q_len/8), n_head_kv, n_splits).
//   * Warp w owns ONE query token (q_block*8 + w) and ALL 16 Q heads of its KV
//     head group -> the 16 Q heads are exactly the m = 16 rows of a single
//     mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 tile.
//   * KV tiles of Bc = 64 positions are staged in shared memory once per CTA and
//     reused by all 8 warps (8 tokens x 16 heads = 128 MMA rows per K/V byte!).
//     Double-buffered: BF16 via cp.async (16 B), NVFP4 decoded on the fly with the
//     SM 12.0 hardware FP4 -> FP16x2 converter (__nv_cvt_fp4x2_to_halfraw2).
//     NVFP4 values are exact in BF16 (E2M1 x UE4M3 has <= 4 mantissa bits), so
//     the BF16 Tensor Core path is lossless for the quantized KV cache.
//   * Shared layouts (both conflict-free, 4-byte-word broadcast free):
//       K  : bf16 [64][136]      (padded stride 136 bf16 = 272 B)
//       Vp : bf16x2 [32][136]    (kv-pair interleaved: word = {V[2p][d], V[2p+1][d]})
//            so every PV B-fragment is one 32-bit LDS (full 128 B/warp bandwidth).
//   * Q fragments are held in registers (8 k-blocks x 4 regs), O accumulator is
//     64 FP32 registers per lane (16 n-tiles x 4), online FlashAttention-2
//     softmax (m, l, alpha rescale) in strict FP32, P converted to BF16 in
//     registers -> PV mma directly. Fused sigmoid output gate on finalize.
//   * Split-K: each CTA partitions its own KV tile range into up to n_splits
//     contiguous tile ranges; partial (o[128], m, l) records (136 floats) are
//     merged by a dedicated FP32 merge kernel that also applies sigmoid(gate).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include "barbatos_glimmer_fa2.h"
#include "barbatos_pdl.cuh"

namespace glimmer_fa2 {

constexpr int kHeadDim = 128;
constexpr int kGqa = 16;
constexpr int kBc = 64;             // KV positions per shared-memory tile
constexpr int kThreads = 256;       // 8 warps = 8 query tokens per CTA
constexpr int kWarps = 8;
constexpr int kKStride = 136;       // bf16 elems per K row (272 B, 16-B aligned)
constexpr int kVpStride = 136;      // uint32 words per Vp row (544 B, 16-B aligned)
constexpr int kVpRows = kBc / 2;    // 32 kv pairs
constexpr int kKvNvfp4HeadBytes = 72;
constexpr int kPartialFloats = (int) BARBATOS_GLIMMER_FA2_PARTIAL_FLOATS;
constexpr int kPartialOffM = 128;
constexpr int kPartialOffL = 129;
constexpr int kSplitTargetCtas = 188;  // 1 CTA / SM on the 188-SM Blackwell (exact occupancy)
constexpr int kSplitMaxHardCap = 1024;

struct TileBuf {
    uint16_t k[kBc][kKStride];      // 64 x 136 bf16     = 17,408 B
    uint32_t vp[kVpRows][kVpStride]; // 32 x 136 bf16x2  = 17,408 B
};
static_assert(sizeof(TileBuf) == 34816, "TileBuf size");
constexpr size_t kSmemBytes = 2 * sizeof(TileBuf);  // 69,632 B (double buffer)

// ------------------------------------------------------------------------------------------------
// Small device helpers
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ float fa2_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float fa2_ue4m3_to_f32(uint8_t code) {
    const unsigned e = (unsigned) (code >> 3) & 15u;
    const unsigned m = (unsigned) code & 7u;
    if (e == 0u) return (float) m * 0.001953125f;  // m * 2^-9
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

struct Fa2F2 { float x, y; };

__device__ __forceinline__ Fa2F2 fa2_e2m1x2(uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) (uint8_t) byte, __NV_E2M1);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    return Fa2F2{f.x, f.y};
#else
    const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t lo = byte & 0x0Fu;
    const uint32_t hi = (byte >> 4) & 0x0Fu;
    const float a = kMag[lo & 7u];
    const float b = kMag[hi & 7u];
    return Fa2F2{(lo & 8u) ? -a : a, (hi & 8u) ? -b : b};
#endif
}

__device__ __forceinline__ uint32_t fa2_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Decodes one 16-value NVFP4 subblock (8 code bytes, split-half layout) into
// 16 BF16 values in natural dim order: out[0..3] = dims 0..7, out[4..7] = dims 8..15
// (each uint32 is a bf16x2 pair).
__device__ __forceinline__ void fa2_decode_sub16(uint2 codes, uint8_t sc_byte, uint32_t* out8) {
    const float sc = fa2_ue4m3_to_f32(sc_byte);
    const uint32_t w[2] = {codes.x, codes.y};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t word = w[k >> 1];
        const int sh = (k & 1) * 16;
        const uint32_t b0 = (word >> sh) & 0xffu;        // byte 2k
        const uint32_t b1 = (word >> (sh + 8)) & 0xffu;  // byte 2k+1
        const Fa2F2 f0 = fa2_e2m1x2(b0);  // .x = dim 2k,   .y = dim 2k+8
        const Fa2F2 f1 = fa2_e2m1x2(b1);  // .x = dim 2k+1, .y = dim 2k+9
        out8[k] = fa2_pack_bf16x2(f0.x * sc, f1.x * sc);
        out8[k + 4] = fa2_pack_bf16x2(f0.y * sc, f1.y * sc);
    }
}

__device__ __forceinline__ void fa2_cp_async16(void* smem_dst, const void* gmem_src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void fa2_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void fa2_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void fa2_mma_m16n8k16(float o[4], const uint32_t a[4],
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ------------------------------------------------------------------------------------------------
// KV tile staging
// ------------------------------------------------------------------------------------------------

template <bool kSwa>
__device__ __forceinline__ size_t fa2_entry_offset(int t, int kh, int n_head_kv, int kv_cap,
                                                   size_t entry_bytes) {
    const int idx = kSwa ? (t % kv_cap) : t;
    return ((size_t) idx * (size_t) n_head_kv + (size_t) kh) * entry_bytes;
}

// BF16: issue 16-byte cp.async loads for one tile (all 256 threads cooperate).
// K: 1024 chunks of 16 B (64 rows x 16 chunks); V: 512 chunks of 32 B built from
// 2 rows each (32 kv pairs x 16 chunks of 8 dims).
template <bool kSwa>
__device__ __forceinline__ void fa2_load_tile_bf16(TileBuf& buf, const uint8_t* kptr,
                                                   const uint8_t* vptr, int kh, int n_head_kv,
                                                   int tile_base, int kv_last, int kv_cap,
                                                   int tid) {
    constexpr size_t kEntryBytes = (size_t) kHeadDim * 2u;  // 256
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int ci = tid + i * kThreads;
        const int pos = ci >> 4;
        const int c = ci & 15;
        const int t = tile_base + pos;
        if (t <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t, kh, n_head_kv, kv_cap, kEntryBytes);
            fa2_cp_async16(&buf.k[pos][c * 8], kptr + off + (size_t) c * 16u);
        } else {
            *reinterpret_cast<uint4*>(&buf.k[pos][c * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ci = tid + i * kThreads;
        const int pi = ci >> 4;
        const int c = ci & 15;
        const int t0 = tile_base + 2 * pi;
        const int t1 = t0 + 1;
        uint4 a = make_uint4(0, 0, 0, 0);
        uint4 b = make_uint4(0, 0, 0, 0);
        if (t0 <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t0, kh, n_head_kv, kv_cap, kEntryBytes);
            a = *reinterpret_cast<const uint4*>(vptr + off + (size_t) c * 16u);
        }
        if (t1 <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t1, kh, n_head_kv, kv_cap, kEntryBytes);
            b = *reinterpret_cast<const uint4*>(vptr + off + (size_t) c * 16u);
        }
        const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
        const uint32_t bw[4] = {b.x, b.y, b.z, b.w};
        uint32_t out8[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            out8[2 * w] = (aw[w] & 0xffffu) | ((bw[w] & 0xffffu) << 16);
            out8[2 * w + 1] = (aw[w] >> 16) | (bw[w] & 0xffff0000u);
        }
        uint4 o0 = make_uint4(out8[0], out8[1], out8[2], out8[3]);
        uint4 o1 = make_uint4(out8[4], out8[5], out8[6], out8[7]);
        *reinterpret_cast<uint4*>(&buf.vp[pi][c * 8]) = o0;
        *reinterpret_cast<uint4*>(&buf.vp[pi][c * 8 + 4]) = o1;
    }
}

struct NvSub {
    uint2 codes;
    uint8_t sc;
};
struct NvRaw {
    NvSub k0, k1;  // K: pos (tid>>2), subblocks 2*(tid&3), 2*(tid&3)+1
    NvSub v0, v1;  // V: pair (tid>>3), subblock (tid&7): v0 = row 2p, v1 = row 2p+1
    uint8_t pad[3];
};

// NVFP4: prefetch the raw 72-byte head subblocks for one tile into registers.
template <bool kSwa>
__device__ __forceinline__ void fa2_prefetch_nvfp4(NvRaw& raw, const uint8_t* kptr,
                                                   const uint8_t* vptr, int kh, int n_head_kv,
                                                   int tile_base, int kv_last, int kv_cap,
                                                   int tid) {
    constexpr size_t kHeadBytes = (size_t) kKvNvfp4HeadBytes;
    // K
    {
        const int p = tid >> 2;
        const int sub = tid & 3;
        const int t = tile_base + p;
        const int sb = 2 * sub;
        raw.k0.codes = make_uint2(0, 0);
        raw.k0.sc = 0;
        raw.k1.codes = make_uint2(0, 0);
        raw.k1.sc = 0;
        if (t <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t, kh, n_head_kv, kv_cap, kHeadBytes);
            const uint8_t* head = kptr + off;
            raw.k0.codes = *reinterpret_cast<const uint2*>(head + 8 + 8 * sb);
            raw.k0.sc = head[sb];
            raw.k1.codes = *reinterpret_cast<const uint2*>(head + 8 + 8 * (sb + 1));
            raw.k1.sc = head[sb + 1];
        }
    }
    // V
    {
        const int pi = tid >> 3;
        const int sb = tid & 7;
        const int t0 = tile_base + 2 * pi;
        const int t1 = t0 + 1;
        raw.v0.codes = make_uint2(0, 0);
        raw.v0.sc = 0;
        raw.v1.codes = make_uint2(0, 0);
        raw.v1.sc = 0;
        if (t0 <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t0, kh, n_head_kv, kv_cap, kHeadBytes);
            const uint8_t* head = vptr + off;
            raw.v0.codes = *reinterpret_cast<const uint2*>(head + 8 + 8 * sb);
            raw.v0.sc = head[sb];
        }
        if (t1 <= kv_last) {
            const size_t off = fa2_entry_offset<kSwa>(t1, kh, n_head_kv, kv_cap, kHeadBytes);
            const uint8_t* head = vptr + off;
            raw.v1.codes = *reinterpret_cast<const uint2*>(head + 8 + 8 * sb);
            raw.v1.sc = head[sb];
        }
    }
}

// NVFP4: decode the prefetched subblocks into the shared-memory tile.
__device__ __forceinline__ void fa2_store_nvfp4(TileBuf& buf, const NvRaw& raw, int tid) {
    // K: 4 threads per position, 2 subblocks each.
    {
        const int p = tid >> 2;
        const int sub = tid & 3;
        uint32_t lo0[8], lo1[8];
        fa2_decode_sub16(raw.k0.codes, raw.k0.sc, lo0);
        fa2_decode_sub16(raw.k1.codes, raw.k1.sc, lo1);
        uint32_t* row = reinterpret_cast<uint32_t*>(&buf.k[p][0]);
        const int sb = 2 * sub;
        // subblock sb: dims sb*16..+15 -> words sb*8..sb*8+3 (lo) and +4..+7 (hi)
        *reinterpret_cast<uint4*>(&row[sb * 8]) =
            make_uint4(lo0[0], lo0[1], lo0[2], lo0[3]);
        *reinterpret_cast<uint4*>(&row[sb * 8 + 4]) =
            make_uint4(lo0[4], lo0[5], lo0[6], lo0[7]);
        *reinterpret_cast<uint4*>(&row[sb * 8 + 8]) =
            make_uint4(lo1[0], lo1[1], lo1[2], lo1[3]);
        *reinterpret_cast<uint4*>(&row[sb * 8 + 12]) =
            make_uint4(lo1[4], lo1[5], lo1[6], lo1[7]);
    }
    // V: 8 threads per kv pair, 1 subblock each, interleaved into Vp.
    {
        const int pi = tid >> 3;
        const int sb = tid & 7;
        uint32_t u0[8], u1[8];
        fa2_decode_sub16(raw.v0.codes, raw.v0.sc, u0);
        fa2_decode_sub16(raw.v1.codes, raw.v1.sc, u1);
        uint32_t out16[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t w = u0[m];
            const uint32_t z = u1[m];
            out16[2 * m] = (w & 0xffffu) | (z << 16);
            out16[2 * m + 1] = (w >> 16) | (z & 0xffff0000u);
        }
        uint32_t* dst = &buf.vp[pi][sb * 16];
        *reinterpret_cast<uint4*>(dst) =
            make_uint4(out16[0], out16[1], out16[2], out16[3]);
        *reinterpret_cast<uint4*>(dst + 4) =
            make_uint4(out16[4], out16[5], out16[6], out16[7]);
        *reinterpret_cast<uint4*>(dst + 8) =
            make_uint4(out16[8], out16[9], out16[10], out16[11]);
        *reinterpret_cast<uint4*>(dst + 12) =
            make_uint4(out16[12], out16[13], out16[14], out16[15]);
    }
}

// ------------------------------------------------------------------------------------------------
// Tensor Core attention tile compute
// ------------------------------------------------------------------------------------------------

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLn2 = 0.6931471805599453094f;

template <bool kSwa, bool kMask>
__device__ __forceinline__ void fa2_compute_tile(
    const TileBuf& buf, const uint32_t qfrag[8][4], float o[16][4],
    float& m0, float& l0, float& m1, float& l1,
    int q_pos, int tile_base, float attn_scale_log2, int sliding_window, int g, int t4) {
    // ---- S = Q @ K^T : [16 rows x 64 kv] FP32 --------------------------------------------
    // Outer loop over `kb` so all 8 `nt` MMAs issue back-to-back on independent accumulators
    // with zero RAW dependency stalls.
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int col_off = kb * 16 + 2 * t4;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t* kp = reinterpret_cast<const uint32_t*>(&buf.k[nt * 8 + g][col_off]);
            const uint32_t b0 = kp[0];
            const uint32_t b1 = kp[4];  // +8 bf16 = +4 uint32
            fa2_mma_m16n8k16(s[nt], qfrag[kb], b0, b1);
        }
    }

    // ---- causal + SWA mask (skipped completely on interior tiles!) + log2 scale ------------
    if constexpr (kMask) {
        const int sw_lo = q_pos - sliding_window + 1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = tile_base + nt * 8 + 2 * t4;
            const int col1 = col0 + 1;
            bool ok0, ok1;
            if constexpr (kSwa) {
                ok0 = (col0 <= q_pos) && (col0 >= sw_lo);
                ok1 = (col1 <= q_pos) && (col1 >= sw_lo);
            } else {
                ok0 = (col0 <= q_pos);
                ok1 = (col1 <= q_pos);
            }
            s[nt][0] = ok0 ? s[nt][0] * attn_scale_log2 : -1e30f;
            s[nt][1] = ok1 ? s[nt][1] * attn_scale_log2 : -1e30f;
            s[nt][2] = ok0 ? s[nt][2] * attn_scale_log2 : -1e30f;
            s[nt][3] = ok1 ? s[nt][3] * attn_scale_log2 : -1e30f;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] *= attn_scale_log2;
            s[nt][1] *= attn_scale_log2;
            s[nt][2] *= attn_scale_log2;
            s[nt][3] *= attn_scale_log2;
        }
    }

    // ---- online FP32 softmax using hardware MUFU.EX2 (exp2f) -------------------------------
    float tmax0 = fmaxf(s[0][0], s[0][1]);
    float tmax1 = fmaxf(s[0][2], s[0][3]);
#pragma unroll
    for (int nt = 1; nt < 8; ++nt) {
        tmax0 = fmaxf(tmax0, fmaxf(s[nt][0], s[nt][1]));
        tmax1 = fmaxf(tmax1, fmaxf(s[nt][2], s[nt][3]));
    }
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1, 4));
    tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2, 4));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1, 4));
    tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2, 4));

    const float mnew0 = fmaxf(m0, tmax0);
    const float mnew1 = fmaxf(m1, tmax1);
    const float alpha0 = (m0 > -1e29f) ? exp2f(m0 - mnew0) : 0.0f;
    const float alpha1 = (m1 > -1e29f) ? exp2f(m1 - mnew1) : 0.0f;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float v0, v1, v2, v3;
        if constexpr (kMask) {
            v0 = (s[nt][0] > -1e29f) ? exp2f(s[nt][0] - mnew0) : 0.0f;
            v1 = (s[nt][1] > -1e29f) ? exp2f(s[nt][1] - mnew0) : 0.0f;
            v2 = (s[nt][2] > -1e29f) ? exp2f(s[nt][2] - mnew1) : 0.0f;
            v3 = (s[nt][3] > -1e29f) ? exp2f(s[nt][3] - mnew1) : 0.0f;
        } else {
            v0 = exp2f(s[nt][0] - mnew0);
            v1 = exp2f(s[nt][1] - mnew0);
            v2 = exp2f(s[nt][2] - mnew1);
            v3 = exp2f(s[nt][3] - mnew1);
        }
        s[nt][0] = v0;
        s[nt][1] = v1;
        s[nt][2] = v2;
        s[nt][3] = v3;
        sum0 += v0 + v1;
        sum1 += v2 + v3;
    }
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1, 4);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2, 4);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1, 4);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2, 4);
    l0 = l0 * alpha0 + sum0;
    l1 = l1 * alpha1 + sum1;
    m0 = mnew0;
    m1 = mnew1;

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] *= alpha0;
        o[nt][1] *= alpha0;
        o[nt][2] *= alpha1;
        o[nt][3] *= alpha1;
    }

    // ---- O += P @ V : P in BF16 from registers, Vp B-fragments from shared -------------------
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        a[0] = fa2_pack_bf16x2(s[2 * ks][0], s[2 * ks][1]);
        a[1] = fa2_pack_bf16x2(s[2 * ks][2], s[2 * ks][3]);
        a[2] = fa2_pack_bf16x2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
        a[3] = fa2_pack_bf16x2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t b0 = buf.vp[ks * 8 + t4][nt * 8 + g];
            const uint32_t b1 = buf.vp[ks * 8 + t4 + 4][nt * 8 + g];
            fa2_mma_m16n8k16(o[nt], a, b0, b1);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Main prefill kernel
// ------------------------------------------------------------------------------------------------

template <bool kNvfp4, bool kSwa, bool kSplit>
__global__ void __launch_bounds__(kThreads, 1) k_glimmer_fa2_prefill(
    const float* __restrict__ q, const float* __restrict__ gate,
    const uint8_t* __restrict__ kptr, const uint8_t* __restrict__ vptr,
    float* __restrict__ out, float* __restrict__ partial,
    int q_len, int n_head, int n_head_kv, float attn_scale, int pos_start,
    int sliding_window, int kv_cap, int n_splits, int split_idx) {
    extern __shared__ uint4 fa2_smem_vec[];
    TileBuf* tiles = reinterpret_cast<TileBuf*>(fa2_smem_vec);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // groupID 0..7 (MMA row g / g+8)
    const int t4 = lane & 3;  // threadID_in_group 0..3
    const int kh = (int) blockIdx.y;

    // Per-CTA KV geometry (host-known chunk geometry, per-CTA windows).
    const int cta_q0 = (int) blockIdx.x * kWarps;
    const int cta_q1 = (cta_q0 + kWarps < q_len) ? (cta_q0 + kWarps) : q_len;
    const int min_q_pos = pos_start + cta_q0;
    const int max_q_pos = pos_start + cta_q1 - 1;
    const int cta_kv_start = kSwa ? (min_q_pos - sliding_window + 1 > 0
                                        ? min_q_pos - sliding_window + 1
                                        : 0)
                                  : 0;
    const int kv_last = max_q_pos;
    const int cta_tiles = ((kv_last - cta_kv_start + 1) + kBc - 1) / kBc;
    const int sp = (split_idx >= 0) ? split_idx : (int) blockIdx.z;
    int ts = 0, te = cta_tiles;
    if (kSplit) {
        ts = (sp * cta_tiles) / n_splits;
        te = ((sp + 1) * cta_tiles) / n_splits;
    }
    const int kv_base = cta_kv_start + ts * kBc;
    const int ntiles = te - ts;

    const int qb = cta_q0 + warp;
    const bool active = qb < q_len;
    const int q_pos = pos_start + (active ? qb : cta_q0);

    // ---- Q fragments (held in registers for the whole KV loop) -------------------------------
    uint32_t qfrag[8][4];
    if (active) {
        const size_t row_off = (size_t) qb * (size_t) n_head * (size_t) kHeadDim;
        const float* qrow0 = q + row_off + (size_t) (kh * kGqa + g) * kHeadDim;
        const float* qrow1 = q + row_off + (size_t) (kh * kGqa + g + 8) * kHeadDim;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const float* p0 = qrow0 + kb * 16 + 2 * t4;
            const float* p1 = qrow1 + kb * 16 + 2 * t4;
            const float2 v00 = *reinterpret_cast<const float2*>(p0);
            const float2 v01 = *reinterpret_cast<const float2*>(p0 + 8);
            const float2 v10 = *reinterpret_cast<const float2*>(p1);
            const float2 v11 = *reinterpret_cast<const float2*>(p1 + 8);
            qfrag[kb][0] = fa2_pack_bf16x2(v00.x, v00.y);
            qfrag[kb][1] = fa2_pack_bf16x2(v10.x, v10.y);
            qfrag[kb][2] = fa2_pack_bf16x2(v01.x, v01.y);
            qfrag[kb][3] = fa2_pack_bf16x2(v11.x, v11.y);
        }
    } else {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) qfrag[kb][0] = qfrag[kb][1] = qfrag[kb][2] = qfrag[kb][3] = 0u;
    }

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    // ---- Prologue: stage tile 0 -----------------------------------------------------------------
    if (ntiles > 0) {
        if (kNvfp4) {
            NvRaw raw;
            fa2_prefetch_nvfp4<kSwa>(raw, kptr, vptr, kh, n_head_kv, kv_base, kv_last, kv_cap,
                                     tid);
            fa2_store_nvfp4(tiles[0], raw, tid);
            __syncthreads();
        } else {
            fa2_load_tile_bf16<kSwa>(tiles[0], kptr, vptr, kh, n_head_kv, kv_base, kv_last,
                                     kv_cap, tid);
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
            __syncthreads();
        }
    }

    const float attn_scale_log2 = attn_scale * kLog2E;
    const int sw_lo = q_pos - sliding_window + 1;
    int cur = 0;
    for (int c = 0; c < ntiles; ++c) {
        const int next = cur ^ 1;
        const bool has_next = (c + 1 < ntiles);
        const int cur_base = kv_base + c * kBc;
        const int next_base = cur_base + kBc;
        NvRaw raw;
        if (has_next) {
            if (kNvfp4) {
                fa2_prefetch_nvfp4<kSwa>(raw, kptr, vptr, kh, n_head_kv, next_base, kv_last,
                                         kv_cap, tid);
            } else {
                fa2_load_tile_bf16<kSwa>(tiles[next], kptr, vptr, kh, n_head_kv, next_base,
                                         kv_last, kv_cap, tid);
                fa2_cp_async_commit();
            }
        }
        if (active) {
            const bool interior = (cur_base + kBc - 1 <= q_pos) && (!kSwa || cur_base >= sw_lo);
            if (interior) {
                fa2_compute_tile<kSwa, false>(tiles[cur], qfrag, o, m0, l0, m1, l1, q_pos,
                                              cur_base, attn_scale_log2, sliding_window, g, t4);
            } else {
                fa2_compute_tile<kSwa, true>(tiles[cur], qfrag, o, m0, l0, m1, l1, q_pos,
                                             cur_base, attn_scale_log2, sliding_window, g, t4);
            }
        }
        if (has_next) {
            if (kNvfp4) {
                fa2_store_nvfp4(tiles[next], raw, tid);
            } else {
                fa2_cp_async_wait_all();
            }
            __syncthreads();
            cur = next;
        }
    }

    if (!active) return;

    if (kSplit) {
        const int h0 = kh * kGqa + g;
        const int h1 = h0 + 8;
        const size_t pbase0 =
            (((size_t) qb * (size_t) n_head + (size_t) h0) * (size_t) n_splits +
             (size_t) sp) * (size_t) kPartialFloats;
        const size_t pbase1 =
            (((size_t) qb * (size_t) n_head + (size_t) h1) * (size_t) n_splits +
             (size_t) sp) * (size_t) kPartialFloats;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim = nt * 8 + 2 * t4;
            *reinterpret_cast<float2*>(partial + pbase0 + dim) =
                make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(partial + pbase1 + dim) =
                make_float2(o[nt][2], o[nt][3]);
        }
        if (t4 == 0) {
            partial[pbase0 + kPartialOffM] = (m0 > -1e29f) ? (m0 * kLn2) : -1e30f;
            partial[pbase0 + kPartialOffL] = l0;
            partial[pbase1 + kPartialOffM] = (m1 > -1e29f) ? (m1 * kLn2) : -1e30f;
            partial[pbase1 + kPartialOffL] = l1;
        }
        return;
    }

    // ---- Finalize: out = (o / l) * sigmoid(gate) ----------------------------------------------
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t row_off = (size_t) qb * (size_t) n_head * (size_t) kHeadDim;
    const size_t off0 = row_off + (size_t) (kh * kGqa + g) * (size_t) kHeadDim;
    const size_t off1 = row_off + (size_t) (kh * kGqa + g + 8) * (size_t) kHeadDim;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dim = nt * 8 + 2 * t4;
        const float2 gv0 = *reinterpret_cast<const float2*>(gate + off0 + dim);
        const float2 gv1 = *reinterpret_cast<const float2*>(gate + off1 + dim);
        const float2 ov0 = make_float2(o[nt][0] * inv0 * fa2_sigmoid(gv0.x),
                                       o[nt][1] * inv0 * fa2_sigmoid(gv0.y));
        const float2 ov1 = make_float2(o[nt][2] * inv1 * fa2_sigmoid(gv1.x),
                                       o[nt][3] * inv1 * fa2_sigmoid(gv1.y));
        *reinterpret_cast<float2*>(out + off0 + dim) = ov0;
        *reinterpret_cast<float2*>(out + off1 + dim) = ov1;
    }
}

// ------------------------------------------------------------------------------------------------
// Split-K merge kernel: one block of 128 threads per (row, head)
// ------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kHeadDim) k_glimmer_fa2_merge_gate(
    const float* __restrict__ partial, const float* __restrict__ gate,
    float* __restrict__ out, int n_head, int n_splits) {
    const int row = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    barbatos_pdl_wait();
    const float* p_coh = barbatos_pdl_coherent(partial);
    const float* g_coh = barbatos_pdl_coherent(gate);
    const size_t base = (((size_t) row * (size_t) n_head + (size_t) head) * (size_t) n_splits) *
                        (size_t) kPartialFloats;
    float m_max = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float l_s = p_coh[base + (size_t) s * kPartialFloats + kPartialOffL];
        if (l_s > 0.0f) {
            const float m_s = p_coh[base + (size_t) s * kPartialFloats + kPartialOffM];
            if (m_s > m_max) m_max = m_s;
        }
    }
    float acc = 0.0f;
    float l_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t sb = base + (size_t) s * kPartialFloats;
        const float l_s = p_coh[sb + kPartialOffL];
        if (l_s > 0.0f) {
            const float m_s = p_coh[sb + kPartialOffM];
            const float c = __expf(m_s - m_max);
            l_tot += c * l_s;
            acc += c * p_coh[sb + d];
        }
    }
    const float res = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    const size_t goff = ((size_t) row * (size_t) n_head + (size_t) head) * (size_t) kHeadDim + d;
    out[goff] = res * fa2_sigmoid(g_coh[goff]);
    barbatos_pdl_launch_dependents();
}

// ------------------------------------------------------------------------------------------------
// CUDA-Graph-capturable device-indirect FA2 split-K verify/decode kernel
// Grid = (n_runs * q_blocks_per_run, n_head_kv, n_splits), Block = 256 (8 warps).
// Each run `r` owns `run_len` consecutive tokens starting at positions[r*run_len]
// for slot slot_ids[r*run_len]. Reading slot/pos/KV-ptrs on device lets a single
// captured CUDA Graph handle arbitrary positions and slots on every replay.
// ------------------------------------------------------------------------------------------------

template <bool kNvfp4, bool kSwa, bool kSplit>
__global__ void __launch_bounds__(kThreads, 1) k_glimmer_fa2_verify(
    const float* __restrict__ q_base,
    const float* __restrict__ gate_base,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    float* __restrict__ out_base,
    float* __restrict__ partial,
    int run_len,
    int q_blocks_per_run,
    int n_head,
    int n_head_kv,
    float attn_scale,
    int sliding_window,
    int kv_cap,
    int n_splits) {
    extern __shared__ unsigned char smem_raw[];
    TileBuf* tiles = reinterpret_cast<TileBuf*>(smem_raw);

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const int run_idx = (int) blockIdx.x / q_blocks_per_run;
    const int q_block = (int) blockIdx.x % q_blocks_per_run;
    const int row_base = run_idx * run_len;
    const int kh = (int) blockIdx.y;
    const int sp = kSplit ? (int) blockIdx.z : 0;

    // Metadata (slot_ids, positions, pointer tables) is settled before the graph
    // launches; read ahead of pdl_wait so empty splits can compute their bounds
    // while the producer kernel drains.
    const int slot_id = barbatos_pdl_load_settled_i32(slot_ids + row_base);
    const int pos_start = barbatos_pdl_load_settled_i32(positions + row_base);

    const int cta_q0 = q_block * kWarps;
    const int qb_local = cta_q0 + warp;
    const bool active = qb_local < run_len;
    const int global_row = row_base + qb_local;

    if (slot_id < 0 || pos_start < 0) {
        if (kSplit) {
            if (active && t4 == 0) {
                const int h0 = kh * kGqa + g;
                const int h1 = h0 + 8;
                const size_t pbase0 =
                    (((size_t) global_row * (size_t) n_head + (size_t) h0) * (size_t) n_splits +
                     (size_t) sp) * (size_t) kPartialFloats;
                const size_t pbase1 =
                    (((size_t) global_row * (size_t) n_head + (size_t) h1) * (size_t) n_splits +
                     (size_t) sp) * (size_t) kPartialFloats;
                partial[pbase0 + kPartialOffM] = -1e30f;
                partial[pbase0 + kPartialOffL] = 0.0f;
                partial[pbase1 + kPartialOffM] = -1e30f;
                partial[pbase1 + kPartialOffL] = 0.0f;
            }
        } else if (active) {
            const size_t row_off = (size_t) global_row * (size_t) n_head * (size_t) kHeadDim;
            const size_t off0 = row_off + (size_t) (kh * kGqa + g) * kHeadDim;
            const size_t off1 = row_off + (size_t) (kh * kGqa + g + 8) * kHeadDim;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int dim = nt * 8 + 2 * t4;
                *reinterpret_cast<float2*>(out_base + off0 + dim) = make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(out_base + off1 + dim) = make_float2(0.0f, 0.0f);
            }
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    const int cta_q1 = (cta_q0 + kWarps < run_len) ? (cta_q0 + kWarps) : run_len;
    const int min_q_pos = pos_start + cta_q0;
    const int max_q_pos = pos_start + cta_q1 - 1;
    const int cta_kv_start =
        (kSwa && (min_q_pos - sliding_window + 1 > 0)) ? (min_q_pos - sliding_window + 1) : 0;
    const int kv_last = max_q_pos;
    const int cta_tiles = ((kv_last - cta_kv_start + 1) + kBc - 1) / kBc;

    int ts = 0, te = cta_tiles;
    if (kSplit) {
        ts = (sp * cta_tiles) / n_splits;
        te = ((sp + 1) * cta_tiles) / n_splits;
    }
    const int ntiles = te - ts;

    // Fast path for empty splits at short context: skip Q loads and shared memory.
    if (kSplit && ntiles <= 0) {
        if (active && t4 == 0) {
            const int h0 = kh * kGqa + g;
            const int h1 = h0 + 8;
            const size_t pbase0 =
                (((size_t) global_row * (size_t) n_head + (size_t) h0) * (size_t) n_splits +
                 (size_t) sp) * (size_t) kPartialFloats;
            const size_t pbase1 =
                (((size_t) global_row * (size_t) n_head + (size_t) h1) * (size_t) n_splits +
                 (size_t) sp) * (size_t) kPartialFloats;
            partial[pbase0 + kPartialOffM] = -1e30f;
            partial[pbase0 + kPartialOffL] = 0.0f;
            partial[pbase1 + kPartialOffM] = -1e30f;
            partial[pbase1 + kPartialOffL] = 0.0f;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // Wait for preceding split_qkvg / KV-write grid to finish before reading Q/K/V.
    barbatos_pdl_wait();
    const float* q = barbatos_pdl_coherent(q_base);
    const float* gate = barbatos_pdl_coherent(gate_base);
    const uint8_t* kptr =
        barbatos_pdl_coherent(reinterpret_cast<const uint8_t*>(slot_k_ptrs[slot_id]));
    const uint8_t* vptr =
        barbatos_pdl_coherent(reinterpret_cast<const uint8_t*>(slot_v_ptrs[slot_id]));

    const int kv_base = cta_kv_start + ts * kBc;
    const int q_pos = pos_start + (active ? qb_local : cta_q0);

    uint32_t qfrag[8][4];
    if (active) {
        const size_t row_off = (size_t) global_row * (size_t) n_head * (size_t) kHeadDim;
        const float* qrow0 = q + row_off + (size_t) (kh * kGqa + g) * kHeadDim;
        const float* qrow1 = q + row_off + (size_t) (kh * kGqa + g + 8) * kHeadDim;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const float* p0 = qrow0 + kb * 16 + 2 * t4;
            const float* p1 = qrow1 + kb * 16 + 2 * t4;
            const float2 v00 = *reinterpret_cast<const float2*>(p0);
            const float2 v01 = *reinterpret_cast<const float2*>(p0 + 8);
            const float2 v10 = *reinterpret_cast<const float2*>(p1);
            const float2 v11 = *reinterpret_cast<const float2*>(p1 + 8);
            qfrag[kb][0] = fa2_pack_bf16x2(v00.x, v00.y);
            qfrag[kb][1] = fa2_pack_bf16x2(v10.x, v10.y);
            qfrag[kb][2] = fa2_pack_bf16x2(v01.x, v01.y);
            qfrag[kb][3] = fa2_pack_bf16x2(v11.x, v11.y);
        }
    } else {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) qfrag[kb][0] = qfrag[kb][1] = qfrag[kb][2] = qfrag[kb][3] = 0u;
    }

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    if (ntiles > 0) {
        if (kNvfp4) {
            NvRaw raw;
            fa2_prefetch_nvfp4<kSwa>(raw, kptr, vptr, kh, n_head_kv, kv_base, kv_last, kv_cap,
                                     tid);
            fa2_store_nvfp4(tiles[0], raw, tid);
            __syncthreads();
        } else {
            fa2_load_tile_bf16<kSwa>(tiles[0], kptr, vptr, kh, n_head_kv, kv_base, kv_last,
                                     kv_cap, tid);
            fa2_cp_async_commit();
            fa2_cp_async_wait_all();
            __syncthreads();
        }
    }

    const float attn_scale_log2 = attn_scale * kLog2E;
    const int sw_lo = q_pos - sliding_window + 1;
    int cur = 0;
    for (int c = 0; c < ntiles; ++c) {
        const int next = cur ^ 1;
        const bool has_next = (c + 1 < ntiles);
        const int cur_base = kv_base + c * kBc;
        const int next_base = cur_base + kBc;
        NvRaw raw;
        if (has_next) {
            if (kNvfp4) {
                fa2_prefetch_nvfp4<kSwa>(raw, kptr, vptr, kh, n_head_kv, next_base, kv_last,
                                         kv_cap, tid);
            } else {
                fa2_load_tile_bf16<kSwa>(tiles[next], kptr, vptr, kh, n_head_kv, next_base,
                                         kv_last, kv_cap, tid);
                fa2_cp_async_commit();
            }
        }
        if (active) {
            const bool interior = (cur_base + kBc - 1 <= q_pos) && (!kSwa || cur_base >= sw_lo);
            if (interior) {
                fa2_compute_tile<kSwa, false>(tiles[cur], qfrag, o, m0, l0, m1, l1, q_pos,
                                              cur_base, attn_scale_log2, sliding_window, g, t4);
            } else {
                fa2_compute_tile<kSwa, true>(tiles[cur], qfrag, o, m0, l0, m1, l1, q_pos,
                                             cur_base, attn_scale_log2, sliding_window, g, t4);
            }
        }
        if (has_next) {
            if (kNvfp4) {
                fa2_store_nvfp4(tiles[next], raw, tid);
            } else {
                fa2_cp_async_wait_all();
            }
            __syncthreads();
            cur = next;
        }
    }

    if (!active) {
        barbatos_pdl_launch_dependents();
        return;
    }

    if (kSplit) {
        const int h0 = kh * kGqa + g;
        const int h1 = h0 + 8;
        const size_t pbase0 =
            (((size_t) global_row * (size_t) n_head + (size_t) h0) * (size_t) n_splits +
             (size_t) sp) * (size_t) kPartialFloats;
        const size_t pbase1 =
            (((size_t) global_row * (size_t) n_head + (size_t) h1) * (size_t) n_splits +
             (size_t) sp) * (size_t) kPartialFloats;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int dim = nt * 8 + 2 * t4;
            *reinterpret_cast<float2*>(partial + pbase0 + dim) = make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(partial + pbase1 + dim) = make_float2(o[nt][2], o[nt][3]);
        }
        if (t4 == 0) {
            partial[pbase0 + kPartialOffM] = (l0 > 0.0f) ? (m0 * kLn2) : -1e30f;
            partial[pbase0 + kPartialOffL] = l0;
            partial[pbase1 + kPartialOffM] = (l1 > 0.0f) ? (m1 * kLn2) : -1e30f;
            partial[pbase1 + kPartialOffL] = l1;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t row_off = (size_t) global_row * (size_t) n_head * (size_t) kHeadDim;
    const size_t off0 = row_off + (size_t) (kh * kGqa + g) * kHeadDim;
    const size_t off1 = row_off + (size_t) (kh * kGqa + g + 8) * kHeadDim;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dim = nt * 8 + 2 * t4;
        const float2 gv0 = *reinterpret_cast<const float2*>(gate + off0 + dim);
        const float2 gv1 = *reinterpret_cast<const float2*>(gate + off1 + dim);
        const float2 ov0 = make_float2(o[nt][0] * inv0 * fa2_sigmoid(gv0.x),
                                       o[nt][1] * inv0 * fa2_sigmoid(gv0.y));
        const float2 ov1 = make_float2(o[nt][2] * inv1 * fa2_sigmoid(gv1.x),
                                       o[nt][3] * inv1 * fa2_sigmoid(gv1.y));
        *reinterpret_cast<float2*>(out_base + off0 + dim) = ov0;
        *reinterpret_cast<float2*>(out_base + off1 + dim) = ov1;
    }
    barbatos_pdl_launch_dependents();
}

static cudaError_t fa2_prewarm_verify_kernels() {
    static std::once_flag once;
    static cudaError_t set_err = cudaSuccess;
    std::call_once(once, []() {
        auto set_one = [](const void* fn) {
            cudaError_t e = cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemBytes);
            if (e != cudaSuccess && set_err == cudaSuccess) set_err = e;
        };
        set_one((const void*) k_glimmer_fa2_verify<true,  true,  true>);
        set_one((const void*) k_glimmer_fa2_verify<true,  true,  false>);
        set_one((const void*) k_glimmer_fa2_verify<true,  false, true>);
        set_one((const void*) k_glimmer_fa2_verify<true,  false, false>);
        set_one((const void*) k_glimmer_fa2_verify<false, true,  true>);
        set_one((const void*) k_glimmer_fa2_verify<false, true,  false>);
        set_one((const void*) k_glimmer_fa2_verify<false, false, true>);
        set_one((const void*) k_glimmer_fa2_verify<false, false, false>);
    });
    return set_err;
}

template <bool kNvfp4, bool kSwa, bool kSplit>
static cudaError_t fa2_verify_launch_one(
    const float* q_f32, const float* gate_f32, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    float* out_f32, float* partial, int n_runs, int run_len, int n_head, int n_head_kv,
    float attn_scale, int sliding_window, int kv_cap, int n_splits, cudaStream_t stream) {
    const cudaError_t pe = fa2_prewarm_verify_kernels();
    if (pe != cudaSuccess) return pe;
    const int q_blocks_per_run = (run_len + kWarps - 1) / kWarps;
    const dim3 grid((unsigned) (n_runs * q_blocks_per_run), (unsigned) n_head_kv,
                    (unsigned) (kSplit ? n_splits : 1));
    return barbatos_launch_pdl(
        k_glimmer_fa2_verify<kNvfp4, kSwa, kSplit>,
        grid, dim3(kThreads), kSmemBytes, stream,
        q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
        out_f32, partial, run_len, q_blocks_per_run, n_head, n_head_kv,
        attn_scale, sliding_window, kv_cap, n_splits);
}

template <bool kSplit>
static int32_t fa2_verify_dispatch(
    const float* q_f32, const float* gate_f32, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    float* out_f32, float* partial, int n_runs, int run_len, int n_head, int n_head_kv,
    float attn_scale, bool is_swa, int sliding_window, int kv_cap, bool kv_nvfp4,
    int n_splits, cudaStream_t stream) {
    cudaError_t err;
    if (kv_nvfp4) {
        err = is_swa
            ? fa2_verify_launch_one<true, true, kSplit>(
                  q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
                  out_f32, partial, n_runs, run_len, n_head, n_head_kv, attn_scale,
                  sliding_window, kv_cap, n_splits, stream)
            : fa2_verify_launch_one<true, false, kSplit>(
                  q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
                  out_f32, partial, n_runs, run_len, n_head, n_head_kv, attn_scale,
                  sliding_window, kv_cap, n_splits, stream);
    } else {
        err = is_swa
            ? fa2_verify_launch_one<false, true, kSplit>(
                  q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
                  out_f32, partial, n_runs, run_len, n_head, n_head_kv, attn_scale,
                  sliding_window, kv_cap, n_splits, stream)
            : fa2_verify_launch_one<false, false, kSplit>(
                  q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
                  out_f32, partial, n_runs, run_len, n_head, n_head_kv, attn_scale,
                  sliding_window, kv_cap, n_splits, stream);
    }
    return (err == cudaSuccess) ? BARBATOS_GLIMMER_FA2_OK : (int32_t) err;
}

// ------------------------------------------------------------------------------------------------
// Host launch helpers
// ------------------------------------------------------------------------------------------------

__host__ inline cudaStream_t fa2_stream(void* s) { return reinterpret_cast<cudaStream_t>(s); }

struct Fa2Params {
    const float* q;
    const float* gate;
    const uint8_t* kptr;
    const uint8_t* vptr;
    float* out;
    int q_len;
    int n_head;
    int n_head_kv;
    float attn_scale;
    int pos_start;
    int sliding_window;
    int kv_cap;
};

template <bool kNvfp4, bool kSwa, bool kSplit>
static cudaError_t fa2_launch_one(const Fa2Params& p, float* partial, int n_splits, int split_idx,
                                  cudaStream_t stream) {
    static std::once_flag once;
    static cudaError_t set_err = cudaSuccess;
    std::call_once(once, []() {
        set_err = cudaFuncSetAttribute(k_glimmer_fa2_prefill<kNvfp4, kSwa, kSplit>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int) kSmemBytes);
    });
    if (set_err != cudaSuccess) return set_err;
    const int q_blocks = (p.q_len + kWarps - 1) / kWarps;
    const dim3 grid((unsigned) q_blocks, (unsigned) p.n_head_kv, (unsigned) n_splits);
    k_glimmer_fa2_prefill<kNvfp4, kSwa, kSplit><<<grid, kThreads, kSmemBytes, stream>>>(
        p.q, p.gate, p.kptr, p.vptr, p.out, partial, p.q_len, p.n_head, p.n_head_kv,
        p.attn_scale, p.pos_start, p.sliding_window, p.kv_cap, n_splits, split_idx);
    return cudaGetLastError();
}

}  // namespace glimmer_fa2

// ------------------------------------------------------------------------------------------------
// Public C-ABI
// ------------------------------------------------------------------------------------------------

namespace glimmer_fa2 {

template <bool kSplit>
static int32_t fa2_dispatch_flags(const Fa2Params& p, bool kv_nvfp4, bool is_swa, float* partial,
                                  int n_splits, int split_idx, cudaStream_t stream) {
    cudaError_t err;
    if (kv_nvfp4) {
        err = is_swa ? fa2_launch_one<true, true, kSplit>(p, partial, n_splits, split_idx, stream)
                     : fa2_launch_one<true, false, kSplit>(p, partial, n_splits, split_idx, stream);
    } else {
        err = is_swa ? fa2_launch_one<false, true, kSplit>(p, partial, n_splits, split_idx, stream)
                     : fa2_launch_one<false, false, kSplit>(p, partial, n_splits, split_idx, stream);
    }
    return (err == cudaSuccess) ? (int32_t) cudaSuccess : (int32_t) err;
}

static bool fa2_validate(const float* q, const float* gate, float* out, const void* kptr,
                         const void* vptr, int q_len, int n_head, int n_head_kv, int head_dim,
                         int is_swa, int sliding_window, int kv_cap, int kv_nvfp4) {
    if (!q || !gate || !out) return false;
    if (q_len < 0 || n_head <= 0 || n_head_kv <= 0) return false;
    if (head_dim != kHeadDim) return false;
    if ((n_head % n_head_kv) != 0) return false;
    if ((n_head / n_head_kv) != kGqa) return false;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return false;
    if (kv_nvfp4 != 0 && kv_nvfp4 != 1) return false;
    if ((((uintptr_t) q | (uintptr_t) gate | (uintptr_t) out) & 7u) != 0u) return false;
    if (q_len > 0 && (!kptr || !vptr)) return false;
    if (q_len > 0 && ((((uintptr_t) kptr) | ((uintptr_t) vptr)) & 15u) != 0u) return false;
    return true;
}

// Minimum number of 64-position KV tiles over all CTA query blocks: used to cap
// the split count so every CTA's split has at least one tile (host-known only).
static int fa2_min_cta_tiles(int q_len, int pos_start, int is_swa, int sliding_window) {
    const int q_blocks = (q_len + kWarps - 1) / kWarps;
    int mn = 0x7fffffff;
    for (int bx = 0; bx < q_blocks; ++bx) {
        const int q0 = bx * kWarps;
        const int q1 = (q0 + kWarps < q_len) ? (q0 + kWarps) : q_len;
        const int minp = pos_start + q0;
        const int maxp = pos_start + q1 - 1;
        const int st = (is_swa && minp - sliding_window + 1 > 0) ? (minp - sliding_window + 1) : 0;
        const int len = maxp - st + 1;
        const int tiles = (len + kBc - 1) / kBc;
        if (tiles < mn) mn = tiles;
    }
    return (mn == 0x7fffffff) ? 0 : mn;
}

static int fa2_choose_splits(int q_len, int n_head_kv, int max_splits, int pos_start, int is_swa,
                             int sliding_window) {
    if (max_splits <= 1) return 1;
    const int q_blocks = (q_len + kWarps - 1) / kWarps;
    const int base_ctas = q_blocks * n_head_kv;
    int want = (kSplitTargetCtas + base_ctas - 1) / base_ctas;
    if (want < 1) want = 1;
    int min_tiles = fa2_min_cta_tiles(q_len, pos_start, is_swa, sliding_window);
    int s = max_splits;
    if (s > want) s = want;
    if (s > min_tiles) s = min_tiles;
    if (s > kSplitMaxHardCap) s = kSplitMaxHardCap;
    if (s < 1) s = 1;
    return s;
}

}  // namespace glimmer_fa2

extern "C" {

int32_t barbatos_glimmer_fa2_prefill_slot_gate_f32(
    const float* q_f32, const float* gate_f32, int32_t slot_id, int32_t pos_start,
    const void* k_slot_ptr, const void* v_slot_ptr, float* out_f32, int32_t q_len, int32_t n_head,
    int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    (void) slot_id;
    if (!glimmer_fa2::fa2_validate(q_f32, gate_f32, out_f32, k_slot_ptr, v_slot_ptr, q_len,
                                   n_head, n_head_kv, head_dim, is_swa, sliding_window, kv_cap,
                                   kv_nvfp4))
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (q_len == 0) return BARBATOS_GLIMMER_FA2_OK;
    glimmer_fa2::Fa2Params p;
    p.q = q_f32;
    p.gate = gate_f32;
    p.kptr = reinterpret_cast<const uint8_t*>(k_slot_ptr);
    p.vptr = reinterpret_cast<const uint8_t*>(v_slot_ptr);
    p.out = out_f32;
    p.q_len = q_len;
    p.n_head = n_head;
    p.n_head_kv = n_head_kv;
    p.attn_scale = attn_scale;
    p.pos_start = pos_start;
    p.sliding_window = sliding_window;
    p.kv_cap = kv_cap;
    const cudaStream_t s = glimmer_fa2::fa2_stream(stream);
    const int32_t rc = glimmer_fa2::fa2_dispatch_flags<false>(
        p, kv_nvfp4 != 0, is_swa != 0, nullptr, 1, 0, s);
    if (rc != 0) return rc;
    return (int32_t) cudaGetLastError();
}

int32_t barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
    const float* q_f32, const float* gate_f32, int32_t slot_id, int32_t pos_start,
    const void* k_slot_ptr, const void* v_slot_ptr, float* out_f32, int32_t q_len, int32_t n_head,
    int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* partial_scratch,
    int32_t max_splits, void* stream) {
    (void) slot_id;
    if (max_splits <= 0) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (!glimmer_fa2::fa2_validate(q_f32, gate_f32, out_f32, k_slot_ptr, v_slot_ptr, q_len,
                                   n_head, n_head_kv, head_dim, is_swa, sliding_window, kv_cap,
                                   kv_nvfp4))
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (q_len == 0) return BARBATOS_GLIMMER_FA2_OK;
    glimmer_fa2::Fa2Params p;
    p.q = q_f32;
    p.gate = gate_f32;
    p.kptr = reinterpret_cast<const uint8_t*>(k_slot_ptr);
    p.vptr = reinterpret_cast<const uint8_t*>(v_slot_ptr);
    p.out = out_f32;
    p.q_len = q_len;
    p.n_head = n_head;
    p.n_head_kv = n_head_kv;
    p.attn_scale = attn_scale;
    p.pos_start = pos_start;
    p.sliding_window = sliding_window;
    p.kv_cap = kv_cap;
    const cudaStream_t s = glimmer_fa2::fa2_stream(stream);
    const int n_splits = glimmer_fa2::fa2_choose_splits(q_len, n_head_kv, max_splits, pos_start,
                                                        is_swa != 0, sliding_window);
    if (n_splits <= 1) {
        const int32_t rc = glimmer_fa2::fa2_dispatch_flags<false>(
            p, kv_nvfp4 != 0, is_swa != 0, nullptr, 1, 0, s);
        if (rc != 0) return rc;
        return (int32_t) cudaGetLastError();
    }
    if (!partial_scratch) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if ((reinterpret_cast<uintptr_t>(partial_scratch) & 15u) != 0u)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    float* partial = reinterpret_cast<float*>(partial_scratch);
    {
        const int32_t rc = glimmer_fa2::fa2_dispatch_flags<true>(
            p, kv_nvfp4 != 0, is_swa != 0, partial, n_splits, -1, s);
        if (rc != 0) return rc;
    }
    const dim3 mgrid((unsigned) q_len, (unsigned) n_head);
    glimmer_fa2::k_glimmer_fa2_merge_gate<<<mgrid, glimmer_fa2::kHeadDim, 0, s>>>(
        partial, gate_f32, out_f32, n_head, n_splits);
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? BARBATOS_GLIMMER_FA2_OK : (int32_t) err;
}

int32_t barbatos_glimmer_fa2_prefill_gate_f32(
    const float* q_f32, const float* gate_f32, const int32_t* slot_ids, const int32_t* positions,
    const void* const* k_ptrs, const void* const* v_ptrs, float* out_f32, int32_t rows,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream) {
    if (!slot_ids || !positions || !k_ptrs || !v_ptrs) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (head_dim != glimmer_fa2::kHeadDim) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if ((n_head % n_head_kv) != 0 || (n_head / n_head_kv) != glimmer_fa2::kGqa)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (!q_f32 || !gate_f32 || !out_f32) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (kv_nvfp4 != 0 && kv_nvfp4 != 1) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_FA2_OK;

    const cudaStream_t s = glimmer_fa2::fa2_stream(stream);
    std::vector<int32_t> h_slot((size_t) rows), h_pos((size_t) rows);
    cudaError_t err = cudaMemcpyAsync(h_slot.data(), slot_ids, (size_t) rows * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) return (int32_t) err;
    err = cudaMemcpyAsync(h_pos.data(), positions, (size_t) rows * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) return (int32_t) err;
    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) return (int32_t) err;

    int max_slot = 0;
    for (int r = 0; r < rows; ++r) {
        if (h_slot[r] < 0) return BARBATOS_GLIMMER_FA2_ERR_ARG;
        if (h_slot[r] > max_slot) max_slot = h_slot[r];
    }
    std::vector<const void*> h_k((size_t) max_slot + 1), h_v((size_t) max_slot + 1);
    err = cudaMemcpyAsync(h_k.data(), k_ptrs, (size_t) (max_slot + 1) * sizeof(void*),
                          cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) return (int32_t) err;
    err = cudaMemcpyAsync(h_v.data(), v_ptrs, (size_t) (max_slot + 1) * sizeof(void*),
                          cudaMemcpyDeviceToHost, s);
    if (err != cudaSuccess) return (int32_t) err;
    err = cudaStreamSynchronize(s);
    if (err != cudaSuccess) return (int32_t) err;

    const size_t row_stride = (size_t) n_head * (size_t) head_dim;
    int r = 0;
    while (r < rows) {
        const int slot = h_slot[r];
        const int start_pos = h_pos[r];
        int run = 1;
        while (r + run < rows && h_slot[r + run] == slot &&
               h_pos[r + run] == h_pos[r + run - 1] + 1) {
            ++run;
        }
        const int32_t rc = barbatos_glimmer_fa2_prefill_slot_gate_f32(
            q_f32 + (size_t) r * row_stride, gate_f32 + (size_t) r * row_stride, slot, start_pos,
            h_k[(size_t) slot], h_v[(size_t) slot], out_f32 + (size_t) r * row_stride, run, n_head,
            n_head_kv, head_dim, attn_scale, is_swa, sliding_window, kv_cap, kv_nvfp4, stream);
        if (rc != BARBATOS_GLIMMER_FA2_OK) return rc;
        r += run;
    }
    return BARBATOS_GLIMMER_FA2_OK;
}

int32_t barbatos_glimmer_fa2_prewarm(void) {
    const cudaError_t err = glimmer_fa2::fa2_prewarm_verify_kernels();
    return (err == cudaSuccess) ? BARBATOS_GLIMMER_FA2_OK : (int32_t) err;
}

int32_t barbatos_glimmer_fa2_verify_splitk_gate_f32(
    const float* q_f32, const float* gate_f32, const int32_t* slot_ids, const int32_t* positions,
    uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out_f32,
    int32_t n_runs, int32_t run_len, int32_t n_head, int32_t n_head_kv, int32_t head_dim,
    float attn_scale, int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4,
    void* partial_scratch, int32_t max_splits, void* stream) {
    if (!q_f32 || !gate_f32 || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs || !out_f32)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (n_runs < 0 || run_len < 0 || max_splits <= 0) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (n_head / n_head_kv != glimmer_fa2::kGqa) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (head_dim != glimmer_fa2::kHeadDim) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if ((reinterpret_cast<uintptr_t>(q_f32) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(gate_f32) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_f32) & 7u) != 0u)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    if (n_runs == 0 || run_len == 0) return BARBATOS_GLIMMER_FA2_OK;

    const int q_blocks_per_run = (run_len + glimmer_fa2::kWarps - 1) / glimmer_fa2::kWarps;
    const int base_ctas = n_runs * q_blocks_per_run * n_head_kv;
    int n_splits = (glimmer_fa2::kSplitTargetCtas + base_ctas - 1) / base_ctas;
    if (is_swa != 0) {
        const int max_swa_tiles =
            ((sliding_window + run_len - 1) + glimmer_fa2::kBc - 1) / glimmer_fa2::kBc;
        if (n_splits > max_swa_tiles) n_splits = max_swa_tiles;
        if (n_splits > 32) n_splits = 32;
    }
    if (n_splits > max_splits) n_splits = max_splits;
    if (n_splits > glimmer_fa2::kSplitMaxHardCap) n_splits = glimmer_fa2::kSplitMaxHardCap;
    if (n_splits < 1) n_splits = 1;

    const cudaStream_t s = glimmer_fa2::fa2_stream(stream);
    if (n_splits <= 1) {
        return glimmer_fa2::fa2_verify_dispatch<false>(
            q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
            out_f32, nullptr, n_runs, run_len, n_head, n_head_kv, attn_scale,
            is_swa != 0, sliding_window, kv_cap, kv_nvfp4 != 0, 1, s);
    }
    if (!partial_scratch || (reinterpret_cast<uintptr_t>(partial_scratch) & 15u) != 0u)
        return BARBATOS_GLIMMER_FA2_ERR_ARG;
    float* partial = reinterpret_cast<float*>(partial_scratch);
    const int32_t rc = glimmer_fa2::fa2_verify_dispatch<true>(
        q_f32, gate_f32, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
        out_f32, partial, n_runs, run_len, n_head, n_head_kv, attn_scale,
        is_swa != 0, sliding_window, kv_cap, kv_nvfp4 != 0, n_splits, s);
    if (rc != BARBATOS_GLIMMER_FA2_OK) return rc;
    const dim3 mgrid((unsigned) (n_runs * run_len), (unsigned) n_head);
    const cudaError_t merr = barbatos_launch_pdl(
        glimmer_fa2::k_glimmer_fa2_merge_gate,
        mgrid, dim3(glimmer_fa2::kHeadDim), 0, s,
        partial, gate_f32, out_f32, n_head, n_splits);
    return (merr == cudaSuccess) ? BARBATOS_GLIMMER_FA2_OK : (int32_t) merr;
}

size_t barbatos_glimmer_fa2_splitk_scratch_bytes(int32_t q_len, int32_t n_head,
                                                   int32_t max_splits) {
    if (q_len <= 0 || n_head <= 0 || max_splits <= 0) return 0;
    const uint64_t total = (uint64_t) q_len * (uint64_t) n_head * (uint64_t) max_splits *
                           (uint64_t) BARBATOS_GLIMMER_FA2_PARTIAL_FLOATS * 4ull;
    const uint64_t rounded = (total + 255ull) & ~255ull;
    return (size_t) rounded;
}

}  // extern "C"
