// glimmer_ops.cu - Muse Glimmer 1.5 30B dense-decoder CUDA kernels (strict IEEE FP32).
//
// Self-contained module (only depends on barbatos_pdl.cuh and the CUDA headers) implementing the
// full C-ABI of CONTRACT.md Section 2. Compiled WITHOUT --use_fast_math: every expf / tanhf /
// sqrtf / powf / sinf / cosf / division is the strict IEEE libdevice form.
//
// Design notes (per kernel):
//   1. embed_rmsnorm        : 1 block of 256 threads per row; 4 threads per 64-value NVFP4 block
//                             (1 thread = 1 16-value subblock, 2 aligned 32-bit code loads),
//                             dequant directly into the dynamic shared row buffer, one block
//                             reduction, vectorized float4 store of the weightless RMSNorm.
//   2. rmsnorm              : 1 block of 256 threads per row, float4 loads/stores, PDL-enabled.
//   3. post_ablate_rmsnorm_add : FUSED single launch per row (256 threads): sublayer_out[d]
//                             staged once in dynamic shared memory (26.6 KB for dim=6656),
//                             rank-0/1/2 ablation (dot then in-place rank-1 update, all in shared
//                             memory), post-RMSNorm sum-of-squares in the same pass, then
//                             residual_inout[j] += y[j] * inv_rms * post_norm_w[j] (one read +
//                             one write of the residual row).
//   4. qk_norm_rope_kv_write: 1 block of 128 threads per (row, head): Q heads (qk_scale_factor)
//                             and K/V heads (weightless, * 1.0), NEOX half-split RoPE when
//                             rope_theta > 0 (NoPE when <= 0), KV write to the per-slot pointer
//                             table as BF16 or 72-byte QAD unit-scale NVFP4.
//   5. gqa_attn_gate        : online FlashAttention softmax in FP32 with fused sigmoid gate.
//                             * Prefill path: 1 block of 16 warps per (row, kv_head); each warp
//                               owns one Q head of the GQA group. K/V chunks (16 positions) are
//                               staged double-buffered in FP32 shared memory (coalesced 128-bit
//                               prefetch loads; NVFP4 decoded on the staging path via SM 12.0
//                               hardware FP4->FP16x2 conversion) and reused by all 16 Q heads ->
//                               K/V loaded once per KV head group. Each warp processes 4 KV
//                               positions across quarter-warps (8 lanes x 16 dims, conflict-free
//                               128-bit shared reads) with strict FP32 two-pass chunk softmax.
//                             * Decode / short-batch path (rows <= 8 or gqa > 16): 1 block of
//                               8 warps per (row, q_head); warps tile the KV range and merge
//                               their online-softmax partials in shared memory (FlashDecoding).
//   6. logits_softcap       : float4 in-place softcap with scalar fallback for unaligned buffers.
//   7. argmax               : 1 block of 256 threads per row, float4 scan + warp/block argmax
//                             with smallest-index tie break.
//   8. nvfp4_fused_gate_up_swiglu : wrapper over barbatos_qwen4_nvfp4_dense_gemm_f32 (gate),
//                             barbatos_qwen4_nvfp4_dense_gemm_f32 (up) and
//                             barbatos_qwen4_nvfp4_dense_swiglu_f32 (silu(gate) * up); no symbol
//                             is duplicated from qwen4_nvfp4_dense.cu.
//   9. Host-CPU reference helpers mirroring the GPU math with the same argument validation.
//
// The shared format helpers below are marked GL_HD (__host__ __device__ under nvcc, plain inline
// under a host C++ compiler) so the host reference functions and the CUDA kernels run the exact
// same quantization / decoding / softmax arithmetic. This file therefore also compiles as plain
// C++ (-DGLIMMER_HOST_ONLY not required: the CUDA section is guarded by __CUDACC__), which lets
// GPU-free unit tests link the host reference helpers directly.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "barbatos_glimmer_ops.h"

#if defined(__CUDACC__)
#include "barbatos_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__)
#define GL_HD __host__ __device__ __forceinline__
#else
#define GL_HD inline
#endif

#if defined(__CUDA_ARCH__)
#define GL_UNROLL _Pragma("unroll")
#else
#define GL_UNROLL
#endif

// ================================================================================================
// Shared format helpers (host + device, bit-identical)
// ================================================================================================

namespace glimmer {

enum FormatConst : int {
    kNvfp4BlockElems = 64,
    kNvfp4BlockBytes = 36,
    kKvNvfp4SubElems = 16,
    kKvNvfp4Subs = 8,
    kKvNvfp4HeadBytes = 72,
    kHeadDim = 128,
    kMaxRowSmemElems = 12032,   // 48,128 B dynamic shared buffer (+ 32 B static reduction)
};

GL_HD float f32_from_bits(uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Positive E4M3 (UE4M3) decode for codes 0..126 (0x7F is NaN and never produced).
GL_HD float ue4m3_to_f32(uint8_t code) {
    const unsigned e = (unsigned) (code >> 3) & 15u;
    const unsigned m = (unsigned) code & 7u;
    if (e == 0u) return (float) m * 0.001953125f;   // m * 2^-9
    return f32_from_bits(((e + 120u) << 23) | (m << 20));
}

// Positive E4M3 (UE4M3) encode, round-to-nearest-even, clamped to [0, 448] (code 0x7E).
GL_HD uint8_t ue4m3_encode(float v) {
    if (!(v > 0.0f)) return 0u;                  // zero / negative / NaN -> 0
    if (v >= 448.0f) return 0x7Eu;
    if (v < 0.015625f) {                         // 2^-6: subnormal region (e == 0)
        int m = (int) rintf(v * 512.0f);         // v * 2^9
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return (uint8_t) m;
    }
    int e = 0;
    const float fr = frexpf(v, &e);              // v = fr * 2^e, fr in [0.5, 1)
    int m = (int) rintf((2.0f * fr - 1.0f) * 8.0f);
    int ec = e + 6;                              // exponent code = (e - 1) + 7
    if (m == 8) {
        m = 0;
        ++ec;
    }
    if (ec > 15) return 0x7Eu;
    if (ec < 1) return 0u;
    return (uint8_t) ((ec << 3) | m);
}

// E2M1 nearest-magnitude encode (ties round away from zero); bit 3 is the sign.
GL_HD uint8_t e2m1_encode(float x) {
    const float a = fabsf(x);
    uint32_t mag;
    if (a >= 5.0f) mag = 7u;        // 6.0
    else if (a >= 3.5f) mag = 6u;   // 4.0
    else if (a >= 2.5f) mag = 5u;   // 3.0
    else if (a >= 1.75f) mag = 4u;  // 2.0
    else if (a >= 1.25f) mag = 3u;  // 1.5
    else if (a >= 0.75f) mag = 2u;  // 1.0
    else if (a >= 0.25f) mag = 1u;  // 0.5
    else mag = 0u;
    return (uint8_t) (mag | ((x < 0.0f) ? 8u : 0u));
}

// E2M1 decode table (host only; device hot loops use the SM 12.0 hardware converter).
inline float e2m1_to_f32_host(uint32_t nib) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = kMag[nib & 7u];
    return (nib & 8u) ? -m : m;
}

GL_HD float bf16_bits_to_f32(uint32_t u) { return f32_from_bits(u << 16); }

struct F2 {
    float x;
    float y;
};

// Two E2M1 nibbles -> F2 (.x = low nibble, .y = high nibble). Hardware converter on SM 12.0;
// bit-identical software fallback elsewhere and on the host.
GL_HD F2 e2m1x2_to_f2(uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t) (uint8_t) byte, __NV_E2M1);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
    return F2{f.x, f.y};
#else
    return F2{e2m1_to_f32_host(byte & 0x0Fu), e2m1_to_f32_host((byte >> 4) & 0x0Fu)};
#endif
}

// Decodes one 16-value NVFP4 subblock from its two 32-bit code words into dst16:
//   byte 4 + 8*sb + j -> low nibble = value[16*sb + j], high nibble = value[16*sb + j + 8].
GL_HD void nvfp4_sub16_decode_words(uint32_t w0, uint32_t w1, float sc, float* dst16) {
    for (int j = 0; j < 4; ++j) {
        const F2 f0 = e2m1x2_to_f2((w0 >> (8 * j)) & 0xffu);
        dst16[j] = f0.x * sc;
        dst16[j + 8] = f0.y * sc;
        const F2 f1 = e2m1x2_to_f2((w1 >> (8 * j)) & 0xffu);
        dst16[4 + j] = f1.x * sc;
        dst16[4 + j + 8] = f1.y * sc;
    }
}

// Same decode starting from the 36-byte block pointer (host reference path).
GL_HD void nvfp4_sub16_decode(const uint8_t* blk36, int sb, float gscale, float* dst16) {
    const float sc = gscale * ue4m3_to_f32(blk36[sb]);
    uint32_t w0 = 0;
    uint32_t w1 = 0;
    std::memcpy(&w0, blk36 + 4 + 8 * sb, sizeof(w0));
    std::memcpy(&w1, blk36 + 8 + 8 * sb, sizeof(w1));
    nvfp4_sub16_decode_words(w0, w1, sc, dst16);
}

// ---- QAD unit-scale NVFP4 KV head (72 bytes per 128-dim head) ---------------------------------

// Quantizes 16 values into one UE4M3 scale byte + 8 packed E2M1 code bytes.
// scale = clamp(amax / 6, 2^-9, 448) encoded as UE4M3; elements are quantized with the
// decoded scale (quantize-aware-dequantize).
GL_HD void kv_quant_sub16(const float* y, uint8_t* out_scale, uint8_t* out_code8) {
    float amax = 0.0f;
    GL_UNROLL
    for (int i = 0; i < kKvNvfp4SubElems; ++i) amax = fmaxf(amax, fabsf(y[i]));
    float sc = amax / 6.0f;
    const float sc_min = 1.0f / 512.0f;          // 2^-9
    if (!(sc > sc_min)) sc = sc_min;
    if (sc > 448.0f) sc = 448.0f;
    const uint8_t code = ue4m3_encode(sc);
    *out_scale = code;
    const float inv = 1.0f / ue4m3_to_f32(code);
    GL_UNROLL
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo = e2m1_encode(y[j] * inv);
        const uint8_t hi = e2m1_encode(y[j + 8] * inv);
        out_code8[j] = (uint8_t) (lo | (uint8_t) (hi << 4));
    }
}

// Encodes one full 128-dim head (host reference path; the device path parallelizes over the
// 8 subblocks with kv_quant_sub16 per thread).
inline void kv_head_quant_host(const float* y, uint8_t* dst72) {
    for (int sb = 0; sb < kKvNvfp4Subs; ++sb) {
        kv_quant_sub16(y + kKvNvfp4SubElems * sb, dst72 + sb, dst72 + 8 + 8 * sb);
    }
}

inline float kv_head_get_host(const uint8_t* src72, int d) {
    const uint8_t sc = src72[d >> 4];
    const int r = d & 15;
    const uint8_t b = src72[8 + 8 * (d >> 4) + (r & 7)];
    const uint32_t nib = (r & 8) ? (uint32_t) (b >> 4) : (uint32_t) (b & 0x0Fu);
    return e2m1_to_f32_host(nib) * ue4m3_to_f32(sc);
}

}  // namespace glimmer

// ================================================================================================
// CUDA implementation
// ================================================================================================

#if defined(__CUDACC__)

extern "C" {
// Proven NVFP4 dense GEMM kernels from qwen4_nvfp4_dense.cu (declared, never redefined here).
int32_t barbatos_qwen4_nvfp4_dense_gemm_f32(
    const void* w_nvfp4, float w_gscale, const float* x_f32, float* out_f32,
    int32_t rows, int32_t out_dim, int32_t in_dim, void* scratch, void* stream);
size_t barbatos_qwen4_nvfp4_dense_scratch_bytes(int32_t rows, int32_t in_dim);
int32_t barbatos_qwen4_nvfp4_dense_swiglu_f32(
    const float* gate, const float* up, float* out, int32_t n, void* stream);
}

namespace glimmer {

constexpr int kThreads256 = 256;
constexpr int kThreads128 = 128;
constexpr int kAttnWarps = 16;
constexpr int kAttnThreads = 512;
constexpr int kDecWarps = 8;
constexpr int kDecThreads = 256;
constexpr int kDecodeRowThreshold = 8;  // rows <= this (or gqa > 16) uses the decode kernel
constexpr int kSplitPartialFloats = (int) BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS;
constexpr int kMergeWarps = 4;
constexpr int kMergeThreads = 32 * kMergeWarps;
constexpr int kSplitTargetCtas = 376;   // 2 CTAs per SM on the 188-SM RTX PRO 6000
constexpr int kSplitMaxHardCap = 1024;  // sane upper bound on grid.z splits

__host__ inline cudaStream_t to_stream(void* s) { return reinterpret_cast<cudaStream_t>(s); }

__host__ inline int32_t check_launch() { return (int32_t) cudaGetLastError(); }

__host__ __device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// ---- Device primitives -------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Half-warp (16-lane) reduction: warp lanes 0..15 and 16..31 reduce independently.
__device__ __forceinline__ float warp_sum16(float v) {
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 16);
    return v;
}

template <int NWARPS>
__device__ __forceinline__ float block_sum(float v, float* red, int tid) {
    v = warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < NWARPS; ++i) total += red[i];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float sigmoidf_strict(float x) { return 1.0f / (1.0f + expf(-x)); }

// 4 NVFP4 KV head dims (dims 4*lane .. 4*lane+3) for one 72-byte head entry.
// Split-half subblock layout (matches the 36-byte weight blocks): byte 8 + 8*sb + j holds
// low nibble = value[16*sb + j], high nibble = value[16*sb + j + 8].
__device__ __forceinline__ float4 kv_nvfp4_load4(const uint8_t* head72, int lane) {
    const int sb = lane >> 2;
    const int r4 = lane & 3;
    const float sc = ue4m3_to_f32(head72[sb]);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(head72 + 8 + 8 * sb + 4 * (r4 & 1));
    const uint32_t sh = (r4 >= 2) ? 4u : 0u;
    const uint32_t n0 = (w >> sh) & 0x0Fu;
    const uint32_t n1 = (w >> (sh + 8)) & 0x0Fu;
    const uint32_t n2 = (w >> (sh + 16)) & 0x0Fu;
    const uint32_t n3 = (w >> (sh + 24)) & 0x0Fu;
    const F2 a = e2m1x2_to_f2(n0 | (n1 << 4));
    const F2 b = e2m1x2_to_f2(n2 | (n3 << 4));
    return make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
}

// 4 BF16 KV head dims (dims 4*lane .. 4*lane+3) for one [head_dim] BF16 head entry.
__device__ __forceinline__ float4 kv_bf16_load4(const uint16_t* head, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(head + 4 * lane);
    return make_float4(bf16_bits_to_f32(raw.x & 0xffffu), bf16_bits_to_f32(raw.x >> 16),
                       bf16_bits_to_f32(raw.y & 0xffffu), bf16_bits_to_f32(raw.y >> 16));
}

// Unpacks 8 BF16 values (one uint4) into 8 contiguous floats.
__device__ __forceinline__ void unpack_bf16x8(uint4 r, float* d) {
    const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        d[2 * i] = bf16_bits_to_f32(w[i] & 0xffffu);
        d[2 * i + 1] = bf16_bits_to_f32(w[i] >> 16);
    }
}

// ---- Optimized GQA prefill/split helpers ------------------------------------------------------
// Quarter-warp layout: lane = g*8 + sub with g in 0..3 (4 KV positions in parallel)
// and sub in 0..7 (dims). Each lane owns 16 head dims as 4 float4 at slot offsets
// sub*4 + 32*k (k = 0..3): conflict-free 128-bit shared-memory reads/writes.
// Each quarter-group keeps its own strict-FP32 online-softmax state (m, l, acc) over
// its position subsequence and the 4 partials are merged once at the end.
constexpr int kChunkPre = 16;

__device__ __forceinline__ float quarter_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float& f4_ref(float4& v, int c) {
    return c == 0 ? v.x : (c == 1 ? v.y : (c == 2 ? v.z : v.w));
}

// Decodes one 16-value NVFP4 subblock into the split-half slot order:
// byte j -> half2 (v_j, v_{j+8}), stored contiguously as slots 2j, 2j+1.
// (Matches the q/out dim permutation applied in the attention kernels.)
__device__ __forceinline__ void decode_nvfp4_sub16_slots(uint2 codes, uint8_t sc_byte, float* dst16) {
    const float sc = ue4m3_to_f32(sc_byte);
    const uint32_t words[2] = {codes.x, codes.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p >> 1];
        const int sh = (p & 1) * 16;
        const F2 f0 = e2m1x2_to_f2((w >> sh) & 0xffu);
        const F2 f1 = e2m1x2_to_f2((w >> (sh + 8)) & 0xffu);
        *reinterpret_cast<float4*>(dst16 + 4 * p) =
            make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
}

// Prefetches one 16-position chunk. BF16 KV: 512 threads x one 16-byte uint4 each
// (8 BF16 values, coalesced side/position/unit layout -> 1 LDG.128/thread).
// NVFP4 KV: 256 threads each load one 8-byte uint2 code block + 1 UE4M3 scale byte.
template <bool kNvfp4>
__device__ __forceinline__ void gqa_prefetch_chunk(
    const uint8_t* kptr, const uint8_t* vptr,
    int base, int npos, int is_swa, int kv_cap, int n_head_kv, int kh, int tid,
    uint4& pf_bf, uint2& pf_codes, uint32_t& pf_sc
) {
    if (kNvfp4) {
        if (tid < 256) {
            const int side = tid >> 7;
            const int rem = tid & 127;
            const int p = rem >> 3;
            const int sb = rem & 7;
            const int pc = (p < npos) ? p : (npos - 1);
            const int tt = base + pc;
            const int idx = is_swa ? (tt % kv_cap) : tt;
            const uint8_t* hp = (side ? vptr : kptr) +
                ((size_t) idx * (size_t) n_head_kv + (size_t) kh) * (size_t) kKvNvfp4HeadBytes;
            pf_codes = *reinterpret_cast<const uint2*>(hp + 8 + 8 * sb);
            pf_sc = (uint32_t) hp[sb];
        }
    } else {
        const int side = tid >> 8;
        const int u = tid & 255;
        const int p = u >> 4;
        const int u8 = u & 15;
        const int pc = (p < npos) ? p : (npos - 1);
        const int tt = base + pc;
        const int idx = is_swa ? (tt % kv_cap) : tt;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(side ? vptr : kptr) +
            (((size_t) idx * (size_t) n_head_kv + (size_t) kh) * (size_t) kHeadDim) +
            (size_t) u8 * 8u;
        pf_bf = *reinterpret_cast<const uint4*>(hp);
    }
}

// Converts one prefetched chunk into the FP32 shared-memory staging buffer.
template <bool kNvfp4>
__device__ __forceinline__ void gqa_store_chunk(
    float* shk, float* shv, int tid,
    uint4 pf_bf, uint2 pf_codes, uint32_t pf_sc
) {
    if (kNvfp4) {
        if (tid < 256) {
            const int side = tid >> 7;
            const int rem = tid & 127;
            const int p = rem >> 3;
            const int sb = rem & 7;
            float* dst = (side ? shv : shk) + p * kHeadDim + sb * 16;
            decode_nvfp4_sub16_slots(pf_codes, (uint8_t) pf_sc, dst);
        }
    } else {
        const int side = tid >> 8;
        const int u = tid & 255;
        const int p = u >> 4;
        const int u8 = u & 15;
        float* dst = (side ? shv : shk) + p * kHeadDim + u8 * 8;
        unpack_bf16x8(pf_bf, dst);
    }
}

// Per-chunk two-pass attention update for one quarter-warp lane, strict FP32.
// qv[4] holds the lane's 16 scaled query dims. Two-pass chunking lets the 4
// quarter-groups share one chunk-max rescale instead of per-position rescaling.
template <bool kNvfp4>
__device__ __forceinline__ void gqa_chunk_update(
    const float* kb, const float* vb, const float4 qv[4],
    int npos, int g, int sub, float& m, float& l, float4 acc[4]
) {
    (void) kNvfp4;
    float score[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int p = it * 4 + g;
        const bool valid = p < npos;
        const int pc = valid ? p : (npos - 1);
        const int off = pc * kHeadDim + sub * 4;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 kk = *reinterpret_cast<const float4*>(kb + off + 32 * k);
            s = fmaf(qv[k].x, kk.x, s);
            s = fmaf(qv[k].y, kk.y, s);
            s = fmaf(qv[k].z, kk.z, s);
            s = fmaf(qv[k].w, kk.w, s);
        }
        s = quarter_sum(s);
        score[it] = valid ? s : -INFINITY;
    }
    const float mc = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
    const bool has = mc > -INFINITY;
    const float mc_use = has ? mc : 0.0f;
    const float m_new = has ? fmaxf(m, mc_use) : m;
    const float alpha = (m > -INFINITY) ? expf(m - m_new) : 0.0f;
    const float beta = has ? expf(mc_use - m_new) : 0.0f;
    l = l * alpha;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        acc[k].x *= alpha;
        acc[k].y *= alpha;
        acc[k].z *= alpha;
        acc[k].w *= alpha;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int p = it * 4 + g;
        const bool valid = p < npos;
        const int pc = valid ? p : (npos - 1);
        const float w = valid ? (beta * expf(score[it] - mc_use)) : 0.0f;
        l += w;
        const int off = pc * kHeadDim + sub * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 vv = *reinterpret_cast<const float4*>(vb + off + 32 * k);
            acc[k].x = fmaf(w, vv.x, acc[k].x);
            acc[k].y = fmaf(w, vv.y, acc[k].y);
            acc[k].z = fmaf(w, vv.z, acc[k].z);
            acc[k].w = fmaf(w, vv.w, acc[k].w);
        }
    }
    m = m_new;
}

// Merges the 4 quarter-group (m, l, acc) partials across lanes (butterfly xor 8, 16).
__device__ __forceinline__ void gqa_merge_quarters(float& m, float& l, float4 acc[4]) {
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int mask = (step == 0) ? 8 : 16;
        const float mp_raw = __shfl_xor_sync(0xffffffffu, m, mask);
        const float lp = __shfl_xor_sync(0xffffffffu, l, mask);
        const float m_self = (l > 0.0f) ? m : -INFINITY;
        const float m_part = (lp > 0.0f) ? mp_raw : -INFINITY;
        const float mn = fmaxf(m_self, m_part);
        const float a = (m_self > -INFINITY) ? expf(m_self - mn) : 0.0f;
        const float b = (m_part > -INFINITY) ? expf(m_part - mn) : 0.0f;
        l = l * a + lp * b;
        m = mn;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float px = __shfl_xor_sync(0xffffffffu, acc[k].x, mask);
            const float py = __shfl_xor_sync(0xffffffffu, acc[k].y, mask);
            const float pz = __shfl_xor_sync(0xffffffffu, acc[k].z, mask);
            const float pw = __shfl_xor_sync(0xffffffffu, acc[k].w, mask);
            acc[k].x = fmaf(acc[k].x, a, px * b);
            acc[k].y = fmaf(acc[k].y, a, py * b);
            acc[k].z = fmaf(acc[k].z, a, pz * b);
            acc[k].w = fmaf(acc[k].w, a, pw * b);
        }
    }
}

// Loads the lane's 16 scaled query dims (4 float4). NVFP4 KV uses the split-half slot
// permutation; BF16 KV keeps the standard dim order.
template <bool kNvfp4>
__device__ __forceinline__ void gqa_load_q(
    const float* qrow, float attn_scale, int sub, int sb0, int rbase, float4 qv[4]
) {
    if (kNvfp4) {
        const int dim_base = 16 * sb0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = rbase + c;
                const int dim = dim_base + 32 * k + (r >> 1) + ((r & 1) << 3);
                f4_ref(qv[k], c) = qrow[dim] * attn_scale;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 raw = *reinterpret_cast<const float4*>(qrow + sub * 4 + 32 * k);
            qv[k] = make_float4(raw.x * attn_scale, raw.y * attn_scale,
                                raw.z * attn_scale, raw.w * attn_scale);
        }
    }
}

// Writes the gated, normalized output dims owned by a g==0 lane (8 lanes x 16 dims = 128).
template <bool kNvfp4>
__device__ __forceinline__ void gqa_store_out(
    const float* gate, float* out, size_t head_off,
    float inv_l, int sub, int sb0, int rbase, const float4 acc[4]
) {
    barbatos_pdl_launch_dependents();
    if (kNvfp4) {
        const int dim_base = 16 * sb0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = rbase + c;
                const int dim = dim_base + 32 * k + (r >> 1) + ((r & 1) << 3);
                const size_t goff = head_off + (size_t) dim;
                const float a = c == 0 ? acc[k].x : (c == 1 ? acc[k].y : (c == 2 ? acc[k].z : acc[k].w));
                out[goff] = a * inv_l * sigmoidf_strict(gate[goff]);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const size_t goff = head_off + (size_t) (sub * 4 + 32 * k);
            const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
            *reinterpret_cast<float4*>(out + goff) = make_float4(
                acc[k].x * inv_l * sigmoidf_strict(gv.x),
                acc[k].y * inv_l * sigmoidf_strict(gv.y),
                acc[k].z * inv_l * sigmoidf_strict(gv.z),
                acc[k].w * inv_l * sigmoidf_strict(gv.w));
        }
    }
}

// ================================================================================================
// 1. Embedding gather + weightless RMSNorm (1 block of 256 threads per row)
// ================================================================================================

__global__ void __launch_bounds__(kThreads256) k_glimmer_embed_rmsnorm(
    const uint8_t* __restrict__ embd,
    float gscale,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int n_embd,
    float eps
) {
    barbatos_pdl_wait();
    extern __shared__ float sh[];
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = token_ids[row];
    const int nblocks = n_embd >> 6;
    const uint8_t* base = embd + (size_t) tok * (size_t) nblocks * (size_t) kNvfp4BlockBytes;
    const int group = tid >> 2;   // 64 groups of 4 threads
    const int sb = tid & 3;       // 16-value subblock within the 64-value block
    float ss = 0.0f;
    for (int b = group; b < nblocks; b += 64) {
        const uint8_t* blk = base + (size_t) b * (size_t) kNvfp4BlockBytes;
        const float sc = gscale * ue4m3_to_f32(blk[sb]);
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * sb);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * sb);
        float* dst = sh + (b << 6) + (sb << 4);
        nvfp4_sub16_decode_words(w0, w1, sc, dst);
#pragma unroll
        for (int j = 0; j < 16; ++j) ss = fmaf(dst[j], dst[j], ss);
    }
    const float total = block_sum<8>(ss, red, tid);
    const float inv = 1.0f / sqrtf(total / (float) n_embd + eps);
    const int n4 = n_embd >> 2;
    float4* o4 = reinterpret_cast<float4*>(out + (size_t) row * (size_t) n_embd);
    const float4* s4 = reinterpret_cast<const float4*>(sh);
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 v = s4[i];
        o4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 2. Weight-applied RMSNorm (1 block of 256 threads per row, float4)
// ================================================================================================

__global__ void __launch_bounds__(kThreads256) k_glimmer_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    barbatos_pdl_wait();
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) row * (size_t) dim);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + (size_t) row * (size_t) dim);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    const float total = block_sum<8>(ss, red, tid);
    const float inv = 1.0f / sqrtf(total / (float) dim + eps);
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 v = x4[i];
        const float4 wv = w4[i];
        o4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
    }
    barbatos_pdl_launch_dependents();
}

// ---- BF16 -> FP32 helper (128-bit vectorized) -----------------------------------------------

__global__ void __launch_bounds__(kThreads256) k_glimmer_bf16_to_f32(
    const uint16_t* __restrict__ in_bf16,
    float* __restrict__ out_f32,
    int64_t n
) {
    barbatos_pdl_wait();
    const int64_t n8 = n >> 3;
    const int64_t stride = (int64_t) gridDim.x * kThreads256;
    for (int64_t i = (int64_t) blockIdx.x * kThreads256 + threadIdx.x; i < n8; i += stride) {
        const uint4 r = *reinterpret_cast<const uint4*>(in_bf16 + (i << 3));
        float tmp[8];
        unpack_bf16x8(r, tmp);
        float4* o = reinterpret_cast<float4*>(out_f32 + (i << 3));
        o[0] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        o[1] = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    }
    const int tail = (int) (n & 7);
    if (blockIdx.x == 0 && threadIdx.x < (unsigned) tail) {
        const int64_t idx = (n8 << 3) + threadIdx.x;
        out_f32[idx] = bf16_bits_to_f32((uint32_t) in_bf16[idx]);
    }
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 3. Fused ablate + post-RMSNorm + residual add (1 block of 256 threads per row)
// ================================================================================================

__global__ void __launch_bounds__(kThreads256) k_glimmer_post_ablate_rmsnorm_add(
    const float* __restrict__ sublayer_out,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ ablate_v,
    const float* __restrict__ ablate_s,
    int ablate_rank,
    float* __restrict__ residual,
    int dim,
    float post_eps
) {
    barbatos_pdl_wait();
    extern __shared__ float sh[];
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = dim >> 2;
    const float4* src = reinterpret_cast<const float4*>(sublayer_out + (size_t) row * (size_t) dim);
    float4* sm = reinterpret_cast<float4*>(sh);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 v = src[i];
        sm[i] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    // Every thread owns its shared-memory slots exclusively, so only the dot reductions need
    // cross-thread communication.
    for (int r = 0; r < ablate_rank; ++r) {
        const float4* v4 = reinterpret_cast<const float4*>(ablate_v + (size_t) r * (size_t) dim);
        float d = 0.0f;
        for (int i = tid; i < n4; i += kThreads256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            d = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, d))));
        }
        const float dot = block_sum<8>(d, red, tid);
        const float s = ablate_s[r] * dot;
        ss = 0.0f;
        for (int i = tid; i < n4; i += kThreads256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            const float4 y = make_float4(a.x - s * b.x, a.y - s * b.y, a.z - s * b.z, a.w - s * b.w);
            sm[i] = y;
            ss = fmaf(y.x, y.x, ss);
            ss = fmaf(y.y, y.y, ss);
            ss = fmaf(y.z, y.z, ss);
            ss = fmaf(y.w, y.w, ss);
        }
    }
    const float total = block_sum<8>(ss, red, tid);
    const float inv = 1.0f / sqrtf(total / (float) dim + post_eps);
    float4* res = reinterpret_cast<float4*>(residual + (size_t) row * (size_t) dim);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 a = sm[i];
        const float4 wv = w4[i];
        float4 rv = res[i];
        rv.x += a.x * inv * wv.x;
        rv.y += a.y * inv * wv.y;
        rv.z += a.z * inv * wv.z;
        rv.w += a.w * inv * wv.w;
        res[i] = rv;
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads256) k_glimmer_post_ablate_rmsnorm_add_bf16(
    const uint16_t* __restrict__ sublayer_out_bf16,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ ablate_v,
    const float* __restrict__ ablate_s,
    int ablate_rank,
    float* __restrict__ residual,
    int dim,
    float post_eps
) {
    barbatos_pdl_wait();
    extern __shared__ float sh[];
    __shared__ float red[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n4 = dim >> 2;
    const uint2* src = reinterpret_cast<const uint2*>(sublayer_out_bf16 + (size_t) row * (size_t) dim);
    float4* sm = reinterpret_cast<float4*>(sh);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += kThreads256) {
        const uint2 raw = src[i];
        const float4 v = make_float4(
            bf16_bits_to_f32(raw.x & 0xffffu), bf16_bits_to_f32(raw.x >> 16),
            bf16_bits_to_f32(raw.y & 0xffffu), bf16_bits_to_f32(raw.y >> 16));
        sm[i] = v;
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    for (int r = 0; r < ablate_rank; ++r) {
        const float4* v4 = reinterpret_cast<const float4*>(ablate_v + (size_t) r * (size_t) dim);
        float d = 0.0f;
        for (int i = tid; i < n4; i += kThreads256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            d = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, d))));
        }
        const float dot = block_sum<8>(d, red, tid);
        const float s = ablate_s[r] * dot;
        ss = 0.0f;
        for (int i = tid; i < n4; i += kThreads256) {
            const float4 a = sm[i];
            const float4 b = v4[i];
            const float4 y = make_float4(a.x - s * b.x, a.y - s * b.y, a.z - s * b.z, a.w - s * b.w);
            sm[i] = y;
            ss = fmaf(y.x, y.x, ss);
            ss = fmaf(y.y, y.y, ss);
            ss = fmaf(y.z, y.z, ss);
            ss = fmaf(y.w, y.w, ss);
        }
    }
    const float total = block_sum<8>(ss, red, tid);
    const float inv = 1.0f / sqrtf(total / (float) dim + post_eps);
    float4* res = reinterpret_cast<float4*>(residual + (size_t) row * (size_t) dim);
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    for (int i = tid; i < n4; i += kThreads256) {
        const float4 a = sm[i];
        const float4 wv = w4[i];
        float4 rv = res[i];
        rv.x += a.x * inv * wv.x;
        rv.y += a.y * inv * wv.y;
        rv.z += a.z * inv * wv.z;
        rv.w += a.w * inv * wv.w;
        res[i] = rv;
    }
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 4. QK RMSNorm + RoPE + KV cache write (1 block of 128 threads per (row, head))
// ================================================================================================

// Stores one head held in `vals` (head_dim floats in shared memory) into a KV cache entry:
// BF16 (one thread per dim) or 72-byte QAD unit-scale NVFP4 (8 threads, one subblock each).
__device__ __forceinline__ void store_kv_head(
    const float* vals, uint8_t* entry, int head_dim, int kv_nvfp4, int tid
) {
    if (!kv_nvfp4) {
        if (tid < head_dim) {
            const __nv_bfloat16 b = __float2bfloat16(vals[tid]);
            reinterpret_cast<uint16_t*>(entry)[tid] = *reinterpret_cast<const uint16_t*>(&b);
        }
    } else if (tid < kKvNvfp4Subs) {
        kv_quant_sub16(vals + kKvNvfp4SubElems * tid, entry + tid, entry + 8 + 8 * tid);
    }
}

__global__ void __launch_bounds__(kThreads128) k_glimmer_qk_norm_rope_kv_write(
    float* __restrict__ q_inout,
    float* __restrict__ k_inout,
    const float* __restrict__ v_in,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    int n_head,
    int n_head_kv,
    int head_dim,
    float rms_eps,
    float qk_scale_factor,
    float rope_theta,
    int is_swa,
    int kv_cap,
    int kv_nvfp4
) {
    barbatos_pdl_wait();
    __shared__ float sh[128];
    __shared__ float red[4];
    const int row = blockIdx.x;
    const int hi = blockIdx.y;
    const int t = threadIdx.x;
    const int pos = positions[row];
    const int half = head_dim >> 1;

    if (hi < n_head) {
        // ---- Q head: weightless RMSNorm, * qk_scale_factor, RoPE ----
        float* y = q_inout + ((size_t) row * (size_t) n_head + (size_t) hi) * (size_t) head_dim;
        const float x = (t < head_dim) ? y[t] : 0.0f;
        const float ss = block_sum<4>(x * x, red, t);
        const float inv = 1.0f / sqrtf(ss / (float) head_dim + rms_eps);
        const float val = (t < head_dim) ? x * inv * qk_scale_factor : 0.0f;
        if (rope_theta > 0.0f) {
            sh[t] = val;
            __syncthreads();
            if (t < half) {
                const float v0 = sh[t];
                const float v1 = sh[t + half];
                const float ang = (float) pos * powf(rope_theta, -2.0f * (float) t / (float) head_dim);
                const float c = cosf(ang);
                const float s = sinf(ang);
                y[t] = v0 * c - v1 * s;
                y[t + half] = v1 * c + v0 * s;
            }
        } else if (t < head_dim) {
            y[t] = val;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // ---- K / V head ----
    const int kh = hi - n_head;
    const int slot = slot_ids[row];
    float* krow = k_inout + ((size_t) row * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
    const float xk = (t < head_dim) ? krow[t] : 0.0f;
    const float ss = block_sum<4>(xk * xk, red, t);
    const float inv = 1.0f / sqrtf(ss / (float) head_dim + rms_eps);
    float kval = (t < head_dim) ? xk * inv : 0.0f;
    if (rope_theta > 0.0f) {
        sh[t] = kval;
        __syncthreads();
        if (t < half) {
            const float v0 = sh[t];
            const float v1 = sh[t + half];
            const float ang = (float) pos * powf(rope_theta, -2.0f * (float) t / (float) head_dim);
            const float c = cosf(ang);
            const float s = sinf(ang);
            sh[t] = v0 * c - v1 * s;
            sh[t + half] = v1 * c + v0 * s;
        }
        __syncthreads();
        kval = sh[t];
    } else {
        sh[t] = kval;
        __syncthreads();
    }
    if (t < head_dim) krow[t] = kval;

    const size_t idx = is_swa ? (size_t) (pos % kv_cap) : (size_t) pos;
    const size_t entry_bytes = kv_nvfp4 ? (size_t) kKvNvfp4HeadBytes : (size_t) head_dim * 2u;
    const size_t entry = idx * (size_t) n_head_kv + (size_t) kh;
    uint8_t* kb = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
    uint8_t* vb = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));
    store_kv_head(sh, kb + entry * entry_bytes, head_dim, kv_nvfp4, t);
    __syncthreads();
    const float* vrow = v_in + ((size_t) row * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
    if (t < head_dim) sh[t] = vrow[t];
    __syncthreads();
    store_kv_head(sh, vb + entry * entry_bytes, head_dim, kv_nvfp4, t);
    barbatos_pdl_launch_dependents();
}

// Fused single-launch QKVG split + QK-norm + RoPE + KV write.
// Reads a row-major fused buffer [q | k | v | gate] from `qkvg` (F32 or BF16)
// and writes contiguous q_out / gate_out plus K/V into the slot caches.
template <bool kIsBf16>
__device__ __forceinline__ float qkvg_load(const void* row_base, size_t idx) {
    if constexpr (kIsBf16) {
        return bf16_bits_to_f32((uint32_t) reinterpret_cast<const uint16_t*>(row_base)[idx]);
    } else {
        return reinterpret_cast<const float*>(row_base)[idx];
    }
}

template <bool kIsBf16>
__global__ void __launch_bounds__(kThreads128) k_glimmer_split_qkvg_qk_norm_rope_kv_write(
    const void* __restrict__ qkvg,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    int n_head,
    int n_head_kv,
    int head_dim,
    float rms_eps,
    float qk_scale_factor,
    float rope_theta,
    int is_swa,
    int kv_cap,
    int kv_nvfp4
) {
    barbatos_pdl_wait();
    __shared__ float sh[128];
    __shared__ float red[4];
    const int row = blockIdx.x;
    const int hi = blockIdx.y;
    const int t = threadIdx.x;
    const int pos = positions[row];
    const int half = head_dim >> 1;
    const size_t q_dim = (size_t) n_head * (size_t) head_dim;
    const size_t kv_dim = (size_t) n_head_kv * (size_t) head_dim;
    const size_t row_stride = 2u * q_dim + 2u * kv_dim;
    const size_t elem_bytes = kIsBf16 ? 2u : 4u;
    const void* row_base = reinterpret_cast<const uint8_t*>(qkvg) +
                           (size_t) row * row_stride * elem_bytes;

    if (hi < n_head) {
        // ---- Q head: weightless RMSNorm, * qk_scale_factor, RoPE, then gate copy ----
        const size_t qoff = (size_t) hi * (size_t) head_dim;
        const float x = (t < head_dim) ? qkvg_load<kIsBf16>(row_base, qoff + (size_t) t) : 0.0f;
        const float ss = block_sum<4>(x * x, red, t);
        const float inv = 1.0f / sqrtf(ss / (float) head_dim + rms_eps);
        const float val = (t < head_dim) ? x * inv * qk_scale_factor : 0.0f;
        float* y = q_out + ((size_t) row * (size_t) n_head + (size_t) hi) * (size_t) head_dim;
        if (rope_theta > 0.0f) {
            sh[t] = val;
            __syncthreads();
            if (t < half) {
                const float v0 = sh[t];
                const float v1 = sh[t + half];
                const float ang = (float) pos * powf(rope_theta, -2.0f * (float) t / (float) head_dim);
                const float c = cosf(ang);
                const float s = sinf(ang);
                y[t] = v0 * c - v1 * s;
                y[t + half] = v1 * c + v0 * s;
            }
        } else if (t < head_dim) {
            y[t] = val;
        }
        // Copy this head's gate slice from the tail of the fused row.
        if (t < head_dim) {
            const size_t goff = q_dim + 2u * kv_dim + qoff + (size_t) t;
            gate_out[((size_t) row * (size_t) n_head + (size_t) hi) * (size_t) head_dim + (size_t) t] =
                qkvg_load<kIsBf16>(row_base, goff);
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // ---- K / V head ----
    const int kh = hi - n_head;
    const int slot = slot_ids[row];
    const size_t koff = q_dim + (size_t) kh * (size_t) head_dim;
    const size_t voff = q_dim + kv_dim + (size_t) kh * (size_t) head_dim;
    const float xk = (t < head_dim) ? qkvg_load<kIsBf16>(row_base, koff + (size_t) t) : 0.0f;
    const float ss = block_sum<4>(xk * xk, red, t);
    const float inv = 1.0f / sqrtf(ss / (float) head_dim + rms_eps);
    float kval = (t < head_dim) ? xk * inv : 0.0f;
    if (rope_theta > 0.0f) {
        sh[t] = kval;
        __syncthreads();
        if (t < half) {
            const float v0 = sh[t];
            const float v1 = sh[t + half];
            const float ang = (float) pos * powf(rope_theta, -2.0f * (float) t / (float) head_dim);
            const float c = cosf(ang);
            const float s = sinf(ang);
            sh[t] = v0 * c - v1 * s;
            sh[t + half] = v1 * c + v0 * s;
        }
        __syncthreads();
    } else {
        sh[t] = kval;
        __syncthreads();
    }

    const size_t idx = is_swa ? (size_t) (pos % kv_cap) : (size_t) pos;
    const size_t entry_bytes = kv_nvfp4 ? (size_t) kKvNvfp4HeadBytes : (size_t) head_dim * 2u;
    const size_t entry = idx * (size_t) n_head_kv + (size_t) kh;
    uint8_t* kb = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
    uint8_t* vb = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));
    store_kv_head(sh, kb + entry * entry_bytes, head_dim, kv_nvfp4, t);
    __syncthreads();
    if (t < head_dim) sh[t] = qkvg_load<kIsBf16>(row_base, voff + (size_t) t);
    __syncthreads();
    store_kv_head(sh, vb + entry * entry_bytes, head_dim, kv_nvfp4, t);
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 5a. Causal GQA attention + sigmoid gate, prefill path
//     Grid (rows, n_head_kv), 512 threads = 16 warps (1 warp = 1 Q head of the GQA group).
//     K/V chunks (16 positions) are staged double-buffered in FP32 shared memory (32 KB total)
//     with coalesced 128-bit prefetch loads overlapped against compute; each warp processes 4
//     KV positions in parallel across quarter-warps (8 lanes x 16 dims) with strict FP32
//     two-pass chunk softmax and a single 4-way merge at the end.
//     NVFP4 KV is decoded on the staging path with SM 12.0 hardware FP4->FP16x2 conversion
//     from coalesced 8-byte code loads + UE4M3 scale bytes, then written as FP32 to SMEM.
// ================================================================================================

template <bool kNvfp4>
__global__ void __launch_bounds__(kAttnThreads, 2) k_glimmer_gqa_attn_prefill(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int is_swa,
    int sliding_window,
    int kv_cap
) {
    barbatos_pdl_wait();
    __shared__ float sh_k[2][kChunkPre * kHeadDim];
    __shared__ float sh_v[2][kChunkPre * kHeadDim];

    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int gqa = n_head / n_head_kv;
    const int h = kh * gqa + warp;
    const bool active = warp < gqa;
    (void) head_dim;

    const int pos = positions[row];
    const int slot = slot_ids[row];
    const int start = is_swa ? max(0, pos - sliding_window + 1) : 0;
    const int len = pos - start + 1;
    const uint8_t* kptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
    const uint8_t* vptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));

    const int sb0 = (sub * 4) >> 4;
    const int rbase = (sub * 4) & 15;
    float4 qv[4];
    qv[0] = qv[1] = qv[2] = qv[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float* qrow = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) kHeadDim;
        gqa_load_q<kNvfp4>(qrow, attn_scale, sub, sb0, rbase, qv);
    }
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc[4];
    acc[0] = acc[1] = acc[2] = acc[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint4 pf_bf = make_uint4(0, 0, 0, 0);
    uint2 pf_codes = make_uint2(0, 0);
    uint32_t pf_sc = 0;

    const int nchunks = (len + kChunkPre - 1) / kChunkPre;
    if (len > 0) {
        const int npos0 = min(kChunkPre, len);
        gqa_prefetch_chunk<kNvfp4>(kptr, vptr, start, npos0, is_swa, kv_cap, n_head_kv, kh, tid,
                                   pf_bf, pf_codes, pf_sc);
        gqa_store_chunk<kNvfp4>(sh_k[0], sh_v[0], tid, pf_bf, pf_codes, pf_sc);
    }
    __syncthreads();

    int cur = 0;
    for (int c = 0; c < nchunks; ++c) {
        const int base = start + c * kChunkPre;
        const int npos = min(kChunkPre, pos - base + 1);
        const int nxt = cur ^ 1;
        if (c + 1 < nchunks) {
            const int nbase = base + kChunkPre;
            const int nnpos = min(kChunkPre, pos - nbase + 1);
            gqa_prefetch_chunk<kNvfp4>(kptr, vptr, nbase, nnpos, is_swa, kv_cap, n_head_kv, kh, tid,
                                       pf_bf, pf_codes, pf_sc);
        }
        if (active) {
            gqa_chunk_update<kNvfp4>(sh_k[cur], sh_v[cur], qv, npos, g, sub, m, l, acc);
        }
        if (c + 1 < nchunks) {
            gqa_store_chunk<kNvfp4>(sh_k[nxt], sh_v[nxt], tid, pf_bf, pf_codes, pf_sc);
        }
        __syncthreads();
        cur = nxt;
    }

    if (active) {
        gqa_merge_quarters(m, l, acc);
        if (g == 0) {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const size_t head_off = ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) kHeadDim;
            gqa_store_out<kNvfp4>(gate, out, head_off, inv_l, sub, sb0, rbase, acc);
        }
    }
}

// ================================================================================================
// 5b. Causal GQA attention + sigmoid gate, decode / short-batch path (FlashDecoding)
//     Grid (rows, n_head), 256 threads = 8 warps tiling the KV range; partials merged in smem.
// ================================================================================================

__global__ void __launch_bounds__(kDecThreads) k_glimmer_gqa_attn_decode(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int is_swa,
    int sliding_window,
    int kv_cap,
    int kv_nvfp4
) {
    barbatos_pdl_wait();
    __shared__ float sm_acc[kDecWarps][kHeadDim];
    __shared__ float sm_m[kDecWarps];
    __shared__ float sm_l[kDecWarps];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_head_kv;
    const int kh = h / gqa;
    const int pos = positions[row];
    const int slot = slot_ids[row];
    const int start = is_swa ? max(0, pos - sliding_window + 1) : 0;
    const uint8_t* kptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
    const uint8_t* vptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));

    const float4 raw = *reinterpret_cast<const float4*>(
        q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) head_dim + lane * 4);
    const float4 qv = make_float4(raw.x * attn_scale, raw.y * attn_scale, raw.z * attn_scale, raw.w * attn_scale);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = start + warp; t <= pos; t += kDecWarps) {
        const size_t idx = is_swa ? (size_t) (t % kv_cap) : (size_t) t;
        const size_t entry = idx * (size_t) n_head_kv + (size_t) kh;
        float4 kv;
        float4 vv;
        if (kv_nvfp4) {
            kv = kv_nvfp4_load4(kptr + entry * (size_t) kKvNvfp4HeadBytes, lane);
            vv = kv_nvfp4_load4(vptr + entry * (size_t) kKvNvfp4HeadBytes, lane);
        } else {
            kv = kv_bf16_load4(reinterpret_cast<const uint16_t*>(kptr) + entry * (size_t) head_dim, lane);
            vv = kv_bf16_load4(reinterpret_cast<const uint16_t*>(vptr) + entry * (size_t) head_dim, lane);
        }
        const float s = warp_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        if (s > m) {
            const float alpha = (l > 0.0f) ? expf(m - s) : 0.0f;
            l = l * alpha + 1.0f;
            acc.x = fmaf(acc.x, alpha, vv.x);
            acc.y = fmaf(acc.y, alpha, vv.y);
            acc.z = fmaf(acc.z, alpha, vv.z);
            acc.w = fmaf(acc.w, alpha, vv.w);
            m = s;
        } else {
            const float e = expf(s - m);
            l += e;
            acc.x = fmaf(e, vv.x, acc.x);
            acc.y = fmaf(e, vv.y, acc.y);
            acc.z = fmaf(e, vv.z, acc.z);
            acc.w = fmaf(e, vv.w, acc.w);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = acc;
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDecWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kDecWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float coeff = expf(sm_m[w] - mg);
                lg += sm_l[w] * coeff;
                const float4 a = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o.x = fmaf(coeff, a.x, o.x);
                o.y = fmaf(coeff, a.y, o.y);
                o.z = fmaf(coeff, a.z, o.z);
                o.w = fmaf(coeff, a.w, o.w);
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const size_t goff = ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) head_dim + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
        const float4 res = make_float4(
            o.x * inv_l * sigmoidf_strict(gv.x),
            o.y * inv_l * sigmoidf_strict(gv.y),
            o.z * inv_l * sigmoidf_strict(gv.z),
            o.w * inv_l * sigmoidf_strict(gv.w));
        barbatos_pdl_launch_dependents();
        *reinterpret_cast<float4*>(out + goff) = res;
    }
}

// ================================================================================================
// 5c. BF16 decode path with 128-bit (uint4) KV loads.
//     Two half-warps per warp process two distinct KV positions in lockstep:
//     each of 16 lanes owns 8 dims (1 uint4 load = 8 BF16 values) so a warp
//     issues one 128-bit load per K/V instead of two 64-bit loads, and tiles
//     16 KV positions per block-level step (vs 8 in the scalar decode kernel).
// ================================================================================================

__global__ void __launch_bounds__(kDecThreads) k_glimmer_gqa_attn_decode_bf16_vec(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int is_swa,
    int sliding_window,
    int kv_cap
) {
    barbatos_pdl_wait();
    constexpr int kHalfWarps = kDecWarps * 2;
    __shared__ float sm_acc[kHalfWarps][kHeadDim];
    __shared__ float sm_m[kHalfWarps];
    __shared__ float sm_l[kHalfWarps];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int hlane = lane & 15;
    const int hw = warp * 2 + half;
    const int gqa = n_head / n_head_kv;
    const int kh = h / gqa;
    const int pos = positions[row];
    const int slot = slot_ids[row];
    const int start = is_swa ? max(0, pos - sliding_window + 1) : 0;
    const int len = max(0, pos - start + 1);
    const uint16_t* kptr = reinterpret_cast<const uint16_t*>(
        static_cast<uintptr_t>(slot_k_ptrs[slot]));
    const uint16_t* vptr = reinterpret_cast<const uint16_t*>(
        static_cast<uintptr_t>(slot_v_ptrs[slot]));

    const float* qrow = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) head_dim;
    const float4 q0 = *reinterpret_cast<const float4*>(qrow + hlane * 8);
    const float4 q1 = *reinterpret_cast<const float4*>(qrow + hlane * 8 + 4);
    const float q8[8] = {
        q0.x * attn_scale, q0.y * attn_scale, q0.z * attn_scale, q0.w * attn_scale,
        q1.x * attn_scale, q1.y * attn_scale, q1.z * attn_scale, q1.w * attn_scale};

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Uniform warp iteration count (both half-warps run the same number of steps
    // so __shfl_xor_sync in warp_sum16 is always fully converged).
    const int wbase = 2 * warp;
    const int count = (len > wbase) ? ((len - 1 - wbase) / kHalfWarps + 1) : 0;
    for (int it = 0; it < count; ++it) {
        const int t = start + wbase + half + it * kHalfWarps;
        const bool valid = (t <= pos);
        const int tt = valid ? t : pos;
        const size_t idx = is_swa ? (size_t) (tt % kv_cap) : (size_t) tt;
        const size_t entry = idx * (size_t) n_head_kv + (size_t) kh;
        const uint4 rk = *reinterpret_cast<const uint4*>(
            kptr + entry * (size_t) head_dim + (size_t) hlane * 8);
        const uint4 rv = *reinterpret_cast<const uint4*>(
            vptr + entry * (size_t) head_dim + (size_t) hlane * 8);
        float k8[8];
        float v8[8];
        unpack_bf16x8(rk, k8);
        unpack_bf16x8(rv, v8);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = fmaf(q8[j], k8[j], d);
        const float s = warp_sum16(d);
        if (valid) {
            if (s > m) {
                const float alpha = (l > 0.0f) ? expf(m - s) : 0.0f;
                l = l * alpha + 1.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(acc[j], alpha, v8[j]);
                m = s;
            } else {
                const float e = expf(s - m);
                l += e;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(e, v8[j], acc[j]);
            }
        }
    }

    if (hlane == 0) {
        sm_m[hw] = m;
        sm_l[hw] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[hw][hlane * 8]) =
        make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&sm_acc[hw][hlane * 8 + 4]) =
        make_float4(acc[4], acc[5], acc[6], acc[7]);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kHalfWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float coeff = expf(sm_m[w] - mg);
                lg += sm_l[w] * coeff;
                const float4 a = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o.x = fmaf(coeff, a.x, o.x);
                o.y = fmaf(coeff, a.y, o.y);
                o.z = fmaf(coeff, a.z, o.z);
                o.w = fmaf(coeff, a.w, o.w);
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const size_t goff = ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) head_dim + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
        const float4 res = make_float4(
            o.x * inv_l * sigmoidf_strict(gv.x),
            o.y * inv_l * sigmoidf_strict(gv.y),
            o.z * inv_l * sigmoidf_strict(gv.z),
            o.w * inv_l * sigmoidf_strict(gv.w));
        barbatos_pdl_launch_dependents();
        *reinterpret_cast<float4*>(out + goff) = res;
    }
}

// ================================================================================================
// 5d. FlashDecoding Split-K multi-SM GQA attention.
//     Grid (rows, n_head_kv, n_splits), 512 threads = 16 warps (1 warp per Q head).
//     Each CTA handles one contiguous KV slice for one (row, kv_head); K/V are
//     staged double-buffered in FP32 shared memory and shared by all Q heads of the KV group
//     (same quarter-warp/two-pass chunk compute as the prefill kernel).
//     Partial (m, l, o[128]) per (row, head, split) lands in split_scratch.
// ================================================================================================

template <bool kNvfp4>
__global__ void __launch_bounds__(kAttnThreads, 2) k_glimmer_gqa_attn_split(
    const float* __restrict__ q,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint64_t const* __restrict__ slot_k_ptrs,
    uint64_t const* __restrict__ slot_v_ptrs,
    float* __restrict__ split_scratch,
    int n_head,
    int n_head_kv,
    int head_dim,
    float attn_scale,
    int is_swa,
    int sliding_window,
    int kv_cap,
    int n_splits
) {
    barbatos_pdl_wait();
    __shared__ float sh_k[2][kChunkPre * kHeadDim];
    __shared__ float sh_v[2][kChunkPre * kHeadDim];

    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const int split = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int gqa = n_head / n_head_kv;
    const int h = kh * gqa + warp;
    const bool active = warp < gqa;
    (void) head_dim;

    const int pos = positions[row];
    const int slot = slot_ids[row];
    const int start = is_swa ? max(0, pos - sliding_window + 1) : 0;
    const int len = max(0, pos - start + 1);
    const int chunk_len = (len + n_splits - 1) / n_splits;
    const int lo = start + split * chunk_len;
    const int hi = min(pos + 1, lo + chunk_len);
    const int range = hi - lo;
    const uint8_t* kptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
    const uint8_t* vptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));

    const int sb0 = (sub * 4) >> 4;
    const int rbase = (sub * 4) & 15;
    float4 qv[4];
    qv[0] = qv[1] = qv[2] = qv[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float* qrow = q + ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) kHeadDim;
        gqa_load_q<kNvfp4>(qrow, attn_scale, sub, sb0, rbase, qv);
    }
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc[4];
    acc[0] = acc[1] = acc[2] = acc[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint4 pf_bf = make_uint4(0, 0, 0, 0);
    uint2 pf_codes = make_uint2(0, 0);
    uint32_t pf_sc = 0;

    const int nchunks = (range > 0) ? ((range + kChunkPre - 1) / kChunkPre) : 0;
    if (range > 0) {
        const int npos0 = min(kChunkPre, range);
        gqa_prefetch_chunk<kNvfp4>(kptr, vptr, lo, npos0, is_swa, kv_cap, n_head_kv, kh, tid,
                                   pf_bf, pf_codes, pf_sc);
        gqa_store_chunk<kNvfp4>(sh_k[0], sh_v[0], tid, pf_bf, pf_codes, pf_sc);
    }
    __syncthreads();

    int cur = 0;
    for (int c = 0; c < nchunks; ++c) {
        const int base = lo + c * kChunkPre;
        const int npos = min(kChunkPre, hi - base);
        const int nxt = cur ^ 1;
        if (c + 1 < nchunks) {
            const int nbase = base + kChunkPre;
            const int nnpos = min(kChunkPre, hi - nbase);
            gqa_prefetch_chunk<kNvfp4>(kptr, vptr, nbase, nnpos, is_swa, kv_cap, n_head_kv, kh, tid,
                                       pf_bf, pf_codes, pf_sc);
        }
        if (active) {
            gqa_chunk_update<kNvfp4>(sh_k[cur], sh_v[cur], qv, npos, g, sub, m, l, acc);
        }
        if (c + 1 < nchunks) {
            gqa_store_chunk<kNvfp4>(sh_k[nxt], sh_v[nxt], tid, pf_bf, pf_codes, pf_sc);
        }
        __syncthreads();
        cur = nxt;
    }

    if (active) {
        gqa_merge_quarters(m, l, acc);
        if (g == 0) {
            float* basep = split_scratch +
                ((((size_t) row * (size_t) n_head + (size_t) h) * (size_t) n_splits + (size_t) split) *
                 (size_t) kSplitPartialFloats);
            if (kNvfp4) {
                const int dim_base = 16 * sb0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int r = rbase + c;
                        const int dim = dim_base + 32 * k + (r >> 1) + ((r & 1) << 3);
                        const float a = c == 0 ? acc[k].x : (c == 1 ? acc[k].y : (c == 2 ? acc[k].z : acc[k].w));
                        basep[dim] = a;
                    }
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    *reinterpret_cast<float4*>(basep + sub * 4 + 32 * k) = acc[k];
                }
            }
            if (lane == 0) {
                basep[128] = m;
                basep[129] = l;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// Merge kernel for Split-K partials: one warp per (row, head), strict FP32.
__global__ void __launch_bounds__(kMergeThreads) k_glimmer_gqa_attn_split_merge(
    const float* __restrict__ gate,
    const float* __restrict__ split_scratch,
    float* __restrict__ out,
    int rows,
    int n_head,
    int head_dim,
    int n_splits
) {
    barbatos_pdl_wait();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t total = (size_t) rows * (size_t) n_head;
    const size_t idx = (size_t) blockIdx.x * (size_t) kMergeWarps + (size_t) warp;
    if (idx >= total) return;
    const int row = (int) (idx / (size_t) n_head);
    const int h = (int) (idx % (size_t) n_head);
    const float* base0 = split_scratch + idx * (size_t) n_splits * (size_t) kSplitPartialFloats;

    float mg = -INFINITY;
    float lg = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        const float* p = base0 + (size_t) s * (size_t) kSplitPartialFloats;
        const float ms = p[128];
        const float ls = p[129];
        if (ls > 0.0f) {
            const float4 a = *reinterpret_cast<const float4*>(p + lane * 4);
            if (ms > mg) {
                const float alpha = (lg > 0.0f) ? expf(mg - ms) : 0.0f;
                lg = lg * alpha + ls;
                o.x = fmaf(o.x, alpha, a.x);
                o.y = fmaf(o.y, alpha, a.y);
                o.z = fmaf(o.z, alpha, a.z);
                o.w = fmaf(o.w, alpha, a.w);
                mg = ms;
            } else {
                const float wgt = expf(ms - mg);
                lg += ls * wgt;
                o.x = fmaf(wgt, a.x, o.x);
                o.y = fmaf(wgt, a.y, o.y);
                o.z = fmaf(wgt, a.z, o.z);
                o.w = fmaf(wgt, a.w, o.w);
            }
        }
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const size_t goff = ((size_t) row * (size_t) n_head + (size_t) h) * (size_t) head_dim + lane * 4;
    const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
    const float4 res = make_float4(
        o.x * inv_l * sigmoidf_strict(gv.x),
        o.y * inv_l * sigmoidf_strict(gv.y),
        o.z * inv_l * sigmoidf_strict(gv.z),
        o.w * inv_l * sigmoidf_strict(gv.w));
    *reinterpret_cast<float4*>(out + goff) = res;
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 6. In-place logit softcap
// ================================================================================================

template <bool kCapped>
__global__ void __launch_bounds__(kThreads256) k_glimmer_softcap_vec4(
    float* __restrict__ v, int64_t n4, int n_tail, float mult, float cap
) {
    barbatos_pdl_wait();
    const int64_t stride = (int64_t) gridDim.x * kThreads256;
    float4* p4 = reinterpret_cast<float4*>(v);
    for (int64_t i = (int64_t) blockIdx.x * kThreads256 + threadIdx.x; i < n4; i += stride) {
        float4 x = p4[i];
        if (kCapped) {
            x.x = cap * tanhf((x.x * mult) / cap);
            x.y = cap * tanhf((x.y * mult) / cap);
            x.z = cap * tanhf((x.z * mult) / cap);
            x.w = cap * tanhf((x.w * mult) / cap);
        } else {
            x.x *= mult;
            x.y *= mult;
            x.z *= mult;
            x.w *= mult;
        }
        p4[i] = x;
    }
    if (n_tail > 0 && blockIdx.x == 0 && threadIdx.x < (unsigned) n_tail) {
        float* p = v + n4 * 4 + threadIdx.x;
        const float x = *p;
        *p = kCapped ? cap * tanhf((x * mult) / cap) : x * mult;
    }
    barbatos_pdl_launch_dependents();
}

template <bool kCapped>
__global__ void __launch_bounds__(kThreads256) k_glimmer_softcap_scalar(
    float* __restrict__ v, int64_t n, float mult, float cap
) {
    barbatos_pdl_wait();
    const int64_t stride = (int64_t) gridDim.x * kThreads256;
    for (int64_t i = (int64_t) blockIdx.x * kThreads256 + threadIdx.x; i < n; i += stride) {
        const float x = v[i];
        v[i] = kCapped ? cap * tanhf((x * mult) / cap) : x * mult;
    }
    barbatos_pdl_launch_dependents();
}

// ================================================================================================
// 7. Greedy argmax (1 block of 256 threads per row, smallest-index tie break)
// ================================================================================================

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return (v > bv) || (v == bv && i < bi);
}

__global__ void __launch_bounds__(kThreads256) k_glimmer_argmax(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, int n_vocab
) {
    barbatos_pdl_wait();
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* p = logits + (size_t) row * (size_t) n_vocab;
    float best = -INFINITY;
    int best_i = 0;
    if (aligned16(p)) {
        const int n4 = n_vocab >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(p);
        for (int i = tid; i < n4; i += kThreads256) {
            const float4 x = p4[i];
            const int i0 = i << 2;
            if (x.x > best) { best = x.x; best_i = i0; }
            if (x.y > best) { best = x.y; best_i = i0 + 1; }
            if (x.z > best) { best = x.z; best_i = i0 + 2; }
            if (x.w > best) { best = x.w; best_i = i0 + 3; }
        }
        const int ntail = n_vocab & 3;
        if (tid < ntail) {
            const int i = (n4 << 2) + tid;
            const float x = p[i];
            if (x > best) { best = x; best_i = i; }
        }
    } else {
        for (int i = tid; i < n_vocab; i += kThreads256) {
            const float x = p[i];
            if (x > best) { best = x; best_i = i; }
        }
    }
    // warp reduce with index tie break
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, m);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (argmax_better(ov, oi, best, best_i)) { best = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int bi = sm_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (argmax_better(sm_v[w], sm_i[w], bv, bi)) { bv = sm_v[w]; bi = sm_i[w]; }
        }
        out_ids[row] = bi;
        barbatos_pdl_launch_dependents();
    }
}

// ================================================================================================
// 7b. Fused logit softcap + argmax/top-k/top-p sample (read-only logits; BF16 or F32 input)
// ================================================================================================

// Binary-compatible with BarbatosTopKpParams (32 bytes, 16-byte aligned, one per row when
// params[0].per_row != 0). A NULL params pointer means greedy argmax.
struct GlimmerSampleParamsGpu {
    float inv_temp;
    float min_p;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint32_t per_row;
    uint32_t pad;
};

__device__ __forceinline__ float gl_gumbel_from_u64(uint64_t z) {
    int lz = __clzll(z);
    if (lz > 41) lz = 41;
    const uint32_t m = (uint32_t)((z >> (41 - lz)) & 0x7FFFFFu);
    const float v = ldexpf((float)m + 0.5f, -(23 + lz));
    const float e = (v < 0.5f) ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__device__ __forceinline__ float gl_softcap_elem(float x, float mult, float cap) {
    return (cap > 0.0f) ? cap * tanhf((x * mult) / cap) : x * mult;
}

// Streams one row through `fn(idx, softcapped_value)` in index order (vectorized 128-bit loads
// when the row pointer is 16-byte aligned). Read-only: never touches global memory.
template <bool kBF16, typename Fn>
__device__ __forceinline__ void gl_sampler_pass(
    const void* row, int32_t vocab, float mult, float cap, int tid, Fn&& fn
) {
    auto emit = [&](int idx, float x) { fn(idx, gl_softcap_elem(x, mult, cap)); };
    if constexpr (kBF16) {
        const uint16_t* row16 = reinterpret_cast<const uint16_t*>(row);
        if (aligned16(row)) {
            const int32_t n8 = vocab >> 3;
            const uint4* row8 = reinterpret_cast<const uint4*>(row16);
            for (int32_t i = tid; i < n8; i += kThreads256) {
                const uint4 r = row8[i];
                float f[8];
                unpack_bf16x8(r, f);
                const int base = i << 3;
#pragma unroll
                for (int t = 0; t < 8; ++t) emit(base + t, f[t]);
            }
            const int32_t tail = vocab & 7;
            if (tid < tail) {
                const int idx = (n8 << 3) + tid;
                emit(idx, bf16_bits_to_f32((uint32_t) row16[idx]));
            }
        } else {
            for (int32_t i = tid; i < vocab; i += kThreads256) {
                emit(i, bf16_bits_to_f32((uint32_t) row16[i]));
            }
        }
    } else {
        const float* row32 = reinterpret_cast<const float*>(row);
        if (aligned16(row)) {
            const int32_t n4 = vocab >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row32);
            for (int32_t i = tid; i < n4; i += kThreads256) {
                const float4 v = row4[i];
                const int base = i << 2;
                emit(base, v.x);
                emit(base + 1, v.y);
                emit(base + 2, v.z);
                emit(base + 3, v.w);
            }
            const int32_t tail = vocab & 3;
            if (tid < tail) {
                const int idx = (n4 << 2) + tid;
                emit(idx, row32[idx]);
            }
        } else {
            for (int32_t i = tid; i < vocab; i += kThreads256) emit(i, row32[i]);
        }
    }
}

template <bool kBF16>
__global__ void __launch_bounds__(kThreads256) k_glimmer_softcap_and_sample(
    const void* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t rows,
    int32_t n_vocab,
    float mult,
    float cap,
    const GlimmerSampleParamsGpu* __restrict__ params
) {
    barbatos_pdl_wait();
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= rows) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const void* row = nullptr;
    if constexpr (kBF16) {
        row = reinterpret_cast<const uint16_t*>(logits) + (size_t) r * (size_t) n_vocab;
    } else {
        row = reinterpret_cast<const float*>(logits) + (size_t) r * (size_t) n_vocab;
    }
    const GlimmerSampleParamsGpu* pr =
        params ? ((params[0].per_row != 0) ? (params + r) : params) : nullptr;
    const float inv_temp = pr ? pr->inv_temp : 0.0f;
    const int32_t top_k = pr ? pr->top_k : 0;
    const bool greedy = (!pr) || (inv_temp <= 0.0f) || (top_k == 1);

    // Pass 1: softcapped row max + greedy argmax (exact tanhf in registers; smallest-index tie).
    float best = -INFINITY;
    int32_t best_i = 0;
    gl_sampler_pass<kBF16>(row, n_vocab, mult, cap, tid, [&](int idx, float s) {
        if (s > best) { best = s; best_i = idx; }
    });
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (argmax_better(ov, oi, best, best_i)) { best = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (argmax_better(sm_v[w], sm_i[w], fv, fi)) { fv = sm_v[w]; fi = sm_i[w]; }
        }
        sm_v[0] = fv;
        sm_i[0] = fi;
    }
    __syncthreads();
    const float row_max = sm_v[0];
    const int32_t argmax_id = sm_i[0];

    if (greedy) {
        if (tid == 0) out_ids[r] = argmax_id;
        barbatos_pdl_launch_dependents();
        return;
    }

    const float min_p = pr->min_p;
    const float top_p = pr->top_p;
    const float min_p_thresh = (min_p >= 1.0f)
        ? row_max
        : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
    const uint64_t base_seed = pr->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);
    const int32_t eff_k = (top_k > 0)
        ? min(top_k, 64)
        : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);

    if (eff_k == 0) {
        // Pure temperature + min_p: exact single-pass Gumbel-Max (matches sample_topkp_f32).
        float s_best_v = -INFINITY;
        int32_t s_best_i = argmax_id;
        gl_sampler_pass<kBF16>(row, n_vocab, mult, cap, tid, [&](int idx, float sc) {
            if (sc >= min_p_thresh) {
                uint64_t z = base_seed + (uint64_t) idx * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gl_gumbel_from_u64(z);
                const float v = fmaf(sc - row_max, inv_temp, g);
                if (v > s_best_v) { s_best_v = v; s_best_i = idx; }
            }
        });
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
            if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
                s_best_v = ov;
                s_best_i = oi;
            }
        }
        // Every thread must have read row_max / argmax_id before sm_v[0] / sm_i[0] are reused.
        __syncthreads();
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = s_best_v;
            sm_i[tid >> 5] = s_best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                    fv = sm_v[w];
                    fi = sm_i[w];
                }
            }
            out_ids[r] = fi;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // Exact top_k (<=64) + min_p + top_p nucleus filter in SMEM (same candidate window,
    // selection, __expf softmax and RNG as sample_topkp_f32).
    __shared__ float s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ int32_t s_hist[64];
    __shared__ int32_t s_cnt;
    __shared__ float s_thresh2;
    __shared__ float s_topk_v[64];
    __shared__ int32_t s_topk_i[64];

    if (tid == 0) {
        s_cv[0] = row_max;
        s_ci[0] = argmax_id;
        s_cnt = 1;
    }
    if (tid < 64) s_hist[tid] = (tid == 0) ? 1 : 0;
    __syncthreads();

    const float window_thresh = fmaxf(min_p_thresh, row_max - 8.0f / inv_temp);
    gl_sampler_pass<kBF16>(row, n_vocab, mult, cap, tid, [&](int idx, float sc) {
        if (idx != argmax_id && sc >= window_thresh) {
            const int32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) {
                s_cv[slot] = sc;
                s_ci[slot] = idx;
            }
            const float diff = fmaxf(0.0f, (row_max - sc) * inv_temp);
            const int bin = min(63, (int)(diff * 8.0f));
            atomicAdd(&s_hist[bin], 1);
        }
    });
    __syncthreads();

    int32_t n_cand = s_cnt;
    // Thread 0 resets s_cnt below. A thread that read it late would skip the rescan.
    __syncthreads();
    if (n_cand > 512) {
        if (tid == 0) {
            int acc = 0;
            int cut_bin = 63;
            for (int b = 0; b < 64; ++b) {
                acc += s_hist[b];
                if (acc >= eff_k) { cut_bin = b; break; }
            }
            s_thresh2 = fmaxf(min_p_thresh, row_max - ((float)(cut_bin + 1) * 0.125f) / inv_temp);
            s_cv[0] = row_max;
            s_ci[0] = argmax_id;
            s_cnt = 1;
        }
        __syncthreads();
        const float th2 = s_thresh2;
        gl_sampler_pass<kBF16>(row, n_vocab, mult, cap, tid, [&](int idx, float sc) {
            if (idx != argmax_id && sc >= th2) {
                const int32_t slot = atomicAdd(&s_cnt, 1);
                if (slot < 512) {
                    s_cv[slot] = sc;
                    s_ci[slot] = idx;
                }
            }
        });
        __syncthreads();
        n_cand = min(s_cnt, 512);
    }
    if (n_cand <= 0) {
        if (tid == 0) out_ids[r] = argmax_id;
        barbatos_pdl_launch_dependents();
        return;
    }

    const int32_t k_take = min(eff_k, n_cand);
    for (int step = 0; step < k_take; ++step) {
        float lv = -INFINITY;
        int32_t li = -1;
        for (int idx = tid; idx < n_cand; idx += kThreads256) {
            const float v = s_cv[idx];
            if (v > lv || (v == lv && (li < 0 || s_ci[idx] < s_ci[li]))) {
                lv = v;
                li = idx;
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, li, m);
            if (ov > lv || (ov == lv && oi >= 0 && (li < 0 || s_ci[oi] < s_ci[li]))) {
                lv = ov;
                li = oi;
            }
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = lv;
            sm_i[tid >> 5] = li;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float wv = sm_v[w];
                const int32_t wi = sm_i[w];
                if (wv > fv || (wv == fv && wi >= 0 && (fi < 0 || s_ci[wi] < s_ci[fi]))) {
                    fv = wv;
                    fi = wi;
                }
            }
            if (fi >= 0) {
                s_topk_v[step] = fv;
                s_topk_i[step] = s_ci[fi];
                s_cv[fi] = -INFINITY;
            } else {
                s_topk_v[step] = -INFINITY;
                s_topk_i[step] = argmax_id;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float probs[64];
        float p_sum = 0.0f;
        for (int j = 0; j < k_take; ++j) {
            const float pj = (s_topk_v[j] > -1e30f)
                ? __expf((s_topk_v[j] - row_max) * inv_temp) : 0.0f;
            probs[j] = pj;
            p_sum += pj;
        }
        if (p_sum <= 0.0f) {
            out_ids[r] = argmax_id;
            barbatos_pdl_launch_dependents();
            return;
        }
        const float inv_sum = 1.0f / p_sum;
        int32_t n_keep = k_take;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            n_keep = 1;
            for (int j = 0; j < k_take; ++j) {
                cum += probs[j] * inv_sum;
                n_keep = j + 1;
                if (cum >= top_p) break;
            }
        }
        float keep_sum = 0.0f;
        for (int j = 0; j < n_keep; ++j) keep_sum += probs[j];
        uint64_t z = base_seed + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        const float u = ((float)((uint32_t)(z >> 41)) + 0.5f) * (1.0f / 8388608.0f);
        const float target = u * keep_sum;
        float acc = 0.0f;
        int32_t chosen = s_topk_i[0];
        for (int j = 0; j < n_keep; ++j) {
            acc += probs[j];
            if (acc >= target) {
                chosen = s_topk_i[j];
                break;
            }
        }
        out_ids[r] = chosen;
    }
    barbatos_pdl_launch_dependents();
}

// Sparse per-row presence/frequency penalty application in post-softcap logit space.
// Each CTA handles one row (<= max_per_row distinct generated token ids); rows with
// counts[r] <= 0 exit immediately so CUDA-Graph capture stays uniform and zero-overhead.
template <bool kBF16>
__global__ void __launch_bounds__(kThreads256) k_glimmer_apply_penalties(
    void* __restrict__ logits,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ penalties,
    int32_t rows,
    int32_t n_vocab,
    int32_t max_per_row,
    float mult,
    float cap
) {
    barbatos_pdl_wait();
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (r < rows) {
        const int32_t cnt = min(counts[r], max_per_row);
        if (cnt > 0) {
            const int64_t pbase = (int64_t) r * (int64_t) max_per_row;
            const float safe_mult = (mult != 0.0f) ? mult : 1.0f;
            for (int32_t i = tid; i < cnt; i += kThreads256) {
                const int32_t id = token_ids[pbase + i];
                if ((uint32_t) id >= (uint32_t) n_vocab) continue;
                const float pen = penalties[pbase + i];
                if (pen == 0.0f) continue;
                if constexpr (kBF16) {
                    uint16_t* row = reinterpret_cast<uint16_t*>(logits)
                        + (size_t) r * (size_t) n_vocab;
                    const float raw = __uint_as_float(((uint32_t) row[id]) << 16);
                    float sc = (cap > 0.0f)
                        ? (cap * tanhf((raw * safe_mult) / cap))
                        : (raw * safe_mult);
                    sc -= pen;
                    float new_raw;
                    if (cap > 0.0f) {
                        const float y = fminf(fmaxf(sc / cap, -0.9999f), 0.9999f);
                        new_raw = (atanhf(y) * cap) / safe_mult;
                    } else {
                        new_raw = sc / safe_mult;
                    }
                    row[id] = __bfloat16_as_ushort(__float2bfloat16(new_raw));
                } else {
                    float* row = reinterpret_cast<float*>(logits)
                        + (size_t) r * (size_t) n_vocab;
                    row[id] -= pen;
                }
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace glimmer

// ================================================================================================
// Extern "C" entry points
// ================================================================================================

using namespace glimmer;

static inline int32_t gl_launch_err() { return check_launch(); }

static inline int gl_split_count(int32_t rows, int32_t n_head_kv, int32_t max_splits) {
    const int64_t base = (int64_t) rows * (int64_t) n_head_kv;
    if (base <= 0 || max_splits <= 0) return 1;
    int64_t desired = ((int64_t) kSplitTargetCtas + base - 1) / base;
    if (desired < 1) desired = 1;
    if (desired > (int64_t) max_splits) desired = max_splits;
    if (desired > (int64_t) kSplitMaxHardCap) desired = kSplitMaxHardCap;
    return (int) desired;
}

// Shared dispatcher for the standard GQA prior to (and fallback from) Split-K.
// Chooses the per-(row, head) FlashDecoding kernel whenever the (row, kv_head)
// prefill grid would leave the 188 SMs underfilled (rows * n_head_kv < 188).
static inline cudaError_t gl_launch_gqa_standard(
    const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions,
    uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out,
    int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale,
    int32_t is_swa, int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4,
    cudaStream_t s
) {
    const int gqa = (int) (n_head / n_head_kv);
    const bool use_decode = ((int) rows <= kDecodeRowThreshold) || (gqa > kAttnWarps) ||
                            ((int64_t) rows * (int64_t) n_head_kv < 188);
    if (use_decode) {
        if (kv_nvfp4 == 0) {
            return barbatos_launch_pdl(
                k_glimmer_gqa_attn_decode_bf16_vec, dim3((unsigned) rows, (unsigned) n_head),
                dim3(kDecThreads), 0, s,
                q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
                (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
                (int) sliding_window, (int) kv_cap);
        }
        return barbatos_launch_pdl(
            k_glimmer_gqa_attn_decode, dim3((unsigned) rows, (unsigned) n_head),
            dim3(kDecThreads), 0, s,
            q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
            (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
            (int) sliding_window, (int) kv_cap, (int) kv_nvfp4);
    }
    if (kv_nvfp4) {
        return barbatos_launch_pdl(
            k_glimmer_gqa_attn_prefill<true>, dim3((unsigned) rows, (unsigned) n_head_kv),
            dim3(kAttnThreads), 0, s,
            q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
            (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
            (int) sliding_window, (int) kv_cap);
    }
    return barbatos_launch_pdl(
        k_glimmer_gqa_attn_prefill<false>, dim3((unsigned) rows, (unsigned) n_head_kv),
        dim3(kAttnThreads), 0, s,
        q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
        (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
        (int) sliding_window, (int) kv_cap);
}

extern "C" {

int32_t barbatos_glimmer_embed_rmsnorm_f32(
    const void* embd_nvfp4, float embd_gscale, const int32_t* token_ids, float* out_f32,
    int32_t rows, int32_t n_embd, int32_t n_vocab, float eps, void* stream
) {
    if (!embd_nvfp4 || !token_ids || !out_f32) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (n_embd <= 0 || (n_embd % kNvfp4BlockElems) != 0 || n_embd > kMaxRowSmemElems)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(out_f32)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_embed_rmsnorm, dim3((unsigned) rows), dim3(kThreads256),
        (size_t) n_embd * sizeof(float), to_stream(stream),
        reinterpret_cast<const uint8_t*>(embd_nvfp4), embd_gscale, token_ids, out_f32,
        (int) n_embd, eps);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_rmsnorm_f32(
    const float* x, const float* weight_f32, float* out, int32_t rows, int32_t dim, float eps,
    void* stream
) {
    if (!x || !weight_f32 || !out) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || dim <= 0 || (dim % 4) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(x) || !aligned16(weight_f32) || !aligned16(out)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_rmsnorm, dim3((unsigned) rows), dim3(kThreads256), 0, to_stream(stream),
        x, weight_f32, out, (int) dim, eps);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_bf16_to_f32(
    const uint16_t* in_bf16, float* out_f32, int64_t n, void* stream
) {
    if (n < 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (!in_bf16 || !out_f32) return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(in_bf16) || !aligned16(out_f32)) return BARBATOS_GLIMMER_ERR_ARG;
    if (n == 0) return BARBATOS_GLIMMER_OK;
    const int64_t n8 = n >> 3;
    const unsigned blocks = (unsigned) ((n8 + kThreads256 - 1) / kThreads256);
    const unsigned grid = blocks < 1u ? 1u : (blocks > 65535u ? 65535u : blocks);
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_bf16_to_f32, dim3(grid), dim3(kThreads256), 0, to_stream(stream),
        in_bf16, out_f32, n);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_post_ablate_rmsnorm_add_f32(
    const float* sublayer_out, const float* post_norm_w, const float* ablate_v,
    const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim,
    float post_eps, void* stream
) {
    if (!sublayer_out || !post_norm_w || !residual_inout) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || dim <= 0 || (dim % 4) != 0 || dim > kMaxRowSmemElems)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (ablate_rank < 0 || ablate_rank > 2) return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(sublayer_out) || !aligned16(post_norm_w) || !aligned16(residual_inout))
        return BARBATOS_GLIMMER_ERR_ARG;
    const int rank = (ablate_rank > 0 && ablate_v && ablate_s) ? (int) ablate_rank : 0;
    if (rank > 0 && !aligned16(ablate_v)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_post_ablate_rmsnorm_add, dim3((unsigned) rows), dim3(kThreads256),
        (size_t) dim * sizeof(float), to_stream(stream),
        sublayer_out, post_norm_w, ablate_v, ablate_s, rank, residual_inout, (int) dim, post_eps);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
    const uint16_t* sublayer_out_bf16, const float* post_norm_w, const float* ablate_v,
    const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim,
    float post_eps, void* stream
) {
    if (!sublayer_out_bf16 || !post_norm_w || !residual_inout) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || dim <= 0 || (dim % 4) != 0 || dim > kMaxRowSmemElems)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (ablate_rank < 0 || ablate_rank > 2) return BARBATOS_GLIMMER_ERR_ARG;
    if (((reinterpret_cast<uintptr_t>(sublayer_out_bf16) & 7u) != 0) ||
        !aligned16(post_norm_w) || !aligned16(residual_inout))
        return BARBATOS_GLIMMER_ERR_ARG;
    const int rank = (ablate_rank > 0 && ablate_v && ablate_s) ? (int) ablate_rank : 0;
    if (rank > 0 && !aligned16(ablate_v)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_post_ablate_rmsnorm_add_bf16, dim3((unsigned) rows), dim3(kThreads256),
        (size_t) dim * sizeof(float), to_stream(stream),
        sublayer_out_bf16, post_norm_w, ablate_v, ablate_s, rank, residual_inout,
        (int) dim, post_eps);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_qk_norm_rope_kv_write_f32(
    float* q_inout, float* k_inout, const float* v_in, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps,
    float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4,
    void* stream
) {
    if (!q_inout || !k_inout || !v_in || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (head_dim <= 0 || head_dim > kHeadDim || (head_dim & 1) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (kv_nvfp4 != 0 && head_dim != kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    if (is_swa != 0 && kv_cap <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_qk_norm_rope_kv_write, dim3((unsigned) rows, (unsigned) (n_head + n_head_kv)),
        dim3(kThreads128), 0, to_stream(stream),
        q_inout, k_inout, v_in, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
        (int) n_head, (int) n_head_kv, (int) head_dim, rms_eps, qk_scale_factor, rope_theta,
        (int) is_swa, (int) kv_cap, (int) kv_nvfp4);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

static inline int32_t gl_split_qkvg_validate(
    const void* qkvg, const float* q_out, const float* gate_out, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, int32_t is_swa,
    int32_t kv_cap, int32_t kv_nvfp4
) {
    if (!qkvg || !q_out || !gate_out || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (head_dim <= 0 || head_dim > kHeadDim || (head_dim & 1) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (kv_nvfp4 != 0 && head_dim != kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    if (is_swa != 0 && kv_cap <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
    const float* qkvg_f32, float* q_out, float* gate_out, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps,
    float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4,
    void* stream
) {
    const int32_t v = gl_split_qkvg_validate(
        qkvg_f32, q_out, gate_out, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
        rows, n_head, n_head_kv, head_dim, is_swa, kv_cap, kv_nvfp4);
    if (v != BARBATOS_GLIMMER_OK) return v;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_split_qkvg_qk_norm_rope_kv_write<false>,
        dim3((unsigned) rows, (unsigned) (n_head + n_head_kv)), dim3(kThreads128), 0,
        to_stream(stream),
        reinterpret_cast<const void*>(qkvg_f32), q_out, gate_out, slot_ids, positions,
        slot_k_ptrs, slot_v_ptrs, (int) n_head, (int) n_head_kv, (int) head_dim,
        rms_eps, qk_scale_factor, rope_theta, (int) is_swa, (int) kv_cap, (int) kv_nvfp4);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
    const uint16_t* qkvg_bf16, float* q_out, float* gate_out, const int32_t* slot_ids,
    const int32_t* positions, uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs,
    int32_t rows, int32_t n_head, int32_t n_head_kv, int32_t head_dim, float rms_eps,
    float qk_scale_factor, float rope_theta, int32_t is_swa, int32_t kv_cap, int32_t kv_nvfp4,
    void* stream
) {
    const int32_t v = gl_split_qkvg_validate(
        qkvg_bf16, q_out, gate_out, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
        rows, n_head, n_head_kv, head_dim, is_swa, kv_cap, kv_nvfp4);
    if (v != BARBATOS_GLIMMER_OK) return v;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_split_qkvg_qk_norm_rope_kv_write<true>,
        dim3((unsigned) rows, (unsigned) (n_head + n_head_kv)), dim3(kThreads128), 0,
        to_stream(stream),
        reinterpret_cast<const void*>(qkvg_bf16), q_out, gate_out, slot_ids, positions,
        slot_k_ptrs, slot_v_ptrs, (int) n_head, (int) n_head_kv, (int) head_dim,
        rms_eps, qk_scale_factor, rope_theta, (int) is_swa, (int) kv_cap, (int) kv_nvfp4);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_gqa_attn_gate_f32(
    const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions,
    uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* stream
) {
    if (!q || !gate || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs || !out)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if ((n_head % n_head_kv) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (head_dim != kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(q) || !aligned16(gate) || !aligned16(out)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaStream_t s = to_stream(stream);
    const cudaError_t err = gl_launch_gqa_standard(
        q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
        rows, n_head, n_head_kv, head_dim, attn_scale, is_swa, sliding_window, kv_cap,
        kv_nvfp4, s);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_gqa_attn_gate_splitk_f32(
    const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions,
    uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4, void* split_scratch,
    int32_t max_splits, void* stream
) {
    if (!q || !gate || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs || !out)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0 || max_splits <= 0)
        return BARBATOS_GLIMMER_ERR_ARG;
    if ((n_head % n_head_kv) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (head_dim != kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return BARBATOS_GLIMMER_ERR_ARG;
    if (!aligned16(q) || !aligned16(gate) || !aligned16(out)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const int gqa = (int) (n_head / n_head_kv);
    const int n_splits = gl_split_count(rows, n_head_kv, max_splits);
    const cudaStream_t s = to_stream(stream);
    if (n_splits <= 1 || gqa > kAttnWarps) {
        const cudaError_t err = gl_launch_gqa_standard(
            q, gate, slot_ids, positions, slot_k_ptrs, slot_v_ptrs, out,
            rows, n_head, n_head_kv, head_dim, attn_scale, is_swa, sliding_window, kv_cap,
            kv_nvfp4, s);
        return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
    }
    if (!split_scratch || !aligned16(split_scratch)) return BARBATOS_GLIMMER_ERR_ARG;
    cudaError_t err;
    if (kv_nvfp4) {
        err = barbatos_launch_pdl(
            k_glimmer_gqa_attn_split<true>,
            dim3((unsigned) rows, (unsigned) n_head_kv, (unsigned) n_splits),
            dim3(kAttnThreads), 0, s,
            q, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
            reinterpret_cast<float*>(split_scratch),
            (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
            (int) sliding_window, (int) kv_cap, n_splits);
    } else {
        err = barbatos_launch_pdl(
            k_glimmer_gqa_attn_split<false>,
            dim3((unsigned) rows, (unsigned) n_head_kv, (unsigned) n_splits),
            dim3(kAttnThreads), 0, s,
            q, slot_ids, positions, slot_k_ptrs, slot_v_ptrs,
            reinterpret_cast<float*>(split_scratch),
            (int) n_head, (int) n_head_kv, (int) head_dim, attn_scale, (int) is_swa,
            (int) sliding_window, (int) kv_cap, n_splits);
    }
    if (err != cudaSuccess) return (int32_t) err;
    const size_t total_heads = (size_t) rows * (size_t) n_head;
    const unsigned mblocks = (unsigned) ((total_heads + kMergeWarps - 1) / kMergeWarps);
    err = barbatos_launch_pdl(
        k_glimmer_gqa_attn_split_merge, dim3(mblocks), dim3(kMergeThreads), 0, s,
        gate, reinterpret_cast<const float*>(split_scratch), out,
        (int) rows, (int) n_head, (int) head_dim, n_splits);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_logits_softcap_f32(
    float* logits_inout, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap,
    void* stream
) {
    if (!logits_inout) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const int64_t n = (int64_t) rows * (int64_t) n_vocab;
    const cudaStream_t s = to_stream(stream);
    const bool capped = softcap > 0.0f;
    const unsigned blocks = (unsigned) ((n + (int64_t) kThreads256 * 4 - 1) / ((int64_t) kThreads256 * 4));
    const unsigned grid = blocks < 1u ? 1u : (blocks > 65535u ? 65535u : blocks);
    cudaError_t err;
    if (aligned16(logits_inout)) {
        const int64_t n4 = n >> 2;
        const int tail = (int) (n & 3);
        if (capped) {
            err = barbatos_launch_pdl(k_glimmer_softcap_vec4<true>, dim3(grid), dim3(kThreads256), 0, s,
                                      logits_inout, n4, tail, output_multiplier, softcap);
        } else {
            err = barbatos_launch_pdl(k_glimmer_softcap_vec4<false>, dim3(grid), dim3(kThreads256), 0, s,
                                      logits_inout, n4, tail, output_multiplier, softcap);
        }
    } else {
        if (capped) {
            err = barbatos_launch_pdl(k_glimmer_softcap_scalar<true>, dim3(grid), dim3(kThreads256), 0, s,
                                      logits_inout, n, output_multiplier, softcap);
        } else {
            err = barbatos_launch_pdl(k_glimmer_softcap_scalar<false>, dim3(grid), dim3(kThreads256), 0, s,
                                      logits_inout, n, output_multiplier, softcap);
        }
    }
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_argmax_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab, void* stream
) {
    if (!logits || !out_ids) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_argmax, dim3((unsigned) rows), dim3(kThreads256), 0, to_stream(stream),
        logits, out_ids, (int) n_vocab);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

static inline int32_t gl_softcap_sample_validate(
    const void* logits, const int32_t* out_ids, int32_t rows, int32_t n_vocab,
    const void* sample_params_dev
) {
    if (!logits || !out_ids) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (sample_params_dev &&
        ((reinterpret_cast<uintptr_t>(sample_params_dev) & 15u) != 0)) {
        return BARBATOS_GLIMMER_ERR_ARG;
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_softcap_and_sample_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab,
    float output_multiplier, float softcap, const void* sample_params_dev, void* stream
) {
    const int32_t v = gl_softcap_sample_validate(
        logits, out_ids, rows, n_vocab, sample_params_dev);
    if (v != BARBATOS_GLIMMER_OK) return v;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_softcap_and_sample<false>, dim3((unsigned) rows), dim3(kThreads256), 0,
        to_stream(stream), logits, out_ids, rows, n_vocab, output_multiplier, softcap,
        reinterpret_cast<const GlimmerSampleParamsGpu*>(sample_params_dev));
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_softcap_and_sample_bf16(
    const void* logits_bf16, int32_t* out_ids, int32_t rows, int32_t n_vocab,
    float output_multiplier, float softcap, const void* sample_params_dev, void* stream
) {
    const int32_t v = gl_softcap_sample_validate(
        logits_bf16, out_ids, rows, n_vocab, sample_params_dev);
    if (v != BARBATOS_GLIMMER_OK) return v;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_softcap_and_sample<true>, dim3((unsigned) rows), dim3(kThreads256), 0,
        to_stream(stream), logits_bf16, out_ids, rows, n_vocab, output_multiplier, softcap,
        reinterpret_cast<const GlimmerSampleParamsGpu*>(sample_params_dev));
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_apply_penalties_bf16(
    void* logits_bf16, const int32_t* counts, const int32_t* token_ids, const float* penalties,
    int32_t rows, int32_t n_vocab, int32_t max_per_row, float output_multiplier, float softcap,
    void* stream
) {
    if (!logits_bf16 || !counts || !token_ids || !penalties) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0 || max_per_row <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_apply_penalties<true>, dim3((unsigned) rows), dim3(kThreads256), 0,
        to_stream(stream), logits_bf16, counts, token_ids, penalties, rows, n_vocab, max_per_row,
        output_multiplier, softcap);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

int32_t barbatos_glimmer_apply_penalties_f32(
    float* logits_f32, const int32_t* counts, const int32_t* token_ids, const float* penalties,
    int32_t rows, int32_t n_vocab, int32_t max_per_row, void* stream
) {
    if (!logits_f32 || !counts || !token_ids || !penalties) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0 || max_per_row <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const cudaError_t err = barbatos_launch_pdl(
        k_glimmer_apply_penalties<false>, dim3((unsigned) rows), dim3(kThreads256), 0,
        to_stream(stream), logits_f32, counts, token_ids, penalties, rows, n_vocab, max_per_row,
        1.0f, 0.0f);
    return err == cudaSuccess ? gl_launch_err() : (int32_t) err;
}

size_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(
    int32_t rows, int32_t n_ff, int32_t in_dim
) {
    if (rows <= 0 || n_ff <= 0 || in_dim <= 0 || (in_dim % kNvfp4BlockElems) != 0)
        return 0;
    const size_t per = (((size_t) rows * (size_t) n_ff * sizeof(float)) + 255u) & ~(size_t) 255u;
    const size_t gemm = barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim);
    return (per + gemm + 255u) & ~(size_t) 255u;
}

size_t barbatos_glimmer_kv_row_bytes(int32_t n_head_kv, int32_t head_dim, int32_t kv_nvfp4) {
    if (n_head_kv <= 0 || head_dim <= 0) return 0;
    if (kv_nvfp4 != 0) {
        if (head_dim != kHeadDim) return 0;
        return (size_t) n_head_kv * (size_t) kKvNvfp4HeadBytes;
    }
    return (size_t) n_head_kv * (size_t) head_dim * 2u;
}

size_t barbatos_glimmer_gqa_splitk_scratch_bytes(
    int32_t rows, int32_t n_head, int32_t max_splits
) {
    if (rows <= 0 || n_head <= 0 || max_splits <= 0) return 0;
    const size_t splits = (size_t) max_splits;
    const size_t partial = (size_t) kSplitPartialFloats * sizeof(float);
    const size_t heads = (size_t) rows * (size_t) n_head;
    // Overflow-safe bound: each factor is a positive int32 and partial==544.
    if (heads > (SIZE_MAX / partial) / splits) return 0;
    const size_t bytes = heads * splits * partial;
    if (bytes > SIZE_MAX - 255u) return 0;
    return (bytes + 255u) & ~(size_t) 255u;
}

int32_t barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32(
    const void* w_gate_nvfp4, float gs_gate, const void* w_up_nvfp4, float gs_up,
    const float* x_f32, float* out_f32, int32_t rows, int32_t n_ff, int32_t in_dim,
    void* scratch, void* stream
) {
    if (!w_gate_nvfp4 || !w_up_nvfp4 || !x_f32 || !out_f32 || !scratch)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_ff <= 0 || in_dim <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if ((in_dim % kNvfp4BlockElems) != 0 || in_dim > 16384) return BARBATOS_GLIMMER_ERR_ARG;
    if ((reinterpret_cast<uintptr_t>(w_gate_nvfp4) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_up_nvfp4) & 3u) != 0)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const int64_t n_el64 = (int64_t) rows * (int64_t) n_ff;
    if (n_el64 > (int64_t) 0x7fffffff) return BARBATOS_GLIMMER_ERR_ARG;

    // scratch = [up_tmp: align256(rows * n_ff * 4)][qwen4 gemm scratch]
    // out_f32 holds the gate GEMM result and is then overwritten in place by SwiGLU.
    const size_t per = (((size_t) rows * (size_t) n_ff * sizeof(float)) + 255u) & ~(size_t) 255u;
    uint8_t* sc = reinterpret_cast<uint8_t*>(scratch);
    float* up_tmp = reinterpret_cast<float*>(sc);
    void* gemm_scratch = reinterpret_cast<void*>(sc + per);

    int32_t rc = barbatos_qwen4_nvfp4_dense_gemm_f32(
        w_up_nvfp4, gs_up, x_f32, up_tmp, rows, n_ff, in_dim, gemm_scratch, stream);
    if (rc != 0) return rc;
    rc = barbatos_qwen4_nvfp4_dense_gemm_f32(
        w_gate_nvfp4, gs_gate, x_f32, out_f32, rows, n_ff, in_dim, gemm_scratch, stream);
    if (rc != 0) return rc;
    // silu(gate) * up, in place on the gate buffer (each element is read before it is written).
    rc = barbatos_qwen4_nvfp4_dense_swiglu_f32(
        out_f32, up_tmp, out_f32, (int32_t) n_el64, stream);
    return rc;
}

}  // extern "C"

// ================================================================================================
// 9. Host-CPU reference helpers (compiled by both nvcc-host and plain g++)
// ================================================================================================

#else   // !__CUDACC__ (host-only translation unit: the extern "C" host helpers below are defined
        // unconditionally after this section, so compile the whole file with either compiler.)

#endif  // __CUDACC__

// ---- Host reference implementations (available in both CUDA and host-only builds) -------------

static int32_t gl_host_validate_common(int32_t rows, int32_t dim, int32_t ablate_rank) {
    if (rows < 0 || dim <= 0 || (dim % 4) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (ablate_rank < 0 || ablate_rank > 2) return BARBATOS_GLIMMER_ERR_ARG;
    return BARBATOS_GLIMMER_OK;
}

extern "C" {

int32_t barbatos_glimmer_host_post_ablate_rmsnorm_add_f32(
    const float* sublayer_out, const float* post_norm_w, const float* ablate_v,
    const float* ablate_s, int32_t ablate_rank, float* residual_inout, int32_t rows, int32_t dim,
    float post_eps
) {
    if (!sublayer_out || !post_norm_w || !residual_inout) return BARBATOS_GLIMMER_ERR_ARG;
    if (gl_host_validate_common(rows, dim, ablate_rank) != BARBATOS_GLIMMER_OK)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const int rank = (ablate_rank > 0 && ablate_v && ablate_s) ? (int) ablate_rank : 0;
    std::vector<float> y((size_t) dim);
    for (int32_t r = 0; r < rows; ++r) {
        const float* src = sublayer_out + (size_t) r * (size_t) dim;
        float* res = residual_inout + (size_t) r * (size_t) dim;
        for (int j = 0; j < dim; ++j) y[(size_t) j] = src[j];
        for (int rr = 0; rr < rank; ++rr) {
            const float* v = ablate_v + (size_t) rr * (size_t) dim;
            float d = 0.0f;
            for (int j = 0; j < dim; ++j) d = std::fmaf(v[j], y[(size_t) j], d);
            const float s = ablate_s[rr] * d;
            for (int j = 0; j < dim; ++j) y[(size_t) j] -= s * v[j];
        }
        float ss = 0.0f;
        for (int j = 0; j < dim; ++j) ss = std::fmaf(y[(size_t) j], y[(size_t) j], ss);
        const float inv = 1.0f / std::sqrt(ss / (float) dim + post_eps);
        for (int j = 0; j < dim; ++j) res[j] += y[(size_t) j] * inv * post_norm_w[j];
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_embed_rmsnorm_f32(
    const void* embd_nvfp4, float embd_gscale, const int32_t* token_ids, float* out_f32,
    int32_t rows, int32_t n_embd, int32_t n_vocab, float eps
) {
    if (!embd_nvfp4 || !token_ids || !out_f32) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (n_embd <= 0 || (n_embd % glimmer::kNvfp4BlockElems) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const uint8_t* embd = reinterpret_cast<const uint8_t*>(embd_nvfp4);
    const int nblocks = n_embd / glimmer::kNvfp4BlockElems;
    std::vector<float> y((size_t) n_embd);
    for (int32_t r = 0; r < rows; ++r) {
        const int tok = token_ids[r];
        const uint8_t* base = embd + (size_t) tok * (size_t) nblocks * (size_t) glimmer::kNvfp4BlockBytes;
        float ss = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* blk = base + (size_t) b * (size_t) glimmer::kNvfp4BlockBytes;
            for (int sb = 0; sb < 4; ++sb) {
                float* d = y.data() + (size_t) b * 64 + (size_t) sb * 16;
                glimmer::nvfp4_sub16_decode(blk, sb, embd_gscale, d);
                for (int j = 0; j < 16; ++j) ss = std::fmaf(d[j], d[j], ss);
            }
        }
        const float inv = 1.0f / std::sqrt(ss / (float) n_embd + eps);
        float* o = out_f32 + (size_t) r * (size_t) n_embd;
        for (int j = 0; j < n_embd; ++j) o[j] = y[(size_t) j] * inv;
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_rmsnorm_f32(
    const float* x, const float* weight_f32, float* out, int32_t rows, int32_t dim, float eps
) {
    if (!x || !weight_f32 || !out) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || dim <= 0 || (dim % 4) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    for (int32_t r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * (size_t) dim;
        float* orow = out + (size_t) r * (size_t) dim;
        float ss = 0.0f;
        for (int j = 0; j < dim; ++j) ss = std::fmaf(xr[j], xr[j], ss);
        const float inv = 1.0f / std::sqrt(ss / (float) dim + eps);
        for (int j = 0; j < dim; ++j) orow[j] = xr[j] * inv * weight_f32[j];
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_gqa_attn_gate_f32(
    const float* q, const float* gate, const int32_t* slot_ids, const int32_t* positions,
    uint64_t const* slot_k_ptrs, uint64_t const* slot_v_ptrs, float* out, int32_t rows,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim, float attn_scale, int32_t is_swa,
    int32_t sliding_window, int32_t kv_cap, int32_t kv_nvfp4
) {
    if (!q || !gate || !slot_ids || !positions || !slot_k_ptrs || !slot_v_ptrs || !out)
        return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_head <= 0 || n_head_kv <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    if ((n_head % n_head_kv) != 0) return BARBATOS_GLIMMER_ERR_ARG;
    if (head_dim != glimmer::kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    if (is_swa != 0 && (sliding_window <= 0 || kv_cap <= 0)) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows == 0) return BARBATOS_GLIMMER_OK;
    const int gqa = (int) (n_head / n_head_kv);
    for (int32_t r = 0; r < rows; ++r) {
        const int pos = positions[r];
        const int slot = slot_ids[r];
        const int start = is_swa ? (pos - sliding_window + 1 > 0 ? pos - sliding_window + 1 : 0) : 0;
        const uint8_t* kbase =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_k_ptrs[slot]));
        const uint8_t* vbase =
            reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_v_ptrs[slot]));
        for (int h = 0; h < n_head; ++h) {
            const int kh = h / gqa;
            const float* qrow =
                q + ((size_t) r * (size_t) n_head + (size_t) h) * (size_t) head_dim;
            float m = -INFINITY;
            float l = 0.0f;
            float acc[128];
            for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;
            for (int t = start; t <= pos; ++t) {
                const size_t idx = is_swa ? (size_t) (t % kv_cap) : (size_t) t;
                const size_t entry = idx * (size_t) n_head_kv + (size_t) kh;
                float kv[128];
                float vv[128];
                if (kv_nvfp4) {
                    const uint8_t* kp = kbase + entry * (size_t) glimmer::kKvNvfp4HeadBytes;
                    const uint8_t* vp = vbase + entry * (size_t) glimmer::kKvNvfp4HeadBytes;
                    for (int d = 0; d < head_dim; ++d) {
                        kv[d] = glimmer::kv_head_get_host(kp, d);
                        vv[d] = glimmer::kv_head_get_host(vp, d);
                    }
                } else {
                    const uint16_t* kp =
                        reinterpret_cast<const uint16_t*>(kbase) + entry * (size_t) head_dim;
                    const uint16_t* vp =
                        reinterpret_cast<const uint16_t*>(vbase) + entry * (size_t) head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        kv[d] = glimmer::bf16_bits_to_f32((uint32_t) kp[d]);
                        vv[d] = glimmer::bf16_bits_to_f32((uint32_t) vp[d]);
                    }
                }
                float s = 0.0f;
                for (int d = 0; d < head_dim; ++d) s = std::fmaf(qrow[d] * attn_scale, kv[d], s);
                if (s > m) {
                    const float alpha = (l > 0.0f) ? std::exp(m - s) : 0.0f;
                    l = l * alpha + 1.0f;
                    for (int d = 0; d < head_dim; ++d) acc[d] = std::fmaf(acc[d], alpha, vv[d]);
                    m = s;
                } else {
                    const float e = std::exp(s - m);
                    l += e;
                    for (int d = 0; d < head_dim; ++d) acc[d] = std::fmaf(e, vv[d], acc[d]);
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const float* grow =
                gate + ((size_t) r * (size_t) n_head + (size_t) h) * (size_t) head_dim;
            float* orow = out + ((size_t) r * (size_t) n_head + (size_t) h) * (size_t) head_dim;
            for (int d = 0; d < head_dim; ++d) {
                const float sig = 1.0f / (1.0f + std::exp(-grow[d]));
                orow[d] = acc[d] * inv_l * sig;
            }
        }
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_nvfp4_kv_encode_f32(
    const float* in_f32, void* out_bytes, int32_t n_head_kv, int32_t head_dim
) {
    if (!in_f32 || !out_bytes) return BARBATOS_GLIMMER_ERR_ARG;
    if (n_head_kv <= 0 || head_dim != glimmer::kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_bytes);
    for (int32_t h = 0; h < n_head_kv; ++h) {
        glimmer::kv_head_quant_host(
            in_f32 + (size_t) h * (size_t) head_dim,
            dst + (size_t) h * (size_t) glimmer::kKvNvfp4HeadBytes);
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_nvfp4_kv_roundtrip_f32(
    const float* in_f32, float* out_f32, int32_t n_head_kv, int32_t head_dim
) {
    if (!in_f32 || !out_f32) return BARBATOS_GLIMMER_ERR_ARG;
    if (n_head_kv <= 0 || head_dim != glimmer::kHeadDim) return BARBATOS_GLIMMER_ERR_ARG;
    std::vector<uint8_t> buf((size_t) n_head_kv * (size_t) glimmer::kKvNvfp4HeadBytes);
    const int32_t rc = barbatos_glimmer_host_nvfp4_kv_encode_f32(
        in_f32, buf.data(), n_head_kv, head_dim);
    if (rc != BARBATOS_GLIMMER_OK) return rc;
    for (int32_t h = 0; h < n_head_kv; ++h) {
        const uint8_t* hp = buf.data() + (size_t) h * (size_t) glimmer::kKvNvfp4HeadBytes;
        for (int d = 0; d < head_dim; ++d) {
            out_f32[(size_t) h * (size_t) head_dim + (size_t) d] = glimmer::kv_head_get_host(hp, d);
        }
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_logits_softcap_f32(
    float* logits_inout, int32_t rows, int32_t n_vocab, float output_multiplier, float softcap
) {
    if (!logits_inout) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    const int64_t n = (int64_t) rows * (int64_t) n_vocab;
    for (int64_t i = 0; i < n; ++i) {
        const float x = logits_inout[i];
        logits_inout[i] = (softcap > 0.0f) ? softcap * std::tanh((x * output_multiplier) / softcap)
                                           : x * output_multiplier;
    }
    return BARBATOS_GLIMMER_OK;
}

int32_t barbatos_glimmer_host_argmax_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t n_vocab
) {
    if (!logits || !out_ids) return BARBATOS_GLIMMER_ERR_ARG;
    if (rows < 0 || n_vocab <= 0) return BARBATOS_GLIMMER_ERR_ARG;
    for (int32_t r = 0; r < rows; ++r) {
        const float* p = logits + (size_t) r * (size_t) n_vocab;
        float best = -INFINITY;
        int32_t bi = 0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float x = p[i];
            if (x > best) {
                best = x;
                bi = i;
            }
        }
        out_ids[r] = bi;
    }
    return BARBATOS_GLIMMER_OK;
}

}  // extern "C"
