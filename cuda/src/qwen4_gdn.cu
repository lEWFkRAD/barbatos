// barbatos/cuda/src/qwen4_gdn.cu
// Qwen4-35B-A3B Gated DeltaNet (GDN) linear-attention kernels:
//   - 16 K-heads, 32 V-heads (tiled mapping: k_head = v_head % 16), head_dim = 128, conv_kernel = 4
//   - Causal depthwise conv1d + SiLU with per-slot 3-tap history state [conv_dim, 3]
//   - Exact Gated Delta Rule recurrence (decode rows=1 & multi-token prefill rows=N)
//   - Gated RMSNorm (`ssm_norm.weight` has NO +1 offset; gate activation = sigmoid!)

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace {

// Opt-in scaled INT16 recurrent state storage (BARBATOS_QWEN4_GDN_STATE_FP16=1):
// All decay/delta math stays in FP32 registers; only the HBM-resident GDN state
// `S[num_v_heads, 128, 128]` is stored as per-16-v-col dynamically scaled signed
// 16-bit integers (15-bit magnitude, 32,767 signed levels -> 32x the mantissa
// precision of FP16, ~96 dB SNR, no NaN/Inf/subnormal corner cases). Every
// (head hv, k-row, 16-v-col block `v_blk` = 0..7) gets its own dynamic FP32
// scale, in the exact same 1.125 MiB/visit layout as the earlier FP16 format:
//   data  region: int16_t S_q[hv, k, v]             (num_v_heads * 128 * 128 * 2 B)
//   scale region: float S_scale[hv, k, v_blk]       (num_v_heads * 128 * 8 * 4 B)
// Quantized values use the full [-32767, +32767] signed INT16 range, stored as
// aligned `short4` (one 64-bit STG.E.64 / LDG.E.64 per 4 v-values). A v_blk is
// exactly 16 v-elements = 4 lanes x float4, so its max is a 2-shuffle 4-lane
// butterfly and matches the 16-v-col CTA tiling of wy16/wy32 with zero
// cross-CTA coordination.
// Per visit at num_v_heads=32: 1,048,576 + 131,072 = 1,179,648 B (1.125 MiB).
static constexpr int GDN_STATE_V_BLOCKS = 8;        // 128 v-cols / 16 per block
static constexpr float GDN_STATE_MAX_Q = 32767.0f;  // signed INT16 max magnitude
static constexpr float GDN_STATE_MIN_RMAX = 1e-35f; // track down to 1e-35 without flush

__device__ __forceinline__ int gdn_quant_i16(float qf) {
    // Round-to-nearest-even then clamp to symmetric [-32767, +32767] (never -32768).
    int q = __float2int_rn(qf);
    if (q > 32767) q = 32767;
    if (q < -32767) q = -32767;
    return q;
}

__device__ __forceinline__ float4 gdn_load_state_i16_vec4(const void* ptr) {
    const short4 q = *reinterpret_cast<const short4*>(ptr);
    return make_float4(
        (float)q.x, (float)q.y, (float)q.z, (float)q.w);
}

__device__ __forceinline__ void gdn_store_state_i16_vec4(void* ptr, float4 v) {
    // `v` is already scaled into [-32767, +32767]; pack into one 64-bit store.
    const short4 q = make_short4(
        (short)gdn_quant_i16(v.x),
        (short)gdn_quant_i16(v.y),
        (short)gdn_quant_i16(v.z),
        (short)gdn_quant_i16(v.w));
    *reinterpret_cast<short4*>(ptr) = q;
}

__device__ __forceinline__ float gdn_vblk_absmax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// Max across the 4 lanes (lane & 3 = t4 = 0..3) that cover one 16-v-col block (V_SPLITS=1).
__device__ __forceinline__ float gdn_vblk_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

// Max across 8 lanes (lane & 7 = 0..7) covering one 16-v-col block (V_SPLITS=2, 2 v-cols/lane).
__device__ __forceinline__ float gdn_vblk_max8(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

// Max across 16 lanes (lane & 15 = 0..15) covering one 16-v-col block (V_SPLITS=4, 1 v-col/lane).
__device__ __forceinline__ float gdn_vblk_max16(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    return v;
}

// Opt-out env control for GDN v-column splitting across Blackwell's 188 SMs:
//   BARBATOS_QWEN4_GDN_VSPLIT=0  -> disable (always v_splits=1)
//   BARBATOS_QWEN4_GDN_VSPLIT=2  -> force v_splits=2 (64 v-cols/CTA)
//   BARBATOS_QWEN4_GDN_VSPLIT=4  -> force v_splits=4 (32 v-cols/CTA)
//   unset / 1 (default)          -> auto (4 if heads*4<=188, 2 if heads<188, else 1)
// Runtime override for unit tests/benchmarks: -1 = env/default, 0/1/2/4 = force mode.
static std::atomic<int32_t> g_gdn_vsplit_override{-1};

static inline int32_t gdn_choose_vsplits(int32_t total_heads) {
    static const int32_t env_mode = []() -> int32_t {
        const char* v = std::getenv("BARBATOS_QWEN4_GDN_VSPLIT");
        if (!v || v[0] == '\0') return 1;
        if (v[0] == '0') return 0;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 1;
    }();
    const int32_t ov = g_gdn_vsplit_override.load(std::memory_order_relaxed);
    const int32_t mode = (ov >= 0) ? ov : env_mode;
    if (mode == 0) return 1;
    if (mode == 2 || mode == 4) return mode;
    if (total_heads * 4 <= 188) return 4;
    if (total_heads < 188) return 2;
    return 1;
}

// Lock-free L2-staged cross-CTA RMSNorm + sigmoid gate + Q8_1 epilogue for V_SPLITS > 1.
// Sized to cover all low-batch calls where V_SPLITS > 1 (batch*num_v_heads < 188 -> B<=5, K<=8 -> 1280 <= 1536).
// 768 KiB ov + 24 KiB part_sq + 6 KiB done = 798 KiB (<0.7% of Blackwell's 128 MiB L2 cache).
static constexpr int GDN_FUSED_VSPLIT_MAX_SLOTS = 1536;
__device__ float g_gdn_fused_ov[GDN_FUSED_VSPLIT_MAX_SLOTS * 128];
__device__ float g_gdn_fused_part_sq[GDN_FUSED_VSPLIT_MAX_SLOTS * 4];
__device__ unsigned int g_gdn_fused_done[GDN_FUSED_VSPLIT_MAX_SLOTS];

// Lock-free last-CTA-wins counters for:
//   1) Fused WY32/WY16 prefill norm_gate_q8 epilogue (64 KiB in L2, covers up to
//      16,384 chunks * heads -> rows <= 16,384 @ WY32 / 8,192 @ WY16 for 32 v-heads).
//   2) Fused conv1d_silu + recurrence Q/K conv_state writeback (16 KiB in L2, covers
//      batch * num_k_heads <= 4,096 -> batch <= 256 for 16 k-heads; 2x headroom at B=128).
// Both are self-resetting to 0 before kernel completion (CUDA Graph + PDL safe!).
static constexpr int GDN_WY_DONE_MAX_SLOTS = 16384;
__device__ unsigned int g_gdn_wy_done[GDN_WY_DONE_MAX_SLOTS];

static constexpr int GDN_CONV_QK_MAX_SLOTS = 4096;
__device__ unsigned int g_gdn_conv_qk_done[GDN_CONV_QK_MAX_SLOTS];

// Opt-out flag for BF16 Tensor Core WY32 prefill (BARBATOS_QWEN4_GDN_WY32_BF16=0 disables).
static inline bool gdn_wy32_bf16_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_QWEN4_GDN_WY32_BF16");
        if (!v) return true;
        while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') ++v;
        if (v[0] == '0' && v[1] == '\0') return false;
        if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A') &&
            (v[2] == 'l' || v[2] == 'L') && (v[3] == 's' || v[3] == 'S') &&
            (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return false;
        return true;
    }();
    return enabled;
}

static inline int32_t gdn_choose_vsplits_fused(int32_t total_heads, int64_t total_head_rows, int32_t k_steps) {
    const int32_t ov = g_gdn_vsplit_override.load(std::memory_order_relaxed);
    // Empirical Blackwell sm_120 optimum: for K==1 (Single rows=1 and Batch decode),
    // single-CTA V_SPLITS=1 fused register/SMEM norm_gate_q8 beats both unfused V_SPLITS=4
    // (1.35x-1.92x faster) and cross-CTA V_SPLITS=2/4 by eliminating all L2 staging & atomics.
    if (ov < 0 && k_steps <= 1) {
        static const int32_t env_mode = []() -> int32_t {
            const char* v = std::getenv("BARBATOS_QWEN4_GDN_VSPLIT");
            if (!v || v[0] == '\0') return -1;
            if (v[0] == '0') return 0;
            if (v[0] == '2' && v[1] == '\0') return 2;
            if (v[0] == '4' && v[1] == '\0') return 4;
            return -1;
        }();
        if (env_mode < 0 || env_mode == 0) return 1;
        if (total_head_rows > (int64_t)GDN_FUSED_VSPLIT_MAX_SLOTS) return 1;
        return env_mode;
    }
    const int32_t vs = gdn_choose_vsplits(total_heads);
    if (vs > 1 && total_head_rows > (int64_t)GDN_FUSED_VSPLIT_MAX_SLOTS) {
        return 1;
    }
    return vs;
}

__device__ __forceinline__ float gdn_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ unsigned int gdn_atomic_add_acq_rel_u32(unsigned int* addr, unsigned int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned int old;
    asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void gdn_st_release_u32(unsigned int* addr, unsigned int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
#else
    atomicExch(addr, val);
#endif
}

template <int V_SPLITS> struct GdnVecTraits;
template <> struct GdnVecTraits<1> { using type = float4; static constexpr int kElems = 4; };
template <> struct GdnVecTraits<2> { using type = float2; static constexpr int kElems = 2; };
template <> struct GdnVecTraits<4> { using type = float;  static constexpr int kElems = 1; };

template <int V_SPLITS>
using GdnVecT = typename GdnVecTraits<V_SPLITS>::type;

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_zero() {
    if constexpr (V_SPLITS == 1) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    else if constexpr (V_SPLITS == 2) return make_float2(0.0f, 0.0f);
    else return 0.0f;
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_scale(GdnVecT<V_SPLITS> v, float s) {
    if constexpr (V_SPLITS == 1) {
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        return v;
    } else if constexpr (V_SPLITS == 2) {
        v.x *= s; v.y *= s;
        return v;
    } else {
        return v * s;
    }
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_fma_vs(GdnVecT<V_SPLITS> a, float s, GdnVecT<V_SPLITS> c) {
    if constexpr (V_SPLITS == 1) {
        c.x = fmaf(a.x, s, c.x); c.y = fmaf(a.y, s, c.y);
        c.z = fmaf(a.z, s, c.z); c.w = fmaf(a.w, s, c.w);
        return c;
    } else if constexpr (V_SPLITS == 2) {
        c.x = fmaf(a.x, s, c.x); c.y = fmaf(a.y, s, c.y);
        return c;
    } else {
        return fmaf(a, s, c);
    }
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_fma_sv(float s, GdnVecT<V_SPLITS> a, GdnVecT<V_SPLITS> c) {
    if constexpr (V_SPLITS == 1) {
        c.x = fmaf(s, a.x, c.x); c.y = fmaf(s, a.y, c.y);
        c.z = fmaf(s, a.z, c.z); c.w = fmaf(s, a.w, c.w);
        return c;
    } else if constexpr (V_SPLITS == 2) {
        c.x = fmaf(s, a.x, c.x); c.y = fmaf(s, a.y, c.y);
        return c;
    } else {
        return fmaf(s, a, c);
    }
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_add(GdnVecT<V_SPLITS> a, GdnVecT<V_SPLITS> b) {
    if constexpr (V_SPLITS == 1) {
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        return a;
    } else if constexpr (V_SPLITS == 2) {
        a.x += b.x; a.y += b.y;
        return a;
    } else {
        return a + b;
    }
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_sub_scale(
    GdnVecT<V_SPLITS> vt, GdnVecT<V_SPLITS> kv_mem, float beta
) {
    if constexpr (V_SPLITS == 1) {
        return make_float4(
            (vt.x - kv_mem.x) * beta,
            (vt.y - kv_mem.y) * beta,
            (vt.z - kv_mem.z) * beta,
            (vt.w - kv_mem.w) * beta
        );
    } else if constexpr (V_SPLITS == 2) {
        return make_float2(
            (vt.x - kv_mem.x) * beta,
            (vt.y - kv_mem.y) * beta
        );
    } else {
        return (vt - kv_mem) * beta;
    }
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_load_f32_aligned(const float* base, int lane) {
    return reinterpret_cast<const GdnVecT<V_SPLITS>*>(base)[lane];
}

template <int V_SPLITS>
__device__ __forceinline__ void gdn_vec_store_f32_aligned(float* base, int lane, GdnVecT<V_SPLITS> v) {
    reinterpret_cast<GdnVecT<V_SPLITS>*>(base)[lane] = v;
}

template <int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_vec_load_f32_unaligned(const float* ptr) {
    if constexpr (V_SPLITS == 1) return make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
    else if constexpr (V_SPLITS == 2) return make_float2(ptr[0], ptr[1]);
    else return ptr[0];
}

template <int V_SPLITS>
__device__ __forceinline__ void gdn_vec_store_f32_unaligned(float* ptr, GdnVecT<V_SPLITS> v) {
    if constexpr (V_SPLITS == 1) {
        ptr[0] = v.x; ptr[1] = v.y; ptr[2] = v.z; ptr[3] = v.w;
    } else if constexpr (V_SPLITS == 2) {
        ptr[0] = v.x; ptr[1] = v.y;
    } else {
        ptr[0] = v;
    }
}

template <bool STATE_FP16, int V_SPLITS>
__device__ __forceinline__ GdnVecT<V_SPLITS> gdn_state_load_v(
    const uint8_t* head, const float* head_scales, size_t elem
) {
    if constexpr (STATE_FP16) {
        const size_t k = elem >> 7;
        const size_t v_blk = (elem & 127) >> 4;
        const float scale = head_scales[k * GDN_STATE_V_BLOCKS + v_blk];
        if constexpr (V_SPLITS == 1) {
            const short4 q = *reinterpret_cast<const short4*>(head + elem * 2);
            return make_float4((float)q.x * scale, (float)q.y * scale, (float)q.z * scale, (float)q.w * scale);
        } else if constexpr (V_SPLITS == 2) {
            const short2 q = *reinterpret_cast<const short2*>(head + elem * 2);
            return make_float2((float)q.x * scale, (float)q.y * scale);
        } else {
            const int16_t q = *reinterpret_cast<const int16_t*>(head + elem * 2);
            return (float)q * scale;
        }
    } else {
        (void)head_scales;
        return *reinterpret_cast<const GdnVecT<V_SPLITS>*>(head + elem * 4);
    }
}

template <bool STATE_FP16, int V_SPLITS>
__device__ __forceinline__ void gdn_state_store_v(
    uint8_t* head, float* head_scales, size_t elem, GdnVecT<V_SPLITS> v
) {
    if constexpr (STATE_FP16) {
        const size_t k = elem >> 7;
        const size_t v_blk = (elem & 127) >> 4;
        float rmax;
        if constexpr (V_SPLITS == 1) {
            rmax = gdn_vblk_max4(gdn_vblk_absmax4(v));
        } else if constexpr (V_SPLITS == 2) {
            rmax = gdn_vblk_max8(fmaxf(fabsf(v.x), fabsf(v.y)));
        } else {
            rmax = gdn_vblk_max16(fabsf(v));
        }
        const bool active = rmax > GDN_STATE_MIN_RMAX;
        const float scale = active ? (rmax / GDN_STATE_MAX_Q) : 0.0f;
        const float inv_scale = active ? (GDN_STATE_MAX_Q / rmax) : 0.0f;
        if ((elem & 15) == 0) {
            head_scales[k * GDN_STATE_V_BLOCKS + v_blk] = scale;
        }
        const bool fin = isfinite(inv_scale);
        const float inv_r = fin ? 0.0f : (1.0f / rmax);
        if constexpr (V_SPLITS == 1) {
            float4 q;
            if (fin) {
                q.x = v.x * inv_scale; q.y = v.y * inv_scale;
                q.z = v.z * inv_scale; q.w = v.w * inv_scale;
            } else {
                q.x = (v.x * inv_r) * GDN_STATE_MAX_Q; q.y = (v.y * inv_r) * GDN_STATE_MAX_Q;
                q.z = (v.z * inv_r) * GDN_STATE_MAX_Q; q.w = (v.w * inv_r) * GDN_STATE_MAX_Q;
            }
            gdn_store_state_i16_vec4(head + elem * 2, q);
        } else if constexpr (V_SPLITS == 2) {
            float qx, qy;
            if (fin) {
                qx = v.x * inv_scale; qy = v.y * inv_scale;
            } else {
                qx = (v.x * inv_r) * GDN_STATE_MAX_Q; qy = (v.y * inv_r) * GDN_STATE_MAX_Q;
            }
            *reinterpret_cast<short2*>(head + elem * 2) =
                make_short2((short)gdn_quant_i16(qx), (short)gdn_quant_i16(qy));
        } else {
            const float qx = fin ? (v * inv_scale) : ((v * inv_r) * GDN_STATE_MAX_Q);
            *reinterpret_cast<int16_t*>(head + elem * 2) = (int16_t)gdn_quant_i16(qx);
        }
    } else {
        (void)head_scales;
        *reinterpret_cast<GdnVecT<V_SPLITS>*>(head + elem * 4) = v;
    }
}

template <bool STATE_FP16, int V_SPLITS>
__device__ __forceinline__ void gdn_state_copy_v(
    uint8_t* dst_head, float* dst_scales,
    const uint8_t* src_head, const float* src_scales, size_t elem
) {
    if constexpr (STATE_FP16) {
        if constexpr (V_SPLITS == 1) {
            *reinterpret_cast<uint2*>(dst_head + elem * 2) =
                *reinterpret_cast<const uint2*>(src_head + elem * 2);
        } else if constexpr (V_SPLITS == 2) {
            *reinterpret_cast<uint32_t*>(dst_head + elem * 2) =
                *reinterpret_cast<const uint32_t*>(src_head + elem * 2);
        } else {
            *reinterpret_cast<uint16_t*>(dst_head + elem * 2) =
                *reinterpret_cast<const uint16_t*>(src_head + elem * 2);
        }
        if ((elem & 15) == 0) {
            const size_t k = elem >> 7;
            const size_t v_blk = (elem & 127) >> 4;
            dst_scales[k * GDN_STATE_V_BLOCKS + v_blk] =
                src_scales[k * GDN_STATE_V_BLOCKS + v_blk];
        }
    } else {
        (void)dst_scales; (void)src_scales;
        *reinterpret_cast<GdnVecT<V_SPLITS>*>(dst_head + elem * 4) =
            *reinterpret_cast<const GdnVecT<V_SPLITS>*>(src_head + elem * 4);
    }
}

template <bool STATE_FP16>
__device__ __forceinline__ size_t gdn_state_elem_bytes() {
    return STATE_FP16 ? 2 : 4;
}

// Bytes per GDN visit buffer (all `num_v_heads` heads, INT16 data + scales when enabled).
template <bool STATE_FP16>
__device__ __forceinline__ size_t gdn_state_visit_bytes(int32_t num_v_heads) {
    const size_t data_bytes =
        (size_t)num_v_heads * 128 * 128 * (STATE_FP16 ? 2 : 4);
    if constexpr (STATE_FP16) {
        return data_bytes
            + (size_t)num_v_heads * 128 * GDN_STATE_V_BLOCKS * sizeof(float);
    } else {
        return data_bytes;
    }
}

// Per-head dynamic scale table pointer (append tail after all heads' INT16 data).
template <bool STATE_FP16>
__device__ __forceinline__ float* gdn_state_head_scales(
    uint8_t* base, int32_t num_v_heads, int32_t hv) {
    if constexpr (STATE_FP16) {
        return reinterpret_cast<float*>(
                   base + (size_t)num_v_heads * 128 * 128 * 2)
            + (size_t)hv * 128 * GDN_STATE_V_BLOCKS;
    } else {
        (void)base; (void)num_v_heads; (void)hv;
        return nullptr;
    }
}

template <bool STATE_FP16>
__device__ __forceinline__ const float* gdn_state_head_scales_const(
    const uint8_t* base, int32_t num_v_heads, int32_t hv) {
    if constexpr (STATE_FP16) {
        return reinterpret_cast<const float*>(
                   base + (size_t)num_v_heads * 128 * 128 * 2)
            + (size_t)hv * 128 * GDN_STATE_V_BLOCKS;
    } else {
        (void)base; (void)num_v_heads; (void)hv;
        return nullptr;
    }
}

// `head` points at element 0 of head `hv`'s [128, 128] state matrix.
// `head_scales` points at head `hv`'s [128, 8] FP32 scale table (INT16 only).
// `elem` is the flattened element index of the first of 4 consecutive v-values
// (always a multiple of 4, so both float4 and short4 accesses are naturally aligned).
template <bool STATE_FP16>
__device__ __forceinline__ float4 gdn_state_load_vec4(
    const uint8_t* head, const float* head_scales, size_t elem) {
    if constexpr (STATE_FP16) {
        const size_t k = elem >> 7;
        const size_t v_blk = (elem & 127) >> 4;
        const float scale = head_scales[k * GDN_STATE_V_BLOCKS + v_blk];
        const float4 q = gdn_load_state_i16_vec4(head + elem * 2);
        return make_float4(q.x * scale, q.y * scale, q.z * scale, q.w * scale);
    } else {
        (void)head_scales;
        return *reinterpret_cast<const float4*>(head + elem * 4);
    }
}

template <bool STATE_FP16>
__device__ __forceinline__ void gdn_state_store_vec4(
    uint8_t* head, float* head_scales, size_t elem, float4 v) {
    if constexpr (STATE_FP16) {
        const size_t k = elem >> 7;
        const size_t v_blk = (elem & 127) >> 4;
        const float rmax = gdn_vblk_max4(gdn_vblk_absmax4(v));
        const bool active = rmax > GDN_STATE_MIN_RMAX;
        const float scale = active ? (rmax / GDN_STATE_MAX_Q) : 0.0f;
        const float inv_scale = active ? (GDN_STATE_MAX_Q / rmax) : 0.0f;
        if ((elem & 15) == 0) {
            head_scales[k * GDN_STATE_V_BLOCKS + v_blk] = scale;
        }
        float4 q;
        if (isfinite(inv_scale)) {
            q.x = v.x * inv_scale;
            q.y = v.y * inv_scale;
            q.z = v.z * inv_scale;
            q.w = v.w * inv_scale;
        } else {
            // Ultra-tiny rows where 32767/rmax overflows FP32: normalize first.
            const float inv_r = 1.0f / rmax;
            q.x = (v.x * inv_r) * GDN_STATE_MAX_Q;
            q.y = (v.y * inv_r) * GDN_STATE_MAX_Q;
            q.z = (v.z * inv_r) * GDN_STATE_MAX_Q;
            q.w = (v.w * inv_r) * GDN_STATE_MAX_Q;
        }
        gdn_store_state_i16_vec4(head + elem * 2, q);
    } else {
        (void)head_scales;
        *reinterpret_cast<float4*>(head + elem * 4) = v;
    }
}

struct __align__(16) GdnSmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float warp_max_gdn(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum_gdn(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Fused per-head RMSNorm + sigmoid(z_gate) + Q8_1 quantization epilogue for GDN recurrence.
// - V_SPLITS == 1: single-CTA register/SMEM path (zero global staging).
// - V_SPLITS == 2 or 4: lock-free L2-staged last-CTA-finishes epilogue (zero spin-wait,
//   100% deadlock-free, deterministic split sum order `s = 0..V_SPLITS-1`, auto-resets via atomicExch).
template <int V_SPLITS>
__device__ __forceinline__ void gdn_fused_norm_gate_q8_epilogue(
    const GdnVecT<V_SPLITS> (&s_part_ov)[8][32],
    float* s_scratch_128,
    int* s_is_last_ptr,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    size_t row,
    int hv,
    int num_v_heads,
    int v_split,
    int warp,
    int lane
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const size_t head_slot = row * (size_t)num_v_heads + (size_t)hv;
    const size_t head_base = head_slot * 128;

    if constexpr (V_SPLITS == 1) {
        (void)s_is_last_ptr;
        (void)v_split;
        if (warp == 0) {
            float4 o = s_part_ov[0][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float4 t = s_part_ov[w][lane];
                o.x += t.x; o.y += t.y; o.z += t.z; o.w += t.w;
            }
            const float sq = warp_sum_gdn(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
            const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
            const float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];
            const float4 zv = reinterpret_cast<const float4*>(z_gate + head_base)[lane];
            float4 y;
            y.x = (o.x * inv_rms * nw.x) * sigmoid_f(zv.x);
            y.y = (o.y * inv_rms * nw.y) * sigmoid_f(zv.y);
            y.z = (o.z * inv_rms * nw.z) * sigmoid_f(zv.z);
            y.w = (o.w * inv_rms * nw.w) * sigmoid_f(zv.w);
            reinterpret_cast<float4*>(s_scratch_128)[lane] = y;
        }
        __syncthreads();
        if (warp < 4) {
            const float y = s_scratch_128[warp * 32 + lane];
            const float amax = warp_max_gdn(fabsf(y));
            const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            GdnSmemQ8_1* dst = out_q8 + head_slot * 4 + warp;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
        __syncthreads();
    } else {
        (void)s_scratch_128;
        const int v_base = v_split * V_PER_CTA;
        if (warp == 0) {
            Vec o = s_part_ov[0][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                o = gdn_vec_add<V_SPLITS>(o, s_part_ov[w][lane]);
            }
            gdn_vec_store_f32_aligned<V_SPLITS>(&g_gdn_fused_ov[head_base + v_base], lane, o);
            float local_sq;
            if constexpr (V_SPLITS == 2) {
                local_sq = o.x * o.x + o.y * o.y;
            } else {
                local_sq = o * o;
            }
            const float part_sq = warp_sum_gdn(local_sq);
            if (lane == 0) {
                g_gdn_fused_part_sq[head_slot * 4 + v_split] = part_sq;
            }
            __syncwarp();
            __threadfence();
            __syncwarp();
            if (lane == 0) {
                const unsigned int prev = atomicAdd(&g_gdn_fused_done[head_slot], 1u);
                *s_is_last_ptr = (prev == (unsigned int)(V_SPLITS - 1)) ? 1 : 0;
            }
        }
        __syncthreads();
        if (*s_is_last_ptr != 0) {
            if (warp == 0 && lane == 0) {
                atomicExch(&g_gdn_fused_done[head_slot], 0u);
            }
            if (warp < 4) {
                __threadfence();
                float tot_sq = 0.0f;
#pragma unroll
                for (int s = 0; s < V_SPLITS; ++s) {
                    tot_sq += gdn_ld_cg_f32(&g_gdn_fused_part_sq[head_slot * 4 + s]);
                }
                const float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + rms_eps);
                const int d = warp * 32 + lane;
                const float xv = gdn_ld_cg_f32(&g_gdn_fused_ov[head_base + d]);
                const float y = (xv * inv_rms * norm_w[d]) * sigmoid_f(z_gate[head_base + d]);
                const float amax = warp_max_gdn(fabsf(y));
                const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
                const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
                const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
                const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
                const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
                const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
                const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
                const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
                GdnSmemQ8_1* dst = out_q8 + head_slot * 4 + warp;
                if (lane == 0 || lane == 16) {
                    *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
                }
                if (lane == 0) dst->d = scale;
            }
            __syncthreads();
        }
    }
}

// Multi-step V_SPLITS > 1 helpers:
// Step 1 (inside r-loop, ZERO fences/atomics): stage each CTA's v-slice `ov` and `part_sq` into L2.
template <int V_SPLITS>
__device__ __forceinline__ void gdn_fused_vsplit_stage_step(
    const GdnVecT<V_SPLITS> (&s_part_ov)[8][32],
    size_t row,
    int hv,
    int num_v_heads,
    int v_split,
    int warp,
    int lane
) {
    static_assert(V_SPLITS > 1, "stage_step is for V_SPLITS > 1");
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const size_t head_slot = row * (size_t)num_v_heads + (size_t)hv;
    const size_t head_base = head_slot * 128;
    const int v_base = v_split * V_PER_CTA;
    if (warp == 0) {
        Vec o = s_part_ov[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            o = gdn_vec_add<V_SPLITS>(o, s_part_ov[w][lane]);
        }
        gdn_vec_store_f32_aligned<V_SPLITS>(&g_gdn_fused_ov[head_base + v_base], lane, o);
        float local_sq;
        if constexpr (V_SPLITS == 2) {
            local_sq = o.x * o.x + o.y * o.y;
        } else {
            local_sq = o * o;
        }
        const float part_sq = warp_sum_gdn(local_sq);
        if (lane == 0) {
            g_gdn_fused_part_sq[head_slot * 4 + v_split] = part_sq;
        }
    }
    __syncthreads();
}

// Step 2 (once after the entire r-loop finishes, ONE fence + ONE atomic per (b, hv)!):
// Last arriving v_split CTA runs norm_gate_q8 across all `k_steps` rows from hot L2.
template <int V_SPLITS>
__device__ __forceinline__ void gdn_fused_vsplit_finalize_steps(
    int* s_is_last_ptr,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    size_t row0,
    int k_steps,
    int b,
    int hv,
    int num_v_heads,
    int warp,
    int lane
) {
    static_assert(V_SPLITS > 1, "finalize_steps is for V_SPLITS > 1");
    const size_t done_slot = (size_t)b * (size_t)num_v_heads + (size_t)hv;
    if (warp == 0) {
        __syncwarp();
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const unsigned int prev = atomicAdd(&g_gdn_fused_done[done_slot], 1u);
            *s_is_last_ptr = (prev == (unsigned int)(V_SPLITS - 1)) ? 1 : 0;
        }
    }
    __syncthreads();
    if (*s_is_last_ptr != 0) {
        if (warp == 0 && lane == 0) {
            atomicExch(&g_gdn_fused_done[done_slot], 0u);
        }
        if (warp < 4) {
            __threadfence();
            const int d = warp * 32 + lane;
            const float nw = norm_w[d];
            for (int r = 0; r < k_steps; ++r) {
                const size_t head_slot = (row0 + (size_t)r) * (size_t)num_v_heads + (size_t)hv;
                const size_t head_base = head_slot * 128;
                float tot_sq = 0.0f;
#pragma unroll
                for (int s = 0; s < V_SPLITS; ++s) {
                    tot_sq += gdn_ld_cg_f32(&g_gdn_fused_part_sq[head_slot * 4 + s]);
                }
                const float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + rms_eps);
                const float xv = gdn_ld_cg_f32(&g_gdn_fused_ov[head_base + d]);
                const float y = (xv * inv_rms * nw) * sigmoid_f(z_gate[head_base + d]);
                const float amax = warp_max_gdn(fabsf(y));
                const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
                const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
                const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
                const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
                const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
                const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
                const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
                const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
                GdnSmemQ8_1* dst = out_q8 + head_slot * 4 + warp;
                if (lane == 0 || lane == 16) {
                    *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
                }
                if (lane == 0) dst->d = scale;
            }
        }
        __syncthreads();
    }
}

// Causal depthwise conv1d (K=4) over `qkv[rows, C]` with persistent state `conv_state[C, 3]` (oldest..newest).
// Weight `conv_w[C, 4]` where index 0 is oldest tap (t-3) and index 3 is current tap (t).
// Applies SiLU after conv1d and updates `conv_state` to hold the last 3 pre-conv inputs.
__global__ void qwen4_gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv_in,    // [rows, C]
    const float* __restrict__ conv_w,    // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    const uint64_t* __restrict__ conv_state_ptr_dev, // optional 1-elem device ptr table
    float* __restrict__ qkv_out,         // [rows, C]
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* eff_conv = (conv_state_ptr_dev != nullptr)
        ? reinterpret_cast<float*>(*conv_state_ptr_dev)
        : conv_state;
    float* st = eff_conv + (size_t)c * 3;
    barbatos_pdl_wait();
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (int r = 0; r < rows; ++r) {
        const float x = qkv_in[(size_t)r * C + c];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(size_t)r * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    barbatos_pdl_launch_dependents();
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Batched 1-token-per-slot causal depthwise conv1d + SiLU across `batch` independent Qwen4 slots!
// Grid: ((C + 255) / 256, batch), Block: 256
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_silu_batch_kernel(
    const float* __restrict__ qkv_in,       // [batch, C]
    const float* __restrict__ conv_w,       // [C, 4]
    const uint64_t* __restrict__ conv_ptrs, // [batch] -> float[C, 3]
    float* __restrict__ qkv_out,            // [batch, C]
    int32_t batch,
    int32_t C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= batch) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = reinterpret_cast<float*>(conv_ptrs[b]) + (size_t)c * 3;
    barbatos_pdl_wait();
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float x = qkv_in[(size_t)b * C + c];
    const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
    qkv_out[(size_t)b * C + c] = silu_f(y);
    st[0] = s1;
    st[1] = s2;
    st[2] = x;
    barbatos_pdl_launch_dependents();
}

// Batched K-step causal depthwise conv1d + SiLU + snapshot capture across `batch` independent Qwen4 slots!
// Input `qkv_in`: [batch, k_steps, C] (row = b * k_steps + r).
// Updates `conv_ptrs[b]` in-place to post-(k_steps-1) state and writes intermediate snapshots
// `r = 0..k_steps-2` into `conv_snaps_visit` with stride `((b * (k_steps-1) + r) * C + c) * 3`.
// Grid: ((C + 255) / 256, batch), Block: 256
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_silu_batch_snap_kernel(
    const float* __restrict__ qkv_in,       // [batch * k_steps, C]
    const float* __restrict__ conv_w,       // [C, 4]
    const uint64_t* __restrict__ conv_ptrs, // [batch] -> float[C, 3]
    float* __restrict__ conv_snaps_visit,   // [batch, k_steps - 1, C, 3]
    float* __restrict__ qkv_out,            // [batch * k_steps, C]
    int32_t batch,
    int32_t k_steps,
    int32_t C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= batch) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = reinterpret_cast<float*>(conv_ptrs[b]) + (size_t)c * 3;
    const int n_snaps = k_steps - 1;
    barbatos_pdl_wait();
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (int r = 0; r < k_steps; ++r) {
        const size_t row = (size_t)b * k_steps + r;
        const float x = qkv_in[row * C + c];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[row * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snaps_visit != nullptr && r < n_snaps) {
            float* sn = conv_snaps_visit + (((size_t)b * n_snaps + r) * C + c) * 3;
            sn[0] = s0;
            sn[1] = s1;
            sn[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    barbatos_pdl_launch_dependents();
}

// Batched K-step Zero-Snapshot Log-Only Gated DeltaNet recurrence across `batch` independent Qwen4 slots!
// Vectorized float4 (LDG.128) Batched Speculative Log-Only GDN Recurrence (zero-spill, STACK:0!)
// Reads `ssm_ptrs[b]` READ-ONLY (zero SSM snapshot write storm!), writes `out[b*k_steps + r]` and
// compact pre-normalized `gdn_log_visit[(b*k_steps + r) * log_row_stride]`.
// Grid: (num_v_heads, V_SPLITS, batch), Block: 256 (8 warps x 16 k-rows, 32 lanes x (4/V_SPLITS) v-cols).
template <bool FUSE_NORM_GATE_Q8, bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_batch_log_kernel(
    const float* __restrict__ qkv_silu,    // [batch * k_steps, conv_dim]
    const float* __restrict__ alpha,       // [batch * k_steps, num_v_heads]
    const float* __restrict__ beta_raw,    // [batch * k_steps, num_v_heads]
    const float* __restrict__ ssm_a,       // [num_v_heads]
    const float* __restrict__ dt_bias,     // [num_v_heads]
    const uint64_t* __restrict__ ssm_ptrs, // [batch] -> const float[num_v_heads, 128, 128]
    float* __restrict__ gdn_log_visit,     // [batch * k_steps, log_row_stride]
    float* __restrict__ out,               // [batch * k_steps, num_v_heads * 128] (unused when FUSE_NORM_GATE_Q8)
    const float* __restrict__ z_gate,      // [batch * k_steps, num_v_heads * 128] (used when FUSE_NORM_GATE_Q8)
    const float* __restrict__ norm_w,      // [128] (used when FUSE_NORM_GATE_Q8)
    GdnSmemQ8_1* __restrict__ out_q8,      // [batch * k_steps * num_v_heads * 4] (used when FUSE_NORM_GATE_Q8)
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = blockIdx.z;
    if (hv >= num_v_heads || b >= batch) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;    // 0..255
    const int lane = tid & 31;      // 0..31 -> v_vec index
    const int warp = tid >> 5;      // 0..7  -> k_blk (16 k-rows per warp)
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    const uint8_t* st_base = reinterpret_cast<const uint8_t*>(ssm_ptrs[b]);
    const uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    const float* st_scales =
        gdn_state_head_scales_const<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < k_steps; ++r) {
        const size_t row = (size_t)b * k_steps + r;
        const float* row_qkv = qkv_silu + row * conv_dim;
        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            qv = row_qkv[q_off + tid];
            kv = row_qkv[k_off + tid];
            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sk_val = kv * s_k_inv;
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = sk_val;
            if (hv < num_k_heads && v_split == 0) {
                float* log_row = gdn_log_visit + row * log_row_stride;
                log_row[hk * 128 + tid] = sk_val;
            }
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[row * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[row * num_v_heads + hv]);
        const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

        if (warp == 0) {
            float* log_row = gdn_log_visit + row * log_row_stride;
            gdn_vec_store_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col, vt);
            if (lane == 0 && v_split == 0) {
                log_row[log_k_elems + log_v_elems + hv] = decay;
                log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
            }
        }

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if constexpr (FUSE_NORM_GATE_Q8) {
            if constexpr (V_SPLITS == 1) {
                gdn_fused_norm_gate_q8_epilogue<1>(
                    s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
                    row, hv, num_v_heads, v_split, warp, lane);
            } else {
                gdn_fused_vsplit_stage_step<V_SPLITS>(
                    s_part_ov, row, hv, num_v_heads, v_split, warp, lane);
            }
        } else {
            if (warp == 0) {
                Vec ov = s_part_ov[0][lane];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    ov = gdn_vec_add<V_SPLITS>(ov, s_part_ov[w][lane]);
                }
                gdn_vec_store_f32_aligned<V_SPLITS>(out + row * num_v_heads * 128 + hv * 128 + v_base, lane, ov);
            }
            __syncthreads();
        }
    }
    if constexpr (FUSE_NORM_GATE_Q8 && V_SPLITS > 1) {
        gdn_fused_vsplit_finalize_steps<V_SPLITS>(
            &s_is_last, z_gate, norm_w, out_q8, rms_eps,
            (size_t)b * (size_t)k_steps, k_steps, b, hv, num_v_heads, warp, lane);
    }
    barbatos_pdl_launch_dependents();
}

// Vectorized Single-launch GPU commit/replay across ALL `n_lin` visits x ALL `batch` lanes!
// Grid: (num_v_heads, V_SPLITS, n_lin * batch), Block: 256
template <bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_commit_batch_all_128_kernel(
    const uint64_t* __restrict__ ssm_ptrs_all, // [n_lin * batch] indexed by lin * batch + b
    const float* __restrict__ gdn_log_all,     // [n_lin, batch, k_steps, log_row_stride]
    const int32_t* __restrict__ keep_lens,     // [batch] each in 1..=k_steps
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int lin_b = blockIdx.z;
    const int lin = lin_b / batch;
    const int b = lin_b % batch;
    if (hv >= num_v_heads || lin >= n_lin) return;
    const int keep_len = keep_lens[b];
    if (keep_len <= 0) return;

    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_split * V_PER_CTA + lane * V_PER_LANE;

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    const size_t log_visit_stride = (size_t)batch * k_steps * log_row_stride;

    uint8_t* st_base = reinterpret_cast<uint8_t*>(ssm_ptrs_all[(size_t)lin * batch + b]);
    uint8_t* st_dst = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);
    const float* log_lane = gdn_log_all + (size_t)lin * log_visit_stride + ((size_t)b * k_steps) * log_row_stride;

    __shared__ float s_k[128];
    __shared__ Vec s_part_kv[8][32];

    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_dst, st_scales, (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < keep_len; ++r) {
        const float* log_row = log_lane + (size_t)r * log_row_stride;
        if (tid < 128) s_k[tid] = log_row[hk * 128 + tid];
        const Vec vt = gdn_vec_load_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col);
        const float decay = log_row[log_k_elems + log_v_elems + hv];
        const float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        __syncthreads();

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            col[kk] = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        gdn_state_store_v<STATE_FP16, V_SPLITS>(
            st_dst, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
    }
    barbatos_pdl_launch_dependents();
}

// Single-launch GPU conv1d rollback across ALL `n_lin` visits x ALL `batch` lanes!
// Lanes where `keep_lens[b] >= k_steps` already have exact final conv state -> instant no-op!
// Grid: ((conv_elems + 255) / 256, n_lin * batch), Block: 256
__global__ void __launch_bounds__(256) qwen4_gdn_conv_commit_batch_all_kernel(
    const uint64_t* __restrict__ conv_ptrs_all, // [n_lin * batch] indexed by lin * batch + b
    const float* __restrict__ conv_snaps_all,   // [n_lin, batch, k_steps - 1, conv_elems]
    const int32_t* __restrict__ keep_lens,      // [batch]
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int lin_b = blockIdx.y;
    const int lin = lin_b / batch;
    const int b = lin_b % batch;
    if (idx >= conv_elems || lin >= n_lin) return;
    barbatos_pdl_wait();
    const int keep_len = keep_lens[b];
    if (keep_len <= 0 || keep_len >= k_steps) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int n_snaps = k_steps - 1;
    const int snap_idx = keep_len - 1;
    float* dst = reinterpret_cast<float*>(conv_ptrs_all[(size_t)lin * batch + b]);
    const float* src = conv_snaps_all
        + (((size_t)lin * batch + b) * n_snaps + snap_idx) * conv_elems;
    dst[idx] = src[idx];
    barbatos_pdl_launch_dependents();
}

// On-device speculative batch acceptance (Wave B1, MOD-300):
// Computes keep_lens[b] in [1, k_steps] directly on GPU from staged flat_tokens
// ([anchor, d0, d1, ...]) and verified target tokens sample_out, eliminating the
// mid-step CPU sync + H2D keep_lens round-trip before GDN/PLE commit/rollback!
__global__ void __launch_bounds__(32) qwen4_spec_accept_batch_kernel(
    const int32_t* __restrict__ flat_tokens, // [batch * k_steps]
    const int32_t* __restrict__ sample_out,  // [batch * k_steps]
    int32_t* __restrict__ keep_lens,         // [batch]
    int32_t batch,
    int32_t k_steps
) {
    const int b = threadIdx.x;
    if (b >= batch) return;
    barbatos_pdl_wait();
    const int base = b * k_steps;
    int keep = 1;
    for (int i = 0; i < k_steps - 1; ++i) {
        const int draft = flat_tokens[base + 1 + i];
        const int tgt = sample_out[base + i];
        if (tgt >= 0 && draft == tgt) {
            keep += 1;
        } else {
            break;
        }
    }
    keep_lens[b] = keep;
    barbatos_pdl_launch_dependents();
}

// Device-side batched PLE conv history rollback (Wave B1, MOD-300):
// Replaces per-lane host cudaMemcpyAsync loops so PLE rollback executes right
// after qwen4_spec_accept_batch_kernel on GPU with zero host involvement.
__global__ void __launch_bounds__(256) qwen4_ple_conv_commit_batch_kernel(
    const uint64_t* __restrict__ ple_ptrs,      // [batch]
    const float* __restrict__ ple_conv_snaps,   // [batch, max_snaps, ple_step_elems]
    const int32_t* __restrict__ keep_lens,      // [batch]
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t ple_step_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= ple_step_elems || b >= batch) return;
    barbatos_pdl_wait();
    const int keep_len = keep_lens[b];
    if (keep_len <= 0 || keep_len >= k_steps) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int snap_idx = keep_len - 1;
    if (snap_idx >= max_snaps) {
        barbatos_pdl_launch_dependents();
        return;
    }
    float* dst = reinterpret_cast<float*>(ple_ptrs[b]);
    const float* src = ple_conv_snaps
        + ((size_t)b * max_snaps + snap_idx) * ple_step_elems;
    dst[idx] = src[idx];
    barbatos_pdl_launch_dependents();
}

// Batched 1-token-per-slot Gated DeltaNet recurrence across `batch` independent Qwen4 slots!
// Grid: (num_v_heads, 4, batch) = 512 CTAs at B=4 (100% SM saturation!), Block: 128
// Vectorized float4 (LDG.128/STG.128) Batched GDN Recurrence (+ optional fused RMSNorm + Sigmoid-Gate + Q8_1 quant):
// Grid: (num_v_heads, V_SPLITS, batch), Block: 256 (8 warps x 16 k-rows, 32 lanes x (4/V_SPLITS) v-cols).
template <bool FUSE_NORM_GATE_Q8, bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_batch_kernel(
    const float* __restrict__ qkv_silu,    // [batch, conv_dim]
    const float* __restrict__ alpha,       // [batch, num_v_heads]
    const float* __restrict__ beta_raw,    // [batch, num_v_heads]
    const float* __restrict__ ssm_a,       // [num_v_heads]
    const float* __restrict__ dt_bias,     // [num_v_heads]
    const uint64_t* __restrict__ ssm_ptrs, // [batch] -> float[num_v_heads, 128, 128]
    float* __restrict__ out,               // [batch, num_v_heads * 128] (unused when FUSE_NORM_GATE_Q8)
    const float* __restrict__ z_gate,      // [batch, num_v_heads * 128] (used when FUSE_NORM_GATE_Q8)
    const float* __restrict__ norm_w,      // [128] (used when FUSE_NORM_GATE_Q8)
    GdnSmemQ8_1* __restrict__ out_q8,      // [batch * num_v_heads * 4] (used when FUSE_NORM_GATE_Q8)
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = blockIdx.z;
    if (hv >= num_v_heads || b >= batch) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;    // 0..255
    const int lane = tid & 31;      // 0..31 -> v_vec index
    const int warp = tid >> 5;      // 0..7  -> k_blk (16 k-rows per warp -> 8*16 = 128)
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    uint8_t* st_base = reinterpret_cast<uint8_t*>(ssm_ptrs[b]);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    const float* row_qkv = qkv_silu + (size_t)b * conv_dim;
    float qv = 0.0f, kv = 0.0f;
    if (tid < 128) {
        qv = row_qkv[q_off + tid];
        kv = row_qkv[k_off + tid];
        const float q_sq = warp_sum_gdn(qv * qv);
        const float k_sq = warp_sum_gdn(kv * kv);
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
        float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
        tq = warp_sum_gdn(tq);
        tk = warp_sum_gdn(tk);
        if (lane == 0) {
            s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
            s_k_inv = rsqrtf(tk + 1e-6f);
        }
    }
    __syncthreads();
    if (tid < 128) {
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = kv * s_k_inv;
    }
    __syncthreads();

    const float decay = __expf(a_val * softplus_f(alpha[(size_t)b * num_v_heads + hv] + dt_b));
    const float beta = sigmoid_f(beta_raw[(size_t)b * num_v_heads + hv]);
    const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

    Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const float sk = s_k[k_base + kk];
        Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
        col[kk] = sv;
        kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
    }
    s_part_kv[warp][lane] = kv_p;
    __syncthreads();

    Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
    }

    const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
    Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const float sk = s_k[k_base + kk];
        const float sq = s_q[k_base + kk];
        Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
        col[kk] = sv;
        ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
    }
    s_part_ov[warp][lane] = ov_p;
    __syncthreads();

    // Write updated state back to HBM first (overlaps with warp-0 output reduction!)
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        gdn_state_store_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
    }

    if constexpr (FUSE_NORM_GATE_Q8) {
        gdn_fused_norm_gate_q8_epilogue<V_SPLITS>(
            s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
            (size_t)b, hv, num_v_heads, v_split, warp, lane);
    } else {
        if (warp == 0) {
            Vec o = s_part_ov[0][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                o = gdn_vec_add<V_SPLITS>(o, s_part_ov[w][lane]);
            }
            gdn_vec_store_f32_aligned<V_SPLITS>(out + (size_t)b * num_v_heads * 128 + hv * 128 + v_base, lane, o);
        }
        __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

// 2D-parallel causal depthwise conv1d (K=4) + SiLU for prefill (rows >= 16):
// Launches (C/256) * ceil(rows/16) = 1,024..4,096 CTAs instead of 32 CTAs!
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_silu_prefill_kernel(
    const float* __restrict__ qkv_in,    // [rows, C]
    const float* __restrict__ conv_w,    // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    const uint64_t* __restrict__ conv_state_ptr_dev, // optional 1-elem device ptr table
    float* __restrict__ qkv_out,         // [rows, C]
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r0 = blockIdx.y * 16;
    if (c >= C || r0 >= rows) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* eff_conv = (conv_state_ptr_dev != nullptr)
        ? reinterpret_cast<float*>(*conv_state_ptr_dev)
        : conv_state;
    float* st = eff_conv + (size_t)c * 3;
    barbatos_pdl_wait();

    float s0, s1, s2;
    if (r0 == 0) {
        s0 = st[0];
        s1 = st[1];
        s2 = st[2];
    } else {
        // r0 >= 16, so r0-3, r0-2, r0-1 are strictly in [0, rows)
        s0 = qkv_in[(size_t)(r0 - 3) * C + c];
        s1 = qkv_in[(size_t)(r0 - 2) * C + c];
        s2 = qkv_in[(size_t)(r0 - 1) * C + c];
    }
    const int r_end = min(rows, r0 + 16);
    for (int r = r0; r < r_end; ++r) {
        const float x = qkv_in[(size_t)r * C + c];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[(size_t)r * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    // Same thread in blockIdx.y == 0 that read st[0..2] writes the new tail state (rows >= 16 >= 3):
    // eliminates any inter-CTA read/write race on conv_state!
    if (r0 == 0) {
        st[0] = qkv_in[(size_t)(rows - 3) * C + c];
        st[1] = qkv_in[(size_t)(rows - 2) * C + c];
        st[2] = qkv_in[(size_t)(rows - 1) * C + c];
    }
    barbatos_pdl_launch_dependents();
}

// Snapshot-capturing causal depthwise conv1d + SiLU for speculative block verify (rows <= 16).
// Writes intermediate post-step state `r < rows - 1` into `conv_snaps[r * C * 3 + c * 3 .. +3]`
// and final state `r == rows - 1` into `conv_state` (so full acceptance requires ZERO rollback copy!).
__global__ void qwen4_gdn_conv1d_silu_snap_kernel(
    const float* __restrict__ qkv_in,    // [rows, C]
    const float* __restrict__ conv_w,    // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    float* __restrict__ conv_snaps,      // [rows, C, 3] (out, steps 0..rows-2)
    float* __restrict__ qkv_out,         // [rows, C]
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = conv_state + (size_t)c * 3;
    barbatos_pdl_wait();
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    for (int r = 0; r < rows; ++r) {
        const float x = qkv_in[(size_t)r * C + c];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(size_t)r * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snaps != nullptr && r + 1 < rows) {
            float* sn = conv_snaps + ((size_t)r * C + c) * 3;
            sn[0] = s0;
            sn[1] = s1;
            sn[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    barbatos_pdl_launch_dependents();
}

// Vectorized float4 (LDG.128/STG.128) zero-spill Gated Delta Rule recurrence for head_dim == 128.
// Grid: (num_v_heads, V_SPLITS), Block: 256 (8 warps x 16 k-rows, 32 lanes x (4/V_SPLITS) v-cols, STACK:0!).
template <bool FUSE_NORM_GATE_Q8, bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const uint64_t* __restrict__ ssm_state_ptr_dev,
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    if (hv >= num_v_heads) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;    // 0..255
    const int lane = tid & 31;      // 0..31 -> v_vec index
    const int warp = tid >> 5;      // 0..7  -> k_blk (16 k-rows per warp)
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    uint8_t* st_base = (ssm_state_ptr_dev != nullptr)
        ? reinterpret_cast<uint8_t*>(*ssm_state_ptr_dev)
        : reinterpret_cast<uint8_t*>(ssm_state);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < rows; ++r) {
        const float* row_qkv = qkv_silu + (size_t)r * conv_dim;
        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            qv = row_qkv[q_off + tid];
            kv = row_qkv[k_off + tid];
            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = kv * s_k_inv;
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)r * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)r * num_v_heads + hv]);
        const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if constexpr (FUSE_NORM_GATE_Q8) {
            if constexpr (V_SPLITS == 1) {
                if (r + 1 == rows) {
                    // Store final updated state before last-step epilogue (frees col[16] registers & overlaps HBM write!).
#pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        gdn_state_store_v<STATE_FP16, V_SPLITS>(
                            st_head, st_scales,
                            (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
                    }
                }
                gdn_fused_norm_gate_q8_epilogue<1>(
                    s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
                    (size_t)r, hv, num_v_heads, v_split, warp, lane);
            } else {
                gdn_fused_vsplit_stage_step<V_SPLITS>(
                    s_part_ov, (size_t)r, hv, num_v_heads, v_split, warp, lane);
            }
        } else {
            if (warp == 0) {
                Vec ov = s_part_ov[0][lane];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    ov = gdn_vec_add<V_SPLITS>(ov, s_part_ov[w][lane]);
                }
                gdn_vec_store_f32_aligned<V_SPLITS>(out + (size_t)r * num_v_heads * 128 + hv * 128 + v_base, lane, ov);
            }
            __syncthreads();
        }
    }

    if constexpr (!(FUSE_NORM_GATE_Q8 && V_SPLITS == 1)) {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            gdn_state_store_v<STATE_FP16, V_SPLITS>(
                st_head, st_scales,
                (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
        }
    }
    if constexpr (FUSE_NORM_GATE_Q8 && V_SPLITS > 1) {
        gdn_fused_vsplit_finalize_steps<V_SPLITS>(
            &s_is_last, z_gate, norm_w, out_q8, rms_eps,
            0, rows, 0, hv, num_v_heads, warp, lane);
    }
    barbatos_pdl_launch_dependents();
}

// Vectorized Zero-snapshot Log-Only Gated Delta Rule recurrence for speculative block verify.
// Grid: (num_v_heads, V_SPLITS), Block: 256 (8 warps x 16 k-rows, 32 lanes x (4/V_SPLITS) v-cols, STACK:0!)
template <bool FUSE_NORM_GATE_Q8, bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_log_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_state,
    float* __restrict__ gdn_log_visit,
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    if (hv >= num_v_heads) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    const uint8_t* st_base = reinterpret_cast<const uint8_t*>(ssm_state);
    const uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    const float* st_scales =
        gdn_state_head_scales_const<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < rows; ++r) {
        const float* row_qkv = qkv_silu + (size_t)r * conv_dim;
        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            qv = row_qkv[q_off + tid];
            kv = row_qkv[k_off + tid];
            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sk_val = kv * s_k_inv;
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = sk_val;
            if (hv < num_k_heads && v_split == 0) {
                float* log_row = gdn_log_visit + (size_t)r * log_row_stride;
                log_row[hk * 128 + tid] = sk_val;
            }
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)r * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)r * num_v_heads + hv]);
        const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

        if (warp == 0) {
            float* log_row = gdn_log_visit + (size_t)r * log_row_stride;
            gdn_vec_store_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col, vt);
            if (lane == 0 && v_split == 0) {
                log_row[log_k_elems + log_v_elems + hv] = decay;
                log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
            }
        }

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if constexpr (FUSE_NORM_GATE_Q8) {
            if constexpr (V_SPLITS == 1) {
                gdn_fused_norm_gate_q8_epilogue<1>(
                    s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
                    (size_t)r, hv, num_v_heads, v_split, warp, lane);
            } else {
                gdn_fused_vsplit_stage_step<V_SPLITS>(
                    s_part_ov, (size_t)r, hv, num_v_heads, v_split, warp, lane);
            }
        } else {
            if (warp == 0) {
                Vec ov = s_part_ov[0][lane];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    ov = gdn_vec_add<V_SPLITS>(ov, s_part_ov[w][lane]);
                }
                gdn_vec_store_f32_aligned<V_SPLITS>(out + (size_t)r * num_v_heads * 128 + hv * 128 + v_base, lane, ov);
            }
            __syncthreads();
        }
    }
    if constexpr (FUSE_NORM_GATE_Q8 && V_SPLITS > 1) {
        gdn_fused_vsplit_finalize_steps<V_SPLITS>(
            &s_is_last, z_gate, norm_w, out_q8, rms_eps,
            0, rows, 0, hv, num_v_heads, warp, lane);
    }
    barbatos_pdl_launch_dependents();
}

// Vectorized Single-launch GPU commit/replay of ALL `n_lin` GDN SSM states!
// Grid: (num_v_heads, V_SPLITS, n_lin), Block: 256
template <bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_commit_all_128_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    float* __restrict__ ssm_base_all,
    const float* __restrict__ gdn_log_all,
    const int32_t* __restrict__ keep_len_dev,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int lin = blockIdx.z;
    if (hv >= num_v_heads || lin >= n_lin) return;
    // Wait for upstream PDL producer (e.g., on-device accept kernel writing `keep_len_dev[0]`)
    // BEFORE reading `keep_len_dev[0]`, and always signal downstream dependents even on early exit.
    barbatos_pdl_wait();
    const int eff_keep_len = (keep_len_dev != nullptr) ? keep_len_dev[0] : keep_len;
    if (eff_keep_len <= 0 || eff_keep_len > max_rows) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_split * V_PER_CTA + lane * V_PER_LANE;

    const size_t visit_bytes = gdn_state_visit_bytes<STATE_FP16>(num_v_heads);
    const size_t state_elem_bytes = gdn_state_elem_bytes<STATE_FP16>();
    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    const size_t log_visit_stride = (size_t)max_rows * log_row_stride;

    uint8_t* st_dst_base = reinterpret_cast<uint8_t*>(ssm_ptrs[lin]);
    uint8_t* st_dst = st_dst_base + (size_t)hv * 128 * 128 * state_elem_bytes;
    float* st_dst_scales =
        gdn_state_head_scales<STATE_FP16>(st_dst_base, num_v_heads, hv);
    uint8_t* st_base_head = nullptr;
    float* st_base_scales = nullptr;
    if (ssm_base_all != nullptr) {
        uint8_t* base_lin = reinterpret_cast<uint8_t*>(ssm_base_all)
            + (size_t)lin * visit_bytes;
        st_base_head = base_lin + (size_t)hv * 128 * 128 * state_elem_bytes;
        st_base_scales =
            gdn_state_head_scales<STATE_FP16>(base_lin, num_v_heads, hv);
    }
    const uint8_t* st_src =
        (from_base != 0 && st_base_head != nullptr) ? st_base_head : st_dst;
    const float* st_src_scales =
        (from_base != 0 && st_base_head != nullptr) ? st_base_scales : st_dst_scales;
    const float* log_visit = gdn_log_all + (size_t)lin * log_visit_stride;

    __shared__ float s_k[128];
    __shared__ Vec s_part_kv[8][32];

    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const size_t elem = (size_t)(k_base + kk) * 128 + (size_t)v_col;
        const Vec sv =
            gdn_state_load_v<STATE_FP16, V_SPLITS>(st_src, st_src_scales, elem);
        col[kk] = sv;
        if (from_base == 0 && st_base_head != nullptr) {
            gdn_state_copy_v<STATE_FP16, V_SPLITS>(
                st_base_head, st_base_scales, st_src, st_src_scales, elem);
        }
    }

    for (int r = 0; r < eff_keep_len; ++r) {
        const float* log_row = log_visit + (size_t)r * log_row_stride;
        if (tid < 128) s_k[tid] = log_row[hk * 128 + tid];
        const Vec vt = gdn_vec_load_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col);
        const float decay = log_row[log_k_elems + log_v_elems + hv];
        const float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        __syncthreads();

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            col[kk] = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        gdn_state_store_v<STATE_FP16, V_SPLITS>(
            st_dst, st_dst_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
    }
    barbatos_pdl_launch_dependents();
}

// Single-launch GPU rollback of ALL `n_lin` GDN conv1d states (replaces 54 cudaMemcpyD2DAsync calls!).
// Grid: ((conv_elems + 255) / 256, n_lin), Block: 256
__global__ void __launch_bounds__(256) qwen4_gdn_conv_commit_all_kernel(
    const uint64_t* __restrict__ conv_ptrs,
    const float* __restrict__ conv_snaps_all,
    int32_t n_lin,
    int32_t max_snaps,
    int32_t snap_idx,
    int32_t conv_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int lin = blockIdx.y;
    if (idx >= conv_elems || lin >= n_lin) return;
    float* dst = reinterpret_cast<float*>(conv_ptrs[lin]);
    const float* src = conv_snaps_all + ((size_t)lin * max_snaps + (size_t)snap_idx) * conv_elems;
    dst[idx] = src[idx];
}

// Single-lane (B=1) device-keep_len GDN conv1d rollback across ALL `n_lin` visits.
// No-op when `keep_len_dev[0] >= k_steps` (all drafts accepted); rolls back to `keep_len - 1` otherwise.
__global__ void __launch_bounds__(256) qwen4_gdn_conv_commit_all_dev_keep_kernel(
    const uint64_t* __restrict__ conv_ptrs,
    const float* __restrict__ conv_snaps_all,
    const int32_t* __restrict__ keep_len_dev,
    int32_t n_lin,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t conv_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int lin = blockIdx.y;
    if (idx >= conv_elems || lin >= n_lin) return;
    barbatos_pdl_wait();
    const int keep_len = keep_len_dev[0];
    if (keep_len <= 0 || keep_len >= k_steps) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int snap_idx = keep_len - 1;
    if (snap_idx >= max_snaps) {
        barbatos_pdl_launch_dependents();
        return;
    }
    float* dst = reinterpret_cast<float*>(conv_ptrs[lin]);
    const float* src = conv_snaps_all + ((size_t)lin * max_snaps + (size_t)snap_idx) * conv_elems;
    dst[idx] = src[idx];
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Chunked Parallel WY-Transform GDN Prefill (BT=16, SM 12.0 TF32 Tensor Cores)
// Exact algebraic equivalent of token-serial Gated Delta Rule recurrence!
// Grid: (num_v_heads, 4) = 128 CTAs, Block: 256 threads (8 warps), ~42 KiB SMEM (2 CTAs/SM -> 1 wave!).
// ============================================================================
__device__ __forceinline__ uint32_t gdn_f32_to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ void gdn_mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t gdn_f32x2_to_bf16x2(float f0, float f1) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float gdn_bf16_u16_to_f32(uint16_t bits) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = bits;
    return __bfloat162float(b);
}

__device__ __forceinline__ void gdn_mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Lock-free last-CTA-wins chunk epilogue for WY16/WY32 prefill:
// Once all NUM_V_TILES CTAs for (chunk_idx, hv) have written their slice of `out`,
// the final CTA reads those B rows directly from L2 (~16 KiB/head), applies per-head
// RMSNorm + sigmoid(z) gate, and quantizes directly into `out_q8` (eliminating the
// separate `gdn_norm_gate_q8_1row_f32` launch + HBM round-trip!).
template <int NUM_V_TILES>
__device__ __forceinline__ void gdn_wy_fused_norm_gate_q8_chunk(
    int* s_is_last,
    float s_rms_red[2][4],
    const float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int c0,
    int B,
    int chunk_idx,
    int hv,
    int num_v_heads,
    int tid
) {
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const size_t slot = (size_t)chunk_idx * (size_t)num_v_heads + (size_t)hv;
        const unsigned int prev = atomicAdd(&g_gdn_wy_done[slot], 1u);
        if (prev + 1u == (unsigned int)NUM_V_TILES) {
            atomicExch(&g_gdn_wy_done[slot], 0u);
            *s_is_last = 1;
        } else {
            *s_is_last = 0;
        }
    }
    __syncthreads();
    if (*s_is_last == 0) return;

    const int row_half = tid >> 7;      // 0 or 1 (2 rows in parallel across 256 threads!)
    const int d = tid & 127;            // 0..127
    const int sub_warp = d >> 5;        // 0..3 (4 Q8_1 blocks of 32 per head)
    const int lane = d & 31;            // 0..31
    const float nw = norm_w[d];
    const size_t out_stride = (size_t)num_v_heads * 128;

    for (int r0 = 0; r0 < B; r0 += 2) {
        const int r = r0 + row_half;
        float xv = 0.0f;
        size_t head_base = 0;
        if (r < B) {
            head_base = (size_t)(c0 + r) * out_stride + (size_t)hv * 128;
            xv = gdn_ld_cg_f32(&out[head_base + d]);
        }
        const float sq = warp_sum_gdn(xv * xv);
        if (lane == 0) s_rms_red[row_half][sub_warp] = sq;
        __syncthreads();
        if (sub_warp == 0) {
            float tot = (lane < 4) ? s_rms_red[row_half][lane] : 0.0f;
            tot = warp_sum_gdn(tot);
            if (lane == 0) s_rms_red[row_half][0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
        }
        __syncthreads();
        if (r < B) {
            const float y = (xv * s_rms_red[row_half][0] * nw) * sigmoid_f(z_gate[head_base + d]);
            const float amax = warp_max_gdn(fabsf(y));
            const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            GdnSmemQ8_1* dst = out_q8 + ((size_t)(c0 + r) * (size_t)num_v_heads + (size_t)hv) * 4 + sub_warp;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
        __syncthreads();
    }
}

// XOR swizzle helpers for bank-conflict-free WY-16 shared memory:
// - GDN_S_COL(r, c): s_S[128][16] — 0 bank conflicts on MMA B-reads, float2 LDS/STS.64, and float4 init/store.
// - GDN_K_COL(r, c): s_k/s_qw[16][128] — 0 bank conflicts on all MMA reads & float4 stores.
#define GDN_S_COL(r, c) ((c) ^ ((((r) >> 1) & 1) << 3))
#define GDN_K_COL(r, c) ((c) ^ ((((r) & 3) << 3) | ((r) & 4)))

// Chunked WY-16 Gated DeltaNet prefill kernel (V_TILE=16, 256 CTAs = 32 heads x 8 V-tiles, 256 threads).
// Saturates all 188 Blackwell SMs in a single wave, eliminates local memory spills (STACK=0),
// overlaps T=(I+A)^-1 with O_inter, fuses U=T@(beta*V) into TF32 MMA, and halves barriers (15 -> 8).
template <bool STATE_FP16, bool FUSE_NORM_GATE_Q8 = false>
__global__ void __launch_bounds__(256, 2) qwen4_gdn_prefill_wy16_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const uint64_t* __restrict__ ssm_state_ptr_dev,
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    if (hv >= num_v_heads || v_blk >= 8) return;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int grp = lane >> 2;     // 0..7
    const int t4 = lane & 3;       // 0..3
    const int vr_i = tid >> 4;     // 0..15
    const int vr_c = tid & 15;     // 0..15

    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128 + v_blk * 16;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_S[128][16];    //  8,192 B: recurrent state S[k, v_local] (GDN_S_COL)
    __shared__ float s_k[16][128];    //  8,192 B: L2-normalized K (GDN_K_COL)
    __shared__ float s_qw[16][128];   //  8,192 B: L2-normalized Q, overwritten by W (GDN_K_COL)
    __shared__ union {
        struct {
            float qk[16][64];         //  4,096 B: Phase 2 QK split partials
            float kk[16][64];         //  4,096 B: Phase 2 KK split partials
        } red2;
        struct {
            float o[16][17];          //  1,088 B: O_inter [16][16]
            float u[16][17];          //  1,088 B: U -> U_tilde [16][16]
            float v[16][17];          //  1,088 B: beta * V [16][16]
            float tmp[4][16][17];     //  4,352 B: split-K merge buffer
        } work;
    } sm;                             //  8,192 B
    __shared__ float s_T[16][17];     //  1,088 B: A -> T = (I + A)^-1
    __shared__ float s_M[16][17];     //  1,088 B: intra-chunk causal attention M
    __shared__ float s_G[16];         //     64 B: cumulative log-decay G_i
    __shared__ float s_beta[16];      //     64 B: beta_i
    __shared__ float s_expG[16];      //     64 B: exp(G_i)
    __shared__ float s_bexpG[16];     //     64 B: beta_i * exp(G_i)
    __shared__ float s_eg[16];        //     64 B: exp(G_{B-1} - G_i)
    __shared__ float s_decay_end;     //      4 B: exp(G_{B-1})
    __shared__ int s_wy_is_last;
    __shared__ float s_wy_rms_red[2][4];

    barbatos_pdl_wait();
    uint8_t* st_base = (ssm_state_ptr_dev != nullptr)
        ? reinterpret_cast<uint8_t*>(*ssm_state_ptr_dev)
        : reinterpret_cast<uint8_t*>(ssm_state);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);
    // Vectorized float4 load of S[128, 16] (512 float4s = 2 per thread)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = gdn_state_load_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4);
        *reinterpret_cast<float4*>(&s_S[kk][GDN_S_COL(kk, c4)]) = sv;
    }
    __syncthreads();

    for (int c0 = 0; c0 < rows; c0 += 16) {
        const int B = min(16, rows - c0);

        // Phase 1: Vectorized float4 load & L2-normalize Q and K, preload V into regs,
        // and warp-parallel Hillis-Steele prefix scan for G/beta/expG/bexpG/eg.
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = warp + pass * 8;
            const int cs = GDN_K_COL(i, lane << 2);
            if (i < B) {
                const float* rq = qkv_silu + (size_t)(c0 + i) * conv_dim;
                const float4 qv = *reinterpret_cast<const float4*>(rq + q_off + (lane << 2));
                const float4 kv = *reinterpret_cast<const float4*>(rq + k_off + (lane << 2));
                const float q_inv = rsqrtf(warp_sum_gdn(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w) + 1e-6f) * q_scale;
                const float k_inv = rsqrtf(warp_sum_gdn(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
                *reinterpret_cast<float4*>(&s_qw[i][cs]) = make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv);
                *reinterpret_cast<float4*>(&s_k[i][cs])  = make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
            } else {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&s_qw[i][cs]) = z4;
                *reinterpret_cast<float4*>(&s_k[i][cs])  = z4;
            }
        }
        const float v_raw = (vr_i < B) ? qkv_silu[(size_t)(c0 + vr_i) * conv_dim + v_off + vr_c] : 0.0f;
        if (tid < 16) {
            const int i = tid;
            float gi = 0.0f;
            float bi = 0.0f;
            if (i < B) {
                gi = a_val * softplus_f(alpha[(size_t)(c0 + i) * num_v_heads + hv] + dt_b);
                bi = sigmoid_f(beta_raw[(size_t)(c0 + i) * num_v_heads + hv]);
            }
            float g_acc = gi;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float up = __shfl_up_sync(0xFFFFu, g_acc, off, 16);
                if (i >= off) g_acc += up;
            }
            const float g_end = __shfl_sync(0xFFFFu, g_acc, B - 1, 16);
            s_G[i] = g_acc;
            if (i < B) {
                const float egi = __expf(g_acc);
                s_beta[i] = bi;
                s_expG[i] = egi;
                s_bexpG[i] = bi * egi;
                s_eg[i] = __expf(g_end - g_acc);
            } else {
                s_beta[i] = 0.0f;
                s_expG[i] = 0.0f;
                s_bexpG[i] = 0.0f;
                s_eg[i] = 0.0f;
            }
            if (i == 0) s_decay_end = __expf(g_end);
        }
        __syncthreads();  // Barrier #1

        // Phase 2: QK and KK via SM 12.0 TF32 Tensor Cores (4 K-splits x 2 N-tiles = 8 warps),
        // reduced into BOTH s_M and s_T in ONE pass with ONE expf(G_i - G_j)!
        {
            const int wk = warp & 3;
            const int nt = warp >> 2;
            const int n0 = nt * 8;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 32; k0 < (wk + 1) * 32; k0 += 8) {
                const uint32_t b0  = gdn_f32_to_tf32(s_k [n0 + grp][GDN_K_COL(n0 + grp, k0 + t4    )]);
                const uint32_t b1  = gdn_f32_to_tf32(s_k [n0 + grp][GDN_K_COL(n0 + grp, k0 + t4 + 4)]);
                const uint32_t qa0 = gdn_f32_to_tf32(s_qw[grp     ][GDN_K_COL(grp,      k0 + t4    )]);
                const uint32_t qa1 = gdn_f32_to_tf32(s_qw[grp + 8 ][GDN_K_COL(grp + 8,  k0 + t4    )]);
                const uint32_t qa2 = gdn_f32_to_tf32(s_qw[grp     ][GDN_K_COL(grp,      k0 + t4 + 4)]);
                const uint32_t qa3 = gdn_f32_to_tf32(s_qw[grp + 8 ][GDN_K_COL(grp + 8,  k0 + t4 + 4)]);
                gdn_mma_m16n8k8_tf32(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, b0, b1);

                const uint32_t ka0 = gdn_f32_to_tf32(s_k [grp     ][GDN_K_COL(grp,      k0 + t4    )]);
                const uint32_t ka1 = gdn_f32_to_tf32(s_k [grp + 8 ][GDN_K_COL(grp + 8,  k0 + t4    )]);
                const uint32_t ka2 = gdn_f32_to_tf32(s_k [grp     ][GDN_K_COL(grp,      k0 + t4 + 4)]);
                const uint32_t ka3 = gdn_f32_to_tf32(s_k [grp + 8 ][GDN_K_COL(grp + 8,  k0 + t4 + 4)]);
                gdn_mma_m16n8k8_tf32(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, b0, b1);
            }
            const int col_base = nt * 32 + wk * 8 + 2 * t4;
            sm.red2.qk[grp    ][col_base    ] = qk0;
            sm.red2.qk[grp    ][col_base + 1] = qk1;
            sm.red2.qk[grp + 8][col_base    ] = qk2;
            sm.red2.qk[grp + 8][col_base + 1] = qk3;
            sm.red2.kk[grp    ][col_base    ] = kk0;
            sm.red2.kk[grp    ][col_base + 1] = kk1;
            sm.red2.kk[grp + 8][col_base    ] = kk2;
            sm.red2.kk[grp + 8][col_base + 1] = kk3;
            __syncthreads();  // Barrier #2

            const int i = vr_i;
            const int j = vr_c;
            if (i < B && j <= i) {
                const int bc = (j >> 3) * 32 + (j & 7);
                const float eij = __expf(s_G[i] - s_G[j]);
                const float d_qk = sm.red2.qk[i][bc] + sm.red2.qk[i][bc + 8] + sm.red2.qk[i][bc + 16] + sm.red2.qk[i][bc + 24];
                s_M[i][j] = eij * d_qk;
                if (j < i) {
                    const float d_kk = sm.red2.kk[i][bc] + sm.red2.kk[i][bc + 8] + sm.red2.kk[i][bc + 16] + sm.red2.kk[i][bc + 24];
                    s_T[i][j] = s_beta[i] * eij * d_kk;
                } else {
                    s_T[i][j] = 1.0f;
                }
            } else {
                s_M[i][j] = 0.0f;
                s_T[i][j] = 0.0f;
            }
        }
        __syncthreads();  // Barrier #3 (sm.red2 dead, sm.work live)

        // Phase 3: OVERLAPPED!
        // - All threads store preloaded beta*V into sm.work.v
        // - Warp 0 solves T = (I + A)^-1 in-place with ZERO local memory spill (STACK=0!)
        // - Warps 4..7 compute O_inter[16, 16] = (diag(e^G)*Q) @ S via TF32 MMA (2 V-tiles x 2 K-splits)
        sm.work.v[vr_i][vr_c] = s_beta[vr_i] * v_raw;
        if (tid < 16) {
            const int j = tid;
            for (int i = 1; i < B; ++i) {
                const float a_ij = s_T[i][j];
                float sum = -a_ij;
                for (int m = 1; m < i; ++m) {
                    const float a_im = __shfl_sync(0xFFFFu, a_ij, m, 16);
                    if (j < m) sum = fmaf(-a_im, s_T[m][j], sum);
                }
                __syncwarp(0xFFFFu);
                if (j < i) s_T[i][j] = sum;
                __syncwarp(0xFFFFu);
            }
        } else if (warp >= 4) {
            const int wv = (warp - 4) & 1;
            const int wk = (warp - 4) >> 1;
            const int v0 = wv * 8;
            const float g0 = s_expG[grp];
            const float g1 = s_expG[grp + 8];
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 64; k0 < (wk + 1) * 64; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(g0 * s_qw[grp    ][GDN_K_COL(grp,     k0 + t4    )]);
                const uint32_t a1 = gdn_f32_to_tf32(g1 * s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4    )]);
                const uint32_t a2 = gdn_f32_to_tf32(g0 * s_qw[grp    ][GDN_K_COL(grp,     k0 + t4 + 4)]);
                const uint32_t a3 = gdn_f32_to_tf32(g1 * s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4 + 4)]);
                const uint32_t b0 = gdn_f32_to_tf32(s_S[k0 + t4    ][GDN_S_COL(k0 + t4,     v0 + grp)]);
                const uint32_t b1 = gdn_f32_to_tf32(s_S[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, v0 + grp)]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            float (*dst_o)[17] = (wk == 0) ? sm.work.o : sm.work.tmp[0];
            dst_o[grp    ][v0 + 2 * t4    ] = acc0;
            dst_o[grp    ][v0 + 2 * t4 + 1] = acc1;
            dst_o[grp + 8][v0 + 2 * t4    ] = acc2;
            dst_o[grp + 8][v0 + 2 * t4 + 1] = acc3;
        }
        __syncthreads();  // Barrier #4

        // Phase 4: Merge O_inter + compute W[16, 128] = T@(bexpG*K) AND U[16, 16] = T@(beta*V) via TF32 MMA!
        sm.work.o[vr_i][vr_c] += sm.work.tmp[0][vr_i][vr_c];
        {
            const int d0 = warp * 16;
            float w0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            const int uv0 = warp * 8;
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(s_T[grp    ][k0 + t4    ]);
                const uint32_t a1 = gdn_f32_to_tf32(s_T[grp + 8][k0 + t4    ]);
                const uint32_t a2 = gdn_f32_to_tf32(s_T[grp    ][k0 + t4 + 4]);
                const uint32_t a3 = gdn_f32_to_tf32(s_T[grp + 8][k0 + t4 + 4]);
                const float s0 = s_bexpG[k0 + t4    ];
                const float s1 = s_bexpG[k0 + t4 + 4];
                const uint32_t b00 = gdn_f32_to_tf32(s0 * s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + grp)]);
                const uint32_t b01 = gdn_f32_to_tf32(s1 * s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + grp)]);
                gdn_mma_m16n8k8_tf32(w0[0], w0[1], w0[2], w0[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_f32_to_tf32(s0 * s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + 8 + grp)]);
                const uint32_t b11 = gdn_f32_to_tf32(s1 * s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + 8 + grp)]);
                gdn_mma_m16n8k8_tf32(w1[0], w1[1], w1[2], w1[3], a0, a1, a2, a3, b10, b11);
                if (warp < 2) {
                    const uint32_t bv0 = gdn_f32_to_tf32(sm.work.v[k0 + t4    ][uv0 + grp]);
                    const uint32_t bv1 = gdn_f32_to_tf32(sm.work.v[k0 + t4 + 4][uv0 + grp]);
                    gdn_mma_m16n8k8_tf32(u0, u1, u2, u3, a0, a1, a2, a3, bv0, bv1);
                }
            }
            s_qw[grp    ][GDN_K_COL(grp,     d0 + 2 * t4    )] = w0[0];
            s_qw[grp    ][GDN_K_COL(grp,     d0 + 2 * t4 + 1)] = w0[1];
            s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 2 * t4    )] = w0[2];
            s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 2 * t4 + 1)] = w0[3];
            s_qw[grp    ][GDN_K_COL(grp,     d0 + 8 + 2 * t4    )] = w1[0];
            s_qw[grp    ][GDN_K_COL(grp,     d0 + 8 + 2 * t4 + 1)] = w1[1];
            s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 8 + 2 * t4    )] = w1[2];
            s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 8 + 2 * t4 + 1)] = w1[3];
            if (warp < 2) {
                sm.work.u[grp    ][uv0 + 2 * t4    ] = u0;
                sm.work.u[grp    ][uv0 + 2 * t4 + 1] = u1;
                sm.work.u[grp + 8][uv0 + 2 * t4    ] = u2;
                sm.work.u[grp + 8][uv0 + 2 * t4 + 1] = u3;
            }
        }
        __syncthreads();  // Barrier #5

        // Phase 5: U_tilde[16, 16] = U - W @ S via TF32 MMA (2 V-tiles x 4 K-splits = all 8 warps, 4 MMAs/warp!)
        {
            const int wv = warp & 1;
            const int wk = warp >> 1;
            const int v0 = wv * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 32; k0 < (wk + 1) * 32; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(s_qw[grp    ][GDN_K_COL(grp,     k0 + t4    )]);
                const uint32_t a1 = gdn_f32_to_tf32(s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4    )]);
                const uint32_t a2 = gdn_f32_to_tf32(s_qw[grp    ][GDN_K_COL(grp,     k0 + t4 + 4)]);
                const uint32_t a3 = gdn_f32_to_tf32(s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4 + 4)]);
                const uint32_t b0 = gdn_f32_to_tf32(s_S[k0 + t4    ][GDN_S_COL(k0 + t4,     v0 + grp)]);
                const uint32_t b1 = gdn_f32_to_tf32(s_S[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, v0 + grp)]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            sm.work.tmp[wk][grp    ][v0 + 2 * t4    ] = acc0;
            sm.work.tmp[wk][grp    ][v0 + 2 * t4 + 1] = acc1;
            sm.work.tmp[wk][grp + 8][v0 + 2 * t4    ] = acc2;
            sm.work.tmp[wk][grp + 8][v0 + 2 * t4 + 1] = acc3;
            __syncthreads();  // Barrier #6
            sm.work.u[vr_i][vr_c] -= (
                sm.work.tmp[0][vr_i][vr_c] + sm.work.tmp[1][vr_i][vr_c] +
                sm.work.tmp[2][vr_i][vr_c] + sm.work.tmp[3][vr_i][vr_c]);
        }
        __syncthreads();  // Barrier #7

        // Phase 6: Final chunk outputs O[16, 16] = O_inter + M @ U_tilde (1 thread/output)
        // + State update S[128, 16] (warp owns disjoint 16 rows -> ZERO mid-step barrier!)
        if (vr_i < B) {
            float ov = sm.work.o[vr_i][vr_c];
            for (int j = 0; j <= vr_i; ++j) {
                ov = fmaf(s_M[vr_i][j], sm.work.u[j][vr_c], ov);
            }
            out[(size_t)(c0 + vr_i) * num_v_heads * 128 + hv * 128 + v_blk * 16 + vr_c] = ov;
        }
        {
            const int kr = warp * 16;  // Disjoint 16 rows per warp!
            const float decay_end = s_decay_end;
            float s_acc[2][4];
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                const float2 r0 = *reinterpret_cast<const float2*>(&s_S[kr + grp    ][GDN_S_COL(kr + grp,     vr + 2 * t4)]);
                const float2 r1 = *reinterpret_cast<const float2*>(&s_S[kr + grp + 8][GDN_S_COL(kr + grp + 8, vr + 2 * t4)]);
                s_acc[nv][0] = decay_end * r0.x;
                s_acc[nv][1] = decay_end * r0.y;
                s_acc[nv][2] = decay_end * r1.x;
                s_acc[nv][3] = decay_end * r1.y;
            }
#pragma unroll
            for (int i0 = 0; i0 < 16; i0 += 8) {
                const float eg0 = s_eg[i0 + t4    ];
                const float eg1 = s_eg[i0 + t4 + 4];
                const uint32_t a0 = gdn_f32_to_tf32(eg0 * s_k[i0 + t4    ][GDN_K_COL(i0 + t4,     kr + grp    )]);
                const uint32_t a1 = gdn_f32_to_tf32(eg0 * s_k[i0 + t4    ][GDN_K_COL(i0 + t4,     kr + grp + 8)]);
                const uint32_t a2 = gdn_f32_to_tf32(eg1 * s_k[i0 + t4 + 4][GDN_K_COL(i0 + t4 + 4, kr + grp    )]);
                const uint32_t a3 = gdn_f32_to_tf32(eg1 * s_k[i0 + t4 + 4][GDN_K_COL(i0 + t4 + 4, kr + grp + 8)]);
#pragma unroll
                for (int nv = 0; nv < 2; ++nv) {
                    const int vr = nv * 8;
                    const uint32_t b0 = gdn_f32_to_tf32(sm.work.u[i0 + t4    ][vr + grp]);
                    const uint32_t b1 = gdn_f32_to_tf32(sm.work.u[i0 + t4 + 4][vr + grp]);
                    gdn_mma_m16n8k8_tf32(
                        s_acc[nv][0], s_acc[nv][1], s_acc[nv][2], s_acc[nv][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                *reinterpret_cast<float2*>(&s_S[kr + grp    ][GDN_S_COL(kr + grp,     vr + 2 * t4)]) = make_float2(s_acc[nv][0], s_acc[nv][1]);
                *reinterpret_cast<float2*>(&s_S[kr + grp + 8][GDN_S_COL(kr + grp + 8, vr + 2 * t4)]) = make_float2(s_acc[nv][2], s_acc[nv][3]);
            }
        }
        if constexpr (FUSE_NORM_GATE_Q8) {
            gdn_wy_fused_norm_gate_q8_chunk<8>(
                &s_wy_is_last, s_wy_rms_red, out, z_gate, norm_w, out_q8, rms_eps,
                c0, B, c0 >> 4, hv, num_v_heads, tid);
        }
        __syncthreads();  // Barrier #8
    }

    // Vectorized float4 writeback of S[128, 16]
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = *reinterpret_cast<const float4*>(&s_S[kk][GDN_S_COL(kk, c4)]);
        gdn_state_store_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4, sv);
    }
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Chunked WY-32 Gated DeltaNet prefill kernel (CHUNK=32, V_TILE=16, 256 CTAs).
// Halves sequential chunks (32 vs 64 per 1024 tokens), eliminates split-K on
// QK/KK and O_inter, uses exact 2x2 blockwise inversion T=(I+A)^-1 overlapped
// with O_inter, register-resident U->U_tilde fusion, and fits 2 CTAs/SM in
// 46.6 KiB STATIC SMEM on Blackwell SM 12.0 (100% SM saturation in 1 SINGLE WAVE!).
// ============================================================================
struct alignas(16) Wy32Smem {
    float s_S[128][16];    //  8,192 B (GDN_S_COL)
    float s_k[32][128];    // 16,384 B (GDN_K_COL)
    float s_qw[32][128];   // 16,384 B (GDN_K_COL)
    float s_MT[32][32];    //  4,096 B (GDN_K_COL: j<=i -> M[i][j], j>i -> T[j][i])
    float s_u[32][16];     //  2,048 B (GDN_S_COL)
    float s_G[32];         //    128 B
    float s_beta[32];      //    128 B
    float s_expG[32];      //    128 B
    float s_bexpG[32];     //    128 B
    float s_eg[32];        //    128 B
    float s_decay_end;     //      4 B
};                         // Total: 47,760 B (< 48 KiB STATIC SMEM -> guaranteed 2 CTAs/SM!)

__device__ __forceinline__ float wy32_get_T(
    const float s_MT[32][32], int r, int c, int B
) {
    if (r > c) return s_MT[c][GDN_K_COL(c, r)];
    return (r == c && r < B) ? 1.0f : 0.0f;
}

template <bool STATE_FP16>
__global__ void __launch_bounds__(256, 2) qwen4_gdn_prefill_wy32_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const uint64_t* __restrict__ ssm_state_ptr_dev,
    float* __restrict__ out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    __shared__ Wy32Smem sm;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    if (hv >= num_v_heads || v_blk >= 8) return;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int grp = lane >> 2;     // 0..7
    const int t4 = lane & 3;       // 0..3
    const int vr_i = tid >> 4;     // 0..15
    const int vr_c = tid & 15;     // 0..15

    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128 + v_blk * 16;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    barbatos_pdl_wait();
    uint8_t* st_base = (ssm_state_ptr_dev != nullptr)
        ? reinterpret_cast<uint8_t*>(*ssm_state_ptr_dev)
        : reinterpret_cast<uint8_t*>(ssm_state);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = gdn_state_load_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4);
        *reinterpret_cast<float4*>(&sm.s_S[kk][GDN_S_COL(kk, c4)]) = sv;
    }
    __syncthreads();

    for (int c0 = 0; c0 < rows; c0 += 32) {
        const int B = min(32, rows - c0);

        // Phase 1: float4 load & L2-normalize 32 rows of Q and K (4 rows/warp),
        // preload 32x16 V into registers (2 floats/thread), and 32-lane warp-0 prefix scan.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = warp + pass * 8;
            const int cs = GDN_K_COL(i, lane << 2);
            if (i < B) {
                const float* rq = qkv_silu + (size_t)(c0 + i) * conv_dim;
                const float4 qv = *reinterpret_cast<const float4*>(rq + q_off + (lane << 2));
                const float4 kv = *reinterpret_cast<const float4*>(rq + k_off + (lane << 2));
                const float q_inv = rsqrtf(warp_sum_gdn(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w) + 1e-6f) * q_scale;
                const float k_inv = rsqrtf(warp_sum_gdn(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
                *reinterpret_cast<float4*>(&sm.s_qw[i][cs]) = make_float4(qv.x * q_inv, qv.y * q_inv, qv.z * q_inv, qv.w * q_inv);
                *reinterpret_cast<float4*>(&sm.s_k[i][cs])  = make_float4(kv.x * k_inv, kv.y * k_inv, kv.z * k_inv, kv.w * k_inv);
            } else {
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&sm.s_qw[i][cs]) = z4;
                *reinterpret_cast<float4*>(&sm.s_k[i][cs])  = z4;
            }
        }
        const float v_raw0 = (vr_i < B) ? qkv_silu[(size_t)(c0 + vr_i) * conv_dim + v_off + vr_c] : 0.0f;
        const float v_raw1 = (vr_i + 16 < B) ? qkv_silu[(size_t)(c0 + vr_i + 16) * conv_dim + v_off + vr_c] : 0.0f;
        if (warp == 0) {
            const int i = lane;
            float gi = 0.0f;
            float bi = 0.0f;
            if (i < B) {
                gi = a_val * softplus_f(alpha[(size_t)(c0 + i) * num_v_heads + hv] + dt_b);
                bi = sigmoid_f(beta_raw[(size_t)(c0 + i) * num_v_heads + hv]);
            }
            float g_acc = gi;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xFFFFFFFFu, g_acc, off);
                if (i >= off) g_acc += up;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFu, g_acc, B - 1);
            sm.s_G[i] = g_acc;
            if (i < B) {
                const float egi = __expf(g_acc);
                sm.s_beta[i] = bi;
                sm.s_expG[i] = egi;
                sm.s_bexpG[i] = bi * egi;
                sm.s_eg[i] = __expf(g_end - g_acc);
            } else {
                sm.s_beta[i] = 0.0f;
                sm.s_expG[i] = 0.0f;
                sm.s_bexpG[i] = 0.0f;
                sm.s_eg[i] = 0.0f;
            }
            if (i == 0) sm.s_decay_end = __expf(g_end);
        }
        __syncthreads();  // Barrier #1

        // Phase 2: OVERLAPPED!
        // - Warps 0,1,4,5,6,7 compute the 6 lower-triangular 16x8 tiles of QK & KK (ZERO split-K!)
        //   and write directly to s_MT (lower = M, upper = A^T).
        // - Warps 2,3 simultaneously compute O_inter rows 0..15 (ZERO split-K!).
        if (warp == 2 || warp == 3) {
            const int v0 = (warp - 2) * 8;
            const float g0 = sm.s_expG[grp];
            const float g1 = sm.s_expG[grp + 8];
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(g0 * sm.s_qw[grp    ][GDN_K_COL(grp,     k0 + t4    )]);
                const uint32_t a1 = gdn_f32_to_tf32(g1 * sm.s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4    )]);
                const uint32_t a2 = gdn_f32_to_tf32(g0 * sm.s_qw[grp    ][GDN_K_COL(grp,     k0 + t4 + 4)]);
                const uint32_t a3 = gdn_f32_to_tf32(g1 * sm.s_qw[grp + 8][GDN_K_COL(grp + 8, k0 + t4 + 4)]);
                const uint32_t b0 = gdn_f32_to_tf32(sm.s_S[k0 + t4    ][GDN_S_COL(k0 + t4,     v0 + grp)]);
                const uint32_t b1 = gdn_f32_to_tf32(sm.s_S[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, v0 + grp)]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const int c_base = v0 + 2 * t4;
            const int out_stride = num_v_heads * 128;
            const int out_hv = hv * 128 + v_blk * 16 + c_base;
            if (grp < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + grp) * out_stride + out_hv) = make_float2(acc0, acc1);
            }
            if (grp + 8 < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + grp + 8) * out_stride + out_hv) = make_float2(acc2, acc3);
            }
        } else {
            const int m0 = (warp >> 2) * 16;
            const int n0 = (warp & 3) * 8;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 8) {
                const uint32_t b0  = gdn_f32_to_tf32(sm.s_k [n0 + grp    ][GDN_K_COL(n0 + grp,     k0 + t4    )]);
                const uint32_t b1  = gdn_f32_to_tf32(sm.s_k [n0 + grp    ][GDN_K_COL(n0 + grp,     k0 + t4 + 4)]);
                const uint32_t qa0 = gdn_f32_to_tf32(sm.s_qw[m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4    )]);
                const uint32_t qa1 = gdn_f32_to_tf32(sm.s_qw[m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4    )]);
                const uint32_t qa2 = gdn_f32_to_tf32(sm.s_qw[m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4 + 4)]);
                const uint32_t qa3 = gdn_f32_to_tf32(sm.s_qw[m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4 + 4)]);
                gdn_mma_m16n8k8_tf32(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, b0, b1);

                const uint32_t ka0 = gdn_f32_to_tf32(sm.s_k [m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4    )]);
                const uint32_t ka1 = gdn_f32_to_tf32(sm.s_k [m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4    )]);
                const uint32_t ka2 = gdn_f32_to_tf32(sm.s_k [m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4 + 4)]);
                const uint32_t ka3 = gdn_f32_to_tf32(sm.s_k [m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4 + 4)]);
                gdn_mma_m16n8k8_tf32(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, b0, b1);
            }
            const int r_arr[2] = {m0 + grp, m0 + grp + 8};
            const int c_arr[2] = {n0 + 2 * t4, n0 + 2 * t4 + 1};
            const float qk_arr[2][2] = {{qk0, qk1}, {qk2, qk3}};
            const float kk_arr[2][2] = {{kk0, kk1}, {kk2, kk3}};
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = r_arr[ri];
#pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    const int c = c_arr[ci];
                    if (c <= r) {
                        if (r < B) {
                            const float eij = __expf(sm.s_G[r] - sm.s_G[c]);
                            sm.s_MT[r][GDN_K_COL(r, c)] = eij * qk_arr[ri][ci];
                            if (c < r) sm.s_MT[c][GDN_K_COL(c, r)] = sm.s_beta[r] * eij * kk_arr[ri][ci];
                        } else {
                            sm.s_MT[r][GDN_K_COL(r, c)] = 0.0f;
                            if (c < r) sm.s_MT[c][GDN_K_COL(c, r)] = 0.0f;
                        }
                    }
                }
            }
        }
        __syncthreads();  // Barrier #2

        // Phase 3: OVERLAPPED!
        // - All threads store beta*V into sm.s_u (32x16)
        // - Warp 0 solves T00 = (I + A00)^-1 (16x16), Warp 1 solves T11 = (I + A11)^-1 (16x16)
        // - Warps 2,3 compute O_inter rows 16..31 (ZERO split-K!) directly to L1/L2-cached out
        sm.s_u[vr_i     ][GDN_S_COL(vr_i,      vr_c)] = sm.s_beta[vr_i     ] * v_raw0;
        sm.s_u[vr_i + 16][GDN_S_COL(vr_i + 16, vr_c)] = sm.s_beta[vr_i + 16] * v_raw1;
        if (warp == 0 && lane < 16) {
            const int j = lane;
            const int b0 = min(16, B);
            for (int i = 1; i < b0; ++i) {
                const float a_ij = (j < i) ? sm.s_MT[j][GDN_K_COL(j, i)] : 0.0f;
                float sum = -a_ij;
                for (int m = 1; m < i; ++m) {
                    const float a_im = __shfl_sync(0xFFFFu, a_ij, m, 16);
                    if (j < m) sum = fmaf(-a_im, sm.s_MT[j][GDN_K_COL(j, m)], sum);
                }
                __syncwarp(0xFFFFu);
                if (j < i) sm.s_MT[j][GDN_K_COL(j, i)] = sum;
                __syncwarp(0xFFFFu);
            }
        } else if (warp == 1 && lane < 16 && B > 16) {
            const int j_loc = lane;
            const int j = 16 + j_loc;
            const int b1 = B - 16;
            for (int i_loc = 1; i_loc < b1; ++i_loc) {
                const int i = 16 + i_loc;
                const float a_ij = (j_loc < i_loc) ? sm.s_MT[j][GDN_K_COL(j, i)] : 0.0f;
                float sum = -a_ij;
                for (int m_loc = 1; m_loc < i_loc; ++m_loc) {
                    const float a_im = __shfl_sync(0xFFFFu, a_ij, m_loc, 16);
                    if (j_loc < m_loc) sum = fmaf(-a_im, sm.s_MT[j][GDN_K_COL(j, 16 + m_loc)], sum);
                }
                __syncwarp(0xFFFFu);
                if (j_loc < i_loc) sm.s_MT[j][GDN_K_COL(j, i)] = sum;
                __syncwarp(0xFFFFu);
            }
        } else if (warp == 2 || warp == 3) {
            const int v0 = (warp - 2) * 8;
            const float g0 = sm.s_expG[16 + grp];
            const float g1 = sm.s_expG[24 + grp];
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(g0 * sm.s_qw[16 + grp][GDN_K_COL(16 + grp, k0 + t4    )]);
                const uint32_t a1 = gdn_f32_to_tf32(g1 * sm.s_qw[24 + grp][GDN_K_COL(24 + grp, k0 + t4    )]);
                const uint32_t a2 = gdn_f32_to_tf32(g0 * sm.s_qw[16 + grp][GDN_K_COL(16 + grp, k0 + t4 + 4)]);
                const uint32_t a3 = gdn_f32_to_tf32(g1 * sm.s_qw[24 + grp][GDN_K_COL(24 + grp, k0 + t4 + 4)]);
                const uint32_t b0 = gdn_f32_to_tf32(sm.s_S[k0 + t4    ][GDN_S_COL(k0 + t4,     v0 + grp)]);
                const uint32_t b1 = gdn_f32_to_tf32(sm.s_S[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, v0 + grp)]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const int c_base = v0 + 2 * t4;
            const int out_stride = num_v_heads * 128;
            const int out_hv = hv * 128 + v_blk * 16 + c_base;
            if (16 + grp < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + 16 + grp) * out_stride + out_hv) = make_float2(acc0, acc1);
            }
            if (24 + grp < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + 24 + grp) * out_stride + out_hv) = make_float2(acc2, acc3);
            }
        }
        __syncthreads();  // Barrier #3 (Q in s_qw is now dead!)

        // Phase 3b: Off-diagonal block inversion T10 = -T11 @ A10 @ T00 via 2 tiny 16x16 TF32 MMAs!
        // Uses dead s_qw[0..15][0..15] as scratch for X = A10 @ T00.
        if (B > 16) {
            if (warp < 2) {
                const int n0 = warp * 8;
                float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
#pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = gdn_f32_to_tf32(sm.s_MT[k0 + t4    ][GDN_K_COL(k0 + t4,     16 + grp)]);
                    const uint32_t a1 = gdn_f32_to_tf32(sm.s_MT[k0 + t4    ][GDN_K_COL(k0 + t4,     24 + grp)]);
                    const uint32_t a2 = gdn_f32_to_tf32(sm.s_MT[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, 16 + grp)]);
                    const uint32_t a3 = gdn_f32_to_tf32(sm.s_MT[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, 24 + grp)]);
                    const uint32_t b0 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, k0 + t4,     n0 + grp, B));
                    const uint32_t b1 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, k0 + t4 + 4, n0 + grp, B));
                    gdn_mma_m16n8k8_tf32(x0, x1, x2, x3, a0, a1, a2, a3, b0, b1);
                }
                const int cb = n0 + 2 * t4;
                sm.s_qw[grp    ][GDN_K_COL(grp,     cb    )] = x0;
                sm.s_qw[grp    ][GDN_K_COL(grp,     cb + 1)] = x1;
                sm.s_qw[grp + 8][GDN_K_COL(grp + 8, cb    )] = x2;
                sm.s_qw[grp + 8][GDN_K_COL(grp + 8, cb + 1)] = x3;
            }
            __syncthreads();  // Barrier #4
            if (warp < 2) {
                const int n0 = warp * 8;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 16 + grp, 16 + k0 + t4,     B));
                    const uint32_t a1 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 24 + grp, 16 + k0 + t4,     B));
                    const uint32_t a2 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 16 + grp, 16 + k0 + t4 + 4, B));
                    const uint32_t a3 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 24 + grp, 16 + k0 + t4 + 4, B));
                    const uint32_t b0 = gdn_f32_to_tf32(sm.s_qw[k0 + t4    ][GDN_K_COL(k0 + t4,     n0 + grp)]);
                    const uint32_t b1 = gdn_f32_to_tf32(sm.s_qw[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, n0 + grp)]);
                    gdn_mma_m16n8k8_tf32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                }
                const int c0_i = n0 + 2 * t4;
                const int c1_i = c0_i + 1;
                sm.s_MT[c0_i][GDN_K_COL(c0_i, 16 + grp)] = -t0;
                sm.s_MT[c1_i][GDN_K_COL(c1_i, 16 + grp)] = -t1;
                sm.s_MT[c0_i][GDN_K_COL(c0_i, 24 + grp)] = -t2;
                sm.s_MT[c1_i][GDN_K_COL(c1_i, 24 + grp)] = -t3;
            }
            __syncthreads();  // Barrier #5
        }

        // Phase 4: W[32, 128] = T @ (bexpG * K) (all 8 warps, 12 MMAs/warp)
        // + REGISTER-RESIDENT U[32, 16] = T @ (beta * V) on Warps 0..3 (held in regs into Phase 5!)
        float u_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int d0 = warp * 16;
            const int u_m0 = (warp >> 1) * 16;  // Warps 0,1 -> m0=0; Warps 2,3 -> m0=16
            const int u_v0 = (warp & 1) * 8;
            // Top 16 rows (m0 = 0): T is lower-triangular -> k0 in {0, 8} ONLY!
            float w0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, grp,     k0 + t4,     B));
                const uint32_t a1 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, grp + 8, k0 + t4,     B));
                const uint32_t a2 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, grp,     k0 + t4 + 4, B));
                const uint32_t a3 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, grp + 8, k0 + t4 + 4, B));
                const float s0 = sm.s_bexpG[k0 + t4    ];
                const float s1 = sm.s_bexpG[k0 + t4 + 4];
                const uint32_t b00 = gdn_f32_to_tf32(s0 * sm.s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + grp)]);
                const uint32_t b01 = gdn_f32_to_tf32(s1 * sm.s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + grp)]);
                gdn_mma_m16n8k8_tf32(w0[0], w0[1], w0[2], w0[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_f32_to_tf32(s0 * sm.s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + 8 + grp)]);
                const uint32_t b11 = gdn_f32_to_tf32(s1 * sm.s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + 8 + grp)]);
                gdn_mma_m16n8k8_tf32(w1[0], w1[1], w1[2], w1[3], a0, a1, a2, a3, b10, b11);
                if (warp < 2) {
                    const uint32_t bv0 = gdn_f32_to_tf32(sm.s_u[k0 + t4    ][GDN_S_COL(k0 + t4,     u_v0 + grp)]);
                    const uint32_t bv1 = gdn_f32_to_tf32(sm.s_u[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, u_v0 + grp)]);
                    gdn_mma_m16n8k8_tf32(u_reg[0], u_reg[1], u_reg[2], u_reg[3], a0, a1, a2, a3, bv0, bv1);
                }
            }
            sm.s_qw[grp    ][GDN_K_COL(grp,     d0 + 2 * t4    )] = w0[0];
            sm.s_qw[grp    ][GDN_K_COL(grp,     d0 + 2 * t4 + 1)] = w0[1];
            sm.s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 2 * t4    )] = w0[2];
            sm.s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 2 * t4 + 1)] = w0[3];
            sm.s_qw[grp    ][GDN_K_COL(grp,     d0 + 8 + 2 * t4    )] = w1[0];
            sm.s_qw[grp    ][GDN_K_COL(grp,     d0 + 8 + 2 * t4 + 1)] = w1[1];
            sm.s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 8 + 2 * t4    )] = w1[2];
            sm.s_qw[grp + 8][GDN_K_COL(grp + 8, d0 + 8 + 2 * t4 + 1)] = w1[3];

            // Bottom 16 rows (m0 = 16): k0 in {0, 8, 16, 24}
            float w2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 16 + grp, k0 + t4,     B));
                const uint32_t a1 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 24 + grp, k0 + t4,     B));
                const uint32_t a2 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 16 + grp, k0 + t4 + 4, B));
                const uint32_t a3 = gdn_f32_to_tf32(wy32_get_T(sm.s_MT, 24 + grp, k0 + t4 + 4, B));
                const float s0 = sm.s_bexpG[k0 + t4    ];
                const float s1 = sm.s_bexpG[k0 + t4 + 4];
                const uint32_t b00 = gdn_f32_to_tf32(s0 * sm.s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + grp)]);
                const uint32_t b01 = gdn_f32_to_tf32(s1 * sm.s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + grp)]);
                gdn_mma_m16n8k8_tf32(w2[0], w2[1], w2[2], w2[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_f32_to_tf32(s0 * sm.s_k[k0 + t4    ][GDN_K_COL(k0 + t4,     d0 + 8 + grp)]);
                const uint32_t b11 = gdn_f32_to_tf32(s1 * sm.s_k[k0 + t4 + 4][GDN_K_COL(k0 + t4 + 4, d0 + 8 + grp)]);
                gdn_mma_m16n8k8_tf32(w3[0], w3[1], w3[2], w3[3], a0, a1, a2, a3, b10, b11);
                if (warp == 2 || warp == 3) {
                    const uint32_t bv0 = gdn_f32_to_tf32(sm.s_u[k0 + t4    ][GDN_S_COL(k0 + t4,     u_v0 + grp)]);
                    const uint32_t bv1 = gdn_f32_to_tf32(sm.s_u[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, u_v0 + grp)]);
                    gdn_mma_m16n8k8_tf32(u_reg[0], u_reg[1], u_reg[2], u_reg[3], a0, a1, a2, a3, bv0, bv1);
                }
            }
            sm.s_qw[16 + grp][GDN_K_COL(16 + grp, d0 + 2 * t4    )] = w2[0];
            sm.s_qw[16 + grp][GDN_K_COL(16 + grp, d0 + 2 * t4 + 1)] = w2[1];
            sm.s_qw[24 + grp][GDN_K_COL(24 + grp, d0 + 2 * t4    )] = w2[2];
            sm.s_qw[24 + grp][GDN_K_COL(24 + grp, d0 + 2 * t4 + 1)] = w2[3];
            sm.s_qw[16 + grp][GDN_K_COL(16 + grp, d0 + 8 + 2 * t4    )] = w3[0];
            sm.s_qw[16 + grp][GDN_K_COL(16 + grp, d0 + 8 + 2 * t4 + 1)] = w3[1];
            sm.s_qw[24 + grp][GDN_K_COL(24 + grp, d0 + 8 + 2 * t4    )] = w3[2];
            sm.s_qw[24 + grp][GDN_K_COL(24 + grp, d0 + 8 + 2 * t4 + 1)] = w3[3];
            (void)u_m0;
        }
        __syncthreads();  // Barrier #6 (beta*V in s_u is now dead!)

        // Phase 5: U_tilde[32, 16] = U_reg - W @ S via TF32 MMA (all 8 warps = 2 M-tiles x 2 N-tiles x 2 K-splits)!
        // Warps 4..7 write hi K-split into dead s_u; Warps 0..3 fuse u_reg - ws_lo - s_u directly into s_u!
        {
            const int wk = warp >> 2;         // 0: K=0..63, 1: K=64..127
            const int w_loc = warp & 3;
            const int m0 = (w_loc >> 1) * 16;
            const int v0 = (w_loc & 1) * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 64; k0 < (wk + 1) * 64; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(sm.s_qw[m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4    )]);
                const uint32_t a1 = gdn_f32_to_tf32(sm.s_qw[m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4    )]);
                const uint32_t a2 = gdn_f32_to_tf32(sm.s_qw[m0 + grp    ][GDN_K_COL(m0 + grp,     k0 + t4 + 4)]);
                const uint32_t a3 = gdn_f32_to_tf32(sm.s_qw[m0 + grp + 8][GDN_K_COL(m0 + grp + 8, k0 + t4 + 4)]);
                const uint32_t b0 = gdn_f32_to_tf32(sm.s_S[k0 + t4    ][GDN_S_COL(k0 + t4,     v0 + grp)]);
                const uint32_t b1 = gdn_f32_to_tf32(sm.s_S[k0 + t4 + 4][GDN_S_COL(k0 + t4 + 4, v0 + grp)]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const int cb = v0 + 2 * t4;
            if (wk == 1) {
                sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb    )] = acc0;
                sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb + 1)] = acc1;
                sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb    )] = acc2;
                sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb + 1)] = acc3;
            }
            __syncthreads();  // Barrier #7
            if (wk == 0) {
                const float hi0 = sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb    )];
                const float hi1 = sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb + 1)];
                const float hi2 = sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb    )];
                const float hi3 = sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb + 1)];
                sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb    )] = u_reg[0] - (acc0 + hi0);
                sm.s_u[m0 + grp    ][GDN_S_COL(m0 + grp,     cb + 1)] = u_reg[1] - (acc1 + hi1);
                sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb    )] = u_reg[2] - (acc2 + hi2);
                sm.s_u[m0 + grp + 8][GDN_S_COL(m0 + grp + 8, cb + 1)] = u_reg[3] - (acc3 + hi3);
            }
        }
        __syncthreads();  // Barrier #8

        // Phase 6: Final outputs O[32, 16] = O_inter (from L1/L2 out) + M @ U_tilde -> out
        // + State update S[128, 16] (disjoint 16 rows/warp -> ZERO mid-step barrier!)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = vr_i + p * 16;
            if (r < B) {
                float* dst = out + (size_t)(c0 + r) * num_v_heads * 128 + hv * 128 + v_blk * 16 + vr_c;
                float ov = *dst;
                for (int j = 0; j <= r; ++j) {
                    ov = fmaf(sm.s_MT[r][GDN_K_COL(r, j)], sm.s_u[j][GDN_S_COL(j, vr_c)], ov);
                }
                *dst = ov;
            }
        }
        {
            const int kr = warp * 16;
            const float decay_end = sm.s_decay_end;
            float s_acc[2][4];
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                const float2 r0 = *reinterpret_cast<const float2*>(&sm.s_S[kr + grp    ][GDN_S_COL(kr + grp,     vr + 2 * t4)]);
                const float2 r1 = *reinterpret_cast<const float2*>(&sm.s_S[kr + grp + 8][GDN_S_COL(kr + grp + 8, vr + 2 * t4)]);
                s_acc[nv][0] = decay_end * r0.x;
                s_acc[nv][1] = decay_end * r0.y;
                s_acc[nv][2] = decay_end * r1.x;
                s_acc[nv][3] = decay_end * r1.y;
            }
#pragma unroll
            for (int i0 = 0; i0 < 32; i0 += 8) {
                const float eg0 = sm.s_eg[i0 + t4    ];
                const float eg1 = sm.s_eg[i0 + t4 + 4];
                const uint32_t a0 = gdn_f32_to_tf32(eg0 * sm.s_k[i0 + t4    ][GDN_K_COL(i0 + t4,     kr + grp    )]);
                const uint32_t a1 = gdn_f32_to_tf32(eg0 * sm.s_k[i0 + t4    ][GDN_K_COL(i0 + t4,     kr + grp + 8)]);
                const uint32_t a2 = gdn_f32_to_tf32(eg1 * sm.s_k[i0 + t4 + 4][GDN_K_COL(i0 + t4 + 4, kr + grp    )]);
                const uint32_t a3 = gdn_f32_to_tf32(eg1 * sm.s_k[i0 + t4 + 4][GDN_K_COL(i0 + t4 + 4, kr + grp + 8)]);
#pragma unroll
                for (int nv = 0; nv < 2; ++nv) {
                    const int vr = nv * 8;
                    const uint32_t b0 = gdn_f32_to_tf32(sm.s_u[i0 + t4    ][GDN_S_COL(i0 + t4,     vr + grp)]);
                    const uint32_t b1 = gdn_f32_to_tf32(sm.s_u[i0 + t4 + 4][GDN_S_COL(i0 + t4 + 4, vr + grp)]);
                    gdn_mma_m16n8k8_tf32(
                        s_acc[nv][0], s_acc[nv][1], s_acc[nv][2], s_acc[nv][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                *reinterpret_cast<float2*>(&sm.s_S[kr + grp    ][GDN_S_COL(kr + grp,     vr + 2 * t4)]) = make_float2(s_acc[nv][0], s_acc[nv][1]);
                *reinterpret_cast<float2*>(&sm.s_S[kr + grp + 8][GDN_S_COL(kr + grp + 8, vr + 2 * t4)]) = make_float2(s_acc[nv][2], s_acc[nv][3]);
            }
        }
        __syncthreads();  // Barrier #9
    }

    // Vectorized float4 writeback of S[128, 16]
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = *reinterpret_cast<const float4*>(&sm.s_S[kk][GDN_S_COL(kk, c4)]);
        gdn_state_store_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4, sv);
    }
    barbatos_pdl_launch_dependents();
}
#undef GDN_S_COL
#undef GDN_K_COL

// ============================================================================
// FlashQLA-style BF16 Tensor Core Chunked WY-32 GDN Prefill (CHUNK=32, V_TILE=16)
// Grid: (num_v_heads, 8) = 256 CTAs (100% SM saturation in 1 SINGLE WAVE on Blackwell's
// 188 SMs at 3 CTAs/SM!), Block: 256 (8 warps), 33.4 KiB static SMEM!
// - Converts s_k[32][128] & s_qw[32][128] to packed BF16 (16 KiB total vs 32 KiB FP32!),
//   keeping O_inter[32][16] in SMEM (ZERO global round-trip!) in ~32.6 KiB static SMEM.
// - Switches QK, KK, O_inter, W, U, W@S, Phase 6 M@U_tilde, and S update to native Blackwell
//   BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (2x TC peak,
//   8-bit exponent safe for exp(G)), while keeping S, exp(G), and T=(I+A)^-1 in FP32/TF32!
// - Uses native `__hmul2` on packed BF16x2 for `(bexpG * K)` and `(eg * K)`.
// - Replaces scalar SIMT Phase 6 loop with BF16 `m16n8k16` MMA accumulating directly into O_inter.
// - Optional lock-free fused per-head RMSNorm + sigmoid(z) + Q8_1 epilogue (FUSE_NORM_GATE_Q8).
// ============================================================================
#define GDN_K64_COL(r, c) ((c) ^ (((r) & 7) << 2))
#define GDN_S16_COL(r, c) ((c) ^ ((((r) >> 1) & 1) << 3))
#define GDN_32_COL(r, c)  ((c) ^ ((((r) & 3) ^ (((r) >> 2) & 1)) << 3))

struct alignas(16) Wy32Bf16Smem {
    float s_S[128][16];       //  8,192 B (GDN_S16_COL, FP32 recurrent state)
    uint32_t s_k[32][64];     //  8,192 B (GDN_K64_COL, packed bf16x2 = 32x128 BF16)
    uint32_t s_qw[32][64];    //  8,192 B (GDN_K64_COL, packed bf16x2 = Q -> T10 temp -> W)
    float s_MT[32][32];       //  4,096 B (GDN_32_COL, FP32: c<=r -> M[r,c], c>r -> A^T/T^T)
    float s_u[32][16];        //  2,048 B (GDN_S16_COL, FP32: beta*V -> U_tilde)
    float s_o[32][16];        //  2,048 B (GDN_S16_COL, FP32: O_inter held in SMEM!)
    float s_G[32];            //    128 B
    float s_beta[32];         //    128 B
    float s_expG[32];         //    128 B
    float s_bexpG[32];        //    128 B
    float s_eg[32];           //    128 B
    float s_rms_red[2][4];    //     32 B
    float s_decay_end;        //      4 B
    int s_is_last;            //      4 B
};                            // Total: 33,456 B (~32.7 KiB -> 3 CTAs/SM on SM120!)

__device__ __forceinline__ float wy32_bf16_get_T(
    const float s_MT[32][32], int r, int c, int B
) {
    if (r > c) return s_MT[c][GDN_32_COL(c, r)];
    return (r == c && r < B) ? 1.0f : 0.0f;
}

__device__ __forceinline__ float wy32_bf16_get_M(
    const float s_MT[32][32], int r, int c
) {
    return (c <= r) ? s_MT[r][GDN_32_COL(r, c)] : 0.0f;
}

__device__ __forceinline__ uint16_t wy32_bf16_k_u16(
    const uint32_t s_k[32][64], int r, int d
) {
    const uint32_t w = s_k[r][GDN_K64_COL(r, d >> 1)];
    return (uint16_t)((d & 1) ? (w >> 16) : (w & 0xffffu));
}

__device__ __forceinline__ uint32_t gdn_pack_bf16_mul(
    uint16_t lo, uint16_t hi, __nv_bfloat162 scale2
) {
    const uint32_t raw = (uint32_t)lo | ((uint32_t)hi << 16);
    const __nv_bfloat162 kv = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162 rv = __hmul2(kv, scale2);
    return *reinterpret_cast<const uint32_t*>(&rv);
}

template <bool STATE_FP16, bool FUSE_NORM_GATE_Q8 = false>
__global__ void __launch_bounds__(256, 2) qwen4_gdn_prefill_wy32_bf16_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const uint64_t* __restrict__ ssm_state_ptr_dev,
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    __shared__ Wy32Bf16Smem sm;

    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    if (hv >= num_v_heads || v_blk >= 8) return;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int grp = lane >> 2;     // 0..7
    const int t4 = lane & 3;       // 0..3
    const int vr_i = tid >> 4;     // 0..15
    const int vr_c = tid & 15;     // 0..15

    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128 + v_blk * 16;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    barbatos_pdl_wait();
    uint8_t* st_base = (ssm_state_ptr_dev != nullptr)
        ? reinterpret_cast<uint8_t*>(*ssm_state_ptr_dev)
        : reinterpret_cast<uint8_t*>(ssm_state);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);

    // Vectorized float4 load of S[128, 16] (512 float4s = 2 passes x 256 threads)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = gdn_state_load_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4);
        *reinterpret_cast<float4*>(&sm.s_S[kk][GDN_S16_COL(kk, c4)]) = sv;
    }
    __syncthreads();

    for (int c0 = 0; c0 < rows; c0 += 32) {
        const int B = min(32, rows - c0);

        // Phase 1: float4 load & L2-normalize 32 rows of Q and K -> packed BF16 SMEM,
        // preload V[32, 16] into registers (2 floats/thread), and warp-0 FP32 prefix scan.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = warp + pass * 8;
            const int cu = GDN_K64_COL(i, lane << 1);
            if (i < B) {
                const float* rq = qkv_silu + (size_t)(c0 + i) * conv_dim;
                const float4 qv = *reinterpret_cast<const float4*>(rq + q_off + (lane << 2));
                const float4 kv = *reinterpret_cast<const float4*>(rq + k_off + (lane << 2));
                const float q_inv = rsqrtf(warp_sum_gdn(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w) + 1e-6f) * q_scale;
                const float k_inv = rsqrtf(warp_sum_gdn(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
                const uint2 qb = make_uint2(
                    gdn_f32x2_to_bf16x2(qv.x * q_inv, qv.y * q_inv),
                    gdn_f32x2_to_bf16x2(qv.z * q_inv, qv.w * q_inv));
                const uint2 kb = make_uint2(
                    gdn_f32x2_to_bf16x2(kv.x * k_inv, kv.y * k_inv),
                    gdn_f32x2_to_bf16x2(kv.z * k_inv, kv.w * k_inv));
                *reinterpret_cast<uint2*>(&sm.s_qw[i][cu]) = qb;
                *reinterpret_cast<uint2*>(&sm.s_k[i][cu])  = kb;
            } else {
                const uint2 z2 = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm.s_qw[i][cu]) = z2;
                *reinterpret_cast<uint2*>(&sm.s_k[i][cu])  = z2;
            }
        }
        const float v_raw0 = (vr_i < B) ? qkv_silu[(size_t)(c0 + vr_i) * conv_dim + v_off + vr_c] : 0.0f;
        const float v_raw1 = (vr_i + 16 < B) ? qkv_silu[(size_t)(c0 + vr_i + 16) * conv_dim + v_off + vr_c] : 0.0f;
        if (warp == 0) {
            const int i = lane;
            float gi = 0.0f;
            float bi = 0.0f;
            if (i < B) {
                gi = a_val * softplus_f(alpha[(size_t)(c0 + i) * num_v_heads + hv] + dt_b);
                bi = sigmoid_f(beta_raw[(size_t)(c0 + i) * num_v_heads + hv]);
            }
            float g_acc = gi;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xFFFFFFFFu, g_acc, off);
                if (i >= off) g_acc += up;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFu, g_acc, B - 1);
            sm.s_G[i] = g_acc;
            if (i < B) {
                const float egi = __expf(g_acc);
                sm.s_beta[i] = bi;
                sm.s_expG[i] = egi;
                sm.s_bexpG[i] = bi * egi;
                sm.s_eg[i] = __expf(g_end - g_acc);
            } else {
                sm.s_beta[i] = 0.0f;
                sm.s_expG[i] = 0.0f;
                sm.s_bexpG[i] = 0.0f;
                sm.s_eg[i] = 0.0f;
            }
            if (i == 0) sm.s_decay_end = __expf(g_end);
        }
        __syncthreads();  // Barrier #1

        // Phase 2: OVERLAPPED!
        // - Warps 0,1,4,5,6,7: 6 lower-triangular 16x8 tiles of QK & KK via BF16 m16n8k16 (8 iters!)
        // - Warps 2,3: O_inter rows 0..15 across 16 V-cols -> SMEM sm.s_o!
        if (warp == 2 || warp == 3) {
            const int v0 = (warp - 2) * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const int ku0 = (k0 >> 1) + t4;
                const int ku1 = ku0 + 4;
                const uint32_t a0 = sm.s_qw[grp    ][GDN_K64_COL(grp,     ku0)];
                const uint32_t a1 = sm.s_qw[grp + 8][GDN_K64_COL(grp + 8, ku0)];
                const uint32_t a2 = sm.s_qw[grp    ][GDN_K64_COL(grp,     ku1)];
                const uint32_t a3 = sm.s_qw[grp + 8][GDN_K64_COL(grp + 8, ku1)];
                const int r0 = k0 + 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t b0 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r0    ][GDN_S16_COL(r0,     v0 + grp)],
                    sm.s_S[r0 + 1][GDN_S16_COL(r0 + 1, v0 + grp)]);
                const uint32_t b1 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r1    ][GDN_S16_COL(r1,     v0 + grp)],
                    sm.s_S[r1 + 1][GDN_S16_COL(r1 + 1, v0 + grp)]);
                gdn_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const float g0 = sm.s_expG[grp];
            const float g1 = sm.s_expG[grp + 8];
            const int cb = v0 + 2 * t4;
            *reinterpret_cast<float2*>(&sm.s_o[grp    ][GDN_S16_COL(grp,     cb)]) = make_float2(g0 * acc0, g0 * acc1);
            *reinterpret_cast<float2*>(&sm.s_o[grp + 8][GDN_S16_COL(grp + 8, cb)]) = make_float2(g1 * acc2, g1 * acc3);
        } else {
            const int m0 = (warp >> 2) * 16;
            const int n0 = (warp & 3) * 8;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const int ku0 = (k0 >> 1) + t4;
                const int ku1 = ku0 + 4;
                const uint32_t b0  = sm.s_k [n0 + grp    ][GDN_K64_COL(n0 + grp,     ku0)];
                const uint32_t b1  = sm.s_k [n0 + grp    ][GDN_K64_COL(n0 + grp,     ku1)];
                const uint32_t qa0 = sm.s_qw[m0 + grp    ][GDN_K64_COL(m0 + grp,     ku0)];
                const uint32_t qa1 = sm.s_qw[m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku0)];
                const uint32_t qa2 = sm.s_qw[m0 + grp    ][GDN_K64_COL(m0 + grp,     ku1)];
                const uint32_t qa3 = sm.s_qw[m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku1)];
                gdn_mma_m16n8k16_bf16(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, b0, b1);

                const uint32_t ka0 = sm.s_k [m0 + grp    ][GDN_K64_COL(m0 + grp,     ku0)];
                const uint32_t ka1 = sm.s_k [m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku0)];
                const uint32_t ka2 = sm.s_k [m0 + grp    ][GDN_K64_COL(m0 + grp,     ku1)];
                const uint32_t ka3 = sm.s_k [m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku1)];
                gdn_mma_m16n8k16_bf16(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, b0, b1);
            }
            const int r_arr[2] = {m0 + grp, m0 + grp + 8};
            const int c_arr[2] = {n0 + 2 * t4, n0 + 2 * t4 + 1};
            const float qk_arr[2][2] = {{qk0, qk1}, {qk2, qk3}};
            const float kk_arr[2][2] = {{kk0, kk1}, {kk2, kk3}};
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r = r_arr[ri];
#pragma unroll
                for (int ci = 0; ci < 2; ++ci) {
                    const int c = c_arr[ci];
                    if (c <= r) {
                        if (r < B) {
                            const float eij = __expf(sm.s_G[r] - sm.s_G[c]);
                            sm.s_MT[r][GDN_32_COL(r, c)] = eij * qk_arr[ri][ci];
                            if (c < r) sm.s_MT[c][GDN_32_COL(c, r)] = sm.s_beta[r] * eij * kk_arr[ri][ci];
                        } else {
                            sm.s_MT[r][GDN_32_COL(r, c)] = 0.0f;
                            if (c < r) sm.s_MT[c][GDN_32_COL(c, r)] = 0.0f;
                        }
                    }
                }
            }
        }
        __syncthreads();  // Barrier #2

        // Phase 3: OVERLAPPED!
        // - All threads store beta*V into sm.s_u[32][16]
        // - Warp 0 solves T00 = (I + A00)^-1 (FP32), Warp 1 solves T11 = (I + A11)^-1 (FP32)
        // - Warps 2,3 compute O_inter rows 16..31 -> SMEM sm.s_o!
        sm.s_u[vr_i     ][GDN_S16_COL(vr_i,      vr_c)] = sm.s_beta[vr_i     ] * v_raw0;
        sm.s_u[vr_i + 16][GDN_S16_COL(vr_i + 16, vr_c)] = sm.s_beta[vr_i + 16] * v_raw1;
        if (warp == 0 && lane < 16) {
            const int j = lane;
            const int b0 = min(16, B);
            for (int i = 1; i < b0; ++i) {
                const float a_ij = (j < i) ? sm.s_MT[j][GDN_32_COL(j, i)] : 0.0f;
                float sum = -a_ij;
                for (int m = 1; m < i; ++m) {
                    const float a_im = __shfl_sync(0xFFFFu, a_ij, m, 16);
                    if (j < m) sum = fmaf(-a_im, sm.s_MT[j][GDN_32_COL(j, m)], sum);
                }
                __syncwarp(0xFFFFu);
                if (j < i) sm.s_MT[j][GDN_32_COL(j, i)] = sum;
                __syncwarp(0xFFFFu);
            }
        } else if (warp == 1 && lane < 16 && B > 16) {
            const int j_loc = lane;
            const int j = 16 + j_loc;
            const int b1 = B - 16;
            for (int i_loc = 1; i_loc < b1; ++i_loc) {
                const int i = 16 + i_loc;
                const float a_ij = (j_loc < i_loc) ? sm.s_MT[j][GDN_32_COL(j, i)] : 0.0f;
                float sum = -a_ij;
                for (int m_loc = 1; m_loc < i_loc; ++m_loc) {
                    const float a_im = __shfl_sync(0xFFFFu, a_ij, m_loc, 16);
                    if (j_loc < m_loc) sum = fmaf(-a_im, sm.s_MT[j][GDN_32_COL(j, 16 + m_loc)], sum);
                }
                __syncwarp(0xFFFFu);
                if (j_loc < i_loc) sm.s_MT[j][GDN_32_COL(j, i)] = sum;
                __syncwarp(0xFFFFu);
            }
        } else if (warp == 2 || warp == 3) {
            const int v0 = (warp - 2) * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const int ku0 = (k0 >> 1) + t4;
                const int ku1 = ku0 + 4;
                const uint32_t a0 = sm.s_qw[16 + grp][GDN_K64_COL(16 + grp, ku0)];
                const uint32_t a1 = sm.s_qw[24 + grp][GDN_K64_COL(24 + grp, ku0)];
                const uint32_t a2 = sm.s_qw[16 + grp][GDN_K64_COL(16 + grp, ku1)];
                const uint32_t a3 = sm.s_qw[24 + grp][GDN_K64_COL(24 + grp, ku1)];
                const int r0 = k0 + 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t b0 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r0    ][GDN_S16_COL(r0,     v0 + grp)],
                    sm.s_S[r0 + 1][GDN_S16_COL(r0 + 1, v0 + grp)]);
                const uint32_t b1 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r1    ][GDN_S16_COL(r1,     v0 + grp)],
                    sm.s_S[r1 + 1][GDN_S16_COL(r1 + 1, v0 + grp)]);
                gdn_mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            const float g0 = sm.s_expG[16 + grp];
            const float g1 = sm.s_expG[24 + grp];
            const int cb = v0 + 2 * t4;
            *reinterpret_cast<float2*>(&sm.s_o[16 + grp][GDN_S16_COL(16 + grp, cb)]) = make_float2(g0 * acc0, g0 * acc1);
            *reinterpret_cast<float2*>(&sm.s_o[24 + grp][GDN_S16_COL(24 + grp, cb)]) = make_float2(g1 * acc2, g1 * acc3);
        }
        __syncthreads();  // Barrier #3 (Q in s_qw is now dead!)

        // Phase 3b: Off-diagonal block inversion T10 = -T11 @ A10 @ T00 in TF32
        if (B > 16) {
            float (*s_tmp)[32] = reinterpret_cast<float (*)[32]>(&sm.s_qw[0][0]);
            if (warp < 2) {
                const int n0 = warp * 8;
                float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
#pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = gdn_f32_to_tf32(sm.s_MT[k0 + t4    ][GDN_32_COL(k0 + t4,     16 + grp)]);
                    const uint32_t a1 = gdn_f32_to_tf32(sm.s_MT[k0 + t4    ][GDN_32_COL(k0 + t4,     24 + grp)]);
                    const uint32_t a2 = gdn_f32_to_tf32(sm.s_MT[k0 + t4 + 4][GDN_32_COL(k0 + t4 + 4, 16 + grp)]);
                    const uint32_t a3 = gdn_f32_to_tf32(sm.s_MT[k0 + t4 + 4][GDN_32_COL(k0 + t4 + 4, 24 + grp)]);
                    const uint32_t b0 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, k0 + t4,     n0 + grp, B));
                    const uint32_t b1 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, k0 + t4 + 4, n0 + grp, B));
                    gdn_mma_m16n8k8_tf32(x0, x1, x2, x3, a0, a1, a2, a3, b0, b1);
                }
                const int cb = n0 + 2 * t4;
                s_tmp[grp    ][GDN_32_COL(grp,     cb    )] = x0;
                s_tmp[grp    ][GDN_32_COL(grp,     cb + 1)] = x1;
                s_tmp[grp + 8][GDN_32_COL(grp + 8, cb    )] = x2;
                s_tmp[grp + 8][GDN_32_COL(grp + 8, cb + 1)] = x3;
            }
            __syncthreads();  // Barrier #4
            if (warp < 2) {
                const int n0 = warp * 8;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
#pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    const uint32_t a0 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, 16 + grp, 16 + k0 + t4,     B));
                    const uint32_t a1 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, 24 + grp, 16 + k0 + t4,     B));
                    const uint32_t a2 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, 16 + grp, 16 + k0 + t4 + 4, B));
                    const uint32_t a3 = gdn_f32_to_tf32(wy32_bf16_get_T(sm.s_MT, 24 + grp, 16 + k0 + t4 + 4, B));
                    const uint32_t b0 = gdn_f32_to_tf32(s_tmp[k0 + t4    ][GDN_32_COL(k0 + t4,     n0 + grp)]);
                    const uint32_t b1 = gdn_f32_to_tf32(s_tmp[k0 + t4 + 4][GDN_32_COL(k0 + t4 + 4, n0 + grp)]);
                    gdn_mma_m16n8k8_tf32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                }
                const int c0_i = n0 + 2 * t4;
                const int c1_i = c0_i + 1;
                sm.s_MT[c0_i][GDN_32_COL(c0_i, 16 + grp)] = -t0;
                sm.s_MT[c1_i][GDN_32_COL(c1_i, 16 + grp)] = -t1;
                sm.s_MT[c0_i][GDN_32_COL(c0_i, 24 + grp)] = -t2;
                sm.s_MT[c1_i][GDN_32_COL(c1_i, 24 + grp)] = -t3;
            }
            __syncthreads();  // Barrier #5
        }

        // Phase 4: W[32, 128] = T @ (bexpG * K) -> packed BF16 sm.s_qw (ONLY 6 MMAs/warp!)
        // + REGISTER-RESIDENT U[32, 16] = T @ (beta * V) on Warps 0..3!
        float u_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int d0 = warp * 16;
            const int du0 = (d0 >> 1) + t4;
            const int du1 = du0 + 4;
            const int u_v0 = (warp & 1) * 8;
            // Top 16 rows (m0 = 0): SINGLE K=16 MMA (k0 = 0)!
            float w0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const int r0 = 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t a0 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, grp,     r0, B), wy32_bf16_get_T(sm.s_MT, grp,     r0 + 1, B));
                const uint32_t a1 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, grp + 8, r0, B), wy32_bf16_get_T(sm.s_MT, grp + 8, r0 + 1, B));
                const uint32_t a2 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, grp,     r1, B), wy32_bf16_get_T(sm.s_MT, grp,     r1 + 1, B));
                const uint32_t a3 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, grp + 8, r1, B), wy32_bf16_get_T(sm.s_MT, grp + 8, r1 + 1, B));
                const __nv_bfloat162 sc0 = __floats2bfloat162_rn(sm.s_bexpG[r0], sm.s_bexpG[r0 + 1]);
                const __nv_bfloat162 sc1 = __floats2bfloat162_rn(sm.s_bexpG[r1], sm.s_bexpG[r1 + 1]);
                const uint32_t b00 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, d0 + grp),     wy32_bf16_k_u16(sm.s_k, r0 + 1, d0 + grp), sc0);
                const uint32_t b01 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, d0 + grp),     wy32_bf16_k_u16(sm.s_k, r1 + 1, d0 + grp), sc1);
                gdn_mma_m16n8k16_bf16(w0[0], w0[1], w0[2], w0[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, d0 + 8 + grp), wy32_bf16_k_u16(sm.s_k, r0 + 1, d0 + 8 + grp), sc0);
                const uint32_t b11 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, d0 + 8 + grp), wy32_bf16_k_u16(sm.s_k, r1 + 1, d0 + 8 + grp), sc1);
                gdn_mma_m16n8k16_bf16(w1[0], w1[1], w1[2], w1[3], a0, a1, a2, a3, b10, b11);
                if (warp < 2) {
                    const uint32_t bv0 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r0    ][GDN_S16_COL(r0,     u_v0 + grp)],
                        sm.s_u[r0 + 1][GDN_S16_COL(r0 + 1, u_v0 + grp)]);
                    const uint32_t bv1 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r1    ][GDN_S16_COL(r1,     u_v0 + grp)],
                        sm.s_u[r1 + 1][GDN_S16_COL(r1 + 1, u_v0 + grp)]);
                    gdn_mma_m16n8k16_bf16(u_reg[0], u_reg[1], u_reg[2], u_reg[3], a0, a1, a2, a3, bv0, bv1);
                }
            }
            sm.s_qw[grp    ][GDN_K64_COL(grp,     du0)] = gdn_f32x2_to_bf16x2(w0[0], w0[1]);
            sm.s_qw[grp + 8][GDN_K64_COL(grp + 8, du0)] = gdn_f32x2_to_bf16x2(w0[2], w0[3]);
            sm.s_qw[grp    ][GDN_K64_COL(grp,     du1)] = gdn_f32x2_to_bf16x2(w1[0], w1[1]);
            sm.s_qw[grp + 8][GDN_K64_COL(grp + 8, du1)] = gdn_f32x2_to_bf16x2(w1[2], w1[3]);

            // Bottom 16 rows (m0 = 16): k0 in {0, 16} (2 MMAs!)
            float w2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                const int r0 = k0 + 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t a0 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, 16 + grp, r0, B), wy32_bf16_get_T(sm.s_MT, 16 + grp, r0 + 1, B));
                const uint32_t a1 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, 24 + grp, r0, B), wy32_bf16_get_T(sm.s_MT, 24 + grp, r0 + 1, B));
                const uint32_t a2 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, 16 + grp, r1, B), wy32_bf16_get_T(sm.s_MT, 16 + grp, r1 + 1, B));
                const uint32_t a3 = gdn_f32x2_to_bf16x2(wy32_bf16_get_T(sm.s_MT, 24 + grp, r1, B), wy32_bf16_get_T(sm.s_MT, 24 + grp, r1 + 1, B));
                const __nv_bfloat162 sc0 = __floats2bfloat162_rn(sm.s_bexpG[r0], sm.s_bexpG[r0 + 1]);
                const __nv_bfloat162 sc1 = __floats2bfloat162_rn(sm.s_bexpG[r1], sm.s_bexpG[r1 + 1]);
                const uint32_t b00 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, d0 + grp),     wy32_bf16_k_u16(sm.s_k, r0 + 1, d0 + grp), sc0);
                const uint32_t b01 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, d0 + grp),     wy32_bf16_k_u16(sm.s_k, r1 + 1, d0 + grp), sc1);
                gdn_mma_m16n8k16_bf16(w2[0], w2[1], w2[2], w2[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, d0 + 8 + grp), wy32_bf16_k_u16(sm.s_k, r0 + 1, d0 + 8 + grp), sc0);
                const uint32_t b11 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, d0 + 8 + grp), wy32_bf16_k_u16(sm.s_k, r1 + 1, d0 + 8 + grp), sc1);
                gdn_mma_m16n8k16_bf16(w3[0], w3[1], w3[2], w3[3], a0, a1, a2, a3, b10, b11);
                if (warp == 2 || warp == 3) {
                    const uint32_t bv0 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r0    ][GDN_S16_COL(r0,     u_v0 + grp)],
                        sm.s_u[r0 + 1][GDN_S16_COL(r0 + 1, u_v0 + grp)]);
                    const uint32_t bv1 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r1    ][GDN_S16_COL(r1,     u_v0 + grp)],
                        sm.s_u[r1 + 1][GDN_S16_COL(r1 + 1, u_v0 + grp)]);
                    gdn_mma_m16n8k16_bf16(u_reg[0], u_reg[1], u_reg[2], u_reg[3], a0, a1, a2, a3, bv0, bv1);
                }
            }
            sm.s_qw[16 + grp][GDN_K64_COL(16 + grp, du0)] = gdn_f32x2_to_bf16x2(w2[0], w2[1]);
            sm.s_qw[24 + grp][GDN_K64_COL(24 + grp, du0)] = gdn_f32x2_to_bf16x2(w2[2], w2[3]);
            sm.s_qw[16 + grp][GDN_K64_COL(16 + grp, du1)] = gdn_f32x2_to_bf16x2(w3[0], w3[1]);
            sm.s_qw[24 + grp][GDN_K64_COL(24 + grp, du1)] = gdn_f32x2_to_bf16x2(w3[2], w3[3]);
        }
        __syncthreads();  // Barrier #6 (beta*V in s_u is now dead!)

        // Phase 5: U_tilde[32, 16] = U_reg - W @ S via BF16 m16n8k16 (2 M x 2 N x 2 K-splits = 8 warps, 4 iters/warp!)
        {
            const int wk = warp >> 2;         // 0: K=0..63, 1: K=64..127
            const int w_loc = warp & 3;
            const int m0 = (w_loc >> 1) * 16;
            const int v0 = (w_loc & 1) * 8;
            float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 64; k0 < (wk + 1) * 64; k0 += 16) {
                const int ku0 = (k0 >> 1) + t4;
                const int ku1 = ku0 + 4;
                const uint32_t a0 = sm.s_qw[m0 + grp    ][GDN_K64_COL(m0 + grp,     ku0)];
                const uint32_t a1 = sm.s_qw[m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku0)];
                const uint32_t a2 = sm.s_qw[m0 + grp    ][GDN_K64_COL(m0 + grp,     ku1)];
                const uint32_t a3 = sm.s_qw[m0 + grp + 8][GDN_K64_COL(m0 + grp + 8, ku1)];
                const int r0 = k0 + 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t b0 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r0    ][GDN_S16_COL(r0,     v0 + grp)],
                    sm.s_S[r0 + 1][GDN_S16_COL(r0 + 1, v0 + grp)]);
                const uint32_t b1 = gdn_f32x2_to_bf16x2(
                    sm.s_S[r1    ][GDN_S16_COL(r1,     v0 + grp)],
                    sm.s_S[r1 + 1][GDN_S16_COL(r1 + 1, v0 + grp)]);
                gdn_mma_m16n8k16_bf16(ws0, ws1, ws2, ws3, a0, a1, a2, a3, b0, b1);
            }
            const int cb = v0 + 2 * t4;
            if (wk == 1) {
                *reinterpret_cast<float2*>(&sm.s_u[m0 + grp    ][GDN_S16_COL(m0 + grp,     cb)]) = make_float2(ws0, ws1);
                *reinterpret_cast<float2*>(&sm.s_u[m0 + grp + 8][GDN_S16_COL(m0 + grp + 8, cb)]) = make_float2(ws2, ws3);
            }
            __syncthreads();  // Barrier #7
            if (wk == 0) {
                const float2 hi0 = *reinterpret_cast<const float2*>(&sm.s_u[m0 + grp    ][GDN_S16_COL(m0 + grp,     cb)]);
                const float2 hi1 = *reinterpret_cast<const float2*>(&sm.s_u[m0 + grp + 8][GDN_S16_COL(m0 + grp + 8, cb)]);
                *reinterpret_cast<float2*>(&sm.s_u[m0 + grp    ][GDN_S16_COL(m0 + grp,     cb)]) = make_float2(u_reg[0] - (ws0 + hi0.x), u_reg[1] - (ws1 + hi0.y));
                *reinterpret_cast<float2*>(&sm.s_u[m0 + grp + 8][GDN_S16_COL(m0 + grp + 8, cb)]) = make_float2(u_reg[2] - (ws2 + hi1.x), u_reg[3] - (ws3 + hi1.y));
            }
        }
        __syncthreads();  // Barrier #8

        // Phase 6a: Final outputs O[32, 16] = O_inter (from sm.s_o) + M @ U_tilde via BF16 m16n8k16 MMA!
        // Warps 0..3 compute all 4 16x8 tiles of O[32, 16] with 1-2 Tensor Core instructions/warp!
        if (warp < 4) {
            const int o_m0 = (warp >> 1) * 16;
            const int o_v0 = (warp & 1) * 8;
            const int cb = o_v0 + 2 * t4;
            const float2 oi0 = *reinterpret_cast<const float2*>(&sm.s_o[o_m0 + grp    ][GDN_S16_COL(o_m0 + grp,     cb)]);
            const float2 oi1 = *reinterpret_cast<const float2*>(&sm.s_o[o_m0 + grp + 8][GDN_S16_COL(o_m0 + grp + 8, cb)]);
            float o0 = oi0.x, o1 = oi0.y, o2 = oi1.x, o3 = oi1.y;
            const int k_end = (o_m0 == 0) ? 16 : 32;
#pragma unroll
            for (int k0 = 0; k0 < k_end; k0 += 16) {
                const int r0 = k0 + 2 * t4;
                const int r1 = r0 + 8;
                const uint32_t a0 = gdn_f32x2_to_bf16x2(wy32_bf16_get_M(sm.s_MT, o_m0 + grp,     r0), wy32_bf16_get_M(sm.s_MT, o_m0 + grp,     r0 + 1));
                const uint32_t a1 = gdn_f32x2_to_bf16x2(wy32_bf16_get_M(sm.s_MT, o_m0 + grp + 8, r0), wy32_bf16_get_M(sm.s_MT, o_m0 + grp + 8, r0 + 1));
                const uint32_t a2 = gdn_f32x2_to_bf16x2(wy32_bf16_get_M(sm.s_MT, o_m0 + grp,     r1), wy32_bf16_get_M(sm.s_MT, o_m0 + grp,     r1 + 1));
                const uint32_t a3 = gdn_f32x2_to_bf16x2(wy32_bf16_get_M(sm.s_MT, o_m0 + grp + 8, r1), wy32_bf16_get_M(sm.s_MT, o_m0 + grp + 8, r1 + 1));
                const uint32_t b0 = gdn_f32x2_to_bf16x2(
                    sm.s_u[r0    ][GDN_S16_COL(r0,     o_v0 + grp)],
                    sm.s_u[r0 + 1][GDN_S16_COL(r0 + 1, o_v0 + grp)]);
                const uint32_t b1 = gdn_f32x2_to_bf16x2(
                    sm.s_u[r1    ][GDN_S16_COL(r1,     o_v0 + grp)],
                    sm.s_u[r1 + 1][GDN_S16_COL(r1 + 1, o_v0 + grp)]);
                gdn_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const int out_stride = num_v_heads * 128;
            const int out_hv = hv * 128 + v_blk * 16 + cb;
            if (o_m0 + grp < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + o_m0 + grp) * out_stride + out_hv) = make_float2(o0, o1);
            }
            if (o_m0 + grp + 8 < B) {
                *reinterpret_cast<float2*>(out + (size_t)(c0 + o_m0 + grp + 8) * out_stride + out_hv) = make_float2(o2, o3);
            }
        }

        // Phase 6b: State update S[128, 16] = decay_end * S + (eg * K)^T @ U_tilde via BF16 m16n8k16!
        // Disjoint 16 k-rows/warp, ONLY 2 K-iterations x 2 N-tiles = 4 MMAs/warp!
        {
            const int kr = warp * 16;
            const float decay_end = sm.s_decay_end;
            float s_acc[2][4];
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                const float2 r0 = *reinterpret_cast<const float2*>(&sm.s_S[kr + grp    ][GDN_S16_COL(kr + grp,     vr + 2 * t4)]);
                const float2 r1 = *reinterpret_cast<const float2*>(&sm.s_S[kr + grp + 8][GDN_S16_COL(kr + grp + 8, vr + 2 * t4)]);
                s_acc[nv][0] = decay_end * r0.x;
                s_acc[nv][1] = decay_end * r0.y;
                s_acc[nv][2] = decay_end * r1.x;
                s_acc[nv][3] = decay_end * r1.y;
            }
#pragma unroll
            for (int i0 = 0; i0 < 32; i0 += 16) {
                const int r0 = i0 + 2 * t4;
                const int r1 = r0 + 8;
                const __nv_bfloat162 eg01 = __floats2bfloat162_rn(sm.s_eg[r0], sm.s_eg[r0 + 1]);
                const __nv_bfloat162 eg23 = __floats2bfloat162_rn(sm.s_eg[r1], sm.s_eg[r1 + 1]);
                const uint32_t a0 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, kr + grp    ), wy32_bf16_k_u16(sm.s_k, r0 + 1, kr + grp    ), eg01);
                const uint32_t a1 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r0, kr + grp + 8), wy32_bf16_k_u16(sm.s_k, r0 + 1, kr + grp + 8), eg01);
                const uint32_t a2 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, kr + grp    ), wy32_bf16_k_u16(sm.s_k, r1 + 1, kr + grp    ), eg23);
                const uint32_t a3 = gdn_pack_bf16_mul(wy32_bf16_k_u16(sm.s_k, r1, kr + grp + 8), wy32_bf16_k_u16(sm.s_k, r1 + 1, kr + grp + 8), eg23);
#pragma unroll
                for (int nv = 0; nv < 2; ++nv) {
                    const int vr = nv * 8;
                    const uint32_t b0 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r0    ][GDN_S16_COL(r0,     vr + grp)],
                        sm.s_u[r0 + 1][GDN_S16_COL(r0 + 1, vr + grp)]);
                    const uint32_t b1 = gdn_f32x2_to_bf16x2(
                        sm.s_u[r1    ][GDN_S16_COL(r1,     vr + grp)],
                        sm.s_u[r1 + 1][GDN_S16_COL(r1 + 1, vr + grp)]);
                    gdn_mma_m16n8k16_bf16(
                        s_acc[nv][0], s_acc[nv][1], s_acc[nv][2], s_acc[nv][3],
                        a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nv = 0; nv < 2; ++nv) {
                const int vr = nv * 8;
                *reinterpret_cast<float2*>(&sm.s_S[kr + grp    ][GDN_S16_COL(kr + grp,     vr + 2 * t4)]) = make_float2(s_acc[nv][0], s_acc[nv][1]);
                *reinterpret_cast<float2*>(&sm.s_S[kr + grp + 8][GDN_S16_COL(kr + grp + 8, vr + 2 * t4)]) = make_float2(s_acc[nv][2], s_acc[nv][3]);
            }
        }

        if constexpr (FUSE_NORM_GATE_Q8) {
            gdn_wy_fused_norm_gate_q8_chunk<8>(
                &sm.s_is_last, sm.s_rms_red, out, z_gate, norm_w, out_q8, rms_eps,
                c0, B, c0 >> 5, hv, num_v_heads, tid);
        }
        __syncthreads();  // Barrier #9
    }

    // Vectorized float4 writeback of S[128, 16] (2 passes x 256 threads)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx4 = tid + p * 256;
        const int kk = idx4 >> 2;
        const int c4 = (idx4 & 3) << 2;
        const float4 sv = *reinterpret_cast<const float4*>(&sm.s_S[kk][GDN_S16_COL(kk, c4)]);
        gdn_state_store_vec4<STATE_FP16>(
            st_head, st_scales, (size_t)kk * 128 + v_blk * 16 + c4, sv);
    }
    barbatos_pdl_launch_dependents();
}
#undef GDN_K64_COL
#undef GDN_S16_COL
#undef GDN_32_COL

// Per-head RMSNorm (ssm_norm WITHOUT +1!) + sigmoid(z) gate:
//   out[r, hv, d] = rmsnorm(x[r, hv, :], ssm_norm, eps)[d] * sigmoid(z[r, hv, d])
// Grid: (rows * num_v_heads), Block: 128
__global__ void __launch_bounds__(128) qwen4_gdn_norm_gate_kernel(
    float* __restrict__ x_inout,       // [rows, num_v_heads * 128]
    const float* __restrict__ z,       // [rows, num_v_heads * 128]
    const float* __restrict__ norm_w,  // [128] (NO +1 offset!)
    int32_t head_dim,
    float eps
) {
    const int rh = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = (size_t)rh * head_dim;
    barbatos_pdl_wait();
    const float xv = x_inout[base + d];

    __shared__ float s_red[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_gdn(xv * xv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum_gdn(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    const float normed = xv * s_red[0] * norm_w[d];
    barbatos_pdl_launch_dependents();
    x_inout[base + d] = normed * sigmoid_f(z[base + d]);
}

// Fused 1-row GDN per-head RMSNorm + sigmoid(z) gate + direct Q8_1 quantization into `out_q8[num_v_heads * 4]`!
// Eliminates separate `barbatos_quantize_q8_1_f32` launch + 16 KB VRAM round-trip x 54 GDN visits/token!
__global__ void __launch_bounds__(128) qwen4_gdn_norm_gate_q8_1row_kernel(
    const float* __restrict__ x_in,    // [num_v_heads * 128]
    const float* __restrict__ z,       // [num_v_heads * 128]
    const float* __restrict__ norm_w,  // [128]
    GdnSmemQ8_1* __restrict__ out_q8,  // [num_v_heads * 4]
    float eps
) {
    const int hv = blockIdx.x;
    const int d = threadIdx.x;  // 0..127 (4 warps = 4 Q8_1 blocks of 32!)
    const size_t base = (size_t)hv * 128;
    barbatos_pdl_wait();
    const float xv = x_in[base + d];

    __shared__ float s_red[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_gdn(xv * xv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum_gdn(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    const float y = (xv * s_red[0] * norm_w[d]) * sigmoid_f(z[base + d]);
    const float amax = warp_max_gdn(fabsf(y));
    const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
    const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
    const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
    const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
    barbatos_pdl_launch_dependents();
    GdnSmemQ8_1* dst = out_q8 + (size_t)hv * 4 + warp;
    if (lane == 0 || lane == 16) {
        *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
    }
    if (lane == 0) dst->d = scale;
}

template <bool STATE_FP16>
static int32_t launch_gdn_recurrence_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const uint64_t* ssm_state_ptr_dev,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    static const bool force_serial = (std::getenv("BARBATOS_QWEN4_GDN_SERIAL") != nullptr);
    if (rows >= 64 && !force_serial) {
        if (gdn_wy32_bf16_enabled()) {
            dim3 grid_wy((unsigned)num_v_heads, 8);
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_prefill_wy32_bf16_kernel<STATE_FP16, false>, grid_wy, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
                (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
                rows, num_k_heads, num_v_heads);
        }
        dim3 grid_wy((unsigned)num_v_heads, 8);
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_prefill_wy32_kernel<STATE_FP16>, grid_wy, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
            rows, num_k_heads, num_v_heads);
    }
    if (rows >= 32 && !force_serial) {
        dim3 grid_wy((unsigned)num_v_heads, 8);
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_prefill_wy16_kernel<STATE_FP16, false>, grid_wy, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    const int32_t vs = gdn_choose_vsplits(num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<false, STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<false, STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_kernel<false, STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_state_ptr_dev, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_conv1d_silu_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    if (rows <= 0 || conv_dim <= 0) return 0;
    if (rows >= 16) {
        dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)((rows + 15) / 16));
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv1d_silu_prefill_kernel, grid, dim3(256), 0, stream,
            qkv_in, conv_w, conv_state, (const uint64_t*)nullptr, qkv_out, rows, conv_dim);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_kernel, dim3((unsigned)((conv_dim + 255) / 256)), dim3(256), 0, stream,
        qkv_in, conv_w, conv_state, (const uint64_t*)nullptr, qkv_out, rows, conv_dim);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_state_ptr_dev,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    if (rows < 0 || conv_dim < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || conv_dim == 0) return 0;
    if (!qkv_in || !conv_w || !conv_state_ptr_dev || !qkv_out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (rows >= 16) {
        dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)((rows + 15) / 16));
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv1d_silu_prefill_kernel, grid, dim3(256), 0, stream,
            qkv_in, conv_w, (float*)nullptr, conv_state_ptr_dev, qkv_out, rows, conv_dim);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_kernel, dim3((unsigned)((conv_dim + 255) / 256)), dim3(256), 0, stream,
        qkv_in, conv_w, (float*)nullptr, conv_state_ptr_dev, qkv_out, rows, conv_dim);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_snaps,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    if (rows <= 0 || conv_dim <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_snap_kernel, dim3((unsigned)((conv_dim + 255) / 256)), dim3(256), 0, stream,
        qkv_in, conv_w, conv_state, conv_snaps, qkv_out, rows, conv_dim);
}

int32_t barbatos_qwen4_gdn_recurrence_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<false, false, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<false, false, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_log_kernel<false, false, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_all_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || keep_len <= 0) return 0;
    const int32_t vs = gdn_choose_vsplits(n_lin * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)n_lin);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<false, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
            num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<false, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
            num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_all_128_kernel<false, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
        num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_all_dev_keep_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t max_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0) return 0;
    if (!ssm_ptrs || !gdn_log_all || !keep_len_dev || max_rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits(n_lin * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)n_lin);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<false, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
            num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<false, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
            num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_all_128_kernel<false, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
        num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_conv_commit_all_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    int32_t n_lin,
    int32_t max_snaps,
    int32_t snap_idx,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || conv_elems <= 0) return 0;
    dim3 grid((unsigned)((conv_elems + 255) / 256), (unsigned)n_lin);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_commit_all_kernel, grid, dim3(256), 0, stream,
        conv_ptrs, conv_snaps_all, n_lin, max_snaps, snap_idx, conv_elems);
}

int32_t barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || k_steps <= 1) return 0;
    if (!conv_ptrs || !conv_snaps_all || !keep_len_dev || max_snaps <= 0 || conv_elems <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)((conv_elems + 255) / 256), (unsigned)n_lin);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_commit_all_dev_keep_kernel, grid, dim3(256), 0, stream,
        conv_ptrs, conv_snaps_all, keep_len_dev, n_lin, k_steps, max_snaps, conv_elems);
}

int32_t barbatos_qwen4_gdn_recurrence_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return launch_gdn_recurrence_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, nullptr, out,
        rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_indirect_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_state_ptr_dev,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows < 0 || num_k_heads < 0 || num_v_heads < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || num_v_heads == 0) return 0;
    if (!qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_state_ptr_dev || !out
        || num_k_heads <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_gdn_recurrence_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, nullptr, ssm_state_ptr_dev, out,
        rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_norm_gate_f32(
    float* x_inout,
    const float* z,
    const float* norm_w,
    int32_t rows,
    int32_t num_v_heads,
    int32_t head_dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_norm_gate_kernel, dim3((unsigned)((int64_t)rows * num_v_heads)), dim3(128), 0, stream,
        x_inout, z, norm_w, head_dim, eps);
}

int32_t barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
    const float* x_in,
    const float* z,
    const float* norm_w,
    void* out_q8,
    int32_t num_v_heads,
    float eps,
    void* stream
) {
    if (num_v_heads <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_norm_gate_q8_1row_kernel, dim3((unsigned)num_v_heads), dim3(128), 0, stream,
        x_in, z, norm_w, (GdnSmemQ8_1*)out_q8, eps);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* qkv_out,
    int32_t batch,
    int32_t conv_dim,
    void* stream
) {
    if (batch <= 0 || conv_dim <= 0) return 0;
    dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_batch_kernel, grid, dim3(256), 0, stream,
        qkv_in, conv_w, conv_ptrs, qkv_out, batch, conv_dim);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<false, false, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<false, false, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_kernel<false, false, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        batch, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(batch * num_v_heads, (int64_t)batch * num_v_heads, 1);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<true, false, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<true, false, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_kernel<true, false, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
        z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        batch, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    float* qkv_out,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0 || conv_dim <= 0) return 0;
    dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_batch_snap_kernel, grid, dim3(256), 0, stream,
        qkv_in, conv_w, conv_ptrs, conv_snaps_visit, qkv_out, batch, k_steps, conv_dim);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<false, false, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<false, false, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_log_kernel<false, false, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        batch, k_steps, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_batch_all_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || batch <= 0 || k_steps <= 0) return 0;
    const int32_t vs = gdn_choose_vsplits(n_lin * batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)(n_lin * batch));
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_batch_all_128_kernel<false, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_batch_all_128_kernel<false, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_batch_all_128_kernel<false, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_conv_commit_batch_all_f32(
    const uint64_t* conv_ptrs_all,
    const float* conv_snaps_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || batch <= 0 || k_steps <= 1 || conv_elems <= 0) return 0;
    dim3 grid((unsigned)((conv_elems + 255) / 256), (unsigned)(n_lin * batch));
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_commit_batch_all_kernel, grid, dim3(256), 0, stream,
        conv_ptrs_all, conv_snaps_all, keep_lens, n_lin, batch, k_steps, conv_elems);
}

int32_t barbatos_qwen4_spec_accept_batch_i32(
    const int32_t* flat_tokens,
    const int32_t* sample_out,
    int32_t* keep_lens,
    int32_t batch,
    int32_t k_steps,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0) return 0;
    if (batch > 32) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_spec_accept_batch_kernel, dim3(1), dim3(32), 0, stream,
        flat_tokens, sample_out, keep_lens, batch, k_steps);
}

int32_t barbatos_qwen4_ple_conv_commit_batch_f32(
    const uint64_t* ple_ptrs,
    const float* ple_conv_snaps,
    const int32_t* keep_lens,
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t ple_step_elems,
    void* stream
) {
    if (batch <= 0 || k_steps <= 1 || max_snaps <= 0 || ple_step_elems <= 0) return 0;
    dim3 grid((unsigned)((ple_step_elems + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_conv_commit_batch_kernel, grid, dim3(256), 0, stream,
        ple_ptrs, ple_conv_snaps, keep_lens, batch, k_steps, max_snaps, ple_step_elems);
}

int32_t barbatos_qwen4_gdn_prefill_wy16_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy16_kernel<false, false>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

// ============================================================================
// Opt-in scaled INT16 recurrent-state entry points (BARBATOS_QWEN4_GDN_STATE_FP16=1).
// Existing FP32 entry points above are untouched; these dispatch the same
// kernels instantiated with STATE_FP16=true, reading/writing scaled short4 state.
// ============================================================================

int32_t barbatos_qwen4_gdn_recurrence_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return launch_gdn_recurrence_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, nullptr, out,
        rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_state_ptr_dev,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows < 0 || num_k_heads < 0 || num_v_heads < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || num_v_heads == 0) return 0;
    if (!qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_state_ptr_dev || !out
        || num_k_heads <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_gdn_recurrence_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, nullptr, ssm_state_ptr_dev, out,
        rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_1row_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<false, true, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<false, true, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_kernel<false, true, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_wy16_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy16_kernel<true, false>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_wy32_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    if (gdn_wy32_bf16_enabled()) {
        dim3 grid_wy((unsigned)num_v_heads, 8);
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_prefill_wy32_bf16_kernel<true, false>, grid_wy, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy32_kernel<true>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<false, true, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<false, true, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_log_kernel<false, true, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_all_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    int32_t n_lin,
    int32_t max_rows,
    int32_t keep_len,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || keep_len <= 0) return 0;
    const int32_t vs = gdn_choose_vsplits(n_lin * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)n_lin);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<true, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
            num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<true, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
            num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_all_128_kernel<true, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs, ssm_base_all, gdn_log_all, (const int32_t*)nullptr, n_lin, max_rows, keep_len, from_base,
        num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* keep_len_dev,
    int32_t n_lin,
    int32_t max_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0) return 0;
    if (!ssm_ptrs || !gdn_log_all || !keep_len_dev || max_rows <= 0 || num_k_heads <= 0 || num_v_heads <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits(n_lin * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)n_lin);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<true, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
            num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_all_128_kernel<true, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
            num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_all_128_kernel<true, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs, ssm_base_all, gdn_log_all, keep_len_dev, n_lin, max_rows, 0, 0,
        num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<false, true, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<false, true, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_kernel<false, true, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        batch, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(batch * num_v_heads, (int64_t)batch * num_v_heads, 1);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<true, true, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_kernel<true, true, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_kernel<true, true, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, (float*)nullptr,
        z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        batch, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0) return 0;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    const int32_t vs = gdn_choose_vsplits(batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<false, true, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<false, true, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_log_kernel<false, true, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        batch, k_steps, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    int32_t n_lin,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0 || batch <= 0 || k_steps <= 0) return 0;
    const int32_t vs = gdn_choose_vsplits(n_lin * batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)(n_lin * batch));
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_batch_all_128_kernel<true, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_batch_all_128_kernel<true, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_batch_all_128_kernel<true, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs_all, gdn_log_all, keep_lens, n_lin, batch, k_steps, num_k_heads, num_v_heads);
}

}  // extern "C"

#if defined(__linux__)
namespace {

__global__ void __launch_bounds__(256) qwen4_ple_conv_commit_packed_kernel(
    const uint64_t* __restrict__ ple_ptrs,
    const float* __restrict__ ple_conv_snaps,
    const int32_t* __restrict__ keep_lens,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t batch,
    int32_t max_snaps,
    int32_t ple_step_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= ple_step_elems || b >= batch) return;
    barbatos_pdl_wait();

    const int row_len = lane_descs[b].row_len;
    const int keep_len = keep_lens[b];
    if (keep_len > 0 && keep_len < row_len) {
        const int snap_idx = keep_len - 1;
        if (snap_idx < max_snaps) {
            float* dst = reinterpret_cast<float*>(ple_ptrs[b]);
            const float* src = ple_conv_snaps +
                ((size_t)b * (size_t)max_snaps + (size_t)snap_idx) * (size_t)ple_step_elems;
            dst[idx] = src[idx];
        }
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_silu_packed_snap_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_ptrs,
    float* __restrict__ conv_snaps_visit,
    float* __restrict__ qkv_out,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t total_snaps,
    int32_t conv_dim
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= conv_dim || b >= batch) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = reinterpret_cast<float*>(conv_ptrs[b]) + (size_t)c * 3;

    barbatos_pdl_wait();
    const BarbatosPackedLaneDesc d = lane_descs[b];
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (int r = 0; r < d.row_len; ++r) {
        const int row = d.row_start + r;
        if (row < 0 || row >= total_rows) continue;
        const float x = qkv_in[(size_t)row * conv_dim + c];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_out[(size_t)row * conv_dim + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (r + 1 < d.row_len && conv_snaps_visit != nullptr) {
            const int snap_idx = d.snap_base + r;
            if (snap_idx >= 0 && snap_idx < total_snaps) {
                float* sn = conv_snaps_visit + ((size_t)snap_idx * conv_dim + c) * 3;
                sn[0] = s0;
                sn[1] = s1;
                sn[2] = s2;
            }
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    barbatos_pdl_launch_dependents();
}

template <int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_packed_log_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const uint64_t* __restrict__ ssm_ptrs,
    float* __restrict__ gdn_log_visit,
    float* __restrict__ out,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = blockIdx.z;
    if (hv >= num_v_heads || b >= batch) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

    barbatos_pdl_wait();
    const BarbatosPackedLaneDesc d = lane_descs[b];
    const uint8_t* st_head = reinterpret_cast<const uint8_t*>(
        reinterpret_cast<const float*>(ssm_ptrs[b]) + (size_t)hv * 128 * 128);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<false, V_SPLITS>(
            st_head, nullptr, (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < d.row_len; ++r) {
        const int row_i = d.row_start + r;
        if (row_i < 0 || row_i >= total_rows) continue;
        const size_t row = (size_t)row_i;
        const float* row_qkv = qkv_silu + row * conv_dim;
        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            qv = row_qkv[q_off + tid];
            kv = row_qkv[k_off + tid];
            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sk_val = kv * s_k_inv;
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = sk_val;
            if (hv < num_k_heads && v_split == 0) {
                float* log_row = gdn_log_visit + row * log_row_stride;
                log_row[hk * 128 + tid] = sk_val;
            }
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[row * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[row * num_v_heads + hv]);
        const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

        if (warp == 0) {
            float* log_row = gdn_log_visit + row * log_row_stride;
            gdn_vec_store_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col, vt);
            if (lane == 0 && v_split == 0) {
                log_row[log_k_elems + log_v_elems + hv] = decay;
                log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
            }
        }

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if (warp == 0) {
            Vec ov = s_part_ov[0][lane];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                ov = gdn_vec_add<V_SPLITS>(ov, s_part_ov[w][lane]);
            }
            gdn_vec_store_f32_aligned<V_SPLITS>(out + row * num_v_heads * 128 + hv * 128 + v_base, lane, ov);
        }
        __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(32) qwen4_spec_accept_packed_kernel(
    const int32_t* __restrict__ flat_tokens,
    const int32_t* __restrict__ sample_out,
    int32_t* __restrict__ keep_lens,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t batch,
    int32_t total_rows
) {
    barbatos_pdl_wait();
    const int b = threadIdx.x;
    if (b >= batch) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const BarbatosPackedLaneDesc d = lane_descs[b];
    int keep = 1;
    for (int i = 0; i < d.row_len - 1; ++i) {
        const int row = d.row_start + i;
        if (row < 0 || row + 1 >= total_rows) break;
        const int draft = flat_tokens[row + 1];
        const int tgt = sample_out[row];
        if (tgt >= 0 && draft == tgt) {
            keep += 1;
        } else {
            break;
        }
    }
    keep_lens[b] = keep;
    barbatos_pdl_launch_dependents();
}

template <int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_commit_packed_all_128_kernel(
    const uint64_t* __restrict__ ssm_ptrs_all,
    const float* __restrict__ gdn_log_all,
    const int32_t* __restrict__ keep_lens,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int lin_b = blockIdx.z;
    const int lin = lin_b / batch;
    const int b = lin_b % batch;
    if (hv >= num_v_heads || lin >= n_lin) return;

    barbatos_pdl_wait();

    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_split * V_PER_CTA + lane * V_PER_LANE;

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    const size_t log_visit_stride = (size_t)total_rows * log_row_stride;

    const BarbatosPackedLaneDesc d = lane_descs[b];
    int keep_len = keep_lens[b];
    if (keep_len > d.row_len) keep_len = d.row_len;
    if (d.row_start < 0) keep_len = 0;
    else if (d.row_start + keep_len > total_rows) keep_len = total_rows - d.row_start;
    if (keep_len <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }

    uint8_t* st_dst = reinterpret_cast<uint8_t*>(
        reinterpret_cast<float*>(ssm_ptrs_all[(size_t)lin * batch + b]) + (size_t)hv * 128 * 128);
    const float* log_lane = gdn_log_all
        + (size_t)lin * log_visit_stride + (size_t)d.row_start * log_row_stride;

    __shared__ float s_k[128];
    __shared__ Vec s_part_kv[8][32];

    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<false, V_SPLITS>(
            st_dst, nullptr, (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int r = 0; r < keep_len; ++r) {
        const float* log_row = log_lane + (size_t)r * log_row_stride;
        if (tid < 128) s_k[tid] = log_row[hk * 128 + tid];
        const Vec vt = gdn_vec_load_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col);
        const float decay = log_row[log_k_elems + log_v_elems + hv];
        const float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        __syncthreads();

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            col[kk] = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        gdn_state_store_v<false, V_SPLITS>(
            st_dst, nullptr, (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) qwen4_gdn_conv_commit_packed_all_kernel(
    const uint64_t* __restrict__ conv_ptrs_all,
    const float* __restrict__ conv_snaps_all,
    const int32_t* __restrict__ keep_lens,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_snaps,
    int32_t conv_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int lin_b = blockIdx.y;
    const int lin = lin_b / batch;
    const int b = lin_b % batch;
    if (idx >= conv_elems || lin >= n_lin) return;

    barbatos_pdl_wait();
    const BarbatosPackedLaneDesc d = lane_descs[b];
    const int keep_len = keep_lens[b];
    if (keep_len <= 0 || keep_len >= d.row_len) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int snap_idx = d.snap_base + (keep_len - 1);
    if (snap_idx >= 0 && snap_idx < total_snaps) {
        float* dst = reinterpret_cast<float*>(conv_ptrs_all[(size_t)lin * batch + b]);
        const float* src = conv_snaps_all
            + ((size_t)lin * total_snaps + (size_t)snap_idx) * conv_elems;
        dst[idx] = src[idx];
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_ple_conv_commit_packed_f32(
    const uint64_t* ple_ptrs,
    const float* ple_conv_snaps,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t max_snaps,
    int32_t ple_step_elems,
    void* stream
) {
    if (batch < 1 || batch > 16 || max_snaps < 1 || max_snaps > 3 || ple_step_elems <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (ple_ptrs == nullptr || ple_conv_snaps == nullptr || keep_lens == nullptr ||
        lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(((int64_t)ple_step_elems + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_conv_commit_packed_kernel, grid, dim3(256), 0, stream,
        ple_ptrs, ple_conv_snaps, keep_lens, lane_descs, batch, max_snaps, ple_step_elems);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    float* qkv_out,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t total_snaps,
    int32_t conv_dim,
    void* stream
) {
    if (batch < 1 || batch > 16) return (int32_t)cudaErrorInvalidValue;
    if (total_rows < batch || total_rows > 24) return (int32_t)cudaErrorInvalidValue;
    if (total_snaps != total_rows - batch) return (int32_t)cudaErrorInvalidValue;
    if (total_snaps > 18) return (int32_t)cudaErrorInvalidValue;
    if (conv_dim <= 0) return (int32_t)cudaErrorInvalidValue;
    if (qkv_in == nullptr || conv_w == nullptr || conv_ptrs == nullptr ||
        qkv_out == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (total_snaps > 0 && conv_snaps_visit == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)((conv_dim + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_packed_snap_kernel, grid, dim3(256), 0, stream,
        qkv_in, conv_w, conv_ptrs, conv_snaps_visit, qkv_out, lane_descs,
        batch, total_rows, total_snaps, conv_dim);
}

int32_t barbatos_qwen4_gdn_recurrence_packed_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    float* out,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch < 1 || batch > 16) return (int32_t)cudaErrorInvalidValue;
    if (total_rows < batch || total_rows > 24) return (int32_t)cudaErrorInvalidValue;
    if (num_k_heads <= 0 || num_v_heads <= 0) return (int32_t)cudaErrorInvalidValue;
    if (head_dim != 128) return (int32_t)cudaErrorInvalidValue;
    if (qkv_silu == nullptr || alpha == nullptr || beta_raw == nullptr ||
        ssm_a == nullptr || dt_bias == nullptr || ssm_ptrs == nullptr ||
        gdn_log_visit == nullptr || out == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits(batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_packed_log_kernel<4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            lane_descs, batch, total_rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_packed_log_kernel<2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
            lane_descs, batch, total_rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_packed_log_kernel<1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, out,
        lane_descs, batch, total_rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_spec_accept_packed_i32(
    const int32_t* flat_tokens,
    const int32_t* sample_out,
    int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    void* stream
) {
    if (batch < 1 || batch > 16) return (int32_t)cudaErrorInvalidValue;
    if (total_rows < batch || total_rows > 24) return (int32_t)cudaErrorInvalidValue;
    if (flat_tokens == nullptr || sample_out == nullptr ||
        keep_lens == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_spec_accept_packed_kernel, dim3(1), dim3(32), 0, stream,
        flat_tokens, sample_out, keep_lens, lane_descs, batch, total_rows);
}

int32_t barbatos_qwen4_gdn_commit_packed_all_f32(
    const uint64_t* ssm_ptrs_all,
    const float* gdn_log_all,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    void* stream
) {
    if (n_lin <= 0) return (int32_t)cudaErrorInvalidValue;
    if (batch < 1 || batch > 16) return (int32_t)cudaErrorInvalidValue;
    if (total_rows < batch || total_rows > 24) return (int32_t)cudaErrorInvalidValue;
    if (num_k_heads <= 0 || num_v_heads <= 0) return (int32_t)cudaErrorInvalidValue;
    if (ssm_ptrs_all == nullptr || gdn_log_all == nullptr ||
        keep_lens == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits(n_lin * batch * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)(n_lin * batch));
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_packed_all_128_kernel<4>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, lane_descs,
            n_lin, batch, total_rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_packed_all_128_kernel<2>, grid, dim3(256), 0, stream,
            ssm_ptrs_all, gdn_log_all, keep_lens, lane_descs,
            n_lin, batch, total_rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_packed_all_128_kernel<1>, grid, dim3(256), 0, stream,
        ssm_ptrs_all, gdn_log_all, keep_lens, lane_descs,
        n_lin, batch, total_rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_conv_commit_packed_all_f32(
    const uint64_t* conv_ptrs_all,
    const float* conv_snaps_all,
    const int32_t* keep_lens,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t n_lin,
    int32_t batch,
    int32_t total_snaps,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0) return (int32_t)cudaErrorInvalidValue;
    if (batch < 1 || batch > 16) return (int32_t)cudaErrorInvalidValue;
    if (total_snaps < 0 || total_snaps > 18) return (int32_t)cudaErrorInvalidValue;
    if (conv_elems <= 0) return (int32_t)cudaErrorInvalidValue;
    if (conv_ptrs_all == nullptr || keep_lens == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (total_snaps == 0) return 0;
    if (conv_snaps_all == nullptr) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)((conv_elems + 255) / 256), (unsigned)(n_lin * batch));
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_commit_packed_all_kernel, grid, dim3(256), 0, stream,
        conv_ptrs_all, conv_snaps_all, keep_lens, lane_descs,
        n_lin, batch, total_snaps, conv_elems);
}

void barbatos_qwen4_gdn_set_vsplit_override(int32_t mode) {
    g_gdn_vsplit_override.store(mode, std::memory_order_relaxed);
}

}  // extern "C"

namespace {

template <bool STATE_FP16>
static int32_t gdn_recurrence_norm_gate_q8_single_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_state
        || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(num_v_heads, (int64_t)rows * num_v_heads, rows);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<true, STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel<true, STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_kernel<true, STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, (float*)nullptr,
        z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        rows, num_k_heads, num_v_heads);
}

template <bool STATE_FP16>
static int32_t gdn_recurrence_log_norm_gate_q8_single_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_state
        || !gdn_log_visit || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(num_v_heads, (int64_t)rows * num_v_heads, rows);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<true, STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            rows, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_log_kernel<true, STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            rows, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_log_kernel<true, STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit, (float*)nullptr,
        z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        rows, num_k_heads, num_v_heads);
}

template <bool STATE_FP16>
static int32_t gdn_recurrence_batch_log_norm_gate_q8_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_ptrs
        || !gdn_log_visit || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(
        batch * num_v_heads, (int64_t)batch * k_steps * num_v_heads, k_steps);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<true, STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_batch_log_kernel<true, STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, (float*)nullptr,
            z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_recurrence_128_batch_log_kernel<true, STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit, (float*)nullptr,
        z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        batch, k_steps, num_k_heads, num_v_heads);
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_norm_gate_q8_single_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_norm_gate_q8_single_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_log_norm_gate_q8_single_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_log_norm_gate_q8_single_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_log_visit,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_batch_log_norm_gate_q8_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit,
        z_gate, norm_w, out_q8, rms_eps, batch, k_steps, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_batch_log_norm_gate_q8_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_ptrs, gdn_log_visit,
        z_gate, norm_w, out_q8, rms_eps, batch, k_steps, num_k_heads, num_v_heads, head_dim, stream);
}

}  // extern "C"

namespace {

// ============================================================================
// Fused conv1d_silu + GDN recurrence + RMSNorm + sigmoid(z) + Q8_1 (K=1: Single & Batch B=1..64)
// Eliminates 30 kernel launches/step AND the entire [B, 8192] FP32 qkv_silu HBM write+read!
// - Warps 0..3 compute 4-tap conv1d + SiLU + L2-norm for Q[hk] and K[hk] in registers.
// - Warps 4..7 simultaneously compute 4-tap conv1d + SiLU for V[hv, v_split] into s_v[]
//   and write back disjoint conv_state[v] (zero extra barriers!).
// - Lock-free last-reader-wins atomic on `g_gdn_conv_qk_done[b * num_k_heads + hk]` guarantees
//   ZERO data race on shared Q/K conv_state across GQA-2 v-heads (and V_SPLITS > 1!),
//   ZERO spin-waiting, and self-resets to 0 before kernel exit (CUDA Graph + PDL safe!).
// ============================================================================
template <bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_conv_recurrence_128_k1_kernel(
    const float* __restrict__ qkv_raw,      // [batch, conv_dim]
    const float* __restrict__ conv_w,       // [conv_dim, 4]
    float* __restrict__ conv_state_single,  // [conv_dim, 3] (used when conv_ptrs == nullptr)
    const uint64_t* __restrict__ conv_ptrs, // [batch] -> float[conv_dim, 3] (or nullptr)
    const float* __restrict__ alpha,        // [batch, num_v_heads]
    const float* __restrict__ beta_raw,     // [batch, num_v_heads]
    const float* __restrict__ ssm_a,        // [num_v_heads]
    const float* __restrict__ dt_bias,      // [num_v_heads]
    float* __restrict__ ssm_state_single,   // [num_v_heads, 128, 128] (used when ssm_ptrs == nullptr)
    const uint64_t* __restrict__ ssm_ptrs,  // [batch] -> state (or nullptr)
    const float* __restrict__ z_gate,       // [batch, num_v_heads * 128]
    const float* __restrict__ norm_w,       // [128]
    GdnSmemQ8_1* __restrict__ out_q8,       // [batch * num_v_heads * 4]
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = blockIdx.z;
    if (hv >= num_v_heads || b >= batch) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const unsigned int total_qk_readers = (unsigned int)((num_v_heads / num_k_heads) * V_SPLITS);
    const int tid = threadIdx.x;    // 0..255
    const int lane = tid & 31;      // 0..31
    const int warp = tid >> 5;      // 0..7
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ alignas(16) float s_v[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_write_qk;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    // Issue SSM state HBM loads FIRST so the ~400-cycle HBM latency overlaps
    // completely with the inline conv1d + SiLU + L2-norm prologue!
    uint8_t* st_base = (ssm_ptrs != nullptr)
        ? reinterpret_cast<uint8_t*>(ssm_ptrs[b])
        : reinterpret_cast<uint8_t*>(ssm_state_single);
    uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    float* st_scales = gdn_state_head_scales<STATE_FP16>(st_base, num_v_heads, hv);

    // Compact register storage for INT16 V_SPLITS=1: short4 (2 regs) + scale (1 reg) = 48 regs
    // vs 64 regs for float4 -> eliminates register spills completely (0-byte stack frame)!
    short4 col_i16[16];
    float col_sc[16];
    Vec col[16];
    if constexpr (STATE_FP16 && V_SPLITS == 1) {
        const size_t v_blk = (size_t)v_col >> 4;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const size_t k = (size_t)(k_base + kk);
            col_i16[kk] = *reinterpret_cast<const short4*>(st_head + (k * 128 + (size_t)v_col) * 2);
            col_sc[kk] = st_scales[k * GDN_STATE_V_BLOCKS + v_blk];
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
                st_head, st_scales,
                (size_t)(k_base + kk) * 128 + (size_t)v_col);
        }
    }

    float* conv_base = (conv_ptrs != nullptr)
        ? reinterpret_cast<float*>(conv_ptrs[b])
        : conv_state_single;
    const float* row_qkv = qkv_raw + (size_t)b * conv_dim;

    float qv = 0.0f, kv = 0.0f;
    float qs1 = 0.0f, qs2 = 0.0f, qx = 0.0f;
    float ks1 = 0.0f, ks2 = 0.0f, kx = 0.0f;
    if (tid < 128) {
        const size_t cq = (size_t)(q_off + tid);
        const float4 qw = *reinterpret_cast<const float4*>(conv_w + cq * 4);
        const float* qst = conv_base + cq * 3;
        const float qs0 = qst[0];
        qs1 = qst[1];
        qs2 = qst[2];
        qx = row_qkv[cq];
        qv = silu_f(fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w))));

        const size_t ck = (size_t)(k_off + tid);
        const float4 kw = *reinterpret_cast<const float4*>(conv_w + ck * 4);
        const float* kst = conv_base + ck * 3;
        const float ks0 = kst[0];
        ks1 = kst[1];
        ks2 = kst[2];
        kx = row_qkv[ck];
        kv = silu_f(fmaf(ks0, kw.x, fmaf(ks1, kw.y, fmaf(ks2, kw.z, kx * kw.w))));

        const float q_sq = warp_sum_gdn(qv * qv);
        const float k_sq = warp_sum_gdn(kv * kv);
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
    } else {
        const int vd = tid - 128;
        if (vd < V_PER_CTA) {
            const size_t cv = (size_t)(v_off + v_base + vd);
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + cv * 4);
            float* vst = conv_base + cv * 3;
            const float vs0 = vst[0];
            const float vs1 = vst[1];
            const float vs2 = vst[2];
            const float vx = row_qkv[cv];
            s_v[vd] = silu_f(fmaf(vs0, vw.x, fmaf(vs1, vw.y, fmaf(vs2, vw.z, vx * vw.w))));
            vst[0] = vs1;
            vst[1] = vs2;
            vst[2] = vx;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
        float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
        tq = warp_sum_gdn(tq);
        tk = warp_sum_gdn(tk);
        if (lane == 0) {
            s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
            s_k_inv = rsqrtf(tk + 1e-6f);
            if (total_qk_readers == 1u) {
                s_write_qk = 1;
            } else {
                const size_t qk_slot = (size_t)b * (size_t)num_k_heads + (size_t)hk;
                const unsigned int prev = gdn_atomic_add_acq_rel_u32(&g_gdn_conv_qk_done[qk_slot], 1u);
                if (prev + 1u == total_qk_readers) {
                    gdn_st_release_u32(&g_gdn_conv_qk_done[qk_slot], 0u);
                    s_write_qk = 1;
                } else {
                    s_write_qk = 0;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 128) {
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = kv * s_k_inv;
        if (s_write_qk != 0) {
            float* qst = conv_base + (size_t)(q_off + tid) * 3;
            qst[0] = qs1;
            qst[1] = qs2;
            qst[2] = qx;
            float* kst = conv_base + (size_t)(k_off + tid) * 3;
            kst[0] = ks1;
            kst[1] = ks2;
            kst[2] = kx;
        }
    }
    __syncthreads();

    const float decay = __expf(a_val * softplus_f(alpha[(size_t)b * num_v_heads + hv] + dt_b));
    const float beta = sigmoid_f(beta_raw[(size_t)b * num_v_heads + hv]);
    const Vec vt = *reinterpret_cast<const Vec*>(&s_v[lane * V_PER_LANE]);

    Vec kv_p = gdn_vec_zero<V_SPLITS>();
    if constexpr (STATE_FP16 && V_SPLITS == 1) {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sc = col_sc[kk];
            const short4 q = col_i16[kk];
            const float4 sv = make_float4(
                ((float)q.x * sc) * decay,
                ((float)q.y * sc) * decay,
                ((float)q.z * sc) * decay,
                ((float)q.w * sc) * decay);
            kv_p = gdn_vec_fma_vs<1>(sv, sk, kv_p);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
    }
    s_part_kv[warp][lane] = kv_p;
    __syncthreads();

    Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
    }

    const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
    Vec ov_p = gdn_vec_zero<V_SPLITS>();
    if constexpr (STATE_FP16 && V_SPLITS == 1) {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            const float sc = col_sc[kk];
            const short4 q = col_i16[kk];
            const float4 sv = make_float4(
                fmaf(sk, delta.x, ((float)q.x * sc) * decay),
                fmaf(sk, delta.y, ((float)q.y * sc) * decay),
                fmaf(sk, delta.z, ((float)q.z * sc) * decay),
                fmaf(sk, delta.w, ((float)q.w * sc) * decay));
            ov_p = gdn_vec_fma_vs<1>(sv, sq, ov_p);
            gdn_state_store_v<true, 1>(
                st_head, st_scales,
                (size_t)(k_base + kk) * 128 + (size_t)v_col, sv);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
            gdn_state_store_v<STATE_FP16, V_SPLITS>(
                st_head, st_scales,
                (size_t)(k_base + kk) * 128 + (size_t)v_col, sv);
        }
    }
    s_part_ov[warp][lane] = ov_p;
    __syncthreads();

    gdn_fused_norm_gate_q8_epilogue<V_SPLITS>(
        s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
        (size_t)b, hv, num_v_heads, v_split, warp, lane);
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Fused conv1d_silu_batch_snap + GDN batch_log recurrence + norm_gate_q8 (BatchSpec K=2..8)
// Holds per-channel 3-tap conv_state in SMEM (4.5 KiB -> 0 extra live registers in recurrence!)
// ============================================================================
template <bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_conv_recurrence_128_batch_log_kernel(
    const float* __restrict__ qkv_raw,      // [batch * k_steps, conv_dim]
    const float* __restrict__ conv_w,       // [conv_dim, 4]
    const uint64_t* __restrict__ conv_ptrs, // [batch] -> float[conv_dim, 3]
    float* __restrict__ conv_snaps_visit,   // [batch, k_steps - 1, conv_dim, 3]
    const float* __restrict__ alpha,        // [batch * k_steps, num_v_heads]
    const float* __restrict__ beta_raw,     // [batch * k_steps, num_v_heads]
    const float* __restrict__ ssm_a,        // [num_v_heads]
    const float* __restrict__ dt_bias,      // [num_v_heads]
    const uint64_t* __restrict__ ssm_ptrs,  // [batch] -> const state
    float* __restrict__ gdn_log_visit,      // [batch * k_steps, log_row_stride]
    const float* __restrict__ z_gate,       // [batch * k_steps, num_v_heads * 128]
    const float* __restrict__ norm_w,       // [128]
    GdnSmemQ8_1* __restrict__ out_q8,       // [batch * k_steps * num_v_heads * 4]
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = blockIdx.z;
    if (hv >= num_v_heads || b >= batch) return;
    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const unsigned int total_qk_readers = (unsigned int)((num_v_heads / num_k_heads) * V_SPLITS);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);
    const int n_snaps = k_steps - 1;

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ alignas(16) float s_v[128];
    __shared__ float s_conv_q[128][3];
    __shared__ float s_conv_k[128][3];
    __shared__ float s_conv_v[V_PER_CTA][3];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_write_qk;
    __shared__ int s_is_last;

    barbatos_pdl_wait();
    const uint8_t* st_base = reinterpret_cast<const uint8_t*>(ssm_ptrs[b]);
    const uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    const float* st_scales =
        gdn_state_head_scales_const<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    float* conv_base = reinterpret_cast<float*>(conv_ptrs[b]);
    if (tid < 128) {
        const float* qst = conv_base + (size_t)(q_off + tid) * 3;
        s_conv_q[tid][0] = qst[0];
        s_conv_q[tid][1] = qst[1];
        s_conv_q[tid][2] = qst[2];
        const float* kst = conv_base + (size_t)(k_off + tid) * 3;
        s_conv_k[tid][0] = kst[0];
        s_conv_k[tid][1] = kst[1];
        s_conv_k[tid][2] = kst[2];
    } else {
        const int vd = tid - 128;
        if (vd < V_PER_CTA) {
            const float* vst = conv_base + (size_t)(v_off + v_base + vd) * 3;
            s_conv_v[vd][0] = vst[0];
            s_conv_v[vd][1] = vst[1];
            s_conv_v[vd][2] = vst[2];
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (total_qk_readers == 1u) {
            s_write_qk = 1;
        } else {
            const size_t qk_slot = (size_t)b * (size_t)num_k_heads + (size_t)hk;
            const unsigned int prev = gdn_atomic_add_acq_rel_u32(&g_gdn_conv_qk_done[qk_slot], 1u);
            if (prev + 1u == total_qk_readers) {
                gdn_st_release_u32(&g_gdn_conv_qk_done[qk_slot], 0u);
                s_write_qk = 1;
            } else {
                s_write_qk = 0;
            }
        }
    }
    __syncthreads();

    for (int r = 0; r < k_steps; ++r) {
        const size_t row = (size_t)b * k_steps + r;
        const float* row_qkv = qkv_raw + row * conv_dim;
        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            const size_t cq = (size_t)(q_off + tid);
            const float4 qw = *reinterpret_cast<const float4*>(conv_w + cq * 4);
            const float qs0 = s_conv_q[tid][0];
            const float qs1 = s_conv_q[tid][1];
            const float qs2 = s_conv_q[tid][2];
            const float qx = row_qkv[cq];
            qv = silu_f(fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w))));
            s_conv_q[tid][0] = qs1;
            s_conv_q[tid][1] = qs2;
            s_conv_q[tid][2] = qx;

            const size_t ck = (size_t)(k_off + tid);
            const float4 kw = *reinterpret_cast<const float4*>(conv_w + ck * 4);
            const float ks0 = s_conv_k[tid][0];
            const float ks1 = s_conv_k[tid][1];
            const float ks2 = s_conv_k[tid][2];
            const float kx = row_qkv[ck];
            kv = silu_f(fmaf(ks0, kw.x, fmaf(ks1, kw.y, fmaf(ks2, kw.z, kx * kw.w))));
            s_conv_k[tid][0] = ks1;
            s_conv_k[tid][1] = ks2;
            s_conv_k[tid][2] = kx;

            if (s_write_qk != 0 && conv_snaps_visit != nullptr && r < n_snaps) {
                const size_t sn_row = ((size_t)b * n_snaps + r) * conv_dim;
                float* snq = conv_snaps_visit + (sn_row + cq) * 3;
                snq[0] = qs1; snq[1] = qs2; snq[2] = qx;
                float* snk = conv_snaps_visit + (sn_row + ck) * 3;
                snk[0] = ks1; snk[1] = ks2; snk[2] = kx;
            }

            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        } else {
            const int vd = tid - 128;
            if (vd < V_PER_CTA) {
                const size_t cv = (size_t)(v_off + v_base + vd);
                const float4 vw = *reinterpret_cast<const float4*>(conv_w + cv * 4);
                const float vs0 = s_conv_v[vd][0];
                const float vs1 = s_conv_v[vd][1];
                const float vs2 = s_conv_v[vd][2];
                const float vx = row_qkv[cv];
                s_v[vd] = silu_f(fmaf(vs0, vw.x, fmaf(vs1, vw.y, fmaf(vs2, vw.z, vx * vw.w))));
                s_conv_v[vd][0] = vs1;
                s_conv_v[vd][1] = vs2;
                s_conv_v[vd][2] = vx;
                if (conv_snaps_visit != nullptr && r < n_snaps) {
                    const size_t sn_row = ((size_t)b * n_snaps + r) * conv_dim;
                    float* snv = conv_snaps_visit + (sn_row + cv) * 3;
                    snv[0] = vs1; snv[1] = vs2; snv[2] = vx;
                }
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sk_val = kv * s_k_inv;
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = sk_val;
            if (hv < num_k_heads && v_split == 0) {
                float* log_row = gdn_log_visit + row * log_row_stride;
                log_row[hk * 128 + tid] = sk_val;
            }
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[row * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[row * num_v_heads + hv]);
        const Vec vt = *reinterpret_cast<const Vec*>(&s_v[lane * V_PER_LANE]);

        if (warp == 0) {
            float* log_row = gdn_log_visit + row * log_row_stride;
            gdn_vec_store_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col, vt);
            if (lane == 0 && v_split == 0) {
                log_row[log_k_elems + log_v_elems + hv] = decay;
                log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
            }
        }

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if constexpr (V_SPLITS == 1) {
            gdn_fused_norm_gate_q8_epilogue<1>(
                s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
                row, hv, num_v_heads, v_split, warp, lane);
        } else {
            gdn_fused_vsplit_stage_step<V_SPLITS>(
                s_part_ov, row, hv, num_v_heads, v_split, warp, lane);
        }
    }

    // Write back final post-(k_steps-1) conv_state for Q/K (winning CTA) and V (disjoint per CTA)
    if (tid < 128) {
        if (s_write_qk != 0) {
            float* qst = conv_base + (size_t)(q_off + tid) * 3;
            qst[0] = s_conv_q[tid][0];
            qst[1] = s_conv_q[tid][1];
            qst[2] = s_conv_q[tid][2];
            float* kst = conv_base + (size_t)(k_off + tid) * 3;
            kst[0] = s_conv_k[tid][0];
            kst[1] = s_conv_k[tid][1];
            kst[2] = s_conv_k[tid][2];
        }
    } else {
        const int vd = tid - 128;
        if (vd < V_PER_CTA) {
            float* vst = conv_base + (size_t)(v_off + v_base + vd) * 3;
            vst[0] = s_conv_v[vd][0];
            vst[1] = s_conv_v[vd][1];
            vst[2] = s_conv_v[vd][2];
        }
    }

    if constexpr (V_SPLITS > 1) {
        gdn_fused_vsplit_finalize_steps<V_SPLITS>(
            &s_is_last, z_gate, norm_w, out_q8, rms_eps,
            (size_t)b * (size_t)k_steps, k_steps, b, hv, num_v_heads, warp, lane);
    }
    barbatos_pdl_launch_dependents();
}

template <bool STATE_FP16>
static int32_t gdn_prefill_norm_gate_q8_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* gdn_out_scratch,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || !qkv_silu || !alpha || !beta_raw
        || !ssm_a || !dt_bias || !ssm_state || !gdn_out_scratch || !z_gate
        || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    static const bool force_serial = (std::getenv("BARBATOS_QWEN4_GDN_SERIAL") != nullptr);
    if (rows >= 64 && !force_serial && gdn_wy32_bf16_enabled()) {
        // 256-CTA BF16 TC WY32 (100% SM saturation in 1 wave) + PDL-overlapped full-188-SM
        // L2-hot norm_gate_q8 (2.8us @ M=64, ~6us @ M=512, beating 32-CTA serial chunk epilogue).
        dim3 grid_wy((unsigned)num_v_heads, 8);
        const cudaError_t err = barbatos_launch_pdl(
            qwen4_gdn_prefill_wy32_bf16_kernel<STATE_FP16, false>, grid_wy, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr,
            gdn_out_scratch, (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_norm_gate_q8_1row_kernel, dim3((unsigned)((int64_t)rows * num_v_heads)), dim3(128), 0, stream,
            gdn_out_scratch, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps);
    }
    if (rows >= 32 && rows < 64 && !force_serial) {
        dim3 grid_wy((unsigned)num_v_heads, 8);
        const cudaError_t err = barbatos_launch_pdl(
            qwen4_gdn_prefill_wy16_kernel<STATE_FP16, false>, grid_wy, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr,
            gdn_out_scratch, (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
            rows, num_k_heads, num_v_heads);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_norm_gate_q8_1row_kernel, dim3((unsigned)((int64_t)rows * num_v_heads)), dim3(128), 0, stream,
            gdn_out_scratch, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps);
    }
    if (rows < 32 || force_serial) {
        return gdn_recurrence_norm_gate_q8_single_impl<STATE_FP16>(
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state,
            z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
    }
    // Fallback (e.g. TF32 opt-out or rows > 16384): unfused WY32 + norm_gate_q8
    const int32_t rc = launch_gdn_recurrence_impl<STATE_FP16>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, nullptr, gdn_out_scratch,
        rows, num_k_heads, num_v_heads, head_dim, stream);
    if (rc != 0) return rc;
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_norm_gate_q8_1row_kernel, dim3((unsigned)((int64_t)rows * num_v_heads)), dim3(128), 0, stream,
        gdn_out_scratch, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps);
}

template <bool STATE_FP16>
static int32_t gdn_conv_recurrence_k1_impl(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state_single,
    const uint64_t* conv_ptrs,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state_single,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || (num_v_heads % num_k_heads) != 0
        || (int64_t)batch * (int64_t)num_k_heads > (int64_t)GDN_CONV_QK_MAX_SLOTS
        || !qkv_raw || !conv_w || !alpha || !beta_raw || !ssm_a || !dt_bias
        || !z_gate || !norm_w || !out_q8
        || (conv_ptrs == nullptr && conv_state_single == nullptr)
        || (ssm_ptrs == nullptr && ssm_state_single == nullptr)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(
        batch * num_v_heads, (int64_t)batch * num_v_heads, 1);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv_recurrence_128_k1_kernel<STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_raw, conv_w, conv_state_single, conv_ptrs, alpha, beta_raw, ssm_a, dt_bias,
            ssm_state_single, ssm_ptrs, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv_recurrence_128_k1_kernel<STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_raw, conv_w, conv_state_single, conv_ptrs, alpha, beta_raw, ssm_a, dt_bias,
            ssm_state_single, ssm_ptrs, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_recurrence_128_k1_kernel<STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_raw, conv_w, conv_state_single, conv_ptrs, alpha, beta_raw, ssm_a, dt_bias,
        ssm_state_single, ssm_ptrs, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        batch, num_k_heads, num_v_heads);
}

template <bool STATE_FP16>
static int32_t gdn_conv_recurrence_batch_log_impl(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || (num_v_heads % num_k_heads) != 0
        || (int64_t)batch * (int64_t)num_k_heads > (int64_t)GDN_CONV_QK_MAX_SLOTS
        || !qkv_raw || !conv_w || !conv_ptrs || !alpha || !beta_raw || !ssm_a || !dt_bias
        || !ssm_ptrs || !gdn_log_visit || !z_gate || !norm_w || !out_q8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits_fused(
        batch * num_v_heads, (int64_t)batch * k_steps * num_v_heads, k_steps);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)batch);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv_recurrence_128_batch_log_kernel<STATE_FP16, 4>, grid, dim3(256), 0, stream,
            qkv_raw, conv_w, conv_ptrs, conv_snaps_visit, alpha, beta_raw, ssm_a, dt_bias,
            ssm_ptrs, gdn_log_visit, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_conv_recurrence_128_batch_log_kernel<STATE_FP16, 2>, grid, dim3(256), 0, stream,
            qkv_raw, conv_w, conv_ptrs, conv_snaps_visit, alpha, beta_raw, ssm_a, dt_bias,
            ssm_ptrs, gdn_log_visit, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            batch, k_steps, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_recurrence_128_batch_log_kernel<STATE_FP16, 1>, grid, dim3(256), 0, stream,
        qkv_raw, conv_w, conv_ptrs, conv_snaps_visit, alpha, beta_raw, ssm_a, dt_bias,
        ssm_ptrs, gdn_log_visit, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
        batch, k_steps, num_k_heads, num_v_heads);
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_prefill_wy32_tf32_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || !qkv_silu || !alpha || !beta_raw
        || !ssm_a || !dt_bias || !ssm_state || !out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy32_kernel<false>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_wy32_tf32_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || !qkv_silu || !alpha || !beta_raw
        || !ssm_a || !dt_bias || !ssm_state || !out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy32_kernel<true>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_wy32_bf16_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || !qkv_silu || !alpha || !beta_raw
        || !ssm_a || !dt_bias || !ssm_state || !out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy32_bf16_kernel<false, false>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_wy32_bf16_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (rows <= 0 || num_v_heads <= 0) return 0;
    if (head_dim != 128 || num_k_heads <= 0 || !qkv_silu || !alpha || !beta_raw
        || !ssm_a || !dt_bias || !ssm_state || !out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid_wy((unsigned)num_v_heads, 8);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_prefill_wy32_bf16_kernel<true, false>, grid_wy, dim3(256), 0, stream,
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, (const uint64_t*)nullptr, out,
        (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, 0.0f,
        rows, num_k_heads, num_v_heads);
}

int32_t barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* gdn_out_scratch,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_prefill_norm_gate_q8_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_out_scratch,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* gdn_out_scratch,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_prefill_norm_gate_q8_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, gdn_out_scratch,
        z_gate, norm_w, out_q8, rms_eps, rows, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_k1_impl<false>(
        qkv_raw, conv_w, conv_state, nullptr, alpha, beta_raw, ssm_a, dt_bias,
        ssm_state, nullptr, z_gate, norm_w, out_q8, rms_eps,
        1, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    float* conv_state,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_k1_impl<true>(
        qkv_raw, conv_w, conv_state, nullptr, alpha, beta_raw, ssm_a, dt_bias,
        ssm_state, nullptr, z_gate, norm_w, out_q8, rms_eps,
        1, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_k1_impl<false>(
        qkv_raw, conv_w, nullptr, conv_ptrs, alpha, beta_raw, ssm_a, dt_bias,
        nullptr, ssm_ptrs, z_gate, norm_w, out_q8, rms_eps,
        batch, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_k1_impl<true>(
        qkv_raw, conv_w, nullptr, conv_ptrs, alpha, beta_raw, ssm_a, dt_bias,
        nullptr, ssm_ptrs, z_gate, norm_w, out_q8, rms_eps,
        batch, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_batch_log_impl<false>(
        qkv_raw, conv_w, conv_ptrs, conv_snaps_visit, alpha, beta_raw, ssm_a, dt_bias,
        ssm_ptrs, gdn_log_visit, z_gate, norm_w, out_q8, rms_eps,
        batch, k_steps, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
    const float* qkv_raw,
    const float* conv_w,
    const uint64_t* conv_ptrs,
    float* conv_snaps_visit,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const uint64_t* ssm_ptrs,
    float* gdn_log_visit,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t batch,
    int32_t k_steps,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_conv_recurrence_batch_log_impl<true>(
        qkv_raw, conv_w, conv_ptrs, conv_snaps_visit, alpha, beta_raw, ssm_a, dt_bias,
        ssm_ptrs, gdn_log_visit, z_gate, norm_w, out_q8, rms_eps,
        batch, k_steps, num_k_heads, num_v_heads, head_dim, stream);
}

}  // extern "C"
#endif

// ---- DDTree + Twig Zero-Snapshot Multi-Branch Tree GDN Kernels (B=1, T <= 24, branches <= 4) ----
namespace {

// Tree 4-tap depthwise conv1d + SiLU using `tree_meta->anc3[u][0..2]`.
// Keeps `conv_state` READ-ONLY and writes ALL post-node snapshots `conv_snaps[0..tree_nodes-1]`.
// Grid: dim3((C + 255) / 256, tree_nodes), Block: 256.
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_silu_tree_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    float* __restrict__ conv_snaps,
    float* __restrict__ qkv_out,
    int32_t tree_nodes,
    int32_t C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int u = (int)blockIdx.y;
    if (c >= C || u >= tree_nodes) return;
    barbatos_pdl_wait();

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const float* st = conv_state + (size_t)c * 3;

    auto fetch_tap = [&](int8_t idx) -> float {
        return (idx < 0) ? st[3 + (int)idx] : qkv_in[(size_t)idx * (size_t)C + (size_t)c];
    };

    const float s0 = fetch_tap(tree_meta->anc3[u][0]);
    const float s1 = fetch_tap(tree_meta->anc3[u][1]);
    const float s2 = fetch_tap(tree_meta->anc3[u][2]);
    const float x  = qkv_in[(size_t)u * (size_t)C + (size_t)c];
    const float y  = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    qkv_out[(size_t)u * (size_t)C + (size_t)c] = silu_f(y);

    if (conv_snaps != nullptr) {
        float* sn = conv_snaps + ((size_t)u * (size_t)C + (size_t)c) * 3;
        sn[0] = s1;
        sn[1] = s2;
        sn[2] = x;
    }
    barbatos_pdl_launch_dependents();
}

template <int V_SPLITS>
__device__ __forceinline__ void gdn_fused_vsplit_finalize_tree_branch(
    int* s_is_last_ptr,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    float rms_eps,
    int b,
    int blen,
    int hv,
    int num_v_heads,
    int warp,
    int lane
) {
    static_assert(V_SPLITS > 1, "finalize_tree_branch is for V_SPLITS > 1");
    const size_t done_slot = (size_t)b * (size_t)num_v_heads + (size_t)hv;
    if (warp == 0) {
        __syncwarp();
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const unsigned int prev = atomicAdd(&g_gdn_fused_done[done_slot], 1u);
            *s_is_last_ptr = (prev == (unsigned int)(V_SPLITS - 1)) ? 1 : 0;
        }
    }
    __syncthreads();
    if (*s_is_last_ptr != 0) {
        if (warp == 0 && lane == 0) {
            atomicExch(&g_gdn_fused_done[done_slot], 0u);
        }
        if (warp < 4) {
            __threadfence();
            const int d = warp * 32 + lane;
            const float nw = norm_w[d];
            for (int step = 0; step < blen; ++step) {
                const int u = (int)tree_meta->branch_nodes[b][step];
                if ((int)tree_meta->owner_branch[u] != b) continue;
                const size_t head_slot = (size_t)u * (size_t)num_v_heads + (size_t)hv;
                const size_t head_base = head_slot * 128;
                float tot_sq = 0.0f;
#pragma unroll
                for (int s = 0; s < V_SPLITS; ++s) {
                    tot_sq += gdn_ld_cg_f32(&g_gdn_fused_part_sq[head_slot * 4 + s]);
                }
                const float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + rms_eps);
                const float xv = gdn_ld_cg_f32(&g_gdn_fused_ov[head_base + d]);
                const float y = (xv * inv_rms * nw) * sigmoid_f(z_gate[head_base + d]);
                const float amax = warp_max_gdn(fabsf(y));
                const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
                const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
                const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
                const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
                const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
                const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
                const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
                const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
                GdnSmemQ8_1* dst = out_q8 + head_slot * 4 + warp;
                if (lane == 0 || lane == 16) {
                    *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
                }
                if (lane == 0) dst->d = scale;
            }
        }
        __syncthreads();
    }
}

// Twig Zero-Snapshot Multi-Branch Tree Recurrence (read-only S_0, 100% L2 hit across <=4 branches!).
// Grid: dim3(num_v_heads, V_SPLITS, max_branches), Block: 256.
// Writes `gdn_log_visit[u]` and `out[u]` / `out_q8[u]` ONLY when `owner_branch[u] == b` (zero races!).
template <bool FUSE_NORM_GATE_Q8, bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_recurrence_128_tree_log_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_state,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    float* __restrict__ gdn_log_visit,
    float* __restrict__ out,
    const float* __restrict__ z_gate,
    const float* __restrict__ norm_w,
    GdnSmemQ8_1* __restrict__ out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int b = (int)blockIdx.z;
    if (hv >= num_v_heads) return;

    barbatos_pdl_wait();
    const int n_branches = tree_meta->n_branches;
    const int n_nodes = tree_meta->n_nodes;
    if (b >= n_branches) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int blen = (int)tree_meta->branch_lens[b];
    if (blen <= 0 || blen > BARBATOS_QWEN4_TREE_MAX_DEPTH) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int v_base = v_split * V_PER_CTA;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_base + lane * V_PER_LANE;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ Vec s_part_kv[8][32];
    __shared__ Vec s_part_ov[8][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ int s_is_last;

    const uint8_t* st_base = reinterpret_cast<const uint8_t*>(ssm_state);
    const uint8_t* st_head = st_base
        + (size_t)hv * 128 * 128 * gdn_state_elem_bytes<STATE_FP16>();
    const float* st_scales =
        gdn_state_head_scales_const<STATE_FP16>(st_base, num_v_heads, hv);
    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        col[kk] = gdn_state_load_v<STATE_FP16, V_SPLITS>(
            st_head, st_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col);
    }

    for (int step = 0; step < blen; ++step) {
        const int u = (int)tree_meta->branch_nodes[b][step];
        if (u < 0 || u >= tree_nodes) break;
        const bool is_owner = ((int)tree_meta->owner_branch[u] == b);
        const float* row_qkv = barbatos_pdl_coherent(qkv_silu) + (size_t)u * conv_dim;

        float qv = 0.0f, kv = 0.0f;
        if (tid < 128) {
            qv = row_qkv[q_off + tid];
            kv = row_qkv[k_off + tid];
            const float q_sq = warp_sum_gdn(qv * qv);
            const float k_sq = warp_sum_gdn(kv * kv);
            if (lane == 0) {
                s_red_q[warp] = q_sq;
                s_red_k[warp] = k_sq;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sk_val = kv * s_k_inv;
            s_q[tid] = qv * s_q_inv;
            s_k[tid] = sk_val;
            if (is_owner && hv < num_k_heads && v_split == 0 && gdn_log_visit != nullptr) {
                float* log_row = gdn_log_visit + (size_t)u * log_row_stride;
                log_row[hk * 128 + tid] = sk_val;
            }
        }
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)u * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)u * num_v_heads + hv]);
        const Vec vt = gdn_vec_load_f32_aligned<V_SPLITS>(row_qkv + v_off + v_base, lane);

        if (is_owner && warp == 0 && gdn_log_visit != nullptr) {
            float* log_row = gdn_log_visit + (size_t)u * log_row_stride;
            gdn_vec_store_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col, vt);
            if (lane == 0 && v_split == 0) {
                log_row[log_k_elems + log_v_elems + hv] = decay;
                log_row[log_k_elems + log_v_elems + num_v_heads + hv] = beta;
            }
        }

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
        Vec ov_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            const float sq = s_q[k_base + kk];
            Vec sv = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
            col[kk] = sv;
            ov_p = gdn_vec_fma_vs<V_SPLITS>(sv, sq, ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if (is_owner) {
            if constexpr (FUSE_NORM_GATE_Q8) {
                if constexpr (V_SPLITS == 1) {
                    gdn_fused_norm_gate_q8_epilogue<1>(
                        s_part_ov, s_q, &s_is_last, z_gate, norm_w, out_q8, rms_eps,
                        (size_t)u, hv, num_v_heads, v_split, warp, lane);
                } else {
                    gdn_fused_vsplit_stage_step<V_SPLITS>(
                        s_part_ov, (size_t)u, hv, num_v_heads, v_split, warp, lane);
                }
            } else {
                if (warp == 0) {
                    Vec ov = s_part_ov[0][lane];
#pragma unroll
                    for (int w = 1; w < 8; ++w) {
                        ov = gdn_vec_add<V_SPLITS>(ov, s_part_ov[w][lane]);
                    }
                    gdn_vec_store_f32_aligned<V_SPLITS>(
                        out + (size_t)u * num_v_heads * 128 + hv * 128 + v_base, lane, ov);
                }
                __syncthreads();
            }
        } else {
            __syncthreads();
        }
    }

    if constexpr (FUSE_NORM_GATE_Q8 && V_SPLITS > 1) {
        gdn_fused_vsplit_finalize_tree_branch<V_SPLITS>(
            &s_is_last, z_gate, norm_w, out_q8, tree_meta,
            rms_eps, b, blen, hv, num_v_heads, warp, lane);
    }

    // Zero any unused padding rows `u in [n_nodes, tree_nodes)` cleanly
    if (b == 0 && n_nodes < tree_nodes) {
        for (int u = n_nodes; u < tree_nodes; ++u) {
            if constexpr (FUSE_NORM_GATE_Q8) {
                if (v_split == 0 && warp < 4) {
                    GdnSmemQ8_1* dst = out_q8 + ((size_t)u * (size_t)num_v_heads + (size_t)hv) * 4 + warp;
                    if (lane < 8) dst->qs[lane] = 0;
                    if (lane == 0) dst->d = 0.0f;
                }
            } else {
                if (warp == 0) {
                    gdn_vec_store_f32_aligned<V_SPLITS>(
                        out + (size_t)u * num_v_heads * 128 + hv * 128 + v_base,
                        lane, gdn_vec_zero<V_SPLITS>());
                }
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// Single-launch GPU replay of ALL `n_lin` GDN SSM states along `accepted_nodes[0..keep_len-1]`!
// Grid: dim3(num_v_heads, V_SPLITS, n_lin), Block: 256.
template <bool STATE_FP16, int V_SPLITS = 1>
__global__ void __launch_bounds__(256, V_SPLITS == 1 ? 2 : (V_SPLITS == 2 ? 3 : 4))
qwen4_gdn_commit_tree_all_128_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    float* __restrict__ ssm_base_all,
    const float* __restrict__ gdn_log_all,
    const int32_t* __restrict__ accepted_nodes_dev,
    const int32_t* __restrict__ keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    using Vec = GdnVecT<V_SPLITS>;
    constexpr int V_PER_LANE = GdnVecTraits<V_SPLITS>::kElems;
    constexpr int V_PER_CTA = 128 / V_SPLITS;
    const int hv = blockIdx.x;
    const int v_split = (V_SPLITS > 1) ? (int)blockIdx.y : 0;
    const int lin = blockIdx.z;
    if (hv >= num_v_heads || lin >= n_lin) return;
    barbatos_pdl_wait();
    const int eff_keep_len = (keep_len_dev != nullptr) ? keep_len_dev[0] : keep_len_host;
    if (eff_keep_len <= 0 || eff_keep_len > BARBATOS_QWEN4_TREE_MAX_DEPTH) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k_base = warp * 16;
    const int v_col = v_split * V_PER_CTA + lane * V_PER_LANE;

    const size_t visit_bytes = gdn_state_visit_bytes<STATE_FP16>(num_v_heads);
    const size_t state_elem_bytes = gdn_state_elem_bytes<STATE_FP16>();
    const int log_k_elems = num_k_heads * 128;
    const int log_v_elems = num_v_heads * 128;
    const int log_row_stride = log_k_elems + log_v_elems + 2 * num_v_heads;
    const size_t log_visit_stride = (size_t)max_rows * log_row_stride;

    uint8_t* st_dst_base = reinterpret_cast<uint8_t*>(ssm_ptrs[lin]);
    uint8_t* st_dst = st_dst_base + (size_t)hv * 128 * 128 * state_elem_bytes;
    float* st_dst_scales = gdn_state_head_scales<STATE_FP16>(st_dst_base, num_v_heads, hv);
    uint8_t* st_base_head = nullptr;
    float* st_base_scales = nullptr;
    if (ssm_base_all != nullptr) {
        uint8_t* base_lin = reinterpret_cast<uint8_t*>(ssm_base_all) + (size_t)lin * visit_bytes;
        st_base_head = base_lin + (size_t)hv * 128 * 128 * state_elem_bytes;
        st_base_scales = gdn_state_head_scales<STATE_FP16>(base_lin, num_v_heads, hv);
    }
    const uint8_t* st_src = (from_base != 0 && st_base_head != nullptr) ? st_base_head : st_dst;
    const float* st_src_scales = (from_base != 0 && st_base_head != nullptr) ? st_base_scales : st_dst_scales;
    const float* log_visit = gdn_log_all + (size_t)lin * log_visit_stride;

    __shared__ float s_k[128];
    __shared__ Vec s_part_kv[8][32];

    Vec col[16];
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        const size_t elem = (size_t)(k_base + kk) * 128 + (size_t)v_col;
        const Vec sv = gdn_state_load_v<STATE_FP16, V_SPLITS>(st_src, st_src_scales, elem);
        col[kk] = sv;
        if (from_base == 0 && st_base_head != nullptr) {
            gdn_state_copy_v<STATE_FP16, V_SPLITS>(
                st_base_head, st_base_scales, st_src, st_src_scales, elem);
        }
    }

    for (int r = 0; r < eff_keep_len; ++r) {
        const int node = accepted_nodes_dev[r];
        if (node < 0 || node >= max_rows) break;
        const float* log_row = log_visit + (size_t)node * log_row_stride;
        if (tid < 128) s_k[tid] = log_row[hk * 128 + tid];
        const Vec vt = gdn_vec_load_f32_unaligned<V_SPLITS>(log_row + log_k_elems + hv * 128 + v_col);
        const float decay = log_row[log_k_elems + log_v_elems + hv];
        const float beta = log_row[log_k_elems + log_v_elems + num_v_heads + hv];
        __syncthreads();

        Vec kv_p = gdn_vec_zero<V_SPLITS>();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            Vec sv = gdn_vec_scale<V_SPLITS>(col[kk], decay);
            col[kk] = sv;
            kv_p = gdn_vec_fma_vs<V_SPLITS>(sv, sk, kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        Vec kv_mem = s_part_kv[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            kv_mem = gdn_vec_add<V_SPLITS>(kv_mem, s_part_kv[w][lane]);
        }

        const Vec delta = gdn_vec_sub_scale<V_SPLITS>(vt, kv_mem, beta);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float sk = s_k[k_base + kk];
            col[kk] = gdn_vec_fma_sv<V_SPLITS>(sk, delta, col[kk]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
        gdn_state_store_v<STATE_FP16, V_SPLITS>(
            st_dst, st_dst_scales,
            (size_t)(k_base + kk) * 128 + (size_t)v_col, col[kk]);
    }
    barbatos_pdl_launch_dependents();
}

// Single-launch GPU commit of ALL `n_lin` GDN conv1d states from `conv_snaps_all[lin, accepted_nodes[keep_len-1]]`!
// Grid: dim3((conv_elems + 255) / 256, n_lin), Block: 256.
__global__ void __launch_bounds__(256) qwen4_gdn_conv_commit_tree_all_kernel(
    const uint64_t* __restrict__ conv_ptrs,
    const float* __restrict__ conv_snaps_all,
    const int32_t* __restrict__ accepted_nodes_dev,
    const int32_t* __restrict__ keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_nodes,
    int32_t conv_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int lin = (int)blockIdx.y;
    if (idx >= conv_elems || lin >= n_lin) return;
    barbatos_pdl_wait();
    const int eff_keep_len = (keep_len_dev != nullptr) ? keep_len_dev[0] : keep_len_host;
    if (eff_keep_len <= 0 || eff_keep_len > BARBATOS_QWEN4_TREE_MAX_DEPTH) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int win_node = accepted_nodes_dev[eff_keep_len - 1];
    if (win_node < 0 || win_node >= max_nodes) {
        barbatos_pdl_launch_dependents();
        return;
    }
    float* dst = reinterpret_cast<float*>(conv_ptrs[lin]);
    const float* src = conv_snaps_all + ((size_t)lin * (size_t)max_nodes + (size_t)win_node) * (size_t)conv_elems;
    dst[idx] = src[idx];
    barbatos_pdl_launch_dependents();
}

template <bool STATE_FP16>
static int32_t gdn_recurrence_tree_log_impl(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* gdn_log_visit,
    float* out,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t max_branches,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || max_branches <= 0 || max_branches > BARBATOS_QWEN4_TREE_MAX_BRANCHES
        || head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || !qkv_silu || !alpha || !beta_raw || !ssm_a || !dt_bias || !ssm_state
        || !tree_meta || !gdn_log_visit) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const bool fuse_q8 = (out_q8 != nullptr);
    if (fuse_q8) {
        if (!z_gate || !norm_w) return (int32_t)cudaErrorInvalidValue;
        const int32_t vs = gdn_choose_vsplits_fused(
            max_branches * num_v_heads,
            (int64_t)tree_nodes * num_v_heads,
            BARBATOS_QWEN4_TREE_MAX_DEPTH);
        dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)max_branches);
        if (vs == 4) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_recurrence_128_tree_log_kernel<true, STATE_FP16, 4>, grid, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
                (float*)nullptr, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
                tree_nodes, num_k_heads, num_v_heads);
        }
        if (vs == 2) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_recurrence_128_tree_log_kernel<true, STATE_FP16, 2>, grid, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
                (float*)nullptr, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
                tree_nodes, num_k_heads, num_v_heads);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_tree_log_kernel<true, STATE_FP16, 1>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
            (float*)nullptr, z_gate, norm_w, (GdnSmemQ8_1*)out_q8, rms_eps,
            tree_nodes, num_k_heads, num_v_heads);
    } else {
        if (!out) return (int32_t)cudaErrorInvalidValue;
        const int32_t vs = gdn_choose_vsplits(max_branches * num_v_heads);
        dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)max_branches);
        if (vs == 4) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_recurrence_128_tree_log_kernel<false, STATE_FP16, 4>, grid, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
                out, (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, rms_eps,
                tree_nodes, num_k_heads, num_v_heads);
        }
        if (vs == 2) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_recurrence_128_tree_log_kernel<false, STATE_FP16, 2>, grid, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
                out, (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, rms_eps,
                tree_nodes, num_k_heads, num_v_heads);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_tree_log_kernel<false, STATE_FP16, 1>, grid, dim3(256), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta, gdn_log_visit,
            out, (const float*)nullptr, (const float*)nullptr, (GdnSmemQ8_1*)nullptr, rms_eps,
            tree_nodes, num_k_heads, num_v_heads);
    }
}

template <bool STATE_FP16>
static int32_t gdn_commit_tree_all_impl(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (n_lin <= 0 || max_rows <= 0 || max_rows > BARBATOS_QWEN4_TREE_MAX_NODES
        || head_dim != 128 || num_k_heads <= 0 || num_v_heads <= 0
        || (keep_len_dev == nullptr && (keep_len_host <= 0 || keep_len_host > BARBATOS_QWEN4_TREE_MAX_DEPTH))
        || !ssm_ptrs || !gdn_log_all || !accepted_nodes_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t vs = gdn_choose_vsplits(n_lin * num_v_heads);
    dim3 grid((unsigned)num_v_heads, (unsigned)vs, (unsigned)n_lin);
    if (vs == 4) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_tree_all_128_kernel<STATE_FP16, 4>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
            n_lin, max_rows, from_base, num_k_heads, num_v_heads);
    }
    if (vs == 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_commit_tree_all_128_kernel<STATE_FP16, 2>, grid, dim3(256), 0, stream,
            ssm_ptrs, ssm_base_all, gdn_log_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
            n_lin, max_rows, from_base, num_k_heads, num_v_heads);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_commit_tree_all_128_kernel<STATE_FP16, 1>, grid, dim3(256), 0, stream,
        ssm_ptrs, ssm_base_all, gdn_log_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
        n_lin, max_rows, from_base, num_k_heads, num_v_heads);
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_conv1d_silu_tree_f32(
    const float* qkv_in,
    const float* conv_w,
    const float* conv_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* conv_snaps,
    float* qkv_out,
    int32_t tree_nodes,
    int32_t C,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES || C <= 0
        || !qkv_in || !conv_w || !conv_state || !tree_meta || !qkv_out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(((int64_t)C + 255) / 256), (unsigned)tree_nodes);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_tree_kernel, grid, dim3(256), 0, stream,
        qkv_in, conv_w, conv_state, tree_meta, conv_snaps, qkv_out, tree_nodes, C);
}

int32_t barbatos_qwen4_gdn_recurrence_tree_log_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* gdn_log_visit,
    float* out,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t max_branches,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_tree_log_impl<false>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta,
        gdn_log_visit, out, z_gate, norm_w, out_q8, rms_eps,
        tree_nodes, max_branches, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    const float* ssm_state,
    const BarbatosQwen4TreeMeta* tree_meta,
    float* gdn_log_visit,
    float* out,
    const float* z_gate,
    const float* norm_w,
    void* out_q8,
    float rms_eps,
    int32_t tree_nodes,
    int32_t max_branches,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_recurrence_tree_log_impl<true>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, tree_meta,
        gdn_log_visit, out, z_gate, norm_w, out_q8, rms_eps,
        tree_nodes, max_branches, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_commit_tree_all_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_commit_tree_all_impl<false>(
        ssm_ptrs, ssm_base_all, gdn_log_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
        n_lin, max_rows, from_base, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_commit_tree_all_fp16state_f32(
    const uint64_t* ssm_ptrs,
    float* ssm_base_all,
    const float* gdn_log_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_rows,
    int32_t from_base,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    return gdn_commit_tree_all_impl<true>(
        ssm_ptrs, ssm_base_all, gdn_log_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
        n_lin, max_rows, from_base, num_k_heads, num_v_heads, head_dim, stream);
}

int32_t barbatos_qwen4_gdn_conv_commit_tree_all_f32(
    const uint64_t* conv_ptrs,
    const float* conv_snaps_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t n_lin,
    int32_t max_nodes,
    int32_t conv_elems,
    void* stream
) {
    if (n_lin <= 0 || max_nodes <= 0 || max_nodes > BARBATOS_QWEN4_TREE_MAX_NODES || conv_elems <= 0
        || (keep_len_dev == nullptr && (keep_len_host <= 0 || keep_len_host > BARBATOS_QWEN4_TREE_MAX_DEPTH))
        || !conv_ptrs || !conv_snaps_all || !accepted_nodes_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(((int64_t)conv_elems + 255) / 256), (unsigned)n_lin);
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv_commit_tree_all_kernel, grid, dim3(256), 0, stream,
        conv_ptrs, conv_snaps_all, accepted_nodes_dev, keep_len_dev, keep_len_host,
        n_lin, max_nodes, conv_elems);
}

}  // extern "C"
