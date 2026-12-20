// barbatos/cuda/src/qwen4_qsa.cu
// Qwen4-35B-A3B Qwen Sparse Attention (QSA) kernels:
//   - 16 Q-heads, 2 KV-heads (GQA 8:1), head_dim = 256, n_rot = 64 (NEOX partial RoPE), theta = 1e7
//   - Per-head contiguous [q (256) | gate (256)] from q_proj, sigmoid output gate
//   - Sparse Indexer: 4 Q-heads, 1 KV-head, d=128, compress_ratio=4, budget=2048
//     Pools 4 RAW keys by mean -> RMSNorm (+1 folded) -> NEOX RoPE at block's first cell b*4

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"
#include "barbatos_ptx_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// 0 = batch-adaptive auto (B=1 -> 64, B=2..6 -> 32, B=7..16 -> 16, B>=17 -> 8);
// explicit overrides: 4, 8, 16, 32, 64.
// Benchmarked on RTX PRO 6000 Blackwell (sm_120): split_k=8 beats split_k=4 by 6-20% at B=96, 128
// for both FP8 and NVFP4 KV while keeping part_o compact (128 KiB/row inside 1.5 MiB scratch).
static std::atomic<int32_t> g_qsa_split_k{0};

// -1 = read BARBATOS_QWEN4_QSA_RADIX_DECODE env (default enabled = 1);
//  0 = legacy 3-pass 64-bin kernels; 1 = 1-pass split-B FP16-radix kernels.
static std::atomic<int32_t> g_qsa_radix_decode{-1};

// -1 = read BARBATOS_QWEN4_QSA_BATCH_SHARED_KV env (default enabled = 1);
//  0 = legacy B*K independent Stage-1 rows; 1 = shared-KV BatchSpec Stage-1 (1x KV load per slot).
static std::atomic<int32_t> g_qsa_batch_shared_kv{-1};

// -1 = read BARBATOS_QWEN4_QSA_SPARSE_2ROW env (default enabled = 1);
//  0 = legacy 1-row sparse merge; 1 = 2-row packed GQA-8 sparse merge (16 full M-rows/CTA).
static std::atomic<int32_t> g_qsa_prefill_sparse_2row{-1};

static inline bool qsa_prefill_sparse_2row_enabled() {
    const int32_t ov = g_qsa_prefill_sparse_2row.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_enabled = []() -> bool {
        const char* v = std::getenv("BARBATOS_QWEN4_QSA_SPARSE_2ROW");
        if (!v || !*v) return true;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
            return false;
        }
        return true;
    }();
    return env_enabled;
}

static inline bool qsa_batch_shared_kv_enabled() {
    const int32_t ov = g_qsa_batch_shared_kv.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_enabled = []() -> bool {
        const char* v = std::getenv("BARBATOS_QWEN4_QSA_BATCH_SHARED_KV");
        if (!v || !*v) return true;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
            return false;
        }
        return true;
    }();
    return env_enabled;
}

static inline bool qsa_radix_decode_enabled() {
    const int32_t ov = g_qsa_radix_decode.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_enabled = []() -> bool {
        const char* v = std::getenv("BARBATOS_QWEN4_QSA_RADIX_DECODE");
        if (!v || !*v) return true;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
            return false;
        }
        return true;
    }();
    return env_enabled;
}

static inline int32_t resolve_qsa_split_k(int32_t batch_rows) {
    const int32_t cfg = g_qsa_split_k.load(std::memory_order_relaxed);
    if (cfg > 0) return cfg;
    if (batch_rows <= 1) return 64;
    if (batch_rows <= 6) return 32;
    if (batch_rows <= 16) return 16;
    return 8;
}

struct __align__(16) QsaSmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float sigmoid_qsa(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum_qsa(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max_qsa(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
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

__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t raw2) {
    return barbatos_ptx::fp8x2_e4m3_to_half2(raw2);
}

// ---------------------------------------------------------------------------
// 4-bit asymmetric KV storage (KvQuant::Nvfp4): unsigned 4-bit codes (0..15)
// packed 2-per-byte (low nibble = even dim) with per-16-dim packed FP8 e4m3
// [min_fp8 (lo byte), scale_fp8 (hi byte)] metadata (2 bytes per 16-dim block).
// Dequantization: val = min_fp8 + code * scale_fp8.
//
// Compared to symmetric FP4 e2m1 (144 B/tok/head), asymmetric uint4 + FP8
// [min, scale] (160 B/tok/head vs 256 B FP8 = 1.60x smaller) cuts real Qwen4
// K/V and QSA attention quantization MSE by ~2x (eliminating channel-bias
// waste and e2m1's coarse 4->6 gap) AND decodes both min and scale in a single
// hardware PTX `cvt.rn.f16x2.e4m3x2` + branchless FMA (no scalar switch LUT).
// Layout:
//   data   [pos, n_head_kv, head_dim/2]        (128 B/tok/head at D=256)
//   scales [pos, n_head_kv, (head_dim/16) * 2] ( 32 B/tok/head at D=256)
// ---------------------------------------------------------------------------

// Store one element of a (pos, hk) row held by thread `d` (d = 0..255) into
// the asymmetric 4-bit KV buffers. All 16 threads in each 16-dim block shuffle
// to compute (min, max); the block leader (d % 16 == 0) stores the aligned
// uint16_t [min_fp8, scale_fp8] metadata; every 8th thread stores a coalesced
// uint32_t of 8 packed nibbles.
__device__ __forceinline__ void nvfp4_store_elem(
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    float val,
    int32_t pos,
    int32_t hk,
    int32_t n_head_kv,
    int32_t d
) {
    float mn = val;
    float mx = val;
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));

    uint8_t mn_b = f32_to_fp8_e4m3(mn);
    const float mn_q = fp8_e4m3_to_f32(mn_b);
    const float span = fmaxf(mx - mn_q, 0.0f);
    uint8_t scl_b = f32_to_fp8_e4m3(span * (1.0f / 15.0f));
    const float scl_q = fp8_e4m3_to_f32(scl_b);
    if (scl_q <= 0.0f) {
        mn_b = f32_to_fp8_e4m3(0.5f * (mn + mx));
        scl_b = 0u;
    }

    const size_t row = (size_t)pos * n_head_kv + hk;
    if ((d & 15) == 0) {
        const uint16_t meta = (uint16_t)mn_b | ((uint16_t)scl_b << 8);
        *reinterpret_cast<uint16_t*>(scales + row * 32 + ((d >> 4) << 1)) = meta;
    }

    uint32_t code = 0u;
    if (scl_q > 0.0f) {
        const float qf = fminf(fmaxf((val - mn_q) / scl_q, 0.0f), 15.0f);
        code = (uint32_t)__float2int_rn(qf) & 0xfu;
    }
    const uint32_t c1 = __shfl_xor_sync(0xffffffffu, code, 1);
    const uint32_t b0 = code | (c1 << 4);
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t w0 = b0 | (b1 << 8);
    const uint32_t w1 = __shfl_xor_sync(0xffffffffu, w0, 4);
    if ((d & 7) == 0) {
        *reinterpret_cast<uint32_t*>(packed + row * 128 + (d >> 1)) = w0 | (w1 << 16);
    }
}

// Load 4 consecutive dims (ld_c, multiple of 4, never crosses a 16-block)
// of BOTH K and V for one (pos, hk) row from the asymmetric 4-bit KV buffers.
// Issues all 4 read-only __ldg loads upfront to overlap DRAM/L2 latency and
// decodes each block's [min_fp8, scale_fp8] via one hardware PTX fp8x2 convert.
__device__ __forceinline__ void nvfp4_load4_kv(
    const uint8_t* __restrict__ k_packed,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const uint8_t* __restrict__ v_scales,
    int32_t pos,
    int32_t hk,
    int32_t n_head_kv,
    int32_t ld_c,
    float4* __restrict__ k_out,
    float4* __restrict__ v_out
) {
    const size_t row = (size_t)pos * n_head_kv + hk;
    const size_t p_off = row * 128 + (ld_c >> 1);
    const size_t m_off = row * 32 + ((ld_c >> 4) << 1);
    const uint16_t kp = __ldg(reinterpret_cast<const uint16_t*>(k_packed + p_off));
    const uint16_t km = __ldg(reinterpret_cast<const uint16_t*>(k_scales + m_off));
    const uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_packed + p_off));
    const uint16_t vm = __ldg(reinterpret_cast<const uint16_t*>(v_scales + m_off));

    const float2 kms = __half22float2(fp8x2_e4m3_to_half2(km));
    const float2 vms = __half22float2(fp8x2_e4m3_to_half2(vm));

    *k_out = make_float4(
        fmaf((float)(kp & 0xfu), kms.y, kms.x),
        fmaf((float)((kp >> 4) & 0xfu), kms.y, kms.x),
        fmaf((float)((kp >> 8) & 0xfu), kms.y, kms.x),
        fmaf((float)(kp >> 12), kms.y, kms.x));
    *v_out = make_float4(
        fmaf((float)(vp & 0xfu), vms.y, vms.x),
        fmaf((float)((vp >> 4) & 0xfu), vms.y, vms.x),
        fmaf((float)((vp >> 8) & 0xfu), vms.y, vms.x),
        fmaf((float)(vp >> 12), vms.y, vms.x));
}

// Warp-cooperative variant of nvfp4_load4_kv when consecutive lanes (lane & ~3) + 0..3
// access the 4 consecutive float4 chunks inside the same 16-elem scale block:
// 1 lane loads & converts the E4M3 [min, scale] pair and broadcasts via __shfl_sync (4x fewer scale loads/converts!).
__device__ __forceinline__ void nvfp4_load4_kv_warp(
    const uint8_t* __restrict__ k_packed,
    const uint8_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_packed,
    const uint8_t* __restrict__ v_scales,
    int32_t pos,
    int32_t hk,
    int32_t n_head_kv,
    int32_t ld_c,
    float4* __restrict__ k_out,
    float4* __restrict__ v_out
) {
    const size_t row = (size_t)pos * n_head_kv + hk;
    const size_t p_off = row * 128 + (ld_c >> 1);
    const uint16_t kp = __ldg(reinterpret_cast<const uint16_t*>(k_packed + p_off));
    const uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_packed + p_off));

    const int lane = threadIdx.x & 31;
    const int leader = lane & ~3;
    float km_min = 0.0f, km_scl = 0.0f, vm_min = 0.0f, vm_scl = 0.0f;
    if ((lane & 3) == 0) {
        const size_t m_off = row * 32 + ((ld_c >> 4) << 1);
        const uint16_t km = __ldg(reinterpret_cast<const uint16_t*>(k_scales + m_off));
        const uint16_t vm = __ldg(reinterpret_cast<const uint16_t*>(v_scales + m_off));
        const float2 kms = __half22float2(fp8x2_e4m3_to_half2(km));
        const float2 vms = __half22float2(fp8x2_e4m3_to_half2(vm));
        km_min = kms.x; km_scl = kms.y;
        vm_min = vms.x; vm_scl = vms.y;
    }
    km_min = __shfl_sync(0xffffffffu, km_min, leader);
    km_scl = __shfl_sync(0xffffffffu, km_scl, leader);
    vm_min = __shfl_sync(0xffffffffu, vm_min, leader);
    vm_scl = __shfl_sync(0xffffffffu, vm_scl, leader);

    *k_out = make_float4(
        fmaf((float)(kp & 0xfu), km_scl, km_min),
        fmaf((float)((kp >> 4) & 0xfu), km_scl, km_min),
        fmaf((float)((kp >> 8) & 0xfu), km_scl, km_min),
        fmaf((float)(kp >> 12), km_scl, km_min));
    *v_out = make_float4(
        fmaf((float)(vp & 0xfu), vm_scl, vm_min),
        fmaf((float)((vp >> 4) & 0xfu), vm_scl, vm_min),
        fmaf((float)((vp >> 8) & 0xfu), vm_scl, vm_min),
        fmaf((float)(vp >> 12), vm_scl, vm_min));
}

// Exact IEEE-754 double pow(10000000.0, -(2*i)/64.0) lookup table for Qwen4 RoPE (n_rot=64, theta=1e7).
// Eliminates 1/64-throughput FP64 pow() + 32B stack frame across all QSA prefill/decode/batch prep kernels!
__device__ __constant__ double kQwen4InvFreq64_1e7[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01, 3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02, 4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02, 6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03, 8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04, 1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05, 1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06, 2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07, 2.73841963426436139e-07, 1.65481709994318135e-07,
};

__device__ __forceinline__ void qsa_rope_sincos(
    int32_t pos, int i, int32_t n_rot, float rope_theta, float& sv, float& cv
) {
    const double inv_freq = (n_rot == 64 && rope_theta == 10000000.0f && i >= 0 && i < 32)
        ? kQwen4InvFreq64_1e7[i]
        : pow((double)rope_theta, -(double)(2 * i) / (double)n_rot);
    double ang = (double)pos * inv_freq;
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    sincosf((float)ang, &sv, &cv);
}

struct QsaBatchSlot {
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t idx_k_raw_cache;
    uint64_t idx_k_blk_cache;
    int32_t max_ctx;
    int32_t _pad;
    uint64_t k_scl;  // NVFP4 block scales (0 for FP8 slots)
    uint64_t v_scl;
};

// Prepare Q + Gate (split [q(256) | gate(256)] per head), RMSNorm Q, apply NEOX partial RoPE (n_rot=64).
// Grid: (rows * n_head), Block: 256
__global__ void __launch_bounds__(256) qwen4_qsa_q_prep_kernel(
    const float* __restrict__ q_proj,  // [rows, n_head * 2 * head_dim]
    const float* __restrict__ q_norm,  // [head_dim] (+1 folded)
    float* __restrict__ q_out,         // [rows, n_head * head_dim]
    float* __restrict__ gate_out,      // [rows, n_head * head_dim]
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int rh = blockIdx.x;
    const int r = rh / n_head;
    const int h = rh % n_head;
    const int d = threadIdx.x;  // 0..255
    const size_t src_base = ((size_t)r * n_head + h) * (2 * head_dim);
    const size_t dst_base = ((size_t)r * n_head + h) * head_dim;

    barbatos_pdl_wait();
    const float qv = q_proj[src_base + d];
    gate_out[dst_base + d] = q_proj[src_base + head_dim + d];

    __shared__ float s_q[256];
    __shared__ float s_red[8];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_qsa(qv * qv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_qsa(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    s_q[d] = qv * s_red[0] * q_norm[d];
    __syncthreads();

    // NEOX partial RoPE on [0..n_rot): pair (i, i + n_rot/2)
    float out_v = s_q[d];
    const int half = n_rot >> 1;
    if (d < n_rot) {
        const int i = (d < half) ? d : (d - half);
        float sv, cv;
        qsa_rope_sincos(pos_base + r, i, n_rot, rope_theta, sv, cv);
        const float x0 = s_q[i];
        const float x1 = s_q[i + half];
        out_v = (d < half) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    q_out[dst_base + d] = out_v;
    barbatos_pdl_launch_dependents();
}

// Prepare K & V and commit to contiguous KV buffer `k_cache/v_cache[max_ctx, n_head_kv, head_dim]`.
// NVFP4=false: FP8 E4M3 storage (production). NVFP4=true: packed e2m1 data in
// k_cache/v_cache (dim axis halved) plus block scales in k_scl/v_scl.
// Grid: (rows * n_head_kv), Block: 256
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_kv_commit_kernel(
    const float* __restrict__ k_proj,  // [rows, n_head_kv * head_dim]
    const float* __restrict__ v_proj,  // [rows, n_head_kv * head_dim]
    const float* __restrict__ k_norm,  // [head_dim] (+1 folded)
    uint8_t* __restrict__ k_cache,     // FP8: [max_ctx, n_head_kv * head_dim]; NVFP4: packed
    uint8_t* __restrict__ v_cache,     // FP8: [max_ctx, n_head_kv * head_dim]; NVFP4: packed
    uint8_t* __restrict__ k_scl,       // NVFP4 only: [max_ctx, n_head_kv * 16] FP8 scales
    uint8_t* __restrict__ v_scl,       // NVFP4 only
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    const QsaBatchSlot* __restrict__ slot_dev = nullptr
) {
    if (slot_dev != nullptr) {
        k_cache = reinterpret_cast<uint8_t*>(slot_dev->k_cache);
        v_cache = reinterpret_cast<uint8_t*>(slot_dev->v_cache);
        k_scl = reinterpret_cast<uint8_t*>(slot_dev->k_scl);
        v_scl = reinterpret_cast<uint8_t*>(slot_dev->v_scl);
        max_ctx = slot_dev->max_ctx;
    }
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int rh = blockIdx.x;
    const int r = rh / n_head_kv;
    const int hk = rh % n_head_kv;
    const int d = threadIdx.x;  // 0..255
    const int pos = pos_base + r;
    if (pos < 0 || pos >= max_ctx) return;

    const size_t src_base = ((size_t)r * n_head_kv + hk) * head_dim;
    const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;

    barbatos_pdl_wait();
    const float kv = k_proj[src_base + d];
    if (NVFP4) {
        nvfp4_store_elem(v_cache, v_scl, v_proj[src_base + d], pos, hk, n_head_kv, d);
    } else {
        v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj[src_base + d]);
    }

    __shared__ float s_k[256];
    __shared__ float s_red[8];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_qsa(kv * kv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_qsa(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    s_k[d] = kv * s_red[0] * k_norm[d];
    __syncthreads();

    float out_v = s_k[d];
    const int half = n_rot >> 1;
    if (d < n_rot) {
        const int i = (d < half) ? d : (d - half);
        float sv, cv;
        qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
        const float x0 = s_k[i];
        const float x1 = s_k[i + half];
        out_v = (d < half) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    if (NVFP4) {
        nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
    } else {
        k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
    }
    barbatos_pdl_launch_dependents();
}

// QSA Indexer key compression + query prep:
// Stores raw indexer keys in a 32-token ring `idx_k_raw[32, 128]` (safe across 8-token DFlash2
// rollbacks while saving >2.25 GiB/slot vs `[max_ctx, 128]`), and for every completed 4-token
// block `b` computes mean(raw_k[rb..rb+3]) -> RMSNorm(idx_k_norm) -> NEOX RoPE at `4*b` -> `idx_k_blocks[b, 128]`.
static constexpr int QSA_IDX_RAW_RING = 32;
__global__ void __launch_bounds__(128) qwen4_qsa_indexer_prep_kernel(
    const float* __restrict__ idx_q_in,     // [rows, 4 * 128]
    const float* __restrict__ idx_k_in,     // [rows, 128]
    const float* __restrict__ idx_q_norm,   // [128] (+1 folded)
    const float* __restrict__ idx_k_norm,   // [128] (+1 folded)
    float* __restrict__ idx_q_out,          // [rows, 4 * 128]
    float* __restrict__ idx_k_raw_cache,    // [32, 128] ring
    uint8_t* __restrict__ idx_k_blk_cache,  // [max_ctx/4, 128] FP8 E4M3
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t rows,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    const QsaBatchSlot* __restrict__ slot_dev = nullptr
) {
    if (slot_dev != nullptr) {
        idx_k_raw_cache = reinterpret_cast<float*>(slot_dev->idx_k_raw_cache);
        idx_k_blk_cache = reinterpret_cast<uint8_t*>(slot_dev->idx_k_blk_cache);
        max_ctx = slot_dev->max_ctx;
    }
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float s_v[128];
    __shared__ float s_red[4];
    const int half = n_rot >> 1;

    barbatos_pdl_wait();
    // Blocks 0 .. rows*4 - 1: prep idx_q (norm + NEOX RoPE)
    if (blockIdx.x < (unsigned)(rows * 4)) {
        const int r = blockIdx.x / 4;
        const int h = blockIdx.x % 4;
        const size_t base = ((size_t)r * 4 + h) * 128;
        const float qv = idx_q_in[base + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos_base + r, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        idx_q_out[base + d] = out_v;
        barbatos_pdl_launch_dependents();
        return;
    }

    // Last block: append raw keys into 32-token ring and compress any newly completed 4-token blocks
    for (int r = 0; r < rows; ++r) {
        const int pos = pos_base + r;
        if (pos >= 0 && pos < max_ctx) {
            idx_k_raw_cache[(size_t)(pos & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in[(size_t)r * 128 + d];
        }
        __syncthreads();
        if (pos >= 0 && (pos & 3) == 3 && pos < max_ctx) {
            const int b = pos >> 2;
            const int p0 = b << 2;
            const int rb = p0 & (QSA_IDX_RAW_RING - 1);
            const float mean_k = 0.25f * (
                idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 3) * 128 + d]);
            float sq = warp_sum_qsa(mean_k * mean_k);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            __syncthreads();
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            __syncthreads();
        }
    }
    barbatos_pdl_launch_dependents();
}

// Parallel Prefill Indexer Prep Pass 1 (rows > 4):
//   - Blocks [0 .. rows*4 - 1]: prep idx_q (RMSNorm + NEOX RoPE)
//   - Blocks [rows*4 .. rows*4 + max_blocks - 1]: compress ALL completed 4-token blocks in parallel!
//     Reads prior partial-block tokens (p < pos_base) from idx_k_raw_cache BEFORE Pass 2 updates the ring.
__global__ void __launch_bounds__(128) qwen4_qsa_indexer_prep_parallel_kernel(
    const float* __restrict__ idx_q_in,     // [rows, 4 * 128]
    const float* __restrict__ idx_k_in,     // [rows, 128]
    const float* __restrict__ idx_q_norm,   // [128] (+1 folded)
    const float* __restrict__ idx_k_norm,   // [128] (+1 folded)
    float* __restrict__ idx_q_out,          // [rows, 4 * 128]
    const float* __restrict__ idx_k_raw_cache, // [32, 128] ring (read-only in Pass 1!)
    uint8_t* __restrict__ idx_k_blk_cache,  // [max_ctx/4, 128] FP8 E4M3
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t rows,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    const QsaBatchSlot* __restrict__ slot_dev = nullptr
) {
    if (slot_dev != nullptr) {
        idx_k_raw_cache = reinterpret_cast<const float*>(slot_dev->idx_k_raw_cache);
        idx_k_blk_cache = reinterpret_cast<uint8_t*>(slot_dev->idx_k_blk_cache);
        max_ctx = slot_dev->max_ctx;
    }
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float s_v[128];
    __shared__ float s_red[4];
    const int half = n_rot >> 1;

    const unsigned q_ctas = (unsigned)(rows * 4);
    barbatos_pdl_wait();
    if (blockIdx.x < q_ctas) {
        const int r = blockIdx.x / 4;
        const int h = blockIdx.x % 4;
        const size_t base = ((size_t)r * 4 + h) * 128;
        const float qv = idx_q_in[base + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos_base + r, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        idx_q_out[base + d] = out_v;
        barbatos_pdl_launch_dependents();
        return;
    }

    if (pos_base < 0) { barbatos_pdl_launch_dependents(); return; }
    const int32_t last_pos = min(pos_base + rows - 1, max_ctx - 1);
    if (last_pos < 3) { barbatos_pdl_launch_dependents(); return; }
    const int32_t b_start = pos_base >> 2;
    const int32_t b_end = (last_pos - 3) >> 2;
    const int32_t b = b_start + (int32_t)(blockIdx.x - q_ctas);
    if (b > b_end) { barbatos_pdl_launch_dependents(); return; }

    const int32_t p0 = b << 2;
    auto fetch_k = [&](int32_t pj) -> float {
        if (pj >= pos_base) {
            return idx_k_in[(size_t)(pj - pos_base) * 128 + d];
        }
        return idx_k_raw_cache[(size_t)(pj & (QSA_IDX_RAW_RING - 1)) * 128 + d];
    };
    const float mean_k = 0.25f * (fetch_k(p0 + 0) + fetch_k(p0 + 1) + fetch_k(p0 + 2) + fetch_k(p0 + 3));
    float sq = warp_sum_qsa(mean_k * mean_k);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum_qsa(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
    __syncthreads();
    float out_v = s_v[d];
    if (d < n_rot) {
        const int i = (d < half) ? d : (d - half);
        float sv, cv;
        qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
        out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                           : (s_v[i + half] * cv + s_v[i] * sv);
    }
    idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
    barbatos_pdl_launch_dependents();
}

// Parallel Prefill Indexer Prep Pass 2: write the latest min(rows, 32) tokens into the 32-token ring.
__global__ void __launch_bounds__(128) qwen4_qsa_indexer_ring_update_kernel(
    const float* __restrict__ idx_k_in,
    float* __restrict__ idx_k_raw_cache,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t rows,
    int32_t max_ctx,
    const QsaBatchSlot* __restrict__ slot_dev = nullptr
) {
    barbatos_pdl_wait();
    if (slot_dev != nullptr) {
        idx_k_raw_cache = reinterpret_cast<float*>(slot_dev->idx_k_raw_cache);
        max_ctx = slot_dev->max_ctx;
    }
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int32_t r0 = max(0, rows - QSA_IDX_RAW_RING);
    const int32_t r = r0 + (int32_t)blockIdx.x;
    if (r < rows) {
        const int32_t pos = pos_base + r;
        if (pos >= 0 && pos < max_ctx) {
            const int d = threadIdx.x;
            idx_k_raw_cache[(size_t)(pos & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in[(size_t)r * 128 + d];
        }
    }
    barbatos_pdl_launch_dependents();
}

// QSA Sparse / Exact Causal GQA Attention + Sigmoid Output Gate:
//   - For `seq_len <= budget` (2048): exact causal attention over all `[0..pos]`
//   - For `seq_len > budget`: selects top `budget/4` blocks using indexer `sum_h ReLU(q_h . k_b)` + tail!
// Grid: (rows * n_head), Block: 256 (1 thread per head_dim element `d = 0..255`)
__global__ void __launch_bounds__(256) qwen4_qsa_attn_gate_kernel(
    const float* __restrict__ q,            // [rows, n_head * 256]
    const float* __restrict__ gate,         // [rows, n_head * 256]
    const uint8_t* __restrict__ k_cache,    // [max_ctx, n_head_kv * 256] FP8
    const uint8_t* __restrict__ v_cache,    // [max_ctx, n_head_kv * 256] FP8
    const float* __restrict__ idx_q,        // [rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk,  // [max_ctx/4, 128] FP8
    float* __restrict__ out,                // [rows, n_head * 256]
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget
) {
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int rh = blockIdx.x;
    const int r = rh / n_head;
    const int h = rh % n_head;
    const int hk = h / (n_head / n_head_kv);  // GQA 16:2 -> 8 Q heads per KV head
    const int d = threadIdx.x;                // 0..255
    const int pos = pos_base + r;
    const int seq_len = pos + 1;
    const float scale = rsqrtf((float)head_dim);

    const size_t q_base = ((size_t)r * n_head + h) * head_dim;
    if (pos < 0) {
        out[q_base + d] = 0.0f;
        return;
    }
    const float qd = q[q_base + d] * scale;

    __shared__ float s_red[8];
    __shared__ float s_score;
    const int lane = d & 31;
    const int warp = d >> 5;

    // Online FlashAttention softmax over causal keys
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o_run = 0.0f;

    if (seq_len <= budget) {
        // Exact causal attention over all cells 0..pos
        for (int t = 0; t <= pos; ++t) {
            const size_t kv_base = ((size_t)t * n_head_kv + hk) * head_dim;
            const float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
            float dot = warp_sum_qsa(qd * kd);
            if (lane == 0) s_red[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_score = tot;
            }
            __syncthreads();
            const float score = s_score;
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            const float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
            o_run = o_run * alpha + p * vd;
            l_run = l_run * alpha + p;
            m_run = m_new;
            __syncthreads();
        }
    } else {
        // Sparse QSA: always include the recent `budget / 2` local tokens + top-`keep_blocks` indexer blocks!
        // All 256 threads participate unconditionally in every __syncthreads() and warp shuffle (zero UB/deadlock).
        const int local_start = ((pos + 1 - (budget / 2)) & ~3);
        const int n_blocks = local_start >> 2;
        const int keep_blocks = (budget / 2) >> 2;
        __shared__ float s_idx_q[4][128];
        __shared__ int s_hist[64];
        if (d < 128) {
            for (int ih = 0; ih < 4; ++ih) {
                s_idx_q[ih][d] = idx_q[((size_t)r * 4 + ih) * 128 + d];
            }
        }
        if (d < 64) s_hist[d] = 0;
        __syncthreads();

        // Pass A: exact min/max block score across all n_blocks (uniform barriers across all 256 threads!)
        float min_sc = INFINITY;
        float max_sc = -INFINITY;
        for (int b = 0; b < n_blocks; ++b) {
            const float kb = (d < 128) ? fp8_e4m3_to_f32(idx_k_blk[(size_t)b * 128 + d]) : 0.0f;
            float sc_block = 0.0f;
            for (int ih = 0; ih < 4; ++ih) {
                const float prod = (d < 128) ? (s_idx_q[ih][d] * kb) : 0.0f;
                float dot = warp_sum_qsa(prod);
                if (lane == 0) s_red[warp] = dot;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_red[lane] : 0.0f;
                    tot = warp_sum_qsa(tot);
                    if (lane == 0) s_score = fmaxf(tot, 0.0f);
                }
                __syncthreads();
                sc_block += s_score;
            }
            if (d == 0) {
                min_sc = fminf(min_sc, sc_block);
                max_sc = fmaxf(max_sc, sc_block);
            }
        }
        if (d == 0) {
            s_red[0] = (n_blocks > 0) ? min_sc : 0.0f;
            s_red[1] = (n_blocks > 0) ? max_sc : 0.0f;
        }
        __syncthreads();
        const float b_min = s_red[0];
        const float b_max = s_red[1];
        const float inv_span = (b_max > b_min + 1e-6f) ? (63.0f / (b_max - b_min)) : 0.0f;

        // Pass B: 64-bin exact quantile histogram to locate true Top-`keep_blocks` threshold
        for (int b = 0; b < n_blocks; ++b) {
            const float kb = (d < 128) ? fp8_e4m3_to_f32(idx_k_blk[(size_t)b * 128 + d]) : 0.0f;
            float sc_block = 0.0f;
            for (int ih = 0; ih < 4; ++ih) {
                const float prod = (d < 128) ? (s_idx_q[ih][d] * kb) : 0.0f;
                float dot = warp_sum_qsa(prod);
                if (lane == 0) s_red[warp] = dot;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_red[lane] : 0.0f;
                    tot = warp_sum_qsa(tot);
                    if (lane == 0) s_score = fmaxf(tot, 0.0f);
                }
                __syncthreads();
                sc_block += s_score;
            }
            if (d == 0) {
                int bin = (int)((sc_block - b_min) * inv_span);
                bin = max(0, min(63, bin));
                s_hist[bin] += 1;
            }
        }
        __syncthreads();
        __shared__ int s_cut_bin;
        __shared__ int s_tie_budget;
        if (d == 0) {
            int acc = 0;
            int cut_bin = 0;
            for (int bin = 63; bin >= 0; --bin) {
                if (acc + s_hist[bin] >= keep_blocks) {
                    cut_bin = bin;
                    break;
                }
                acc += s_hist[bin];
            }
            s_cut_bin = cut_bin;
            s_tie_budget = max(0, keep_blocks - acc);
        }
        __syncthreads();
        const int cut_bin = s_cut_bin;
        const int tie_budget = s_tie_budget;

        int kept = 0;
        int ties_taken = 0;
        for (int b = 0; b < n_blocks && kept < keep_blocks; ++b) {
            const float kb = (d < 128) ? fp8_e4m3_to_f32(idx_k_blk[(size_t)b * 128 + d]) : 0.0f;
            float sc_block = 0.0f;
            for (int ih = 0; ih < 4; ++ih) {
                const float prod = (d < 128) ? (s_idx_q[ih][d] * kb) : 0.0f;
                float dot = warp_sum_qsa(prod);
                if (lane == 0) s_red[warp] = dot;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < 4) ? s_red[lane] : 0.0f;
                    tot = warp_sum_qsa(tot);
                    if (lane == 0) s_score = fmaxf(tot, 0.0f);
                }
                __syncthreads();
                sc_block += s_score;
            }
            int bin = (int)((sc_block - b_min) * inv_span);
            bin = max(0, min(63, bin));
            bool take = false;
            if (bin > cut_bin) {
                take = true;
            } else if (bin == cut_bin && ties_taken < tie_budget) {
                take = true;
                ++ties_taken;
            }
            if (take) {
                ++kept;
                for (int u = 0; u < 4; ++u) {
                    const int t = (b << 2) + u;
                    const size_t kv_base = ((size_t)t * n_head_kv + hk) * head_dim;
                    const float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
                    float dot = warp_sum_qsa(qd * kd);
                    if (lane == 0) s_red[warp] = dot;
                    __syncthreads();
                    if (warp == 0) {
                        float tot = (lane < 8) ? s_red[lane] : 0.0f;
                        tot = warp_sum_qsa(tot);
                        if (lane == 0) s_score = tot;
                    }
                    __syncthreads();
                    const float score = s_score;
                    const float m_new = fmaxf(m_run, score);
                    const float alpha = __expf(m_run - m_new);
                    const float p = __expf(score - m_new);
                    const float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
                    o_run = o_run * alpha + p * vd;
                    l_run = l_run * alpha + p;
                    m_run = m_new;
                    __syncthreads();
                }
            }
        }
        // Always attend to the recent local tail [local_start .. pos]
        for (int t = local_start; t <= pos; ++t) {
            const size_t kv_base = ((size_t)t * n_head_kv + hk) * head_dim;
            const float kd = fp8_e4m3_to_f32(k_cache[kv_base + d]);
            float dot = warp_sum_qsa(qd * kd);
            if (lane == 0) s_red[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_score = tot;
            }
            __syncthreads();
            const float score = s_score;
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
            const float vd = fp8_e4m3_to_f32(v_cache[kv_base + d]);
            o_run = o_run * alpha + p * vd;
            l_run = l_run * alpha + p;
            m_run = m_new;
            __syncthreads();
        }
    }

    const float attn_v = (l_run > 0.0f) ? (o_run / l_run) : 0.0f;
    out[q_base + d] = attn_v * sigmoid_qsa(gate[q_base + d]);
}

// High-speed Warp-Cooperative GQA-8 Shared-KV FlashAttention + Zero-Redundancy Sparse Block Indexer
// for Qwen4 geometry (head_dim == 256, n_head / n_head_kv == 8).
// Grid: (rows * n_head_kv), Block: 256 threads = 8 warps = ALL 8 GQA Q-heads sharing 1 KV head in ONE CTA!
//   - 8x less K/V HBM traffic (1 coalesced load shared across all 8 Q-heads via 8 KiB SMEM TK=4 tile)
//   - ZERO __syncthreads() per dot product (pure 5-instruction warp_sum_qsa shuffle)
//   - 8x parallel warp block scoring in sparse QSA (no redundant 16-head recomputation, no per-block barriers!)
__global__ void __launch_bounds__(256) qwen4_qsa_attn_gate_gqa8_kernel(
    const float* __restrict__ q,            // [rows, n_head * 256]
    const float* __restrict__ gate,         // [rows, n_head * 256]
    const uint8_t* __restrict__ k_cache,    // [max_ctx, n_head_kv * 256] FP8
    const uint8_t* __restrict__ v_cache,    // [max_ctx, n_head_kv * 256] FP8
    const float* __restrict__ idx_q,        // [rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk,  // [max_ctx/4, 128] FP8
    float* __restrict__ out,                // [rows, n_head * 256]
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int r = blockIdx.x / n_head_kv;
    const int hk = blockIdx.x % n_head_kv;
    const int tid = threadIdx.x;    // 0..255
    const int warp = tid >> 5;      // 0..7 -> Q-head offset within GQA group
    const int lane = tid & 31;      // 0..31 -> owns 8 dims: lane + i*32
    const int h = hk * 8 + warp;
    const int pos = pos_base + r;
    const int seq_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    const size_t q_base = ((size_t)r * n_head + h) * 256;
    float qd[8];
    float od[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qd[i] = q[q_base + lane + i * 32] * scale;
        od[i] = 0.0f;
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;

    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    auto attend_tile = [&](int n_t) {
        for (int u = 0; u < n_t; ++u) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(qd[i], s_k[u][lane + i * 32], dot);
            }
            const float score = warp_sum_qsa(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                od[i] = fmaf(p, s_v[u][lane + i * 32], od[i] * alpha);
            }
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
    };

    if (seq_len <= budget) {
        // Exact causal attention in TK=4 coalesced shared-KV tiles (zero barriers inside dot/softmax!)
        for (int t0 = 0; t0 <= pos; t0 += 4) {
            const int n_t = min(4, pos - t0 + 1);
            for (int u = 0; u < n_t; ++u) {
                const size_t kv_base = ((size_t)(t0 + u) * n_head_kv + hk) * 256;
                s_k[u][tid] = fp8_e4m3_to_f32(k_cache[kv_base + tid]);
                s_v[u][tid] = fp8_e4m3_to_f32(v_cache[kv_base + tid]);
            }
            __syncthreads();
            attend_tile(n_t);
            __syncthreads();
        }
    } else {
        // Sparse QSA: all 8 warps score 8 indexer blocks in parallel with pure warp shuffles!
        const int local_start = ((pos + 1 - (budget / 2)) & ~3);
        const int n_blocks = local_start >> 2;
        const int keep_blocks = min((budget / 2) >> 2, 512);

        __shared__ float s_idx_q[4][128];
        __shared__ float s_wmin[8];
        __shared__ float s_wmax[8];
        __shared__ int s_hist[64];
        __shared__ int s_sel[512];
        __shared__ float s_bscores[2048]; // 8 KiB SMEM cache: eliminates 3x redundant indexer scoring for ctx <= 9K!
        __shared__ int s_sel_cnt;
        __shared__ int s_tie_cnt;
        __shared__ int s_cut_bin;
        __shared__ int s_tie_budget;
        __shared__ float s_bmin;
        __shared__ float s_inv_span;

        if (tid < 128) {
            for (int ih = 0; ih < 4; ++ih) {
                s_idx_q[ih][tid] = idx_q[((size_t)r * 4 + ih) * 128 + tid];
            }
        }
        if (tid < 64) s_hist[tid] = 0;
        if (tid == 0) { s_sel_cnt = 0; s_tie_cnt = 0; }
        __syncthreads();

        auto score_block = [&](int b) -> float {
            const uint8_t* bk = idx_k_blk + (size_t)b * 128;
            const float k0 = fp8_e4m3_to_f32(__ldg(&bk[lane]));
            const float k1 = fp8_e4m3_to_f32(__ldg(&bk[lane + 32]));
            const float k2 = fp8_e4m3_to_f32(__ldg(&bk[lane + 64]));
            const float k3 = fp8_e4m3_to_f32(__ldg(&bk[lane + 96]));
            float sc = 0.0f;
#pragma unroll
            for (int ih = 0; ih < 4; ++ih) {
                float d0 = s_idx_q[ih][lane] * k0
                         + s_idx_q[ih][lane + 32] * k1
                         + s_idx_q[ih][lane + 64] * k2
                         + s_idx_q[ih][lane + 96] * k3;
                sc += fmaxf(warp_sum_qsa(d0), 0.0f);
            }
            return sc;
        };

        // Pass A: min/max block score (8 warps parallel) + cache all scores in s_bscores when n_blocks <= 2048!
        const bool cached = (n_blocks <= 2048);
        float wmin = INFINITY;
        float wmax = -INFINITY;
        for (int b = warp; b < n_blocks; b += 8) {
            const float sc = score_block(b);
            if (lane == 0) {
                if (cached) s_bscores[b] = sc;
                wmin = fminf(wmin, sc);
                wmax = fmaxf(wmax, sc);
            }
        }
        if (lane == 0) {
            s_wmin[warp] = wmin;
            s_wmax[warp] = wmax;
        }
        __syncthreads();
        if (tid == 0) {
            float mn = INFINITY, mx = -INFINITY;
            for (int w = 0; w < 8; ++w) {
                mn = fminf(mn, s_wmin[w]);
                mx = fmaxf(mx, s_wmax[w]);
            }
            s_bmin = (n_blocks > 0) ? mn : 0.0f;
            s_inv_span = (n_blocks > 0 && mx > mn + 1e-6f) ? (63.0f / (mx - mn)) : 0.0f;
        }
        __syncthreads();
        const float b_min = s_bmin;
        const float inv_span = s_inv_span;

        // Pass B: 64-bin quantile histogram (reads cached s_bscores across 256 threads in 1 pass when cached!)
        if (cached) {
            for (int b = tid; b < n_blocks; b += 256) {
                int bin = (int)((s_bscores[b] - b_min) * inv_span);
                bin = max(0, min(63, bin));
                atomicAdd(&s_hist[bin], 1);
            }
        } else {
            for (int b = warp; b < n_blocks; b += 8) {
                const float sc = score_block(b);
                if (lane == 0) {
                    int bin = (int)((sc - b_min) * inv_span);
                    bin = max(0, min(63, bin));
                    atomicAdd(&s_hist[bin], 1);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int cut_bin = 0;
            for (int bin = 63; bin >= 0; --bin) {
                if (acc + s_hist[bin] >= keep_blocks) {
                    cut_bin = bin;
                    break;
                }
                acc += s_hist[bin];
            }
            s_cut_bin = cut_bin;
            s_tie_budget = max(0, keep_blocks - acc);
        }
        __syncthreads();
        const int cut_bin = s_cut_bin;
        const int tie_budget = s_tie_budget;

        // Pass C: needle-preserving 2-tier selection (all bin > cut_bin guaranteed; cut_bin capped at tie_budget!)
        if (cached) {
            for (int b = tid; b < n_blocks; b += 256) {
                int bin = (int)((s_bscores[b] - b_min) * inv_span);
                bin = max(0, min(63, bin));
                if (bin > cut_bin) {
                    const int idx = atomicAdd(&s_sel_cnt, 1);
                    if (idx < keep_blocks) {
                        s_sel[idx] = b;
                    }
                } else if (bin == cut_bin && tie_budget > 0) {
                    const int ti = atomicAdd(&s_tie_cnt, 1);
                    if (ti < tie_budget) {
                        const int idx = atomicAdd(&s_sel_cnt, 1);
                        if (idx < keep_blocks) {
                            s_sel[idx] = b;
                        }
                    }
                }
            }
        } else {
            for (int b = warp; b < n_blocks; b += 8) {
                const float sc = score_block(b);
                if (lane == 0) {
                    int bin = (int)((sc - b_min) * inv_span);
                    bin = max(0, min(63, bin));
                    if (bin > cut_bin) {
                        const int idx = atomicAdd(&s_sel_cnt, 1);
                        if (idx < keep_blocks) {
                            s_sel[idx] = b;
                        }
                    } else if (bin == cut_bin && tie_budget > 0) {
                        const int ti = atomicAdd(&s_tie_cnt, 1);
                        if (ti < tie_budget) {
                            const int idx = atomicAdd(&s_sel_cnt, 1);
                            if (idx < keep_blocks) {
                                s_sel[idx] = b;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        const int n_sel = min(s_sel_cnt, keep_blocks);

        // Attend to all selected 4-token blocks (each block = exact TK=4 coalesced tile!)
        for (int si = 0; si < n_sel; ++si) {
            const int t0 = s_sel[si] << 2;
            for (int u = 0; u < 4; ++u) {
                const size_t kv_base = ((size_t)(t0 + u) * n_head_kv + hk) * 256;
                s_k[u][tid] = fp8_e4m3_to_f32(k_cache[kv_base + tid]);
                s_v[u][tid] = fp8_e4m3_to_f32(v_cache[kv_base + tid]);
            }
            __syncthreads();
            attend_tile(4);
            __syncthreads();
        }

        // Attend to the recent local tail [local_start .. pos] in TK=4 coalesced tiles
        for (int t0 = local_start; t0 <= pos; t0 += 4) {
            const int n_t = min(4, pos - t0 + 1);
            for (int u = 0; u < n_t; ++u) {
                const size_t kv_base = ((size_t)(t0 + u) * n_head_kv + hk) * 256;
                s_k[u][tid] = fp8_e4m3_to_f32(k_cache[kv_base + tid]);
                s_v[u][tid] = fp8_e4m3_to_f32(v_cache[kv_base + tid]);
            }
            __syncthreads();
            attend_tile(n_t);
            __syncthreads();
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        out[q_base + d] = (od[i] * inv_l) * sigmoid_qsa(gate[q_base + d]);
    }
}

// ============================================================================
// Blackwell FlashDecoding Split-KV GQA-8 + 1-Pass Split-B FP16-Radix QSA Indexer
// Supports SPLIT_K up to 64 inside the existing 1.5 MiB/row scratch buffer!
// Scratch layout (caller provides >= 1.5 MiB per row device buffer):
//   [0 .. 1024 KiB)       : float    part_o[64 * 16 * 256]
//   [1024 .. 1028 KiB)    : float    part_m[64 * 16]
//   [1028 .. 1032 KiB)    : float    part_l[64 * 16]
//   [1032 .. 1034 KiB)    : int32_t  sel_blocks[512]
//   [1034 .. 1034.25 KiB) : int32_t  sel_cnt[1] (padded to 256B)
//   [1034.25 .. 1035.25)  : int32_t  g_hist[256] (radix coarse histogram)
//   [1035.25 .. 1291.25)  : uint16_t idx_scores_u16[131072] (FP16, up to 524K ctx!)
// Legacy FP32 fallback (BARBATOS_QWEN4_QSA_RADIX_DECODE=0) aliases [0 .. 512 KiB)
// strictly during Stage 0a/0b (disjoint in time from Stage 1's part_o writes).
// ============================================================================
static constexpr int QSA_MAX_SPLIT_K = 64;
static constexpr int QSA_MAX_IDX_BLOCKS = 131072; // 524,288 tokens (512K ctx)
static constexpr size_t QSA_ROW_SCRATCH  = 1536u * 1024u; // 1.5 MiB per row (unchanged!)
static constexpr size_t QSA_OFF_PART_M   = (size_t)QSA_MAX_SPLIT_K * 16 * 256 * sizeof(float); // 1,048,576 (1024 KiB)
static constexpr size_t QSA_OFF_PART_L   = QSA_OFF_PART_M + (size_t)QSA_MAX_SPLIT_K * 16 * sizeof(float);
static constexpr size_t QSA_OFF_SEL_BLK  = QSA_OFF_PART_L + (size_t)QSA_MAX_SPLIT_K * 16 * sizeof(float);
static constexpr size_t QSA_OFF_SEL_CNT  = QSA_OFF_SEL_BLK + 512 * sizeof(int32_t);
static constexpr size_t QSA_OFF_G_HIST   = (QSA_OFF_SEL_CNT + 255u) & ~size_t(255u);
static constexpr size_t QSA_OFF_IDX_U16  = QSA_OFF_G_HIST + 256 * sizeof(int32_t);
static constexpr size_t QSA_OFF_UNION_BLK = (QSA_OFF_IDX_U16 + (size_t)QSA_MAX_IDX_BLOCKS * sizeof(uint16_t) + 255u) & ~size_t(255u);
static constexpr size_t QSA_OFF_UNION_CNT = QSA_OFF_UNION_BLK + 2048u * sizeof(uint32_t);
static constexpr size_t QSA_OFF_IDX_SCR  = 0u; // Legacy FP32 idx_scores[131072] (512 KiB, Stage 0 only)
static_assert(QSA_OFF_UNION_CNT + sizeof(int32_t) <= QSA_ROW_SCRATCH,
              "Radix + union QSA scratch exceeds 1.5 MiB/row budget");
static_assert((QSA_OFF_IDX_U16 & 15u) == 0u && (QSA_OFF_G_HIST & 15u) == 0u,
              "Radix QSA scratch offsets must be 16-byte aligned");
static_assert(QSA_OFF_IDX_SCR + (size_t)QSA_MAX_IDX_BLOCKS * sizeof(float) <= QSA_OFF_PART_M,
              "Legacy FP32 QSA idx_scores exceeds part_o region");

// Step 0a (rows 1..=8, sparse only): 64 CTAs x 8 warps per row score all indexer blocks in ONE pass!
__global__ void __launch_bounds__(256) qwen4_qsa_sparse_score_1row_kernel(
    const float* __restrict__ idx_q,        // [rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk,  // [max_ctx/4, 128] FP8
    uint8_t* __restrict__ scratch_base,     // [rows, QSA_ROW_SCRATCH]
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t budget
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos = ((pos_dev != nullptr) ? *pos_dev : pos_start) + r;
    const int32_t seq_len = pos + 1;
    if (seq_len <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int local_start = ((seq_len - (budget / 2)) & ~3);
    const int n_blocks = min(local_start >> 2, QSA_MAX_IDX_BLOCKS);
    float* idx_scores = reinterpret_cast<float*>(scratch_base + (size_t)r * QSA_ROW_SCRATCH + QSA_OFF_IDX_SCR);
    const float* idx_q_r = idx_q + (size_t)r * 512;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * 8 + warp;
    const int n_warps = gridDim.x * 8;

    __shared__ float s_idx_q[4][128];
    if (tid < 128) {
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            s_idx_q[ih][tid] = idx_q_r[(size_t)ih * 128 + tid];
        }
    }
    __syncthreads();

    for (int b = g_warp; b < n_blocks; b += n_warps) {
        const uint32_t k4 = *(reinterpret_cast<const uint32_t*>(idx_k_blk + (size_t)b * 128) + lane);
        const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
        const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
        const int c4 = lane << 2;
        float sc = 0.0f;
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_idx_q[ih][c4]);
            const float d0 = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
            sc += fmaxf(warp_sum_qsa(d0), 0.0f);
        }
        if (lane == 0) {
            idx_scores[b] = sc;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Step 0b (rows 1..=8, sparse only): 1 CTA per row selects top-keep_blocks from L2-cached idx_scores in 1 pass!
__global__ void __launch_bounds__(256) qwen4_qsa_sparse_select_1row_kernel(
    uint8_t* __restrict__ scratch_base,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t budget
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos = ((pos_dev != nullptr) ? *pos_dev : pos_start) + r;
    const int32_t seq_len = pos + 1;
    if (seq_len <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }
    uint8_t* rbase = barbatos_pdl_coherent(scratch_base + (size_t)r * QSA_ROW_SCRATCH);
    const float* idx_scores = reinterpret_cast<const float*>(rbase + QSA_OFF_IDX_SCR);
    int32_t* sel_blocks = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_BLK);
    int32_t* sel_cnt_out = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_CNT);
    const int local_start = ((seq_len - (budget / 2)) & ~3);
    const int n_blocks = min(local_start >> 2, QSA_MAX_IDX_BLOCKS);
    const int keep_blocks = min((budget / 2) >> 2, 512);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_wmin[8];
    __shared__ float s_wmax[8];
    __shared__ int s_hist[8][64];
    __shared__ int s_wtie[8];
    __shared__ int s_sel_cnt;
    __shared__ int s_cut_bin;
    __shared__ int s_tie_budget;
    __shared__ float s_bmin;
    __shared__ float s_inv_span;

    for (int i = tid; i < 8 * 64; i += 256) (&s_hist[0][0])[i] = 0;
    if (tid == 0) s_sel_cnt = 0;

    float tmin = INFINITY, tmax = -INFINITY;
    const int n4 = n_blocks >> 2;
    const float4* idx_scores4 = reinterpret_cast<const float4*>(idx_scores);
    for (int b4 = tid; b4 < n4; b4 += 256) {
        const float4 v = idx_scores4[b4];
        tmin = fminf(tmin, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int b = (n4 << 2) + tid; b < n_blocks; b += 256) {
        const float sc = idx_scores[b];
        tmin = fminf(tmin, sc);
        tmax = fmaxf(tmax, sc);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        tmin = fminf(tmin, __shfl_xor_sync(0xffffffffu, tmin, m));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, m));
    }
    if (lane == 0) {
        s_wmin[warp] = tmin;
        s_wmax[warp] = tmax;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_wmin[w]);
            mx = fmaxf(mx, s_wmax[w]);
        }
        s_bmin = (n_blocks > 0) ? mn : 0.0f;
        s_inv_span = (n_blocks > 0 && mx > mn + 1e-6f) ? (63.0f / (mx - mn)) : 0.0f;
    }
    __syncthreads();
    const float b_min = s_bmin;
    const float inv_span = s_inv_span;

    // Pass B: Zero-atomic warp-private histogram via __match_any_sync (32x fewer updates, 0 contention!)
    for (int b0 = 0; b0 < n_blocks; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_blocks);
        const uint32_t active = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            int bin = (int)((idx_scores[b] - b_min) * inv_span);
            bin = max(0, min(63, bin));
            const uint32_t eq = __match_any_sync(active, bin);
            if (lane == (__ffs(eq) - 1)) {
                s_hist[warp][bin] += __popc(eq);
            }
        }
    }
    __syncthreads();
    if (tid < 64) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_hist[w][tid];
        s_hist[0][tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int cut_bin = 0;
        for (int bin = 63; bin >= 0; --bin) {
            if (acc + s_hist[0][bin] >= keep_blocks) {
                cut_bin = bin;
                break;
            }
            acc += s_hist[0][bin];
        }
        s_cut_bin = cut_bin;
        s_tie_budget = max(0, keep_blocks - acc);
    }
    __syncthreads();
    const int cut_bin = s_cut_bin;
    const int tie_budget = s_tie_budget;
    const uint32_t lane_lt = (1u << lane) - 1u;

    // Pass C: Deterministic needle-preserving 2-tier selection with warp-aggregated atomics + early tie cutoff!
    int tie_rem = tie_budget;
    for (int b0 = 0; b0 < n_blocks; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_blocks);
        int bin = -1;
        if (valid) {
            bin = (int)((idx_scores[b] - b_min) * inv_span);
            bin = max(0, min(63, bin));
        }
        const uint32_t m_hi = __ballot_sync(0xffffffffu, valid && bin > cut_bin);
        if (m_hi) {
            const int leader = __ffs(m_hi) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(&s_sel_cnt, __popc(m_hi));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (valid && bin > cut_bin) {
                const int idx = base + __popc(m_hi & lane_lt);
                if (idx < keep_blocks) sel_blocks[idx] = b;
            }
        }
        if (tie_rem > 0) {
            const uint32_t m_tie = __ballot_sync(0xffffffffu, valid && bin == cut_bin);
            if (lane == 0) s_wtie[warp] = __popc(m_tie);
            __syncthreads();
            int w_off = 0, tot_tie = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_wtie[w];
                tot_tie += s_wtie[w];
            }
            const int take_chunk = min(tot_tie, tie_rem);
            if (m_tie && w_off < take_chunk) {
                const int take_w = min(s_wtie[warp], take_chunk - w_off);
                const int leader = __ffs(m_tie) - 1;
                int sbase = keep_blocks;
                if (lane == leader) sbase = atomicAdd(&s_sel_cnt, take_w);
                sbase = __shfl_sync(0xffffffffu, sbase, leader);
                if (valid && bin == cut_bin) {
                    const int rank = __popc(m_tie & lane_lt);
                    if (rank < take_w) {
                        const int idx = sbase + rank;
                        if (idx < keep_blocks) sel_blocks[idx] = b;
                    }
                }
            }
            tie_rem -= take_chunk;
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) {
        *sel_cnt_out = min(s_sel_cnt, keep_blocks);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Step 1 (rows 1..=8): (2 KV heads x SPLIT_K splits) x 8 warps (all 8 GQA Q-heads!)
template <int SPLIT_K, bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_decode_splitk_gqa8_kernel(
    const float* __restrict__ q,            // [rows, 16 * 256]
    const uint8_t* __restrict__ k_cache,    // FP8: [max_ctx, 2 * 256]; NVFP4: packed
    const uint8_t* __restrict__ v_cache,    // FP8: [max_ctx, 2 * 256]; NVFP4: packed
    const uint8_t* __restrict__ k_scl,      // NVFP4 only: block scales
    const uint8_t* __restrict__ v_scl,      // NVFP4 only
    uint8_t* __restrict__ scratch_base,     // [rows, QSA_ROW_SCRATCH]
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int hk = blockIdx.x;
    const int sk = blockIdx.y;
    const int r = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> Q-head offset in GQA group
    const int lane = tid & 31;   // 0..31 -> 8 dims: lane + i*32
    const int h = hk * 8 + warp;
    const float scale = rsqrtf(256.0f);

    uint8_t* rbase = scratch_base + (size_t)r * QSA_ROW_SCRATCH;
    float* part_o = reinterpret_cast<float*>(rbase);
    float* part_m = reinterpret_cast<float*>(rbase + QSA_OFF_PART_M);
    float* part_l = reinterpret_cast<float*>(rbase + QSA_OFF_PART_L);
    const int32_t* sel_blocks = reinterpret_cast<const int32_t*>(rbase + QSA_OFF_SEL_BLK);
    const int32_t* sel_cnt_ptr = reinterpret_cast<const int32_t*>(rbase + QSA_OFF_SEL_CNT);

    barbatos_pdl_wait();
    const int32_t pos = ((pos_dev != nullptr) ? *pos_dev : pos_start) + r;
    const int32_t seq_len = pos + 1;

    const bool is_sparse = (seq_len > budget);
    const int local_start = is_sparse ? ((seq_len - (budget / 2)) & ~3) : 0;
    const int n_sel = is_sparse ? (*sel_cnt_ptr) : 0;
    const int local_tiles = (pos - local_start + 1 + 3) >> 2;
    const int total_tiles = is_sparse ? (n_sel + local_tiles) : ((seq_len + 3) >> 2);

    const int tile_start = (total_tiles * sk) / SPLIT_K;
    const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;

    if (tile_start >= tile_end) {
        if (lane == 0) {
            part_m[sk * n_head + h] = -INFINITY;
            part_l[sk * n_head + h] = 0.0f;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const size_t q_base = ((size_t)r * n_head + h) * 256;
    float qd[8];
    float od[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qd[i] = q[q_base + lane + i * 32] * scale;
        od[i] = 0.0f;
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;

    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    for (int ti = tile_start; ti < tile_end; ++ti) {
        int t0, n_t;
        if (is_sparse && ti < n_sel) {
            t0 = sel_blocks[ti] << 2;
            n_t = 4;
        } else {
            t0 = local_start + ((ti - n_sel) << 2);
            n_t = min(4, pos - t0 + 1);
        }
        const int ld_u = tid >> 6;        // 0..3 (4 tokens loaded in parallel!)
        const int ld_c = (tid & 63) << 2; // 0..252 step 4 (4 FP8 bytes = uint32_t)
        if (ld_u < n_t) {
            if (NVFP4) {
                nvfp4_load4_kv_warp(
                    k_cache, k_scl, v_cache, v_scl, t0 + ld_u, hk, n_head_kv, ld_c,
                    reinterpret_cast<float4*>(&s_k[ld_u][ld_c]),
                    reinterpret_cast<float4*>(&s_v[ld_u][ld_c]));
            } else {
                const size_t kv_base = ((size_t)(t0 + ld_u) * n_head_kv + hk) * 256 + ld_c;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
                const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
                const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
                const float2 vf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 & 0xffffu)));
                const float2 vf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 >> 16)));
                *reinterpret_cast<float4*>(&s_k[ld_u][ld_c]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[ld_u][ld_c]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();
        for (int u = 0; u < n_t; ++u) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(qd[i], s_k[u][lane + i * 32], dot);
            }
            const float score = warp_sum_qsa(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                od[i] = fmaf(p, s_v[u][lane + i * 32], od[i] * alpha);
            }
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
        __syncthreads();
    }

    const size_t out_off = ((size_t)sk * n_head + h) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        part_o[out_off + lane + i * 32] = od[i];
    }
    if (lane == 0) {
        part_m[sk * n_head + h] = m_run;
        part_l[sk * n_head + h] = l_run;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Shared-KV 4-Row SpecVerify Split-K GQA-8 Attention (rows in 2..=8):
// Processes up to 4 contiguous verify rows per CTA (grid: (n_head_kv=2, SPLIT_K, (rows+3)/4)):
//   - Dense mode (`pos_hi + 1 <= budget`): 100% shared KV tile loads across all 4 rows (4x KV bandwidth savings!).
//   - Sparse mode: 100% shared KV tile loads across all 4 rows for the local window + block-ID deduplication
//     across the 4 rows for selected sparse blocks (zero approximation, exact FP32 parity!).
template <int SPLIT_K, bool NVFP4>
__global__ void __launch_bounds__(256, 2) qwen4_qsa_decode_splitk_gqa8_multi_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    uint8_t* __restrict__ scratch_base,
    int32_t rows,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int hk = blockIdx.x;
    const int sk = blockIdx.y;
    const int r_base = blockIdx.z * 4;
    const int n_rg = min(4, rows - r_base);
    if (n_rg <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> Q-head in GQA group
    const int lane = tid & 31;
    const int h = hk * 8 + warp;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[4][8][256]; // 32 KiB
    __shared__ float s_k[4][256];    // 4 KiB
    __shared__ float s_v[4][256];    // 4 KiB -> 40 KiB total (2 CTAs/SM on Blackwell!)

    barbatos_pdl_wait();
    const int32_t p0_all = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int32_t pos0 = p0_all + r_base;
    const int32_t pos_hi = pos0 + n_rg - 1;

    // Load Q for all `n_rg` rows x 8 Q-heads into SMEM (scaled by 1/sqrt(256))
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            const size_t q_base = ((size_t)(r_base + g) * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_q[g][warp][lane + i * 32] = q[q_base + lane + i * 32] * scale;
            }
        }
    }

    float od[4][8];
    float m_run[4];
    float l_run[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) od[g][i] = 0.0f;
    }

    auto load_kv_tile = [&](int t0, int n_t) {
        const int ld_u = tid >> 6;        // 0..3
        const int ld_c = (tid & 63) << 2; // 0..252 step 4
        if (ld_u < n_t) {
            if (NVFP4) {
                nvfp4_load4_kv_warp(
                    k_cache, k_scl, v_cache, v_scl, t0 + ld_u, hk, n_head_kv, ld_c,
                    reinterpret_cast<float4*>(&s_k[ld_u][ld_c]),
                    reinterpret_cast<float4*>(&s_v[ld_u][ld_c]));
            } else {
                const size_t kv_base = ((size_t)(t0 + ld_u) * n_head_kv + hk) * 256 + ld_c;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
                const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
                const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
                const float2 vf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 & 0xffffu)));
                const float2 vf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 >> 16)));
                *reinterpret_cast<float4*>(&s_k[ld_u][ld_c]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[ld_u][ld_c]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();
    };

    auto attend_row_u = [&](int g, int u) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(s_q[g][warp][lane + i * 32], s_k[u][lane + i * 32], dot);
        }
        const float score = warp_sum_qsa(dot);
        const float m_new = fmaxf(m_run[g], score);
        const float alpha = __expf(m_run[g] - m_new);
        const float p = __expf(score - m_new);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            od[g][i] = fmaf(p, s_v[u][lane + i * 32], od[g][i] * alpha);
        }
        l_run[g] = l_run[g] * alpha + p;
        m_run[g] = m_new;
    };

    if ((pos_hi + 1) <= budget) {
        // 100% Dense mode: ALL rows in this group share the exact same KV tiles 0..total_tiles!
        const int total_tiles = (pos_hi + 1 + 3) >> 2;
        const int tile_start = (total_tiles * sk) / SPLIT_K;
        const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = tile_start; ti < tile_end; ++ti) {
            const int t0 = ti << 2;
            const int n_t = min(4, pos_hi - t0 + 1);
            load_kv_tile(t0, n_t);
            for (int u = 0; u < n_t; ++u) {
                const int tok_pos = t0 + u;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (g < n_rg && tok_pos <= pos0 + g) {
                        attend_row_u(g, u);
                    }
                }
            }
            __syncthreads();
        }
    } else if ((pos0 + 1) > budget) {
        // Pure Sparse mode for all rows in group:
        // Phase A: Shared local window `[min_local_start .. pos_hi]` (4x KV reuse!)
        // Phase B: Selected sparse blocks with automatic block-ID deduplication across the 4 rows!
        int local_start_g[4];
        int n_sel_g[4];
        const int32_t* sel_ptrs[4];
        int min_local = 0x7fffffff;
        int max_sel = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g < n_rg) {
                const int seq_g = pos0 + g + 1;
                local_start_g[g] = (seq_g - (budget / 2)) & ~3;
                min_local = min(min_local, local_start_g[g]);
                uint8_t* rb = scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH;
                sel_ptrs[g] = reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_BLK);
                n_sel_g[g] = *reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_CNT);
                max_sel = max(max_sel, n_sel_g[g]);
            } else {
                local_start_g[g] = pos_hi + 1;
                n_sel_g[g] = 0;
                sel_ptrs[g] = nullptr;
            }
        }
        const int local_tiles = (pos_hi - min_local + 1 + 3) >> 2;
        const int loc_start = (local_tiles * sk) / SPLIT_K;
        const int loc_end = (local_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = loc_start; ti < loc_end; ++ti) {
            const int t0 = min_local + (ti << 2);
            const int n_t = min(4, pos_hi - t0 + 1);
            load_kv_tile(t0, n_t);
            for (int u = 0; u < n_t; ++u) {
                const int tok_pos = t0 + u;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    if (g < n_rg && tok_pos >= local_start_g[g] && tok_pos <= pos0 + g) {
                        attend_row_u(g, u);
                    }
                }
            }
            __syncthreads();
        }
        // Phase B: Selected sparse blocks (deduplicate identical block IDs across rows in this CTA!)
        const int sel_start = (max_sel * sk) / SPLIT_K;
        const int sel_end = (max_sel * (sk + 1)) / SPLIT_K;
        for (int ti = sel_start; ti < sel_end; ++ti) {
            int blks[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                blks[g] = (g < n_rg && ti < n_sel_g[g]) ? sel_ptrs[g][ti] : -1;
            }
            uint32_t done_mask = 0u;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                if ((done_mask & (1u << g)) || blks[g] < 0) continue;
                const int blk = blks[g];
                uint32_t match_mask = 0u;
#pragma unroll
                for (int g2 = g; g2 < 4; ++g2) {
                    if (blks[g2] == blk) match_mask |= (1u << g2);
                }
                done_mask |= match_mask;
                load_kv_tile(blk << 2, 4);
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int g2 = g; g2 < 4; ++g2) {
                        if (match_mask & (1u << g2)) attend_row_u(g2, u);
                    }
                }
                __syncthreads();
            }
        }
    } else {
        // Rare boundary crossing where some rows <= budget and some > budget: exact per-row loop
        for (int g = 0; g < n_rg; ++g) {
            const int pos = pos0 + g;
            const int seq_len = pos + 1;
            const bool is_sparse = (seq_len > budget);
            const int local_start = is_sparse ? ((seq_len - (budget / 2)) & ~3) : 0;
            uint8_t* rb = scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH;
            const int32_t* sel_blocks = reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_BLK);
            const int n_sel = is_sparse ? (*reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_CNT)) : 0;
            const int local_tiles = (pos - local_start + 1 + 3) >> 2;
            const int total_tiles = is_sparse ? (n_sel + local_tiles) : ((seq_len + 3) >> 2);
            const int tile_start = (total_tiles * sk) / SPLIT_K;
            const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
            for (int ti = tile_start; ti < tile_end; ++ti) {
                int t0, n_t;
                if (is_sparse && ti < n_sel) {
                    t0 = sel_blocks[ti] << 2;
                    n_t = 4;
                } else {
                    t0 = local_start + ((ti - n_sel) << 2);
                    n_t = min(4, pos - t0 + 1);
                }
                load_kv_tile(t0, n_t);
                for (int u = 0; u < n_t; ++u) attend_row_u(g, u);
                __syncthreads();
            }
        }
    }

    // Write split-K partial outputs for each row in this group
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            uint8_t* rb = scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH;
            float* part_o = reinterpret_cast<float*>(rb);
            float* part_m = reinterpret_cast<float*>(rb + QSA_OFF_PART_M);
            float* part_l = reinterpret_cast<float*>(rb + QSA_OFF_PART_L);
            const size_t out_off = ((size_t)sk * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part_o[out_off + lane + i * 32] = od[g][i];
            }
            if (lane == 0) {
                part_m[sk * n_head + h] = m_run[g];
                part_l[sk * n_head + h] = l_run[g];
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}
// blockIdx.x: 0..15 = Q heads (256 threads), 16..17 = KV heads (256 threads), 18..21 = idx_q (128 threads), 22 = idx_k (128 threads)
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_all_1row_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ k_scl,
    uint8_t* __restrict__ v_scl,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_raw_cache,
    uint8_t* __restrict__ idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int32_t pos = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj[src_base + d];
        gate_out[dst_base + d] = q_proj[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;
        const float kv = k_proj[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj[src_base + d], pos, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    // Indexer Q heads (4 blocks) and Indexer K commit/compress (1 block): use first 128 threads!
    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float qv = (d < 128) ? idx_q_in[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // ibid == 4: raw key append into 32-token ring + 4-token block compression when (pos & 3) == 3
    if (pos >= 0 && pos < max_ctx && d < 128) {
        idx_k_raw_cache[(size_t)(pos & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in[d];
    }
    __syncthreads();
    if (pos >= 0 && (pos & 3) == 3 && pos < max_ctx) {
        const int b = pos >> 2;
        const int p0 = b << 2;
        const int rb = p0 & (QSA_IDX_RAW_RING - 1);
        const float mean_k = (d < 128) ? (0.25f * (
            idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 3) * 128 + d])) : 0.0f;
        float sq = warp_sum_qsa(mean_k * mean_k);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
        }
    }
    barbatos_pdl_launch_dependents();
}

// Multi-row Single-Slot PDL QSA Prep (B=1 K=1/4/8 speculative verify & decode):
// Fuses q_prep_dpos + kv_commit_dpos + indexer_prep_dpos + indexer_ring_update + optional zero_hist
// into a single PDL-launched kernel!
// Grid: dim3(n_head + n_head_kv + 5, 1, rows), Block: 256.
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_all_dpos_multi_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ k_scl,
    uint8_t* __restrict__ v_scl,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_raw_cache,
    uint8_t* __restrict__ idx_k_blk_cache,
    uint8_t* __restrict__ split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int32_t pos = pos_base + r;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const float* q_proj_r = q_proj + (size_t)r * (size_t)(n_head * 2 * head_dim);
        float* q_out_r = q_out + (size_t)r * (size_t)(n_head * head_dim);
        float* gate_out_r = gate_out + (size_t)r * (size_t)(n_head * head_dim);
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj_r[src_base + d];
        gate_out_r[dst_base + d] = q_proj_r[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out_r[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const float* k_proj_r = k_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        const float* v_proj_r = v_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;
        const float kv = k_proj_r[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj_r[src_base + d], pos, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj_r[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float* idx_q_in_r = idx_q_in + (size_t)r * 512;
        float* idx_q_out_r = idx_q_out + (size_t)r * 512;
        const float qv = (d < 128) ? idx_q_in_r[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out_r[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // Fold zero_hist into ibid == 4 across all rows r = 0..rows-1 (1 coalesced store/thread -> -10 launches/step!).
    if (split_scratch != nullptr) {
        int32_t* gh = reinterpret_cast<int32_t*>(
            split_scratch + (size_t)r * QSA_ROW_SCRATCH + QSA_OFF_G_HIST);
        gh[d] = 0;
    }
    if (r != 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    // Single-CTA sequential ring append + 4-token block compression across all `rows` (zero raw-ring race!).
    for (int st = 0; st < rows; ++st) {
        const int32_t pos_cur = pos_base + st;
        const float* idx_k_in_r = idx_k_in + (size_t)st * 128;
        if (pos_cur >= 0 && pos_cur < max_ctx && d < 128) {
            idx_k_raw_cache[(size_t)(pos_cur & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in_r[d];
        }
        __syncthreads();
        if (pos_cur >= 0 && (pos_cur & 3) == 3 && pos_cur < max_ctx) {
            const int b = pos_cur >> 2;
            const int p0 = b << 2;
            const int rb = p0 & (QSA_IDX_RAW_RING - 1);
            const float mean_k = (d < 128) ? (0.25f * (
                idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 3) * 128 + d])) : 0.0f;
            float sq = warp_sum_qsa(mean_k * mean_k);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            __syncthreads();
            if (d < 128) {
                float out_v = s_v[d];
                if (d < n_rot) {
                    const int i = (d < half) ? d : (d - half);
                    float sv, cv;
                    qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                    out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                       : (s_v[i + half] * cv + s_v[i] * sv);
                }
                idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            }
            __syncthreads();
        }
    }
    barbatos_pdl_launch_dependents();
}

// Step 2 (rows 1..=8): 16 CTAs/row (1 per Q-head) merge SPLIT_K splits via exact warp LSE + sigmoid gate + optional direct Q8_1 quant!
template <int SPLIT_K>
__global__ void __launch_bounds__(256) qwen4_qsa_decode_splitk_reduce_kernel(
    const uint8_t* __restrict__ scratch_base,
    const float* __restrict__ gate,     // [rows, 16 * 256]
    float* __restrict__ out,            // [rows, 16 * 256] (optional if out_q8 != nullptr)
    QsaSmemQ8_1* __restrict__ out_q8,   // [rows, 16 * 8] (optional direct Q8_1 output -> skips quantize_q8_1 launch!)
    int32_t n_head
) {
    const int h = blockIdx.x;
    const int r = blockIdx.z;
    const int d = threadIdx.x;  // 0..255
    const int lane = d & 31;
    const int warp = d >> 5;    // 0..7 = exact 8 Q8_1 blocks per 256-dim head!
    const uint8_t* rbase = scratch_base + (size_t)r * QSA_ROW_SCRATCH;
    const float* part_o = reinterpret_cast<const float*>(rbase);
    const float* part_m = reinterpret_cast<const float*>(rbase + QSA_OFF_PART_M);
    const float* part_l = reinterpret_cast<const float*>(rbase + QSA_OFF_PART_L);
    __shared__ float s_scale[QSA_MAX_SPLIT_K];

    barbatos_pdl_wait();
    if (d < 32) {
        if constexpr (SPLIT_K <= 32) {
            const float mk = (d < SPLIT_K) ? part_m[d * n_head + h] : -INFINITY;
            const float lk = (d < SPLIT_K) ? part_l[d * n_head + h] : 0.0f;
            const float m_max = warp_max_qsa(mk);
            const float wk = (lk > 0.0f) ? __expf(mk - m_max) : 0.0f;
            const float l_tot = warp_sum_qsa(lk * wk);
            if (d < SPLIT_K) {
                s_scale[d] = (l_tot > 0.0f) ? (wk / l_tot) : 0.0f;
            }
        } else {
            // 2-step warp LSE for SPLIT_K in (32..=64]: lane d merges splits d and d + 32.
            const float mk0 = part_m[d * n_head + h];
            const float lk0 = part_l[d * n_head + h];
            const int d1 = d + 32;
            const float mk1 = (d1 < SPLIT_K) ? part_m[d1 * n_head + h] : -INFINITY;
            const float lk1 = (d1 < SPLIT_K) ? part_l[d1 * n_head + h] : 0.0f;
            const float m_max = warp_max_qsa(fmaxf(mk0, mk1));
            const float wk0 = (lk0 > 0.0f) ? __expf(mk0 - m_max) : 0.0f;
            const float wk1 = (lk1 > 0.0f) ? __expf(mk1 - m_max) : 0.0f;
            const float l_tot = warp_sum_qsa(lk0 * wk0 + lk1 * wk1);
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            s_scale[d] = wk0 * inv_l;
            if (d1 < SPLIT_K) {
                s_scale[d1] = wk1 * inv_l;
            }
        }
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll 4
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        const float sc = s_scale[sk];
        if (sc > 0.0f) {
            acc = fmaf(sc, part_o[((size_t)sk * n_head + h) * 256 + d], acc);
        }
    }
    const size_t q_base = ((size_t)r * n_head + h) * 256 + d;
    const float y = acc * sigmoid_qsa(gate[q_base]);
    if (out_q8 != nullptr) {
        const float amax = warp_max_qsa(fabsf(y));
        const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        barbatos_pdl_launch_dependents();
        QsaSmemQ8_1* dst = out_q8 + ((size_t)r * n_head + h) * 8 + warp;
        if ((lane & 3) == 0) {
            dst->qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) dst->d = scale;
    } else {
        barbatos_pdl_launch_dependents();
        out[q_base] = y;
    }
}

// Batched multi-slot QSA prep: dim3(n_head + n_head_kv + 5, 1, b_len) -> 1 launch for all B slots!
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_all_batch_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    const QsaBatchSlot* __restrict__ slots,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const QsaBatchSlot sl = slots[r];
    const int32_t pos = pos_dev[r];
    const int32_t max_ctx = sl.max_ctx;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const float* q_proj_r = q_proj + (size_t)r * (size_t)(n_head * 2 * head_dim);
        float* q_out_r = q_out + (size_t)r * (size_t)(n_head * head_dim);
        float* gate_out_r = gate_out + (size_t)r * (size_t)(n_head * head_dim);
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj_r[src_base + d];
        gate_out_r[dst_base + d] = q_proj_r[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out_r[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const float* k_proj_r = k_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        const float* v_proj_r = v_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        uint8_t* k_cache = reinterpret_cast<uint8_t*>(sl.k_cache);
        uint8_t* v_cache = reinterpret_cast<uint8_t*>(sl.v_cache);
        uint8_t* k_scl = reinterpret_cast<uint8_t*>(sl.k_scl);
        uint8_t* v_scl = reinterpret_cast<uint8_t*>(sl.v_scl);
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;
        const float kv = k_proj_r[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj_r[src_base + d], pos, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj_r[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float* idx_q_in_r = idx_q_in + (size_t)r * 512;
        float* idx_q_out_r = idx_q_out + (size_t)r * 512;
        const float qv = (d < 128) ? idx_q_in_r[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out_r[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    const float* idx_k_in_r = idx_k_in + (size_t)r * 128;
    float* idx_k_raw_cache = reinterpret_cast<float*>(sl.idx_k_raw_cache);
    uint8_t* idx_k_blk_cache = reinterpret_cast<uint8_t*>(sl.idx_k_blk_cache);
    if (pos >= 0 && pos < max_ctx && d < 128) {
        idx_k_raw_cache[(size_t)(pos & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in_r[d];
    }
    __syncthreads();
    if (pos >= 0 && (pos & 3) == 3 && pos < max_ctx) {
        const int b = pos >> 2;
        const int p0 = b << 2;
        const int rb = p0 & (QSA_IDX_RAW_RING - 1);
        const float mean_k = (d < 128) ? (0.25f * (
            idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
            idx_k_raw_cache[(size_t)(rb + 3) * 128 + d])) : 0.0f;
        float sq = warp_sum_qsa(mean_k * mean_k);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
        }
    }
    barbatos_pdl_launch_dependents();
}

// Multi-step Batched QSA Prep for BatchSpec (`b_len * k_steps <= 64`):
// Runs q_prep, kv_commit, and idx_q in parallel across all `b_len * k_steps` rows via `QsaBatchSlot` indirection,
// while serializing `idx_k` across the `k_steps` steps of each lane `b` inside a single CTA (zero ring race!).
// Grid: (n_head + n_head_kv + 5, 1, b_len * k_steps), Block: 256.
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_all_batch_multi_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    const QsaBatchSlot* __restrict__ slots,
    const int32_t* __restrict__ pos_dev,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const QsaBatchSlot sl = slots[r];
    const int32_t pos = pos_dev[r];
    const int32_t max_ctx = sl.max_ctx;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const float* q_proj_r = q_proj + (size_t)r * (size_t)(n_head * 2 * head_dim);
        float* q_out_r = q_out + (size_t)r * (size_t)(n_head * head_dim);
        float* gate_out_r = gate_out + (size_t)r * (size_t)(n_head * head_dim);
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj_r[src_base + d];
        gate_out_r[dst_base + d] = q_proj_r[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out_r[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const float* k_proj_r = k_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        const float* v_proj_r = v_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        uint8_t* k_cache = reinterpret_cast<uint8_t*>(sl.k_cache);
        uint8_t* v_cache = reinterpret_cast<uint8_t*>(sl.v_cache);
        uint8_t* k_scl = reinterpret_cast<uint8_t*>(sl.k_scl);
        uint8_t* v_scl = reinterpret_cast<uint8_t*>(sl.v_scl);
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;
        const float kv = k_proj_r[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj_r[src_base + d], pos, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj_r[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float* idx_q_in_r = idx_q_in + (size_t)r * 512;
        float* idx_q_out_r = idx_q_out + (size_t)r * 512;
        const float qv = (d < 128) ? idx_q_in_r[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out_r[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // idx_k: only lane's first row (step == 0) runs all k_steps sequentially -> zero raw-ring race!
    if ((r % k_steps) != 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    float* idx_k_raw_cache = reinterpret_cast<float*>(sl.idx_k_raw_cache);
    uint8_t* idx_k_blk_cache = reinterpret_cast<uint8_t*>(sl.idx_k_blk_cache);
    for (int st = 0; st < k_steps; ++st) {
        const int r_cur = r + st;
        const int32_t pos_cur = pos_dev[r_cur];
        const float* idx_k_in_r = idx_k_in + (size_t)r_cur * 128;
        if (pos_cur >= 0 && pos_cur < max_ctx && d < 128) {
            idx_k_raw_cache[(size_t)(pos_cur & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in_r[d];
        }
        __syncthreads();
        if (pos_cur >= 0 && (pos_cur & 3) == 3 && pos_cur < max_ctx) {
            const int b = pos_cur >> 2;
            const int p0 = b << 2;
            const int rb = p0 & (QSA_IDX_RAW_RING - 1);
            const float mean_k = (d < 128) ? (0.25f * (
                idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 3) * 128 + d])) : 0.0f;
            float sq = warp_sum_qsa(mean_k * mean_k);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            __syncthreads();
            if (d < 128) {
                float out_v = s_v[d];
                if (d < n_rot) {
                    const int i = (d < half) ? d : (d - half);
                    float sv, cv;
                    qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                    out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                       : (s_v[i + half] * cv + s_v[i] * sv);
                }
                idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            }
            __syncthreads();
        }
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) qwen4_qsa_sparse_score_batch_kernel(
    const float* __restrict__ idx_q,
    const QsaBatchSlot* __restrict__ slots,
    uint8_t* __restrict__ scratch_base,
    const int32_t* __restrict__ pos_dev,
    int32_t budget
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos = pos_dev[r];
    const int32_t seq_len = pos + 1;
    if (seq_len <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const uint8_t* idx_k_blk = reinterpret_cast<const uint8_t*>(slots[r].idx_k_blk_cache);
    const int local_start = ((seq_len - (budget / 2)) & ~3);
    const int n_blocks = min(local_start >> 2, QSA_MAX_IDX_BLOCKS);
    float* idx_scores = reinterpret_cast<float*>(scratch_base + (size_t)r * QSA_ROW_SCRATCH + QSA_OFF_IDX_SCR);
    const float* idx_q_r = idx_q + (size_t)r * 512;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_warp = blockIdx.x * 8 + warp;
    const int n_warps = gridDim.x * 8;

    __shared__ float s_idx_q[4][128];
    if (tid < 128) {
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            s_idx_q[ih][tid] = idx_q_r[(size_t)ih * 128 + tid];
        }
    }
    __syncthreads();

    for (int b = g_warp; b < n_blocks; b += n_warps) {
        const uint32_t k4 = *(reinterpret_cast<const uint32_t*>(idx_k_blk + (size_t)b * 128) + lane);
        const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
        const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
        const int c4 = lane << 2;
        float sc = 0.0f;
#pragma unroll
        for (int ih = 0; ih < 4; ++ih) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_idx_q[ih][c4]);
            const float d0 = fmaf(qv.x, kf0.x, fmaf(qv.y, kf0.y, fmaf(qv.z, kf1.x, qv.w * kf1.y)));
            sc += fmaxf(warp_sum_qsa(d0), 0.0f);
        }
        if (lane == 0) {
            idx_scores[b] = sc;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) qwen4_qsa_sparse_select_batch_kernel(
    uint8_t* __restrict__ scratch_base,
    const int32_t* __restrict__ pos_dev,
    int32_t budget
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos = pos_dev[r];
    const int32_t seq_len = pos + 1;
    if (seq_len <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }
    uint8_t* rbase = barbatos_pdl_coherent(scratch_base + (size_t)r * QSA_ROW_SCRATCH);
    const float* idx_scores = reinterpret_cast<const float*>(rbase + QSA_OFF_IDX_SCR);
    int32_t* sel_blocks = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_BLK);
    int32_t* sel_cnt_out = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_CNT);
    const int local_start = ((seq_len - (budget / 2)) & ~3);
    const int n_blocks = min(local_start >> 2, QSA_MAX_IDX_BLOCKS);
    const int keep_blocks = min((budget / 2) >> 2, 512);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_wmin[8];
    __shared__ float s_wmax[8];
    __shared__ int s_hist[8][64];
    __shared__ int s_wtie[8];
    __shared__ int s_sel_cnt;
    __shared__ int s_cut_bin;
    __shared__ int s_tie_budget;
    __shared__ float s_bmin;
    __shared__ float s_inv_span;

    for (int i = tid; i < 8 * 64; i += 256) (&s_hist[0][0])[i] = 0;
    if (tid == 0) s_sel_cnt = 0;

    float tmin = INFINITY, tmax = -INFINITY;
    const int n4 = n_blocks >> 2;
    const float4* idx_scores4 = reinterpret_cast<const float4*>(idx_scores);
    for (int b4 = tid; b4 < n4; b4 += 256) {
        const float4 v = idx_scores4[b4];
        tmin = fminf(tmin, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        tmax = fmaxf(tmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int b = (n4 << 2) + tid; b < n_blocks; b += 256) {
        const float sc = idx_scores[b];
        tmin = fminf(tmin, sc);
        tmax = fmaxf(tmax, sc);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        tmin = fminf(tmin, __shfl_xor_sync(0xffffffffu, tmin, m));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, m));
    }
    if (lane == 0) {
        s_wmin[warp] = tmin;
        s_wmax[warp] = tmax;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = INFINITY, mx = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_wmin[w]);
            mx = fmaxf(mx, s_wmax[w]);
        }
        s_bmin = (n_blocks > 0) ? mn : 0.0f;
        s_inv_span = (n_blocks > 0 && mx > mn + 1e-6f) ? (63.0f / (mx - mn)) : 0.0f;
    }
    __syncthreads();
    const float b_min = s_bmin;
    const float inv_span = s_inv_span;

    for (int b0 = 0; b0 < n_blocks; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_blocks);
        const uint32_t active = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            int bin = (int)((idx_scores[b] - b_min) * inv_span);
            bin = max(0, min(63, bin));
            const uint32_t eq = __match_any_sync(active, bin);
            if (lane == (__ffs(eq) - 1)) {
                s_hist[warp][bin] += __popc(eq);
            }
        }
    }
    __syncthreads();
    if (tid < 64) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_hist[w][tid];
        s_hist[0][tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int cut_bin = 0;
        for (int bin = 63; bin >= 0; --bin) {
            if (acc + s_hist[0][bin] >= keep_blocks) {
                cut_bin = bin;
                break;
            }
            acc += s_hist[0][bin];
        }
        s_cut_bin = cut_bin;
        s_tie_budget = max(0, keep_blocks - acc);
    }
    __syncthreads();
    const int cut_bin = s_cut_bin;
    const int tie_budget = s_tie_budget;
    const uint32_t lane_lt = (1u << lane) - 1u;

    int tie_rem = tie_budget;
    for (int b0 = 0; b0 < n_blocks; b0 += 256) {
        const int b = b0 + tid;
        const bool valid = (b < n_blocks);
        int bin = -1;
        if (valid) {
            bin = (int)((idx_scores[b] - b_min) * inv_span);
            bin = max(0, min(63, bin));
        }
        const uint32_t m_hi = __ballot_sync(0xffffffffu, valid && bin > cut_bin);
        if (m_hi) {
            const int leader = __ffs(m_hi) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(&s_sel_cnt, __popc(m_hi));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (valid && bin > cut_bin) {
                const int idx = base + __popc(m_hi & lane_lt);
                if (idx < keep_blocks) sel_blocks[idx] = b;
            }
        }
        if (tie_rem > 0) {
            const uint32_t m_tie = __ballot_sync(0xffffffffu, valid && bin == cut_bin);
            if (lane == 0) s_wtie[warp] = __popc(m_tie);
            __syncthreads();
            int w_off = 0, tot_tie = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_wtie[w];
                tot_tie += s_wtie[w];
            }
            const int take_chunk = min(tot_tie, tie_rem);
            if (m_tie && w_off < take_chunk) {
                const int take_w = min(s_wtie[warp], take_chunk - w_off);
                const int leader = __ffs(m_tie) - 1;
                int sbase = keep_blocks;
                if (lane == leader) sbase = atomicAdd(&s_sel_cnt, take_w);
                sbase = __shfl_sync(0xffffffffu, sbase, leader);
                if (valid && bin == cut_bin) {
                    const int rank = __popc(m_tie & lane_lt);
                    if (rank < take_w) {
                        const int idx = sbase + rank;
                        if (idx < keep_blocks) sel_blocks[idx] = b;
                    }
                }
            }
            tie_rem -= take_chunk;
            __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0) *sel_cnt_out = min(s_sel_cnt, keep_blocks);
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Track B: 1-Pass Split-B FP16-Radix QSA Indexer + K-Row idx_k_blk Sharing
//   1) qwen4_qsa_zero_hist_kernel        : graph-safe 128-bit zero of g_hist[row][256]
//   2) qwen4_qsa_sparse_score_hist_kernel: split-B over 188 SMs, uint4 streaming loads,
//      K-row idx_k_blk reuse (1..=8), coalesced uint16_t FP16 scores, 256-bin coarse hist
//   3) qwen4_qsa_sparse_select_radix_kernel: exact 15-bit FP16 top-K with vectorized
//      uint4 fine 7-bit pass, warp-aggregated zero-barrier extraction, SMEM bitonic sort
// ============================================================================

__global__ void __launch_bounds__(256) qwen4_qsa_zero_hist_kernel(
    uint8_t* __restrict__ scratch_base,
    int32_t total_rows
) {
    barbatos_pdl_wait();
    const int tid = threadIdx.x;
    const int r = blockIdx.x * 4 + (tid >> 6);
    const int vec = tid & 63; // 64 x uint4 = 1024 B = 256 int32 bins
    if (r < total_rows) {
        uint4* dst = reinterpret_cast<uint4*>(
            scratch_base + (size_t)r * QSA_ROW_SCRATCH + QSA_OFF_G_HIST);
        dst[vec] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

template <int MAX_K, bool BATCH_MODE>
__global__ void __launch_bounds__(256, 4) qwen4_qsa_sparse_score_hist_kernel(
    const float* __restrict__ idx_q,          // [total_rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk_1,  // BATCH_MODE=false: [max_ctx/4, 128] FP8
    const QsaBatchSlot* __restrict__ slots,   // BATCH_MODE=true:  [total_rows]
    uint8_t* __restrict__ scratch_base,       // [total_rows, QSA_ROW_SCRATCH]
    int32_t k_rows,                           // 1..=MAX_K
    int32_t pos_start,                        // BATCH_MODE=false fallback when pos_dev == nullptr
    const int32_t* __restrict__ pos_dev,      // BATCH_MODE=false: scalar* (or nullptr); BATCH_MODE=true: [total_rows]
    int32_t budget
) {
    barbatos_pdl_wait();
    const int g = blockIdx.z;
    const int r0 = g * k_rows;
    const int keep_blocks = min(max(0, (budget / 2) >> 2), 512);
    const int tid = threadIdx.x;

    // Bank-conflict-free SMEM layout: s_idx_q[kr][ih][v][s] where s=0..7 spans banks 0..31!
    __shared__ float4 s_idx_q[MAX_K][4][4][8];
    __shared__ int32_t s_hist[MAX_K][256];
    __shared__ int32_t s_nb[MAX_K];
    __shared__ int32_t s_max_nb;

    if (tid == 0) {
        int32_t mx = 0;
        const int32_t base_pos_single = (!BATCH_MODE)
            ? ((pos_dev != nullptr) ? *pos_dev : pos_start)
            : 0;
        for (int kr = 0; kr < MAX_K; ++kr) {
            int32_t nb_v = 0;
            if (kr < k_rows) {
                const int32_t pos = BATCH_MODE ? pos_dev[r0 + kr] : (base_pos_single + kr);
                const int32_t seq_len = pos + 1;
                if (seq_len > budget) {
                    const int32_t local_start = ((seq_len - (budget / 2)) & ~3);
                    nb_v = min(max(0, local_start >> 2), QSA_MAX_IDX_BLOCKS);
                }
            }
            s_nb[kr] = nb_v;
            mx = max(mx, nb_v);
        }
        s_max_nb = mx;
    }
    __syncthreads();

    const int32_t max_nb = s_max_nb;
    if (max_nb <= keep_blocks) {
        barbatos_pdl_launch_dependents();
        return;
    }

    // Partition [0, max_nb) into 8-block-aligned chunks across gridDim.x CTAs.
    const int sp = blockIdx.x;
    const int n_sp = gridDim.x;
    const int total_chunks = (max_nb + 7) >> 3;
    const int b_lo = ((total_chunks * sp) / n_sp) << 3;
    const int b_hi = min(max_nb, ((total_chunks * (sp + 1)) / n_sp) << 3);
    if (b_lo >= b_hi) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const uint8_t* idx_k_blk = BATCH_MODE
        ? reinterpret_cast<const uint8_t*>(slots[r0].idx_k_blk_cache)
        : idx_k_blk_1;

    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int q_id = lane >> 3;  // 0..3 -> 4 blocks per warp, 32 blocks per CTA
    const int s    = lane & 7;   // 0..7 -> 8 lanes per block (16 dims/lane = uint4)

    const int total_q4 = k_rows * 128;
    for (int idx = tid; idx < total_q4; idx += 256) {
        const int kr = idx >> 7;
        const int q128 = idx & 127;
        const int ih = q128 >> 5;
        const int vec32 = q128 & 31;
        const int sub = vec32 >> 2;
        const int v = vec32 & 3;
        s_idx_q[kr][ih][v][sub] = reinterpret_cast<const float4*>(
            idx_q + (size_t)(r0 + kr) * 512)[q128];
    }
    const int total_h = k_rows * 256;
    for (int idx = tid; idx < total_h; idx += 256) {
        s_hist[idx >> 8][idx & 255] = 0;
    }
    __syncthreads();

    for (int b_base = b_lo; b_base < b_hi; b_base += 32) {
        const int b_w = b_base + warp * 4;
        const int b = b_w + q_id;
        float kf[16];
        if (b < b_hi) {
            const uint4 k16 = barbatos_ld_stream_u4(idx_k_blk + (size_t)b * 128 + s * 16);
            const uint32_t kw[4] = { k16.x, k16.y, k16.z, k16.w };
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(kw[w] & 0xffffu)));
                const float2 f1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(kw[w] >> 16)));
                kf[w * 4 + 0] = f0.x;
                kf[w * 4 + 1] = f0.y;
                kf[w * 4 + 2] = f1.x;
                kf[w * 4 + 3] = f1.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) kf[i] = 0.0f;
        }

        // Reuse the unpacked 128-dim FP8 block across all k_rows of this slot!
#pragma unroll 1
        for (int kr = 0; kr < k_rows; ++kr) {
            const int row_hi = min(b_hi, s_nb[kr]);
            if (b_w >= row_hi) continue; // warp-uniform early skip
            float sc = 0.0f;
#pragma unroll 1
            for (int ih = 0; ih < 4; ++ih) {
                const float4 q0 = s_idx_q[kr][ih][0][s];
                float dot = fmaf(q0.x, kf[0], fmaf(q0.y, kf[1], fmaf(q0.z, kf[2], q0.w * kf[3])));
                const float4 q1 = s_idx_q[kr][ih][1][s];
                dot = fmaf(q1.x, kf[4], fmaf(q1.y, kf[5], fmaf(q1.z, kf[6], fmaf(q1.w, kf[7], dot))));
                const float4 q2 = s_idx_q[kr][ih][2][s];
                dot = fmaf(q2.x, kf[8], fmaf(q2.y, kf[9], fmaf(q2.z, kf[10], fmaf(q2.w, kf[11], dot))));
                const float4 q3 = s_idx_q[kr][ih][3][s];
                dot = fmaf(q3.x, kf[12], fmaf(q3.y, kf[13], fmaf(q3.z, kf[14], fmaf(q3.w, kf[15], dot))));
                // 8-lane quarter-warp reduction (3 shuffles, warp-convergent)
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                sc += fmaxf(dot, 0.0f);
            }
            const float sc_safe = isfinite(sc) ? fminf(fmaxf(sc, 0.0f), 65504.0f) : 0.0f;
            const uint16_t hb = (b < row_hi)
                ? (uint16_t)(__half_as_ushort(__float2half(sc_safe)) & 0x7fffu)
                : 0u;

            // Coalesced 8-byte store of 4 contiguous uint16_t FP16 scores per warp (b_w % 4 == 0).
            const uint16_t h0 = __shfl_sync(0xffffffffu, hb, 0);
            const uint16_t h1 = __shfl_sync(0xffffffffu, hb, 8);
            const uint16_t h2 = __shfl_sync(0xffffffffu, hb, 16);
            const uint16_t h3 = __shfl_sync(0xffffffffu, hb, 24);
            if (lane == 0) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(
                    scratch_base + (size_t)(r0 + kr) * QSA_ROW_SCRATCH + QSA_OFF_IDX_U16);
                if (b_w + 4 <= row_hi) {
                    uint2 packed;
                    packed.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    packed.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
                    *reinterpret_cast<uint2*>(dst + b_w) = packed;
                } else {
                    if (b_w + 0 < row_hi) dst[b_w + 0] = h0;
                    if (b_w + 1 < row_hi) dst[b_w + 1] = h1;
                    if (b_w + 2 < row_hi) dst[b_w + 2] = h2;
                }
            }

            // Warp-aggregated coarse 256-bin histogram update (s == 0 leaders only).
            const int key = (s == 0 && b < row_hi) ? min(255, (int)(hb >> 7)) : -1;
            const uint32_t peers = __match_any_sync(0xffffffffu, key);
            if (key >= 0 && lane == (__ffs(peers) - 1)) {
                atomicAdd(&s_hist[kr][key], __popc(peers));
            }
        }
    }

    __syncthreads();
    for (int idx = tid; idx < total_h; idx += 256) {
        const int kr = idx >> 8;
        const int bin = idx & 255;
        const int c = s_hist[kr][bin];
        if (c > 0) {
            int32_t* gh = reinterpret_cast<int32_t*>(
                scratch_base + (size_t)(r0 + kr) * QSA_ROW_SCRATCH + QSA_OFF_G_HIST);
            atomicAdd(&gh[bin], c);
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

__device__ __forceinline__ void qsa_bitonic_sort_smem(int32_t* arr, int n_pow2, int tid) {
    const int half = n_pow2 >> 1;
    for (int size = 2; size <= n_pow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < half) {
                const int pos = 2 * tid - (tid & (stride - 1));
                const int partner = pos + stride;
                const bool asc = ((pos & size) == 0);
                const int32_t a = arr[pos];
                const int32_t b = arr[partner];
                if ((a > b) == asc) {
                    arr[pos] = b;
                    arr[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

template <bool BATCH_MODE>
__global__ void __launch_bounds__(256) qwen4_qsa_sparse_select_radix_kernel(
    uint8_t* __restrict__ scratch_base,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t budget
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const int32_t pos = BATCH_MODE
        ? pos_dev[r]
        : (((pos_dev != nullptr) ? *pos_dev : pos_start) + r);
    const int32_t seq_len = pos + 1;
    if (seq_len <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }

    uint8_t* rbase = barbatos_pdl_coherent(scratch_base + (size_t)r * QSA_ROW_SCRATCH);
    const uint16_t* idx_scores = reinterpret_cast<const uint16_t*>(rbase + QSA_OFF_IDX_U16);
    const int32_t* g_hist = reinterpret_cast<const int32_t*>(rbase + QSA_OFF_G_HIST);
    int32_t* sel_blocks = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_BLK);
    int32_t* sel_cnt_out = reinterpret_cast<int32_t*>(rbase + QSA_OFF_SEL_CNT);

    const int local_start = ((seq_len - (budget / 2)) & ~3);
    const int n_blocks = min(max(0, local_start >> 2), QSA_MAX_IDX_BLOCKS);
    const int keep_blocks = min(max(0, (budget / 2) >> 2), 512);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (keep_blocks <= 0) {
        if (tid == 0) *sel_cnt_out = 0;
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }
    if (n_blocks <= keep_blocks) {
        for (int b = tid; b < n_blocks; b += 256) {
            sel_blocks[b] = b;
        }
        if (tid == 0) *sel_cnt_out = n_blocks;
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_h[256];
    __shared__ int32_t s_sub[128];
    __shared__ int32_t s_sel[512];
    __shared__ int32_t s_ties[512];
    __shared__ int32_t s_wtie[8];
    __shared__ int32_t s_cut_hi;
    __shared__ int32_t s_above_hi;
    __shared__ int32_t s_need_fine;
    __shared__ uint16_t s_cut_u16;
    __shared__ int32_t s_above;
    __shared__ int32_t s_tie_budget;
    __shared__ int32_t s_tie_mode; // 0: >cut only, 1: >=cut all, 2: <=512 ties via s_ties, 3: >512 ties det
    __shared__ int32_t s_cnt;
    __shared__ int32_t s_tie_cnt;

    s_h[tid] = g_hist[tid];
    if (tid < 128) s_sub[tid] = 0;
    if (tid == 0) {
        s_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int cut = 0;
        int above = 0;
        for (int bin = 255; bin >= 0; --bin) {
            const int c = s_h[bin];
            if (acc + c >= keep_blocks) {
                above = acc;
                cut = bin;
                break;
            }
            acc += c;
        }
        s_cut_hi = cut;
        s_above_hi = above;
        if (above + s_h[cut] == keep_blocks && cut > 0) {
            // Exact boundary on coarse bin: no fine pass needed!
            s_need_fine = 0;
            s_cut_u16 = (uint16_t)((cut << 7) - 1);
            s_above = keep_blocks;
            s_tie_budget = 0;
            s_tie_mode = 0;
        } else {
            s_need_fine = 1;
        }
    }
    __syncthreads();

    const int n_vec = n_blocks >> 3;
    const int tail_start = n_vec << 3;
    const uint4* scores_u4 = reinterpret_cast<const uint4*>(idx_scores);

    if (s_need_fine != 0) {
        const int cut_hi = s_cut_hi;
        auto accum_fine = [&](uint16_t hb, bool valid) {
            const int sub = (valid && (min(255, (int)(hb >> 7)) == cut_hi)) ? (int)(hb & 127) : -1;
            const uint32_t peers = __match_any_sync(0xffffffffu, sub);
            if (sub >= 0 && lane == (__ffs(peers) - 1)) {
                atomicAdd(&s_sub[sub], __popc(peers));
            }
        };
        for (int v0 = 0; v0 < n_vec; v0 += 256) {
            const int vi = v0 + tid;
            const bool v_ok = (vi < n_vec);
            const uint4 v = v_ok ? scores_u4[vi] : make_uint4(0u, 0u, 0u, 0u);
            accum_fine((uint16_t)(v.x & 0xffffu), v_ok);
            accum_fine((uint16_t)(v.x >> 16),     v_ok);
            accum_fine((uint16_t)(v.y & 0xffffu), v_ok);
            accum_fine((uint16_t)(v.y >> 16),     v_ok);
            accum_fine((uint16_t)(v.z & 0xffffu), v_ok);
            accum_fine((uint16_t)(v.z >> 16),     v_ok);
            accum_fine((uint16_t)(v.w & 0xffffu), v_ok);
            accum_fine((uint16_t)(v.w >> 16),     v_ok);
        }
        if (tail_start < n_blocks) {
            const int b = tail_start + tid;
            const bool ok = (b < n_blocks);
            const uint16_t hb = ok ? idx_scores[b] : 0u;
            accum_fine(hb, ok);
        }
        __syncthreads();

        if (tid == 0) {
            int acc = s_above_hi;
            int cut_lo = 0;
            int above = acc;
            for (int sub = 127; sub >= 0; --sub) {
                const int c = s_sub[sub];
                if (acc + c >= keep_blocks) {
                    above = acc;
                    cut_lo = sub;
                    break;
                }
                acc += c;
            }
            const int tb = max(0, keep_blocks - above);
            const int exact_ties = s_sub[cut_lo];
            s_cut_u16 = (uint16_t)((cut_hi << 7) | cut_lo);
            s_above = above;
            s_tie_budget = tb;
            if (tb == 0) {
                s_tie_mode = 0;
            } else if (exact_ties <= tb) {
                s_tie_mode = 1;
            } else if (exact_ties <= 512) {
                s_tie_mode = 2;
            } else {
                s_tie_mode = 3;
            }
        }
        __syncthreads();
    }

    const uint16_t cut_u16 = s_cut_u16;
    const int above = s_above;
    const int tie_budget = s_tie_budget;
    const int tie_mode = s_tie_mode;

    auto emit_mask8 = [&](int base_b, uint32_t mask8, int32_t* dst, int32_t* cnt_ptr, int limit) {
        if (!__any_sync(0xffffffffu, mask8 != 0u)) return;
        const int cnt = __popc(mask8);
        int incl = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += up;
        }
        const int warp_tot = __shfl_sync(0xffffffffu, incl, 31);
        int w_base = 0;
        if (lane == 31 && warp_tot > 0) {
            w_base = atomicAdd(cnt_ptr, warp_tot);
        }
        w_base = __shfl_sync(0xffffffffu, w_base, 31);
        int out_idx = w_base + (incl - cnt);
        while (mask8) {
            const int j = __ffs(mask8) - 1;
            mask8 &= mask8 - 1u;
            if (out_idx < limit) {
                dst[out_idx] = base_b + j;
            }
            ++out_idx;
        }
    };

    auto emit_ties_det = [&](int base_b, uint32_t eq_mask8, int& tie_rem, int& tie_taken) {
        const int cnt = __popc(eq_mask8);
        int incl = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += up;
        }
        if (lane == 31) s_wtie[warp] = incl;
        __syncthreads();
        int w_off = 0;
        int tot_eq = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_off += s_wtie[w];
            tot_eq += s_wtie[w];
        }
        const int take_chunk = min(tot_eq, tie_rem);
        int cta_off = w_off + (incl - cnt);
        if (cta_off < take_chunk) {
            uint32_t m = eq_mask8;
            while (m && cta_off < take_chunk) {
                const int j = __ffs(m) - 1;
                m &= m - 1u;
                const int idx = above + tie_taken + cta_off;
                if (idx < keep_blocks) {
                    s_sel[idx] = base_b + j;
                }
                ++cta_off;
            }
        }
        tie_taken += take_chunk;
        tie_rem -= take_chunk;
        __syncthreads();
    };

    int tie_rem = tie_budget;
    int tie_taken = 0;

    // Vectorized uint4 extraction (8 FP16 scores/thread = 2048 blocks/iter).
    // ZERO per-iteration __syncthreads() in modes 0, 1, 2 (and mode 3 once tie_rem == 0)!
    for (int v0 = 0; v0 < n_vec; v0 += 256) {
        const int vi = v0 + tid;
        const bool v_ok = (vi < n_vec);
        uint32_t sel_mask = 0u;
        uint32_t eq_mask = 0u;
        if (v_ok) {
            const uint4 v = scores_u4[vi];
            const uint16_t h[8] = {
                (uint16_t)(v.x & 0xffffu), (uint16_t)(v.x >> 16),
                (uint16_t)(v.y & 0xffffu), (uint16_t)(v.y >> 16),
                (uint16_t)(v.z & 0xffffu), (uint16_t)(v.z >> 16),
                (uint16_t)(v.w & 0xffffu), (uint16_t)(v.w >> 16),
            };
            if (tie_mode == 1) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (h[j] >= cut_u16) sel_mask |= (1u << j);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (h[j] > cut_u16) sel_mask |= (1u << j);
                    else if (tie_mode >= 2 && h[j] == cut_u16) eq_mask |= (1u << j);
                }
            }
        }
        const int base_b = vi << 3;
        const int sel_lim = (tie_mode <= 1) ? keep_blocks : above;
        emit_mask8(base_b, sel_mask, s_sel, &s_cnt, sel_lim);
        if (tie_mode == 2) {
            emit_mask8(base_b, eq_mask, s_ties, &s_tie_cnt, 512);
        } else if (tie_mode == 3 && tie_rem > 0) {
            emit_ties_det(base_b, eq_mask, tie_rem, tie_taken);
            if (above == 0 && tie_rem == 0) break;
        }
    }

    if (tail_start < n_blocks && !(tie_mode == 3 && above == 0 && tie_rem == 0)) {
        const int b = tail_start + tid;
        const bool ok = (b < n_blocks);
        uint32_t sel_mask = 0u;
        uint32_t eq_mask = 0u;
        if (ok) {
            const uint16_t hb = idx_scores[b];
            if (tie_mode == 1) {
                if (hb >= cut_u16) sel_mask = 1u;
            } else {
                if (hb > cut_u16) sel_mask = 1u;
                else if (tie_mode >= 2 && hb == cut_u16) eq_mask = 1u;
            }
        }
        const int sel_lim = (tie_mode <= 1) ? keep_blocks : above;
        emit_mask8(b, sel_mask, s_sel, &s_cnt, sel_lim);
        if (tie_mode == 2) {
            emit_mask8(b, eq_mask, s_ties, &s_tie_cnt, 512);
        } else if (tie_mode == 3 && tie_rem > 0) {
            emit_ties_det(b, eq_mask, tie_rem, tie_taken);
        }
    }
    __syncthreads();

    int total_sel = 0;
    if (tie_mode <= 1) {
        total_sel = min(s_cnt, keep_blocks);
    } else if (tie_mode == 2) {
        const int n_ties = min(s_tie_cnt, 512);
        for (int i = tid; i < 512; i += 256) {
            if (i >= n_ties) s_ties[i] = 0x7fffffff;
        }
        __syncthreads();
        qsa_bitonic_sort_smem(s_ties, 512, tid);
        const int base_t = min(s_cnt, above);
        const int take_t = min(tie_budget, n_ties);
        for (int i = tid; i < take_t; i += 256) {
            if (base_t + i < keep_blocks) {
                s_sel[base_t + i] = s_ties[i];
            }
        }
        __syncthreads();
        total_sel = min(base_t + take_t, keep_blocks);
    } else {
        // tie_mode == 3: s_sel[0..above-1] holds >cut_u16, s_sel[above..above+tie_taken-1] holds ties.
        total_sel = min(above + tie_taken, keep_blocks);
    }

    // Deterministic ascending sort of selected block IDs -> bit-exact CUDA Graph replay + L2 locality!
    const int sort_n = (keep_blocks <= 256) ? 256 : 512;
    for (int i = tid; i < sort_n; i += 256) {
        if (i >= total_sel) s_sel[i] = 0x7fffffff;
    }
    __syncthreads();
    qsa_bitonic_sort_smem(s_sel, sort_n, tid);

    for (int i = tid; i < total_sel; i += 256) {
        sel_blocks[i] = s_sel[i];
    }
    if (tid == 0) {
        *sel_cnt_out = total_sel;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

template <int SPLIT_K, bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_decode_splitk_gqa8_batch_kernel(
    const float* __restrict__ q,
    const QsaBatchSlot* __restrict__ slots,
    uint8_t* __restrict__ scratch_base,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int hk = blockIdx.x;
    const int sk = blockIdx.y;
    const int r = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = hk * 8 + warp;
    const float scale = rsqrtf(256.0f);

    uint8_t* rbase = scratch_base + (size_t)r * QSA_ROW_SCRATCH;
    float* part_o = reinterpret_cast<float*>(rbase);
    float* part_m = reinterpret_cast<float*>(rbase + QSA_OFF_PART_M);
    float* part_l = reinterpret_cast<float*>(rbase + QSA_OFF_PART_L);
    const int32_t* sel_blocks = reinterpret_cast<const int32_t*>(rbase + QSA_OFF_SEL_BLK);
    const int32_t* sel_cnt_ptr = reinterpret_cast<const int32_t*>(rbase + QSA_OFF_SEL_CNT);

    barbatos_pdl_wait();
    const QsaBatchSlot sl = slots[r];
    const uint8_t* k_cache = reinterpret_cast<const uint8_t*>(sl.k_cache);
    const uint8_t* v_cache = reinterpret_cast<const uint8_t*>(sl.v_cache);
    const uint8_t* k_scl = reinterpret_cast<const uint8_t*>(sl.k_scl);
    const uint8_t* v_scl = reinterpret_cast<const uint8_t*>(sl.v_scl);
    const int32_t pos = pos_dev[r];
    const int32_t seq_len = pos + 1;

    const bool is_sparse = (seq_len > budget);
    const int local_start = is_sparse ? ((seq_len - (budget / 2)) & ~3) : 0;
    const int n_sel = is_sparse ? (*sel_cnt_ptr) : 0;
    const int local_tiles = (pos - local_start + 1 + 3) >> 2;
    const int total_tiles = is_sparse ? (n_sel + local_tiles) : ((seq_len + 3) >> 2);

    const int tile_start = (total_tiles * sk) / SPLIT_K;
    const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;

    if (tile_start >= tile_end) {
        if (lane == 0) {
            part_m[sk * n_head + h] = -INFINITY;
            part_l[sk * n_head + h] = 0.0f;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const size_t q_base = ((size_t)r * n_head + h) * 256;
    float qd[8];
    float od[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qd[i] = q[q_base + lane + i * 32] * scale;
        od[i] = 0.0f;
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;

    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    for (int ti = tile_start; ti < tile_end; ++ti) {
        int t0, n_t;
        if (is_sparse && ti < n_sel) {
            t0 = sel_blocks[ti] << 2;
            n_t = 4;
        } else {
            t0 = local_start + ((ti - n_sel) << 2);
            n_t = min(4, pos - t0 + 1);
        }
        const int ld_u = tid >> 6;
        const int ld_c = (tid & 63) << 2;
        if (ld_u < n_t) {
            if (NVFP4) {
                nvfp4_load4_kv_warp(
                    k_cache, k_scl, v_cache, v_scl, t0 + ld_u, hk, n_head_kv, ld_c,
                    reinterpret_cast<float4*>(&s_k[ld_u][ld_c]),
                    reinterpret_cast<float4*>(&s_v[ld_u][ld_c]));
            } else {
                const size_t kv_base = ((size_t)(t0 + ld_u) * n_head_kv + hk) * 256 + ld_c;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
                const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
                const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
                const float2 vf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 & 0xffffu)));
                const float2 vf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 >> 16)));
                *reinterpret_cast<float4*>(&s_k[ld_u][ld_c]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[ld_u][ld_c]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();
        for (int u = 0; u < n_t; ++u) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(qd[i], s_k[u][lane + i * 32], dot);
            }
            const float score = warp_sum_qsa(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float p = __expf(score - m_new);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                od[i] = fmaf(p, s_v[u][lane + i * 32], od[i] * alpha);
            }
            l_run = l_run * alpha + p;
            m_run = m_new;
        }
        __syncthreads();
    }

    const size_t out_off = ((size_t)sk * n_head + h) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        part_o[out_off + lane + i * 32] = od[i];
    }
    if (lane == 0) {
        part_m[sk * n_head + h] = m_run;
        part_l[sk * n_head + h] = l_run;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// 1-CTA-per-slot-group sparse block union deduplication for Shared-KV BatchSpec Stage-1 QSA.
// Runs ONCE per `(slot, sub_grp)` (~1.5 us total) instead of redundantly inside all `2 * SPLIT_K` CTAs,
// writing deterministic `((blk << 4) | row_mask)` entries into `r_base`'s scratch tail (`QSA_OFF_UNION_BLK`).
// Grid: (b_slots * groups_per_slot), Block: 256.
template <bool SORTED_SEL>
__global__ void __launch_bounds__(256) qwen4_qsa_batch_union_sparse_kernel(
    uint8_t* __restrict__ scratch_base,
    const int32_t* __restrict__ pos_dev,
    int32_t k_steps,
    int32_t groups_per_slot,
    int32_t budget
) {
    const int grp = blockIdx.x;
    const int slot_idx = grp / groups_per_slot;
    const int sub_grp = grp - slot_idx * groups_per_slot;
    const int r_in_slot = sub_grp * 4;
    const int n_rg = min(4, k_steps - r_in_slot);
    if (n_rg <= 0) return;
    const int r_base = slot_idx * k_steps + r_in_slot;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    barbatos_pdl_wait();
    int32_t min_pos = 0x7fffffff;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            min_pos = min(min_pos, pos_dev[r_base + g]);
        }
    }
    if ((min_pos + 1) <= budget) {
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_sel[4][512]; // 8 KiB
    __shared__ int32_t s_w_cnt[8];

    int n_sel_g[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            uint8_t* rb = barbatos_pdl_coherent(scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH);
            const int32_t* sel_ptr = reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_BLK);
            const int ns = min(512, max(0, *reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_CNT)));
            n_sel_g[g] = ns;
            for (int i = tid; i < ns; i += 256) {
                s_sel[g][i] = sel_ptr[i];
            }
            if constexpr (!SORTED_SEL) {
                for (int i = ns + tid; i < 512; i += 256) {
                    s_sel[g][i] = 0x7fffffff;
                }
            }
        } else {
            n_sel_g[g] = 0;
        }
    }
    __syncthreads();

    if constexpr (!SORTED_SEL) {
        for (int g = 0; g < n_rg; ++g) {
            if (n_sel_g[g] > 1) {
                qsa_bitonic_sort_smem(s_sel[g], 512, tid);
            }
        }
    }

    auto smem_bsearch = [&](int g_idx, int32_t key) -> bool {
        int lo = 0;
        int hi = n_sel_g[g_idx];
        const int32_t* arr = s_sel[g_idx];
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (arr[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        return (lo < n_sel_g[g_idx] && arr[lo] == key);
    };

    uint8_t* dst_rb = scratch_base + (size_t)r_base * QSA_ROW_SCRATCH;
    uint32_t* u_blks_out = reinterpret_cast<uint32_t*>(dst_rb + QSA_OFF_UNION_BLK);
    int32_t* u_cnt_out = reinterpret_cast<int32_t*>(dst_rb + QSA_OFF_UNION_CNT);

    int n_unique = 0;
    const uint32_t lane_lt = (1u << lane) - 1u;
    for (int g = 0; g < n_rg; ++g) {
        const int ns = n_sel_g[g];
        for (int base_i = 0; base_i < ns; base_i += 256) {
            const int i = base_i + tid;
            bool emit = false;
            uint32_t packed = 0u;
            if (i < ns) {
                const int32_t blk = s_sel[g][i];
                bool seen_earlier = false;
                for (int gp = 0; gp < g; ++gp) {
                    if (smem_bsearch(gp, blk)) {
                        seen_earlier = true;
                        break;
                    }
                }
                if (!seen_earlier) {
                    emit = true;
                    uint32_t mask = (1u << g);
                    for (int gn = g + 1; gn < n_rg; ++gn) {
                        if (smem_bsearch(gn, blk)) mask |= (1u << gn);
                    }
                    packed = ((uint32_t)blk << 4) | mask;
                }
            }
            const uint32_t ballot = __ballot_sync(0xffffffffu, emit);
            const int w_tot = __popc(ballot);
            const int lane_off = __popc(ballot & lane_lt);
            if (lane == 0) s_w_cnt[warp] = w_tot;
            __syncthreads();
            int w_off = 0;
            int chunk_tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_w_cnt[w];
                chunk_tot += s_w_cnt[w];
            }
            if (emit) {
                u_blks_out[n_unique + w_off + lane_off] = packed;
            }
            n_unique += chunk_tot;
            __syncthreads();
        }
    }
    if (tid == 0) {
        *u_cnt_out = n_unique;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// High-Occupancy Register-Resident Shared-KV BatchSpec Stage-1 QSA kernel (K_GRP in {2, 3, 4}, NVFP4 & FP8 KV):
//   - Only 8 KiB SMEM (`s_k[4][256]` + `s_v[4][256]`) -> matches legacy SM occupancy!
//   - Keeps `qd[K_GRP][8]` and `od[K_GRP][8]` in registers (zero SMEM Q reads!).
//   - Loads each KV token's `kv[8]` and `vv[8]` ONCE from SMEM into registers and reuses them
//     across all `K_GRP` verify rows (6x fewer SMEM loads than naive per-row attend!).
//   - Reads pre-deduplicated sparse union `((blk << 4) | mask)` from L2 via `__ldg` (zero per-CTA merge!).
// Grid: (n_head_kv=2, SPLIT_K, b_slots * groups_per_slot), Block: 256.
template <int SPLIT_K, bool NVFP4, int K_GRP>
__global__ void __launch_bounds__(256) qwen4_qsa_decode_splitk_gqa8_batch_multi_kernel(
    const float* __restrict__ q,
    const QsaBatchSlot* __restrict__ slots,
    uint8_t* __restrict__ scratch_base,
    const int32_t* __restrict__ pos_dev,
    int32_t k_steps,
    int32_t groups_per_slot,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int hk = blockIdx.x;
    const int sk = blockIdx.y;
    const int grp = blockIdx.z;
    const int slot_idx = grp / groups_per_slot;
    const int sub_grp = grp - slot_idx * groups_per_slot;
    const int r_in_slot = sub_grp * 4;
    const int n_rg = min(K_GRP, k_steps - r_in_slot);
    if (n_rg <= 0) return;
    const int r_base = slot_idx * k_steps + r_in_slot;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> Q-head in GQA group
    const int lane = tid & 31;
    const int h = hk * 8 + warp;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_k[4][256]; // 4 KiB
    __shared__ float s_v[4][256]; // 4 KiB -> 8 KiB total!

    barbatos_pdl_wait();
    const QsaBatchSlot sl = slots[r_base];
    const uint8_t* k_cache = reinterpret_cast<const uint8_t*>(sl.k_cache);
    const uint8_t* v_cache = reinterpret_cast<const uint8_t*>(sl.v_cache);
    const uint8_t* k_scl = reinterpret_cast<const uint8_t*>(sl.k_scl);
    const uint8_t* v_scl = reinterpret_cast<const uint8_t*>(sl.v_scl);

    int32_t pos_g[K_GRP];
    int32_t min_pos = 0x7fffffff;
    int32_t max_pos = -1;
    float qd[K_GRP][8];
    float od[K_GRP][8];
    float m_run[K_GRP];
    float l_run[K_GRP];
#pragma unroll
    for (int g = 0; g < K_GRP; ++g) {
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
        if (g < n_rg) {
            const int32_t p = pos_dev[r_base + g];
            pos_g[g] = p;
            min_pos = min(min_pos, p);
            max_pos = max(max_pos, p);
            const size_t q_base = ((size_t)(r_base + g) * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qd[g][i] = q[q_base + lane + i * 32] * scale;
                od[g][i] = 0.0f;
            }
        } else {
            pos_g[g] = -1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qd[g][i] = 0.0f;
                od[g][i] = 0.0f;
            }
        }
    }

    auto load_kv_tile = [&](int t0, int n_t) {
        const int ld_u = tid >> 6;        // 0..3
        const int ld_c = (tid & 63) << 2; // 0..252 step 4
        if (ld_u < n_t) {
            if constexpr (NVFP4) {
                nvfp4_load4_kv_warp(
                    k_cache, k_scl, v_cache, v_scl, t0 + ld_u, hk, n_head_kv, ld_c,
                    reinterpret_cast<float4*>(&s_k[ld_u][ld_c]),
                    reinterpret_cast<float4*>(&s_v[ld_u][ld_c]));
            } else {
                const size_t kv_base = ((size_t)(t0 + ld_u) * n_head_kv + hk) * 256 + ld_c;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
                const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
                const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
                const float2 vf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 & 0xffffu)));
                const float2 vf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 >> 16)));
                *reinterpret_cast<float4*>(&s_k[ld_u][ld_c]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[ld_u][ld_c]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();
    };

    // Load s_k[u] and s_v[u] ONCE into registers and reuse across all active rows in `mask`!
    auto attend_mask_u = [&](uint32_t mask, int u) {
        if (!mask) return;
        float kv[8];
        float vv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = s_k[u][lane + i * 32];
            vv[i] = s_v[u][lane + i * 32];
        }
#pragma unroll
        for (int g = 0; g < K_GRP; ++g) {
            if (mask & (1u << g)) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(qd[g][i], kv[i], dot);
                }
                const float score = warp_sum_qsa(dot);
                const float m_new = fmaxf(m_run[g], score);
                const float alpha = __expf(m_run[g] - m_new);
                const float p = __expf(score - m_new);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    od[g][i] = fmaf(p, vv[i], od[g][i] * alpha);
                }
                l_run[g] = l_run[g] * alpha + p;
                m_run[g] = m_new;
            }
        }
    };

    if ((max_pos + 1) <= budget) {
        // Pure Dense mode: all rows share exact KV tiles 0..max_pos with causal mask tok_pos <= pos_g[g].
        const int total_tiles = (max_pos + 1 + 3) >> 2;
        const int tile_start = (total_tiles * sk) / SPLIT_K;
        const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = tile_start; ti < tile_end; ++ti) {
            const int t0 = ti << 2;
            const int n_t = min(4, max_pos - t0 + 1);
            load_kv_tile(t0, n_t);
            for (int u = 0; u < n_t; ++u) {
                const int tok_pos = t0 + u;
                uint32_t mask = 0u;
#pragma unroll
                for (int g = 0; g < K_GRP; ++g) {
                    if (g < n_rg && tok_pos <= pos_g[g]) mask |= (1u << g);
                }
                attend_mask_u(mask, u);
            }
            __syncthreads();
        }
    } else if ((min_pos + 1) > budget) {
        // Pure Sparse mode:
        int local_start_g[K_GRP];
        int min_local = 0x7fffffff;
#pragma unroll
        for (int g = 0; g < K_GRP; ++g) {
            if (g < n_rg) {
                const int seq_g = pos_g[g] + 1;
                local_start_g[g] = (seq_g - (budget / 2)) & ~3;
                min_local = min(min_local, local_start_g[g]);
            } else {
                local_start_g[g] = max_pos + 1;
            }
        }
        // Phase A: Shared local window `[min_local .. max_pos]` (K_GRP x KV reuse!).
        const int local_tiles = (max_pos - min_local + 1 + 3) >> 2;
        const int loc_start = (local_tiles * sk) / SPLIT_K;
        const int loc_end = (local_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = loc_start; ti < loc_end; ++ti) {
            const int t0 = min_local + (ti << 2);
            const int n_t = min(4, max_pos - t0 + 1);
            load_kv_tile(t0, n_t);
            for (int u = 0; u < n_t; ++u) {
                const int tok_pos = t0 + u;
                uint32_t mask = 0u;
#pragma unroll
                for (int g = 0; g < K_GRP; ++g) {
                    if (g < n_rg && tok_pos >= local_start_g[g] && tok_pos <= pos_g[g]) {
                        mask |= (1u << g);
                    }
                }
                attend_mask_u(mask, u);
            }
            __syncthreads();
        }

        // Phase B: Deduplicated sparse blocks from pre-computed union in `r_base`'s scratch tail!
        uint8_t* rb0 = barbatos_pdl_coherent(scratch_base + (size_t)r_base * QSA_ROW_SCRATCH);
        const uint32_t* u_blks = reinterpret_cast<const uint32_t*>(rb0 + QSA_OFF_UNION_BLK);
        const int n_unique = *reinterpret_cast<const int32_t*>(rb0 + QSA_OFF_UNION_CNT);
        const int u_start = (n_unique * sk) / SPLIT_K;
        const int u_end = (n_unique * (sk + 1)) / SPLIT_K;
        for (int bi = u_start; bi < u_end; ++bi) {
            const uint32_t packed = __ldg(u_blks + bi);
            const int blk = (int)(packed >> 4);
            const uint32_t mask = packed & 0xfu;
            load_kv_tile(blk << 2, 4);
            for (int u = 0; u < 4; ++u) {
                attend_mask_u(mask, u);
            }
            __syncthreads();
        }
    } else {
        // Rare boundary crossing where some rows <= budget and some > budget: exact per-row loop.
        for (int g = 0; g < n_rg; ++g) {
            const int pos = pos_g[g];
            const int seq_len = pos + 1;
            const bool is_sparse = (seq_len > budget);
            const int local_start = is_sparse ? ((seq_len - (budget / 2)) & ~3) : 0;
            uint8_t* rb = barbatos_pdl_coherent(scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH);
            const int32_t* sel_blocks = reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_BLK);
            const int n_sel = is_sparse ? (*reinterpret_cast<const int32_t*>(rb + QSA_OFF_SEL_CNT)) : 0;
            const int local_tiles = (pos - local_start + 1 + 3) >> 2;
            const int total_tiles = is_sparse ? (n_sel + local_tiles) : ((seq_len + 3) >> 2);
            const int tile_start = (total_tiles * sk) / SPLIT_K;
            const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
            for (int ti = tile_start; ti < tile_end; ++ti) {
                int t0, n_t;
                if (is_sparse && ti < n_sel) {
                    t0 = sel_blocks[ti] << 2;
                    n_t = 4;
                } else {
                    t0 = local_start + ((ti - n_sel) << 2);
                    n_t = min(4, pos - t0 + 1);
                }
                load_kv_tile(t0, n_t);
                for (int u = 0; u < n_t; ++u) attend_mask_u(1u << g, u);
                __syncthreads();
            }
        }
    }

    // Write split-K partial outputs for each row in this group
#pragma unroll
    for (int g = 0; g < K_GRP; ++g) {
        if (g < n_rg) {
            uint8_t* rb = scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH;
            float* part_o = reinterpret_cast<float*>(rb);
            float* part_m = reinterpret_cast<float*>(rb + QSA_OFF_PART_M);
            float* part_l = reinterpret_cast<float*>(rb + QSA_OFF_PART_L);
            const size_t out_off = ((size_t)sk * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part_o[out_off + lane + i * 32] = od[g][i];
            }
            if (lane == 0) {
                part_m[sk * n_head + h] = m_run[g];
                part_l[sk * n_head + h] = l_run[g];
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Blackwell FP16 Tensor Core Prefill FlashAttention for QSA (BQ=16, BK=16, D=256)
// Exact causal attention when (pos_start + rows) <= budget: 16x fewer KV reads + FP16 MMA!
// Grid: (n_head, (rows + 15) / 16), Block: 128 (4 warps split D=256 -> 64 dims/warp!)
// ============================================================================
__device__ __forceinline__ uint32_t qsa_h2_u32(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void qsa_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ __half2 qsa_u32_to_h2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, 4);
    return h;
}

// Load 8 contiguous elements (d8 .. d8+7) of K OR V into FP16 SMEM using 8B FP8 (uint2)
// or native 4B asymmetric 4-bit KV (8 nibbles + packed [min_fp8, scale_fp8]) via IEEE 0x6400 trick.
template <bool NVFP4>
__device__ __forceinline__ void qsa_load_half_8elems(
    const uint8_t* __restrict__ cache,
    const uint8_t* __restrict__ scl,
    int tok_pos,
    int hk,
    int n_head_kv,
    int d8,
    __half* dst
) {
    if constexpr (!NVFP4) {
        const size_t kv_base = ((size_t)tok_pos * n_head_kv + hk) * 256 + d8;
        const uint2 u8 = __ldg(reinterpret_cast<const uint2*>(&cache[kv_base]));
        *reinterpret_cast<__half2*>(dst    ) = fp8x2_e4m3_to_half2((uint16_t)(u8.x & 0xffffu));
        *reinterpret_cast<__half2*>(dst + 2) = fp8x2_e4m3_to_half2((uint16_t)(u8.x >> 16));
        *reinterpret_cast<__half2*>(dst + 4) = fp8x2_e4m3_to_half2((uint16_t)(u8.y & 0xffffu));
        *reinterpret_cast<__half2*>(dst + 6) = fp8x2_e4m3_to_half2((uint16_t)(u8.y >> 16));
    } else {
        const size_t row_id = (size_t)tok_pos * n_head_kv + hk;
        const size_t p_off = row_id * 128 + (d8 >> 1);
        const size_t s_off = row_id * 32 + ((d8 >> 4) << 1);
        const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(&cache[p_off]));
        const uint16_t m = __ldg(reinterpret_cast<const uint16_t*>(&scl[s_off]));
        const __half2 ms = fp8x2_e4m3_to_half2(m);
        const __half2 mn = __low2half2(ms);
        const __half2 sc = __high2half2(ms);
        const __half2 k1024 = qsa_u32_to_h2(0x64006400u);
        auto dec2 = [&](int sh) -> __half2 {
            const uint32_t lo = (p >> sh) & 0xfu;
            const uint32_t hi = (p >> (sh + 4)) & 0xfu;
            const __half2 c = __hsub2(qsa_u32_to_h2(0x64006400u | lo | (hi << 16)), k1024);
            return __hfma2(c, sc, mn);
        };
        *reinterpret_cast<__half2*>(dst    ) = dec2(0);
        *reinterpret_cast<__half2*>(dst + 2) = dec2(8);
        *reinterpret_cast<__half2*>(dst + 4) = dec2(16);
        *reinterpret_cast<__half2*>(dst + 6) = dec2(24);
    }
}

// Load 8 contiguous K/V elements (d8 .. d8+7) into FP16 SMEM using 8B FP8 (uint2)
// or native 4B asymmetric 4-bit KV (8 nibbles + packed [min_fp8, scale_fp8]) via
// the exact IEEE FP16 0x6400 (1024.0h) trick (zero __uint2half_rn, 1.60x less DRAM!).
template <bool NVFP4>
__device__ __forceinline__ void qsa_load_kv_8elems(
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    int tok_pos,
    int hk,
    int n_head_kv,
    int d8,
    __half* dst_k,
    __half* dst_v
) {
    qsa_load_half_8elems<NVFP4>(k_cache, k_scl, tok_pos, hk, n_head_kv, d8, dst_k);
    qsa_load_half_8elems<NVFP4>(v_cache, v_scl, tok_pos, hk, n_head_kv, d8, dst_v);
}

template <bool NVFP4>
__global__ void __launch_bounds__(128, 3) qwen4_qsa_prefill_exact_mma_kernel(
    const float* __restrict__ q,          // [rows, n_head * 256]
    const float* __restrict__ gate,       // [rows, n_head * 256]
    const uint8_t* __restrict__ k_cache,  // FP8 [max_ctx, n_head_kv*256] or NVFP4 [max_ctx, n_head_kv*128]
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,    // NVFP4 [max_ctx, n_head_kv*32] (unused when !NVFP4)
    const uint8_t* __restrict__ v_scl,
    float* __restrict__ out,              // [rows, n_head * 256]
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv
) {
    const int h = blockIdx.x;
    const int q_blk = blockIdx.y;
    const int r0 = q_blk * 16;
    if (h >= n_head || r0 >= rows) return;
    const int hk = h / (n_head / n_head_kv);
    const int n_q = min(16, rows - r0);
    const int max_pos = pos_start + r0 + n_q - 1;
    const float scale = rsqrtf(256.0f);

    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;    // 0..3 -> owns d_base = warp*64 .. +63
    const int lane = tid & 31;    // 0..31
    const int grp = lane >> 2;    // 0..7
    const int t4 = lane & 3;      // 0..3

    __shared__ __half s_q[16][264];    // 8,448 B (padded for bank-conflict-free LDS)
    __shared__ __half s_k[16][264];    // 8,448 B
    __shared__ __half s_v[16][264];    // 8,448 B
    __shared__ float s_part[4][16][16];// 4,096 B (4 warps split-D partial QK^T)
    __shared__ __half s_p[16][24];     //   768 B (softmax weights P[16, 16] FP16)
    __shared__ float s_m[16];          //    64 B
    __shared__ float s_l[16];          //    64 B
    __shared__ float s_alpha[16];      //    64 B

    for (int idx = tid; idx < 16 * 256; idx += 128) {
        const int qi = idx >> 8;
        const int d = idx & 255;
        float qv = 0.0f;
        if (qi < n_q) {
            qv = q[((size_t)(r0 + qi) * n_head + h) * 256 + d] * scale;
        }
        s_q[qi][d] = __float2half(qv);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    const int d_warp = warp * 64;

    for (int t0 = 0; t0 <= max_pos; t0 += 16) {
        const int n_k = min(16, max_pos - t0 + 1);
#pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_kv_8elems<NVFP4>(
                    k_cache, v_cache, k_scl, v_scl, t0 + ki, hk, n_head_kv, d8,
                    &s_k[ki][d8], &s_v[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_k[ki][d8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_v[ki][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kd = d_warp + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2 + 8]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[grp    ][kd + t4 * 2    ]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[grp    ][kd + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc0[0], sc0[1], sc0[2], sc0[3], a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[grp + 8][kd + t4 * 2    ]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[grp + 8][kd + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc1[0], sc1[1], sc1[2], sc1[3], a0, a1, a2, a3, b10, b11);
        }
        s_part[warp][grp    ][t4 * 2    ] = sc0[0];
        s_part[warp][grp    ][t4 * 2 + 1] = sc0[1];
        s_part[warp][grp + 8][t4 * 2    ] = sc0[2];
        s_part[warp][grp + 8][t4 * 2 + 1] = sc0[3];
        s_part[warp][grp    ][8 + t4 * 2    ] = sc1[0];
        s_part[warp][grp    ][8 + t4 * 2 + 1] = sc1[1];
        s_part[warp][grp + 8][8 + t4 * 2    ] = sc1[2];
        s_part[warp][grp + 8][8 + t4 * 2 + 1] = sc1[3];
        __syncthreads();

        for (int ri = 0; ri < 4; ++ri) {
            const int qi = warp * 4 + ri;
            const int q_pos = pos_start + r0 + qi;
            const int k_pos = t0 + lane;
            float s_val = -INFINITY;
            if (lane < 16 && qi < n_q && k_pos <= q_pos) {
                s_val = s_part[0][qi][lane] + s_part[1][qi][lane]
                      + s_part[2][qi][lane] + s_part[3][qi][lane];
            }
            float row_max = warp_max_qsa(s_val);
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = (m_new > -INFINITY) ? __expf(m_old - m_new) : 1.0f;
            const float p = (lane < 16 && s_val > -INFINITY) ? __expf(s_val - m_new) : 0.0f;
            const float p_sum = warp_sum_qsa(p);
            if (lane < 16) {
                s_p[qi][lane] = __float2half(p);
            }
            if (lane == 0) {
                s_alpha[qi] = alpha;
                s_m[qi] = m_new;
                s_l[qi] = s_l[qi] * alpha + p_sum;
            }
        }
        __syncthreads();

        const float al0 = s_alpha[grp];
        const float al1 = s_alpha[grp + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2    ]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2    ]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 8]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            const int vn = d_warp + nt * 8 + grp;
            const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_v[t4 * 2    ][vn], s_v[t4 * 2 + 1][vn]));
            const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_v[t4 * 2 + 8][vn], s_v[t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const float inv_l0 = (s_l[grp] > 0.0f) ? (1.0f / s_l[grp]) : 0.0f;
    const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
    const int qr0 = r0 + grp;
    const int qr1 = r0 + grp + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dc0 = d_warp + nt * 8 + t4 * 2;
        const int dc1 = dc0 + 1;
        if (qr0 < rows) {
            const size_t ob = ((size_t)qr0 * n_head + h) * 256;
            out[ob + dc0] = (o_acc[nt][0] * inv_l0) * sigmoid_qsa(gate[ob + dc0]);
            out[ob + dc1] = (o_acc[nt][1] * inv_l0) * sigmoid_qsa(gate[ob + dc1]);
        }
        if (qr1 < rows) {
            const size_t ob = ((size_t)qr1 * n_head + h) * 256;
            out[ob + dc0] = (o_acc[nt][2] * inv_l1) * sigmoid_qsa(gate[ob + dc0]);
            out[ob + dc1] = (o_acc[nt][3] * inv_l1) * sigmoid_qsa(gate[ob + dc1]);
        }
    }
}

// Stage 1 of 2-stage sparse prefill: 16-query-row shared FP16 MMA over the contiguous local window
// [local_start(q_pos) .. q_pos] (16x less local KV DRAM reads + 100% Tensor Core fill!).
// Writes unnormalized O_loc to `out_raw` and (m_loc, l_loc) to `ml_loc` [rows, n_head, 2].
template <bool NVFP4>
__global__ void __launch_bounds__(128, 3) qwen4_qsa_prefill_local_mma_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    float* __restrict__ out_raw,
    float* __restrict__ ml_loc,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int h = blockIdx.x;
    const int r0 = blockIdx.y * 16;
    if (h >= n_head || r0 >= rows) return;
    const int hk = h / (n_head / n_head_kv);
    const int n_q = min(16, rows - r0);
    const int min_q_pos = pos_start + r0;
    const int max_q_pos = pos_start + r0 + n_q - 1;
    const int t_begin = (min_q_pos + 1 <= budget) ? 0 : (((min_q_pos + 1) - (budget / 2)) & ~3);
    const float scale = rsqrtf(256.0f);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ __half s_q[16][264];
    __shared__ __half s_k[16][264];
    __shared__ __half s_v[16][264];
    __shared__ float s_part[4][16][16];
    __shared__ __half s_p[16][24];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    for (int idx = tid; idx < 16 * 256; idx += 128) {
        const int qi = idx >> 8;
        const int d = idx & 255;
        const float qv = (qi < n_q) ? (q[((size_t)(r0 + qi) * n_head + h) * 256 + d] * scale) : 0.0f;
        s_q[qi][d] = __float2half(qv);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    const int d_warp = warp * 64;

    for (int t0 = t_begin; t0 <= max_q_pos; t0 += 16) {
        const int n_k = min(16, max_q_pos - t0 + 1);
#pragma unroll
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_kv_8elems<NVFP4>(
                    k_cache, v_cache, k_scl, v_scl, t0 + ki, hk, n_head_kv, d8,
                    &s_k[ki][d8], &s_v[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_k[ki][d8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_v[ki][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kd = d_warp + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2 + 8]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[grp    ][kd + t4 * 2    ]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[grp    ][kd + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc0[0], sc0[1], sc0[2], sc0[3], a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[grp + 8][kd + t4 * 2    ]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[grp + 8][kd + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc1[0], sc1[1], sc1[2], sc1[3], a0, a1, a2, a3, b10, b11);
        }
        s_part[warp][grp    ][t4 * 2    ] = sc0[0];
        s_part[warp][grp    ][t4 * 2 + 1] = sc0[1];
        s_part[warp][grp + 8][t4 * 2    ] = sc0[2];
        s_part[warp][grp + 8][t4 * 2 + 1] = sc0[3];
        s_part[warp][grp    ][8 + t4 * 2    ] = sc1[0];
        s_part[warp][grp    ][8 + t4 * 2 + 1] = sc1[1];
        s_part[warp][grp + 8][8 + t4 * 2    ] = sc1[2];
        s_part[warp][grp + 8][8 + t4 * 2 + 1] = sc1[3];
        __syncthreads();

        for (int ri = 0; ri < 4; ++ri) {
            const int qi = warp * 4 + ri;
            const int q_pos = pos_start + r0 + qi;
            const int q_loc_start = (q_pos + 1 <= budget) ? 0 : (((q_pos + 1) - (budget / 2)) & ~3);
            const int k_pos = t0 + lane;
            float s_val = -INFINITY;
            if (lane < n_k && qi < n_q && k_pos >= q_loc_start && k_pos <= q_pos) {
                s_val = s_part[0][qi][lane] + s_part[1][qi][lane]
                      + s_part[2][qi][lane] + s_part[3][qi][lane];
            }
            float row_max = warp_max_qsa(s_val);
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.0f;
            const float p = (lane < n_k && s_val > -INFINITY) ? __expf(s_val - m_new) : 0.0f;
            const float p_sum = warp_sum_qsa(p);
            if (lane < 16) s_p[qi][lane] = __float2half(p);
            if (lane == 0) {
                s_alpha[qi] = alpha;
                s_m[qi] = m_new;
                s_l[qi] = s_l[qi] * alpha + p_sum;
            }
        }
        __syncthreads();

        const float al0 = s_alpha[grp];
        const float al1 = s_alpha[grp + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2    ]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2    ]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 8]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            const int vn = d_warp + nt * 8 + grp;
            const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_v[t4 * 2    ][vn], s_v[t4 * 2 + 1][vn]));
            const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_v[t4 * 2 + 8][vn], s_v[t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const int qr0 = r0 + grp;
    const int qr1 = r0 + grp + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dc0 = d_warp + nt * 8 + t4 * 2;
        if (qr0 < rows) {
            const size_t ob = ((size_t)qr0 * n_head + h) * 256;
            out_raw[ob + dc0    ] = o_acc[nt][0];
            out_raw[ob + dc0 + 1] = o_acc[nt][1];
        }
        if (qr1 < rows) {
            const size_t ob = ((size_t)qr1 * n_head + h) * 256;
            out_raw[ob + dc0    ] = o_acc[nt][2];
            out_raw[ob + dc0 + 1] = o_acc[nt][3];
        }
    }
    if (tid < n_q) {
        const size_t mb = ((size_t)(r0 + tid) * n_head + h) * 2;
        ml_loc[mb + 0] = s_m[tid];
        ml_loc[mb + 1] = s_l[tid];
    }
}

// GQA-8 Shared-KV BK=32 Exact Prefill FlashAttention (2 Q-rows x 8 Q-heads = 16 Q vectors per CTA):
// 8x fewer KV HBM reads & dequants, 2x fewer barriers/softmax rescales, full 32-lane warp softmax,
// and K/V reuse the same 16.9 KiB SMEM staging buffer (total 35 KiB SMEM -> 2 CTAs/SM!).
template <bool NVFP4>
__global__ void __launch_bounds__(128, 2) qwen4_qsa_prefill_exact_gqa8_bk32_mma_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    float* __restrict__ out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    const QsaBatchSlot* __restrict__ slot_dev,
    const int32_t* __restrict__ pos_dev
) {
    if (slot_dev != nullptr) {
        k_cache = reinterpret_cast<const uint8_t*>(slot_dev->k_cache);
        v_cache = reinterpret_cast<const uint8_t*>(slot_dev->v_cache);
        k_scl = reinterpret_cast<const uint8_t*>(slot_dev->k_scl);
        v_scl = reinterpret_cast<const uint8_t*>(slot_dev->v_scl);
    }
    if (pos_dev != nullptr) pos_start = *pos_dev;
    const int hk = blockIdx.x;
    const int r0 = blockIdx.y * 2;
    if (hk >= n_head_kv || r0 >= rows) return;
    const int n_r = min(2, rows - r0);
    const int max_pos = pos_start + r0 + n_r - 1;
    const float scale = rsqrtf(256.0f);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ __half s_q[16][264];
    __shared__ __half s_kv[32][264];
    __shared__ float s_part[4][16][32];
    __shared__ __half s_p[16][40];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    barbatos_pdl_wait();
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qi = idx >> 6;
        const int ri = qi >> 3;
        const int qh = qi & 7;
        const int d4 = (idx & 63) << 2;
        if (ri < n_r) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q[((size_t)(r0 + ri) * n_head + (hk * 8 + qh)) * 256 + d4]);
            *reinterpret_cast<__half2*>(&s_q[qi][d4    ]) = __floats2half2_rn(qv.x * scale, qv.y * scale);
            *reinterpret_cast<__half2*>(&s_q[qi][d4 + 2]) = __floats2half2_rn(qv.z * scale, qv.w * scale);
        } else {
            *reinterpret_cast<uint2*>(&s_q[qi][d4]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    const int d_warp = warp * 64;

    for (int t0 = 0; t0 <= max_pos; t0 += 32) {
        const int n_k = min(32, max_pos - t0 + 1);
#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_half_8elems<NVFP4>(k_cache, k_scl, t0 + ki, hk, n_head_kv, d8, &s_kv[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kd = d_warp + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2 + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2    ]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2 + 8]);
                qsa_mma_m16n8k16_f16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_part[warp][grp    ][nt * 8 + t4 * 2    ] = sc[nt][0];
            s_part[warp][grp    ][nt * 8 + t4 * 2 + 1] = sc[nt][1];
            s_part[warp][grp + 8][nt * 8 + t4 * 2    ] = sc[nt][2];
            s_part[warp][grp + 8][nt * 8 + t4 * 2 + 1] = sc[nt][3];
        }
        __syncthreads();

        for (int ri_w = 0; ri_w < 4; ++ri_w) {
            const int qi = warp * 4 + ri_w;
            const int q_ri = qi >> 3;
            const int q_pos = pos_start + r0 + q_ri;
            const int k_pos = t0 + lane;
            float s_val = -INFINITY;
            if (lane < n_k && q_ri < n_r && k_pos <= q_pos) {
                s_val = s_part[0][qi][lane] + s_part[1][qi][lane]
                      + s_part[2][qi][lane] + s_part[3][qi][lane];
            }
            const float row_max = warp_max_qsa(s_val);
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.0f;
            const float p = (lane < n_k && s_val > -INFINITY) ? __expf(s_val - m_new) : 0.0f;
            const float p_sum = warp_sum_qsa(p);
            s_p[qi][lane] = __float2half(p);
            if (lane == 0) {
                s_alpha[qi] = alpha;
                s_m[qi] = m_new;
                s_l[qi] = s_l[qi] * alpha + p_sum;
            }
        }

        // Load V into s_kv in the same phase (s_kv K data is dead after the previous sync)
#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_half_8elems<NVFP4>(v_cache, v_scl, t0 + ki, hk, n_head_kv, d8, &s_kv[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const float al0 = s_alpha[grp];
        const float al1 = s_alpha[grp + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2     ]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2     ]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 +  8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 +  8]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 16]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 16]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 24]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 24]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            const int vn = d_warp + nt * 8 + grp;
            const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2    ][vn], s_kv[     t4 * 2 + 1][vn]));
            const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2 + 8][vn], s_kv[     t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
            const uint32_t vb2 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2    ][vn], s_kv[16 + t4 * 2 + 1][vn]));
            const uint32_t vb3 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2 + 8][vn], s_kv[16 + t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pb0, pb1, pb2, pb3, vb2, vb3);
        }
        __syncthreads();
    }

    const float inv_l0 = (s_l[grp] > 0.0f) ? (1.0f / s_l[grp]) : 0.0f;
    const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
    const int h = hk * 8 + grp;
    const size_t ob0 = ((size_t)r0 * n_head + h) * 256;
    const size_t ob1 = ((size_t)(r0 + 1) * n_head + h) * 256;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dc0 = d_warp + nt * 8 + t4 * 2;
        const int dc1 = dc0 + 1;
        out[ob0 + dc0] = (o_acc[nt][0] * inv_l0) * sigmoid_qsa(gate[ob0 + dc0]);
        out[ob0 + dc1] = (o_acc[nt][1] * inv_l0) * sigmoid_qsa(gate[ob0 + dc1]);
        if (n_r > 1) {
            out[ob1 + dc0] = (o_acc[nt][2] * inv_l1) * sigmoid_qsa(gate[ob1 + dc0]);
            out[ob1 + dc1] = (o_acc[nt][3] * inv_l1) * sigmoid_qsa(gate[ob1 + dc1]);
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// GQA-8 Shared-KV BK=32 Stage 1 Local Prefill FlashAttention (2 Q-rows x 8 Q-heads = 16 Q vectors per CTA)
template <bool NVFP4>
__global__ void __launch_bounds__(128, 2) qwen4_qsa_prefill_local_gqa8_bk32_mma_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    float* __restrict__ out_raw,
    float* __restrict__ ml_loc,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    const QsaBatchSlot* __restrict__ slot_dev,
    const int32_t* __restrict__ pos_dev
) {
    if (slot_dev != nullptr) {
        k_cache = reinterpret_cast<const uint8_t*>(slot_dev->k_cache);
        v_cache = reinterpret_cast<const uint8_t*>(slot_dev->v_cache);
        k_scl = reinterpret_cast<const uint8_t*>(slot_dev->k_scl);
        v_scl = reinterpret_cast<const uint8_t*>(slot_dev->v_scl);
    }
    if (pos_dev != nullptr) pos_start = *pos_dev;
    const int hk = blockIdx.x;
    const int r0 = blockIdx.y * 2;
    if (hk >= n_head_kv || r0 >= rows) return;
    const int n_r = min(2, rows - r0);
    const int min_q_pos = pos_start + r0;
    const int max_q_pos = pos_start + r0 + n_r - 1;
    const int t_begin = (min_q_pos + 1 <= budget) ? 0 : (((min_q_pos + 1) - (budget / 2)) & ~3);
    const float scale = rsqrtf(256.0f);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ __half s_q[16][264];
    __shared__ __half s_kv[32][264];
    __shared__ float s_part[4][16][32];
    __shared__ __half s_p[16][40];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    barbatos_pdl_wait();
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int qi = idx >> 6;
        const int ri = qi >> 3;
        const int qh = qi & 7;
        const int d4 = (idx & 63) << 2;
        if (ri < n_r) {
            const float4 qv = *reinterpret_cast<const float4*>(
                &q[((size_t)(r0 + ri) * n_head + (hk * 8 + qh)) * 256 + d4]);
            *reinterpret_cast<__half2*>(&s_q[qi][d4    ]) = __floats2half2_rn(qv.x * scale, qv.y * scale);
            *reinterpret_cast<__half2*>(&s_q[qi][d4 + 2]) = __floats2half2_rn(qv.z * scale, qv.w * scale);
        } else {
            *reinterpret_cast<uint2*>(&s_q[qi][d4]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    const int d_warp = warp * 64;

    for (int t0 = t_begin; t0 <= max_q_pos; t0 += 32) {
        const int n_k = min(32, max_q_pos - t0 + 1);
#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_half_8elems<NVFP4>(k_cache, k_scl, t0 + ki, hk, n_head_kv, d8, &s_kv[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kd = d_warp + ks;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2 + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2    ]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2 + 8]);
                qsa_mma_m16n8k16_f16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_part[warp][grp    ][nt * 8 + t4 * 2    ] = sc[nt][0];
            s_part[warp][grp    ][nt * 8 + t4 * 2 + 1] = sc[nt][1];
            s_part[warp][grp + 8][nt * 8 + t4 * 2    ] = sc[nt][2];
            s_part[warp][grp + 8][nt * 8 + t4 * 2 + 1] = sc[nt][3];
        }
        __syncthreads();

        for (int ri_w = 0; ri_w < 4; ++ri_w) {
            const int qi = warp * 4 + ri_w;
            const int q_ri = qi >> 3;
            const int q_pos = pos_start + r0 + q_ri;
            const int q_loc_start = (q_pos + 1 <= budget) ? 0 : (((q_pos + 1) - (budget / 2)) & ~3);
            const int k_pos = t0 + lane;
            float s_val = -INFINITY;
            if (lane < n_k && q_ri < n_r && k_pos >= q_loc_start && k_pos <= q_pos) {
                s_val = s_part[0][qi][lane] + s_part[1][qi][lane]
                      + s_part[2][qi][lane] + s_part[3][qi][lane];
            }
            const float row_max = warp_max_qsa(s_val);
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.0f;
            const float p = (lane < n_k && s_val > -INFINITY) ? __expf(s_val - m_new) : 0.0f;
            const float p_sum = warp_sum_qsa(p);
            s_p[qi][lane] = __float2half(p);
            if (lane == 0) {
                s_alpha[qi] = alpha;
                s_m[qi] = m_new;
                s_l[qi] = s_l[qi] * alpha + p_sum;
            }
        }

#pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            const int ki = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (ki < n_k) {
                qsa_load_half_8elems<NVFP4>(v_cache, v_scl, t0 + ki, hk, n_head_kv, d8, &s_kv[ki][d8]);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const float al0 = s_alpha[grp];
        const float al1 = s_alpha[grp + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2     ]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2     ]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 +  8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 +  8]);
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 16]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 16]);
        const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&s_p[grp    ][t4 * 2 + 24]);
        const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][t4 * 2 + 24]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            const int vn = d_warp + nt * 8 + grp;
            const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2    ][vn], s_kv[     t4 * 2 + 1][vn]));
            const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2 + 8][vn], s_kv[     t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
            const uint32_t vb2 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2    ][vn], s_kv[16 + t4 * 2 + 1][vn]));
            const uint32_t vb3 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2 + 8][vn], s_kv[16 + t4 * 2 + 9][vn]));
            qsa_mma_m16n8k16_f16(
                o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                pb0, pb1, pb2, pb3, vb2, vb3);
        }
        __syncthreads();
    }

    const int h = hk * 8 + grp;
    const size_t ob0 = ((size_t)r0 * n_head + h) * 256;
    const size_t ob1 = ((size_t)(r0 + 1) * n_head + h) * 256;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dc0 = d_warp + nt * 8 + t4 * 2;
        out_raw[ob0 + dc0    ] = o_acc[nt][0];
        out_raw[ob0 + dc0 + 1] = o_acc[nt][1];
        if (n_r > 1) {
            out_raw[ob1 + dc0    ] = o_acc[nt][2];
            out_raw[ob1 + dc0 + 1] = o_acc[nt][3];
        }
    }
    if (tid < n_r * 8) {
        const int ri = tid >> 3;
        const int qh = tid & 7;
        const size_t mb = ((size_t)(r0 + ri) * n_head + (hk * 8 + qh)) * 2;
        ml_loc[mb + 0] = s_m[tid];
        ml_loc[mb + 1] = s_l[tid];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

}  // namespace

// ============================================================================
// Blackwell FP16 Tensor Core Sparse QSA Prefill Indexer (BQ=16, BK=16, 32x less idx_k_blk HBM!)
// + Dedicated 8 KiB-SMEM Max-Occupancy Sparse GQA-8 Attention Kernel (for rows > 8, seq_len > budget).
// Uses `split_scratch` (`>= 4.1 MiB`, caller already provides 12 MiB):
//   [0 .. 4 MiB)           : int32_t sel_blocks[2048][512]
//   [4 MiB .. 4 MiB + 8KB) : int32_t sel_cnt[2048]
// ============================================================================
static constexpr size_t QSA_PREFILL_OFF_SEL_CNT = 2048u * 512u * sizeof(int32_t); // 4 MiB

__global__ void __launch_bounds__(128, 3) qwen4_qsa_prefill_indexer_mma_kernel(
    const float* __restrict__ idx_q,        // [rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk,  // [max_ctx/4, 128] FP8 E4M3
    int32_t* __restrict__ sel_blocks_out,   // [rows, 512]
    int32_t* __restrict__ sel_cnt_out,      // [rows]
    int32_t rows,
    int32_t pos_start,
    int32_t budget
) {
    (void)idx_q;
    (void)idx_k_blk;
    const int r0 = blockIdx.x * 16;
    if (r0 >= rows) return;
    const int n_q = min(16, rows - r0);
    const int keep_blocks = min((budget / 2) >> 2, 512);
    const int tid = threadIdx.x; // 0..127

    __shared__ int s_nblk[16];

    if (tid < 16) {
        int nb = 0;
        if (tid < n_q) {
            const int seq_len = pos_start + r0 + tid + 1;
            if (seq_len > budget) {
                const int local_start = ((seq_len - (budget / 2)) & ~3);
                nb = min(max(0, local_start >> 2), keep_blocks);
            }
        }
        s_nblk[tid] = nb;
    }
    __syncthreads();

    // Only dispatched when max_n_blocks <= keep_blocks: emit identity indices [0..nb) per row.
    for (int qi = 0; qi < n_q; ++qi) {
        const int nb = s_nblk[qi];
        int32_t* dst = sel_blocks_out + (size_t)(r0 + qi) * 512;
        for (int b = tid; b < nb; b += 128) {
            dst[b] = b;
        }
    }
    if (tid < n_q) sel_cnt_out[r0 + tid] = s_nblk[tid];
}

// Kernel 1a (1-Pass Split-B Exact FP16-Radix Prefill Indexer):
// Computes the 4-head FP16 Tensor Core indexer matmul ONCE (3x less compute & HBM than 3-pass!) across
// `dim3(wave_q_tiles, split_b)` (~192 CTAs -> 100% SM saturation!), writes exact 16-bit FP16 scores (`uint16_t`),
// and accumulates coarse 256-bin histograms (`hb >> 7`) into `g_hist[wave_rows, 256]`.
__global__ void __launch_bounds__(128, 2) qwen4_qsa_prefill_score_hist_mma_kernel(
    const float* __restrict__ idx_q,        // [rows, 4 * 128]
    const uint8_t* __restrict__ idx_k_blk,  // [max_ctx/4, 128] FP8
    uint16_t* __restrict__ score_u16_buf,   // [wave_rows, max_n_blocks]
    int32_t* __restrict__ g_hist,           // [wave_rows, 256] (pre-zeroed)
    int32_t wave_r0,
    int32_t wave_rows,
    int32_t pos_start,
    int32_t budget,
    int32_t max_n_blocks,
    const QsaBatchSlot* __restrict__ slot_dev = nullptr,
    const int32_t* __restrict__ pos_dev = nullptr
) {
    if (slot_dev != nullptr) {
        idx_k_blk = reinterpret_cast<const uint8_t*>(slot_dev->idx_k_blk_cache);
    }
    if (pos_dev != nullptr) {
        pos_start = *pos_dev;
        const int32_t max_seq = pos_start + wave_rows;
        max_n_blocks = max(0, ((max_seq - (budget / 2)) & ~3) >> 2);
    }
    const int r_loc0 = blockIdx.x * 16;
    const int r0 = wave_r0 + r_loc0;
    const int n_q = min(16, wave_rows - r_loc0);
    if (n_q <= 0) { barbatos_pdl_launch_dependents(); return; }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const int total_tiles = (max_n_blocks + 15) >> 4;
    const int sp = blockIdx.y;
    const int n_sp = gridDim.y;
    const int t_lo = (total_tiles * sp) / n_sp;
    const int t_hi = (total_tiles * (sp + 1)) / n_sp;
    if (t_lo >= t_hi) { barbatos_pdl_launch_dependents(); return; }

    __shared__ __half s_idx_q[4][16][136];
    __shared__ __half s_idx_k[16][136];
    __shared__ float s_head_sc[4][16][16];
    __shared__ int32_t s_hist[16][256];
    __shared__ int32_t s_nblk[16];

    for (int idx = tid; idx < 16 * 256; idx += 128) {
        s_hist[idx >> 8][idx & 255] = 0;
    }
    barbatos_pdl_wait();
    if (tid < 16) {
        if (tid < n_q) {
            const int32_t sl = pos_start + r0 + tid + 1;
            const int32_t local_start = ((sl - (budget / 2)) & ~3);
            s_nblk[tid] = (sl > budget) ? max(0, local_start >> 2) : 0;
        } else {
            s_nblk[tid] = 0;
        }
    }
    for (int idx = tid; idx < 4 * 16 * 128; idx += 128) {
        const int ih = idx >> 11;
        const int rem = idx & 2047;
        const int qi = rem >> 7;
        const int d = rem & 127;
        float v = (qi < n_q) ? idx_q[((size_t)(r0 + qi) * 4 + ih) * 128 + d] : 0.0f;
        s_idx_q[ih][qi][d] = __float2half(v);
    }
    __syncthreads();

    const int qi_own = tid >> 3;
    const int t8 = tid & 7;
    const int my_nb = s_nblk[qi_own];
    uint16_t* my_scores = score_u16_buf + (size_t)(r_loc0 + qi_own) * max_n_blocks;

    for (int tb = t_lo; tb < t_hi; ++tb) {
        const int b0 = tb * 16;
        const int n_b = min(16, max_n_blocks - b0);
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int bi = idx >> 5;
            const int d4 = (idx & 31) << 2;
            if (bi < n_b) {
                const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(&idx_k_blk[(size_t)(b0 + bi) * 128 + d4]));
                *reinterpret_cast<__half2*>(&s_idx_k[bi][d4    ]) = fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu));
                *reinterpret_cast<__half2*>(&s_idx_k[bi][d4 + 2]) = fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16));
            } else {
                *reinterpret_cast<uint32_t*>(&s_idx_k[bi][d4    ]) = 0u;
                *reinterpret_cast<uint32_t*>(&s_idx_k[bi][d4 + 2]) = 0u;
            }
        }
        __syncthreads();

        float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_idx_q[warp][grp    ][ks + t4 * 2    ]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_idx_q[warp][grp + 8][ks + t4 * 2    ]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_idx_q[warp][grp    ][ks + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_idx_q[warp][grp + 8][ks + t4 * 2 + 8]);
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_idx_k[grp    ][ks + t4 * 2    ]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_idx_k[grp    ][ks + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc0[0], sc0[1], sc0[2], sc0[3], a0, a1, a2, a3, b00, b01);
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_idx_k[grp + 8][ks + t4 * 2    ]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_idx_k[grp + 8][ks + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f16(sc1[0], sc1[1], sc1[2], sc1[3], a0, a1, a2, a3, b10, b11);
        }
        s_head_sc[warp][grp    ][t4 * 2    ] = fmaxf(sc0[0], 0.0f);
        s_head_sc[warp][grp    ][t4 * 2 + 1] = fmaxf(sc0[1], 0.0f);
        s_head_sc[warp][grp + 8][t4 * 2    ] = fmaxf(sc0[2], 0.0f);
        s_head_sc[warp][grp + 8][t4 * 2 + 1] = fmaxf(sc0[3], 0.0f);
        s_head_sc[warp][grp    ][8 + t4 * 2    ] = fmaxf(sc1[0], 0.0f);
        s_head_sc[warp][grp    ][8 + t4 * 2 + 1] = fmaxf(sc1[1], 0.0f);
        s_head_sc[warp][grp + 8][8 + t4 * 2    ] = fmaxf(sc1[2], 0.0f);
        s_head_sc[warp][grp + 8][8 + t4 * 2 + 1] = fmaxf(sc1[3], 0.0f);
        __syncthreads();

        for (int step = 0; step < 2; ++step) {
            const int bi = t8 + step * 8;
            const int b_abs = b0 + bi;
            int key = -1;
            int bin = 0;
            if (b_abs < my_nb) {
                const float sc = s_head_sc[0][qi_own][bi] + s_head_sc[1][qi_own][bi]
                               + s_head_sc[2][qi_own][bi] + s_head_sc[3][qi_own][bi];
                const float sc_safe = isfinite(sc) ? fminf(sc, 65504.0f) : 0.0f;
                const uint16_t hb = __half_as_ushort(__float2half(sc_safe));
                my_scores[b_abs] = hb;
                bin = min(255, (int)(hb >> 7));
                key = (qi_own << 8) | bin;
            }
            const uint32_t peers = __match_any_sync(0xffffffffu, key);
            if (key >= 0 && lane == (__ffs(peers) - 1)) {
                atomicAdd(&s_hist[qi_own][bin], __popc(peers));
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < n_q * 256; idx += 128) {
        const int qi = idx >> 8;
        const int b = idx & 255;
        const int c = s_hist[qi][b];
        if (c > 0) {
            atomicAdd(&g_hist[(size_t)(r_loc0 + qi) * 256 + b], c);
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Kernel 1b: 1 CTA per query row performs EXACT 15-bit FP16 radix top-K selection (coarse 8-bit + fine 7-bit)!
__global__ void __launch_bounds__(256) qwen4_qsa_prefill_select_bins_kernel(
    const uint16_t* __restrict__ score_u16_buf, // [wave_rows, max_n_blocks]
    const int32_t* __restrict__ g_hist,         // [wave_rows, 256]
    int32_t* __restrict__ sel_blocks_out,       // [rows, 512]
    int32_t* __restrict__ sel_cnt_out,          // [rows]
    int32_t wave_r0,
    int32_t pos_start,
    int32_t budget,
    int32_t max_n_blocks,
    const int32_t* __restrict__ pos_dev = nullptr,
    int32_t dpos_rows = 0
) {
    if (pos_dev != nullptr) {
        pos_start = *pos_dev;
        const int32_t max_seq = pos_start + dpos_rows;
        max_n_blocks = max(0, ((max_seq - (budget / 2)) & ~3) >> 2);
    }
    const int r_loc = blockIdx.x;
    const int r_abs = wave_r0 + r_loc;
    const int tid = threadIdx.x;
    const int32_t sl = pos_start + r_abs + 1;
    const int32_t keep_blocks = min((budget / 2) >> 2, 512);
    const int32_t nb = (sl > budget) ? max(0, ((sl - (budget / 2)) & ~3) >> 2) : 0;
    int32_t* dst = sel_blocks_out + (size_t)r_abs * 512;

    if (nb <= keep_blocks) {
        for (int b = tid; b < nb; b += 256) dst[b] = b;
        if (tid == 0) sel_cnt_out[r_abs] = nb;
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ int32_t s_h[256];
    __shared__ int32_t s_sub[128];
    __shared__ int32_t s_sel[512];
    __shared__ int32_t s_wtie[8];
    __shared__ int32_t s_cut_hi;
    __shared__ int32_t s_above_hi;
    __shared__ uint16_t s_cut_u16;
    __shared__ int32_t s_above;
    __shared__ int32_t s_tie_budget;
    __shared__ int32_t s_cnt;

    if (tid < 128) s_sub[tid] = 0;
    if (tid == 0) { s_cnt = 0; }
    barbatos_pdl_wait();
    s_h[tid] = g_hist[(size_t)r_loc * 256 + tid];
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int cut = 0;
        int above = 0;
        for (int bin = 255; bin >= 0; --bin) {
            if (acc + s_h[bin] >= keep_blocks) {
                above = acc;
                cut = bin;
                break;
            }
            acc += s_h[bin];
        }
        s_cut_hi = cut;
        s_above_hi = above;
    }
    __syncthreads();

    const int cut_hi = s_cut_hi;
    const uint16_t* my_scores = score_u16_buf + (size_t)r_loc * max_n_blocks;
    // Fine 7-bit radix pass over ONLY elements in cut_hi -> exact 15-bit FP16 threshold!
    for (int b = tid; b < nb; b += 256) {
        const uint16_t hb = my_scores[b];
        if (min(255, (int)(hb >> 7)) == cut_hi) {
            atomicAdd(&s_sub[hb & 127], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = s_above_hi;
        int cut_lo = 0;
        int above = acc;
        for (int sub = 127; sub >= 0; --sub) {
            if (acc + s_sub[sub] >= keep_blocks) {
                above = acc;
                cut_lo = sub;
                break;
            }
            acc += s_sub[sub];
        }
        s_cut_u16 = (uint16_t)((cut_hi << 7) | cut_lo);
        s_above = min(above, keep_blocks);
        s_tie_budget = max(0, keep_blocks - s_above);
    }
    __syncthreads();

    const uint16_t cut_u16 = s_cut_u16;
    const int above = s_above;
    const int tie_budget = s_tie_budget;
    for (int b = tid; b < nb; b += 256) {
        if (my_scores[b] > cut_u16) {
            const int idx = atomicAdd(&s_cnt, 1);
            if (idx < above) s_sel[idx] = b;
        }
    }
    __syncthreads();

    const int base_above = min(s_cnt, above);
    int tie_taken = 0;
    if (tie_budget > 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        int tie_rem = tie_budget;
        for (int b0 = 0; b0 < nb && tie_rem > 0; b0 += 256) {
            const int b = b0 + tid;
            const int eq = (b < nb && my_scores[b] == cut_u16) ? 1 : 0;
            const uint32_t m = __ballot_sync(0xffffffffu, eq != 0);
            const int w_cnt = __popc(m);
            const int l_off = __popc(m & ((1u << lane) - 1u));
            if (lane == 0) s_wtie[warp] = w_cnt;
            __syncthreads();
            int w_off = 0;
            int tot_eq = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_wtie[w];
                tot_eq += s_wtie[w];
            }
            const int take_chunk = min(tot_eq, tie_rem);
            const int cta_off = w_off + l_off;
            if (eq && cta_off < take_chunk) {
                const int idx = base_above + tie_taken + cta_off;
                if (idx < keep_blocks) s_sel[idx] = b;
            }
            tie_taken += take_chunk;
            tie_rem -= take_chunk;
            __syncthreads();
        }
    }

    // Deterministic ascending sort of selected block IDs -> bit-exact CUDA Graph replay + L2 locality!
    const int total_sel = min(base_above + tie_taken, keep_blocks);
    const int sort_n = (keep_blocks <= 256) ? 256 : 512;
    for (int i = tid; i < sort_n; i += 256) {
        if (i >= total_sel) s_sel[i] = 0x7fffffff;
    }
    __syncthreads();
    qsa_bitonic_sort_smem(s_sel, sort_n, tid);
    for (int i = tid; i < total_sel; i += 256) {
        dst[i] = s_sel[i];
    }
    if (tid == 0) sel_cnt_out[r_abs] = total_sel;
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Kernel 2 (Legacy 1-row): Blackwell FP16 Tensor Core GQA-8 Sparse Attention (1 query row x 8 Q-heads/CTA).
// Preserved behind BARBATOS_QWEN4_QSA_SPARSE_2ROW=0 for exact parity testing and safe fallback.
template <bool NVFP4>
__global__ void __launch_bounds__(128, 3) qwen4_qsa_prefill_sparse_merge_1row_kernel(
    const float* __restrict__ q,            // [rows, n_head * 256]
    const float* __restrict__ gate,         // [rows, n_head * 256]
    const uint8_t* __restrict__ k_cache,    // FP8 or packed NVFP4
    const uint8_t* __restrict__ v_cache,    // FP8 or packed NVFP4
    const uint8_t* __restrict__ k_scl,      // NVFP4 scales (unused when !NVFP4)
    const uint8_t* __restrict__ v_scl,
    const int32_t* __restrict__ sel_blocks, // [rows, 512]
    const int32_t* __restrict__ sel_cnt,    // [rows]
    const float* __restrict__ ml_loc,       // [rows, n_head, 2]
    float* __restrict__ out,                // IN: unnormalized O_loc, OUT: final gated attention
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    const QsaBatchSlot* __restrict__ slot_dev,
    const int32_t* __restrict__ pos_dev
) {
    if (slot_dev != nullptr) {
        k_cache = reinterpret_cast<const uint8_t*>(slot_dev->k_cache);
        v_cache = reinterpret_cast<const uint8_t*>(slot_dev->v_cache);
        k_scl = reinterpret_cast<const uint8_t*>(slot_dev->k_scl);
        v_scl = reinterpret_cast<const uint8_t*>(slot_dev->v_scl);
    }
    if (pos_dev != nullptr) pos_start = *pos_dev;
    const int r = blockIdx.x / n_head_kv;
    const int hk = blockIdx.x % n_head_kv;
    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3 -> owns d_warp = warp*64 .. +63
    const int lane = tid & 31;      // 0..31
    const int grp = lane >> 2;      // 0..7 -> GQA Q-head offset within hk group
    const int t4 = lane & 3;        // 0..3
    const int pos = pos_start + r;
    const int seq_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    __shared__ __half s_q[8][264];
    __shared__ __half s_kv[32][264];
    __shared__ float s_part[4][8][32];
    __shared__ __half s_p[8][40];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];

    barbatos_pdl_wait();
    const int n_sel = (seq_len > budget) ? sel_cnt[r] : 0;
    const int d_warp = warp * 64;

    float o_acc[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
    }
    if (tid < 8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    if (n_sel > 0) {
        for (int idx = tid; idx < 8 * 64; idx += 128) {
            const int qh = idx >> 6;
            const int d4 = (idx & 63) << 2;
            const float4 qv = *reinterpret_cast<const float4*>(
                &q[((size_t)r * n_head + (hk * 8 + qh)) * 256 + d4]);
            *reinterpret_cast<__half2*>(&s_q[qh][d4    ]) = __floats2half2_rn(qv.x * scale, qv.y * scale);
            *reinterpret_cast<__half2*>(&s_q[qh][d4 + 2]) = __floats2half2_rn(qv.z * scale, qv.w * scale);
        }
        __syncthreads();

        const int32_t* sel_row = sel_blocks + (size_t)r * 512;
        for (int si0 = 0; si0 < n_sel; si0 += 8) {
            const int nb = min(8, n_sel - si0);
            const int n_k = nb * 4;
#pragma unroll
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                const int ki = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int bi = ki >> 2;
                if (bi < nb) {
                    const int tok_pos = (sel_row[si0 + bi] << 2) + (ki & 3);
                    qsa_load_half_8elems<NVFP4>(k_cache, k_scl, tok_pos, hk, n_head_kv, d8, &s_kv[ki][d8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kd = d_warp + ks;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][kd + t4 * 2    ]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][kd + t4 * 2 + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2    ]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2 + 8]);
                    qsa_mma_m16n8k16_f16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], a0, 0u, a2, 0u, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_part[warp][grp][nt * 8 + t4 * 2    ] = sc[nt][0];
                s_part[warp][grp][nt * 8 + t4 * 2 + 1] = sc[nt][1];
            }
            __syncthreads();

            for (int hi = 0; hi < 2; ++hi) {
                const int qh = warp * 2 + hi;
                float sv = -INFINITY;
                if (lane < n_k) {
                    sv = s_part[0][qh][lane] + s_part[1][qh][lane]
                       + s_part[2][qh][lane] + s_part[3][qh][lane];
                }
                const float m_tile = warp_max_qsa(sv);
                const float m_old = s_m[qh];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.0f;
                const float pv = (lane < n_k && m_new > -INFINITY) ? __expf(sv - m_new) : 0.0f;
                const float l_tile = warp_sum_qsa(pv);
                s_p[qh][lane] = __float2half(pv);
                if (lane == 0) {
                    s_alpha[qh] = alpha;
                    s_m[qh] = m_new;
                    s_l[qh] = s_l[qh] * alpha + l_tile;
                }
            }

#pragma unroll
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                const int ki = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int bi = ki >> 2;
                if (bi < nb) {
                    const int tok_pos = (sel_row[si0 + bi] << 2) + (ki & 3);
                    qsa_load_half_8elems<NVFP4>(v_cache, v_scl, tok_pos, hk, n_head_kv, d8, &s_kv[ki][d8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const float al0 = s_alpha[grp];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[grp][t4 * 2     ]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[grp][t4 * 2 +  8]);
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[grp][t4 * 2 + 16]);
            const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&s_p[grp][t4 * 2 + 24]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= al0;
                o_acc[nt][1] *= al0;
                float d2 = 0.0f, d3 = 0.0f;
                const int vn = d_warp + nt * 8 + grp;
                const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2    ][vn], s_kv[     t4 * 2 + 1][vn]));
                const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2 + 8][vn], s_kv[     t4 * 2 + 9][vn]));
                qsa_mma_m16n8k16_f16(
                    o_acc[nt][0], o_acc[nt][1], d2, d3,
                    pa0, 0u, pa2, 0u, vb0, vb1);
                const uint32_t vb2 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2    ][vn], s_kv[16 + t4 * 2 + 1][vn]));
                const uint32_t vb3 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2 + 8][vn], s_kv[16 + t4 * 2 + 9][vn]));
                qsa_mma_m16n8k16_f16(
                    o_acc[nt][0], o_acc[nt][1], d2, d3,
                    pb0, 0u, pb2, 0u, vb2, vb3);
            }
            __syncthreads();
        }
    } else {
        __syncthreads();
    }

    const int h = hk * 8 + grp;
    const size_t mb = ((size_t)r * n_head + h) * 2;
    const float m_loc = ml_loc[mb + 0];
    const float l_loc = ml_loc[mb + 1];
    const float m_sp = s_m[grp];
    const float l_sp = s_l[grp];
    const float m_fin = fmaxf(m_loc, m_sp);
    const float w_loc = (m_loc > -INFINITY) ? __expf(m_loc - m_fin) : 0.0f;
    const float w_sp  = (m_sp  > -INFINITY) ? __expf(m_sp  - m_fin) : 0.0f;
    const float l_tot = l_loc * w_loc + l_sp * w_sp;
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float s_loc = w_loc * inv_l;
    const float s_sp  = w_sp  * inv_l;
    const size_t ob = ((size_t)r * n_head + h) * 256;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dc0 = d_warp + nt * 8 + t4 * 2;
        const int dc1 = dc0 + 1;
        const float o0 = out[ob + dc0] * s_loc + o_acc[nt][0] * s_sp;
        const float o1 = out[ob + dc1] * s_loc + o_acc[nt][1] * s_sp;
        out[ob + dc0] = o0 * sigmoid_qsa(gate[ob + dc0]);
        out[ob + dc1] = o1 * sigmoid_qsa(gate[ob + dc1]);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Kernel 2 (2-Row Packed): Blackwell FP16 Tensor Core GQA-8 Sparse Attention
// Packs 2 adjacent query rows x 8 GQA Q-heads = 16 full M-rows per CTA (100% m16n8k16 TC utilization!).
// Streams a 2-pointer union over the two rows' sorted selected block lists into 8-block (BK=32) tiles with
// per-block 2-bit row ownership masks, so shared sparse blocks load K/V from HBM ONCE while each row attends
// STRICTLY to its own selected blocks (zero cross-row bleed!).
template <bool NVFP4>
__global__ void __launch_bounds__(128, 3) qwen4_qsa_prefill_sparse_merge_kernel(
    const float* __restrict__ q,            // [rows, n_head * 256]
    const float* __restrict__ gate,         // [rows, n_head * 256]
    const uint8_t* __restrict__ k_cache,    // FP8 or packed NVFP4
    const uint8_t* __restrict__ v_cache,    // FP8 or packed NVFP4
    const uint8_t* __restrict__ k_scl,      // NVFP4 scales (unused when !NVFP4)
    const uint8_t* __restrict__ v_scl,
    const int32_t* __restrict__ sel_blocks, // [rows, 512]
    const int32_t* __restrict__ sel_cnt,    // [rows]
    const float* __restrict__ ml_loc,       // [rows, n_head, 2]
    float* __restrict__ out,                // IN: unnormalized O_loc, OUT: final gated attention
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    const QsaBatchSlot* __restrict__ slot_dev,
    const int32_t* __restrict__ pos_dev
) {
    if (slot_dev != nullptr) {
        k_cache = reinterpret_cast<const uint8_t*>(slot_dev->k_cache);
        v_cache = reinterpret_cast<const uint8_t*>(slot_dev->v_cache);
        k_scl = reinterpret_cast<const uint8_t*>(slot_dev->k_scl);
        v_scl = reinterpret_cast<const uint8_t*>(slot_dev->v_scl);
    }
    if (pos_dev != nullptr) pos_start = *pos_dev;
    const int hk = blockIdx.x;
    const int r0 = blockIdx.y * 2;
    if (hk >= n_head_kv || r0 >= rows) return;
    const int n_r = min(2, rows - r0);
    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3 -> owns d_warp = warp*64 .. +63
    const int lane = tid & 31;      // 0..31
    const int grp = lane >> 2;      // 0..7 -> GQA Q-head offset within hk group
    const int t4 = lane & 3;        // 0..3
    const int seq_len0 = pos_start + r0 + 1;
    const int seq_len1 = pos_start + r0 + 2;
    const float scale = rsqrtf(256.0f);

    __shared__ __half s_q[16][264];
    __shared__ __half s_kv[32][264];
    // s_part[0][qi] (64 halves/row) doubles as s_p[qi] after warp reduction -> 33.7 KiB total (3 CTAs/SM on sm_120!)
    __shared__ float s_part[4][16][32];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int32_t s_tile_blk[8];
    __shared__ uint8_t s_tile_mask[8];
    __shared__ int32_t s_tile_nb;

    barbatos_pdl_wait();
    const int n_sel0 = (seq_len0 > budget) ? min(max(0, sel_cnt[r0]), 512) : 0;
    const int n_sel1 = (n_r > 1 && seq_len1 > budget) ? min(max(0, sel_cnt[r0 + 1]), 512) : 0;
    const int d_warp = warp * 64;

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    if (n_sel0 > 0 || n_sel1 > 0) {
        for (int idx = tid; idx < 16 * 64; idx += 128) {
            const int qi = idx >> 6;
            const int ri = qi >> 3;
            const int qh = qi & 7;
            const int d4 = (idx & 63) << 2;
            if (ri < n_r) {
                const float4 qv = *reinterpret_cast<const float4*>(
                    &q[((size_t)(r0 + ri) * n_head + (hk * 8 + qh)) * 256 + d4]);
                *reinterpret_cast<__half2*>(&s_q[qi][d4    ]) = __floats2half2_rn(qv.x * scale, qv.y * scale);
                *reinterpret_cast<__half2*>(&s_q[qi][d4 + 2]) = __floats2half2_rn(qv.z * scale, qv.w * scale);
            } else {
                *reinterpret_cast<uint2*>(&s_q[qi][d4]) = make_uint2(0u, 0u);
            }
        }
        const int32_t* sel_row0 = sel_blocks + (size_t)r0 * 512;
        const int32_t* sel_row1 = sel_blocks + (size_t)(r0 + 1) * 512;
        int i0 = 0;
        int i1 = 0;
        auto fill_next_tile = [&]() {
            if (tid == 0) {
                int nb_loc = 0;
                while (nb_loc < 8 && (i0 < n_sel0 || i1 < n_sel1)) {
                    const int b0 = (i0 < n_sel0) ? __ldg(&sel_row0[i0]) : 0x7fffffff;
                    const int b1 = (i1 < n_sel1) ? __ldg(&sel_row1[i1]) : 0x7fffffff;
                    int b;
                    uint8_t msk;
                    if (b0 < b1) {
                        b = b0;
                        msk = 1u;
                        ++i0;
                    } else if (b1 < b0) {
                        b = b1;
                        msk = 2u;
                        ++i1;
                    } else {
                        b = b0;
                        msk = 3u;
                        ++i0;
                        ++i1;
                    }
                    s_tile_blk[nb_loc] = b;
                    s_tile_mask[nb_loc] = msk;
                    ++nb_loc;
                }
                s_tile_nb = nb_loc;
            }
        };
        fill_next_tile();
        __syncthreads();

        while (true) {
            const int nb = s_tile_nb;
            if (nb == 0) break;
#pragma unroll
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                const int ki = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int bi = ki >> 2;
                if (bi < nb) {
                    const int tok_pos = (s_tile_blk[bi] << 2) + (ki & 3);
                    qsa_load_half_8elems<NVFP4>(k_cache, k_scl, tok_pos, hk, n_head_kv, d8, &s_kv[ki][d8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            float sc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const int kd = d_warp + ks;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2    ]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2    ]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp    ][kd + t4 * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kd + t4 * 2 + 8]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2    ]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nt * 8 + grp][kd + t4 * 2 + 8]);
                    qsa_mma_m16n8k16_f16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_part[warp][grp    ][nt * 8 + t4 * 2    ] = sc[nt][0];
                s_part[warp][grp    ][nt * 8 + t4 * 2 + 1] = sc[nt][1];
                s_part[warp][grp + 8][nt * 8 + t4 * 2    ] = sc[nt][2];
                s_part[warp][grp + 8][nt * 8 + t4 * 2 + 1] = sc[nt][3];
            }
            __syncthreads();

            const int bi_lane = lane >> 2;
            const uint8_t lane_mask = (bi_lane < nb) ? s_tile_mask[bi_lane] : 0u;
            for (int ri_w = 0; ri_w < 4; ++ri_w) {
                const int qi = warp * 4 + ri_w;
                const int q_ri = qi >> 3;
                const bool valid = ((lane_mask >> q_ri) & 1u) != 0u;
                float sv = -INFINITY;
                if (valid) {
                    sv = s_part[0][qi][lane] + s_part[1][qi][lane]
                       + s_part[2][qi][lane] + s_part[3][qi][lane];
                }
                const float m_tile = warp_max_qsa(sv);
                const float m_old = s_m[qi];
                const float m_new = fmaxf(m_old, m_tile);
                const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.0f;
                const float pv = (valid && sv > -INFINITY) ? __expf(sv - m_new) : 0.0f;
                const float l_tile = warp_sum_qsa(pv);
                __half* s_p_row = reinterpret_cast<__half*>(&s_part[0][qi][0]) + ((qi & 3) << 3);
                s_p_row[lane] = __float2half(pv);
                if (lane == 0) {
                    s_alpha[qi] = alpha;
                    s_m[qi] = m_new;
                    s_l[qi] = s_l[qi] * alpha + l_tile;
                }
            }

#pragma unroll
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                const int ki = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int bi = ki >> 2;
                if (bi < nb) {
                    const int tok_pos = (s_tile_blk[bi] << 2) + (ki & 3);
                    qsa_load_half_8elems<NVFP4>(v_cache, v_scl, tok_pos, hk, n_head_kv, d8, &s_kv[ki][d8]);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[ki][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const float al0 = s_alpha[grp];
            const float al1 = s_alpha[grp + 8];
            const __half* p_r0 = reinterpret_cast<const __half*>(&s_part[0][grp    ][0]) + ((grp & 3) << 3);
            const __half* p_r1 = reinterpret_cast<const __half*>(&s_part[0][grp + 8][0]) + ((grp & 3) << 3);
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p_r0[t4 * 2     ]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p_r1[t4 * 2     ]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&p_r0[t4 * 2 +  8]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&p_r1[t4 * 2 +  8]);
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&p_r0[t4 * 2 + 16]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&p_r1[t4 * 2 + 16]);
            const uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&p_r0[t4 * 2 + 24]);
            const uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&p_r1[t4 * 2 + 24]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= al0;
                o_acc[nt][1] *= al0;
                o_acc[nt][2] *= al1;
                o_acc[nt][3] *= al1;
                const int vn = d_warp + nt * 8 + grp;
                const uint32_t vb0 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2    ][vn], s_kv[     t4 * 2 + 1][vn]));
                const uint32_t vb1 = qsa_h2_u32(__halves2half2(s_kv[     t4 * 2 + 8][vn], s_kv[     t4 * 2 + 9][vn]));
                qsa_mma_m16n8k16_f16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1);
                const uint32_t vb2 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2    ][vn], s_kv[16 + t4 * 2 + 1][vn]));
                const uint32_t vb3 = qsa_h2_u32(__halves2half2(s_kv[16 + t4 * 2 + 8][vn], s_kv[16 + t4 * 2 + 9][vn]));
                qsa_mma_m16n8k16_f16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    pb0, pb1, pb2, pb3, vb2, vb3);
            }
            // Prepare next tile metadata before loop-end barrier (s_tile_* are dead during PV MMA).
            fill_next_tile();
            __syncthreads();
        }
    } else {
        __syncthreads();
    }

    const int h = hk * 8 + grp;
    // Row 0 merge + sigmoid gate
    {
        const size_t mb = ((size_t)r0 * n_head + h) * 2;
        const float m_loc = ml_loc[mb + 0];
        const float l_loc = ml_loc[mb + 1];
        const float m_sp = s_m[grp];
        const float l_sp = s_l[grp];
        const float m_fin = fmaxf(m_loc, m_sp);
        const float w_loc = (m_loc > -INFINITY) ? __expf(m_loc - m_fin) : 0.0f;
        const float w_sp  = (m_sp  > -INFINITY) ? __expf(m_sp  - m_fin) : 0.0f;
        const float l_tot = l_loc * w_loc + l_sp * w_sp;
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const float s_loc = w_loc * inv_l;
        const float s_sp  = w_sp  * inv_l;
        const size_t ob = ((size_t)r0 * n_head + h) * 256;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dc0 = d_warp + nt * 8 + t4 * 2;
            const int dc1 = dc0 + 1;
            const float o0 = out[ob + dc0] * s_loc + o_acc[nt][0] * s_sp;
            const float o1 = out[ob + dc1] * s_loc + o_acc[nt][1] * s_sp;
            out[ob + dc0] = o0 * sigmoid_qsa(gate[ob + dc0]);
            out[ob + dc1] = o1 * sigmoid_qsa(gate[ob + dc1]);
        }
    }
    // Row 1 merge + sigmoid gate (if present)
    if (n_r > 1) {
        const size_t mb = ((size_t)(r0 + 1) * n_head + h) * 2;
        const float m_loc = ml_loc[mb + 0];
        const float l_loc = ml_loc[mb + 1];
        const float m_sp = s_m[grp + 8];
        const float l_sp = s_l[grp + 8];
        const float m_fin = fmaxf(m_loc, m_sp);
        const float w_loc = (m_loc > -INFINITY) ? __expf(m_loc - m_fin) : 0.0f;
        const float w_sp  = (m_sp  > -INFINITY) ? __expf(m_sp  - m_fin) : 0.0f;
        const float l_tot = l_loc * w_loc + l_sp * w_sp;
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const float s_loc = w_loc * inv_l;
        const float s_sp  = w_sp  * inv_l;
        const size_t ob = ((size_t)(r0 + 1) * n_head + h) * 256;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dc0 = d_warp + nt * 8 + t4 * 2;
            const int dc1 = dc0 + 1;
            const float o0 = out[ob + dc0] * s_loc + o_acc[nt][2] * s_sp;
            const float o1 = out[ob + dc1] * s_loc + o_acc[nt][3] * s_sp;
            out[ob + dc0] = o0 * sigmoid_qsa(gate[ob + dc0]);
            out[ob + dc1] = o1 * sigmoid_qsa(gate[ob + dc1]);
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

template <bool NVFP4>
static inline void ensure_prefill_max_smem_carveout() {
    static std::once_flag once;
    std::call_once(once, []() {
        (void)cudaFuncSetAttribute(
            qwen4_qsa_prefill_exact_gqa8_bk32_mma_kernel<NVFP4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(
            qwen4_qsa_prefill_local_gqa8_bk32_mma_kernel<NVFP4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(
            qwen4_qsa_prefill_sparse_merge_kernel<NVFP4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        (void)cudaFuncSetAttribute(
            qwen4_qsa_prefill_sparse_merge_1row_kernel<NVFP4>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
    });
}

template <bool NVFP4>
static int32_t launch_qsa_prefill_2stage(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream,
    size_t split_scratch_bytes = 12u * 1024u * 1024u
) {
    ensure_prefill_max_smem_carveout<NVFP4>();
    const int32_t max_seq = pos_start + rows;
    const int32_t max_n_blocks = max(0, ((max_seq - (budget / 2)) & ~3) >> 2);
    const int32_t keep_blocks = min((budget / 2) >> 2, 512);
    if (max_seq <= budget || max_n_blocks <= keep_blocks) {
        if (n_head == n_head_kv * 8) {
            dim3 grid((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
            return (int32_t)barbatos_launch_pdl(
                qwen4_qsa_prefill_exact_gqa8_bk32_mma_kernel<NVFP4>, grid, dim3(128), 0, stream,
                q, gate, k_cache, v_cache, k_scl, v_scl, out, rows, pos_start, n_head, n_head_kv,
                (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
        }
        // Fallback for non-GQA-8 shapes: 16-row per-head FP16 MMA
        dim3 grid((unsigned)n_head, (unsigned)((rows + 15) / 16));
        qwen4_qsa_prefill_exact_mma_kernel<NVFP4><<<grid, 128, 0, (cudaStream_t)stream>>>(
            q, gate, k_cache, v_cache, k_scl, v_scl, out, rows, pos_start, n_head, n_head_kv);
        return (int32_t)cudaGetLastError();
    }
    if (n_head != n_head_kv * 8) return (int32_t)cudaErrorInvalidValue;
    uint8_t* base = static_cast<uint8_t*>(split_scratch);
    int32_t* sel_blocks = reinterpret_cast<int32_t*>(base);
    int32_t* sel_cnt = reinterpret_cast<int32_t*>(base + QSA_PREFILL_OFF_SEL_CNT);
    // 1-Pass Split-B Exact 15-bit FP16-Radix Indexer using full caller-provided split_scratch_bytes!
    const size_t off_work = (QSA_PREFILL_OFF_SEL_CNT + 2048u * sizeof(int32_t) + 4095u) & ~size_t(4095u);
    const size_t eff_bytes = (split_scratch_bytes > 0) ? split_scratch_bytes : (12u * 1024u * 1024u);
    if (eff_bytes <= off_work) return (int32_t)cudaErrorInvalidValue;
    const size_t avail_bytes = eff_bytes - off_work;
    const size_t per_row_bytes = 256u * sizeof(int32_t) + (size_t)max_n_blocks * sizeof(uint16_t);
    if (avail_bytes < 4095u + per_row_bytes) return (int32_t)cudaErrorInvalidValue;
    const size_t max_wave_sz = (avail_bytes - 4095u) / per_row_bytes;
    const int32_t max_wave = (max_wave_sz > (size_t)rows) ? rows : (int32_t)max_wave_sz;
    int32_t wave_rows = (max_wave >= 16) ? (max_wave & ~15) : max(1, max_wave);
    if (wave_rows > rows) wave_rows = rows;
    for (int32_t wr0 = 0; wr0 < rows; wr0 += wave_rows) {
        const int32_t wr = min(wave_rows, rows - wr0);
        const size_t hist_bytes = (size_t)wr * 256u * sizeof(int32_t);
        const size_t hist_aligned = (hist_bytes + 4095u) & ~size_t(4095u);
        int32_t* g_hist = reinterpret_cast<int32_t*>(base + off_work);
        uint16_t* score_u16_buf = reinterpret_cast<uint16_t*>(base + off_work + hist_aligned);
        cudaError_t err = cudaMemsetAsync(g_hist, 0, hist_bytes, (cudaStream_t)stream);
        if (err != cudaSuccess) return (int32_t)err;
        const int32_t n_qt = (wr + 15) / 16;
        const int32_t total_bt = (max_n_blocks + 15) / 16;
        int32_t split_b = max(1, (192 + n_qt - 1) / n_qt);
        if (split_b > 16) split_b = 16;
        if (split_b > total_bt) split_b = total_bt;
        dim3 g1((unsigned)n_qt, (unsigned)split_b);
        err = barbatos_launch_pdl(
            qwen4_qsa_prefill_score_hist_mma_kernel, g1, dim3(128), 0, stream,
            idx_q, idx_k_blk, score_u16_buf, g_hist, wr0, wr, pos_start, budget, max_n_blocks,
            (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
        if (err != cudaSuccess) return (int32_t)err;
        err = barbatos_launch_pdl(
            qwen4_qsa_prefill_select_bins_kernel, dim3((unsigned)wr), dim3(256), 0, stream,
            score_u16_buf, g_hist, sel_blocks, sel_cnt, wr0, pos_start, budget, max_n_blocks,
            (const int32_t*)nullptr, 0);
        if (err != cudaSuccess) return (int32_t)err;
    }
    // Reuse off_work (free after indexer completes) for ml_loc[rows, n_head, 2] <= 256 KiB!
    float* ml_loc = reinterpret_cast<float*>(base + off_work);
    cudaError_t err;
    {
        dim3 g_loc((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
        err = barbatos_launch_pdl(
            qwen4_qsa_prefill_local_gqa8_bk32_mma_kernel<NVFP4>, g_loc, dim3(128), 0, stream,
            q, k_cache, v_cache, k_scl, v_scl, out, ml_loc, rows, pos_start, n_head, n_head_kv, budget,
            (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
    }
    if (err != cudaSuccess) return (int32_t)err;
    if (qsa_prefill_sparse_2row_enabled()) {
        dim3 g_sp((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_prefill_sparse_merge_kernel<NVFP4>, g_sp, dim3(128), 0, stream,
            q, gate, k_cache, v_cache, k_scl, v_scl, sel_blocks, sel_cnt, ml_loc, out,
            rows, pos_start, n_head, n_head_kv, budget,
            (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prefill_sparse_merge_1row_kernel<NVFP4>, dim3((unsigned)(rows * n_head_kv)), dim3(128), 0, stream,
        q, gate, k_cache, v_cache, k_scl, v_scl, sel_blocks, sel_cnt, ml_loc, out,
        pos_start, n_head, n_head_kv, budget,
        (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
}

// Position-agnostic, slot-agnostic 2-stage QSA prefill launcher for CUDA-graphed piggyback:
//   regime == 0: exact causal attention (pos_start + rows <= budget)
//   regime == 1: single-wave sparse attention (pos_start + rows > budget and 1-wave scratch fits in 12 MiB)
template <bool NVFP4>
static int32_t launch_qsa_prefill_slot_dpos_2stage(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaBatchSlot* slot_dev,
    const int32_t* pos_dev,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t regime,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 8 || rows > 2048 || head_dim != 256 || n_head != 16 || n_head_kv != 2
        || budget < 8 || (regime != 0 && regime != 1)
        || !q || !gate || !idx_q || !slot_dev || !pos_dev || !out || !split_scratch) {
        return (int32_t)cudaErrorInvalidValue;
    }
    ensure_prefill_max_smem_carveout<NVFP4>();
    if (regime == 0) {
        dim3 grid((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_prefill_exact_gqa8_bk32_mma_kernel<NVFP4>, grid, dim3(128), 0, stream,
            q, gate, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            out, rows, 0, n_head, n_head_kv, slot_dev, pos_dev);
    }
    uint8_t* base = static_cast<uint8_t*>(split_scratch);
    int32_t* sel_blocks = reinterpret_cast<int32_t*>(base);
    int32_t* sel_cnt = reinterpret_cast<int32_t*>(base + QSA_PREFILL_OFF_SEL_CNT);
    const size_t off_work = (QSA_PREFILL_OFF_SEL_CNT + 2048u * sizeof(int32_t) + 4095u) & ~size_t(4095u);
    const size_t hist_bytes = (size_t)rows * 256u * sizeof(int32_t);
    const size_t hist_aligned = (hist_bytes + 4095u) & ~size_t(4095u);
    int32_t* g_hist = reinterpret_cast<int32_t*>(base + off_work);
    uint16_t* score_u16_buf = reinterpret_cast<uint16_t*>(base + off_work + hist_aligned);
    cudaError_t err = cudaMemsetAsync(g_hist, 0, hist_bytes, (cudaStream_t)stream);
    if (err != cudaSuccess) return (int32_t)err;

    const int32_t n_qt = (rows + 15) / 16;
    int32_t split_b = max(1, (192 + n_qt - 1) / n_qt);
    if (split_b > 16) split_b = 16;
    dim3 g1((unsigned)n_qt, (unsigned)split_b);
    err = barbatos_launch_pdl(
        qwen4_qsa_prefill_score_hist_mma_kernel, g1, dim3(128), 0, stream,
        idx_q, (const uint8_t*)nullptr, score_u16_buf, g_hist, 0, rows, 0, budget, 0, slot_dev, pos_dev);
    if (err != cudaSuccess) return (int32_t)err;

    err = barbatos_launch_pdl(
        qwen4_qsa_prefill_select_bins_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
        score_u16_buf, g_hist, sel_blocks, sel_cnt, 0, 0, budget, 0, pos_dev, rows);
    if (err != cudaSuccess) return (int32_t)err;

    float* ml_loc = reinterpret_cast<float*>(base + off_work);
    dim3 g_loc((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
    err = barbatos_launch_pdl(
        qwen4_qsa_prefill_local_gqa8_bk32_mma_kernel<NVFP4>, g_loc, dim3(128), 0, stream,
        q, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
        (const uint8_t*)nullptr, (const uint8_t*)nullptr,
        out, ml_loc, rows, 0, n_head, n_head_kv, budget, slot_dev, pos_dev);
    if (err != cudaSuccess) return (int32_t)err;

    if (qsa_prefill_sparse_2row_enabled()) {
        dim3 g_sp((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_prefill_sparse_merge_kernel<NVFP4>, g_sp, dim3(128), 0, stream,
            q, gate, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            sel_blocks, sel_cnt, ml_loc, out, rows, 0, n_head, n_head_kv, budget, slot_dev, pos_dev);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prefill_sparse_merge_1row_kernel<NVFP4>, dim3((unsigned)(rows * n_head_kv)), dim3(128), 0, stream,
        q, gate, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
        (const uint8_t*)nullptr, (const uint8_t*)nullptr,
        sel_blocks, sel_cnt, ml_loc, out, 0, n_head, n_head_kv, budget, slot_dev, pos_dev);
}

template <int SPLIT_K, bool NVFP4>
static cudaError_t launch_splitk_once(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    uint8_t* base,
    const float* gate,
    float* out,
    void* out_q8,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (rows >= 2 && rows <= 8) {
        const unsigned rg = (unsigned)((rows + 3) / 4);
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_decode_splitk_gqa8_multi_kernel<SPLIT_K, NVFP4>, dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, rg), dim3(256), 0, stream,
            q, k_cache, v_cache, k_scl, v_scl, base, rows, pos_start, pos_dev, n_head, n_head_kv, budget);
        if (err != cudaSuccess) return err;
        return barbatos_launch_pdl(
            qwen4_qsa_decode_splitk_reduce_kernel<SPLIT_K>, dim3((unsigned)n_head, 1, (unsigned)rows), dim3(256), 0, stream,
            base, gate, out, (QsaSmemQ8_1*)out_q8, n_head);
    }
    cudaError_t err = barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_gqa8_kernel<SPLIT_K, NVFP4>, dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, (unsigned)rows), dim3(256), 0, stream,
        q, k_cache, v_cache, k_scl, v_scl, base, pos_start, pos_dev, n_head, n_head_kv, budget);
    if (err != cudaSuccess) return err;
    return barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_reduce_kernel<SPLIT_K>, dim3((unsigned)n_head, 1, (unsigned)rows), dim3(256), 0, stream,
        base, gate, out, (QsaSmemQ8_1*)out_q8, n_head);
}


template <int SPLIT_K, bool NVFP4>
static cudaError_t launch_batch_splitk_once(
    const float* q,
    const QsaBatchSlot* slots,
    uint8_t* base,
    const float* gate,
    void* out_q8,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    cudaError_t err = barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_gqa8_batch_kernel<SPLIT_K, NVFP4>, dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, (unsigned)b_len), dim3(256), 0, stream,
        q, slots, base, pos_dev, n_head, n_head_kv, budget);
    if (err != cudaSuccess) return err;
    return barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_reduce_kernel<SPLIT_K>, dim3((unsigned)n_head, 1u, (unsigned)b_len), dim3(256), 0, stream,
        base, gate, (float*)nullptr, (QsaSmemQ8_1*)out_q8, n_head);
}

template <int SPLIT_K, bool NVFP4>
static cudaError_t launch_batch_multi_splitk_once(
    const float* q,
    const QsaBatchSlot* slots,
    uint8_t* base,
    const float* gate,
    void* out_q8,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    bool sorted_sel,
    void* stream
) {
    const int32_t b_slots = b_len / k_steps;
    const int32_t groups_per_slot = (k_steps + 3) / 4;
    const unsigned n_groups = (unsigned)(b_slots * groups_per_slot);
    cudaError_t err = sorted_sel
        ? barbatos_launch_pdl(
            qwen4_qsa_batch_union_sparse_kernel<true>,
            dim3(n_groups), dim3(256), 0, stream,
            base, pos_dev, k_steps, groups_per_slot, budget)
        : barbatos_launch_pdl(
            qwen4_qsa_batch_union_sparse_kernel<false>,
            dim3(n_groups), dim3(256), 0, stream,
            base, pos_dev, k_steps, groups_per_slot, budget);
    if (err != cudaSuccess) return err;
    if (k_steps == 2) {
        err = barbatos_launch_pdl(
            qwen4_qsa_decode_splitk_gqa8_batch_multi_kernel<SPLIT_K, NVFP4, 2>,
            dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, n_groups), dim3(256), 0, stream,
            q, slots, base, pos_dev, k_steps, groups_per_slot, n_head, n_head_kv, budget);
    } else if (k_steps == 3) {
        err = barbatos_launch_pdl(
            qwen4_qsa_decode_splitk_gqa8_batch_multi_kernel<SPLIT_K, NVFP4, 3>,
            dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, n_groups), dim3(256), 0, stream,
            q, slots, base, pos_dev, k_steps, groups_per_slot, n_head, n_head_kv, budget);
    } else {
        err = barbatos_launch_pdl(
            qwen4_qsa_decode_splitk_gqa8_batch_multi_kernel<SPLIT_K, NVFP4, 4>,
            dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, n_groups), dim3(256), 0, stream,
            q, slots, base, pos_dev, k_steps, groups_per_slot, n_head, n_head_kv, budget);
    }
    if (err != cudaSuccess) return err;
    return barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_reduce_kernel<SPLIT_K>, dim3((unsigned)n_head, 1u, (unsigned)b_len), dim3(256), 0, stream,
        base, gate, (float*)nullptr, (QsaSmemQ8_1*)out_q8, n_head);
}

static inline unsigned compute_qsa_radix_split_b(int32_t group_count) {
    const int32_t g = (group_count > 0) ? group_count : 1;
    int32_t sb = (376 + g - 1) / g;
    if (sb < 16) sb = 16;
    if (sb > 188) sb = 188;
    return (unsigned)sb;
}

static cudaError_t launch_qsa_sparse_stage0_single(
    const float* idx_q,
    const uint8_t* idx_k_blk,
    uint8_t* base,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t budget,
    void* stream,
    bool hist_prezeroed = false
) {
    if (!qsa_radix_decode_enabled()) {
        const unsigned score_ctas = (rows <= 2) ? 64u : 32u;
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_1row_kernel, dim3(score_ctas, 1u, (unsigned)rows), dim3(256), 0, stream,
            idx_q, idx_k_blk, base, pos_start, pos_dev, budget);
        if (err != cudaSuccess) return err;
        return barbatos_launch_pdl(
            qwen4_qsa_sparse_select_1row_kernel, dim3(1u, 1u, (unsigned)rows), dim3(256), 0, stream,
            base, pos_start, pos_dev, budget);
    }

    cudaError_t err = cudaSuccess;
    if (!hist_prezeroed) {
        const unsigned z_ctas = (unsigned)((rows + 3) / 4);
        err = barbatos_launch_pdl(
            qwen4_qsa_zero_hist_kernel, dim3(z_ctas), dim3(256), 0, stream,
            base, rows);
        if (err != cudaSuccess) return err;
    }

    const unsigned split_b = compute_qsa_radix_split_b(1);
    if (rows == 1) {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<1, false>, dim3(split_b, 1u, 1u), dim3(256), 0, stream,
            idx_q, idx_k_blk, (const QsaBatchSlot*)nullptr, base, rows, pos_start, pos_dev, budget);
    } else if (rows <= 4) {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<4, false>, dim3(split_b, 1u, 1u), dim3(256), 0, stream,
            idx_q, idx_k_blk, (const QsaBatchSlot*)nullptr, base, rows, pos_start, pos_dev, budget);
    } else {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<8, false>, dim3(split_b, 1u, 1u), dim3(256), 0, stream,
            idx_q, idx_k_blk, (const QsaBatchSlot*)nullptr, base, rows, pos_start, pos_dev, budget);
    }
    if (err != cudaSuccess) return err;

    return barbatos_launch_pdl(
        qwen4_qsa_sparse_select_radix_kernel<false>, dim3(1u, 1u, (unsigned)rows), dim3(256), 0, stream,
        base, pos_start, pos_dev, budget);
}

static cudaError_t launch_qsa_sparse_stage0_batch(
    const float* idx_q,
    const QsaBatchSlot* slots,
    uint8_t* base,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t budget,
    void* stream
) {
    if (!qsa_radix_decode_enabled()) {
        const unsigned score_ctas = (total_rows <= 2) ? 64u : 32u;
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_batch_kernel, dim3(score_ctas, 1u, (unsigned)total_rows), dim3(256), 0, stream,
            idx_q, slots, base, pos_dev, budget);
        if (err != cudaSuccess) return err;
        return barbatos_launch_pdl(
            qwen4_qsa_sparse_select_batch_kernel, dim3(1u, 1u, (unsigned)total_rows), dim3(256), 0, stream,
            base, pos_dev, budget);
    }

    const unsigned z_ctas = (unsigned)((total_rows + 3) / 4);
    cudaError_t err = barbatos_launch_pdl(
        qwen4_qsa_zero_hist_kernel, dim3(z_ctas), dim3(256), 0, stream,
        base, total_rows);
    if (err != cudaSuccess) return err;

    const int32_t group_count = total_rows / k_steps;
    const unsigned split_b = compute_qsa_radix_split_b(group_count);
    if (k_steps == 1) {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<1, true>, dim3(split_b, 1u, (unsigned)group_count), dim3(256), 0, stream,
            idx_q, (const uint8_t*)nullptr, slots, base, k_steps, 0, pos_dev, budget);
    } else if (k_steps <= 4) {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<4, true>, dim3(split_b, 1u, (unsigned)group_count), dim3(256), 0, stream,
            idx_q, (const uint8_t*)nullptr, slots, base, k_steps, 0, pos_dev, budget);
    } else {
        err = barbatos_launch_pdl(
            qwen4_qsa_sparse_score_hist_kernel<8, true>, dim3(split_b, 1u, (unsigned)group_count), dim3(256), 0, stream,
            idx_q, (const uint8_t*)nullptr, slots, base, k_steps, 0, pos_dev, budget);
    }
    if (err != cudaSuccess) return err;

    return barbatos_launch_pdl(
        qwen4_qsa_sparse_select_radix_kernel<true>, dim3(1u, 1u, (unsigned)total_rows), dim3(256), 0, stream,
        base, 0, pos_dev, budget);
}

template <bool NVFP4>
static int32_t qsa_attn_gate_splitk_q8_batch_impl(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (b_len <= 0) return 0;
    if (b_len > 128 || k_steps <= 0 || k_steps > 8 || (b_len % k_steps) != 0
        || n_head != 16 || n_head_kv != 2 || split_scratch == nullptr || slots_dev == nullptr || pos_dev == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    uint8_t* base = static_cast<uint8_t*>(split_scratch);
    const QsaBatchSlot* slots = static_cast<const QsaBatchSlot*>(slots_dev);

    cudaError_t err = launch_qsa_sparse_stage0_batch(
        idx_q, slots, base, pos_dev, b_len, k_steps, budget, stream);
    if (err != cudaSuccess) return (int32_t)err;

    if (k_steps >= 2 && qsa_batch_shared_kv_enabled()) {
        const int32_t n_groups = (b_len / k_steps) * ((k_steps + 3) / 4);
        const int32_t split_k = resolve_qsa_split_k(n_groups);
        const bool sorted_sel = qsa_radix_decode_enabled();
        if (split_k == 4) {
            err = launch_batch_multi_splitk_once<4, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, k_steps, n_head, n_head_kv, budget, sorted_sel, stream);
        } else if (split_k == 8) {
            err = launch_batch_multi_splitk_once<8, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, k_steps, n_head, n_head_kv, budget, sorted_sel, stream);
        } else if (split_k == 16) {
            err = launch_batch_multi_splitk_once<16, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, k_steps, n_head, n_head_kv, budget, sorted_sel, stream);
        } else if (split_k == 32) {
            err = launch_batch_multi_splitk_once<32, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, k_steps, n_head, n_head_kv, budget, sorted_sel, stream);
        } else {
            err = launch_batch_multi_splitk_once<64, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, k_steps, n_head, n_head_kv, budget, sorted_sel, stream);
        }
        return (int32_t)err;
    }

    const int32_t split_k = resolve_qsa_split_k(b_len);
    if (split_k == 4) {
        err = launch_batch_splitk_once<4, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, n_head, n_head_kv, budget, stream);
    } else if (split_k == 8) {
        err = launch_batch_splitk_once<8, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, n_head, n_head_kv, budget, stream);
    } else if (split_k == 16) {
        err = launch_batch_splitk_once<16, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, n_head, n_head_kv, budget, stream);
    } else if (split_k == 32) {
        err = launch_batch_splitk_once<32, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, n_head, n_head_kv, budget, stream);
    } else {
        err = launch_batch_splitk_once<64, NVFP4>(q, slots, base, gate, out_q8, pos_dev, b_len, n_head, n_head_kv, budget, stream);
    }
    return (int32_t)err;
}


extern "C" {

int32_t barbatos_qwen4_qsa_q_prep_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head <= 0) return 0;
    if (head_dim != 256 || pos_start < 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_q_prep_kernel, dim3((unsigned)((int64_t)rows * n_head)), dim3(256), 0, stream,
        q_proj, q_norm, q_out, gate_out, pos_start, (const int32_t*)nullptr, n_head, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_q_prep_dpos_f32(
    const float* q_proj,
    const float* q_norm,
    float* q_out,
    float* gate_out,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head <= 0) return 0;
    if (head_dim != 256) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_q_prep_kernel, dim3((unsigned)((int64_t)rows * n_head)), dim3(256), 0, stream,
        q_proj, q_norm, q_out, gate_out, 0, pos_dev, n_head, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_kv_commit_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256 || pos_start < 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<false>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, k_cache, v_cache, (uint8_t*)nullptr, (uint8_t*)nullptr, pos_start, (const int32_t*)nullptr, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256 || pos_start < 0 || k_scl == nullptr || v_scl == nullptr) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<true>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, k_cache, v_cache, k_scl, v_scl, pos_start, (const int32_t*)nullptr, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_kv_commit_dpos_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<false>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, k_cache, v_cache, (uint8_t*)nullptr, (uint8_t*)nullptr, 0, pos_dev, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256 || k_scl == nullptr || v_scl == nullptr) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<true>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, k_cache, v_cache, k_scl, v_scl, 0, pos_dev, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_indexer_prep_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    int32_t pos_start,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (pos_start < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows > 4) {
        const unsigned max_blocks = (unsigned)((rows + 3) / 4 + 1);
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_indexer_prep_parallel_kernel, dim3((unsigned)((int64_t)rows * 4 + max_blocks)), dim3(128), 0, stream,
            idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, (const float*)idx_k_raw_cache, idx_k_blk_cache,
            pos_start, (const int32_t*)nullptr, rows, max_ctx, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
        if (err != cudaSuccess) return (int32_t)err;
        const unsigned ring_ctas = (unsigned)min(rows, QSA_IDX_RAW_RING);
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_indexer_ring_update_kernel, dim3(ring_ctas), dim3(128), 0, stream,
            idx_k_in, idx_k_raw_cache, pos_start, (const int32_t*)nullptr, rows, max_ctx, (const QsaBatchSlot*)nullptr);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_indexer_prep_kernel, dim3((unsigned)((int64_t)rows * 4 + 1)), dim3(128), 0, stream,
        idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        pos_start, (const int32_t*)nullptr, rows, max_ctx, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_indexer_prep_dpos_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows > 4) {
        const unsigned max_blocks = (unsigned)((rows + 3) / 4 + 1);
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_indexer_prep_parallel_kernel, dim3((unsigned)((int64_t)rows * 4 + max_blocks)), dim3(128), 0, stream,
            idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, (const float*)idx_k_raw_cache, idx_k_blk_cache,
            0, pos_dev, rows, max_ctx, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
        if (err != cudaSuccess) return (int32_t)err;
        const unsigned ring_ctas = (unsigned)min(rows, QSA_IDX_RAW_RING);
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_indexer_ring_update_kernel, dim3(ring_ctas), dim3(128), 0, stream,
            idx_k_in, idx_k_raw_cache, 0, pos_dev, rows, max_ctx, (const QsaBatchSlot*)nullptr);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_indexer_prep_kernel, dim3((unsigned)((int64_t)rows * 4 + 1)), dim3(128), 0, stream,
        idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        0, pos_dev, rows, max_ctx, n_rot, rope_theta, eps, (const QsaBatchSlot*)nullptr);
}

int32_t barbatos_qwen4_qsa_attn_gate_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || n_head <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256 || pos_start < 0) return (int32_t)cudaErrorInvalidValue;
    if (n_head == n_head_kv * 8) {
        if (rows >= 16 && (pos_start + rows) <= budget) {
            dim3 grid((unsigned)n_head_kv, (unsigned)((rows + 1) / 2));
            return (int32_t)barbatos_launch_pdl(
                qwen4_qsa_prefill_exact_gqa8_bk32_mma_kernel<false>, grid, dim3(128), 0, stream,
                q, gate, k_cache, v_cache, nullptr, nullptr, out, rows, pos_start, n_head, n_head_kv,
                (const QsaBatchSlot*)nullptr, (const int32_t*)nullptr);
        }
        qwen4_qsa_attn_gate_gqa8_kernel<<<(unsigned)((int64_t)rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
            pos_start, nullptr, n_head, n_head_kv, budget);
        return (int32_t)cudaGetLastError();
    }
    qwen4_qsa_attn_gate_kernel<<<(unsigned)((int64_t)rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        pos_start, nullptr, n_head, n_head_kv, head_dim, budget);
    return (int32_t)cudaGetLastError();
}

static int32_t qwen4_qsa_attn_gate_dpos_impl(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || n_head <= 0 || n_head_kv <= 0) return 0;
    if (head_dim != 256) return (int32_t)cudaErrorInvalidValue;
    if (n_head == n_head_kv * 8) {
        qwen4_qsa_attn_gate_gqa8_kernel<<<(unsigned)((int64_t)rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
            0, pos_dev, n_head, n_head_kv, budget);
        return (int32_t)cudaGetLastError();
    }
    qwen4_qsa_attn_gate_kernel<<<(unsigned)((int64_t)rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        0, pos_dev, n_head, n_head_kv, head_dim, budget);
    return (int32_t)cudaGetLastError();
}

static int32_t launch_qsa_splitk_rows(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream,
    const uint8_t* k_scl = nullptr,
    const uint8_t* v_scl = nullptr,
    bool nvfp4 = false,
    bool hist_prezeroed = false
) {
    uint8_t* base = static_cast<uint8_t*>(split_scratch);

    cudaError_t err = launch_qsa_sparse_stage0_single(
        idx_q, idx_k_blk, base, rows, pos_start, pos_dev, budget, stream, hist_prezeroed);
    if (err != cudaSuccess) return (int32_t)err;

    const int32_t split_k = resolve_qsa_split_k(1);
    if (nvfp4) {
        if (split_k == 4) {
            err = launch_splitk_once<4, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 8) {
            err = launch_splitk_once<8, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 16) {
            err = launch_splitk_once<16, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 32) {
            err = launch_splitk_once<32, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else {
            err = launch_splitk_once<64, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        }
    } else if (split_k == 4) {
        err = launch_splitk_once<4, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 8) {
        err = launch_splitk_once<8, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 16) {
        err = launch_splitk_once<16, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 32) {
        err = launch_splitk_once<32, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else {
        err = launch_splitk_once<64, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    }
    return (int32_t)err;
}

int32_t barbatos_qwen4_qsa_prep_all_1row_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || (pos_dev == nullptr && pos_start < 0)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_1row_kernel<false>, dim3(grid), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, k_cache, v_cache, nullptr, nullptr, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        pos_start, pos_dev, max_ctx, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || (pos_dev == nullptr && pos_start < 0)
        || k_scl == nullptr || v_scl == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_1row_kernel<true>, dim3(grid), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, k_cache, v_cache, k_scl, v_scl, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        pos_start, pos_dev, max_ctx, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 256 || pos_start < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 1 && rows <= 8 && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_splitk_rows(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch,
            rows, pos_start, nullptr, n_head, n_head_kv, budget, stream);
    }
    if (rows > 8 && rows <= 2048
        && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_prefill_2stage<false>(
            q, gate, k_cache, v_cache, nullptr, nullptr, idx_q, idx_k_blk,
            out, split_scratch, rows, pos_start, n_head, n_head_kv, budget, stream);
    }
    return barbatos_qwen4_qsa_attn_gate_f32(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        rows, pos_start, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 256) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 1 && rows <= 8 && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_splitk_rows(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch,
            rows, 0, pos_dev, n_head, n_head_kv, budget, stream);
    }
    return qwen4_qsa_attn_gate_dpos_impl(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        rows, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || rows > 8 || n_head != 16 || n_head_kv != 2 || split_scratch == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        rows, 0, pos_dev, n_head, n_head_kv, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (n_head != 16 || n_head_kv != 2 || split_scratch == nullptr || (pos_dev == nullptr && pos_start < 0)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        1, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
}

int32_t barbatos_qwen4_qsa_prep_all_batch_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (b_len <= 0) return 0;
    if (b_len > 128 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || slots_dev == nullptr || pos_dev == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_batch_kernel<false>, dim3(gx, 1u, (unsigned)b_len), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev,
        n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (b_len <= 0) return 0;
    if (b_len > 128 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || slots_dev == nullptr || pos_dev == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_batch_kernel<true>, dim3(gx, 1u, (unsigned)b_len), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev,
        n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_batch_multi_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (total_rows <= 0) return 0;
    if (total_rows > 128 || k_steps <= 0 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || slots_dev == nullptr || pos_dev == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_batch_multi_kernel<false>, dim3(gx, 1u, (unsigned)total_rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev,
        k_steps, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (total_rows <= 0) return 0;
    if (total_rows > 128 || k_steps <= 0 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || slots_dev == nullptr || pos_dev == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_batch_multi_kernel<true>, dim3(gx, 1u, (unsigned)total_rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev,
        k_steps, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_splitk_q8_batch_impl<false>(
        q, gate, idx_q, slots_dev, out_q8, split_scratch, pos_dev,
        b_len, 1, n_head, n_head_kv, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t b_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_splitk_q8_batch_impl<true>(
        q, gate, idx_q, slots_dev, out_q8, split_scratch, pos_dev,
        b_len, 1, n_head, n_head_kv, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_splitk_q8_batch_impl<false>(
        q, gate, idx_q, slots_dev, out_q8, split_scratch, pos_dev,
        total_rows, k_steps, n_head, n_head_kv, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slots_dev,
    void* out_q8,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return qsa_attn_gate_splitk_q8_batch_impl<true>(
        q, gate, idx_q, slots_dev, out_q8, split_scratch, pos_dev,
        total_rows, k_steps, n_head, n_head_kv, budget, stream);
}

// NVFP4 -> FP8 dequantize for one layer's KV region [0, seq): used by the
// prefill bridge (exact MMA and sparse prefill kernels stay FP8 in v1 and
// read the shadow). Grid: (seq * n_head_kv), Block: 256.
__global__ void __launch_bounds__(256) qwen4_qsa_nvfp4_dequant_kernel(
    const uint8_t* __restrict__ k_packed,
    const uint8_t* __restrict__ v_packed,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    uint8_t* __restrict__ k_out,
    uint8_t* __restrict__ v_out,
    int32_t seq_len,
    int32_t n_head_kv
) {
    const int rh = blockIdx.x;
    const int32_t pos = rh / n_head_kv;
    if (pos >= seq_len) return;
    const int hk = rh % n_head_kv;
    const int d = threadIdx.x;
    const size_t row = (size_t)pos * n_head_kv + hk;
    const size_t m_off = row * 32 + ((d >> 4) << 1);
    const size_t p_off = row * 128 + (d >> 1);
    const uint16_t km = __ldg(reinterpret_cast<const uint16_t*>(k_scl + m_off));
    const uint16_t vm = __ldg(reinterpret_cast<const uint16_t*>(v_scl + m_off));
    const uint8_t kb = __ldg(k_packed + p_off);
    const uint8_t vb = __ldg(v_packed + p_off);
    const float2 kms = __half22float2(fp8x2_e4m3_to_half2(km));
    const float2 vms = __half22float2(fp8x2_e4m3_to_half2(vm));
    const uint32_t kc = (d & 1) ? (uint32_t)(kb >> 4) : (uint32_t)(kb & 0xfu);
    const uint32_t vc = (d & 1) ? (uint32_t)(vb >> 4) : (uint32_t)(vb & 0xfu);
    k_out[row * 256 + d] = f32_to_fp8_e4m3(fmaf((float)kc, kms.y, kms.x));
    v_out[row * 256 + d] = f32_to_fp8_e4m3(fmaf((float)vc, vms.y, vms.x));
}

static int32_t nvfp4_dequant_to_shadow(
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    uint8_t* shadow_k,
    uint8_t* shadow_v,
    int32_t seq_len,
    int32_t n_head_kv,
    void* stream
) {
    if (seq_len <= 0) return 0;
    if (shadow_k == nullptr || shadow_v == nullptr) return (int32_t)cudaErrorInvalidValue;
    qwen4_qsa_nvfp4_dequant_kernel<<<(unsigned)((int64_t)seq_len * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
        k_cache, v_cache, k_scl, v_scl, shadow_k, shadow_v, seq_len, n_head_kv);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (n_head != 16 || n_head_kv != 2 || split_scratch == nullptr || (pos_dev == nullptr && pos_start < 0)
        || k_scl == nullptr || v_scl == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        1, pos_start, pos_dev, n_head, n_head_kv, budget, stream, k_scl, v_scl, true);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || rows > 8 || n_head != 16 || n_head_kv != 2 || split_scratch == nullptr
        || k_scl == nullptr || v_scl == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        rows, 0, pos_dev, n_head, n_head_kv, budget, stream, k_scl, v_scl, true);
}

// NVFP4 dispatcher mirroring barbatos_qwen4_qsa_attn_gate_splitk_f32:
// rows 1..=8 attend natively via split-K; rows 9..=2048 (n_head=16, n_head_kv=2) attend
// natively via 2-stage NVFP4 prefill (zero shadow dequant); only non-standard fallback
// shapes use the FP8 shadow bridge.
int32_t barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    uint8_t* shadow_k,
    uint8_t* shadow_v,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 256 || pos_start < 0 || k_scl == nullptr || v_scl == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (rows >= 1 && rows <= 8 && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_splitk_rows(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch,
            rows, pos_start, nullptr, n_head, n_head_kv, budget, stream, k_scl, v_scl, true);
    }
    if (rows > 8 && rows <= 2048 && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_prefill_2stage<true>(
            q, gate, k_cache, v_cache, k_scl, v_scl, idx_q, idx_k_blk,
            out, split_scratch, rows, pos_start, n_head, n_head_kv, budget, stream);
    }
    const int32_t dq = nvfp4_dequant_to_shadow(
        k_cache, v_cache, k_scl, v_scl, shadow_k, shadow_v,
        pos_start + rows, n_head_kv, stream);
    if (dq != 0) return dq;
    return barbatos_qwen4_qsa_attn_gate_splitk_f32(
        q, gate, shadow_k, shadow_v, idx_q, idx_k_blk, out, split_scratch,
        rows, pos_start, n_head, n_head_kv, head_dim, budget, stream);
}

// NVFP4 dpos dispatcher: rows 1..=8 native; rows > 8 via the shadow bridge
// into the FP8 dpos implementation. The dequant length for dpos is bounded
// by the caller's max sequence (pos is on device); callers pass seq_cap.
int32_t barbatos_qwen4_qsa_attn_gate_splitk_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    uint8_t* shadow_k,
    uint8_t* shadow_v,
    int32_t rows,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    int32_t seq_cap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (head_dim != 256 || k_scl == nullptr || v_scl == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (rows >= 1 && rows <= 8 && n_head == 16 && n_head_kv == 2 && split_scratch != nullptr) {
        return launch_qsa_splitk_rows(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out, nullptr, split_scratch,
            rows, 0, pos_dev, n_head, n_head_kv, budget, stream, k_scl, v_scl, true);
    }
    const int32_t dq = nvfp4_dequant_to_shadow(
        k_cache, v_cache, k_scl, v_scl, shadow_k, shadow_v,
        seq_cap, n_head_kv, stream);
    if (dq != 0) return dq;
    return qwen4_qsa_attn_gate_dpos_impl(
        q, gate, shadow_k, shadow_v, idx_q, idx_k_blk, out,
        rows, pos_dev, n_head, n_head_kv, head_dim, budget, stream);
}

void barbatos_set_qsa_split_k(int32_t split_k) {
    int32_t clamped = 0;
    if (split_k <= 0) {
        clamped = 0; // batch-adaptive auto
    } else if (split_k <= 4) {
        clamped = 4;
    } else if (split_k <= 8) {
        clamped = 8;
    } else if (split_k <= 16) {
        clamped = 16;
    } else if (split_k <= 32) {
        clamped = 32;
    } else {
        clamped = 64;
    }
    g_qsa_split_k.store(clamped, std::memory_order_relaxed);
}

void barbatos_set_qsa_radix_decode(int32_t enabled) {
    // < 0 restores env default; 0 = legacy 64-bin; > 0 = 1-pass split-B FP16-radix
    g_qsa_radix_decode.store(enabled < 0 ? -1 : (enabled ? 1 : 0), std::memory_order_relaxed);
}

void barbatos_set_qsa_batch_shared_kv(int32_t enabled) {
    // < 0 restores BARBATOS_QWEN4_QSA_BATCH_SHARED_KV env default; 0 = legacy B*K rows; > 0 = shared-KV BatchSpec
    g_qsa_batch_shared_kv.store(enabled < 0 ? -1 : (enabled ? 1 : 0), std::memory_order_relaxed);
}

void barbatos_set_qsa_prefill_sparse_2row(int32_t enabled) {
    // < 0 restores BARBATOS_QWEN4_QSA_SPARSE_2ROW env default; 0 = 1-row legacy; > 0 = 2-row packed GQA-8
    g_qsa_prefill_sparse_2row.store(enabled < 0 ? -1 : (enabled ? 1 : 0), std::memory_order_relaxed);
}

void barbatos_qwen4_qsa_scratch_sel_layout(
    size_t* row_stride,
    size_t* off_sel_blk,
    size_t* off_sel_cnt
) {
    if (row_stride != nullptr) *row_stride = QSA_ROW_SCRATCH;
    if (off_sel_blk != nullptr) *off_sel_blk = QSA_OFF_SEL_BLK;
    if (off_sel_cnt != nullptr) *off_sel_cnt = QSA_OFF_SEL_CNT;
}

int32_t barbatos_qwen4_qsa_sparse_select_f32(
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t budget,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows > 8 || idx_q == nullptr || idx_k_blk == nullptr || split_scratch == nullptr
        || budget <= 0 || (pos_dev == nullptr && pos_start < 0)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)launch_qsa_sparse_stage0_single(
        idx_q, idx_k_blk, static_cast<uint8_t*>(split_scratch),
        rows, pos_start, pos_dev, budget, stream);
}

int32_t barbatos_qwen4_qsa_sparse_select_batch_f32(
    const float* idx_q,
    const void* slots_dev,
    void* split_scratch,
    const int32_t* pos_dev,
    int32_t total_rows,
    int32_t k_steps,
    int32_t budget,
    void* stream
) {
    if (total_rows <= 0) return 0;
    if (total_rows > 128 || k_steps <= 0 || k_steps > 8 || (total_rows % k_steps) != 0
        || idx_q == nullptr || slots_dev == nullptr || split_scratch == nullptr
        || pos_dev == nullptr || budget <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)launch_qsa_sparse_stage0_batch(
        idx_q, static_cast<const QsaBatchSlot*>(slots_dev),
        static_cast<uint8_t*>(split_scratch),
        pos_dev, total_rows, k_steps, budget, stream);
}

}  // extern "C"

#if defined(__linux__)
namespace {

template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_all_packed_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ idx_k_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    const QsaBatchSlot* __restrict__ slots,
    const int32_t* __restrict__ pos_dev,
    const int32_t* __restrict__ row_start_len,
    int32_t total_rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int r = blockIdx.z;
    const QsaBatchSlot sl = slots[r];
    const int32_t pos = pos_dev[r];
    const int32_t max_ctx = sl.max_ctx;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const float* q_proj_r = q_proj + (size_t)r * (size_t)(n_head * 2 * head_dim);
        float* q_out_r = q_out + (size_t)r * (size_t)(n_head * head_dim);
        float* gate_out_r = gate_out + (size_t)r * (size_t)(n_head * head_dim);
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj_r[src_base + d];
        gate_out_r[dst_base + d] = q_proj_r[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out_r[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (pos < 0 || pos >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const float* k_proj_r = k_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        const float* v_proj_r = v_proj + (size_t)r * (size_t)(n_head_kv * head_dim);
        uint8_t* k_cache = reinterpret_cast<uint8_t*>(sl.k_cache);
        uint8_t* v_cache = reinterpret_cast<uint8_t*>(sl.v_cache);
        uint8_t* k_scl = reinterpret_cast<uint8_t*>(sl.k_scl);
        uint8_t* v_scl = reinterpret_cast<uint8_t*>(sl.v_scl);
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;
        const float kv = k_proj_r[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj_r[src_base + d], pos, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj_r[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, pos, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float* idx_q_in_r = idx_q_in + (size_t)r * 512;
        float* idx_q_out_r = idx_q_out + (size_t)r * 512;
        const float qv = (d < 128) ? idx_q_in_r[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out_r[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    const int row_len = row_start_len[r];
    if (row_len <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    float* idx_k_raw_cache = reinterpret_cast<float*>(sl.idx_k_raw_cache);
    uint8_t* idx_k_blk_cache = reinterpret_cast<uint8_t*>(sl.idx_k_blk_cache);
    const int safe_len = (r + row_len <= total_rows) ? row_len : (total_rows - r);
    for (int st = 0; st < safe_len; ++st) {
        const int r_cur = r + st;
        const int32_t pos_cur = pos_dev[r_cur];
        const float* idx_k_in_r = idx_k_in + (size_t)r_cur * 128;
        if (pos_cur >= 0 && pos_cur < max_ctx && d < 128) {
            idx_k_raw_cache[(size_t)(pos_cur & (QSA_IDX_RAW_RING - 1)) * 128 + d] = idx_k_in_r[d];
        }
        __syncthreads();
        if (pos_cur >= 0 && (pos_cur & 3) == 3 && pos_cur < max_ctx) {
            const int b = pos_cur >> 2;
            const int p0 = b << 2;
            const int rb = p0 & (QSA_IDX_RAW_RING - 1);
            const float mean_k = (d < 128) ? (0.25f * (
                idx_k_raw_cache[(size_t)(rb + 0) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 1) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 2) * 128 + d] +
                idx_k_raw_cache[(size_t)(rb + 3) * 128 + d])) : 0.0f;
            float sq = warp_sum_qsa(mean_k * mean_k);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            __syncthreads();
            if (d < 128) {
                float out_v = s_v[d];
                if (d < n_rot) {
                    const int i = (d < half) ? d : (d - half);
                    float sv, cv;
                    qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                    out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                       : (s_v[i + half] * cv + s_v[i] * sv);
                }
                idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            }
            __syncthreads();
        }
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_qsa_prep_all_packed_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    const int32_t* row_start_len,
    int32_t total_rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (total_rows < 1 || total_rows > 24 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!q_proj || !k_proj || !v_proj || !q_norm || !k_norm || !idx_q_in || !idx_k_in
        || !idx_q_norm || !idx_k_norm) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!q_out || !gate_out || !idx_q_out || !slots_dev || !pos_dev || !row_start_len) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_packed_kernel<false>,
        dim3(gx, 1u, (unsigned)total_rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev, row_start_len,
        total_rows, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    float* idx_q_out,
    const void* slots_dev,
    const int32_t* pos_dev,
    const int32_t* row_start_len,
    int32_t total_rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (total_rows < 1 || total_rows > 24 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!q_proj || !k_proj || !v_proj || !q_norm || !k_norm || !idx_q_in || !idx_k_in
        || !idx_q_norm || !idx_k_norm) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!q_out || !gate_out || !idx_q_out || !slots_dev || !pos_dev || !row_start_len) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_packed_kernel<true>,
        dim3(gx, 1u, (unsigned)total_rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, idx_q_out, (const QsaBatchSlot*)slots_dev, pos_dev, row_start_len,
        total_rows, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows < 0 || n_head_kv < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || n_head_kv == 0) return 0;
    if (head_dim != 256 || !k_proj || !v_proj || !k_norm || !slot_dev || !pos_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<false>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, (uint8_t*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr, 0, pos_dev, 0,
        n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)slot_dev);
}

int32_t barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
    const float* k_proj,
    const float* v_proj,
    const float* k_norm,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows < 0 || n_head_kv < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || n_head_kv == 0) return 0;
    if (head_dim != 256 || !k_proj || !v_proj || !k_norm || !slot_dev || !pos_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_kv_commit_kernel<true>, dim3((unsigned)((int64_t)rows * n_head_kv)), dim3(256), 0, stream,
        k_proj, v_proj, k_norm, (uint8_t*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr, (uint8_t*)nullptr, 0, pos_dev, 0,
        n_head_kv, head_dim, n_rot, rope_theta, eps, (const QsaBatchSlot*)slot_dev);
}

int32_t barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* idx_q_out,
    const void* slot_dev,
    const int32_t* pos_dev,
    int32_t rows,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (!idx_q_in || !idx_k_in || !idx_q_norm || !idx_k_norm || !idx_q_out || !slot_dev || !pos_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const QsaBatchSlot* sd = (const QsaBatchSlot*)slot_dev;
    if (rows > 4) {
        const unsigned max_blocks = (unsigned)((rows + 3) / 4 + 1);
        cudaError_t err = barbatos_launch_pdl(
            qwen4_qsa_indexer_prep_parallel_kernel, dim3((unsigned)((int64_t)rows * 4 + max_blocks)), dim3(128), 0, stream,
            idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, (const float*)nullptr, (uint8_t*)nullptr,
            0, pos_dev, rows, 0, n_rot, rope_theta, eps, sd);
        if (err != cudaSuccess) return (int32_t)err;
        const unsigned ring_ctas = (unsigned)min(rows, QSA_IDX_RAW_RING);
        return (int32_t)barbatos_launch_pdl(
            qwen4_qsa_indexer_ring_update_kernel, dim3(ring_ctas), dim3(128), 0, stream,
            idx_k_in, (float*)nullptr, 0, pos_dev, rows, 0, sd);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_indexer_prep_kernel, dim3((unsigned)((int64_t)rows * 4 + 1)), dim3(128), 0, stream,
        idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, (float*)nullptr, (uint8_t*)nullptr,
        0, pos_dev, rows, 0, n_rot, rope_theta, eps, sd);
}

int32_t barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slot_dev,
    const int32_t* pos_dev,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t regime,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return launch_qsa_prefill_slot_dpos_2stage<false>(
        q, gate, idx_q, (const QsaBatchSlot*)slot_dev, pos_dev, out, split_scratch,
        rows, regime, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
    const float* q,
    const float* gate,
    const float* idx_q,
    const void* slot_dev,
    const int32_t* pos_dev,
    float* out,
    void* split_scratch,
    int32_t rows,
    int32_t regime,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    return launch_qsa_prefill_slot_dpos_2stage<true>(
        q, gate, idx_q, (const QsaBatchSlot*)slot_dev, pos_dev, out, split_scratch,
        rows, regime, n_head, n_head_kv, head_dim, budget, stream);
}

int32_t barbatos_qwen4_qsa_prefill_2stage_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    size_t split_scratch_bytes,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (rows > 2048 || pos_start < 0 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0
        || budget < 8 || !q || !gate || !k_cache || !v_cache || !idx_q || !idx_k_blk
        || !out || !split_scratch || split_scratch_bytes == 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_prefill_2stage<false>(
        q, gate, k_cache, v_cache, nullptr, nullptr, idx_q, idx_k_blk,
        out, split_scratch, rows, pos_start, n_head, n_head_kv, budget, stream,
        split_scratch_bytes);
}

int32_t barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* split_scratch,
    size_t split_scratch_bytes,
    int32_t rows,
    int32_t pos_start,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t budget,
    void* stream
) {
    if (rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (rows > 2048 || pos_start < 0 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0
        || budget < 8 || !q || !gate || !k_cache || !v_cache || !k_scl || !v_scl
        || !idx_q || !idx_k_blk || !out || !split_scratch || split_scratch_bytes == 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_prefill_2stage<true>(
        q, gate, k_cache, v_cache, k_scl, v_scl, idx_q, idx_k_blk,
        out, split_scratch, rows, pos_start, n_head, n_head_kv, budget, stream,
        split_scratch_bytes);
}

int32_t barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (rows > 128 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0
        || (pos_dev == nullptr && pos_start < 0) || max_ctx <= 0
        || !q_proj || !k_proj || !v_proj || !q_norm || !k_norm
        || !idx_q_in || !idx_k_in || !idx_q_norm || !idx_k_norm
        || !q_out || !gate_out || !k_cache || !v_cache
        || !idx_q_out || !idx_k_raw_cache || !idx_k_blk_cache) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_dpos_multi_kernel<false>,
        dim3(gx, 1u, (unsigned)rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, k_cache, v_cache, (uint8_t*)nullptr, (uint8_t*)nullptr,
        idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        static_cast<uint8_t*>(split_scratch),
        rows, pos_start, pos_dev, max_ctx, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_raw_cache,
    uint8_t* idx_k_blk_cache,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    if (rows > 128 || head_dim != 256 || n_head <= 0 || n_head_kv <= 0
        || (pos_dev == nullptr && pos_start < 0) || max_ctx <= 0
        || !q_proj || !k_proj || !v_proj || !q_norm || !k_norm
        || !idx_q_in || !idx_k_in || !idx_q_norm || !idx_k_norm
        || !q_out || !gate_out || !k_cache || !v_cache || !k_scl || !v_scl
        || !idx_q_out || !idx_k_raw_cache || !idx_k_blk_cache) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_all_dpos_multi_kernel<true>,
        dim3(gx, 1u, (unsigned)rows), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm, idx_k_norm,
        q_out, gate_out, k_cache, v_cache, k_scl, v_scl,
        idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        static_cast<uint8_t*>(split_scratch),
        rows, pos_start, pos_dev, max_ctx, n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || rows > 8 || n_head != 16 || n_head_kv != 2
        || (pos_dev == nullptr && pos_start < 0) || budget <= 0
        || !q || !gate || !k_cache || !v_cache || !idx_q || !idx_k_blk
        || !out_q8 || !split_scratch) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream,
        nullptr, nullptr, false, /*hist_prezeroed=*/true);
}

int32_t barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    void* out_q8,
    void* split_scratch,
    int32_t rows,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    if (rows <= 0 || rows > 8 || n_head != 16 || n_head_kv != 2
        || (pos_dev == nullptr && pos_start < 0) || budget <= 0
        || !q || !gate || !k_cache || !v_cache || !k_scl || !v_scl
        || !idx_q || !idx_k_blk || !out_q8 || !split_scratch) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return launch_qsa_splitk_rows(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, nullptr, out_q8, split_scratch,
        rows, pos_start, pos_dev, n_head, n_head_kv, budget, stream,
        k_scl, v_scl, true, /*hist_prezeroed=*/true);
}

}  // extern "C"
#endif

// ---- DDTree + Twig Hybrid Tree QSA Kernels (B=1, T <= 24, FP8 & NVFP4) ----
namespace {

template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_prep_tree_kernel(
    const float* __restrict__ q_proj,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ idx_q_in,
    const float* __restrict__ idx_k_in,
    const float* __restrict__ idx_q_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint8_t* __restrict__ k_scl,
    uint8_t* __restrict__ v_scl,
    float* __restrict__ idx_q_out,
    float* __restrict__ idx_k_tree_save,
    uint8_t* __restrict__ split_scratch,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int u = (int)blockIdx.z;
    if (u >= tree_nodes) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int32_t pos0 = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int32_t rope_pos = pos0 + (int32_t)tree_meta->depth[u];
    const int32_t kv_slot = pos0 + u;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;
    __shared__ float s_v[256];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    if (bid < n_head) {
        const int h = bid;
        const float* q_proj_u = q_proj + (size_t)u * (size_t)(n_head * 2 * head_dim);
        float* q_out_u = q_out + (size_t)u * (size_t)(n_head * head_dim);
        float* gate_out_u = gate_out + (size_t)u * (size_t)(n_head * head_dim);
        const size_t src_base = (size_t)h * (2 * head_dim);
        const size_t dst_base = (size_t)h * head_dim;
        const float qv = q_proj_u[src_base + d];
        gate_out_u[dst_base + d] = q_proj_u[src_base + head_dim + d];
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(rope_pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        q_out_u[dst_base + d] = out_v;
        return;
    }

    if (bid < n_head + n_head_kv) {
        if (kv_slot < 0 || kv_slot >= max_ctx) {
            barbatos_pdl_launch_dependents();
            return;
        }
        const int hk = bid - n_head;
        const float* k_proj_u = k_proj + (size_t)u * (size_t)(n_head_kv * head_dim);
        const float* v_proj_u = v_proj + (size_t)u * (size_t)(n_head_kv * head_dim);
        const size_t src_base = (size_t)hk * head_dim;
        const size_t dst_base = ((size_t)kv_slot * n_head_kv + hk) * head_dim;
        const float kv = k_proj_u[src_base + d];
        if (NVFP4) {
            nvfp4_store_elem(v_cache, v_scl, v_proj_u[src_base + d], kv_slot, hk, n_head_kv, d);
        } else {
            v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj_u[src_base + d]);
        }
        float sq = warp_sum_qsa(kv * kv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_v[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();
        float out_v = s_v[d];
        if (d < n_rot) {
            const int i = (d < half) ? d : (d - half);
            float sv, cv;
            qsa_rope_sincos(rope_pos, i, n_rot, rope_theta, sv, cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        barbatos_pdl_launch_dependents();
        if (NVFP4) {
            nvfp4_store_elem(k_cache, k_scl, out_v, kv_slot, hk, n_head_kv, d);
        } else {
            k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
        }
        return;
    }

    const int ibid = bid - (n_head + n_head_kv);
    if (ibid < 4) {
        const float* idx_q_in_u = idx_q_in + (size_t)u * 512;
        float* idx_q_out_u = idx_q_out + (size_t)u * 512;
        const float qv = (d < 128) ? idx_q_in_u[(size_t)ibid * 128 + d] : 0.0f;
        float sq = warp_sum_qsa(qv * qv);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_qsa(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_v[d] = qv * s_red[0] * idx_q_norm[d];
        __syncthreads();
        if (d < 128) {
            float out_v = s_v[d];
            if (d < n_rot) {
                const int i = (d < half) ? d : (d - half);
                float sv, cv;
                qsa_rope_sincos(rope_pos, i, n_rot, rope_theta, sv, cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_q_out_u[(size_t)ibid * 128 + d] = out_v;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // ibid == 4: save raw idx_k[u] for post-accept compaction (do NOT mutate prefix idx_k_raw/idx_k_blk!)
    if (idx_k_tree_save != nullptr && idx_k_in != nullptr && d < 128) {
        idx_k_tree_save[(size_t)u * 128 + d] = idx_k_in[(size_t)u * 128 + d];
    }
    if (split_scratch != nullptr && u == 0) {
        int32_t* gh = reinterpret_cast<int32_t*>(split_scratch + QSA_OFF_G_HIST);
        gh[d] = 0;
    }
    barbatos_pdl_launch_dependents();
}

template <int SPLIT_K, bool NVFP4>
__global__ void __launch_bounds__(256, 2) qwen4_qsa_decode_splitk_gqa8_tree_kernel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ k_scl,
    const uint8_t* __restrict__ v_scl,
    uint8_t* __restrict__ scratch_base,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget
) {
    const int hk = blockIdx.x;
    const int sk = blockIdx.y;
    const int r_base = blockIdx.z * 4;
    const int n_rg = min(4, tree_nodes - r_base);
    if (n_rg <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = hk * 8 + warp;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[4][8][256];
    __shared__ float s_k[4][256];
    __shared__ float s_v[4][256];

    barbatos_pdl_wait();
    const int32_t pos0 = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int32_t n_nodes = max(1, min(tree_nodes, tree_meta->n_nodes));

    uint32_t mask_g[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            mask_g[g] = tree_meta->tree_mask[r_base + g];
            const size_t q_base = ((size_t)(r_base + g) * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_q[g][warp][lane + i * 32] = q[q_base + lane + i * 32] * scale;
            }
        } else {
            mask_g[g] = 0u;
        }
    }

    float od[4][8];
    float m_run[4];
    float l_run[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        m_run[g] = -INFINITY;
        l_run[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) od[g][i] = 0.0f;
    }

    auto load_kv_tile = [&](int t0, int n_t) {
        const int ld_u = tid >> 6;
        const int ld_c = (tid & 63) << 2;
        if (ld_u < n_t) {
            if (NVFP4) {
                nvfp4_load4_kv_warp(
                    k_cache, k_scl, v_cache, v_scl, t0 + ld_u, hk, n_head_kv, ld_c,
                    reinterpret_cast<float4*>(&s_k[ld_u][ld_c]),
                    reinterpret_cast<float4*>(&s_v[ld_u][ld_c]));
            } else {
                const size_t kv_base = ((size_t)(t0 + ld_u) * n_head_kv + hk) * 256 + ld_c;
                const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache + kv_base);
                const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache + kv_base);
                const float2 kf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 & 0xffffu)));
                const float2 kf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(k4 >> 16)));
                const float2 vf0 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 & 0xffffu)));
                const float2 vf1 = __half22float2(fp8x2_e4m3_to_half2((uint16_t)(v4 >> 16)));
                *reinterpret_cast<float4*>(&s_k[ld_u][ld_c]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                *reinterpret_cast<float4*>(&s_v[ld_u][ld_c]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
        }
        __syncthreads();
    };

    auto attend_row_u = [&](int g, int u) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(s_q[g][warp][lane + i * 32], s_k[u][lane + i * 32], dot);
        }
        const float score = warp_sum_qsa(dot);
        const float m_new = fmaxf(m_run[g], score);
        const float alpha = __expf(m_run[g] - m_new);
        const float p = __expf(score - m_new);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            od[g][i] = fmaf(p, s_v[u][lane + i * 32], od[g][i] * alpha);
        }
        l_run[g] = l_run[g] * alpha + p;
        m_run[g] = m_new;
    };

    const int tree_tiles = (n_nodes + 3) >> 2;
    if ((pos0 + 1) <= budget) {
        // Dense prefix [0..pos0-1] + ancestor-masked in-tree slots [pos0..pos0+n_nodes-1]
        const int prefix_tiles = (pos0 + 3) >> 2;
        const int total_tiles = prefix_tiles + tree_tiles;
        const int tile_start = (total_tiles * sk) / SPLIT_K;
        const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = tile_start; ti < tile_end; ++ti) {
            if (ti < prefix_tiles) {
                const int t0 = ti << 2;
                const int n_t = min(4, pos0 - t0);
                load_kv_tile(t0, n_t);
                for (int u_t = 0; u_t < n_t; ++u_t) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (g < n_rg) attend_row_u(g, u_t);
                    }
                }
            } else {
                const int v0 = (ti - prefix_tiles) << 2;
                const int n_t = min(4, n_nodes - v0);
                load_kv_tile(pos0 + v0, n_t);
                for (int u_t = 0; u_t < n_t; ++u_t) {
                    const int v = v0 + u_t;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (g < n_rg && ((mask_g[g] >> v) & 1u)) {
                            attend_row_u(g, u_t);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // Sparse prefix [0..pos0-1] (shared Stage-0 root selection + local window) + masked in-tree slots
        const int seq0 = pos0 + 1;
        const int local_start0 = max(0, min(pos0, (seq0 - (budget / 2)) & ~3));
        const int32_t* sel_blocks = reinterpret_cast<const int32_t*>(scratch_base + QSA_OFF_SEL_BLK);
        const int n_sel = *reinterpret_cast<const int32_t*>(scratch_base + QSA_OFF_SEL_CNT);
        const int local_tiles = (pos0 - local_start0 + 3) >> 2;
        const int total_tiles = n_sel + local_tiles + tree_tiles;
        const int tile_start = (total_tiles * sk) / SPLIT_K;
        const int tile_end = (total_tiles * (sk + 1)) / SPLIT_K;
        for (int ti = tile_start; ti < tile_end; ++ti) {
            if (ti < n_sel) {
                load_kv_tile(sel_blocks[ti] << 2, 4);
                for (int u_t = 0; u_t < 4; ++u_t) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (g < n_rg) attend_row_u(g, u_t);
                    }
                }
            } else if (ti < n_sel + local_tiles) {
                const int t0 = local_start0 + ((ti - n_sel) << 2);
                const int n_t = min(4, pos0 - t0);
                load_kv_tile(t0, n_t);
                for (int u_t = 0; u_t < n_t; ++u_t) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (g < n_rg) attend_row_u(g, u_t);
                    }
                }
            } else {
                const int v0 = (ti - n_sel - local_tiles) << 2;
                const int n_t = min(4, n_nodes - v0);
                load_kv_tile(pos0 + v0, n_t);
                for (int u_t = 0; u_t < n_t; ++u_t) {
                    const int v = v0 + u_t;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        if (g < n_rg && ((mask_g[g] >> v) & 1u)) {
                            attend_row_u(g, u_t);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g < n_rg) {
            uint8_t* rb = scratch_base + (size_t)(r_base + g) * QSA_ROW_SCRATCH;
            float* part_o = reinterpret_cast<float*>(rb);
            float* part_m = reinterpret_cast<float*>(rb + QSA_OFF_PART_M);
            float* part_l = reinterpret_cast<float*>(rb + QSA_OFF_PART_L);
            const size_t out_off = ((size_t)sk * n_head + h) * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part_o[out_off + lane + i * 32] = od[g][i];
            }
            if (lane == 0) {
                part_m[sk * n_head + h] = m_run[g];
                part_l[sk * n_head + h] = l_run[g];
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

template <int SPLIT_K, bool NVFP4>
static cudaError_t launch_qsa_tree_splitk_once(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    uint8_t* scratch_base,
    const float* gate,
    float* out,
    void* out_q8,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    const unsigned row_groups = (unsigned)((tree_nodes + 3) / 4);
    cudaError_t err = barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_gqa8_tree_kernel<SPLIT_K, NVFP4>,
        dim3((unsigned)n_head_kv, (unsigned)SPLIT_K, row_groups),
        dim3(256), 0, stream,
        q, k_cache, v_cache, k_scl, v_scl, scratch_base,
        tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget);
    if (err != cudaSuccess) return err;
    return barbatos_launch_pdl(
        qwen4_qsa_decode_splitk_reduce_kernel<SPLIT_K>,
        dim3((unsigned)n_head, 1u, (unsigned)tree_nodes),
        dim3(256), 0, stream,
        scratch_base, gate, out, static_cast<QsaSmemQ8_1*>(out_q8), n_head);
}

static int32_t launch_qsa_attn_gate_tree_impl(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    bool nvfp4,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || n_head != 16 || n_head_kv != 2 || budget <= 0
        || (pos_dev == nullptr && pos_start < 0)
        || !q || !gate || !k_cache || !v_cache || !idx_q || !idx_k_blk
        || (!out && !out_q8) || !split_scratch || !tree_meta
        || (nvfp4 && (!k_scl || !v_scl))) {
        return (int32_t)cudaErrorInvalidValue;
    }
    uint8_t* base = static_cast<uint8_t*>(split_scratch);
    // Stage 0 ONCE on root u=0 over prefix [0..pos0-1]
    cudaError_t err = launch_qsa_sparse_stage0_single(
        idx_q, idx_k_blk, base, /*rows=*/1, pos_start, pos_dev, budget, stream,
        /*hist_prezeroed=*/false);
    if (err != cudaSuccess) return (int32_t)err;

    const int32_t split_k = resolve_qsa_split_k(min(tree_nodes, 16));
    if (nvfp4) {
        if (split_k == 4) {
            err = launch_qsa_tree_splitk_once<4, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 8) {
            err = launch_qsa_tree_splitk_once<8, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 16) {
            err = launch_qsa_tree_splitk_once<16, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else if (split_k == 32) {
            err = launch_qsa_tree_splitk_once<32, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        } else {
            err = launch_qsa_tree_splitk_once<64, true>(q, k_cache, v_cache, k_scl, v_scl, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
        }
    } else if (split_k == 4) {
        err = launch_qsa_tree_splitk_once<4, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 8) {
        err = launch_qsa_tree_splitk_once<8, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 16) {
        err = launch_qsa_tree_splitk_once<16, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else if (split_k == 32) {
        err = launch_qsa_tree_splitk_once<32, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    } else {
        err = launch_qsa_tree_splitk_once<64, false>(q, k_cache, v_cache, nullptr, nullptr, base, gate, out, out_q8, tree_meta, tree_nodes, pos_start, pos_dev, n_head, n_head_kv, budget, stream);
    }
    return (int32_t)err;
}

// Single-launch post-accept QSA KV compaction + indexer raw/blk update across ALL `n_qsa` visits!
// Grid: dim3(n_head_kv + 1, n_qsa), Block: 256.
// Topological ordering (`parent < child`) guarantees `accepted_nodes[r] >= r` strictly increasing,
// so ascending copy `pos0 + accepted_nodes[r] -> pos0 + r` is 100% in-place hazard-free!
template <bool NVFP4>
__global__ void __launch_bounds__(256) qwen4_qsa_tree_compact_kv_kernel(
    const QsaBatchSlot* __restrict__ qsa_slots,
    const uint64_t* __restrict__ idx_k_norm_ptrs,
    const float* __restrict__ idx_k_tree_save_all,
    const int32_t* __restrict__ accepted_nodes,
    const int32_t* __restrict__ keep_len_dev,
    int32_t keep_len_host,
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t n_qsa,
    int32_t max_tree_nodes,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    barbatos_pdl_wait();
    const int visit = (int)blockIdx.y;
    const int bid = (int)blockIdx.x;
    if (visit >= n_qsa) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int keep_len = (keep_len_dev != nullptr) ? keep_len_dev[0] : keep_len_host;
    if (keep_len <= 0 || keep_len > BARBATOS_QWEN4_TREE_MAX_DEPTH) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int32_t pos0 = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const QsaBatchSlot s = qsa_slots[visit];
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const int half = n_rot >> 1;

    if (bid < n_head_kv) {
        const int hk = bid;
        uint8_t* k_cache = reinterpret_cast<uint8_t*>(s.k_cache);
        uint8_t* v_cache = reinterpret_cast<uint8_t*>(s.v_cache);
        uint8_t* k_scl = NVFP4 ? reinterpret_cast<uint8_t*>(s.k_scl) : nullptr;
        uint8_t* v_scl = NVFP4 ? reinterpret_cast<uint8_t*>(s.v_scl) : nullptr;
        for (int r = 0; r < keep_len; ++r) {
            const int src_node = accepted_nodes[r];
            if (src_node < 0 || src_node >= max_tree_nodes) break;
            if (src_node != r) {
                const int dst_pos = pos0 + r;
                const int src_pos = pos0 + src_node;
                if (dst_pos >= 0 && dst_pos < s.max_ctx && src_pos >= 0 && src_pos < s.max_ctx) {
                    const size_t dst_row = (size_t)dst_pos * (size_t)n_head_kv + (size_t)hk;
                    const size_t src_row = (size_t)src_pos * (size_t)n_head_kv + (size_t)hk;
                    if (NVFP4) {
                        if (d < 128) {
                            k_cache[dst_row * 128 + d] = k_cache[src_row * 128 + d];
                            v_cache[dst_row * 128 + d] = v_cache[src_row * 128 + d];
                        }
                        if (d < 32) {
                            k_scl[dst_row * 32 + d] = k_scl[src_row * 32 + d];
                            v_scl[dst_row * 32 + d] = v_scl[src_row * 32 + d];
                        }
                    } else {
                        k_cache[dst_row * (size_t)head_dim + d] = k_cache[src_row * (size_t)head_dim + d];
                        v_cache[dst_row * (size_t)head_dim + d] = v_cache[src_row * (size_t)head_dim + d];
                    }
                }
            }
            __syncthreads();
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // bid == n_head_kv: replay accepted raw indexer keys into ring & recompute completed 4-tok blocks!
    __shared__ float s_v[128];
    __shared__ float s_red[4];
    float* idx_k_raw = reinterpret_cast<float*>(s.idx_k_raw_cache);
    uint8_t* idx_k_blk = reinterpret_cast<uint8_t*>(s.idx_k_blk_cache);
    const float* idx_k_norm = reinterpret_cast<const float*>(idx_k_norm_ptrs[visit]);
    const float* idx_k_save = idx_k_tree_save_all + (size_t)visit * (size_t)max_tree_nodes * 128;

    for (int r = 0; r < keep_len; ++r) {
        const int src_node = accepted_nodes[r];
        if (src_node < 0 || src_node >= max_tree_nodes) break;
        const int32_t pos_cur = pos0 + r;
        if (pos_cur >= 0 && pos_cur < s.max_ctx && d < 128) {
            idx_k_raw[(size_t)(pos_cur & (QSA_IDX_RAW_RING - 1)) * 128 + d] =
                idx_k_save[(size_t)src_node * 128 + d];
        }
        __syncthreads();
        if (pos_cur >= 0 && (pos_cur & 3) == 3 && pos_cur < s.max_ctx) {
            const int b = pos_cur >> 2;
            const int p0 = b << 2;
            const int rb = p0 & (QSA_IDX_RAW_RING - 1);
            const float mean_k = (d < 128) ? (0.25f * (
                idx_k_raw[(size_t)(rb + 0) * 128 + d] +
                idx_k_raw[(size_t)(rb + 1) * 128 + d] +
                idx_k_raw[(size_t)(rb + 2) * 128 + d] +
                idx_k_raw[(size_t)(rb + 3) * 128 + d])) : 0.0f;
            float sq = warp_sum_qsa(mean_k * mean_k);
            if (d < 128 && lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? s_red[lane] : 0.0f;
                tot = warp_sum_qsa(tot);
                if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
            }
            __syncthreads();
            if (d < 128) s_v[d] = mean_k * s_red[0] * idx_k_norm[d];
            __syncthreads();
            if (d < 128) {
                float out_v = s_v[d];
                if (d < n_rot) {
                    const int i = (d < half) ? d : (d - half);
                    float sv, cv;
                    qsa_rope_sincos(p0, i, n_rot, rope_theta, sv, cv);
                    out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                       : (s_v[i + half] * cv + s_v[i] * sv);
                }
                idx_k_blk[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            }
            __syncthreads();
        }
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_qsa_prep_tree_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* idx_q_out,
    float* idx_k_tree_save,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || max_ctx <= 0
        || (pos_dev == nullptr && pos_start < 0)
        || !q_proj || !k_proj || !v_proj || !q_norm || !k_norm
        || !idx_q_in || !idx_q_norm || !q_out || !gate_out
        || !k_cache || !v_cache || !idx_q_out || !tree_meta) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_tree_kernel<false>,
        dim3(gx, 1u, (unsigned)tree_nodes), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm,
        q_out, gate_out, k_cache, v_cache, (uint8_t*)nullptr, (uint8_t*)nullptr,
        idx_q_out, idx_k_tree_save, static_cast<uint8_t*>(split_scratch),
        tree_meta, tree_nodes, pos_start, pos_dev, max_ctx,
        n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
    const float* q_proj,
    const float* k_proj,
    const float* v_proj,
    const float* q_norm,
    const float* k_norm,
    const float* idx_q_in,
    const float* idx_k_in,
    const float* idx_q_norm,
    float* q_out,
    float* gate_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    uint8_t* k_scl,
    uint8_t* v_scl,
    float* idx_q_out,
    float* idx_k_tree_save,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t max_ctx,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || head_dim != 256 || n_head <= 0 || n_head_kv <= 0 || max_ctx <= 0
        || (pos_dev == nullptr && pos_start < 0)
        || !q_proj || !k_proj || !v_proj || !q_norm || !k_norm
        || !idx_q_in || !idx_q_norm || !q_out || !gate_out
        || !k_cache || !v_cache || !k_scl || !v_scl || !idx_q_out || !tree_meta) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned gx = (unsigned)(n_head + n_head_kv + 5);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_prep_tree_kernel<true>,
        dim3(gx, 1u, (unsigned)tree_nodes), dim3(256), 0, stream,
        q_proj, k_proj, v_proj, q_norm, k_norm, idx_q_in, idx_k_in, idx_q_norm,
        q_out, gate_out, k_cache, v_cache, k_scl, v_scl,
        idx_q_out, idx_k_tree_save, static_cast<uint8_t*>(split_scratch),
        tree_meta, tree_nodes, pos_start, pos_dev, max_ctx,
        n_head, n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_attn_gate_tree_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return launch_qsa_attn_gate_tree_impl(
        q, gate, k_cache, v_cache, nullptr, nullptr, idx_q, idx_k_blk,
        out, out_q8, split_scratch, tree_meta, tree_nodes, pos_start, pos_dev,
        n_head, n_head_kv, budget, false, stream);
}

int32_t barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
    const float* q,
    const float* gate,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const uint8_t* k_scl,
    const uint8_t* v_scl,
    const float* idx_q,
    const uint8_t* idx_k_blk,
    float* out,
    void* out_q8,
    void* split_scratch,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t budget,
    void* stream
) {
    return launch_qsa_attn_gate_tree_impl(
        q, gate, k_cache, v_cache, k_scl, v_scl, idx_q, idx_k_blk,
        out, out_q8, split_scratch, tree_meta, tree_nodes, pos_start, pos_dev,
        n_head, n_head_kv, budget, true, stream);
}

int32_t barbatos_qwen4_qsa_tree_compact_kv_f32(
    const void* qsa_slots_dev,
    const uint64_t* idx_k_norm_ptrs_dev,
    const float* idx_k_tree_save_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_qsa,
    int32_t max_tree_nodes,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (n_qsa <= 0 || max_tree_nodes <= 0 || max_tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || n_head_kv <= 0 || head_dim != 256
        || (pos_dev == nullptr && pos_start < 0)
        || (keep_len_dev == nullptr && (keep_len_host <= 0 || keep_len_host > BARBATOS_QWEN4_TREE_MAX_DEPTH))
        || !qsa_slots_dev || !idx_k_norm_ptrs_dev || !idx_k_tree_save_all || !accepted_nodes_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(n_head_kv + 1), (unsigned)n_qsa);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_tree_compact_kv_kernel<false>, grid, dim3(256), 0, stream,
        static_cast<const QsaBatchSlot*>(qsa_slots_dev),
        idx_k_norm_ptrs_dev, idx_k_tree_save_all,
        accepted_nodes_dev, keep_len_dev, keep_len_host,
        pos_start, pos_dev, n_qsa, max_tree_nodes,
        n_head_kv, head_dim, n_rot, rope_theta, eps);
}

int32_t barbatos_qwen4_qsa_tree_compact_kv_nvfp4_f32(
    const void* qsa_slots_dev,
    const uint64_t* idx_k_norm_ptrs_dev,
    const float* idx_k_tree_save_all,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t pos_start,
    const int32_t* pos_dev,
    int32_t n_qsa,
    int32_t max_tree_nodes,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps,
    void* stream
) {
    if (n_qsa <= 0 || max_tree_nodes <= 0 || max_tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || n_head_kv <= 0 || head_dim != 256
        || (pos_dev == nullptr && pos_start < 0)
        || (keep_len_dev == nullptr && (keep_len_host <= 0 || keep_len_host > BARBATOS_QWEN4_TREE_MAX_DEPTH))
        || !qsa_slots_dev || !idx_k_norm_ptrs_dev || !idx_k_tree_save_all || !accepted_nodes_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(n_head_kv + 1), (unsigned)n_qsa);
    return (int32_t)barbatos_launch_pdl(
        qwen4_qsa_tree_compact_kv_kernel<true>, grid, dim3(256), 0, stream,
        static_cast<const QsaBatchSlot*>(qsa_slots_dev),
        idx_k_norm_ptrs_dev, idx_k_tree_save_all,
        accepted_nodes_dev, keep_len_dev, keep_len_host,
        pos_start, pos_dev, n_qsa, max_tree_nodes,
        n_head_kv, head_dim, n_rot, rope_theta, eps);
}

}  // extern "C"
