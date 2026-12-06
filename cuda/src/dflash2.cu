#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kDf2Width = 2304;
constexpr int kDf2Block = 8;
constexpr int kDf2Heads = 32;
constexpr int kDf2KvHeads = 8;
constexpr int kDf2HeadDim = 128;
constexpr int kDf2ConvGroup = 16;
constexpr int kDf2ConvGroups = kDf2Width / kDf2ConvGroup; // 144
constexpr int kDf2Dyn = 4 * kDf2ConvGroups;               // 576
constexpr int kDf2Rank = 256;
constexpr int kDf2TopK = 16;
constexpr int kDf2TopChunk = 4096;
constexpr int kDf2BlocksPerRow = kDf2Width / 32;          // 72
constexpr int kDf2MaxBatch = 4;

struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float bf16f(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float softcap_val(float v, float cap) {
    return cap > 0.0f ? cap * fast_tanh(v / cap) : v;
}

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

__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += red[j];
    __syncthreads();
    return s;
}

__device__ __forceinline__ void warp_quantize_q8_1(float v, int lane, SmemQ8_1* dst) {
    const float amax = warp_max(fabsf(v));
    const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
    const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) dst->d = d;
}

__device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb) {
    return a > b || (a == b && (ia < ib || (ia == ib && ja < jb)));
}

__device__ __forceinline__ bool is_token_id(int32_t id) {
    return id >= 0 && id != 0x7fffffff;
}

struct Df2RopeFreq {
    double inv[kDf2HeadDim / 2];
};

Df2RopeFreq make_df2_rope(float rope_base) {
    thread_local float s_last_base = -1.0f;
    thread_local Df2RopeFreq s_cached{};
    if (s_last_base != rope_base) {
        for (int i = 0; i < kDf2HeadDim / 2; ++i) {
            s_cached.inv[i] = std::pow((double)rope_base, -2.0 * (double)i / (double)kDf2HeadDim);
        }
        s_last_base = rope_base;
    }
    return s_cached;
}

// ---- 1. Precompute normed mask embedding vector ----
__global__ void __launch_bounds__(256) df2_make_mask_kernel(
    const uint16_t* __restrict__ emb,
    int32_t mask_id,
    const float* __restrict__ embed_norm,
    float eps,
    float* __restrict__ mask_out
) {
    if (mask_id < 0) return;
    __shared__ float red[8];
    const uint16_t* e = emb + (int64_t)mask_id * kDf2Width;
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * 256]);
        ss = fmaf(v[i], v[i], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = threadIdx.x + i * 256;
        mask_out[c] = v[i] * inv * embed_norm[c];
    }
}

// ---- 2. Gather shortlist rows from BF16 output.weight -> 16B-aligned SoA Q8_0 [n_short, 2304] (2x smaller & faster!) ----
__global__ void __launch_bounds__(256) df2_gather_q8_soa_rows_kernel(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ ids,
    uint8_t* __restrict__ dst_q8_soa,
    int32_t n_short,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= n_short) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = dim >> 5;
    const int32_t id = ids[r];
    int8_t* qs_dst = reinterpret_cast<int8_t*>(dst_q8_soa) + (int64_t)r * dim;
    uint16_t* ds_dst = reinterpret_cast<uint16_t*>(dst_q8_soa + (int64_t)n_short * dim) + (int64_t)r * n_blocks;
    if (id < 0) {
        for (int b = warp; b < n_blocks; b += 8) {
            qs_dst[b * 32 + lane] = 0;
            if (lane == 0) ds_dst[b] = 0;
        }
        return;
    }
    const uint16_t* srow = src_bf16 + (int64_t)id * dim;

    for (int b = warp; b < n_blocks; b += 8) {
        const float v = bf16f(srow[b * 32 + lane]);
        const float amax = warp_max(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        qs_dst[b * 32 + lane] = q;
        if (lane == 0) ds_dst[b] = __half_as_ushort(__float2half_rn(d));
    }
}

// ---- 2b. Gather shortlist rows from BF16 output.weight -> compact [n_short, 2304] BF16 ----
__global__ void __launch_bounds__(256) df2_gather_bf16_rows_kernel(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ ids,
    uint16_t* __restrict__ dst_bf16,
    int32_t n_short,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= n_short) return;
    const int32_t id = ids[r];
    uint4* d4 = reinterpret_cast<uint4*>(dst_bf16 + (int64_t)r * dim);
    const int n8 = dim >> 3;
    if (id < 0) {
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            d4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint4* s4 = reinterpret_cast<const uint4*>(src_bf16 + (int64_t)id * dim);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

// ---- 3. Pack 4 target feature taps [4, tap_stride_rows, 2304] -> SmemQ8_1 [rows, 288] ----
__global__ void __launch_bounds__(256) df2_pack_taps_q8_1_kernel(
    const float* __restrict__ tap,
    int32_t tap_stride_rows,
    int32_t row0,
    SmemQ8_1* __restrict__ out_q8
) {
    constexpr int kTotalBlocks = 4 * kDf2BlocksPerRow; // 288
    const int r = blockIdx.x;
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (b >= kTotalBlocks) return;
    const int lane = threadIdx.x & 31;
    const int slot = b / kDf2BlocksPerRow;
    const int sb = b - slot * kDf2BlocksPerRow;
    const int64_t tap_stride_floats = (int64_t)tap_stride_rows * kDf2Width;
    barbatos_pdl_wait();
    const float xi = tap[(int64_t)slot * tap_stride_floats + (int64_t)(row0 + r) * kDf2Width + sb * 32 + lane];
    warp_quantize_q8_1(xi, lane, &out_q8[(int64_t)r * kTotalBlocks + b]);
}

// ---- 4. Commit target context KV to one DFlash2 layer's FP16 ring buffer ----
__global__ void __launch_bounds__(kDf2HeadDim) df2_kv_commit_kernel(
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ Df2RopeFreq rope,
    const int32_t* __restrict__ pos_dev,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int r = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    barbatos_pdl_wait();

    const float x = kb[((int64_t)r * kDf2KvHeads + head) * kDf2HeadDim + d];
    const float ws = warp_sum(x * x);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kDf2HeadDim) + eps);
    const float y = x * inv * k_norm[d];
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = pos_dev[r];
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kDf2KvHeads + head) * kDf2HeadDim + d;
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)r * kDf2KvHeads + head) * kDf2HeadDim + d]));
}

// ---- 5. Batched Block inputs (row 0 = normed anchor embed, rows 1..7 = mask_vec per seq) + fused L0 attn_norm + Q8_1 ----
__global__ void __launch_bounds__(256) df2_block_inputs_norm_q8_kernel(
    const uint16_t* __restrict__ emb,
    const int32_t* __restrict__ meta,
    const float* __restrict__ embed_norm,
    float target_eps,
    const float* __restrict__ mask_vec,
    const float* __restrict__ l0_attn_norm,
    float df2_eps,
    float* __restrict__ x_out,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int b = row >> 3;
    const int t = row & 7;
    const int tid = threadIdx.x;
    float* xr = x_out + (int64_t)row * kDf2Width;
    float* xnr = xn_out + (int64_t)row * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    if (t == 0) {
        const int32_t anchor = meta[b * 3];
        if (anchor >= 0) {
            const uint16_t* e = emb + (int64_t)anchor * kDf2Width;
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                xv[i] = bf16f(e[tid + i * 256]);
                ss = fmaf(xv[i], xv[i], ss);
            }
            const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + target_eps);
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int c = tid + i * 256;
                xv[i] = xv[i] * inv * embed_norm[c];
                xr[c] = xv[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int c = tid + i * 256;
                xv[i] = 0.0f;
                xr[c] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int c = tid + i * 256;
            xv[i] = mask_vec[c];
            xr[c] = xv[i];
        }
    }

    // Fused Layer 0 attn_norm -> xn + Q8_1!
    float ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        ss2 = fmaf(xv[i], xv[i], ss2);
    }
    const float inv2 = rsqrtf(block_sum256(ss2, red) / (float)kDf2Width + df2_eps);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv2 * l0_attn_norm[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 6. Batched Dynamic 2-tap group-16 causal pre-conv + fused Q8_1 quantization ----
__global__ void __launch_bounds__(256) df2_conv2_pre_q8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kDf2Dyn;
    const float* zr = z + (int64_t)row * kDf2Width;
    const float* zp = (t > 0) ? (zr - kDf2Width) : zr;
    barbatos_pdl_wait();

#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4; // / 16
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(base[kDf2Width + c] + dr[kDf2ConvGroups + g], zp[c], acc);
        sh[c] = acc;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 7. Batched Dynamic 2-tap group-16 causal post-conv + residual add + optional fused RMSNorm + Q8_1 ----
__global__ void __launch_bounds__(256) df2_conv2_post_add_norm_q8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kDf2Dyn + 2 * kDf2ConvGroups;
    const float* b2 = base + 2 * kDf2Width;
    const float* zr = z + (int64_t)row * kDf2Width;
    const float* zp = (t > 0) ? (zr - kDf2Width) : zr;
    float* xr = x + (int64_t)row * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(b2[kDf2Width + c] + dr[kDf2ConvGroups + g], zp[c], acc);
        const float v = xr[c] + acc;
        xr[c] = v;
        xv[i] = v;
        if (norm_w) ss = fmaf(v, v, ss);
    }

    if (!norm_w) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
    float* xnr = xn_out + (int64_t)row * kDf2Width;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 8. Batched Block QK per-head RMSNorm + NeoX RoPE + per-slot ring KV write ----
__global__ void __launch_bounds__(kDf2HeadDim) df2_block_qk_prep_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ Df2RopeFreq rope,
    const int32_t* __restrict__ meta,
    float* __restrict__ q_rot_out,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int row = blockIdx.x;
    const int b = row >> 3;
    const int t = row & 7;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const bool is_q = h < kDf2Heads;
    const int head = is_q ? h : (h - kDf2Heads);
    barbatos_pdl_wait();

    const float xv = is_q ? q[((int64_t)row * kDf2Heads + head) * kDf2HeadDim + d]
                          : kb[((int64_t)row * kDf2KvHeads + head) * kDf2HeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kDf2HeadDim) + eps);
    const float y = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = meta[b * 3 + 1] + t;
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    barbatos_pdl_launch_dependents();
    if (is_q) {
        q_rot_out[((int64_t)row * kDf2Heads + head) * kDf2HeadDim + d] = rot;
        return;
    }
    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kDf2KvHeads + head) * kDf2HeadDim + d;
    uint16_t* k_ring = reinterpret_cast<uint16_t*>(__ldg(k_rings_dev + b));
    uint16_t* v_ring = reinterpret_cast<uint16_t*>(__ldg(v_rings_dev + b));
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)row * kDf2KvHeads + head) * kDf2HeadDim + d]));
}

constexpr int kDf2AttnWarps = 16;

__device__ __forceinline__ float4 load_fp16x4_f32(const uint16_t* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// ---- 9. Batched 16-Warp Split-K Non-causal sliding-window FlashAttention + uint2 FP16x4 + fused sub-warp Q8_1! ----
// Grid (32 Q heads, batch * 8 block rows) -> 100% slot-agnostic CUDA-Graph-capturable across B=1..4!
__global__ void __launch_bounds__(512) df2_block_attn_q8_kernel(
    const float* __restrict__ q_rot,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    const int32_t* __restrict__ meta,
    int32_t cap_mask,
    int32_t window,
    SmemQ8_1* __restrict__ out_q8
) {
    __shared__ float sm_m[kDf2AttnWarps];
    __shared__ float sm_l[kDf2AttnWarps];
    __shared__ float sm_acc[kDf2AttnWarps][kDf2HeadDim];

    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int b = row >> 3;
    const int t = row & 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_head = head >> 2; // 32 Q / 8 KV = 4

    barbatos_pdl_wait();
    const uint16_t* k_ring = reinterpret_cast<const uint16_t*>(k_rings_dev[b]);
    const uint16_t* v_ring = reinterpret_cast<const uint16_t*>(v_rings_dev[b]);
    const int64_t pos0 = (int64_t)meta[b * 3 + 1];
    const int64_t lo = (int64_t)meta[b * 3 + 2];
    const bool block_win = (lo > 0 && (pos0 - lo) < (int64_t)window - 1);
    const int64_t raw_lo = pos0 + t - (int64_t)window + 1;
    const int64_t k_lo = block_win ? lo : (raw_lo > 0 ? raw_lo : 0);
    const int64_t k_hi = pos0 + kDf2Block; // exclusive: attends to ALL past + ALL 8 block rows!

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float4 qv_raw = *reinterpret_cast<const float4*>(
        q_rot + ((int64_t)row * kDf2Heads + head) * kDf2HeadDim + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t pk = k_lo + warp; pk < k_hi; pk += kDf2AttnWarps) {
        const int64_t cell = pk & (int64_t)cap_mask;
        const int64_t kv_off = (cell * kDf2KvHeads + kv_head) * kDf2HeadDim + lane * 4;
        const float4 kv = load_fp16x4_f32(k_ring + kv_off);
        const float4 vv = load_fp16x4_f32(v_ring + kv_off);

        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot);

        if (dot <= m) {
            const float p = __expf(dot - m);
            l += p;
            a0 = fmaf(p, vv.x, a0);
            a1 = fmaf(p, vv.y, a1);
            a2 = fmaf(p, vv.z, a2);
            a3 = fmaf(p, vv.w, a3);
        } else {
            const float alpha = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            m = dot;
            l = fmaf(l, alpha, 1.0f);
            a0 = fmaf(a0, alpha, vv.x);
            a1 = fmaf(a1, alpha, vv.y);
            a2 = fmaf(a2, alpha, vv.z);
            a3 = fmaf(a3, alpha, vv.w);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(a0, a1, a2, a3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDf2AttnWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kDf2AttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float c = __expf(sm_m[w] - mg);
                lg += sm_l[w] * c;
                const float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(c, av.x, o0);
                o1 = fmaf(c, av.y, o1);
                o2 = fmaf(c, av.z, o2);
                o3 = fmaf(c, av.w, o3);
            }
        }
        const float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        const float y0 = o0 * inv_l;
        const float y1 = o1 * inv_l;
        const float y2 = o2 * inv_l;
        const float y3 = o3 * inv_l;

        // 8 consecutive lanes hold 32 dims = 1 exact Q8_1 block (3 shuffles total vs 20)!
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = max(-127, min(127, __float2int_rn(y0 * inv_d))) & 0xFF;
        const int32_t q1 = max(-127, min(127, __float2int_rn(y1 * inv_d))) & 0xFF;
        const int32_t q2 = max(-127, min(127, __float2int_rn(y2 * inv_d))) & 0xFF;
        const int32_t q3 = max(-127, min(127, __float2int_rn(y3 * inv_d))) & 0xFF;
        SmemQ8_1* dst = out_q8 + (int64_t)row * (kDf2Heads * 4) + head * 4 + (lane >> 3);
        const int sub = lane & 7;
        barbatos_pdl_launch_dependents();
        dst->qs[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) dst->d = d;
    }
}

// ---- 10. Batched Norm draft rows x[b*8 + 1..n_drafts] -> hd[b*n_drafts + d, 2304] + optional Q8_1 ----
__global__ void __launch_bounds__(256) df2_norm_draft_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    int32_t n_drafts,
    float* __restrict__ hd_out,
    SmemQ8_1* __restrict__ hd_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int out_r = blockIdx.x;
    const int b = out_r / n_drafts;
    const int d = out_r - b * n_drafts;
    const int tid = threadIdx.x;
    const float* xr = x + (int64_t)(b * kDf2Block + 1 + d) * kDf2Width;
    float* hr = hd_out + (int64_t)out_r * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        xv[i] = xr[tid + i * 256];
        ss = fmaf(xv[i], xv[i], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
    if (!hd_q8_out) barbatos_pdl_launch_dependents();
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        hr[c] = y;
        if (hd_q8_out) sh[c] = y;
    }
    if (hd_q8_out) {
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        SmemQ8_1* qrow = hd_q8_out + (int64_t)out_r * kDf2BlocksPerRow;
        barbatos_pdl_launch_dependents();
        for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
            warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
        }
    }
}

// ---- 11. Exact Top-16 + softcapped tail LSE extraction from exact BF16 logits ----
__global__ void __launch_bounds__(256) df2_top16_part_kernel(
    const float* __restrict__ logits,
    int32_t n_cols,
    float cap,
    float2* __restrict__ part,
    float2* __restrict__ part_lse
) {
    __shared__ float w_val[8 * kDf2TopK];
    __shared__ int w_id[8 * kDf2TopK];
    __shared__ float lse_sh[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int chunk = blockIdx.y;
    const int c0 = chunk * kDf2TopChunk;
    const float* row = logits + (int64_t)r * n_cols;
    barbatos_pdl_wait();

    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_cols) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            tm = fmaxf(tm, v);
        } else {
            vals[j] = -INFINITY;
        }
    }
    if (isfinite(tm)) tm = softcap_val(tm, cap);

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                if (better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kDf2TopK + k] = bv;
            w_id[warp * kDf2TopK + k] = bi;
        }
    }
    {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
    __syncthreads();

    float2* dst = part + ((int64_t)r * gridDim.y + chunk) * kDf2TopK;
    if (tid < 8 * kDf2TopK) {
        const float mv = w_val[tid];
        const int mi = w_id[tid];
        int rk = 0;
        for (int j = 0; j < 8 * kDf2TopK; ++j) {
            if (strict_better(w_val[j], w_id[j], j, mv, mi, tid)) ++rk;
        }
        if (rk < kDf2TopK) dst[rk] = make_float2(mv, __int_as_float(mi));
    }

    float cm = lse_sh[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
    float tl = 0.0f;
    if (isfinite(cm)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = c0 + j * 256 + tid;
            if (col < n_cols) tl += __expf(softcap_val(vals[j], cap) - cm);
        }
    }
    const float wl = warp_sum(tl);
    __syncthreads();
    if (lane == 0) lse_sh[warp] = wl;
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid == 0) {
        float sl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sl += lse_sh[w];
        part_lse[(int64_t)r * gridDim.y + chunk] = make_float2(cm, sl);
    }
}

__global__ void __launch_bounds__(512) df2_top16_merge_kernel(
    const float2* __restrict__ part,
    const float2* __restrict__ part_lse,
    int32_t chunks,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* __restrict__ col_map,
    float cap,
    int32_t* __restrict__ cand_out,
    float* __restrict__ tail_lse_out
) {
    constexpr int kSlots = 64 * kDf2TopK; // 1024
    __shared__ float all_v[kSlots];
    __shared__ int all_id[kSlots];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int n_cand = chunks * kDf2TopK;
    const float2* src = part + (int64_t)r * n_cand;
    barbatos_pdl_wait();

    for (int idx = tid; idx < kSlots; idx += 512) {
        float vo = -INFINITY;
        int io = 0x7fffffff;
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int col = __float_as_int(p.y);
            const int id = col_map ? (col >= 0 && col < n_cols ? __ldg(col_map + col) : -1) : col;
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            }
        }
        all_v[idx] = vo;
        all_id[idx] = io;
    }

    if (warp == 15) {
        const float2* lr = part_lse + (int64_t)r * chunks;
        const int c0 = lane;
        const int c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.0f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.0f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.0f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    // Dynamic bitonic sort sized to next_pow2(n_cand) (e.g. 128 for Inkling shortlist: 28 barriers vs 55!)
    int sort_n = 32;
    while (sort_n < n_cand && sort_n < kSlots) sort_n <<= 1;
    const int half_n = sort_n >> 1;
    for (int k = 2; k <= sort_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < half_n) {
                const int i = 2 * tid - (tid & (j - 1));
                const int o = i + j;
                const float vi = all_v[i], vo = all_v[o];
                const int ii = all_id[i], io = all_id[o];
                if (((i & k) == 0) == better_cand(vo, io, vi, ii)) {
                    all_v[i] = vo;
                    all_id[i] = io;
                    all_v[o] = vi;
                    all_id[o] = ii;
                }
            }
            __syncthreads();
        }
    }

    int32_t* out = cand_out + (int64_t)r * 2 * kDf2TopK;
    barbatos_pdl_launch_dependents();
    if (tid < kDf2TopK) {
        out[tid] = all_id[tid];
        out[kDf2TopK + tid] = __float_as_int(all_v[tid]);
    }
    if (warp == 0) {
        const float m_all = m_all_sh;
        const float u = (lane < kDf2TopK && all_id[lane] < n_vocab) ? all_v[lane] : -INFINITY;
        const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.0f;
        const float s16 = warp_sum(term);
        if (lane == 0) {
            tail_lse_out[2 * r] = m_all;
            tail_lse_out[2 * r + 1] = fmaxf(0.0f, l_all_sh - s16);
        }
    }
}

// ---- 12. 16-warp rank-256 bilinear candidate selector ----
__global__ void __launch_bounds__(512) df2_select_kernel(
    const int32_t* __restrict__ meta,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail_lse,
    const float* __restrict__ g,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t n_drafts,
    float cap,
    int32_t* __restrict__ ids_out,
    float* __restrict__ conf_out
) {
    __shared__ __align__(16) float pg[kDf2Rank];
    __shared__ float sc_sh[kDf2TopK];
    __shared__ int32_t prev_s;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* cand_b = cand + (int64_t)(b * n_drafts) * 2 * kDf2TopK;
    const float* tail_b = tail_lse ? (tail_lse + (int64_t)(b * n_drafts) * 2) : nullptr;
    const float* g_b = g + (int64_t)(b * n_drafts) * kDf2Rank;
    int32_t* ids_b = ids_out + (int64_t)(b * n_drafts);
    float* conf_b = conf_out + (int64_t)(b * n_drafts);
    barbatos_pdl_wait();
    const int32_t anchor = meta[b * 3];

    for (int d = 0; d < n_drafts; ++d) {
        const int32_t prev = (d == 0) ? anchor : prev_s;
        if (tid < kDf2Rank) {
            pg[tid] = is_token_id(prev)
                ? bf16f(__ldg(pred + (int64_t)prev * kDf2Rank + tid)) * g_b[(int64_t)d * kDf2Rank + tid]
                : 0.0f;
        }
        __syncthreads();

        const int32_t id = cand_b[d * 2 * kDf2TopK + warp];
        float dot = 0.0f;
        if (is_token_id(id)) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t)id * kDf2Rank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot = fmaf(p0.x, bf16f((uint16_t)(sv.x & 0xffffu)), dot);
            dot = fmaf(p0.y, bf16f((uint16_t)(sv.x >> 16)), dot);
            dot = fmaf(p0.z, bf16f((uint16_t)(sv.y & 0xffffu)), dot);
            dot = fmaf(p0.w, bf16f((uint16_t)(sv.y >> 16)), dot);
            dot = fmaf(p1.x, bf16f((uint16_t)(sv.z & 0xffffu)), dot);
            dot = fmaf(p1.y, bf16f((uint16_t)(sv.z >> 16)), dot);
            dot = fmaf(p1.z, bf16f((uint16_t)(sv.w & 0xffffu)), dot);
            dot = fmaf(p1.w, bf16f((uint16_t)(sv.w >> 16)), dot);
            dot = warp_sum(dot);
        }
        if (lane == 0) {
            sc_sh[warp] = __int_as_float(cand_b[d * 2 * kDf2TopK + kDf2TopK + warp]) + dot;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kDf2TopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kDf2TopK ? cand_b[d * 2 * kDf2TopK + lane] : 0x7fffffff;
            const float my_sc = bv;
            const bool my_real = is_token_id(bi);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            if (tail_b) {
                const float m_t = tail_b[2 * d];
                const float l_t = tail_b[2 * d + 1];
                if (isfinite(m_t) && l_t > 0.0f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float z16 = warp_sum(my_real ? __expf(softcap_val(my_sc, cap) - m_ref) : 0.0f);
            if (lane == 0) {
                ids_b[d] = bi;
                conf_b[d] = is_token_id(bi) ? (__expf(top - m_ref) / (z16 + tail_term)) : 0.0f;
                prev_s = bi;
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
}

} // namespace

extern "C" {

int32_t barbatos_dflash2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    const float* embed_norm,
    float eps,
    float* mask_out,
    void* stream
) {
    if (mask_id < 0) return (int32_t)cudaErrorInvalidValue;
    df2_make_mask_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(emb_bf16, mask_id, embed_norm, eps, mask_out);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_dflash2_gather_q8_soa_rows(
    const uint16_t* src_bf16,
    const int32_t* ids,
    void* dst_q8_soa,
    int32_t n_short,
    int32_t dim,
    void* stream
) {
    if (n_short <= 0) return 0;
    df2_gather_q8_soa_rows_kernel<<<n_short, 256, 0, (cudaStream_t)stream>>>(
        src_bf16, ids, (uint8_t*)dst_q8_soa, n_short, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_dflash2_gather_bf16_rows(
    const uint16_t* src_bf16,
    const int32_t* ids,
    uint16_t* dst_bf16,
    int32_t n_short,
    int32_t dim,
    void* stream
) {
    if (n_short <= 0) return 0;
    df2_gather_bf16_rows_kernel<<<n_short, 256, 0, (cudaStream_t)stream>>>(src_bf16, ids, dst_bf16, n_short, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_dflash2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, 36); // 36 * 8 warps = 288 blocks
    return (int32_t)barbatos_launch_pdl(df2_pack_taps_q8_1_kernel, grid, dim3(256), 0, stream,
        tap, tap_stride_rows, row0, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_dflash2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* pos_dev,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, kDf2KvHeads);
    return (int32_t)barbatos_launch_pdl(df2_kv_commit_kernel, grid, dim3(kDf2HeadDim), 0, stream,
        kb, vb, k_norm, eps, make_df2_rope(rope_base), pos_dev, k_ring, v_ring, cap - 1);
}

int32_t barbatos_dflash2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* embed_norm,
    float target_eps,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_block_inputs_norm_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        emb_bf16, meta_dev, embed_norm, target_eps, mask_vec, l0_attn_norm, df2_eps,
        x_out, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_conv2_pre_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        z, dyn, base, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_conv2_post_add_norm_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        z, dyn, base, x, norm_w, eps, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    int32_t batch,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t cap,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(batch * kDf2Block, kDf2Heads + kDf2KvHeads);
    return (int32_t)barbatos_launch_pdl(df2_block_qk_prep_kernel, grid, dim3(kDf2HeadDim), 0, stream,
        q, kb, vb, q_norm, k_norm, eps, make_df2_rope(rope_base), meta_dev,
        q_rot_out, k_rings_dev, v_rings_dev, cap - 1);
}

int32_t barbatos_dflash2_block_attn_q8(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    if (window <= 0 || cap <= 0 || (cap & (cap - 1)) != 0 || cap < window + kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(kDf2Heads, batch * kDf2Block);
    return (int32_t)barbatos_launch_pdl(df2_block_attn_q8_kernel, grid, dim3(kDf2AttnWarps * 32), 0, stream,
        q_rot, k_rings_dev, v_rings_dev, meta_dev, cap - 1, window, (SmemQ8_1*)out_q8);
}

int32_t barbatos_dflash2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch || n_drafts <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(df2_norm_draft_rows_kernel, dim3(batch * n_drafts), dim3(256), 0, stream,
        x, norm_w, eps, n_drafts, hd_out, (SmemQ8_1*)hd_q8_out);
}

int32_t barbatos_dflash2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    if (n_drafts <= 0 || n_cols <= 0) return 0;
    const int chunks = (n_cols + kDf2TopChunk - 1) / kDf2TopChunk;
    if (chunks > 64) return (int32_t)cudaErrorInvalidValue;
    float2* part = (float2*)scratch;
    float2* part_lse = part + (size_t)n_drafts * chunks * kDf2TopK;
    dim3 grid_p(n_drafts, chunks);
    cudaError_t err = barbatos_launch_pdl(df2_top16_part_kernel, grid_p, dim3(256), 0, stream,
        logits, n_cols, cap, part, part_lse);
    if (err != cudaSuccess) return (int32_t)err;
    return (int32_t)barbatos_launch_pdl(df2_top16_merge_kernel, dim3(n_drafts), dim3(512), 0, stream,
        part, part_lse, chunks, n_vocab, n_cols, col_map, cap, cand_out, tail_lse_out);
}

int32_t barbatos_dflash2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch || n_drafts <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(df2_select_kernel, dim3(batch), dim3(512), 0, stream,
        meta_dev, cand, tail_lse, g, pred, succ, n_drafts, cap, ids_out, conf_out);
}

} // extern "C"
