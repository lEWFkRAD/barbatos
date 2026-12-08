#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kFullVisits = 8;
constexpr int kResVisits = 4;
constexpr int kResVecBytes = 36; // half alpha (2) + half scale (2) + 32B packed 2-bit codes (128 values)
constexpr int kAttnWarps = 16;
constexpr int kGqaSplitK = 3; // 3-way Split-K for rows=2..15 -> 8*8*3=192 CTAs saturating 188 SMs!

struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ void store_attn_head_out(
    int row,
    int h,
    int lane,
    float y0,
    float y1,
    float y2,
    float y3,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    if (out) {
        const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
        *reinterpret_cast<float4*>(out + goff) = make_float4(y0, y1, y2, y3);
    }
    if (out_q8_1) {
        // 8 consecutive lanes hold 32 elements = 1 exact Q8_1 block! Each lane packs its own 4 bytes!
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = amax / 127.0f;
        const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
        const int32_t q0 = max(-127, min(127, __float2int_rn(y0 * inv_d))) & 0xFF;
        const int32_t q1 = max(-127, min(127, __float2int_rn(y1 * inv_d))) & 0xFF;
        const int32_t q2 = max(-127, min(127, __float2int_rn(y2 * inv_d))) & 0xFF;
        const int32_t q3 = max(-127, min(127, __float2int_rn(y3 * inv_d))) & 0xFF;
        const int64_t blk = ((int64_t)row * BARBATOS_Q_HEADS + h) * 4 + (lane >> 3);
        const int sub = lane & 7;
        out_q8_1[blk].qs[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) out_q8_1[blk].d = d;
    }
}

// cvt.rn.f16x2.e4m3x2 requires sm_89+ (Ada). Below that, fall back to NVIDIA's arch-gated
// <cuda_fp8.h> intrinsic, which performs a bit-exact software conversion (e4m3->f16 is an
// exact widening; the header handles the NaN encoding). Same pattern as barbatos_pdl.cuh.
__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2_arch(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
    return *reinterpret_cast<const __half2*>(&out);
#else
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&r);
#endif
}

__device__ __forceinline__ float4 load_fp8x4_f32(const uint8_t* ptr) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(ptr);
    const __half2 h0 = fp8x2_e4m3_to_half2_arch((uint16_t)(u & 0xFFFFu));
    const __half2 h1 = fp8x2_e4m3_to_half2_arch((uint16_t)(u >> 16));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = bits;
    return (float)v;
}

// Deterministic Rademacher +/-1 sign for channel c = lane*4 + u (breaks periodic resonance in WHT!)
__device__ __forceinline__ float rht_sign(int c) {
    uint32_t h = (uint32_t)(c + 1) * 0x9e3779b1u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void warp_rht128_fwd(float (&v)[4], int lane) {
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] *= rht_sign(lane * 4 + u);

    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float partner = __shfl_xor_sync(0xffffffffu, v[u], mask);
            v[u] = hi ? (partner - v[u]) : (v[u] + partner);
        }
    }

    const float inv_sqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] *= inv_sqrt128;
}

__device__ __forceinline__ void warp_rht128_inv(float (&v)[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float partner = __shfl_xor_sync(0xffffffffu, v[u], mask);
            v[u] = hi ? (partner - v[u]) : (v[u] + partner);
        }
    }

    const float inv_sqrt128 = 0.08838834764831845f;
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] *= inv_sqrt128 * rht_sign(lane * 4 + u);
}

__device__ __forceinline__ void load_res2_vec4(
    const uint8_t* anchor_fp8_128,
    const uint8_t* res2_36,
    int lane,
    float (&out)[4]
) {
    const uint32_t hdr = *reinterpret_cast<const uint32_t*>(res2_36);
    const float2 asf = __half22float2(*reinterpret_cast<const __half2*>(&hdr));
    const float alpha = asf.x;
    const float scale = asf.y;

    const uint8_t packed = res2_36[4 + lane];
    static constexpr float kLevels[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    float rhat[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int code = (packed >> (u * 2)) & 3;
        rhat[u] = kLevels[code] * scale;
    }
    warp_rht128_inv(rhat, lane);

    const float4 anc = load_fp8x4_f32(anchor_fp8_128 + lane * 4);
    out[0] = fmaf(alpha, anc.x, rhat[0]);
    out[1] = fmaf(alpha, anc.y, rhat[1]);
    out[2] = fmaf(alpha, anc.z, rhat[2]);
    out[3] = fmaf(alpha, anc.w, rhat[3]);
}

__global__ void residual_compact_page_kernel(
    const uint8_t* __restrict__ fp8_page_pool,
    uint32_t src_fp8_page_id,
    uint8_t* __restrict__ res2_page_pool,
    uint32_t dst_res2_page_id
) {
    const int idx = blockIdx.x;
    const int lane = threadIdx.x;

    const int head = idx % BARBATOS_KV_HEADS;
    const int t1 = idx / BARBATOS_KV_HEADS;
    const int tok = t1 % BARBATOS_PAGE_TOKENS;
    const int t2 = t1 / BARBATOS_PAGE_TOKENS;
    const int kv = t2 % 2;
    const int res_slot = t2 / 2;

    const int src_visit = res_slot + 1;
    const int anc_visit = (res_slot & 1) == 0 ? 5 : 6;

    const size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t vec_off = ((size_t)tok * BARBATOS_KV_HEADS + head) * BARBATOS_HEAD_DIM;

    const uint8_t* page_base = fp8_page_pool + (size_t)src_fp8_page_id * page_stride;
    const uint8_t* src_ptr = page_base + (size_t)src_visit * visit_stride + (size_t)kv * kv_stride + vec_off;
    const uint8_t* anc_ptr = page_base + (size_t)anc_visit * visit_stride + (size_t)kv * kv_stride + vec_off;

    float x[4], a[4];
    float dot_xa = 0.0f, dot_aa = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        x[u] = fp8_e4m3_to_f32(src_ptr[lane * 4 + u]);
        a[u] = fp8_e4m3_to_f32(anc_ptr[lane * 4 + u]);
        dot_xa = fmaf(x[u], a[u], dot_xa);
        dot_aa = fmaf(a[u], a[u], dot_aa);
    }
    dot_xa = warp_sum(dot_xa);
    dot_aa = warp_sum(dot_aa);
    float alpha = dot_aa > 1e-8f ? (dot_xa / dot_aa) : 0.0f;
    alpha = fmaxf(-8.0f, fminf(8.0f, alpha));
    __half alpha_h = __float2half_rn(alpha);
    alpha = __half2float(alpha_h);

    float res[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) res[u] = x[u] - alpha * a[u];
    warp_rht128_fwd(res, lane);

    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) ss = fmaf(res[u], res[u], ss);
    ss = warp_sum(ss);
    float rms = sqrtf(ss / (float)BARBATOS_HEAD_DIM);
    float scale = rms * 0.9957f;
    __half scale_h = __float2half_rn(scale);
    scale = __half2float(scale_h);
    float inv_scale = scale > 1e-7f ? (1.0f / scale) : 0.0f;

    uint8_t packed = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        float z = res[u] * inv_scale;
        int code = (z < -1.0f) ? 0 : (z < 0.0f) ? 1 : (z < 1.0f) ? 2 : 3;
        packed |= (uint8_t)(code << (u * 2));
    }

    const size_t res_page_stride = (size_t)kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    uint8_t* dst = res2_page_pool
        + (size_t)dst_res2_page_id * res_page_stride
        + (size_t)idx * kResVecBytes;

    if (lane == 0) {
        uint16_t ab = *reinterpret_cast<uint16_t*>(&alpha_h);
        uint16_t sb = *reinterpret_cast<uint16_t*>(&scale_h);
        dst[0] = (uint8_t)(ab & 0xFF);
        dst[1] = (uint8_t)(ab >> 8);
        dst[2] = (uint8_t)(sb & 0xFF);
        dst[3] = (uint8_t)(sb >> 8);
    }
    dst[4 + lane] = packed;
}

// 16-Warp Split-K FlashDecoding SWA Ring Attention + fused rel_table warp_sum + FP8x4 + fused Q8_1 out!
__global__ void __launch_bounds__(512) swa_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table, // transposed [1024, 16] for coalesced 64B cache-line reads!
    const uint8_t* __restrict__ k_ring_fp8,
    const uint8_t* __restrict__ v_ring_fp8,
    const uint64_t* __restrict__ k_ring_tbl,
    const uint64_t* __restrict__ v_ring_tbl,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ pos,
    int32_t swa_cap,
    int32_t window,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][BARBATOS_HEAD_DIM];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (batch_slots) {
        const int slot = batch_slots[row];
        k_ring_fp8 = reinterpret_cast<const uint8_t*>(k_ring_tbl[slot]);
        v_ring_fp8 = reinterpret_cast<const uint8_t*>(v_ring_tbl[slot]);
    }

    const int pr = pos[row];
    const int lo = max(0, pr - window + 1);
    const int cap_mask = swa_cap - 1;
    const bool pow2_cap = (swa_cap > 0) && ((swa_cap & cap_mask) == 0);
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();

    const float4 qv_raw = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);
    const float* r_ptr = r + ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_REL_LEN;
    const float rv = (lane < BARBATOS_REL_LEN) ? r_ptr[lane] : 0.0f;

    float m = (warp == 0) ? sink[(size_t)row * BARBATOS_Q_HEADS + h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pk = lo + warp; pk <= pr; pk += kAttnWarps) {
        const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
        const size_t kv_off = ((size_t)cell * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM + lane * 4;
        const float4 kv = load_fp8x4_f32(k_ring_fp8 + kv_off);
        const float4 vv = load_fp8x4_f32(v_ring_fp8 + kv_off);

        float lane_dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            lane_dot = fmaf(rv, __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]), lane_dot);
        }
        const float dot = warp_sum(lane_dot);

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vv.x);
            acc1 = fmaf(acc1, exp_old, vv.y);
            acc2 = fmaf(acc2, exp_old, vv.z);
            acc3 = fmaf(acc3, exp_old, vv.w);
            m = dot;
        } else if (dot > -INFINITY) {
            const float e = __expf(dot - m);
            l += e;
            acc0 = fmaf(e, vv.x, acc0);
            acc1 = fmaf(e, vv.y, acc1);
            acc2 = fmaf(e, vv.z, acc2);
            acc3 = fmaf(e, vv.w, acc3);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }

        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float coeff = __expf(sm_m[w] - mg);
                lg += sm_l[w] * coeff;
                float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(coeff, av.x, o0);
                o1 = fmaf(coeff, av.y, o1);
                o2 = fmaf(coeff, av.z, o2);
                o3 = fmaf(coeff, av.w, o3);
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
        barbatos_pdl_launch_dependents();
        store_attn_head_out(
            row, h, lane,
            (o0 * inv_l) * sigmoidf_(gv.x),
            (o1 * inv_l) * sigmoidf_(gv.y),
            (o2 * inv_l) * sigmoidf_(gv.z),
            (o3 * inv_l) * sigmoidf_(gv.w),
            out, out_q8_1
        );
    }
}

// 16-Warp Split-K FlashDecoding Paged Full Attention (1 warp = 1 exact token slot in every 16-tok page!)
__global__ void __launch_bounds__(512) paged_full_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ fp8_page_pool,
    const uint8_t* __restrict__ res2_page_pool,
    const uint32_t* __restrict__ page_ids,
    const uint32_t* __restrict__ res2_page_ids,
    const uint8_t* __restrict__ page_encodings,
    int32_t batch_page_stride,
    const int32_t* __restrict__ pos,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][BARBATOS_HEAD_DIM];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (batch_page_stride > 0) {
        const size_t boff = (size_t)row * batch_page_stride;
        page_ids += boff;
        if (res2_page_ids) res2_page_ids += boff;
        if (page_encodings) page_encodings += boff;
    }

    const int pr = pos[row];
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();

    const float4 qv_raw = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);
    const float* r_ptr = r + ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_REL_LEN;
    const float rv = (lane < BARBATOS_REL_LEN) ? r_ptr[lane] : 0.0f;

    float m = (warp == 0) ? sink[(size_t)row * BARBATOS_Q_HEADS + h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t vec_off = ((size_t)warp * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
    const size_t res_vec_off = ((size_t)warp * BARBATOS_KV_HEADS + g) * kResVecBytes;

    // 16 warps == 16 tokens/page -> 1 exact token per page per warp, ZERO inner token loop!
    const int num_pages = (pr / BARBATOS_PAGE_TOKENS) + 1;
    for (int pg = 0; pg < num_pages; ++pg) {
        const int pk = pg * BARBATOS_PAGE_TOKENS + warp;
        if (pk > pr) break;
        const uint32_t phys = page_ids[pg];
        const uint8_t enc = page_encodings ? page_encodings[pg] : (uint8_t)BARBATOS_KV_FP8_EXACT;
        const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;

        const bool use_res2 = (enc == BARBATOS_KV_LOOP_RESIDUAL_INT2)
            && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
            && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
            && (res2_page_ids[pg] != 0xFFFFFFFFu);
        const bool use_shared = (enc == BARBATOS_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);

        const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
        const uint8_t* k_ptr = page_base + (size_t)read_visit * visit_stride + vec_off;
        const uint8_t* v_ptr = k_ptr + kv_stride;

        float4 kf, vf;
        if (use_res2) {
            const uint8_t* rb = res2_page_pool
                + (size_t)res2_page_ids[pg] * res_page_stride
                + (size_t)res_slot_idx * res_slot_stride;
            float kv_arr[4], vv_arr[4];
            load_res2_vec4(k_ptr, rb + res_vec_off, lane, kv_arr);
            load_res2_vec4(v_ptr, rb + res_kv_stride + res_vec_off, lane, vv_arr);
            kf = make_float4(kv_arr[0], kv_arr[1], kv_arr[2], kv_arr[3]);
            vf = make_float4(vv_arr[0], vv_arr[1], vv_arr[2], vv_arr[3]);
        } else {
            kf = load_fp8x4_f32(k_ptr + lane * 4);
            vf = load_fp8x4_f32(v_ptr + lane * 4);
        }

        float lane_dot = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            lane_dot = fmaf(rv, __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]), lane_dot);
        }
        const float dot = warp_sum(lane_dot);

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vf.x);
            acc1 = fmaf(acc1, exp_old, vf.y);
            acc2 = fmaf(acc2, exp_old, vf.z);
            acc3 = fmaf(acc3, exp_old, vf.w);
            m = dot;
        } else if (dot > -INFINITY) {
            const float e = __expf(dot - m);
            l += e;
            acc0 = fmaf(e, vf.x, acc0);
            acc1 = fmaf(e, vf.y, acc1);
            acc2 = fmaf(e, vf.z, acc2);
            acc3 = fmaf(e, vf.w, acc3);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }

        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float coeff = __expf(sm_m[w] - mg);
                lg += sm_l[w] * coeff;
                float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(coeff, av.x, o0);
                o1 = fmaf(coeff, av.y, o1);
                o2 = fmaf(coeff, av.z, o2);
                o3 = fmaf(coeff, av.w, o3);
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
        barbatos_pdl_launch_dependents();
        store_attn_head_out(
            row, h, lane,
            (o0 * inv_l) * sigmoidf_(gv.x),
            (o1 * inv_l) * sigmoidf_(gv.y),
            (o2 * inv_l) * sigmoidf_(gv.z),
            (o3 * inv_l) * sigmoidf_(gv.w),
            out, out_q8_1
        );
    }
}

// Multi-Block Split-K FlashDecoding SWA & Paged Full Attention for rows==1:
// 8 blocks per Q-head -> 192 blocks saturating ALL 188 Blackwell SMs!
// Each block has 2 warps (64 threads) -> 16 warps per head splitting KV tokens in parallel!
constexpr int kSplitKBlocks = 8;
constexpr int kSplitKWarps = 2;
constexpr int kSplitKStride = BARBATOS_HEAD_DIM + 4; // 132 floats (528B, 16-byte aligned for float4!)

__global__ void __launch_bounds__(64) swa_attn_splitk_part_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ k_ring_fp8,
    const uint8_t* __restrict__ v_ring_fp8,
    const int32_t* __restrict__ pos,
    int32_t swa_cap,
    int32_t window,
    float* __restrict__ splitk_buf
) {
    __shared__ float sm_m[kSplitKWarps];
    __shared__ float sm_l[kSplitKWarps];
    __shared__ float sm_acc[kSplitKWarps][BARBATOS_HEAD_DIM];

    const int sp = blockIdx.x; // 0..7
    const int h = blockIdx.y;  // 0..23
    const int g = h / 3;
    const int warp = threadIdx.x >> 5; // 0..1
    const int lane = threadIdx.x & 31;

    const int pr = pos[0];
    const int lo = max(0, pr - window + 1);
    const int cap_mask = swa_cap - 1;
    const bool pow2_cap = (swa_cap > 0) && ((swa_cap & cap_mask) == 0);
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();

    const float4 qv_raw = *reinterpret_cast<const float4*>(q + (size_t)h * BARBATOS_HEAD_DIM + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);
    const float* r_ptr = r + (size_t)h * BARBATOS_REL_LEN;
    const float rv = (lane < BARBATOS_REL_LEN) ? r_ptr[lane] : 0.0f;

    const int global_w = sp * kSplitKWarps + warp;
    const int total_w = kSplitKBlocks * kSplitKWarps;

    float m = (global_w == 0) ? sink[h] : -INFINITY;
    float l = (global_w == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pk = lo + global_w; pk <= pr; pk += total_w) {
        const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
        const size_t kv_off = ((size_t)cell * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM + lane * 4;
        const float4 kv = load_fp8x4_f32(k_ring_fp8 + kv_off);
        const float4 vv = load_fp8x4_f32(v_ring_fp8 + kv_off);

        float lane_dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            lane_dot = fmaf(rv, __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]), lane_dot);
        }
        const float dot = warp_sum(lane_dot);

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vv.x);
            acc1 = fmaf(acc1, exp_old, vv.y);
            acc2 = fmaf(acc2, exp_old, vv.z);
            acc3 = fmaf(acc3, exp_old, vv.w);
            m = dot;
        } else if (dot > -INFINITY) {
            const float e = __expf(dot - m);
            l += e;
            acc0 = fmaf(e, vv.x, acc0);
            acc1 = fmaf(e, vv.y, acc1);
            acc2 = fmaf(e, vv.z, acc2);
            acc3 = fmaf(e, vv.w, acc3);
        }
    }

    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kSplitKWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitKWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = __expf(sm_m[w] - mg);
                lg += sm_l[w] * c;
                float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
                o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
            }
        }
        float* dst = splitk_buf + (size_t)(h * kSplitKBlocks + sp) * kSplitKStride;
        barbatos_pdl_launch_dependents();
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
        if (lane == 0) { dst[BARBATOS_HEAD_DIM] = mg; dst[BARBATOS_HEAD_DIM + 1] = lg; }
    }
}

// 192-block Split-K FlashDecoding Paged Full Attention (supports Fp8Exact + LoopResidualInt2 + LoopAnchorShared!)
__global__ void __launch_bounds__(64) paged_full_attn_splitk_part_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ fp8_page_pool,
    const uint8_t* __restrict__ res2_page_pool,
    const uint32_t* __restrict__ page_ids,
    const uint32_t* __restrict__ res2_page_ids,
    const uint8_t* __restrict__ page_encodings,
    const int32_t* __restrict__ pos,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* __restrict__ splitk_buf
) {
    __shared__ float sm_m[kSplitKWarps];
    __shared__ float sm_l[kSplitKWarps];
    __shared__ float sm_acc[kSplitKWarps][BARBATOS_HEAD_DIM];

    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pr = pos[0];
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();
    const float4 qv_raw = *reinterpret_cast<const float4*>(q + (size_t)h * BARBATOS_HEAD_DIM + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);
    const float* r_ptr = r + (size_t)h * BARBATOS_REL_LEN;
    const float rv = (lane < BARBATOS_REL_LEN) ? r_ptr[lane] : 0.0f;

    const int global_w = sp * kSplitKWarps + warp;

    float m = (global_w == 0) ? sink[h] : -INFINITY;
    float l = (global_w == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;

    // Each global warp handles token offset global_w (0..15) inside EVERY 16-token page!!
    // ZERO inner token loop overhead — 1 exact token per page per warp!
    const int num_pages = (pr / BARBATOS_PAGE_TOKENS) + 1;
    for (int pg = 0; pg < num_pages; ++pg) {
        const int pk = pg * BARBATOS_PAGE_TOKENS + global_w;
        if (pk > pr) break;
        const uint32_t phys = page_ids[pg];
        const uint8_t enc = page_encodings ? page_encodings[pg] : (uint8_t)BARBATOS_KV_FP8_EXACT;
        const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;

        const bool use_res2 = (enc == BARBATOS_KV_LOOP_RESIDUAL_INT2)
            && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
            && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
            && (res2_page_ids[pg] != 0xFFFFFFFFu);
        const bool use_shared = (enc == BARBATOS_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);

        const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
        const uint8_t* k_visit_base = page_base + (size_t)read_visit * visit_stride;
        const uint8_t* v_visit_base = k_visit_base + kv_stride;
        const size_t vec_off = ((size_t)global_w * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
        const uint8_t* k_ptr = k_visit_base + vec_off;
        const uint8_t* v_ptr = v_visit_base + vec_off;

        float4 kf, vf;
        if (use_res2) {
            const uint8_t* rb = res2_page_pool
                + (size_t)res2_page_ids[pg] * res_page_stride
                + (size_t)res_slot_idx * res_slot_stride;
            const size_t roff = ((size_t)global_w * BARBATOS_KV_HEADS + g) * kResVecBytes;
            float kv_arr[4], vv_arr[4];
            load_res2_vec4(k_ptr, rb + roff, lane, kv_arr);
            load_res2_vec4(v_ptr, rb + res_kv_stride + roff, lane, vv_arr);
            kf = make_float4(kv_arr[0], kv_arr[1], kv_arr[2], kv_arr[3]);
            vf = make_float4(vv_arr[0], vv_arr[1], vv_arr[2], vv_arr[3]);
        } else {
            kf = load_fp8x4_f32(k_ptr + lane * 4);
            vf = load_fp8x4_f32(v_ptr + lane * 4);
        }

        float lane_dot = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            lane_dot = fmaf(rv, __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]), lane_dot);
        }
        const float dot = warp_sum(lane_dot);

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vf.x);
            acc1 = fmaf(acc1, exp_old, vf.y);
            acc2 = fmaf(acc2, exp_old, vf.z);
            acc3 = fmaf(acc3, exp_old, vf.w);
            m = dot;
        } else if (dot > -INFINITY) {
            const float e = __expf(dot - m);
            l += e;
            acc0 = fmaf(e, vf.x, acc0);
            acc1 = fmaf(e, vf.y, acc1);
            acc2 = fmaf(e, vf.z, acc2);
            acc3 = fmaf(e, vf.w, acc3);
        }
    }

    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kSplitKWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitKWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float c = __expf(sm_m[w] - mg);
                lg += sm_l[w] * c;
                float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
                o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
            }
        }
        float* dst = splitk_buf + (size_t)(h * kSplitKBlocks + sp) * kSplitKStride;
        barbatos_pdl_launch_dependents();
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
        if (lane == 0) { dst[BARBATOS_HEAD_DIM] = mg; dst[BARBATOS_HEAD_DIM + 1] = lg; }
    }
}

// 1-warp-per-head ultra-fast Split-K merge + sigmoid(gate) + fused Q8_1 quantization (<1.5 us!)
__global__ void __launch_bounds__(32) attn_splitk_merge_kernel(
    const float* __restrict__ splitk_buf,
    const float* __restrict__ gate,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const float* base = splitk_buf + (size_t)(h * kSplitKBlocks) * kSplitKStride;
    barbatos_pdl_wait();
    const float4 gv = *reinterpret_cast<const float4*>(gate + (size_t)h * BARBATOS_HEAD_DIM + lane * 4);

    float ms[kSplitKBlocks], ls[kSplitKBlocks];
    float mg = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < kSplitKBlocks; ++sp) {
        const float* p = base + sp * kSplitKStride;
        ms[sp] = p[BARBATOS_HEAD_DIM];
        ls[sp] = p[BARBATOS_HEAD_DIM + 1];
        if (ls[sp] > 0.0f) mg = fmaxf(mg, ms[sp]);
    }
    float lg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kSplitKBlocks; ++sp) {
        if (ls[sp] > 0.0f) {
            float c = __expf(ms[sp] - mg);
            lg += ls[sp] * c;
            float4 av = *reinterpret_cast<const float4*>(base + sp * kSplitKStride + lane * 4);
            o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
            o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
        }
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    barbatos_pdl_launch_dependents();
    store_attn_head_out(
        0, h, lane,
        (o0 * inv_l) * sigmoidf_(gv.x),
        (o1 * inv_l) * sigmoidf_(gv.y),
        (o2 * inv_l) * sigmoidf_(gv.z),
        (o3 * inv_l) * sigmoidf_(gv.w),
        out, out_q8_1
    );
}

// ---- 3-Head GQA KV-Reuse 16-Warp FlashDecoding SWA & Paged Full Attention ----
// Loads K, V, and rel_table[dist] ONCE per KV head g and updates ALL 3 GQA Q-heads (3*g + 0, 1, 2) in registers!
// When SPLIT_K == 1 (rows >= 16): merges directly in 8.3 KiB SMEM and writes out_q8_1!
// When SPLIT_K == 3 (rows = 2..15): splits KV 3 ways across blockIdx.z -> 192 CTAs @ rows=8, 3x shorter loop + 3x less KV!
template <int SPLIT_K>
__global__ void __launch_bounds__(512, 2) swa_attn_gqa3_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ k_ring_fp8,
    const uint8_t* __restrict__ v_ring_fp8,
    const uint64_t* __restrict__ k_ring_tbl,
    const uint64_t* __restrict__ v_ring_tbl,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ pos,
    int32_t swa_cap,
    int32_t window,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1,
    float* __restrict__ splitk_buf
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][BARBATOS_HEAD_DIM];

    const int row = blockIdx.x;
    const int g = blockIdx.y; // 0..7
    const int sp = (SPLIT_K > 1) ? blockIdx.z : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (batch_slots) {
        const int slot = batch_slots[row];
        k_ring_fp8 = reinterpret_cast<const uint8_t*>(k_ring_tbl[slot]);
        v_ring_fp8 = reinterpret_cast<const uint8_t*>(v_ring_tbl[slot]);
    }

    const int pr = pos[row];
    const int lo = max(0, pr - window + 1);
    const int cap_mask = swa_cap - 1;
    const bool pow2_cap = (swa_cap > 0) && ((swa_cap & cap_mask) == 0);
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();

    const int h0 = g * 3;
    const float4 q0r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 0) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q1r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 1) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q2r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 2) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q0 = make_float4(q0r.x * scale, q0r.y * scale, q0r.z * scale, q0r.w * scale);
    const float4 q1 = make_float4(q1r.x * scale, q1r.y * scale, q1r.z * scale, q1r.w * scale);
    const float4 q2 = make_float4(q2r.x * scale, q2r.y * scale, q2r.z * scale, q2r.w * scale);
    const float rv0 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 0) * BARBATOS_REL_LEN + lane] : 0.0f;
    const float rv1 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 1) * BARBATOS_REL_LEN + lane] : 0.0f;
    const float rv2 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 2) * BARBATOS_REL_LEN + lane] : 0.0f;

    const bool is_sink_w = (sp == 0 && warp == 0);
    float m0 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 0] : -INFINITY;
    float m1 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 1] : -INFINITY;
    float m2 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 2] : -INFINITY;
    float l0 = is_sink_w ? 1.0f : 0.0f;
    float l1 = is_sink_w ? 1.0f : 0.0f;
    float l2 = is_sink_w ? 1.0f : 0.0f;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;

    constexpr int kStride = SPLIT_K * kAttnWarps;
    for (int pk = lo + sp * kAttnWarps + warp; pk <= pr; pk += kStride) {
        const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
        const size_t kv_off = ((size_t)cell * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM + lane * 4;
        const float4 kv = load_fp8x4_f32(k_ring_fp8 + kv_off);
        const float4 vv = load_fp8x4_f32(v_ring_fp8 + kv_off);

        float d0 = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)));
        float d1 = fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)));
        float d2 = fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            const float rt = __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]);
            d0 = fmaf(rv0, rt, d0);
            d1 = fmaf(rv1, rt, d1);
            d2 = fmaf(rv2, rt, d2);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);

        if (d0 > m0) {
            const float eo = (l0 > 0.0f) ? __expf(m0 - d0) : 0.0f;
            l0 = l0 * eo + 1.0f; m0 = d0;
            a00 = fmaf(a00, eo, vv.x); a01 = fmaf(a01, eo, vv.y); a02 = fmaf(a02, eo, vv.z); a03 = fmaf(a03, eo, vv.w);
        } else if (d0 > -INFINITY) {
            const float e = __expf(d0 - m0);
            l0 += e;
            a00 = fmaf(e, vv.x, a00); a01 = fmaf(e, vv.y, a01); a02 = fmaf(e, vv.z, a02); a03 = fmaf(e, vv.w, a03);
        }
        if (d1 > m1) {
            const float eo = (l1 > 0.0f) ? __expf(m1 - d1) : 0.0f;
            l1 = l1 * eo + 1.0f; m1 = d1;
            a10 = fmaf(a10, eo, vv.x); a11 = fmaf(a11, eo, vv.y); a12 = fmaf(a12, eo, vv.z); a13 = fmaf(a13, eo, vv.w);
        } else if (d1 > -INFINITY) {
            const float e = __expf(d1 - m1);
            l1 += e;
            a10 = fmaf(e, vv.x, a10); a11 = fmaf(e, vv.y, a11); a12 = fmaf(e, vv.z, a12); a13 = fmaf(e, vv.w, a13);
        }
        if (d2 > m2) {
            const float eo = (l2 > 0.0f) ? __expf(m2 - d2) : 0.0f;
            l2 = l2 * eo + 1.0f; m2 = d2;
            a20 = fmaf(a20, eo, vv.x); a21 = fmaf(a21, eo, vv.y); a22 = fmaf(a22, eo, vv.z); a23 = fmaf(a23, eo, vv.w);
        } else if (d2 > -INFINITY) {
            const float e = __expf(d2 - m2);
            l2 += e;
            a20 = fmaf(e, vv.x, a20); a21 = fmaf(e, vv.y, a21); a22 = fmaf(e, vv.z, a22); a23 = fmaf(e, vv.w, a23);
        }
    }

    // Sequentially reduce each of the 3 heads through ONE shared 8.3 KiB SMEM buffer!
#pragma unroll
    for (int qi = 0; qi < 3; ++qi) {
        const int h = h0 + qi;
        const float mh = (qi == 0) ? m0 : (qi == 1 ? m1 : m2);
        const float lh = (qi == 0) ? l0 : (qi == 1 ? l1 : l2);
        const float4 ah = (qi == 0) ? make_float4(a00, a01, a02, a03)
                        : (qi == 1) ? make_float4(a10, a11, a12, a13)
                                    : make_float4(a20, a21, a22, a23);
        if (lane == 0) { sm_m[warp] = mh; sm_l[warp] = lh; }
        *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = ah;
        __syncthreads();
        if (warp == 0) {
            float mg = -INFINITY;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) { if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]); }
            float lg = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float c = __expf(sm_m[w] - mg);
                    lg += sm_l[w] * c;
                    const float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                    o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
                    o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
                }
            }
            if constexpr (SPLIT_K > 1) {
                if (qi == 2) barbatos_pdl_launch_dependents();
                float* dst = splitk_buf + (size_t)(((size_t)row * BARBATOS_Q_HEADS + h) * SPLIT_K + sp) * kSplitKStride;
                *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
                if (lane == 0) { dst[BARBATOS_HEAD_DIM] = mg; dst[BARBATOS_HEAD_DIM + 1] = lg; }
            } else {
                const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
                if (qi == 2) barbatos_pdl_launch_dependents();
                store_attn_head_out(
                    row, h, lane,
                    (o0 * inv_l) * sigmoidf_(gv.x), (o1 * inv_l) * sigmoidf_(gv.y),
                    (o2 * inv_l) * sigmoidf_(gv.z), (o3 * inv_l) * sigmoidf_(gv.w),
                    out, out_q8_1
                );
            }
        }
        if (qi < 2) __syncthreads();
    }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(512, 2) paged_full_attn_gqa3_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ fp8_page_pool,
    const uint8_t* __restrict__ res2_page_pool,
    const uint32_t* __restrict__ page_ids,
    const uint32_t* __restrict__ res2_page_ids,
    const uint8_t* __restrict__ page_encodings,
    int32_t batch_page_stride,
    const int32_t* __restrict__ pos,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1,
    float* __restrict__ splitk_buf
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][BARBATOS_HEAD_DIM];

    const int row = blockIdx.x;
    const int g = blockIdx.y; // 0..7
    const int sp = (SPLIT_K > 1) ? blockIdx.z : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (batch_page_stride > 0) {
        const size_t boff = (size_t)row * batch_page_stride;
        page_ids += boff;
        if (res2_page_ids) res2_page_ids += boff;
        if (page_encodings) page_encodings += boff;
    }

    const int pr = pos[row];
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    barbatos_pdl_wait();
    const int h0 = g * 3;
    const float4 q0r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 0) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q1r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 1) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q2r = *reinterpret_cast<const float4*>(q + ((size_t)row * BARBATOS_Q_HEADS + h0 + 2) * BARBATOS_HEAD_DIM + lane * 4);
    const float4 q0 = make_float4(q0r.x * scale, q0r.y * scale, q0r.z * scale, q0r.w * scale);
    const float4 q1 = make_float4(q1r.x * scale, q1r.y * scale, q1r.z * scale, q1r.w * scale);
    const float4 q2 = make_float4(q2r.x * scale, q2r.y * scale, q2r.z * scale, q2r.w * scale);
    const float rv0 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 0) * BARBATOS_REL_LEN + lane] : 0.0f;
    const float rv1 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 1) * BARBATOS_REL_LEN + lane] : 0.0f;
    const float rv2 = (lane < BARBATOS_REL_LEN) ? r[((size_t)row * BARBATOS_Q_HEADS + h0 + 2) * BARBATOS_REL_LEN + lane] : 0.0f;

    const bool is_sink_w = (sp == 0 && warp == 0);
    float m0 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 0] : -INFINITY;
    float m1 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 1] : -INFINITY;
    float m2 = is_sink_w ? sink[(size_t)row * BARBATOS_Q_HEADS + h0 + 2] : -INFINITY;
    float l0 = is_sink_w ? 1.0f : 0.0f;
    float l1 = is_sink_w ? 1.0f : 0.0f;
    float l2 = is_sink_w ? 1.0f : 0.0f;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;

    const size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t vec_off = ((size_t)warp * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
    const size_t res_vec_off = ((size_t)warp * BARBATOS_KV_HEADS + g) * kResVecBytes;

    const int num_pages = (pr / BARBATOS_PAGE_TOKENS) + 1;
    for (int pg = sp; pg < num_pages; pg += SPLIT_K) {
        const int pk = pg * BARBATOS_PAGE_TOKENS + warp;
        if (pk > pr) break;
        const uint32_t phys = page_ids[pg];
        const uint8_t enc = page_encodings ? page_encodings[pg] : (uint8_t)BARBATOS_KV_FP8_EXACT;
        const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;

        const bool use_res2 = (enc == BARBATOS_KV_LOOP_RESIDUAL_INT2)
            && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
            && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
            && (res2_page_ids[pg] != 0xFFFFFFFFu);
        const bool use_shared = (enc == BARBATOS_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);

        const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
        const uint8_t* k_ptr = page_base + (size_t)read_visit * visit_stride + vec_off;
        const uint8_t* v_ptr = k_ptr + kv_stride;

        float4 kf, vf;
        if (use_res2) {
            const uint8_t* rb = res2_page_pool
                + (size_t)res2_page_ids[pg] * res_page_stride
                + (size_t)res_slot_idx * res_slot_stride;
            float kv_arr[4], vv_arr[4];
            load_res2_vec4(k_ptr, rb + res_vec_off, lane, kv_arr);
            load_res2_vec4(v_ptr, rb + res_kv_stride + res_vec_off, lane, vv_arr);
            kf = make_float4(kv_arr[0], kv_arr[1], kv_arr[2], kv_arr[3]);
            vf = make_float4(vv_arr[0], vv_arr[1], vv_arr[2], vv_arr[3]);
        } else {
            kf = load_fp8x4_f32(k_ptr + lane * 4);
            vf = load_fp8x4_f32(v_ptr + lane * 4);
        }

        float d0 = fmaf(q0.x, kf.x, fmaf(q0.y, kf.y, fmaf(q0.z, kf.z, q0.w * kf.w)));
        float d1 = fmaf(q1.x, kf.x, fmaf(q1.y, kf.y, fmaf(q1.z, kf.z, q1.w * kf.w)));
        float d2 = fmaf(q2.x, kf.x, fmaf(q2.y, kf.y, fmaf(q2.z, kf.z, q2.w * kf.w)));
        const int dist = pr - pk;
        if (dist < BARBATOS_REL_EXTENT && lane < BARBATOS_REL_LEN) {
            const float rt = __ldg(&rel_table[(size_t)dist * BARBATOS_REL_LEN + lane]);
            d0 = fmaf(rv0, rt, d0);
            d1 = fmaf(rv1, rt, d1);
            d2 = fmaf(rv2, rt, d2);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);

        if (d0 > m0) {
            const float eo = (l0 > 0.0f) ? __expf(m0 - d0) : 0.0f;
            l0 = l0 * eo + 1.0f; m0 = d0;
            a00 = fmaf(a00, eo, vf.x); a01 = fmaf(a01, eo, vf.y); a02 = fmaf(a02, eo, vf.z); a03 = fmaf(a03, eo, vf.w);
        } else if (d0 > -INFINITY) {
            const float e = __expf(d0 - m0);
            l0 += e;
            a00 = fmaf(e, vf.x, a00); a01 = fmaf(e, vf.y, a01); a02 = fmaf(e, vf.z, a02); a03 = fmaf(e, vf.w, a03);
        }
        if (d1 > m1) {
            const float eo = (l1 > 0.0f) ? __expf(m1 - d1) : 0.0f;
            l1 = l1 * eo + 1.0f; m1 = d1;
            a10 = fmaf(a10, eo, vf.x); a11 = fmaf(a11, eo, vf.y); a12 = fmaf(a12, eo, vf.z); a13 = fmaf(a13, eo, vf.w);
        } else if (d1 > -INFINITY) {
            const float e = __expf(d1 - m1);
            l1 += e;
            a10 = fmaf(e, vf.x, a10); a11 = fmaf(e, vf.y, a11); a12 = fmaf(e, vf.z, a12); a13 = fmaf(e, vf.w, a13);
        }
        if (d2 > m2) {
            const float eo = (l2 > 0.0f) ? __expf(m2 - d2) : 0.0f;
            l2 = l2 * eo + 1.0f; m2 = d2;
            a20 = fmaf(a20, eo, vf.x); a21 = fmaf(a21, eo, vf.y); a22 = fmaf(a22, eo, vf.z); a23 = fmaf(a23, eo, vf.w);
        } else if (d2 > -INFINITY) {
            const float e = __expf(d2 - m2);
            l2 += e;
            a20 = fmaf(e, vf.x, a20); a21 = fmaf(e, vf.y, a21); a22 = fmaf(e, vf.z, a22); a23 = fmaf(e, vf.w, a23);
        }
    }

#pragma unroll
    for (int qi = 0; qi < 3; ++qi) {
        const int h = h0 + qi;
        const float mh = (qi == 0) ? m0 : (qi == 1 ? m1 : m2);
        const float lh = (qi == 0) ? l0 : (qi == 1 ? l1 : l2);
        const float4 ah = (qi == 0) ? make_float4(a00, a01, a02, a03)
                        : (qi == 1) ? make_float4(a10, a11, a12, a13)
                                    : make_float4(a20, a21, a22, a23);
        if (lane == 0) { sm_m[warp] = mh; sm_l[warp] = lh; }
        *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = ah;
        __syncthreads();
        if (warp == 0) {
            float mg = -INFINITY;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) { if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]); }
            float lg = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                if (sm_l[w] > 0.0f) {
                    const float c = __expf(sm_m[w] - mg);
                    lg += sm_l[w] * c;
                    const float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                    o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
                    o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
                }
            }
            if constexpr (SPLIT_K > 1) {
                if (qi == 2) barbatos_pdl_launch_dependents();
                float* dst = splitk_buf + (size_t)(((size_t)row * BARBATOS_Q_HEADS + h) * SPLIT_K + sp) * kSplitKStride;
                *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
                if (lane == 0) { dst[BARBATOS_HEAD_DIM] = mg; dst[BARBATOS_HEAD_DIM + 1] = lg; }
            } else {
                const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
                const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
                if (qi == 2) barbatos_pdl_launch_dependents();
                store_attn_head_out(
                    row, h, lane,
                    (o0 * inv_l) * sigmoidf_(gv.x), (o1 * inv_l) * sigmoidf_(gv.y),
                    (o2 * inv_l) * sigmoidf_(gv.z), (o3 * inv_l) * sigmoidf_(gv.w),
                    out, out_q8_1
                );
            }
        }
        if (qi < 2) __syncthreads();
    }
}

template <int SPLIT_K>
__global__ void __launch_bounds__(32) attn_gqa_splitk_merge_kernel(
    const float* __restrict__ splitk_buf,
    const float* __restrict__ gate,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const float* base = splitk_buf + (size_t)((size_t)row * BARBATOS_Q_HEADS + h) * SPLIT_K * kSplitKStride;
    const size_t goff = ((size_t)row * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
    barbatos_pdl_wait();
    const float4 gv = *reinterpret_cast<const float4*>(gate + goff);

    float ms[SPLIT_K], ls[SPLIT_K];
    float mg = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float* p = base + sp * kSplitKStride;
        ms[sp] = p[BARBATOS_HEAD_DIM];
        ls[sp] = p[BARBATOS_HEAD_DIM + 1];
        if (ls[sp] > 0.0f) mg = fmaxf(mg, ms[sp]);
    }
    float lg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        if (ls[sp] > 0.0f) {
            const float c = __expf(ms[sp] - mg);
            lg += ls[sp] * c;
            const float4 av = *reinterpret_cast<const float4*>(base + sp * kSplitKStride + lane * 4);
            o0 = fmaf(c, av.x, o0); o1 = fmaf(c, av.y, o1);
            o2 = fmaf(c, av.z, o2); o3 = fmaf(c, av.w, o3);
        }
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    barbatos_pdl_launch_dependents();
    store_attn_head_out(
        row, h, lane,
        (o0 * inv_l) * sigmoidf_(gv.x), (o1 * inv_l) * sigmoidf_(gv.y),
        (o2 * inv_l) * sigmoidf_(gv.z), (o3 * inv_l) * sigmoidf_(gv.w),
        out, out_q8_1
    );
}

// ---- FlashAttention-2 Q-Tiled SM 12.0 Tensor Core Prefill (SWA + Paged Full, GQA=3!) ----
// 1 CTA = 3 warps (96 threads) handles 16 query rows x 3 GQA heads (48 Q vectors) sharing each
// 16-token KV page loaded ONCE into SMEM (16x less KV traffic + FP16 Tensor Core m16n8k16!).
__device__ __forceinline__ void attn_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t attn_u32_from_h2(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void load_fp8x4_h2(const uint8_t* ptr, __half2& h0, __half2& h1) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(ptr);
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u >> 16), __NV_E4M3);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
}

__device__ __forceinline__ float dot16_h2_reg(uint4 a0, uint4 a1, const __half* b) {
    const uint4 b0 = *reinterpret_cast<const uint4*>(b + 0);
    const uint4 b1 = *reinterpret_cast<const uint4*>(b + 8);
    auto h2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
    __half2 acc = __hmul2(h2(a0.x), h2(b0.x));
    acc = __hfma2(h2(a0.y), h2(b0.y), acc);
    acc = __hfma2(h2(a0.z), h2(b0.z), acc);
    acc = __hfma2(h2(a0.w), h2(b0.w), acc);
    acc = __hfma2(h2(a1.x), h2(b1.x), acc);
    acc = __hfma2(h2(a1.y), h2(b1.y), acc);
    acc = __hfma2(h2(a1.z), h2(b1.z), acc);
    acc = __hfma2(h2(a1.w), h2(b1.w), acc);
    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ float dot16_hf(const __half* a, const float* b) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) s = fmaf(__half2float(a[i]), b[i], s);
    return s;
}

template <bool IS_SWA>
__global__ void __launch_bounds__(192) flash_prefill_gqa3_mma_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table,
    // SWA pointers (used when IS_SWA)
    const uint8_t* __restrict__ k_ring_fp8,
    const uint8_t* __restrict__ v_ring_fp8,
    int32_t swa_cap,
    int32_t window,
    // Paged Full pointers (used when !IS_SWA)
    const uint8_t* __restrict__ fp8_page_pool,
    const uint8_t* __restrict__ res2_page_pool,
    const uint32_t* __restrict__ page_ids,
    const uint32_t* __restrict__ res2_page_ids,
    const uint8_t* __restrict__ page_encodings,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    // Common
    const int32_t* __restrict__ pos,
    int32_t rows,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8_1
) {
    union SharedBuf {
        struct {
            __align__(16) __half k[16][136];    // 4,352 B (bank-conflict-free LDS.32)
            __align__(16) __half vt[128][18];   // 4,608 B (bank-conflict-free LDS.32)
            __align__(16) __half r[3][32][16];  // 3,072 B (32 rows x 3 heads x 16 fp16)
            __align__(16) __half rel[48][16];   // 1,536 B (up to 48 rel distances fp16)
        } main;
        __align__(16) float epilogue_o[3][8][128]; // 12,288 B (reuses main SMEM in 2 wm passes!)
    };
    __shared__ SharedBuf sm;
    __shared__ int32_t s_pos[32];
    __shared__ float s_inv_l[3][32];

    // Longest-first causal scheduling eliminates final-wave SM tail imbalance!
    const int r0 = (gridDim.x - 1 - blockIdx.x) * 32;
    const int g = blockIdx.y; // 0..7
    if (r0 >= rows) return;
    const int chunk = min(32, rows - r0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..5
    const int lane = tid & 31;
    const int wm = (warp >= 3) ? 1 : 0; // 0: rows 0..15, 1: rows 16..31
    const int qi = warp - wm * 3;       // 0..2 (GQA head index within group g)
    const int group = lane >> 2;        // 0..7
    const int t4 = lane & 3;            // 0..3
    const int h = g * 3 + qi;

    if (tid < 32) {
        s_pos[tid] = (tid < chunk) ? pos[r0 + tid] : pos[r0 + chunk - 1];
    }
    // Cooperatively load r[chunk, 3 heads, 16] as FP16 into sm.main.r
    for (int idx = tid; idx < 3 * 32 * 8; idx += 192) {
        const int c2 = idx & 7;
        const int rm = (idx >> 3) & 31;
        const int qh = idx >> 8;
        __half2 hv = __floats2half2_rn(0.0f, 0.0f);
        if (rm < chunk) {
            const float2 rv = *reinterpret_cast<const float2*>(
                r + ((size_t)(r0 + rm) * BARBATOS_Q_HEADS + (g * 3 + qh)) * BARBATOS_REL_LEN + c2 * 2);
            hv = __floats2half2_rn(rv.x, rv.y);
        }
        *reinterpret_cast<__half2*>(&sm.main.r[qh][rm][c2 * 2]) = hv;
    }
    __syncthreads();

    int pr_min = s_pos[0];
    int pr_max = s_pos[0];
#pragma unroll
    for (int m = 1; m < 32; ++m) {
        if (m < chunk) {
            pr_min = min(pr_min, s_pos[m]);
            pr_max = max(pr_max, s_pos[m]);
        }
    }

    // Load Q[16, 128] for this warp's (wm, qi) slice scaled by rsqrt(128) into FP16 MMA registers
    const float scale = rsqrtf((float)BARBATOS_HEAD_DIM);
    uint32_t q_reg[8][4];
    const int rm0 = wm * 16 + group;
    const int rm1 = rm0 + 8;
    // Hoist relative-position query vectors into registers once (eliminates 64x redundant SMEM reloads per SWA window!)
    const uint4 r0_a0 = *reinterpret_cast<const uint4*>(&sm.main.r[qi][rm0][0]);
    const uint4 r0_a1 = *reinterpret_cast<const uint4*>(&sm.main.r[qi][rm0][8]);
    const uint4 r1_a0 = *reinterpret_cast<const uint4*>(&sm.main.r[qi][rm1][0]);
    const uint4 r1_a1 = *reinterpret_cast<const uint4*>(&sm.main.r[qi][rm1][8]);
    const float* qp0 = (rm0 < chunk) ? (q + ((size_t)(r0 + rm0) * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM) : nullptr;
    const float* qp1 = (rm1 < chunk) ? (q + ((size_t)(r0 + rm1) * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM) : nullptr;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        const int k0 = kc * 16 + t4 * 2;
        if (qp0) {
            const float2 f0 = *reinterpret_cast<const float2*>(qp0 + k0);
            const float2 f2 = *reinterpret_cast<const float2*>(qp0 + k0 + 8);
            q_reg[kc][0] = attn_u32_from_h2(__floats2half2_rn(f0.x * scale, f0.y * scale));
            q_reg[kc][2] = attn_u32_from_h2(__floats2half2_rn(f2.x * scale, f2.y * scale));
        } else {
            q_reg[kc][0] = 0u;
            q_reg[kc][2] = 0u;
        }
        if (qp1) {
            const float2 f1 = *reinterpret_cast<const float2*>(qp1 + k0);
            const float2 f3 = *reinterpret_cast<const float2*>(qp1 + k0 + 8);
            q_reg[kc][1] = attn_u32_from_h2(__floats2half2_rn(f1.x * scale, f1.y * scale));
            q_reg[kc][3] = attn_u32_from_h2(__floats2half2_rn(f3.x * scale, f3.y * scale));
        } else {
            q_reg[kc][1] = 0u;
            q_reg[kc][3] = 0u;
        }
    }

    // Initialize online softmax with exact attention sink
    float m0 = (rm0 < chunk) ? sink[(size_t)(r0 + rm0) * BARBATOS_Q_HEADS + h] : 0.0f;
    float m1 = (rm1 < chunk) ? sink[(size_t)(r0 + rm1) * BARBATOS_Q_HEADS + h] : 0.0f;
    float l0 = 1.0f;
    float l1 = 1.0f;
    float o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = 0.0f;
        o_reg[dt][1] = 0.0f;
        o_reg[dt][2] = 0.0f;
        o_reg[dt][3] = 0.0f;
    }

    const int pr0 = s_pos[rm0];
    const int pr1 = s_pos[rm1];
    const int cap_mask = swa_cap - 1;
    const bool pow2_cap = IS_SWA ? ((swa_cap > 0) && ((swa_cap & cap_mask) == 0)) : false;

    const size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * kResVecBytes;

    const int k_tile_start = IS_SWA ? (max(0, pr_min - window + 1)) : 0;
    const int num_tiles = IS_SWA
        ? ((pr_max - k_tile_start) / BARBATOS_PAGE_TOKENS + 1)
        : ((pr_max / BARBATOS_PAGE_TOKENS) + 1);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int k_base = IS_SWA ? (k_tile_start + tile * BARBATOS_PAGE_TOKENS) : (tile * BARBATOS_PAGE_TOKENS);

        // 1. All 6 warps cooperatively load 16-token KV tile (2-3 tokens/warp instead of 5-6!)
        if constexpr (IS_SWA) {
            for (int tok = warp; tok < 16; tok += 6) {
                const int pk = k_base + tok;
                if (pk <= pr_max) {
                    const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
                    const size_t kv_off = ((size_t)cell * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM + lane * 4;
                    __half2 kh0, kh1, vh0, vh1;
                    load_fp8x4_h2(k_ring_fp8 + kv_off, kh0, kh1);
                    load_fp8x4_h2(v_ring_fp8 + kv_off, vh0, vh1);
                    *reinterpret_cast<uint2*>(&sm.main.k[tok][lane * 4]) =
                        make_uint2(attn_u32_from_h2(kh0), attn_u32_from_h2(kh1));
                    sm.main.vt[lane * 4 + 0][tok] = __low2half(vh0);
                    sm.main.vt[lane * 4 + 1][tok] = __high2half(vh0);
                    sm.main.vt[lane * 4 + 2][tok] = __low2half(vh1);
                    sm.main.vt[lane * 4 + 3][tok] = __high2half(vh1);
                } else {
                    *reinterpret_cast<uint2*>(&sm.main.k[tok][lane * 4]) = make_uint2(0u, 0u);
                    const __half z = __float2half_rn(0.0f);
                    sm.main.vt[lane * 4 + 0][tok] = z;
                    sm.main.vt[lane * 4 + 1][tok] = z;
                    sm.main.vt[lane * 4 + 2][tok] = z;
                    sm.main.vt[lane * 4 + 3][tok] = z;
                }
            }
        } else {
            const uint32_t phys = page_ids[tile];
            const uint8_t enc = page_encodings ? page_encodings[tile] : (uint8_t)BARBATOS_KV_FP8_EXACT;
            const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;
            const bool use_res2 = (enc == BARBATOS_KV_LOOP_RESIDUAL_INT2)
                && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
                && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
                && (res2_page_ids[tile] != 0xFFFFFFFFu);
            const bool use_shared = (enc == BARBATOS_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);
            const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
            const uint8_t* visit_base = page_base + (size_t)read_visit * visit_stride;
            const uint8_t* res_base = use_res2
                ? (res2_page_pool + (size_t)res2_page_ids[tile] * res_page_stride + (size_t)res_slot_idx * res_slot_stride)
                : nullptr;

            for (int tok = warp; tok < 16; tok += 6) {
                const int pk = k_base + tok;
                if (pk <= pr_max) {
                    const size_t vec_off = ((size_t)tok * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
                    const uint8_t* k_ptr = visit_base + vec_off;
                    const uint8_t* v_ptr = k_ptr + kv_stride;
                    if (use_res2) {
                        const size_t res_vec_off = ((size_t)tok * BARBATOS_KV_HEADS + g) * kResVecBytes;
                        float kv_arr[4], vv_arr[4];
                        load_res2_vec4(k_ptr, res_base + res_vec_off, lane, kv_arr);
                        load_res2_vec4(v_ptr, res_base + res_kv_stride + res_vec_off, lane, vv_arr);
                        const __half2 kh0 = __floats2half2_rn(kv_arr[0], kv_arr[1]);
                        const __half2 kh1 = __floats2half2_rn(kv_arr[2], kv_arr[3]);
                        *reinterpret_cast<uint2*>(&sm.main.k[tok][lane * 4]) =
                            make_uint2(attn_u32_from_h2(kh0), attn_u32_from_h2(kh1));
                        sm.main.vt[lane * 4 + 0][tok] = __float2half_rn(vv_arr[0]);
                        sm.main.vt[lane * 4 + 1][tok] = __float2half_rn(vv_arr[1]);
                        sm.main.vt[lane * 4 + 2][tok] = __float2half_rn(vv_arr[2]);
                        sm.main.vt[lane * 4 + 3][tok] = __float2half_rn(vv_arr[3]);
                    } else {
                        __half2 kh0, kh1, vh0, vh1;
                        load_fp8x4_h2(k_ptr + lane * 4, kh0, kh1);
                        load_fp8x4_h2(v_ptr + lane * 4, vh0, vh1);
                        *reinterpret_cast<uint2*>(&sm.main.k[tok][lane * 4]) =
                            make_uint2(attn_u32_from_h2(kh0), attn_u32_from_h2(kh1));
                        sm.main.vt[lane * 4 + 0][tok] = __low2half(vh0);
                        sm.main.vt[lane * 4 + 1][tok] = __high2half(vh0);
                        sm.main.vt[lane * 4 + 2][tok] = __low2half(vh1);
                        sm.main.vt[lane * 4 + 3][tok] = __high2half(vh1);
                    }
                } else {
                    *reinterpret_cast<uint2*>(&sm.main.k[tok][lane * 4]) = make_uint2(0u, 0u);
                    const __half z = __float2half_rn(0.0f);
                    sm.main.vt[lane * 4 + 0][tok] = z;
                    sm.main.vt[lane * 4 + 1][tok] = z;
                    sm.main.vt[lane * 4 + 2][tok] = z;
                    sm.main.vt[lane * 4 + 3][tok] = z;
                }
            }
        }

        // Load relevant rel_table slice into sm.main.rel[48][16] (FP16) if any (pr - pk) < BARBATOS_REL_EXTENT
        const int d_lo_raw = pr_min - (k_base + 15);
        const int d_hi_raw = pr_max - k_base;
        const bool has_rel = (d_hi_raw >= 0) && (d_lo_raw < BARBATOS_REL_EXTENT);
        const int d_base = max(0, d_lo_raw);
        const int d_end = min(BARBATOS_REL_EXTENT - 1, d_hi_raw);
        const int d_span = d_end - d_base + 1;
        const bool use_sm_rel = has_rel && (d_span <= 48);
        if (use_sm_rel) {
            const int total_h2 = d_span * 8;
            for (int idx = tid; idx < total_h2; idx += 192) {
                const int du = idx >> 3;
                const int c2 = idx & 7;
                const float2 rv = __ldg(reinterpret_cast<const float2*>(
                    rel_table + (size_t)(d_base + du) * BARBATOS_REL_LEN + c2 * 2));
                *reinterpret_cast<__half2*>(&sm.main.rel[du][c2 * 2]) = __floats2half2_rn(rv.x, rv.y);
            }
        }
        __syncthreads();

        // 2. Tensor Core Q @ K^T: [16 x 128] x [16 x 128]^T -> S[2][4] (16 x 16 FP32)
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int k0 = kc * 16;
            const uint32_t kb00 = *reinterpret_cast<const uint32_t*>(&sm.main.k[group    ][k0 + t4 * 2    ]);
            const uint32_t kb01 = *reinterpret_cast<const uint32_t*>(&sm.main.k[group    ][k0 + t4 * 2 + 8]);
            const uint32_t kb10 = *reinterpret_cast<const uint32_t*>(&sm.main.k[group + 8][k0 + t4 * 2    ]);
            const uint32_t kb11 = *reinterpret_cast<const uint32_t*>(&sm.main.k[group + 8][k0 + t4 * 2 + 8]);
            attn_mma_m16n8k16_f16(s00, s01, s02, s03, q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], kb00, kb01);
            attn_mma_m16n8k16_f16(s10, s11, s12, s13, q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], kb10, kb11);
        }

        // 3. Add relative position bias (fast FP16 __hfma2) & apply causal (+ SWA window) mask
        const int pk0 = k_base + t4 * 2;
        const int pk1 = pk0 + 1;
        const int pk2 = pk0 + 8;
        const int pk3 = pk0 + 9;
        const auto apply_bias_mask = [&](float& val, int pr, int pk, int rm, uint4 ra0, uint4 ra1) {
            const bool valid = IS_SWA
                ? (pk <= pr && pk >= pr - window + 1)
                : (pk <= pr);
            if (!valid || rm >= chunk) {
                val = -INFINITY;
                return;
            }
            if (has_rel) {
                const int dist = pr - pk;
                if (dist >= 0 && dist < BARBATOS_REL_EXTENT) {
                    if (use_sm_rel) {
                        val += dot16_h2_reg(ra0, ra1, &sm.main.rel[dist - d_base][0]);
                    } else {
                        val += dot16_hf(&sm.main.r[qi][rm][0], rel_table + (size_t)dist * BARBATOS_REL_LEN);
                    }
                }
            }
        };
        apply_bias_mask(s00, pr0, pk0, rm0, r0_a0, r0_a1);
        apply_bias_mask(s01, pr0, pk1, rm0, r0_a0, r0_a1);
        apply_bias_mask(s10, pr0, pk2, rm0, r0_a0, r0_a1);
        apply_bias_mask(s11, pr0, pk3, rm0, r0_a0, r0_a1);
        apply_bias_mask(s02, pr1, pk0, rm1, r1_a0, r1_a1);
        apply_bias_mask(s03, pr1, pk1, rm1, r1_a0, r1_a1);
        apply_bias_mask(s12, pr1, pk2, rm1, r1_a0, r1_a1);
        apply_bias_mask(s13, pr1, pk3, rm1, r1_a0, r1_a1);

        // 4. Online Softmax across the 4 lanes (t4=0..3) owning each row
        float mt0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        float mt1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));

        const float mn0 = fmaxf(m0, mt0);
        const float mn1 = fmaxf(m1, mt1);
        const float a0 = (mn0 > -INFINITY) ? __expf(m0 - mn0) : 1.0f;
        const float a1 = (mn1 > -INFINITY) ? __expf(m1 - mn1) : 1.0f;
        m0 = mn0;
        m1 = mn1;

        const float p00 = (mn0 > -INFINITY) ? __expf(s00 - mn0) : 0.0f;
        const float p01 = (mn0 > -INFINITY) ? __expf(s01 - mn0) : 0.0f;
        const float p10 = (mn0 > -INFINITY) ? __expf(s10 - mn0) : 0.0f;
        const float p11 = (mn0 > -INFINITY) ? __expf(s11 - mn0) : 0.0f;
        float ls0 = (p00 + p01) + (p10 + p11);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        l0 = fmaf(l0, a0, ls0);

        const float p02 = (mn1 > -INFINITY) ? __expf(s02 - mn1) : 0.0f;
        const float p03 = (mn1 > -INFINITY) ? __expf(s03 - mn1) : 0.0f;
        const float p12 = (mn1 > -INFINITY) ? __expf(s12 - mn1) : 0.0f;
        const float p13 = (mn1 > -INFINITY) ? __expf(s13 - mn1) : 0.0f;
        float ls1 = (p02 + p03) + (p12 + p13);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        l1 = fmaf(l1, a1, ls1);

        if (a0 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_reg[dt][0] *= a0;
                o_reg[dt][1] *= a0;
            }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_reg[dt][2] *= a1;
                o_reg[dt][3] *= a1;
            }
        }

        // 5. Tensor Core P @ V: [16 x 16] x [16 x 128] -> O[16][4] (zero shuffles!)
        const uint32_t pa0 = attn_u32_from_h2(__floats2half2_rn(p00, p01));
        const uint32_t pa1 = attn_u32_from_h2(__floats2half2_rn(p02, p03));
        const uint32_t pa2 = attn_u32_from_h2(__floats2half2_rn(p10, p11));
        const uint32_t pa3 = attn_u32_from_h2(__floats2half2_rn(p12, p13));
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_row = dt * 8 + group;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm.main.vt[d_row][t4 * 2    ]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm.main.vt[d_row][t4 * 2 + 8]);
            attn_mma_m16n8k16_f16(
                o_reg[dt][0], o_reg[dt][1], o_reg[dt][2], o_reg[dt][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    // 6. Epilogue: 2 wm-passes over unioned 12 KiB SMEM -> gate + F32 + Q8_1
    if (t4 == 0) {
        s_inv_l[qi][rm0] = 1.0f / l0;
        s_inv_l[qi][rm1] = 1.0f / l1;
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        if (wm == pass) {
            const int m_base = pass * 16;
            const int sub_chunk = max(0, min(16, chunk - m_base));
            if (sub_chunk > 0) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    sm.epilogue_o[qi][group][dt * 8 + t4 * 2    ] = o_reg[dt][0];
                    sm.epilogue_o[qi][group][dt * 8 + t4 * 2 + 1] = o_reg[dt][1];
                }
                __syncwarp();
                const int n_lo = min(8, sub_chunk);
                for (int ms = 0; ms < n_lo; ++ms) {
                    const int m = m_base + ms;
                    const float inv_l = s_inv_l[qi][m];
                    const float4 ov = *reinterpret_cast<const float4*>(&sm.epilogue_o[qi][ms][lane * 4]);
                    const size_t goff = ((size_t)(r0 + m) * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
                    const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
                    store_attn_head_out(
                        r0 + m, h, lane,
                        (ov.x * inv_l) * sigmoidf_(gv.x), (ov.y * inv_l) * sigmoidf_(gv.y),
                        (ov.z * inv_l) * sigmoidf_(gv.z), (ov.w * inv_l) * sigmoidf_(gv.w),
                        out, out_q8_1
                    );
                }
                __syncwarp();
                if (sub_chunk > 8) {
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        sm.epilogue_o[qi][group][dt * 8 + t4 * 2    ] = o_reg[dt][2];
                        sm.epilogue_o[qi][group][dt * 8 + t4 * 2 + 1] = o_reg[dt][3];
                    }
                    __syncwarp();
                    const int n_hi = sub_chunk - 8;
                    for (int ms = 0; ms < n_hi; ++ms) {
                        const int m = m_base + 8 + ms;
                        const float inv_l = s_inv_l[qi][m];
                        const float4 ov = *reinterpret_cast<const float4*>(&sm.epilogue_o[qi][ms][lane * 4]);
                        const size_t goff = ((size_t)(r0 + m) * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM + lane * 4;
                        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
                        store_attn_head_out(
                            r0 + m, h, lane,
                            (ov.x * inv_l) * sigmoidf_(gv.x), (ov.y * inv_l) * sigmoidf_(gv.y),
                            (ov.z * inv_l) * sigmoidf_(gv.z), (ov.w * inv_l) * sigmoidf_(gv.w),
                            out, out_q8_1
                        );
                    }
                }
            }
        }
        if (pass == 0) __syncthreads();
    }
}

} // namespace

extern "C" {

int32_t barbatos_swa_attn_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint8_t* k_ring_fp8,
    const uint8_t* v_ring_fp8,
    const int32_t* pos,
    int32_t rows,
    int32_t swa_cap,
    int32_t window,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
) {
    if (rows <= 0) return 0;
    if (swa_cap <= 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 1 && splitk_scratch != nullptr) {
        dim3 g1(kSplitKBlocks, BARBATOS_Q_HEADS);
        cudaError_t err = barbatos_launch_pdl(swa_attn_splitk_part_kernel, g1, dim3(64), 0, stream,
            q, r, sink, rel_table, k_ring_fp8, v_ring_fp8, pos, swa_cap, window, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(attn_splitk_merge_kernel, dim3(BARBATOS_Q_HEADS), dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows >= 2 && rows <= 32 && splitk_scratch != nullptr) {
        dim3 g1(rows, BARBATOS_KV_HEADS, kGqaSplitK);
        cudaError_t err = barbatos_launch_pdl(swa_attn_gqa3_f32_kernel<kGqaSplitK>, g1, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, k_ring_fp8, v_ring_fp8,
            (const uint64_t*)nullptr, (const uint64_t*)nullptr, (const int32_t*)nullptr,
            pos, swa_cap, window, (float*)nullptr, (SmemQ8_1*)nullptr, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g2(rows, BARBATOS_Q_HEADS);
        return (int32_t)barbatos_launch_pdl(attn_gqa_splitk_merge_kernel<kGqaSplitK>, g2, dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows > 32) {
        dim3 grid((rows + 31) / 32, BARBATOS_KV_HEADS);
        flash_prefill_gqa3_mma_kernel<true><<<grid, 192, 0, (cudaStream_t)stream>>>(
            q, r, sink, gate, rel_table,
            k_ring_fp8, v_ring_fp8, swa_cap, window,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
            pos, rows, out, (SmemQ8_1*)out_q8_1);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 8) {
        dim3 grid(rows, BARBATOS_KV_HEADS);
        return (int32_t)barbatos_launch_pdl(swa_attn_gqa3_f32_kernel<1>, grid, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, k_ring_fp8, v_ring_fp8,
            (const uint64_t*)nullptr, (const uint64_t*)nullptr, (const int32_t*)nullptr,
            pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1, (float*)nullptr);
    }
    dim3 grid(rows, BARBATOS_Q_HEADS);
    return (int32_t)barbatos_launch_pdl(swa_attn_f32_kernel, grid, dim3(kAttnWarps * 32), 0, stream,
        q, r, sink, gate, rel_table, k_ring_fp8, v_ring_fp8,
        (const uint64_t*)nullptr, (const uint64_t*)nullptr, (const int32_t*)nullptr,
        pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_swa_attn_batch_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint64_t* k_ring_tbl,
    const uint64_t* v_ring_tbl,
    const int32_t* batch_slots,
    const int32_t* pos,
    int32_t rows,
    int32_t swa_cap,
    int32_t window,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
) {
    if (rows <= 0) return 0;
    if (swa_cap <= 0) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 2 && rows <= 32 && splitk_scratch != nullptr) {
        dim3 g1(rows, BARBATOS_KV_HEADS, kGqaSplitK);
        cudaError_t err = barbatos_launch_pdl(swa_attn_gqa3_f32_kernel<kGqaSplitK>, g1, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            k_ring_tbl, v_ring_tbl, batch_slots,
            pos, swa_cap, window, (float*)nullptr, (SmemQ8_1*)nullptr, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g2(rows, BARBATOS_Q_HEADS);
        return (int32_t)barbatos_launch_pdl(attn_gqa_splitk_merge_kernel<kGqaSplitK>, g2, dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows >= 8) {
        dim3 grid(rows, BARBATOS_KV_HEADS);
        return (int32_t)barbatos_launch_pdl(swa_attn_gqa3_f32_kernel<1>, grid, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
            k_ring_tbl, v_ring_tbl, batch_slots,
            pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1, (float*)nullptr);
    }
    dim3 grid(rows, BARBATOS_Q_HEADS);
    return (int32_t)barbatos_launch_pdl(swa_attn_f32_kernel, grid, dim3(kAttnWarps * 32), 0, stream,
        q, r, sink, gate, rel_table, (const uint8_t*)nullptr, (const uint8_t*)nullptr,
        k_ring_tbl, v_ring_tbl, batch_slots,
        pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_paged_full_attn_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint8_t* fp8_page_pool,
    const uint8_t* res2_page_pool,
    const uint32_t* page_ids,
    const uint32_t* res2_page_ids,
    const uint8_t* page_encodings,
    const int32_t* pos,
    int32_t rows,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows == 1 && splitk_scratch != nullptr) {
        dim3 g1(kSplitKBlocks, BARBATOS_Q_HEADS);
        cudaError_t err = barbatos_launch_pdl(paged_full_attn_splitk_part_kernel, g1, dim3(64), 0, stream,
            q, r, sink, rel_table, fp8_page_pool, res2_page_pool,
            page_ids, res2_page_ids, page_encodings, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(attn_splitk_merge_kernel, dim3(BARBATOS_Q_HEADS), dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows >= 2 && rows <= 32 && splitk_scratch != nullptr) {
        dim3 g1(rows, BARBATOS_KV_HEADS, kGqaSplitK);
        cudaError_t err = barbatos_launch_pdl(paged_full_attn_gqa3_f32_kernel<kGqaSplitK>, g1, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
            page_ids, res2_page_ids, page_encodings, (int32_t)0, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, (float*)nullptr, (SmemQ8_1*)nullptr, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g2(rows, BARBATOS_Q_HEADS);
        return (int32_t)barbatos_launch_pdl(attn_gqa_splitk_merge_kernel<kGqaSplitK>, g2, dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows > 32) {
        dim3 grid((rows + 31) / 32, BARBATOS_KV_HEADS);
        flash_prefill_gqa3_mma_kernel<false><<<grid, 192, 0, (cudaStream_t)stream>>>(
            q, r, sink, gate, rel_table,
            nullptr, nullptr, 0, 0,
            fp8_page_pool, res2_page_pool, page_ids, res2_page_ids, page_encodings,
            full_visit_idx, anchor_visit_idx, res_slot_idx,
            pos, rows, out, (SmemQ8_1*)out_q8_1);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 8) {
        dim3 grid(rows, BARBATOS_KV_HEADS);
        return (int32_t)barbatos_launch_pdl(paged_full_attn_gqa3_f32_kernel<1>, grid, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
            page_ids, res2_page_ids, page_encodings, (int32_t)0, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1, (float*)nullptr);
    }
    dim3 grid(rows, BARBATOS_Q_HEADS);
    return (int32_t)barbatos_launch_pdl(paged_full_attn_f32_kernel, grid, dim3(kAttnWarps * 32), 0, stream,
        q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
        page_ids, res2_page_ids, page_encodings, (int32_t)0, pos,
        full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_paged_full_attn_batch_f32(
    const float* q,
    const float* r,
    const float* sink,
    const float* gate,
    const float* rel_table,
    const uint8_t* fp8_page_pool,
    const uint8_t* res2_page_pool,
    const uint32_t* batch_page_ids,
    const uint32_t* batch_res2_page_ids,
    const uint8_t* batch_page_encodings,
    int32_t batch_page_stride,
    const int32_t* pos,
    int32_t rows,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* out,
    void* out_q8_1,
    float* splitk_scratch,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows >= 2 && rows <= 32 && splitk_scratch != nullptr) {
        dim3 g1(rows, BARBATOS_KV_HEADS, kGqaSplitK);
        cudaError_t err = barbatos_launch_pdl(paged_full_attn_gqa3_f32_kernel<kGqaSplitK>, g1, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
            batch_page_ids, batch_res2_page_ids, batch_page_encodings, batch_page_stride, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, (float*)nullptr, (SmemQ8_1*)nullptr, splitk_scratch);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g2(rows, BARBATOS_Q_HEADS);
        return (int32_t)barbatos_launch_pdl(attn_gqa_splitk_merge_kernel<kGqaSplitK>, g2, dim3(32), 0, stream,
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
    }
    if (rows >= 8) {
        dim3 grid(rows, BARBATOS_KV_HEADS);
        return (int32_t)barbatos_launch_pdl(paged_full_attn_gqa3_f32_kernel<1>, grid, dim3(kAttnWarps * 32), 0, stream,
            q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
            batch_page_ids, batch_res2_page_ids, batch_page_encodings, batch_page_stride, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1, (float*)nullptr);
    }
    dim3 grid(rows, BARBATOS_Q_HEADS);
    return (int32_t)barbatos_launch_pdl(paged_full_attn_f32_kernel, grid, dim3(kAttnWarps * 32), 0, stream,
        q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
        batch_page_ids, batch_res2_page_ids, batch_page_encodings, batch_page_stride, pos,
        full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_residual_compact_page(
    const uint8_t* fp8_page_pool,
    uint32_t src_fp8_page_id,
    uint8_t* res2_page_pool,
    uint32_t dst_res2_page_id,
    void* stream
) {
    int32_t total_vecs = kResVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS;
    residual_compact_page_kernel<<<total_vecs, 32, 0, (cudaStream_t)stream>>>(
        fp8_page_pool, src_fp8_page_id, res2_page_pool, dst_res2_page_id);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
