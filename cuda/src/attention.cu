#include "kiln_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kFullVisits = 8;
constexpr int kResVisits = 4;
constexpr int kResVecBytes = 36; // half alpha (2) + half scale (2) + 32B packed 2-bit codes (128 values)
constexpr int kAttnWarps = 8;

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
        const size_t goff = ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM + lane * 4;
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
        const int blk = (row * KILN_Q_HEADS + h) * 4 + (lane >> 3);
        const int sub = lane & 7;
        out_q8_1[blk].qs[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) out_q8_1[blk].d = d;
    }
}

__device__ __forceinline__ float4 load_fp8x4_f32(const uint8_t* ptr) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(ptr);
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u >> 16), __NV_E4M3);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float warp16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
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
    uint16_t a_bits = (uint16_t)res2_36[0] | ((uint16_t)res2_36[1] << 8);
    uint16_t s_bits = (uint16_t)res2_36[2] | ((uint16_t)res2_36[3] << 8);
    __half ah, sh;
    *reinterpret_cast<uint16_t*>(&ah) = a_bits;
    *reinterpret_cast<uint16_t*>(&sh) = s_bits;
    const float alpha = __half2float(ah);
    const float scale = __half2float(sh);

    const uint8_t packed = res2_36[4 + lane];
    static constexpr float kLevels[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    float rhat[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int code = (packed >> (u * 2)) & 3;
        rhat[u] = kLevels[code] * scale;
    }
    warp_rht128_inv(rhat, lane);

#pragma unroll
    for (int u = 0; u < 4; ++u) {
        float anc = fp8_e4m3_to_f32(anchor_fp8_128[lane * 4 + u]);
        out[u] = fmaf(alpha, anc, rhat[u]);
    }
}

__global__ void residual_compact_page_kernel(
    const uint8_t* __restrict__ fp8_page_pool,
    uint32_t src_fp8_page_id,
    uint8_t* __restrict__ res2_page_pool,
    uint32_t dst_res2_page_id
) {
    const int idx = blockIdx.x;
    const int lane = threadIdx.x;

    const int head = idx % KILN_KV_HEADS;
    const int t1 = idx / KILN_KV_HEADS;
    const int tok = t1 % KILN_PAGE_TOKENS;
    const int t2 = t1 / KILN_PAGE_TOKENS;
    const int kv = t2 % 2;
    const int res_slot = t2 / 2;

    const int src_visit = res_slot + 1;
    const int anc_visit = (res_slot & 1) == 0 ? 5 : 6;

    const size_t page_stride = (size_t)kFullVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t vec_off = ((size_t)tok * KILN_KV_HEADS + head) * KILN_HEAD_DIM;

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
    float rms = sqrtf(ss / (float)KILN_HEAD_DIM);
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

    const size_t res_page_stride = (size_t)kResVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;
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

// 8-Warp Split-K FlashDecoding SWA Ring Attention + coalesced rel_table[1024,16] + FP8x4 + fused Q8_1 out!
__global__ void __launch_bounds__(256) swa_attn_f32_kernel(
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
    __shared__ float sm_acc[kAttnWarps][KILN_HEAD_DIM];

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
    const bool pow2_cap = (swa_cap & cap_mask) == 0;
    const float scale = rsqrtf((float)KILN_HEAD_DIM);

    const float4 qv = *reinterpret_cast<const float4*>(q + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM + lane * 4);
    const float* r_ptr = r + ((size_t)row * KILN_Q_HEADS + h) * KILN_REL_LEN;
    float rv = (lane < KILN_REL_LEN) ? r_ptr[lane] : 0.0f;

    float m = (warp == 0) ? sink[(size_t)row * KILN_Q_HEADS + h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pk = lo + warp; pk <= pr; pk += kAttnWarps) {
        const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
        const size_t kv_off = ((size_t)cell * KILN_KV_HEADS + g) * KILN_HEAD_DIM + lane * 4;
        const float4 kv = load_fp8x4_f32(k_ring_fp8 + kv_off);
        const float4 vv = load_fp8x4_f32(v_ring_fp8 + kv_off);

        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot) * scale;

        const int dist = pr - pk;
        if (dist < KILN_REL_EXTENT) {
            float rb = (lane < KILN_REL_LEN) ? rv * __ldg(&rel_table[(size_t)dist * KILN_REL_LEN + lane]) : 0.0f;
            dot += __shfl_sync(0xffffffffu, warp16_sum(rb), 0);
        }

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vv.x);
            acc1 = fmaf(acc1, exp_old, vv.y);
            acc2 = fmaf(acc2, exp_old, vv.z);
            acc3 = fmaf(acc3, exp_old, vv.w);
            m = dot;
        } else {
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
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < kAttnWarps; ++w) mg = fmaxf(mg, sm_m[w]);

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
        const float inv_l = 1.0f / lg;
        const size_t goff = ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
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

// 8-Warp Split-K FlashDecoding Paged Full Attention supporting mixed Fp8Exact + LoopResidualInt2 + LoopAnchorShared!
__global__ void __launch_bounds__(256) paged_full_attn_f32_kernel(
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
    __shared__ float sm_acc[kAttnWarps][KILN_HEAD_DIM];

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
    const float scale = rsqrtf((float)KILN_HEAD_DIM);

    const float* q_ptr = q + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
    const float* r_ptr = r + ((size_t)row * KILN_Q_HEADS + h) * KILN_REL_LEN;
    float qv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = q_ptr[lane * 4 + u];
    float rv = (lane < KILN_REL_LEN) ? r_ptr[lane] : 0.0f;

    float m = (warp == 0) ? sink[(size_t)row * KILN_Q_HEADS + h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t page_stride = (size_t)kFullVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;

    // Split across tokens so even single-page prompts utilize all 4 warps!
    const int num_pages = (pr / KILN_PAGE_TOKENS) + 1;
    for (int pg = 0; pg < num_pages; ++pg) {
        const uint32_t phys = page_ids[pg];
        const uint8_t enc = page_encodings ? page_encodings[pg] : (uint8_t)KILN_KV_FP8_EXACT;
        const int tok_start = pg * KILN_PAGE_TOKENS;
        const int tok_end = min(tok_start + KILN_PAGE_TOKENS, pr + 1);

        const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;

        const bool use_res2 = (enc == KILN_KV_LOOP_RESIDUAL_INT2)
            && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
            && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
            && (res2_page_ids[pg] != 0xFFFFFFFFu);
        const bool use_shared = (enc == KILN_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);

        const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
        const uint8_t* k_visit_base = page_base + (size_t)read_visit * visit_stride;
        const uint8_t* v_visit_base = k_visit_base + kv_stride;

        const uint8_t* res_k_base = nullptr;
        const uint8_t* res_v_base = nullptr;
        if (use_res2) {
            const uint8_t* rb = res2_page_pool
                + (size_t)res2_page_ids[pg] * res_page_stride
                + (size_t)res_slot_idx * res_slot_stride;
            res_k_base = rb;
            res_v_base = rb + res_kv_stride;
        }

        for (int pk = tok_start + warp; pk < tok_end; pk += kAttnWarps) {
            const int ti = pk - tok_start;
            const size_t vec_off = ((size_t)ti * KILN_KV_HEADS + g) * KILN_HEAD_DIM;
            const uint8_t* k_ptr = k_visit_base + vec_off;
            const uint8_t* v_ptr = v_visit_base + vec_off;

            float kv[4], vv[4];
            if (use_res2) {
                const size_t roff = ((size_t)ti * KILN_KV_HEADS + g) * kResVecBytes;
                load_res2_vec4(k_ptr, res_k_base + roff, lane, kv);
                load_res2_vec4(v_ptr, res_v_base + roff, lane, vv);
            } else {
                float4 kf = load_fp8x4_f32(k_ptr + lane * 4);
                float4 vf = load_fp8x4_f32(v_ptr + lane * 4);
                kv[0] = kf.x; kv[1] = kf.y; kv[2] = kf.z; kv[3] = kf.w;
                vv[0] = vf.x; vv[1] = vf.y; vv[2] = vf.z; vv[3] = vf.w;
            }

            float dot = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
            dot = warp_sum(dot) * scale;

            const int dist = pr - pk;
            if (dist < KILN_REL_EXTENT) {
                float rb = (lane < KILN_REL_LEN) ? rv * __ldg(&rel_table[(size_t)dist * KILN_REL_LEN + lane]) : 0.0f;
                dot += __shfl_sync(0xffffffffu, warp16_sum(rb), 0);
            }

            if (dot > m) {
                const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
                l = l * exp_old + 1.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u) acc[u] = fmaf(acc[u], exp_old, vv[u]);
                m = dot;
            } else {
                const float e = __expf(dot - m);
                l += e;
#pragma unroll
                for (int u = 0; u < 4; ++u) acc[u] = fmaf(e, vv[u], acc[u]);
            }
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) sm_acc[warp][lane * 4 + u] = acc[u];
    __syncthreads();

    if (warp == 0) {
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < kAttnWarps; ++w) mg = fmaxf(mg, sm_m[w]);

        float lg = 0.0f;
        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                float coeff = expf(sm_m[w] - mg);
                lg += sm_l[w] * coeff;
#pragma unroll
                for (int u = 0; u < 4; ++u) out_v[u] = fmaf(coeff, sm_acc[w][lane * 4 + u], out_v[u]);
            }
        }
        const float inv_l = 1.0f / lg;
        const size_t goff = ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM + lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(gate + goff);
        store_attn_head_out(
            row, h, lane,
            (out_v[0] * inv_l) * sigmoidf_(gv.x),
            (out_v[1] * inv_l) * sigmoidf_(gv.y),
            (out_v[2] * inv_l) * sigmoidf_(gv.z),
            (out_v[3] * inv_l) * sigmoidf_(gv.w),
            out, out_q8_1
        );
    }
}

// Multi-Block Split-K FlashDecoding SWA & Paged Full Attention for rows==1:
// 8 blocks per Q-head -> 192 blocks saturating ALL 188 Blackwell SMs!
// Each block has 2 warps (64 threads) -> 16 warps per head splitting KV tokens in parallel!
constexpr int kSplitKBlocks = 8;
constexpr int kSplitKWarps = 2;
constexpr int kSplitKStride = KILN_HEAD_DIM + 4; // 132 floats (528B, 16-byte aligned for float4!)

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
    __shared__ float sm_acc[kSplitKWarps][KILN_HEAD_DIM];

    const int sp = blockIdx.x; // 0..7
    const int h = blockIdx.y;  // 0..23
    const int g = h / 3;
    const int warp = threadIdx.x >> 5; // 0..1
    const int lane = threadIdx.x & 31;

    const int pr = pos[0];
    const int lo = max(0, pr - window + 1);
    const int cap_mask = swa_cap - 1;
    const bool pow2_cap = (swa_cap & cap_mask) == 0;
    const float scale = rsqrtf((float)KILN_HEAD_DIM);

    const float4 qv = *reinterpret_cast<const float4*>(q + (size_t)h * KILN_HEAD_DIM + lane * 4);
    const float* r_ptr = r + (size_t)h * KILN_REL_LEN;
    float rv = (lane < KILN_REL_LEN) ? r_ptr[lane] : 0.0f;

    const int global_w = sp * kSplitKWarps + warp;
    const int total_w = kSplitKBlocks * kSplitKWarps;

    float m = (global_w == 0) ? sink[h] : -INFINITY;
    float l = (global_w == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pk = lo + global_w; pk <= pr; pk += total_w) {
        const int cell = pow2_cap ? (pk & cap_mask) : (pk % swa_cap);
        const size_t kv_off = ((size_t)cell * KILN_KV_HEADS + g) * KILN_HEAD_DIM + lane * 4;
        const float4 kv = load_fp8x4_f32(k_ring_fp8 + kv_off);
        const float4 vv = load_fp8x4_f32(v_ring_fp8 + kv_off);

        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot) * scale;

        const int dist = pr - pk;
        if (dist < KILN_REL_EXTENT) {
            float rb = (lane < KILN_REL_LEN) ? rv * __ldg(&rel_table[(size_t)dist * KILN_REL_LEN + lane]) : 0.0f;
            dot += __shfl_sync(0xffffffffu, warp16_sum(rb), 0);
        }

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vv.x);
            acc1 = fmaf(acc1, exp_old, vv.y);
            acc2 = fmaf(acc2, exp_old, vv.z);
            acc3 = fmaf(acc3, exp_old, vv.w);
            m = dot;
        } else {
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
        float mg = fmaxf(sm_m[0], sm_m[1]);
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
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
        if (lane == 0) { dst[KILN_HEAD_DIM] = mg; dst[KILN_HEAD_DIM + 1] = lg; }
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
    __shared__ float sm_acc[kSplitKWarps][KILN_HEAD_DIM];

    const int sp = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pr = pos[0];
    const float scale = rsqrtf((float)KILN_HEAD_DIM);
    const float4 qv = *reinterpret_cast<const float4*>(q + (size_t)h * KILN_HEAD_DIM + lane * 4);
    const float* r_ptr = r + (size_t)h * KILN_REL_LEN;
    float rv = (lane < KILN_REL_LEN) ? r_ptr[lane] : 0.0f;

    const int global_w = sp * kSplitKWarps + warp;
    const int total_w = kSplitKBlocks * kSplitKWarps;

    float m = (global_w == 0) ? sink[h] : -INFINITY;
    float l = (global_w == 0) ? 1.0f : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const size_t page_stride = (size_t)kFullVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t visit_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
    const size_t res_page_stride = (size_t)kResVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;
    const size_t res_slot_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;
    const size_t res_kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * kResVecBytes;

    // Each global warp handles token offset global_w (0..15) inside EVERY 16-token page!!
    // ZERO inner token loop overhead — 1 exact token per page per warp!
    const int num_pages = (pr / KILN_PAGE_TOKENS) + 1;
    for (int pg = 0; pg < num_pages; ++pg) {
        const int pk = pg * KILN_PAGE_TOKENS + global_w;
        if (pk > pr) break;
        const uint32_t phys = page_ids[pg];
        const uint8_t enc = page_encodings ? page_encodings[pg] : (uint8_t)KILN_KV_FP8_EXACT;
        const uint8_t* page_base = fp8_page_pool + (size_t)phys * page_stride;

        const bool use_res2 = (enc == KILN_KV_LOOP_RESIDUAL_INT2)
            && (res_slot_idx >= 0) && (anchor_visit_idx >= 0)
            && (res2_page_pool != nullptr) && (res2_page_ids != nullptr)
            && (res2_page_ids[pg] != 0xFFFFFFFFu);
        const bool use_shared = (enc == KILN_KV_LOOP_ANCHOR_SHARED) && (anchor_visit_idx >= 0);

        const int read_visit = (use_res2 || use_shared) ? anchor_visit_idx : full_visit_idx;
        const uint8_t* k_visit_base = page_base + (size_t)read_visit * visit_stride;
        const uint8_t* v_visit_base = k_visit_base + kv_stride;
        const size_t vec_off = ((size_t)global_w * KILN_KV_HEADS + g) * KILN_HEAD_DIM;
        const uint8_t* k_ptr = k_visit_base + vec_off;
        const uint8_t* v_ptr = v_visit_base + vec_off;

        float4 kf, vf;
        if (use_res2) {
            const uint8_t* rb = res2_page_pool
                + (size_t)res2_page_ids[pg] * res_page_stride
                + (size_t)res_slot_idx * res_slot_stride;
            const size_t roff = ((size_t)global_w * KILN_KV_HEADS + g) * kResVecBytes;
            float kv_arr[4], vv_arr[4];
            load_res2_vec4(k_ptr, rb + roff, lane, kv_arr);
            load_res2_vec4(v_ptr, rb + res_kv_stride + roff, lane, vv_arr);
            kf = make_float4(kv_arr[0], kv_arr[1], kv_arr[2], kv_arr[3]);
            vf = make_float4(vv_arr[0], vv_arr[1], vv_arr[2], vv_arr[3]);
        } else {
            kf = load_fp8x4_f32(k_ptr + lane * 4);
            vf = load_fp8x4_f32(v_ptr + lane * 4);
        }

        float dot = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
        dot = warp_sum(dot) * scale;
        const int dist = pr - pk;
        if (dist < KILN_REL_EXTENT) {
            float rb = (lane < KILN_REL_LEN) ? rv * __ldg(&rel_table[(size_t)dist * KILN_REL_LEN + lane]) : 0.0f;
            dot += __shfl_sync(0xffffffffu, warp16_sum(rb), 0);
        }

        if (dot > m) {
            const float exp_old = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            l = l * exp_old + 1.0f;
            acc0 = fmaf(acc0, exp_old, vf.x);
            acc1 = fmaf(acc1, exp_old, vf.y);
            acc2 = fmaf(acc2, exp_old, vf.z);
            acc3 = fmaf(acc3, exp_old, vf.w);
            m = dot;
        } else {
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
        float mg = fmaxf(sm_m[0], sm_m[1]);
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
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(o0, o1, o2, o3);
        if (lane == 0) { dst[KILN_HEAD_DIM] = mg; dst[KILN_HEAD_DIM + 1] = lg; }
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

    float ms[kSplitKBlocks], ls[kSplitKBlocks];
    float mg = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < kSplitKBlocks; ++sp) {
        const float* p = base + sp * kSplitKStride;
        ms[sp] = p[KILN_HEAD_DIM];
        ls[sp] = p[KILN_HEAD_DIM + 1];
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
    const float inv_l = 1.0f / lg;
    const float4 gv = *reinterpret_cast<const float4*>(gate + (size_t)h * KILN_HEAD_DIM + lane * 4);
    store_attn_head_out(
        0, h, lane,
        (o0 * inv_l) * sigmoidf_(gv.x),
        (o1 * inv_l) * sigmoidf_(gv.y),
        (o2 * inv_l) * sigmoidf_(gv.z),
        (o3 * inv_l) * sigmoidf_(gv.w),
        out, out_q8_1
    );
}

} // namespace

extern "C" {

int32_t kiln_swa_attn_f32(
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
    if (rows == 1 && splitk_scratch != nullptr) {
        dim3 g1(kSplitKBlocks, KILN_Q_HEADS);
        swa_attn_splitk_part_kernel<<<g1, 64, 0, (cudaStream_t)stream>>>(
            q, r, sink, rel_table, k_ring_fp8, v_ring_fp8, pos, swa_cap, window, splitk_scratch);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int32_t)err;
        attn_splitk_merge_kernel<<<KILN_Q_HEADS, 32, 0, (cudaStream_t)stream>>>(
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid(rows, KILN_Q_HEADS);
    swa_attn_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, k_ring_fp8, v_ring_fp8, nullptr, nullptr, nullptr,
        pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_swa_attn_batch_f32(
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
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_Q_HEADS);
    swa_attn_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, nullptr, nullptr, k_ring_tbl, v_ring_tbl, batch_slots,
        pos, swa_cap, window, out, (SmemQ8_1*)out_q8_1);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_paged_full_attn_f32(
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
        dim3 g1(kSplitKBlocks, KILN_Q_HEADS);
        paged_full_attn_splitk_part_kernel<<<g1, 64, 0, (cudaStream_t)stream>>>(
            q, r, sink, rel_table, fp8_page_pool, res2_page_pool,
            page_ids, res2_page_ids, page_encodings, pos,
            full_visit_idx, anchor_visit_idx, res_slot_idx, splitk_scratch);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int32_t)err;
        attn_splitk_merge_kernel<<<KILN_Q_HEADS, 32, 0, (cudaStream_t)stream>>>(
            splitk_scratch, gate, out, (SmemQ8_1*)out_q8_1);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid(rows, KILN_Q_HEADS);
    paged_full_attn_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
        page_ids, res2_page_ids, page_encodings, 0, pos,
        full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_paged_full_attn_batch_f32(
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
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_Q_HEADS);
    paged_full_attn_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
        batch_page_ids, batch_res2_page_ids, batch_page_encodings, batch_page_stride, pos,
        full_visit_idx, anchor_visit_idx, res_slot_idx, out, (SmemQ8_1*)out_q8_1);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_residual_compact_page(
    const uint8_t* fp8_page_pool,
    uint32_t src_fp8_page_id,
    uint8_t* res2_page_pool,
    uint32_t dst_res2_page_id,
    void* stream
) {
    int32_t total_vecs = kResVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS;
    residual_compact_page_kernel<<<total_vecs, 32, 0, (cudaStream_t)stream>>>(
        fp8_page_pool, src_fp8_page_id, res2_page_pool, dst_res2_page_id);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
