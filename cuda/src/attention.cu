#include "kiln_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kFullVisits = 8;
constexpr int kResVisits = 4;
constexpr int kResVecBytes = 36; // half alpha (2) + half scale (2) + 32B packed 2-bit codes (128 values)
constexpr int kAttnWarps = 4;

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

// 4-Warp Split-K FlashDecoding SWA Ring Attention + fused sigmoid(gate)
// One block per (row, q_head h=0..23), 128 threads (4 warps split KV tokens in parallel).
__global__ void __launch_bounds__(128) swa_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const float* __restrict__ rel_table,
    const uint8_t* __restrict__ k_ring_fp8,
    const uint8_t* __restrict__ v_ring_fp8,
    const int32_t* __restrict__ pos,
    int32_t swa_cap,
    int32_t window,
    float* __restrict__ out
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][KILN_HEAD_DIM];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pr = pos[row];
    const int lo = max(0, pr - window + 1);
    const float scale = rsqrtf((float)KILN_HEAD_DIM);

    const float* q_ptr = q + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
    const float* r_ptr = r + ((size_t)row * KILN_Q_HEADS + h) * KILN_REL_LEN;
    float qv[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = q_ptr[lane * 4 + u];
    float rv = (lane < KILN_REL_LEN) ? r_ptr[lane] : 0.0f;

    // Warp 0 seeds the per-query sink logit; warps 1..3 start empty (-INF, 0)
    float m = (warp == 0) ? sink[(size_t)row * KILN_Q_HEADS + h] : -INFINITY;
    float l = (warp == 0) ? 1.0f : 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int pk = lo + warp; pk <= pr; pk += kAttnWarps) {
        const int cell = pk % swa_cap;
        const uint8_t* k_ptr = k_ring_fp8 + ((size_t)cell * KILN_KV_HEADS + g) * KILN_HEAD_DIM;
        const uint8_t* v_ptr = v_ring_fp8 + ((size_t)cell * KILN_KV_HEADS + g) * KILN_HEAD_DIM;

        float dot = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) dot = fmaf(qv[u], fp8_e4m3_to_f32(k_ptr[lane * 4 + u]), dot);
        dot = warp_sum(dot) * scale;

        const int dist = pr - pk;
        if (dist < KILN_REL_EXTENT) {
            float rb = (lane < KILN_REL_LEN) ? rv * rel_table[(size_t)lane * KILN_REL_EXTENT + dist] : 0.0f;
            dot += warp_sum(rb);
        }

        const float m_new = fmaxf(m, dot);
        const float exp_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float exp_cur = expf(dot - m_new);
        l = l * exp_old + exp_cur;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc[u] = fmaf(exp_cur, fp8_e4m3_to_f32(v_ptr[lane * 4 + u]), acc[u] * exp_old);
        }
        m = m_new;
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) sm_acc[warp][lane * 4 + u] = acc[u];
    __syncthreads();

    // Warp 0 merges all 4 warps' online softmax partitions and applies fused sigmoid(gate)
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
        const float* gate_ptr = gate + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
        float* out_ptr = out + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            out_ptr[lane * 4 + u] = (out_v[u] * inv_l) * sigmoidf_(gate_ptr[lane * 4 + u]);
        }
    }
}

// 4-Warp Split-K FlashDecoding Paged Full Attention supporting mixed Fp8Exact + LoopResidualInt2 + LoopAnchorShared!
__global__ void __launch_bounds__(128) paged_full_attn_f32_kernel(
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
    const int32_t* __restrict__ pos,
    int32_t full_visit_idx,
    int32_t anchor_visit_idx,
    int32_t res_slot_idx,
    float* __restrict__ out
) {
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_acc[kAttnWarps][KILN_HEAD_DIM];

    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int g = h / 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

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
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    kv[u] = fp8_e4m3_to_f32(k_ptr[lane * 4 + u]);
                    vv[u] = fp8_e4m3_to_f32(v_ptr[lane * 4 + u]);
                }
            }

            float dot = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) dot = fmaf(qv[u], kv[u], dot);
            dot = warp_sum(dot) * scale;

            const int dist = pr - pk;
            if (dist < KILN_REL_EXTENT) {
                float rb = (lane < KILN_REL_LEN) ? rv * rel_table[(size_t)lane * KILN_REL_EXTENT + dist] : 0.0f;
                dot += warp_sum(rb);
            }

            const float m_new = fmaxf(m, dot);
            const float exp_old = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float exp_cur = expf(dot - m_new);
            l = l * exp_old + exp_cur;
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[u] = fmaf(exp_cur, vv[u], acc[u] * exp_old);
            m = m_new;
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
        const float* gate_ptr = gate + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
        float* out_ptr = out + ((size_t)row * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            out_ptr[lane * 4 + u] = (out_v[u] * inv_l) * sigmoidf_(gate_ptr[lane * 4 + u]);
        }
    }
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
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_Q_HEADS);
    swa_attn_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, k_ring_fp8, v_ring_fp8, pos, swa_cap, window, out);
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
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_Q_HEADS);
    paged_full_attn_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q, r, sink, gate, rel_table, fp8_page_pool, res2_page_pool,
        page_ids, res2_page_ids, page_encodings, pos,
        full_visit_idx, anchor_visit_idx, res_slot_idx, out);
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
