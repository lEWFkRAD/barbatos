// barbatos/cuda/src/qwen4_qsa.cu
// Qwen4-35B-A3B Qwen Sparse Attention (QSA) kernels:
//   - 16 Q-heads, 2 KV-heads (GQA 8:1), head_dim = 256, n_rot = 64 (NEOX partial RoPE), theta = 1e7
//   - Per-head contiguous [q (256) | gate (256)] from q_proj, sigmoid output gate
//   - Sparse Indexer: 4 Q-heads, 1 KV-head, d=128, compress_ratio=4, budget=2048
//     Pools 4 RAW keys by mean -> RMSNorm (+1 folded) -> NEOX RoPE at block's first cell b*4

#include "barbatos_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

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
        const float pos = (float)(pos_base + r);
        const float inv_freq = powf(rope_theta, -(float)(2 * i) / (float)n_rot);
        const float ang = pos * inv_freq;
        float sv, cv;
        __sincosf(ang, &sv, &cv);
        const float x0 = s_q[i];
        const float x1 = s_q[i + half];
        out_v = (d < half) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    q_out[dst_base + d] = out_v;
}

// Prepare K & V and commit to contiguous FP8 KV buffer `k_cache/v_cache[max_ctx, n_head_kv, head_dim]`.
// Grid: (rows * n_head_kv), Block: 256
__global__ void __launch_bounds__(256) qwen4_qsa_kv_commit_kernel(
    const float* __restrict__ k_proj,  // [rows, n_head_kv * head_dim]
    const float* __restrict__ v_proj,  // [rows, n_head_kv * head_dim]
    const float* __restrict__ k_norm,  // [head_dim] (+1 folded)
    uint8_t* __restrict__ k_cache,     // [max_ctx, n_head_kv * head_dim] FP8 E4M3
    uint8_t* __restrict__ v_cache,     // [max_ctx, n_head_kv * head_dim] FP8 E4M3
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t max_ctx,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int rh = blockIdx.x;
    const int r = rh / n_head_kv;
    const int hk = rh % n_head_kv;
    const int d = threadIdx.x;  // 0..255
    const int pos = pos_base + r;
    if (pos >= max_ctx) return;

    const size_t src_base = ((size_t)r * n_head_kv + hk) * head_dim;
    const size_t dst_base = ((size_t)pos * n_head_kv + hk) * head_dim;

    const float kv = k_proj[src_base + d];
    v_cache[dst_base + d] = f32_to_fp8_e4m3(v_proj[src_base + d]);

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
        const float inv_freq = powf(rope_theta, -(float)(2 * i) / (float)n_rot);
        const float ang = (float)pos * inv_freq;
        float sv, cv;
        __sincosf(ang, &sv, &cv);
        const float x0 = s_k[i];
        const float x1 = s_k[i + half];
        out_v = (d < half) ? (x0 * cv - x1 * sv) : (x1 * cv + x0 * sv);
    }
    k_cache[dst_base + d] = f32_to_fp8_e4m3(out_v);
}

// QSA Indexer key compression + query prep:
// Stores raw indexer keys `idx_k_raw[max_ctx, 128]`, and for every completed 4-token block `b`
// computes mean(raw_k[4b..4b+3]) -> RMSNorm(idx_k_norm) -> NEOX RoPE at position `4*b` -> `idx_k_blocks[b, 128]`.
__global__ void __launch_bounds__(128) qwen4_qsa_indexer_prep_kernel(
    const float* __restrict__ idx_q_in,     // [rows, 4 * 128]
    const float* __restrict__ idx_k_in,     // [rows, 128]
    const float* __restrict__ idx_q_norm,   // [128] (+1 folded)
    const float* __restrict__ idx_k_norm,   // [128] (+1 folded)
    float* __restrict__ idx_q_out,          // [rows, 4 * 128]
    float* __restrict__ idx_k_raw_cache,    // [max_ctx, 128]
    uint8_t* __restrict__ idx_k_blk_cache,  // [max_ctx/4, 128] FP8 E4M3
    int32_t pos_start,
    const int32_t* __restrict__ pos_dev,
    int32_t rows,
    int32_t max_ctx,
    int32_t n_rot,
    float rope_theta,
    float eps
) {
    const int32_t pos_base = (pos_dev != nullptr) ? *pos_dev : pos_start;
    const int d = threadIdx.x;  // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    __shared__ float s_v[128];
    __shared__ float s_red[4];
    const int half = n_rot >> 1;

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
            const float ang = (float)(pos_base + r) * powf(rope_theta, -(float)(2 * i) / (float)n_rot);
            float sv, cv;
            __sincosf(ang, &sv, &cv);
            out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                               : (s_v[i + half] * cv + s_v[i] * sv);
        }
        idx_q_out[base + d] = out_v;
        return;
    }

    // Last block: append raw keys and compress any newly completed 4-token blocks
    for (int r = 0; r < rows; ++r) {
        const int pos = pos_base + r;
        if (pos < max_ctx) {
            idx_k_raw_cache[(size_t)pos * 128 + d] = idx_k_in[(size_t)r * 128 + d];
        }
        __syncthreads();
        if ((pos & 3) == 3 && pos < max_ctx) {
            const int b = pos >> 2;
            const int p0 = b << 2;
            const float mean_k = 0.25f * (
                idx_k_raw_cache[(size_t)(p0 + 0) * 128 + d] +
                idx_k_raw_cache[(size_t)(p0 + 1) * 128 + d] +
                idx_k_raw_cache[(size_t)(p0 + 2) * 128 + d] +
                idx_k_raw_cache[(size_t)(p0 + 3) * 128 + d]);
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
                const float ang = (float)p0 * powf(rope_theta, -(float)(2 * i) / (float)n_rot);
                float sv, cv;
                __sincosf(ang, &sv, &cv);
                out_v = (d < half) ? (s_v[i] * cv - s_v[i + half] * sv)
                                   : (s_v[i + half] * cv + s_v[i] * sv);
            }
            idx_k_blk_cache[(size_t)b * 128 + d] = f32_to_fp8_e4m3(out_v);
            __syncthreads();
        }
    }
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
        if (d == 0) {
            int acc = 0;
            int cut_bin = 0;
            for (int bin = 63; bin >= 0; --bin) {
                acc += s_hist[bin];
                if (acc >= keep_blocks) {
                    cut_bin = bin;
                    break;
                }
            }
            s_red[0] = (inv_span > 0.0f) ? (b_min + ((float)cut_bin / inv_span)) : b_min;
        }
        __syncthreads();
        const float thresh = s_red[0];

        int kept = 0;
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
            if (sc_block >= thresh) {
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
        __shared__ int s_sel_cnt;
        __shared__ float s_bmin;
        __shared__ float s_inv_span;
        __shared__ float s_thresh;

        if (tid < 128) {
            for (int ih = 0; ih < 4; ++ih) {
                s_idx_q[ih][tid] = idx_q[((size_t)r * 4 + ih) * 128 + tid];
            }
        }
        if (tid < 64) s_hist[tid] = 0;
        if (tid == 0) s_sel_cnt = 0;
        __syncthreads();

        auto score_block = [&](int b) -> float {
            const uint8_t* bk = idx_k_blk + (size_t)b * 128;
            const float k0 = fp8_e4m3_to_f32(bk[lane]);
            const float k1 = fp8_e4m3_to_f32(bk[lane + 32]);
            const float k2 = fp8_e4m3_to_f32(bk[lane + 64]);
            const float k3 = fp8_e4m3_to_f32(bk[lane + 96]);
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

        // Pass A: min/max block score (8 warps parallel, zero barriers inside loop!)
        float wmin = INFINITY;
        float wmax = -INFINITY;
        for (int b = warp; b < n_blocks; b += 8) {
            const float sc = score_block(b);
            if (lane == 0) {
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

        // Pass B: 64-bin quantile histogram (8 warps parallel, zero barriers inside loop!)
        for (int b = warp; b < n_blocks; b += 8) {
            const float sc = score_block(b);
            if (lane == 0) {
                int bin = (int)((sc - b_min) * inv_span);
                bin = max(0, min(63, bin));
                atomicAdd(&s_hist[bin], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int cut_bin = 0;
            for (int bin = 63; bin >= 0; --bin) {
                acc += s_hist[bin];
                if (acc >= keep_blocks) {
                    cut_bin = bin;
                    break;
                }
            }
            s_thresh = (inv_span > 0.0f) ? (b_min + ((float)cut_bin / inv_span)) : b_min;
        }
        __syncthreads();
        const float thresh = s_thresh;

        // Pass C: collect up to keep_blocks winning block indices into SMEM (8 warps parallel!)
        for (int b = warp; b < n_blocks; b += 8) {
            const float sc = score_block(b);
            if (lane == 0 && sc >= thresh) {
                const int idx = atomicAdd(&s_sel_cnt, 1);
                if (idx < keep_blocks) {
                    s_sel[idx] = b;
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

}  // namespace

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
    qwen4_qsa_q_prep_kernel<<<(unsigned)(rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q_proj, q_norm, q_out, gate_out, pos_start, nullptr, n_head, head_dim, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    qwen4_qsa_q_prep_kernel<<<(unsigned)(rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q_proj, q_norm, q_out, gate_out, 0, pos_dev, n_head, head_dim, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    qwen4_qsa_kv_commit_kernel<<<(unsigned)(rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
        k_proj, v_proj, k_norm, k_cache, v_cache, pos_start, nullptr, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    qwen4_qsa_kv_commit_kernel<<<(unsigned)(rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
        k_proj, v_proj, k_norm, k_cache, v_cache, 0, pos_dev, max_ctx, n_head_kv, head_dim, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    qwen4_qsa_indexer_prep_kernel<<<(unsigned)(rows * 4 + 1), 128, 0, (cudaStream_t)stream>>>(
        idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        pos_start, nullptr, rows, max_ctx, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    qwen4_qsa_indexer_prep_kernel<<<(unsigned)(rows * 4 + 1), 128, 0, (cudaStream_t)stream>>>(
        idx_q_in, idx_k_in, idx_q_norm, idx_k_norm, idx_q_out, idx_k_raw_cache, idx_k_blk_cache,
        0, pos_dev, rows, max_ctx, n_rot, rope_theta, eps);
    return (int32_t)cudaGetLastError();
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
    if (head_dim == 256 && n_head_kv > 0 && n_head == n_head_kv * 8) {
        qwen4_qsa_attn_gate_gqa8_kernel<<<(unsigned)(rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
            pos_start, nullptr, n_head, n_head_kv, budget);
        return (int32_t)cudaGetLastError();
    }
    qwen4_qsa_attn_gate_kernel<<<(unsigned)(rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        pos_start, nullptr, n_head, n_head_kv, head_dim, budget);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_qsa_attn_gate_dpos_f32(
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
    if (head_dim == 256 && n_head_kv > 0 && n_head == n_head_kv * 8) {
        qwen4_qsa_attn_gate_gqa8_kernel<<<(unsigned)(rows * n_head_kv), 256, 0, (cudaStream_t)stream>>>(
            q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
            0, pos_dev, n_head, n_head_kv, budget);
        return (int32_t)cudaGetLastError();
    }
    qwen4_qsa_attn_gate_kernel<<<(unsigned)(rows * n_head), 256, 0, (cudaStream_t)stream>>>(
        q, gate, k_cache, v_cache, idx_q, idx_k_blk, out,
        0, pos_dev, n_head, n_head_kv, head_dim, budget);
    return (int32_t)cudaGetLastError();
}

}  // extern "C"
