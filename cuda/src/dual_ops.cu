// barbatos/cuda/src/dual_ops.cu
// Barbatos Twin-Reactor primitives:
//   - barbatos_embed_bf16_f32:            plain BF16 token embedding gather (no RMSNorm, for Qwen4)
//   - barbatos_shared_expert_gate_add_f32: out[r, c] += sigmoid(gate[r]) * shexp[r, c]
//   - barbatos_topk_logits_f32:           <2 us GPU Top-K (K <= 64) + exact probs + Shannon entropy + top-2 margin
//   - barbatos_platos_key_inject_f32:     Level 3 diversity-preserving zero-init orthogonal bridge injection

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int32_t kTopkMaxRows = 32;
constexpr int32_t kTopkSplits = 64;
constexpr int32_t kTopkMinVocab = 8192;

__device__ float g_tk_max[kTopkMaxRows * kTopkSplits];
__device__ float g_tk_sum[kTopkMaxRows * kTopkSplits];
__device__ float g_tk_wsum[kTopkMaxRows * kTopkSplits];
__device__ float g_tk_row_max[kTopkMaxRows];
__device__ float g_tk_cand_v[kTopkMaxRows][512];
__device__ int32_t g_tk_cand_i[kTopkMaxRows][512];
__device__ int32_t g_tk_cand_cnt[kTopkMaxRows];
__device__ int32_t g_tk_hist[kTopkMaxRows][64];

__device__ __forceinline__ float warp_max_d(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum_d(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__global__ void embed_bf16_f32_kernel(
    const uint16_t* __restrict__ embed_bf16,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_f32,
    int32_t rows,
    int32_t n_embd
) {
    barbatos_pdl_wait();
    if ((n_embd & 3) == 0 && ((((uintptr_t)embed_bf16 | (uintptr_t)out_f32) & 7u) == 0u)) {
        const int32_t n_embd4 = n_embd >> 2;
        const int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        const int64_t total4 = (int64_t)rows * n_embd4;
        if (idx4 < total4) {
            const int32_t r = (int32_t)(idx4 / n_embd4);
            const int32_t c4 = (int32_t)(idx4 % n_embd4);
            const int32_t tid = token_ids[r];
            float4* out4 = reinterpret_cast<float4*>(out_f32);
            if (tid < 0) {
                out4[idx4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                const uint2 raw = reinterpret_cast<const uint2*>(embed_bf16 + (size_t)tid * n_embd)[c4];
                out4[idx4] = make_float4(
                    __uint_as_float((raw.x & 0xFFFFu) << 16),
                    __uint_as_float(raw.x & 0xFFFF0000u),
                    __uint_as_float((raw.y & 0xFFFFu) << 16),
                    __uint_as_float(raw.y & 0xFFFF0000u));
            }
        }
        barbatos_pdl_launch_dependents();
        return;
    }
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * n_embd;
    if (idx < total) {
        const int32_t r = (int32_t)(idx / n_embd);
        const int32_t c = (int32_t)(idx % n_embd);
        const int32_t tid = token_ids[r];
        if (tid < 0) {
            out_f32[idx] = 0.0f;
        } else {
            const uint32_t bits = (uint32_t)embed_bf16[(size_t)tid * n_embd + c] << 16;
            out_f32[idx] = __uint_as_float(bits);
        }
    }
    barbatos_pdl_launch_dependents();
}

__global__ void shared_expert_gate_add_kernel(
    float* __restrict__ out_inout,
    const float* __restrict__ shexp_out,
    const float* __restrict__ gate_scalar,
    int32_t rows,
    int32_t dim
) {
    __shared__ float s_g;
    const int32_t r = (int32_t)blockIdx.x;
    if (r >= rows) return;
    barbatos_pdl_wait();
    if (threadIdx.x == 0) {
        s_g = 1.0f / (1.0f + expf(-gate_scalar[r]));
    }
    __syncthreads();
    const float g = s_g;
    if ((dim & 3) == 0 && ((((uintptr_t)out_inout | (uintptr_t)shexp_out) & 15u) == 0u)) {
        const int32_t c4 = (int32_t)blockIdx.y * blockDim.x + threadIdx.x;
        const int32_t dim4 = dim >> 2;
        if (c4 < dim4) {
            const size_t idx4 = (size_t)r * dim4 + c4;
            float4 o = reinterpret_cast<float4*>(out_inout)[idx4];
            const float4 s = reinterpret_cast<const float4*>(shexp_out)[idx4];
            o.x = fmaf(g, s.x, o.x);
            o.y = fmaf(g, s.y, o.y);
            o.z = fmaf(g, s.z, o.z);
            o.w = fmaf(g, s.w, o.w);
            reinterpret_cast<float4*>(out_inout)[idx4] = o;
        }
    } else {
        const int32_t c = (int32_t)blockIdx.y * blockDim.x + threadIdx.x;
        if (c < dim) {
            const size_t idx = (size_t)r * dim + c;
            out_inout[idx] = fmaf(g, shexp_out[idx], out_inout[idx]);
        }
    }
    barbatos_pdl_launch_dependents();
}

// Multi-CTA split-vocab Pass 1: find global row max & initialize candidate collector.
__global__ void __launch_bounds__(256) topk_logits_max_part_kernel(
    const float* __restrict__ logits,
    int32_t vocab
) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    barbatos_pdl_wait();
    if (split == 0) {
        if (tid == 0) g_tk_cand_cnt[r] = 0;
        if (tid < 64) g_tk_hist[r][tid] = 0;
    }
    const float* row = logits + (size_t)r * vocab;
    const int chunk = (vocab + kTopkSplits - 1) / kTopkSplits;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    float lmax = -INFINITY;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int a_start = (start + 3) & ~3;
        const int a_end = end & ~3;
        for (int j = start + tid; j < min(a_start, end); j += 256) lmax = fmaxf(lmax, row[j]);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = (a_start >> 2) + tid; i4 < (a_end >> 2); i4 += 256) {
            const float4 v4 = row4[i4];
            lmax = fmaxf(lmax, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
        }
        for (int j = max(a_end, start) + tid; j < end; j += 256) lmax = fmaxf(lmax, row[j]);
    } else {
        for (int j = start + tid; j < end; j += 256) lmax = fmaxf(lmax, row[j]);
    }
    lmax = warp_max_d(lmax);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_max_d(m);
        if (lane == 0) g_tk_max[r * kTopkSplits + split] = m;
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(64) topk_logits_max_merge_kernel() {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    float m = (tid < kTopkSplits) ? g_tk_max[r * kTopkSplits + tid] : -INFINITY;
    m = warp_max_d(m);
    __shared__ float sm[2];
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) g_tk_row_max[r] = fmaxf(sm[0], sm[1]);
    barbatos_pdl_launch_dependents();
}

// Multi-CTA split-vocab Pass 2: compute exact full-vocab Z + weighted-sum (for Shannon entropy)
// AND collect top candidates within (gmax - 16.0) into global candidate buffer in 1 pass!
__global__ void __launch_bounds__(256) topk_logits_z_cand_part_kernel(
    const float* __restrict__ logits,
    int32_t vocab
) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    barbatos_pdl_wait();

    const float gmax = g_tk_row_max[r];
    const bool valid_max = isfinite(gmax);
    const float cand_thresh = gmax - 9.5f;
    const float hist_thresh = gmax - 16.0f;
    const float* row = logits + (size_t)r * vocab;
    const int chunk = (vocab + kTopkSplits - 1) / kTopkSplits;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    __shared__ int32_t s_hist[64];
    __shared__ int32_t s_cta_cnt;
    __shared__ float s_cta_v[64];
    __shared__ int32_t s_cta_i[64];
    if (tid < 64) s_hist[tid] = 0;
    if (tid == 0) s_cta_cnt = 0;
    __syncthreads();

    float lsum = 0.0f;
    float lwsum = 0.0f;
    auto proc = [&](float v, int32_t j) {
        const float dx = v - gmax;
        const float e = expf(dx);
        lsum += e;
        if (e > 0.0f) lwsum = fmaf(dx, e, lwsum);
        if (v >= hist_thresh) {
            if (v >= cand_thresh && s_cta_cnt < 64) {
                const int32_t slot = atomicAdd(&s_cta_cnt, 1);
                if (slot < 64) {
                    s_cta_v[slot] = v;
                    s_cta_i[slot] = j;
                }
            }
            const int bin = min(63, max(0, (int)((gmax - v) * 4.0f)));
            atomicAdd(&s_hist[bin], 1);
        }
    };
    if (valid_max) {
        if ((((uintptr_t)row) & 15u) == 0u) {
            const int a_start = (start + 3) & ~3;
            const int a_end = end & ~3;
            for (int j = start + tid; j < min(a_start, end); j += 256) proc(row[j], j);
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = (a_start >> 2) + tid; i4 < (a_end >> 2); i4 += 256) {
                const float4 v4 = row4[i4];
                const int base = i4 << 2;
                proc(v4.x, base);
                proc(v4.y, base + 1);
                proc(v4.z, base + 2);
                proc(v4.w, base + 3);
            }
            for (int j = max(a_end, start) + tid; j < end; j += 256) proc(row[j], j);
        } else {
            for (int j = start + tid; j < end; j += 256) proc(row[j], j);
        }
    }
    lsum = warp_sum_d(lsum);
    lwsum = warp_sum_d(lwsum);
    __shared__ float s1[8], s2[8];
    if (lane == 0) { s1[warp] = lsum; s2[warp] = lwsum; }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? s1[lane] : 0.0f;
        float tw = (lane < 8) ? s2[lane] : 0.0f;
        ts = warp_sum_d(ts);
        tw = warp_sum_d(tw);
        if (lane == 0) {
            g_tk_sum[r * kTopkSplits + split] = ts;
            g_tk_wsum[r * kTopkSplits + split] = tw;
        }
    }
    if (tid < 64 && s_hist[tid] > 0) {
        atomicAdd(&g_tk_hist[r][tid], s_hist[tid]);
    }
    __shared__ int32_t s_gbase;
    const int32_t n_local = min(s_cta_cnt, 64);
    if (tid == 0) {
        s_gbase = (s_cta_cnt > 0) ? atomicAdd(&g_tk_cand_cnt[r], s_cta_cnt) : 512;
    }
    __syncthreads();
    if (tid < n_local) {
        const int32_t dst = s_gbase + tid;
        if (dst < 512) {
            g_tk_cand_v[r][dst] = s_cta_v[tid];
            g_tk_cand_i[r][dst] = s_cta_i[tid];
        }
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) topk_logits_merge_select_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    float* __restrict__ out_entropy,
    float* __restrict__ out_margin,
    int32_t vocab,
    int32_t k
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    barbatos_pdl_wait();

    const float gmax = g_tk_row_max[r];
    const bool valid_max = isfinite(gmax);

    float s_part = (tid < kTopkSplits) ? g_tk_sum[r * kTopkSplits + tid] : 0.0f;
    float w_part = (tid < kTopkSplits) ? g_tk_wsum[r * kTopkSplits + tid] : 0.0f;
    s_part = warp_sum_d(s_part);
    w_part = warp_sum_d(w_part);
    __shared__ float s_red[8], s_red2[8];
    if (lane == 0) { s_red[warp] = s_part; s_red2[warp] = w_part; }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? s_red[lane] : 0.0f;
        float tw = (lane < 8) ? s_red2[lane] : 0.0f;
        ts = warp_sum_d(ts);
        tw = warp_sum_d(tw);
        if (lane == 0) { s_red[0] = ts; s_red2[0] = tw; }
    }
    __syncthreads();

    const float z_sum = valid_max ? fmaxf(s_red[0], 1e-30f) : 1.0f;
    const float inv_z = valid_max ? (1.0f / z_sum) : 0.0f;
    const float exact_entropy = valid_max ? fmaxf(0.0f, logf(z_sum) - s_red2[0] * inv_z) : 0.0f;

    __shared__ float s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ int32_t s_cnt;
    __shared__ float s_th2;
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ int32_t s_top_ids[64];
    __shared__ float s_top_vals[64];

    int32_t n_cand = g_tk_cand_cnt[r];
    const float* row = logits + (size_t)r * vocab;

    if (valid_max && n_cand >= k && n_cand <= 512) {
        for (int idx = tid; idx < n_cand; idx += 256) {
            s_cv[idx] = g_tk_cand_v[r][idx];
            s_ci[idx] = g_tk_cand_i[r][idx];
        }
        __syncthreads();
    } else if (valid_max && n_cand > 512) {
        // Two-tier histogram-tightened rescan:
        //  1) Collect ALL elements strictly above `cut_bin` (guaranteed < k <= 64, can never overflow 512!)
        //  2) Fill remaining slots up to 512 from the boundary bin `[th2, strict_th]`.
        __shared__ float s_strict_th;
        if (tid == 0) {
            int acc = 0, cut_bin = 63;
            for (int b = 0; b < 64; ++b) {
                acc += g_tk_hist[r][b];
                if (acc >= k) { cut_bin = b; break; }
            }
            s_strict_th = gmax - (float)cut_bin * 0.25f;
            s_th2 = gmax - (float)(cut_bin + 1) * 0.25f;
            s_cnt = 0;
        }
        __syncthreads();
        const float strict_th = s_strict_th;
        const float th2 = s_th2;
        for (int j = tid; j < vocab; j += 256) {
            const float v = row[j];
            if (v > strict_th) {
                const int32_t slot = atomicAdd(&s_cnt, 1);
                if (slot < 512) { s_cv[slot] = v; s_ci[slot] = j; }
            }
        }
        __syncthreads();
        if (s_cnt < 512) {
            for (int j = tid; j < vocab; j += 256) {
                if (s_cnt >= 512) break;
                const float v = row[j];
                if (v <= strict_th && v >= th2) {
                    const int32_t slot = atomicAdd(&s_cnt, 1);
                    if (slot < 512) { s_cv[slot] = v; s_ci[slot] = j; }
                }
            }
            __syncthreads();
        }
        n_cand = min(s_cnt, 512);
    } else {
        n_cand = 0;
    }

    if (n_cand >= k) {
        for (int step = 0; step < k; ++step) {
            float lv = -INFINITY;
            int32_t li = -1;
            for (int idx = tid; idx < n_cand; idx += 256) {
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
            if (lane == 0) { sm_v[warp] = lv; sm_i[warp] = li; }
            __syncthreads();
            if (tid == 0) {
                float fv = sm_v[0];
                int32_t fi = sm_i[0];
                for (int w = 1; w < 8; ++w) {
                    const float wv = sm_v[w];
                    const int32_t wi = sm_i[w];
                    if (wv > fv || (wv == fv && wi >= 0 && (fi < 0 || s_ci[wi] < s_ci[fi]))) {
                        fv = wv;
                        fi = wi;
                    }
                }
                if (fi >= 0) {
                    s_top_vals[step] = fv;
                    s_top_ids[step] = s_ci[fi];
                    s_cv[fi] = -INFINITY;
                } else {
                    s_top_vals[step] = -INFINITY;
                    s_top_ids[step] = 0;
                }
            }
            __syncthreads();
        }
    } else {
        // Rare degenerate fallback (e.g. non-finite or flat logits spread > 16 below max)
        for (int step = 0; step < k; ++step) {
            float best_v = -INFINITY;
            int32_t best_i = 0x7fffffff;
            for (int j = tid; j < vocab; j += 256) {
                const float v = row[j];
                if (v > best_v || (v == best_v && j < best_i)) {
                    bool taken = false;
                    for (int p = 0; p < step; ++p) {
                        if (s_top_ids[p] == j) { taken = true; break; }
                    }
                    if (!taken) { best_v = v; best_i = j; }
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
            __syncthreads();
            if (tid == 0) {
                float fv = sm_v[0];
                int32_t fi = sm_i[0];
                for (int w = 1; w < 8; ++w) {
                    if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                        fv = sm_v[w];
                        fi = sm_i[w];
                    }
                }
                s_top_ids[step] = fi;
                s_top_vals[step] = fv;
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        const int32_t oi = s_top_ids[tid];
        const float ov = s_top_vals[tid];
        const float p = (valid_max && isfinite(ov)) ? (expf(ov - gmax) * inv_z) : 0.0f;
        out_ids[(size_t)r * k + tid] = (oi >= 0 && oi < vocab) ? oi : 0;
        out_probs[(size_t)r * k + tid] = p;
    }
    __syncthreads();
    if (tid == 0) {
        out_entropy[r] = exact_entropy;
        const float p0 = (k >= 1) ? out_probs[(size_t)r * k + 0] : 0.0f;
        const float p1 = (k >= 2) ? out_probs[(size_t)r * k + 1] : 0.0f;
        out_margin[r] = p0 - p1;
    }
    barbatos_pdl_launch_dependents();
}

// Single-CTA (256 threads) exact Top-K (K <= 64) selection + exact full-vocab log-sum-exp softmax probs +
// Shannon entropy H_t + top-2 margin m_t for one row of `logits[rows, vocab]`.
// Grid: (rows), Block: 256
__global__ void __launch_bounds__(256) topk_logits_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,       // [rows, k]
    float* __restrict__ out_probs,       // [rows, k]
    float* __restrict__ out_entropy,     // [rows]
    float* __restrict__ out_margin,      // [rows]
    int32_t vocab,
    int32_t k
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (size_t)r * vocab;

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ float s_red[8];
    __shared__ int32_t s_top_ids[64];
    __shared__ float s_top_vals[64];

    // Pass 1: find global max and full-vocab partition sum exp(x - max) for exact probabilities
    float lmax = -INFINITY;
    for (int j = tid; j < vocab; j += 256) {
        lmax = fmaxf(lmax, row[j]);
    }
    lmax = warp_max_d(lmax);
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_red[lane] : -INFINITY;
        m = warp_max_d(m);
        if (lane == 0) s_red[0] = m;
    }
    __syncthreads();
    const float gmax = s_red[0];
    const bool valid_max = isfinite(gmax);

    float lsum = 0.0f;
    float lwsum = 0.0f;  // sum_j (x_j - gmax) * exp(x_j - gmax) for EXACT full-vocab Shannon entropy!
    if (valid_max) {
        for (int j = tid; j < vocab; j += 256) {
            const float dx = row[j] - gmax;
            const float e = expf(dx);
            lsum += e;
            if (e > 0.0f) lwsum = fmaf(dx, e, lwsum);
        }
    }
    lsum = warp_sum_d(lsum);
    lwsum = warp_sum_d(lwsum);
    __shared__ float s_red2[8];
    if (lane == 0) {
        s_red[warp] = lsum;
        s_red2[warp] = lwsum;
    }
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        float ws = (lane < 8) ? s_red2[lane] : 0.0f;
        s = warp_sum_d(s);
        ws = warp_sum_d(ws);
        if (lane == 0) {
            s_red[0] = s;
            s_red2[0] = ws;
        }
    }
    __syncthreads();
    const float z_sum = valid_max ? fmaxf(s_red[0], 1e-30f) : 1.0f;
    const float inv_z = valid_max ? (1.0f / z_sum) : 0.0f;
    const float exact_entropy = valid_max ? fmaxf(0.0f, logf(z_sum) - s_red2[0] * inv_z) : 0.0f;

    // Pass 2: iterative exact top-K extraction (K <= 64)
    // Maintain per-thread best excluded set by comparing against already-picked IDs.
    for (int step = 0; step < k; ++step) {
        float best_v = -INFINITY;
        int32_t best_i = 0x7fffffff;
        for (int j = tid; j < vocab; j += 256) {
            const float v = row[j];
            if (v > best_v || (v == best_v && j < best_i)) {
                bool taken = false;
                for (int p = 0; p < step; ++p) {
                    if (s_top_ids[p] == j) {
                        taken = true;
                        break;
                    }
                }
                if (!taken) {
                    best_v = v;
                    best_i = j;
                }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = s_val[tid + stride];
                const int32_t oi = s_idx[tid + stride];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_top_ids[step] = s_idx[0];
            s_top_vals[step] = s_val[0];
        }
        __syncthreads();
    }

    if (tid < k) {
        const int32_t oi = s_top_ids[tid];
        const float ov = s_top_vals[tid];
        const float p = (valid_max && isfinite(ov)) ? (expf(ov - gmax) * inv_z) : 0.0f;
        out_ids[(size_t)r * k + tid] = (oi >= 0 && oi < vocab) ? oi : 0;
        out_probs[(size_t)r * k + tid] = p;
    }
    __syncthreads();

    if (tid == 0) {
        out_entropy[r] = exact_entropy;
        const float p0 = (k >= 1) ? out_probs[(size_t)r * k + 0] : 0.0f;
        const float p1 = (k >= 2) ? out_probs[(size_t)r * k + 1] : 0.0f;
        out_margin[r] = p0 - p1;
    }
}

// Level 3 Plato's Key diversity-preserving gated residual injection:
//   g = g_max * sigmoid(gate_logit + bias_g) * (1 - lambda_div * max(0, cos(h, peer))^2)
//   h_inout[r, c] += g * peer_proj[r, c]
// Grid: (rows), Block: 256
__global__ void __launch_bounds__(256) platos_key_inject_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ peer_proj,
    const float* __restrict__ gate_logit,
    int32_t dim,
    float g_max,
    float bias_g,
    float lambda_div
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* h = h_inout + (size_t)r * dim;
    const float* p = peer_proj + (size_t)r * dim;

    float dot = 0.0f, nh = 0.0f, np = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        const float hv = h[c];
        const float pv = p[c];
        dot = fmaf(hv, pv, dot);
        nh = fmaf(hv, hv, nh);
        np = fmaf(pv, pv, np);
    }
    dot = warp_sum_d(dot);
    nh = warp_sum_d(nh);
    np = warp_sum_d(np);
    __shared__ float s_dot[8], s_nh[8], s_np[8], s_g;
    if (lane == 0) {
        s_dot[warp] = dot;
        s_nh[warp] = nh;
        s_np[warp] = np;
    }
    __syncthreads();
    if (warp == 0) {
        float td = (lane < 8) ? s_dot[lane] : 0.0f;
        float th = (lane < 8) ? s_nh[lane] : 0.0f;
        float tp = (lane < 8) ? s_np[lane] : 0.0f;
        td = warp_sum_d(td);
        th = warp_sum_d(th);
        tp = warp_sum_d(tp);
        if (lane == 0) {
            const float cos_sim = (th > 0.0f && tp > 0.0f)
                ? fminf(1.0f, fmaxf(-1.0f, td * rsqrtf(th) * rsqrtf(tp)))
                : 0.0f;
            // Anti-aligned / contradictory peer vectors (cos < 0) must NOT be injected,
            // while orthogonal complementary vectors (cos == 0) retain full injection weight!
            if (cos_sim < -1e-4f) {
                s_g = 0.0f;
            } else {
                const float pos_cos = fmaxf(0.0f, cos_sim);
                const float div_damp = fmaxf(0.0f, 1.0f - lambda_div * pos_cos * pos_cos);
                const float sig = 1.0f / (1.0f + expf(-(gate_logit[r] + bias_g)));
                s_g = g_max * sig * div_damp;
            }
        }
    }
    __syncthreads();
    const float g = s_g;
    for (int c = tid; c < dim; c += 256) {
        h[c] = fmaf(g, p[c], h[c]);
    }
}

}  // namespace

extern "C" {

int32_t barbatos_embed_bf16_f32(
    const uint16_t* embed_bf16,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    void* stream
) {
    if (rows <= 0 || n_embd <= 0) return 0;
    const bool vec4 = ((n_embd & 3) == 0) && ((((uintptr_t)embed_bf16 | (uintptr_t)out_f32) & 7u) == 0u);
    const int64_t total = vec4 ? ((int64_t)rows * (n_embd >> 2)) : ((int64_t)rows * n_embd);
    return (int32_t)barbatos_launch_pdl(
        embed_bf16_f32_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
        embed_bf16, token_ids, out_f32, rows, n_embd);
}

int32_t barbatos_shared_expert_gate_add_f32(
    float* out_inout,
    const float* shexp_out,
    const float* gate_scalar,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    const bool vec4 = ((dim & 3) == 0) && ((((uintptr_t)out_inout | (uintptr_t)shexp_out) & 15u) == 0u);
    const int64_t work = vec4 ? (int64_t)(dim >> 2) : (int64_t)dim;
    dim3 grid((unsigned)rows, (unsigned)((work + 255) / 256));
    return (int32_t)barbatos_launch_pdl(
        shared_expert_gate_add_kernel, grid, dim3(256), 0, stream,
        out_inout, shexp_out, gate_scalar, rows, dim);
}

int32_t barbatos_topk_logits_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    float* out_entropy,
    float* out_margin,
    int32_t rows,
    int32_t vocab,
    int32_t k,
    void* stream
) {
    if (rows <= 0) return 0;
    if (vocab <= 0 || k <= 0 || k > 64 || k > vocab) return (int32_t)cudaErrorInvalidValue;
    if (rows <= kTopkMaxRows && vocab >= kTopkMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            topk_logits_max_part_kernel, dim3((unsigned)kTopkSplits, (unsigned)rows), dim3(256), 0, stream,
            logits, vocab);
        if (err != cudaSuccess) return (int32_t)err;
        err = barbatos_launch_pdl(
            topk_logits_max_merge_kernel, dim3((unsigned)rows), dim3(64), 0, stream);
        if (err != cudaSuccess) return (int32_t)err;
        err = barbatos_launch_pdl(
            topk_logits_z_cand_part_kernel, dim3((unsigned)kTopkSplits, (unsigned)rows), dim3(256), 0, stream,
            logits, vocab);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            topk_logits_merge_select_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
            logits, out_ids, out_probs, out_entropy, out_margin, vocab, k);
    }
    return (int32_t)barbatos_launch_pdl(
        topk_logits_f32_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
        logits, out_ids, out_probs, out_entropy, out_margin, vocab, k);
}

int32_t barbatos_platos_key_inject_f32(
    float* h_inout,
    const float* peer_proj,
    const float* gate_logit,
    int32_t rows,
    int32_t dim,
    float g_max,
    float bias_g,
    float lambda_div,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        platos_key_inject_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
        h_inout, peer_proj, gate_logit, dim, g_max, bias_g, lambda_div);
}

}  // extern "C"
