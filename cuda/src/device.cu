#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_runtime.h>
#include <cuda.h>
#include <cstdio>
#include <cstring>
#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace {

constexpr int32_t kSplitMaxRows = 64;
constexpr int32_t kSplitChunks = 64;
constexpr int32_t kSplitMinVocab = 8192;

// Static device-side split-vocab reduction buffers (CUDA-graph-capturable, zero cudaMalloc, zero ABI change).
__device__ float g_split_v[kSplitMaxRows * kSplitChunks];
__device__ int32_t g_split_i[kSplitMaxRows * kSplitChunks];
__device__ float g_row_max[kSplitMaxRows];
__device__ int32_t g_row_argmax[kSplitMaxRows];
__device__ float g_topkp_cv[kSplitMaxRows][512];
__device__ int32_t g_topkp_ci[kSplitMaxRows][512];
__device__ int32_t g_topkp_hist[kSplitMaxRows][64];
__device__ int32_t g_topkp_cnt[kSplitMaxRows];

thread_local char g_last_err[512] = {0};

int32_t set_err(cudaError_t err, const char* ctx) {
    if (err == cudaSuccess) {
        return 0;
    }
    std::snprintf(g_last_err, sizeof(g_last_err), "%s: %s (%d)", ctx, cudaGetErrorString(err), (int)err);
    return (int32_t)err;
}

__global__ void vec_add_f32_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ out,
                                   int32_t n) {
    barbatos_pdl_wait();
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t n4 = n >> 2;
    if (idx < n4 && ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15u) == 0u)) {
        const float4 va = reinterpret_cast<const float4*>(a)[idx];
        const float4 vb = reinterpret_cast<const float4*>(b)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15u) != 0u) {
        const int32_t base = idx << 2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (base + k < n) out[base + k] = a[base + k] + b[base + k];
        }
    } else if (idx == n4) {
        const int32_t tail = n4 << 2;
        for (int32_t i = tail; i < n; ++i) out[i] = a[i] + b[i];
    }
    barbatos_pdl_launch_dependents();
}

__global__ void argmax_f32_part_kernel(const float* __restrict__ logits,
                                       int32_t vocab,
                                       int32_t init_topkp_state) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    if (init_topkp_state && split == 0) {
        if (tid == 0) g_topkp_cnt[r] = 1;
        if (tid < 64) g_topkp_hist[r][tid] = (tid == 0) ? 1 : 0;
    }

    const int chunk = (vocab + kSplitChunks - 1) / kSplitChunks;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    barbatos_pdl_wait();
    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;

    int i = start + tid;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int aligned_start = (start + 3) & ~3;
        const int aligned_end = end & ~3;
        for (int p = start + tid; p < min(aligned_start, end); p += blockDim.x) {
            const float v = row[p];
            if (v > best_v || (v == best_v && p < best_i)) { best_v = v; best_i = p; }
        }
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int i4_start = aligned_start >> 2;
        const int i4_end = aligned_end >> 2;
        for (int i4 = i4_start + tid; i4 < i4_end; i4 += blockDim.x) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
        }
        for (int p = max(aligned_end, start) + tid; p < end; p += blockDim.x) {
            const float v = row[p];
            if (v > best_v || (v == best_v && p < best_i)) { best_v = v; best_i = p; }
        }
    } else {
        for (; i < end; i += blockDim.x) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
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
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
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
        const int out_slot = r * kSplitChunks + split;
        g_split_v[out_slot] = fv;
        g_split_i[out_slot] = (fi == 0x7fffffff) ? 0 : fi;
    }
    barbatos_pdl_launch_dependents();
}

__global__ void argmax_f32_merge_kernel(int32_t* __restrict__ out_ids, int32_t write_out_ids) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    const int base = r * kSplitChunks;
    float best_v = (tid < kSplitChunks) ? g_split_v[base + tid] : -INFINITY;
    int32_t best_i = (tid < kSplitChunks) ? g_split_i[base + tid] : 0x7fffffff;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[2];
    __shared__ int32_t sm_i[2];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        if (sm_v[1] > fv || (sm_v[1] == fv && sm_i[1] < fi)) {
            fv = sm_v[1];
            fi = sm_i[1];
        }
        g_row_max[r] = fv;
        g_row_argmax[r] = fi;
        g_topkp_cv[r][0] = fv;
        g_topkp_ci[r][0] = fi;
        if (write_out_ids) {
            out_ids[r] = fi;
        }
    }
    barbatos_pdl_launch_dependents();
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int32_t vocab) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    barbatos_pdl_wait();
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
    barbatos_pdl_launch_dependents();
}

struct __align__(16) GumbelSampleParams {
    float inv_temp;
    uint32_t _pad;
    uint64_t seed;
};

// Exact 64-bit Gumbel(0,1) from uniform 64-bit hash using __clzll (eliminates 24-bit u==1.0f -> +inf bug!).
__device__ __forceinline__ float gumbel_from_u64(uint64_t z) {
    // Extract leading zeros (capped at 41) + 23 significand bits -> v in (0, 1) strictly with 2^-64 tail resolution!
    int lz = __clzll(z);
    if (lz > 41) lz = 41;
    const uint32_t m = (uint32_t)((z >> (41 - lz)) & 0x7FFFFFu);
    const float v = ldexpf((float)m + 0.5f, -(23 + lz));
    const float e = (v < 0.5f) ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__global__ void sample_gumbel_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab,
    const GumbelSampleParams* __restrict__ params
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    // `_pad != 0` in params[0] activates per-row GumbelSampleParams[r] for mixed-temperature continuous batching!
    const GumbelSampleParams* p_row = (params && params[0]._pad != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;

    // Pass 1: find exact row max & greedy argmax
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        sm_v[0] = fv;
        sm_i[0] = fi;
        if (inv_temp <= 0.0f) {
            out_ids[r] = fi;
        }
    }
    __syncthreads();
    if (inv_temp <= 0.0f) return;

    // Pass 2: exact Gumbel-Max restricted to min_p = 0.05 plausible head (prob >= e^-3 * p_max)
    // Eliminates 200K-vocab tail garbage while staying 100% CUDA-Graph-capturable!
    const float row_max = sm_v[0];
    const float thresh = row_max - (3.0f / inv_temp);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

    float s_best_v = -INFINITY;
    int32_t s_best_i = sm_i[0];
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float lv = row[i];
        if (lv >= thresh) {
            uint64_t z = base_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            const float g = gumbel_from_u64(z);
            const float v = fmaf(lv - row_max, inv_temp, g);
            if (v > s_best_v) {
                s_best_v = v;
                s_best_i = i;
            }
        }
    }

    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
        if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
            s_best_v = ov;
            s_best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = s_best_v;
        sm_i[tid >> 5] = s_best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
}

struct __align__(16) SampleTopKpParams {
    float inv_temp;
    float min_p;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint32_t per_row;
    uint32_t _pad;
};

struct __align__(16) LogitPenaltyDesc {
    float presence_penalty;
    float frequency_penalty;
    float repetition_penalty;
    int32_t n_entries;
    int32_t entry_offset;
    int32_t _pad0;
    int32_t _pad1;
    int32_t _pad2;
};

__global__ void apply_penalties_f32_kernel(
    float* __restrict__ logits,
    int32_t vocab,
    const LogitPenaltyDesc* __restrict__ descs,
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ token_counts
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    if (!descs) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const LogitPenaltyDesc d = descs[r];
    const int n = d.n_entries;
    if (n <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const float pp = d.presence_penalty;
    const float fp = d.frequency_penalty;
    const float rp = d.repetition_penalty;
    const bool has_rp = (rp > 0.0f && fabsf(rp - 1.0f) > 1e-6f);
    const bool has_bans = (d._pad0 != 0);
    if (pp == 0.0f && fp == 0.0f && !has_rp && !has_bans) {
        barbatos_pdl_launch_dependents();
        return;
    }

    float* row = logits + (size_t)r * vocab;
    const int off = d.entry_offset;
    for (int i = tid; i < n; i += blockDim.x) {
        const int32_t tok = token_ids[off + i];
        if ((uint32_t)tok < (uint32_t)vocab) {
            const uint16_t cnt = token_counts[off + i];
            if (cnt == 0xFFFFu) {
                row[tok] = -1e30f;
            } else if (cnt > 0) {
                float v = row[tok];
                if (has_rp) {
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
                if (pp != 0.0f) {
                    v -= pp;
                }
                if (fp != 0.0f) {
                    v -= fp * (float)cnt;
                }
                row[tok] = v;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// Multi-CTA split-vocab Pass 2 for sample_gumbel_f32 (64 CTAs/row, float4 vectorized + PDL)
__global__ void sample_gumbel_f32_pass2_part_kernel(
    const float* __restrict__ logits,
    int32_t vocab,
    const GumbelSampleParams* __restrict__ params
) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();

    const GumbelSampleParams* p_row = (params && params[0]._pad != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    if (inv_temp <= 0.0f) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float row_max = g_row_max[r];
    const float thresh = row_max - (3.0f / inv_temp);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);
    const float* row = logits + (size_t)r * vocab;

    const int chunk = (vocab + kSplitChunks - 1) / kSplitChunks;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    float s_best_v = -INFINITY;
    int32_t s_best_i = 0x7fffffff;
    auto eval_tok = [&](float lv, int32_t idx) {
        if (lv >= thresh) {
            uint64_t z = base_seed + (uint64_t)idx * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            const float g = gumbel_from_u64(z);
            const float v = fmaf(lv - row_max, inv_temp, g);
            if (v > s_best_v || (v == s_best_v && idx < s_best_i)) {
                s_best_v = v;
                s_best_i = idx;
            }
        }
    };
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int aligned_start = (start + 3) & ~3;
        const int aligned_end = end & ~3;
        for (int p = start + tid; p < min(aligned_start, end); p += blockDim.x) eval_tok(row[p], p);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = (aligned_start >> 2) + tid; i4 < (aligned_end >> 2); i4 += blockDim.x) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x >= thresh) eval_tok(v4.x, base);
            if (v4.y >= thresh) eval_tok(v4.y, base + 1);
            if (v4.z >= thresh) eval_tok(v4.z, base + 2);
            if (v4.w >= thresh) eval_tok(v4.w, base + 3);
        }
        for (int p = max(aligned_end, start) + tid; p < end; p += blockDim.x) eval_tok(row[p], p);
    } else {
        for (int p = start + tid; p < end; p += blockDim.x) eval_tok(row[p], p);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
        if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
            s_best_v = ov;
            s_best_i = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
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
        g_split_v[r * kSplitChunks + split] = fv;
        g_split_i[r * kSplitChunks + split] = fi;
    }
    barbatos_pdl_launch_dependents();
}

__global__ void sample_gumbel_f32_pass2_merge_kernel(
    int32_t* __restrict__ out_ids,
    const GumbelSampleParams* __restrict__ params
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    const GumbelSampleParams* p_row = (params && params[0]._pad != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    if (inv_temp <= 0.0f) {
        if (tid == 0) out_ids[r] = g_row_argmax[r];
        barbatos_pdl_launch_dependents();
        return;
    }
    const int base = r * kSplitChunks;
    float best_v = (tid < kSplitChunks) ? g_split_v[base + tid] : -INFINITY;
    int32_t best_i = (tid < kSplitChunks) ? g_split_i[base + tid] : 0x7fffffff;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[2];
    __shared__ int32_t sm_i[2];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        if (sm_v[1] > fv || (sm_v[1] == fv && sm_i[1] < fi)) {
            fv = sm_v[1];
            fi = sm_i[1];
        }
        out_ids[r] = (fi == 0x7fffffff) ? g_row_argmax[r] : fi;
    }
    barbatos_pdl_launch_dependents();
}

// Multi-CTA split-vocab Pass 2 for sample_topkp_f32 (handles BOTH pure Gumbel-Max AND top_k/top_p candidate scan!)
__global__ void sample_topkp_f32_pass2_part_kernel(
    const float* __restrict__ logits,
    int32_t vocab,
    const SampleTopKpParams* __restrict__ params
) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();

    const SampleTopKpParams* p_row = (params && params[0].per_row != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    if (inv_temp <= 0.0f) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float min_p = p_row ? p_row->min_p : 0.05f;
    const float top_p = p_row ? p_row->top_p : 1.0f;
    const int32_t top_k = p_row ? p_row->top_k : 0;
    const int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);

    const float row_max = g_row_max[r];
    const int32_t argmax_id = g_row_argmax[r];
    const float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
    const float* row = logits + (size_t)r * vocab;

    const int chunk = (vocab + kSplitChunks - 1) / kSplitChunks;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    if (eff_k == 0) {
        const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);
        float s_best_v = -INFINITY;
        int32_t s_best_i = 0x7fffffff;
        auto eval_tok = [&](float lv, int32_t idx) {
            if (lv >= min_p_thresh) {
                uint64_t z = base_seed + (uint64_t)idx * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gumbel_from_u64(z);
                const float v = fmaf(lv - row_max, inv_temp, g);
                if (v > s_best_v || (v == s_best_v && idx < s_best_i)) {
                    s_best_v = v;
                    s_best_i = idx;
                }
            }
        };
        if ((((uintptr_t)row) & 15u) == 0u) {
            const int aligned_start = (start + 3) & ~3;
            const int aligned_end = end & ~3;
            for (int p = start + tid; p < min(aligned_start, end); p += blockDim.x) eval_tok(row[p], p);
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = (aligned_start >> 2) + tid; i4 < (aligned_end >> 2); i4 += blockDim.x) {
                const float4 v4 = row4[i4];
                const int base = i4 << 2;
                if (v4.x >= min_p_thresh) eval_tok(v4.x, base);
                if (v4.y >= min_p_thresh) eval_tok(v4.y, base + 1);
                if (v4.z >= min_p_thresh) eval_tok(v4.z, base + 2);
                if (v4.w >= min_p_thresh) eval_tok(v4.w, base + 3);
            }
            for (int p = max(aligned_end, start) + tid; p < end; p += blockDim.x) eval_tok(row[p], p);
        } else {
            for (int p = start + tid; p < end; p += blockDim.x) eval_tok(row[p], p);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
            if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
                s_best_v = ov;
                s_best_i = oi;
            }
        }
        __shared__ float sm_v[8];
        __shared__ int32_t sm_i[8];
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
            g_split_v[r * kSplitChunks + split] = fv;
            g_split_i[r * kSplitChunks + split] = fi;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // Top-K / Top-P candidate collection in parallel across 64 CTAs!
    const float window_thresh = fmaxf(min_p_thresh, row_max - 8.0f / inv_temp);
    auto push_cand = [&](float lv, int32_t idx) {
        if (idx != argmax_id && lv >= window_thresh) {
            const int32_t slot = atomicAdd(&g_topkp_cnt[r], 1);
            if (slot < 512) {
                g_topkp_cv[r][slot] = lv;
                g_topkp_ci[r][slot] = idx;
            }
            const float diff = fmaxf(0.0f, (row_max - lv) * inv_temp);
            const int bin = min(63, (int)(diff * 8.0f));
            atomicAdd(&g_topkp_hist[r][bin], 1);
        }
    };
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int aligned_start = (start + 3) & ~3;
        const int aligned_end = end & ~3;
        for (int p = start + tid; p < min(aligned_start, end); p += blockDim.x) push_cand(row[p], p);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = (aligned_start >> 2) + tid; i4 < (aligned_end >> 2); i4 += blockDim.x) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x >= window_thresh) push_cand(v4.x, base);
            if (v4.y >= window_thresh) push_cand(v4.y, base + 1);
            if (v4.z >= window_thresh) push_cand(v4.z, base + 2);
            if (v4.w >= window_thresh) push_cand(v4.w, base + 3);
        }
        for (int p = max(aligned_end, start) + tid; p < end; p += blockDim.x) push_cand(row[p], p);
    } else {
        for (int p = start + tid; p < end; p += blockDim.x) push_cand(row[p], p);
    }
    barbatos_pdl_launch_dependents();
}

__global__ void sample_topkp_f32_pass2_merge_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab,
    const SampleTopKpParams* __restrict__ params
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();

    const SampleTopKpParams* p_row = (params && params[0].per_row != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    const float row_max = g_row_max[r];
    const int32_t argmax_id = g_row_argmax[r];
    if (inv_temp <= 0.0f) {
        if (tid == 0) out_ids[r] = argmax_id;
        barbatos_pdl_launch_dependents();
        return;
    }

    const float min_p = p_row ? p_row->min_p : 0.05f;
    const float top_p = p_row ? p_row->top_p : 1.0f;
    const int32_t top_k = p_row ? p_row->top_k : 0;
    const int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    if (eff_k == 0) {
        const int base = r * kSplitChunks;
        float best_v = (tid < kSplitChunks) ? g_split_v[base + tid] : -INFINITY;
        int32_t best_i = (tid < kSplitChunks) ? g_split_i[base + tid] : 0x7fffffff;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((tid & 31) == 0 && tid < 64) {
            sm_v[tid >> 5] = best_v;
            sm_i[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            if (sm_v[1] > fv || (sm_v[1] == fv && sm_i[1] < fi)) {
                fv = sm_v[1];
                fi = sm_i[1];
            }
            out_ids[r] = (fi == 0x7fffffff) ? argmax_id : fi;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ float s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ int32_t s_cnt;
    __shared__ float s_thresh2;
    __shared__ float s_topk_v[64];
    __shared__ int32_t s_topk_i[64];

    int32_t n_cand = g_topkp_cnt[r];
    if (n_cand > 512) {
        const float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
        if (tid == 0) {
            int acc = 0;
            int cut_bin = 63;
            for (int b = 0; b < 64; ++b) {
                acc += g_topkp_hist[r][b];
                if (acc >= eff_k) {
                    cut_bin = b;
                    break;
                }
            }
            s_thresh2 = fmaxf(min_p_thresh, row_max - ((float)(cut_bin + 1) * 0.125f) / inv_temp);
            s_cv[0] = row_max;
            s_ci[0] = argmax_id;
            s_cnt = 1;
        }
        __syncthreads();
        const float th2 = s_thresh2;
        const float* row = logits + (size_t)r * vocab;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (i != argmax_id && lv >= th2) {
                const int32_t slot = atomicAdd(&s_cnt, 1);
                if (slot < 512) {
                    s_cv[slot] = lv;
                    s_ci[slot] = i;
                }
            }
        }
        __syncthreads();
        n_cand = min(s_cnt, 512);
    } else {
        for (int idx = tid; idx < n_cand; idx += 256) {
            s_cv[idx] = g_topkp_cv[r][idx];
            s_ci[idx] = g_topkp_ci[r][idx];
        }
        __syncthreads();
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
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = lv;
            sm_i[tid >> 5] = li;
        }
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
            const float pj = (s_topk_v[j] > -1e30f) ? __expf((s_topk_v[j] - row_max) * inv_temp) : 0.0f;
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

__global__ void sample_topkp_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab,
    const SampleTopKpParams* __restrict__ params
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    const SampleTopKpParams* p_row = (params && params[0].per_row != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    const float min_p = p_row ? p_row->min_p : 0.05f;
    const float top_p = p_row ? p_row->top_p : 1.0f;
    const int32_t top_k = p_row ? p_row->top_k : 0;

    // Pass 1: exact row max & greedy argmax (128-bit float4 vectorized when 16B-aligned!)
    float best_v = -INFINITY;
    int32_t best_i = 0;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int vocab4 = vocab >> 2;
        for (int i4 = tid; i4 < vocab4; i4 += 256) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x > best_v) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v) { best_v = v4.w; best_i = base + 3; }
        }
        const int tail = vocab4 << 2;
        for (int i = tail + tid; i < vocab; i += 256) {
            const float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = tid; i < vocab; i += 256) {
            const float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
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
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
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
        sm_v[0] = fv;
        sm_i[0] = fi;
        if (inv_temp <= 0.0f) {
            out_ids[r] = fi;
        }
    }
    __syncthreads();
    if (inv_temp <= 0.0f) return;

    const float row_max = sm_v[0];
    const int32_t argmax_id = sm_i[0];
    const float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

    // Fast path: pure temperature + min_p (no top_k / top_p) -> exact 1-pass Gumbel-Max!
    const int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);
    if (eff_k == 0) {
        float s_best_v = -INFINITY;
        int32_t s_best_i = argmax_id;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (lv >= min_p_thresh) {
                uint64_t z = base_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gumbel_from_u64(z);
                const float v = fmaf(lv - row_max, inv_temp, g);
                if (v > s_best_v) {
                    s_best_v = v;
                    s_best_i = i;
                }
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
            if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
                s_best_v = ov;
                s_best_i = oi;
            }
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = s_best_v;
            sm_i[tid >> 5] = s_best_i;
        }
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
            out_ids[r] = fi;
        }
        return;
    }

    // Exact top_k (<=64) + min_p + top_p nucleus filter in SMEM!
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
    auto push_cand = [&](float lv, int32_t idx) {
        if (idx != argmax_id && lv >= window_thresh) {
            const int32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) {
                s_cv[slot] = lv;
                s_ci[slot] = idx;
            }
            const float diff = fmaxf(0.0f, (row_max - lv) * inv_temp);
            const int bin = min(63, (int)(diff * 8.0f));
            atomicAdd(&s_hist[bin], 1);
        }
    };
    if ((((uintptr_t)row) & 15u) == 0u) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int vocab4 = vocab >> 2;
        for (int i4 = tid; i4 < vocab4; i4 += 256) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x >= window_thresh) push_cand(v4.x, base);
            if (v4.y >= window_thresh) push_cand(v4.y, base + 1);
            if (v4.z >= window_thresh) push_cand(v4.z, base + 2);
            if (v4.w >= window_thresh) push_cand(v4.w, base + 3);
        }
        const int tail = vocab4 << 2;
        for (int i = tail + tid; i < vocab; i += 256) {
            push_cand(row[i], i);
        }
    } else {
        for (int i = tid; i < vocab; i += 256) {
            push_cand(row[i], i);
        }
    }
    __syncthreads();

    int32_t n_cand = s_cnt;
    if (n_cand > 512) {
        if (tid == 0) {
            int acc = 0;
            int cut_bin = 63;
            for (int b = 0; b < 64; ++b) {
                acc += s_hist[b];
                if (acc >= eff_k) {
                    cut_bin = b;
                    break;
                }
            }
            // Keep everything strictly tighter than cut_bin+1 (guarantees >= eff_k candidates)
            s_thresh2 = fmaxf(min_p_thresh, row_max - ((float)(cut_bin + 1) * 0.125f) / inv_temp);
            s_cv[0] = row_max;
            s_ci[0] = argmax_id;
            s_cnt = 1;
        }
        __syncthreads();
        const float th2 = s_thresh2;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (i != argmax_id && lv >= th2) {
                const int32_t slot = atomicAdd(&s_cnt, 1);
                if (slot < 512) {
                    s_cv[slot] = lv;
                    s_ci[slot] = i;
                }
            }
        }
        __syncthreads();
        n_cand = min(s_cnt, 512);
    }

    if (n_cand <= 0) {
        if (tid == 0) out_ids[r] = argmax_id;
        return;
    }

    const int32_t k_take = min(eff_k, n_cand);
    // Parallel block selection of top `k_take` candidates from s_cv[0..n_cand]
    for (int step = 0; step < k_take; ++step) {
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
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = lv;
            sm_i[tid >> 5] = li;
        }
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
            const float pj = (s_topk_v[j] > -1e30f) ? __expf((s_topk_v[j] - row_max) * inv_temp) : 0.0f;
            probs[j] = pj;
            p_sum += pj;
        }
        if (p_sum <= 0.0f) {
            out_ids[r] = argmax_id;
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
}

// Textbook Plausibility-Masked Contrastive Decoding (LoopCD):
// Restricts contrast strictly to V_head = { i : dst[i] >= max(dst) + log(0.1) }
// so implausible/EOS tokens can NEVER be boosted by subtracting negative early logits!
__global__ void contrastive_blend_f32_kernel(float* __restrict__ dst,
                                             const float* __restrict__ early,
                                             int32_t n,
                                             float alpha) {
    const int tid = threadIdx.x;
    float local_max = -INFINITY;
    for (int32_t i = tid; i < n; i += blockDim.x) {
        local_max = fmaxf(local_max, dst[i]);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, m));
    }
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
        sm[0] = m - 2.30258509f; // max_logit + ln(0.1)
    }
    __syncthreads();
    const float thresh = sm[0];
    for (int32_t i = tid; i < n; i += blockDim.x) {
        float v = dst[i];
        if (v >= thresh) {
            const float e = early[i];
            dst[i] = isfinite(e) ? ((1.0f + alpha) * v - alpha * e) : v;
        } else {
            dst[i] = -1.0e9f;
        }
    }
}

__global__ void contrastive_blend_apply_f32_kernel(float* __restrict__ dst,
                                                   const float* __restrict__ early,
                                                   int32_t n,
                                                   float alpha) {
    barbatos_pdl_wait();
    const float thresh = g_row_max[0] - 2.30258509f; // max_logit + ln(0.1)
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = dst[idx];
        if (v >= thresh) {
            const float e = early[idx];
            dst[idx] = isfinite(e) ? ((1.0f + alpha) * v - alpha * e) : v;
        } else {
            dst[idx] = -1.0e9f;
        }
    }
    barbatos_pdl_launch_dependents();
}

} // namespace

extern "C" {

int32_t barbatos_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        set_err(err, "cudaGetDeviceCount");
        return -1;
    }
    return count;
}

int32_t barbatos_cuda_init(int32_t device_id, BarbatosGpuInfo* out_info) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return set_err(err, "cudaSetDevice");

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return set_err(err, "cudaGetDeviceProperties");

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return set_err(err, "cudaMemGetInfo");

    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->device_id = device_id;
        out_info->compute_major = prop.major;
        out_info->compute_minor = prop.minor;
        out_info->total_vram_bytes = (uint64_t)total_b;
        out_info->free_vram_bytes = (uint64_t)free_b;
        std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    }
    return 0;
}

int32_t barbatos_cuda_mem_info(int32_t device_id, uint64_t* out_free, uint64_t* out_total) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return set_err(err, "cudaSetDevice");
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return set_err(err, "cudaMemGetInfo");
    if (out_free) *out_free = (uint64_t)free_b;
    if (out_total) *out_total = (uint64_t)total_b;
    return 0;
}

int32_t barbatos_cuda_stream_create(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return set_err(err, "cudaStreamCreateWithFlags");
    *out_stream = (void*)s;
    return 0;
}

int32_t barbatos_cuda_stream_destroy(void* stream) {
    if (!stream) return 0;
    return set_err(cudaStreamDestroy((cudaStream_t)stream), "cudaStreamDestroy");
}

int32_t barbatos_cuda_stream_sync(void* stream) {
    return set_err(cudaStreamSynchronize((cudaStream_t)stream), "cudaStreamSynchronize");
}

int32_t barbatos_cuda_malloc(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMalloc");
    *out_ptr = p;
    return 0;
}

int32_t barbatos_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFree(ptr), "cudaFree");
}

int32_t barbatos_cuda_malloc_pinned(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMallocHost(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMallocHost");
    *out_ptr = p;
    return 0;
}

int32_t barbatos_cuda_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFreeHost(ptr), "cudaFreeHost");
}

int32_t barbatos_cuda_memset_async(void* ptr, int32_t value, size_t bytes, void* stream) {
    return set_err(cudaMemsetAsync(ptr, value, bytes, (cudaStream_t)stream), "cudaMemsetAsync");
}

int32_t barbatos_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream), "cudaMemcpyH2D");
}

int32_t barbatos_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream), "cudaMemcpyD2H");
}

int32_t barbatos_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream), "cudaMemcpyD2D");
}

const char* barbatos_cuda_last_error(void) {
    return g_last_err;
}

int32_t barbatos_cuda_vec_add_f32(const float* a, const float* b, float* out, int32_t n, void* stream) {
    if (n <= 0) return 0;
    const int32_t n4 = (n + 3) >> 2;
    const int32_t threads = 256;
    const int32_t blocks = (int32_t)(((int64_t)n4 + 1 + threads - 1) / threads);
    return set_err(barbatos_launch_pdl(vec_add_f32_kernel, dim3((uint32_t)blocks), dim3((uint32_t)threads), 0, stream, a, b, out, n), "vec_add_f32_kernel");
}

int32_t barbatos_argmax_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab, void* stream) {
    if (rows <= 0 || vocab <= 0) return 0;
    if (rows <= kSplitMaxRows && vocab >= kSplitMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            argmax_f32_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "argmax_f32_part_kernel");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
            out_ids, (int32_t)1);
        return set_err(err, "argmax_f32_merge_kernel");
    }
    return set_err(barbatos_launch_pdl(argmax_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream, logits, out_ids, vocab), "argmax_f32_kernel");
}

int32_t barbatos_sample_gumbel_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* sample_params_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0) return 0;
    if (rows <= kSplitMaxRows && vocab >= kSplitMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            argmax_f32_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "sample_gumbel_part1");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
            out_ids, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "sample_gumbel_merge1");
        err = barbatos_launch_pdl(
            sample_gumbel_f32_pass2_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, (const GumbelSampleParams*)sample_params_dev);
        if (err != cudaSuccess) return set_err(err, "sample_gumbel_pass2_part");
        err = barbatos_launch_pdl(
            sample_gumbel_f32_pass2_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
            out_ids, (const GumbelSampleParams*)sample_params_dev);
        return set_err(err, "sample_gumbel_pass2_merge");
    }
    return set_err(barbatos_launch_pdl(sample_gumbel_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        logits, out_ids, vocab, (const GumbelSampleParams*)sample_params_dev), "sample_gumbel_f32_kernel");
}

int32_t barbatos_sample_topkp_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* params_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0) return 0;
    if (rows <= kSplitMaxRows && vocab >= kSplitMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            argmax_f32_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, (int32_t)1);
        if (err != cudaSuccess) return set_err(err, "sample_topkp_part1");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
            out_ids, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "sample_topkp_merge1");
        err = barbatos_launch_pdl(
            sample_topkp_f32_pass2_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, (const SampleTopKpParams*)params_dev);
        if (err != cudaSuccess) return set_err(err, "sample_topkp_pass2_part");
        err = barbatos_launch_pdl(
            sample_topkp_f32_pass2_merge_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
            logits, out_ids, vocab, (const SampleTopKpParams*)params_dev);
        return set_err(err, "sample_topkp_pass2_merge");
    }
    return set_err(barbatos_launch_pdl(sample_topkp_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        logits, out_ids, vocab, (const SampleTopKpParams*)params_dev), "sample_topkp_f32_kernel");
}

int32_t barbatos_apply_penalties_f32(
    float* logits,
    int32_t rows,
    int32_t vocab,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0 || !descs_dev || !token_ids_dev || !token_counts_dev) return 0;
    return set_err(barbatos_launch_pdl(apply_penalties_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        logits,
        vocab,
        (const LogitPenaltyDesc*)descs_dev,
        token_ids_dev,
        token_counts_dev), "apply_penalties_f32_kernel");
}

int32_t barbatos_graph_begin_capture(void* stream) {
    return set_err(cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

int32_t barbatos_graph_end_capture(void* stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess) return set_err(err, "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return set_err(err, "cudaGraphInstantiate");
    // Pre-upload graph executable to GPU before first replay so first launch avoids upload stall.
    (void)cudaGraphUpload(exec, (cudaStream_t)stream);
    *out_exec = (void*)exec;
    return 0;
}

int32_t barbatos_graph_launch(void* exec, void* stream) {
    return set_err(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream), "cudaGraphLaunch");
}

int32_t barbatos_graph_destroy(void* exec) {
    if (!exec) return 0;
    return set_err(cudaGraphExecDestroy((cudaGraphExec_t)exec), "cudaGraphExecDestroy");
}

int32_t barbatos_cuda_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreate(&ev);
    if (err != cudaSuccess) return set_err(err, "cudaEventCreate");
    *out_event = (void*)ev;
    return 0;
}

int32_t barbatos_cuda_event_create_notiming(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return set_err(err, "cudaEventCreateWithFlags");
    *out_event = (void*)ev;
    return 0;
}

int32_t barbatos_cuda_event_destroy(void* event) {
    if (!event) return 0;
    return set_err(cudaEventDestroy((cudaEvent_t)event), "cudaEventDestroy");
}

int32_t barbatos_cuda_event_record(void* event, void* stream) {
    return set_err(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream), "cudaEventRecord");
}

int32_t barbatos_cuda_stream_wait_event(void* stream, void* event) {
    return set_err(cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0), "cudaStreamWaitEvent");
}

int32_t barbatos_cuda_event_elapsed_ms(float* out_ms, void* start_event, void* end_event) {
    return set_err(cudaEventElapsedTime(out_ms, (cudaEvent_t)start_event, (cudaEvent_t)end_event), "cudaEventElapsedTime");
}

int32_t barbatos_cuda_set_l2_persist(void* stream, void* base_ptr, size_t num_bytes, float hit_ratio) {
    if (!stream) return 0;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = num_bytes;
    attr.accessPolicyWindow.hitRatio = (num_bytes > 0) ? hit_ratio : 0.0f;
    attr.accessPolicyWindow.hitProp = (num_bytes > 0) ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaError_t err = cudaStreamSetAttribute((cudaStream_t)stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) {
        // Non-fatal on devices/drivers that cap persisting window size
        (void)cudaGetLastError();
        return 0;
    }
    return 0;
}

int32_t barbatos_cuda_set_l2_persist_limit(size_t bytes) {
    cudaError_t err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return 0;
}

int32_t barbatos_contrastive_blend_f32(float* dst_logits, const float* early_logits, int32_t n, float alpha, void* stream) {
    if (n <= 0) return 0;
    if (n >= kSplitMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            argmax_f32_part_kernel, dim3((uint32_t)kSplitChunks, 1u), dim3(256), 0, stream,
            dst_logits, n, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "contrastive_blend_max_part");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3(1u), dim3(64), 0, stream,
            (int32_t*)nullptr, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "contrastive_blend_max_merge");
        const uint32_t blocks = (uint32_t)((n + 255) / 256);
        err = barbatos_launch_pdl(
            contrastive_blend_apply_f32_kernel, dim3(blocks), dim3(256), 0, stream,
            dst_logits, early_logits, n, alpha);
        return set_err(err, "contrastive_blend_apply_f32_kernel");
    }
    contrastive_blend_f32_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(dst_logits, early_logits, n, alpha);
    return set_err(cudaGetLastError(), "contrastive_blend_f32_kernel");
}

// ---- CUDA Virtual Memory Management (VMM) for Dynamic Paged KV + CoW Radix Sharing (MOD-302 Wave D) ----
// Dynamically loaded from libcuda.so.1 so zero extra link libraries are required.
namespace {

struct VmmApi {
    bool initialized = false;
    bool available = false;
    CUresult (*cuMemGetAllocationGranularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*cuMemAddressReserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t) = nullptr;
};

static VmmApi& get_vmm_api() {
    static VmmApi api;
    if (!api.initialized) {
        api.initialized = true;
#ifndef _WIN32
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (lib) {
            api.cuMemGetAllocationGranularity = reinterpret_cast<decltype(api.cuMemGetAllocationGranularity)>(dlsym(lib, "cuMemGetAllocationGranularity"));
            api.cuMemAddressReserve = reinterpret_cast<decltype(api.cuMemAddressReserve)>(dlsym(lib, "cuMemAddressReserve"));
            api.cuMemAddressFree = reinterpret_cast<decltype(api.cuMemAddressFree)>(dlsym(lib, "cuMemAddressFree"));
            api.cuMemCreate = reinterpret_cast<decltype(api.cuMemCreate)>(dlsym(lib, "cuMemCreate"));
            api.cuMemRelease = reinterpret_cast<decltype(api.cuMemRelease)>(dlsym(lib, "cuMemRelease"));
            api.cuMemMap = reinterpret_cast<decltype(api.cuMemMap)>(dlsym(lib, "cuMemMap"));
            api.cuMemSetAccess = reinterpret_cast<decltype(api.cuMemSetAccess)>(dlsym(lib, "cuMemSetAccess"));
            api.cuMemUnmap = reinterpret_cast<decltype(api.cuMemUnmap)>(dlsym(lib, "cuMemUnmap"));
            api.available = api.cuMemGetAllocationGranularity && api.cuMemAddressReserve
                && api.cuMemAddressFree && api.cuMemCreate && api.cuMemRelease
                && api.cuMemMap && api.cuMemSetAccess && api.cuMemUnmap;
        }
#endif
    }
    return api;
}

int32_t set_cu_err(CUresult res, const char* ctx) {
    if (res == CUDA_SUCCESS) return 0;
    std::snprintf(g_last_err, sizeof(g_last_err), "%s: CUresult=%d", ctx, (int)res);
    return (int32_t)res;
}

} // anonymous namespace

int32_t barbatos_vmm_granularity(int32_t device_id, size_t* out_granularity) {
    if (!out_granularity) return -1;
    // Ensure CUDA runtime primary context is initialized.
    (void)cudaFree(0);
    auto& api = get_vmm_api();
    if (!api.available) {
        std::snprintf(g_last_err, sizeof(g_last_err), "CUDA VMM API unavailable");
        return -1;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    size_t gran = 0;
    CUresult r = api.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS) return set_cu_err(r, "cuMemGetAllocationGranularity");
    *out_granularity = gran;
    return 0;
}

int32_t barbatos_vmm_reserve(size_t aligned_bytes, size_t alignment, uint64_t* out_va) {
    if (!out_va || aligned_bytes == 0) return -1;
    auto& api = get_vmm_api();
    if (!api.available) return -1;
    CUdeviceptr ptr = 0;
    CUresult r = api.cuMemAddressReserve(&ptr, aligned_bytes, alignment, 0, 0);
    if (r != CUDA_SUCCESS) return set_cu_err(r, "cuMemAddressReserve");
    *out_va = (uint64_t)ptr;
    return 0;
}

int32_t barbatos_vmm_free_va(uint64_t va, size_t aligned_bytes) {
    if (va == 0 || aligned_bytes == 0) return 0;
    auto& api = get_vmm_api();
    if (!api.available) return 0;
    return set_cu_err(api.cuMemAddressFree((CUdeviceptr)va, aligned_bytes), "cuMemAddressFree");
}

int32_t barbatos_vmm_alloc_chunk(int32_t device_id, size_t chunk_bytes, uint64_t* out_handle) {
    if (!out_handle || chunk_bytes == 0) return -1;
    auto& api = get_vmm_api();
    if (!api.available) return -1;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    CUmemGenericAllocationHandle handle = 0;
    CUresult r = api.cuMemCreate(&handle, chunk_bytes, &prop, 0);
    if (r != CUDA_SUCCESS) return set_cu_err(r, "cuMemCreate");
    *out_handle = (uint64_t)handle;
    return 0;
}

int32_t barbatos_vmm_release_chunk(uint64_t handle) {
    if (handle == 0) return 0;
    auto& api = get_vmm_api();
    if (!api.available) return 0;
    return set_cu_err(api.cuMemRelease((CUmemGenericAllocationHandle)handle), "cuMemRelease");
}

int32_t barbatos_vmm_map(
    uint64_t va,
    size_t offset,
    size_t chunk_bytes,
    uint64_t handle,
    int32_t device_id,
    int32_t read_only
) {
    auto& api = get_vmm_api();
    if (!api.available) return -1;
    CUdeviceptr dst = (CUdeviceptr)(va + offset);
    CUresult r = api.cuMemMap(dst, chunk_bytes, 0, (CUmemGenericAllocationHandle)handle, 0);
    if (r != CUDA_SUCCESS) return set_cu_err(r, "cuMemMap");
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device_id;
    desc.flags = read_only ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = api.cuMemSetAccess(dst, chunk_bytes, &desc, 1);
    if (r != CUDA_SUCCESS) {
        (void)api.cuMemUnmap(dst, chunk_bytes);
        return set_cu_err(r, "cuMemSetAccess");
    }
    return 0;
}

int32_t barbatos_vmm_set_access(
    uint64_t va,
    size_t offset,
    size_t chunk_bytes,
    int32_t device_id,
    int32_t read_only
) {
    auto& api = get_vmm_api();
    if (!api.available) return -1;
    CUdeviceptr dst = (CUdeviceptr)(va + offset);
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device_id;
    desc.flags = read_only ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return set_cu_err(api.cuMemSetAccess(dst, chunk_bytes, &desc, 1), "cuMemSetAccess");
}

int32_t barbatos_vmm_unmap(uint64_t va, size_t offset, size_t chunk_bytes) {
    auto& api = get_vmm_api();
    if (!api.available) return 0;
    return set_cu_err(api.cuMemUnmap((CUdeviceptr)(va + offset), chunk_bytes), "cuMemUnmap");
}

} // extern "C"
