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

constexpr int32_t kSplitMaxRows = 128;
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
__device__ uint8_t g_spec_accept[kSplitMaxRows];
__device__ int32_t g_spec_repl[kSplitMaxRows];
__device__ int32_t g_spec_bonus[kSplitMaxRows];
__device__ double g_spec_zp_part[kSplitMaxRows * kSplitChunks];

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
    // Every thread must have read row_max / the argmax before sm_v[0] / sm_i[0] are reused.
    __syncthreads();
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

// Fused apply_penalties + split-vocab argmax_part kernel (Wave 3):
// Each CTA `(split, r)` owns disjoint vocab range `[start, end)`, applies all penalties/bans
// falling in `[start, end)` in-place in L1/L2, `__syncthreads()`, then runs vectorized float4
// argmax reduction over `[start, end)` -> eliminates 1 launch + full logits HBM pass at B=64!
// Bit-exact vs `apply_penalties_f32_kernel` + `argmax_f32_part_kernel`.
__global__ void apply_penalties_and_argmax_part_f32_kernel(
    float* __restrict__ logits,
    int32_t vocab,
    const LogitPenaltyDesc* __restrict__ descs,
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ token_counts,
    int32_t init_topkp_state,
    int32_t n_splits
) {
    const int split = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;

    if (split == 0) {
        if (init_topkp_state) {
            if (tid == 0) g_topkp_cnt[r] = 1;
            if (tid < 64) g_topkp_hist[r][tid] = (tid == 0) ? 1 : 0;
        }
        if (tid >= n_splits && tid < kSplitChunks) {
            const int pad_slot = r * kSplitChunks + tid;
            g_split_v[pad_slot] = -INFINITY;
            g_split_i[pad_slot] = 0x7fffffff;
        }
    }

    const int chunk = (vocab + n_splits - 1) / n_splits;
    const int start = split * chunk;
    const int end = min(vocab, start + chunk);

    barbatos_pdl_wait();
    float* row = barbatos_pdl_coherent(logits) + (size_t)r * vocab;

    // Step 1: Apply in-place penalties/bans for entries belonging to `[start, end)`.
    if (descs && token_ids && token_counts && start < end) {
        const LogitPenaltyDesc d = descs[r];
        const int n = d.n_entries;
        if (n > 0) {
            const float pp = d.presence_penalty;
            const float fp = d.frequency_penalty;
            const float rp = d.repetition_penalty;
            const bool has_rp = (rp > 0.0f && fabsf(rp - 1.0f) > 1e-6f);
            const bool has_bans = (d._pad0 != 0);
            if (pp != 0.0f || fp != 0.0f || has_rp || has_bans) {
                const int off = d.entry_offset;
                for (int i = tid; i < n; i += blockDim.x) {
                    const int32_t tok = token_ids[off + i];
                    if (tok >= start && tok < end) {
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
                __syncthreads();
            }
        }
    }

    // Step 2: Exact vectorized float4 argmax scan over `[start, end)`.
    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const int aligned_start = (start + 3) & ~3;
        const int aligned_end = end & ~3;
        for (int p = start + tid; p < min(aligned_start, end); p += blockDim.x) {
            const float v = row[p];
            if (v > best_v || (v == best_v && p < best_i)) { best_v = v; best_i = p; }
        }
        float4* row4 = reinterpret_cast<float4*>(row);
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
        for (int i = start + tid; i < end; i += blockDim.x) {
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

// Single-CTA fused apply_penalties + argmax fallback (for vocab < kSplitMinVocab or rows > kSplitMaxRows).
__global__ void apply_penalties_and_argmax_single_cta_kernel(
    float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab,
    const LogitPenaltyDesc* __restrict__ descs,
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ token_counts
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    float* row = barbatos_pdl_coherent(logits) + (size_t)r * vocab;

    if (descs && token_ids && token_counts) {
        const LogitPenaltyDesc d = descs[r];
        const int n = d.n_entries;
        if (n > 0) {
            const float pp = d.presence_penalty;
            const float fp = d.frequency_penalty;
            const float rp = d.repetition_penalty;
            const bool has_rp = (rp > 0.0f && fabsf(rp - 1.0f) > 1e-6f);
            const bool has_bans = (d._pad0 != 0);
            if (pp != 0.0f || fp != 0.0f || has_rp || has_bans) {
                const int off = d.entry_offset;
                for (int i = tid; i < n; i += blockDim.x) {
                    const int32_t tok = token_ids[off + i];
                    if ((uint32_t)tok < (uint32_t)vocab) {
                        const uint16_t cnt = token_counts[off + i];
                        if (cnt == 0xFFFFu) {
                            row[tok] = -1e30f;
                        } else if (cnt > 0) {
                            float v = row[tok];
                            if (has_rp) v = (v > 0.0f) ? (v / rp) : (v * rp);
                            if (pp != 0.0f) v -= pp;
                            if (fp != 0.0f) v -= fp * (float)cnt;
                            row[tok] = v;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = (fi == 0x7fffffff) ? 0 : fi;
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
        // Every thread must have read row_max / the argmax before sm_v[0] / sm_i[0] are reused.
        __syncthreads();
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
    // Thread 0 resets s_cnt below. A thread that read it late would skip the rescan.
    __syncthreads();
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

__device__ __forceinline__ double spec_u01_from_u64(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

// Multi-CTA split-vocab Pass 2 for barbatos_spec_reject_verify_f32:
// - eff_k > 0: collects top_k/top_p candidates into g_topkp_* across 64 CTAs/row.
// - eff_k == 0: computes exact partition function Z_p chunks + exact Gumbel-Max bonus sample chunks.
__global__ void spec_reject_pass2_part_kernel(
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

    const float min_p = p_row ? p_row->min_p : 0.0f;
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
        const uint64_t bonus_seed = (p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL)) ^ 0x2545f4914f6cdd1dULL;
        float s_best_v = -INFINITY;
        int32_t s_best_i = 0x7fffffff;
        double zp_loc = 0.0;
        auto eval_tok = [&](float lv, int32_t idx) {
            if (lv >= min_p_thresh && lv > -1e30f) {
                zp_loc += exp((double)(lv - row_max) * (double)inv_temp);
                uint64_t z = bonus_seed + (uint64_t)idx * 0xbf58476d1ce4e5b9ULL;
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
        for (int p = start + tid; p < end; p += blockDim.x) {
            eval_tok(row[p], p);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
            if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
                s_best_v = ov;
                s_best_i = oi;
            }
            zp_loc += __shfl_xor_sync(0xffffffffu, zp_loc, m);
        }
        __shared__ float sm_v[8];
        __shared__ int32_t sm_i[8];
        __shared__ double sm_zp[8];
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = s_best_v;
            sm_i[tid >> 5] = s_best_i;
            sm_zp[tid >> 5] = zp_loc;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            double zsum = sm_zp[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                zsum += sm_zp[w];
                if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                    fv = sm_v[w];
                    fi = sm_i[w];
                }
            }
            g_split_v[r * kSplitChunks + split] = fv;
            g_split_i[r * kSplitChunks + split] = fi;
            g_spec_zp_part[r * kSplitChunks + split] = zsum;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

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

// Per-row exact Leviathan rejection check + residual/bonus sampling (post-split merge).
__global__ void spec_reject_row_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ draft_q_ids,
    const float* __restrict__ draft_q_probs,
    const SampleTopKpParams* __restrict__ params,
    int32_t k_steps,
    int32_t vocab
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();

    const int n_drafts = k_steps - 1;
    const int bi = r / k_steps;
    const int d = r - bi * k_steps;
    const bool has_draft = (d < n_drafts);
    const int draft_idx = bi * n_drafts + d;

    const SampleTopKpParams* p_row = (params && params[0].per_row != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;
    const float row_max = g_row_max[r];
    const int32_t argmax_id = g_row_argmax[r];
    if (inv_temp <= 0.0f) {
        if (tid == 0) {
            g_spec_bonus[r] = argmax_id;
            g_spec_repl[r] = argmax_id;
            g_spec_accept[r] = (has_draft && draft_ids[draft_idx] == argmax_id) ? 1u : 0u;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    const float min_p = p_row ? p_row->min_p : 0.0f;
    const float top_p = p_row ? p_row->top_p : 1.0f;
    const int32_t top_k = p_row ? p_row->top_k : 0;
    const int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);
    const float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
    const float* row = logits + (size_t)r * vocab;

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    if (eff_k == 0) {
        __shared__ double s_zp;
        __shared__ int32_t s_bonus;
        __shared__ int32_t s_accepted;
        __shared__ int32_t s_qid[16];
        __shared__ float s_qprob[16];
        __shared__ int32_t s_qn;

        // Reduce bonus Gumbel-Max & Z_p across kSplitChunks (64)
        float best_v = (tid < kSplitChunks) ? g_split_v[r * kSplitChunks + tid] : -INFINITY;
        int32_t best_i = (tid < kSplitChunks) ? g_split_i[r * kSplitChunks + tid] : 0x7fffffff;
        double zp_v = (tid < kSplitChunks) ? g_spec_zp_part[r * kSplitChunks + tid] : 0.0;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
            zp_v += __shfl_xor_sync(0xffffffffu, zp_v, m);
        }
        __shared__ double sm_zp2[2];
        if ((tid & 31) == 0 && tid < 64) {
            sm_v[tid >> 5] = best_v;
            sm_i[tid >> 5] = best_i;
            sm_zp2[tid >> 5] = zp_v;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            if (sm_v[1] > fv || (sm_v[1] == fv && sm_i[1] < fi)) {
                fv = sm_v[1];
                fi = sm_i[1];
            }
            const int32_t bonus_tok = (fi == 0x7fffffff) ? argmax_id : fi;
            const double zp = sm_zp2[0] + sm_zp2[1];
            s_zp = zp;
            s_bonus = bonus_tok;
            g_spec_bonus[r] = bonus_tok;
            if (!has_draft) {
                g_spec_accept[r] = 0u;
                g_spec_repl[r] = bonus_tok;
                s_accepted = 1;
                s_qn = 0;
            } else {
                const int32_t d_tok = draft_ids[draft_idx];
                const int32_t* qids = draft_q_ids + (size_t)draft_idx * 16;
                const float* qprobs = draft_q_probs + (size_t)draft_idx * 16;
                int qn = 0;
                double q_di = 0.0;
                for (int w = 0; w < 16; ++w) {
                    const int32_t qid = qids[w];
                    const float qp = qprobs[w];
                    if (qid >= 0 && qid < vocab && qp > 0.0f) {
                        s_qid[qn] = qid;
                        s_qprob[qn] = qp;
                        ++qn;
                        if (qid == d_tok) q_di += (double)qp;
                    }
                }
                s_qn = qn;
                double p_di = 0.0;
                if (d_tok >= 0 && d_tok < vocab && zp > 0.0) {
                    const float lv = row[d_tok];
                    if (lv >= min_p_thresh && lv > -1e30f) {
                        p_di = exp((double)(lv - row_max) * (double)inv_temp) / zp;
                    }
                }
                const double acc_prob = (q_di > 0.0) ? fmin(1.0, p_di / q_di) : 0.0;
                const double u_acc = spec_u01_from_u64(base_seed ^ 0x517cc1b727220a95ULL);
                const int acc = (u_acc < acc_prob) ? 1 : 0;
                s_accepted = acc;
                g_spec_accept[r] = (uint8_t)acc;
                g_spec_repl[r] = acc ? d_tok : bonus_tok;
            }
        }
        __syncthreads();
        if (s_accepted != 0 || s_zp <= 0.0) {
            barbatos_pdl_launch_dependents();
            return;
        }
        // Rejected: exact full-vocab Gumbel-Max over log(max(0, p(x) - q(x))).
        const double zp = s_zp;
        const float log_zp = (float)log(zp);
        const int qn = s_qn;
        const uint64_t rep_seed = base_seed ^ 0x94d049bb133111ebULL;
        float r_best_v = -INFINITY;
        int32_t r_best_i = 0x7fffffff;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (lv >= min_p_thresh && lv > -1e30f) {
                double q_here = 0.0;
                for (int w = 0; w < qn; ++w) {
                    if (s_qid[w] == i) q_here += (double)s_qprob[w];
                }
                float log_r;
                if (q_here > 0.0) {
                    const double pi = exp((double)(lv - row_max) * (double)inv_temp) / zp;
                    const double rem = pi - q_here;
                    if (rem <= 0.0) continue;
                    log_r = (float)log(rem);
                } else {
                    log_r = (lv - row_max) * inv_temp - log_zp;
                }
                uint64_t z = rep_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gumbel_from_u64(z);
                const float v = log_r + g;
                if (v > r_best_v || (v == r_best_v && i < r_best_i)) {
                    r_best_v = v;
                    r_best_i = i;
                }
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, r_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, r_best_i, m);
            if (ov > r_best_v || (ov == r_best_v && oi < r_best_i)) {
                r_best_v = ov;
                r_best_i = oi;
            }
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = r_best_v;
            sm_i[tid >> 5] = r_best_i;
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
            g_spec_repl[r] = (fi == 0x7fffffff) ? s_bonus : fi;
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    // eff_k > 0: exact top_k (<=64) + min_p + top_p nucleus distribution in SMEM.
    __shared__ float s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ int32_t s_cnt;
    __shared__ float s_thresh2;
    __shared__ float s_topk_v[64];
    __shared__ int32_t s_topk_i[64];

    int32_t n_cand = g_topkp_cnt[r];
    if (n_cand > 512) {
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
        if (tid == 0) {
            g_spec_bonus[r] = argmax_id;
            g_spec_repl[r] = argmax_id;
            g_spec_accept[r] = (has_draft && draft_ids[draft_idx] == argmax_id) ? 1u : 0u;
        }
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
        double probs[64];
        double p_sum = 0.0;
        for (int j = 0; j < k_take; ++j) {
            const double pj = (s_topk_v[j] > -1e30f)
                ? exp((double)(s_topk_v[j] - row_max) * (double)inv_temp)
                : 0.0;
            probs[j] = pj;
            p_sum += pj;
        }
        if (p_sum <= 0.0) {
            g_spec_bonus[r] = argmax_id;
            g_spec_repl[r] = argmax_id;
            g_spec_accept[r] = (has_draft && draft_ids[draft_idx] == argmax_id) ? 1u : 0u;
            barbatos_pdl_launch_dependents();
            return;
        }
        const double inv_sum = 1.0 / p_sum;
        int32_t n_keep = k_take;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            n_keep = 1;
            for (int j = 0; j < k_take; ++j) {
                cum += probs[j] * inv_sum;
                n_keep = j + 1;
                if (cum >= (double)top_p) break;
            }
        }
        double keep_sum = 0.0;
        for (int j = 0; j < n_keep; ++j) keep_sum += probs[j];
        const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 0.0;
        for (int j = 0; j < n_keep; ++j) probs[j] *= inv_keep;

        // Direct bonus draw from p(x).
        const double u_bonus = spec_u01_from_u64(base_seed ^ 0x2545f4914f6cdd1dULL);
        double acc = 0.0;
        int32_t bonus_tok = s_topk_i[n_keep - 1];
        for (int j = 0; j < n_keep; ++j) {
            acc += probs[j];
            if (u_bonus < acc) {
                bonus_tok = s_topk_i[j];
                break;
            }
        }
        g_spec_bonus[r] = bonus_tok;

        if (!has_draft) {
            g_spec_accept[r] = 0u;
            g_spec_repl[r] = bonus_tok;
            barbatos_pdl_launch_dependents();
            return;
        }

        const int32_t d_tok = draft_ids[draft_idx];
        const int32_t* qids = draft_q_ids + (size_t)draft_idx * 16;
        const float* qprobs = draft_q_probs + (size_t)draft_idx * 16;

        double p_di = 0.0;
        for (int j = 0; j < n_keep; ++j) {
            if (s_topk_i[j] == d_tok) {
                p_di = probs[j];
                break;
            }
        }
        double q_di = 0.0;
        for (int w = 0; w < 16; ++w) {
            if (qids[w] == d_tok && qprobs[w] > 0.0f) {
                q_di += (double)qprobs[w];
            }
        }
        const double acc_prob = (q_di > 0.0) ? fmin(1.0, p_di / q_di) : 0.0;
        const double u_acc = spec_u01_from_u64(base_seed ^ 0x517cc1b727220a95ULL);
        if (u_acc < acc_prob) {
            g_spec_accept[r] = 1u;
            g_spec_repl[r] = d_tok;
        } else {
            g_spec_accept[r] = 0u;
            double res_w[64];
            double z_res = 0.0;
            for (int j = 0; j < n_keep; ++j) {
                const int32_t tj = s_topk_i[j];
                double qj = 0.0;
                for (int w = 0; w < 16; ++w) {
                    if (qids[w] == tj && qprobs[w] > 0.0f) qj += (double)qprobs[w];
                }
                const double rw = fmax(0.0, probs[j] - qj);
                res_w[j] = rw;
                z_res += rw;
            }
            if (z_res > 0.0) {
                const double u_rep = spec_u01_from_u64(base_seed ^ 0x94d049bb133111ebULL);
                const double target = u_rep * z_res;
                double racc = 0.0;
                int32_t chosen = bonus_tok;
                for (int j = 0; j < n_keep; ++j) {
                    racc += res_w[j];
                    if (racc >= target && res_w[j] > 0.0) {
                        chosen = s_topk_i[j];
                        break;
                    }
                }
                g_spec_repl[r] = chosen;
            } else {
                g_spec_repl[r] = bonus_tok;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// Single-CTA-per-row exact Leviathan rejection verifier for vocab < kSplitMinVocab.
__global__ void spec_reject_single_cta_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ draft_q_ids,
    const float* __restrict__ draft_q_probs,
    const SampleTopKpParams* __restrict__ params,
    int32_t k_steps,
    int32_t vocab
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    const int n_drafts = k_steps - 1;
    const int bi = r / k_steps;
    const int d = r - bi * k_steps;
    const bool has_draft = (d < n_drafts);
    const int draft_idx = bi * n_drafts + d;

    const SampleTopKpParams* p_row = (params && params[0].per_row != 0) ? (params + r) : params;
    const float inv_temp = p_row ? p_row->inv_temp : 0.0f;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
            g_spec_bonus[r] = fi;
            g_spec_repl[r] = fi;
            g_spec_accept[r] = (has_draft && draft_ids[draft_idx] == fi) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (inv_temp <= 0.0f) return;

    const float row_max = sm_v[0];
    const int32_t argmax_id = sm_i[0];
    const float min_p = p_row ? p_row->min_p : 0.0f;
    const float top_p = p_row ? p_row->top_p : 1.0f;
    const int32_t top_k = p_row ? p_row->top_k : 0;
    const int32_t eff_k = (top_k > 0) ? min(top_k, 64) : ((top_p > 0.0f && top_p < 1.0f) ? 64 : 0);
    const float min_p_thresh = (min_p >= 1.0f) ? row_max : ((min_p > 0.0f) ? (row_max + __logf(min_p) / inv_temp) : -INFINITY);
    const uint64_t base_seed = p_row->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

    if (eff_k == 0) {
        __shared__ double sm_zp[8];
        __shared__ double s_zp;
        __shared__ int32_t s_bonus;
        __shared__ int32_t s_accepted;
        __shared__ int32_t s_qid[16];
        __shared__ float s_qprob[16];
        __shared__ int32_t s_qn;

        const uint64_t bonus_seed = base_seed ^ 0x2545f4914f6cdd1dULL;
        float b_best_v = -INFINITY;
        int32_t b_best_i = 0x7fffffff;
        double zp_loc = 0.0;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (lv >= min_p_thresh && lv > -1e30f) {
                zp_loc += exp((double)(lv - row_max) * (double)inv_temp);
                uint64_t z = bonus_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gumbel_from_u64(z);
                const float v = fmaf(lv - row_max, inv_temp, g);
                if (v > b_best_v || (v == b_best_v && i < b_best_i)) {
                    b_best_v = v;
                    b_best_i = i;
                }
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, b_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, b_best_i, m);
            if (ov > b_best_v || (ov == b_best_v && oi < b_best_i)) {
                b_best_v = ov;
                b_best_i = oi;
            }
            zp_loc += __shfl_xor_sync(0xffffffffu, zp_loc, m);
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = b_best_v;
            sm_i[tid >> 5] = b_best_i;
            sm_zp[tid >> 5] = zp_loc;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_v[0];
            int32_t fi = sm_i[0];
            double zp = sm_zp[0];
            for (int w = 1; w < 8; ++w) {
                zp += sm_zp[w];
                if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                    fv = sm_v[w];
                    fi = sm_i[w];
                }
            }
            const int32_t bonus_tok = (fi == 0x7fffffff) ? argmax_id : fi;
            s_zp = zp;
            s_bonus = bonus_tok;
            g_spec_bonus[r] = bonus_tok;
            if (!has_draft) {
                g_spec_accept[r] = 0u;
                g_spec_repl[r] = bonus_tok;
                s_accepted = 1;
                s_qn = 0;
            } else {
                const int32_t d_tok = draft_ids[draft_idx];
                const int32_t* qids = draft_q_ids + (size_t)draft_idx * 16;
                const float* qprobs = draft_q_probs + (size_t)draft_idx * 16;
                int qn = 0;
                double q_di = 0.0;
                for (int w = 0; w < 16; ++w) {
                    const int32_t qid = qids[w];
                    const float qp = qprobs[w];
                    if (qid >= 0 && qid < vocab && qp > 0.0f) {
                        s_qid[qn] = qid;
                        s_qprob[qn] = qp;
                        ++qn;
                        if (qid == d_tok) q_di += (double)qp;
                    }
                }
                s_qn = qn;
                double p_di = 0.0;
                if (d_tok >= 0 && d_tok < vocab && zp > 0.0) {
                    const float lv = row[d_tok];
                    if (lv >= min_p_thresh && lv > -1e30f) {
                        p_di = exp((double)(lv - row_max) * (double)inv_temp) / zp;
                    }
                }
                const double acc_prob = (q_di > 0.0) ? fmin(1.0, p_di / q_di) : 0.0;
                const double u_acc = spec_u01_from_u64(base_seed ^ 0x517cc1b727220a95ULL);
                const int acc = (u_acc < acc_prob) ? 1 : 0;
                s_accepted = acc;
                g_spec_accept[r] = (uint8_t)acc;
                g_spec_repl[r] = acc ? d_tok : bonus_tok;
            }
        }
        __syncthreads();
        if (s_accepted != 0 || s_zp <= 0.0) return;

        const double zp = s_zp;
        const float log_zp = (float)log(zp);
        const int qn = s_qn;
        const uint64_t rep_seed = base_seed ^ 0x94d049bb133111ebULL;
        float r_best_v = -INFINITY;
        int32_t r_best_i = 0x7fffffff;
        for (int i = tid; i < vocab; i += 256) {
            const float lv = row[i];
            if (lv >= min_p_thresh && lv > -1e30f) {
                double q_here = 0.0;
                for (int w = 0; w < qn; ++w) {
                    if (s_qid[w] == i) q_here += (double)s_qprob[w];
                }
                float log_r;
                if (q_here > 0.0) {
                    const double pi = exp((double)(lv - row_max) * (double)inv_temp) / zp;
                    const double rem = pi - q_here;
                    if (rem <= 0.0) continue;
                    log_r = (float)log(rem);
                } else {
                    log_r = (lv - row_max) * inv_temp - log_zp;
                }
                uint64_t z = rep_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                const float g = gumbel_from_u64(z);
                const float v = log_r + g;
                if (v > r_best_v || (v == r_best_v && i < r_best_i)) {
                    r_best_v = v;
                    r_best_i = i;
                }
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, r_best_v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, r_best_i, m);
            if (ov > r_best_v || (ov == r_best_v && oi < r_best_i)) {
                r_best_v = ov;
                r_best_i = oi;
            }
        }
        if ((tid & 31) == 0) {
            sm_v[tid >> 5] = r_best_v;
            sm_i[tid >> 5] = r_best_i;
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
            g_spec_repl[r] = (fi == 0x7fffffff) ? s_bonus : fi;
        }
        return;
    }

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

    const float window_thresh = (vocab <= 512)
        ? min_p_thresh
        : fmaxf(min_p_thresh, row_max - 8.0f / inv_temp);
    for (int i = tid; i < vocab; i += 256) {
        const float lv = row[i];
        if (i != argmax_id && lv >= window_thresh) {
            const int32_t slot = atomicAdd(&s_cnt, 1);
            if (slot < 512) {
                s_cv[slot] = lv;
                s_ci[slot] = i;
            }
            const float diff = fmaxf(0.0f, (row_max - lv) * inv_temp);
            const int bin = min(63, (int)(diff * 8.0f));
            atomicAdd(&s_hist[bin], 1);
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
        double probs[64];
        double p_sum = 0.0;
        for (int j = 0; j < k_take; ++j) {
            const double pj = (s_topk_v[j] > -1e30f)
                ? exp((double)(s_topk_v[j] - row_max) * (double)inv_temp)
                : 0.0;
            probs[j] = pj;
            p_sum += pj;
        }
        if (p_sum <= 0.0) {
            g_spec_bonus[r] = argmax_id;
            g_spec_repl[r] = argmax_id;
            g_spec_accept[r] = (has_draft && draft_ids[draft_idx] == argmax_id) ? 1u : 0u;
            return;
        }
        const double inv_sum = 1.0 / p_sum;
        int32_t n_keep = k_take;
        if (top_p > 0.0f && top_p < 1.0f) {
            double cum = 0.0;
            n_keep = 1;
            for (int j = 0; j < k_take; ++j) {
                cum += probs[j] * inv_sum;
                n_keep = j + 1;
                if (cum >= (double)top_p) break;
            }
        }
        double keep_sum = 0.0;
        for (int j = 0; j < n_keep; ++j) keep_sum += probs[j];
        const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 0.0;
        for (int j = 0; j < n_keep; ++j) probs[j] *= inv_keep;

        const double u_bonus = spec_u01_from_u64(base_seed ^ 0x2545f4914f6cdd1dULL);
        double acc = 0.0;
        int32_t bonus_tok = s_topk_i[n_keep - 1];
        for (int j = 0; j < n_keep; ++j) {
            acc += probs[j];
            if (u_bonus < acc) {
                bonus_tok = s_topk_i[j];
                break;
            }
        }
        g_spec_bonus[r] = bonus_tok;

        if (!has_draft) {
            g_spec_accept[r] = 0u;
            g_spec_repl[r] = bonus_tok;
            return;
        }

        const int32_t d_tok = draft_ids[draft_idx];
        const int32_t* qids = draft_q_ids + (size_t)draft_idx * 16;
        const float* qprobs = draft_q_probs + (size_t)draft_idx * 16;

        double p_di = 0.0;
        for (int j = 0; j < n_keep; ++j) {
            if (s_topk_i[j] == d_tok) {
                p_di = probs[j];
                break;
            }
        }
        double q_di = 0.0;
        for (int w = 0; w < 16; ++w) {
            if (qids[w] == d_tok && qprobs[w] > 0.0f) {
                q_di += (double)qprobs[w];
            }
        }
        const double acc_prob = (q_di > 0.0) ? fmin(1.0, p_di / q_di) : 0.0;
        const double u_acc = spec_u01_from_u64(base_seed ^ 0x517cc1b727220a95ULL);
        if (u_acc < acc_prob) {
            g_spec_accept[r] = 1u;
            g_spec_repl[r] = d_tok;
        } else {
            g_spec_accept[r] = 0u;
            double res_w[64];
            double z_res = 0.0;
            for (int j = 0; j < n_keep; ++j) {
                const int32_t tj = s_topk_i[j];
                double qj = 0.0;
                for (int w = 0; w < 16; ++w) {
                    if (qids[w] == tj && qprobs[w] > 0.0f) qj += (double)qprobs[w];
                }
                const double rw = fmax(0.0, probs[j] - qj);
                res_w[j] = rw;
                z_res += rw;
            }
            if (z_res > 0.0) {
                const double u_rep = spec_u01_from_u64(base_seed ^ 0x94d049bb133111ebULL);
                const double target = u_rep * z_res;
                double racc = 0.0;
                int32_t chosen = bonus_tok;
                for (int j = 0; j < n_keep; ++j) {
                    racc += res_w[j];
                    if (racc >= target && res_w[j] > 0.0) {
                        chosen = s_topk_i[j];
                        break;
                    }
                }
                g_spec_repl[r] = chosen;
            } else {
                g_spec_repl[r] = bonus_tok;
            }
        }
    }
}

__global__ void spec_reject_merge_lanes_kernel(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ valid_drafts_dev,
    int32_t batch,
    int32_t k_steps,
    int32_t* __restrict__ out_tokens,
    int32_t* __restrict__ out_keep_lens
) {
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    barbatos_pdl_wait();
    if (bi >= batch) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int n_drafts = k_steps - 1;
    const int base = bi * k_steps;
    int v_cap = n_drafts;
    if (valid_drafts_dev) {
        const int vd = valid_drafts_dev[bi];
        v_cap = max(0, min(vd, n_drafts));
    }
    int keep_len = 1;
    for (int d = 0; d < v_cap; ++d) {
        if (g_spec_accept[base + d] != 0u) {
            out_tokens[base + d] = draft_ids[bi * n_drafts + d];
            keep_len += 1;
        } else {
            out_tokens[base + d] = g_spec_repl[base + d];
            break;
        }
    }
    if (keep_len == v_cap + 1) {
        out_tokens[base + v_cap] = g_spec_bonus[base + v_cap];
    }
    out_keep_lens[bi] = keep_len;
    barbatos_pdl_launch_dependents();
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

__global__ void __launch_bounds__(32) spec_tree_accept_greedy_kernel(
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    const int32_t* __restrict__ argmax_ids,
    int32_t* __restrict__ accepted_nodes_out,
    int32_t* __restrict__ accepted_tokens_out,
    int32_t* __restrict__ keep_len_out
) {
    barbatos_pdl_wait();
    if (threadIdx.x == 0) {
        const int n_nodes = max(1, min(tree_meta->n_nodes, BARBATOS_QWEN4_TREE_MAX_NODES));
        int u = 0;
        int keep = 0;
        while (keep < BARBATOS_QWEN4_TREE_MAX_DEPTH) {
            accepted_nodes_out[keep] = u;
            const int32_t pred_tok = argmax_ids[u];
            accepted_tokens_out[keep] = pred_tok;
            ++keep;

            const int off = (int)tree_meta->child_offset[u];
            const int cnt = (int)tree_meta->child_count[u];
            int next_u = -1;
            for (int j = 0; j < cnt; ++j) {
                const int idx = off + j;
                if (idx >= 0 && idx < BARBATOS_QWEN4_TREE_MAX_NODES) {
                    const int c = (int)tree_meta->children[idx];
                    if (c > u && c < n_nodes && tree_meta->tok_ids[c] == pred_tok) {
                        next_u = c;
                        break;
                    }
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }
        keep_len_out[0] = keep;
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

int32_t barbatos_apply_penalties_and_argmax_part_f32(
    float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    const void* sample_params_dev,
    void* stream
) {
    if (rows == 0 || vocab == 0) return 0;
    if (rows < 0 || vocab < 0 || !logits || !out_ids) {
        return set_err(cudaErrorInvalidValue, "barbatos_apply_penalties_and_argmax_part_f32 invalid args");
    }
    const auto* descs = (const LogitPenaltyDesc*)descs_dev;
    // Adaptive splits keep total CTAs near ~256..512 (2-3 waves on 188 SMs) instead of 4096 CTAs at B=64,
    // cutting redundant penalty-entry scans by 8x at B=64 while saturating GDDR7/L2 bandwidth!
    const int32_t n_splits = (rows <= 4) ? kSplitChunks : ((rows <= 16) ? 32 : ((rows <= 32) ? 16 : 8));
    if (sample_params_dev != nullptr) {
        if (rows <= kSplitMaxRows && vocab >= kSplitMinVocab) {
            cudaError_t err = barbatos_launch_pdl(
                apply_penalties_and_argmax_part_f32_kernel,
                dim3((uint32_t)n_splits, (uint32_t)rows), dim3(256), 0, stream,
                logits, vocab, descs, token_ids_dev, token_counts_dev, (int32_t)1, n_splits);
            if (err != cudaSuccess) return set_err(err, "apply_pen_argmax_part1");
            err = barbatos_launch_pdl(
                argmax_f32_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
                out_ids, (int32_t)0);
            if (err != cudaSuccess) return set_err(err, "apply_pen_argmax_merge1");
            err = barbatos_launch_pdl(
                sample_topkp_f32_pass2_part_kernel,
                dim3((uint32_t)kSplitChunks, (uint32_t)rows), dim3(256), 0, stream,
                (const float*)logits, vocab, (const SampleTopKpParams*)sample_params_dev);
            if (err != cudaSuccess) return set_err(err, "apply_pen_topkp_pass2_part");
            err = barbatos_launch_pdl(
                sample_topkp_f32_pass2_merge_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
                (const float*)logits, out_ids, vocab, (const SampleTopKpParams*)sample_params_dev);
            return set_err(err, "apply_pen_topkp_pass2_merge");
        }
        if (descs && token_ids_dev && token_counts_dev) {
            cudaError_t err = barbatos_launch_pdl(
                apply_penalties_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
                logits, vocab, descs, token_ids_dev, token_counts_dev);
            if (err != cudaSuccess) return set_err(err, "apply_pen_small");
        }
        return set_err(barbatos_launch_pdl(
            sample_topkp_f32_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
            (const float*)logits, out_ids, vocab, (const SampleTopKpParams*)sample_params_dev),
            "apply_pen_sample_topkp_small");
    }

    // Pure greedy argmax + penalties (sample_params_dev == nullptr)
    if (rows <= kSplitMaxRows && vocab >= kSplitMinVocab) {
        cudaError_t err = barbatos_launch_pdl(
            apply_penalties_and_argmax_part_f32_kernel,
            dim3((uint32_t)n_splits, (uint32_t)rows), dim3(256), 0, stream,
            logits, vocab, descs, token_ids_dev, token_counts_dev, (int32_t)0, n_splits);
        if (err != cudaSuccess) return set_err(err, "apply_pen_argmax_part_greedy");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3((uint32_t)rows), dim3(64), 0, stream,
            out_ids, (int32_t)1);
        return set_err(err, "apply_pen_argmax_merge_greedy");
    }
    return set_err(barbatos_launch_pdl(
        apply_penalties_and_argmax_single_cta_kernel, dim3((uint32_t)rows), dim3(256), 0, stream,
        logits, out_ids, vocab, descs, token_ids_dev, token_counts_dev),
        "apply_pen_argmax_single_cta");
}

int32_t barbatos_spec_reject_verify_f32(
    const float* verify_logits,
    const int32_t* draft_ids,
    const int32_t* draft_q_ids,
    const float* draft_q_probs,
    const int32_t* valid_drafts_dev,
    const void* sample_params_dev,
    int32_t batch,
    int32_t k_steps,
    int32_t vocab,
    int32_t* out_tokens,
    int32_t* out_keep_lens,
    void* stream
) {
    if (batch <= 0 || k_steps < 2 || vocab <= 0
        || !verify_logits || !draft_ids || !draft_q_ids || !draft_q_probs
        || !sample_params_dev || !out_tokens || !out_keep_lens) {
        return set_err(cudaErrorInvalidValue, "barbatos_spec_reject_verify_f32 invalid args");
    }
    const int64_t total_rows_64 = (int64_t)batch * (int64_t)k_steps;
    if (total_rows_64 <= 0 || total_rows_64 > kSplitMaxRows) {
        return set_err(cudaErrorInvalidValue, "barbatos_spec_reject_verify_f32 total_rows exceeds kSplitMaxRows");
    }
    const int32_t total_rows = (int32_t)total_rows_64;
    cudaError_t err = cudaSuccess;
    if (vocab >= kSplitMinVocab) {
        err = barbatos_launch_pdl(
            argmax_f32_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)total_rows), dim3(256), 0, stream,
            verify_logits, vocab, (int32_t)1);
        if (err != cudaSuccess) return set_err(err, "spec_reject_part1");
        err = barbatos_launch_pdl(
            argmax_f32_merge_kernel, dim3((uint32_t)total_rows), dim3(64), 0, stream,
            (int32_t*)nullptr, (int32_t)0);
        if (err != cudaSuccess) return set_err(err, "spec_reject_merge1");
        err = barbatos_launch_pdl(
            spec_reject_pass2_part_kernel, dim3((uint32_t)kSplitChunks, (uint32_t)total_rows), dim3(256), 0, stream,
            verify_logits, vocab, (const SampleTopKpParams*)sample_params_dev);
        if (err != cudaSuccess) return set_err(err, "spec_reject_pass2_part");
        err = barbatos_launch_pdl(
            spec_reject_row_kernel, dim3((uint32_t)total_rows), dim3(256), 0, stream,
            verify_logits, draft_ids, draft_q_ids, draft_q_probs,
            (const SampleTopKpParams*)sample_params_dev, k_steps, vocab);
        if (err != cudaSuccess) return set_err(err, "spec_reject_row");
    } else {
        err = barbatos_launch_pdl(
            spec_reject_single_cta_kernel, dim3((uint32_t)total_rows), dim3(256), 0, stream,
            verify_logits, draft_ids, draft_q_ids, draft_q_probs,
            (const SampleTopKpParams*)sample_params_dev, k_steps, vocab);
        if (err != cudaSuccess) return set_err(err, "spec_reject_single_cta");
    }
    const uint32_t merge_blocks = (uint32_t)((batch + 63) / 64);
    err = barbatos_launch_pdl(
        spec_reject_merge_lanes_kernel, dim3(merge_blocks), dim3(64), 0, stream,
        draft_ids, valid_drafts_dev, batch, k_steps, out_tokens, out_keep_lens);
    return set_err(err, "spec_reject_merge_lanes");
}

int32_t barbatos_spec_tree_accept_greedy_i32(
    const BarbatosQwen4TreeMeta* tree_meta,
    const int32_t* argmax_ids,
    int32_t* accepted_nodes_out,
    int32_t* accepted_tokens_out,
    int32_t* keep_len_out,
    void* stream
) {
    if (!tree_meta || !argmax_ids || !accepted_nodes_out || !accepted_tokens_out || !keep_len_out) {
        return set_err(cudaErrorInvalidValue, "spec_tree_accept_greedy_args");
    }
    cudaError_t err = barbatos_launch_pdl(
        spec_tree_accept_greedy_kernel, dim3(1), dim3(32), 0, stream,
        tree_meta, argmax_ids, accepted_nodes_out, accepted_tokens_out, keep_len_out);
    return set_err(err, "spec_tree_accept_greedy");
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
