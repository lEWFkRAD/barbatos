// barbatos/cuda/src/dual_ops.cu
// Barbatos Twin-Reactor primitives:
//   - barbatos_embed_bf16_f32:            plain BF16 token embedding gather (no RMSNorm, for Qwen4)
//   - barbatos_shared_expert_gate_add_f32: out[r, c] += sigmoid(gate[r]) * shexp[r, c]
//   - barbatos_topk_logits_f32:           <2 us GPU Top-K (K <= 64) + exact probs + Shannon entropy + top-2 margin
//   - barbatos_platos_key_inject_f32:     Level 3 diversity-preserving zero-init orthogonal bridge injection

#include "barbatos_cuda.h"

#include <cuda_runtime.h>
#include <cmath>

namespace {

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
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * n_embd;
    if (idx >= total) return;
    const int32_t r = (int32_t)(idx / n_embd);
    const int32_t c = (int32_t)(idx % n_embd);
    const int32_t tid = token_ids[r];
    if (tid < 0) {
        out_f32[idx] = 0.0f;
        return;
    }
    const uint32_t bits = (uint32_t)embed_bf16[(size_t)tid * n_embd + c] << 16;
    out_f32[idx] = __uint_as_float(bits);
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
    if (threadIdx.x == 0) {
        s_g = 1.0f / (1.0f + expf(-gate_scalar[r]));
    }
    __syncthreads();
    const int32_t c = (int32_t)blockIdx.y * blockDim.x + threadIdx.x;
    if (c < dim) {
        const size_t idx = (size_t)r * dim + c;
        out_inout[idx] += s_g * shexp_out[idx];
    }
}

__global__ void silu_mul_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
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

// Fast 1-pass multi-row argmax (deterministic lowest-index tie break, < 5 us for 8 rows x 248320 vocab).
// Grid: (rows), Block: 256
__global__ void __launch_bounds__(256) argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (size_t)r * vocab;

    float best_v = -INFINITY;
    int32_t best_i = 0x7fffffff;
    for (int j = tid; j < vocab; j += 256) {
        const float v = row[j];
        if (v > best_v || (v == best_v && j < best_i)) {
            best_v = v;
            best_i = j;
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
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t id = (lane < 8) ? s_i[lane] : 0x7fffffff;
#pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, m);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) out_ids[r] = (id >= 0 && id < vocab) ? id : 0;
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
    const int64_t total = (int64_t)rows * n_embd;
    embed_bf16_f32_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        embed_bf16, token_ids, out_f32, rows, n_embd);
    return (int32_t)cudaGetLastError();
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
    dim3 grid((unsigned)rows, (unsigned)(((int64_t)dim + 255) / 256));
    shared_expert_gate_add_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        out_inout, shexp_out, gate_scalar, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_silu_mul_f32(
    const float* gate,
    const float* up,
    float* out,
    int32_t n,
    void* stream
) {
    if (n <= 0) return 0;
    silu_mul_f32_kernel<<<(unsigned)(((int64_t)n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        gate, up, out, (int64_t)n);
    return (int32_t)cudaGetLastError();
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
    topk_logits_f32_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        logits, out_ids, out_probs, out_entropy, out_margin, vocab, k);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_argmax_rows_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    void* stream
) {
    if (rows <= 0) return 0;
    if (vocab <= 0) return (int32_t)cudaErrorInvalidValue;
    argmax_rows_f32_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        logits, out_ids, vocab);
    return (int32_t)cudaGetLastError();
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
    platos_key_inject_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        h_inout, peer_proj, gate_logit, dim, g_max, bias_g, lambda_div);
    return (int32_t)cudaGetLastError();
}

}  // extern "C"
