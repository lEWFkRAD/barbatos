#include "kiln_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int kMaxMix = 6;
constexpr int kFullVisits = 8;

struct MixPtrs {
    const float* s[kMaxMix];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float tau_of(int p, float log_floor, float log_alpha) {
    return 1.0f + log_alpha * logf(fmaxf((float)(p + 1) / log_floor, 1.0f));
}

// Single-pass Block-attention residual mix:
// Reads each state vector ONCE to compute inv_rms AND all n_queries dot products (2 barriers instead of 23!).
__global__ void attnres_mix_kernel(
    MixPtrs st,
    int32_t n_states,
    const float* __restrict__ queries,
    int32_t n_queries,
    int32_t dim,
    float eps,
    float* __restrict__ out,
    int64_t out_stride
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[4][kMaxMix];
    __shared__ float red_ss[8];
    __shared__ float red_d[4][8];
    __shared__ float w_eff[4][kMaxMix];

    const float scale = rsqrtf((float)dim);

    // Single pass per state i: compute ss AND all q=0..n_queries-1 dots together!
    for (int i = 0; i < n_states; ++i) {
        const float* sp = st.s[i] + (size_t)r * dim;
        float ss = 0.0f;
        float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = tid; c < dim; c += blockDim.x) {
            float v = sp[c];
            ss = fmaf(v, v, ss);
            for (int q = 0; q < n_queries; ++q) {
                dq[q] = fmaf(queries[(size_t)q * dim + c], v, dq[q]);
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) red_ss[warp] = ss;
        for (int q = 0; q < n_queries; ++q) {
            float d = warp_sum(dq[q]);
            if (lane == 0) red_d[q][warp] = d;
        }
        __syncthreads();
        if (tid == 0) {
            float total_ss = 0.0f;
            for (int w = 0; w < n_warps; ++w) total_ss += red_ss[w];
            float inv = rsqrtf(total_ss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < n_queries; ++q) {
                float total_d = 0.0f;
                for (int w = 0; w < n_warps; ++w) total_d += red_d[q][w];
                s_dot[q][i] = total_d * inv * scale;
            }
        }
        __syncthreads();
    }

    // Compute all softmax weights once on thread 0
    if (tid == 0) {
        for (int q = 0; q < n_queries; ++q) {
            float m = -INFINITY;
            for (int i = 0; i < n_states; ++i) m = fmaxf(m, s_dot[q][i]);
            float den = 0.0f;
            float ex[kMaxMix];
            for (int i = 0; i < n_states; ++i) {
                ex[i] = expf(s_dot[q][i] - m);
                den += ex[i];
            }
            float inv_den = 1.0f / den;
            for (int i = 0; i < n_states; ++i) {
                w_eff[q][i] = (ex[i] * inv_den) * s_inv[i];
            }
        }
    }
    __syncthreads();

    // Weighted sum for all queries in one loop reading each st.s[i][c] once!
    for (int c = tid; c < dim; c += blockDim.x) {
        float sv[kMaxMix];
        for (int i = 0; i < n_states; ++i) {
            sv[i] = st.s[i][(size_t)r * dim + c];
        }
        for (int q = 0; q < n_queries; ++q) {
            float acc = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                acc = fmaf(w_eff[q][i], sv[i], acc);
            }
            out[(size_t)q * out_stride + (size_t)r * dim + c] = acc;
        }
    }
}

__global__ void ctrl_pair_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    float* __restrict__ pair_out,
    int32_t dim,
    float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    __shared__ float red[8];
    __shared__ float inv_d, inv_m;

    const float* dp = dest + (size_t)r * dim;
    const float* mp = msg + (size_t)r * dim;
    float sd = 0.0f, sm = 0.0f;
    for (int c = tid; c < dim; c += blockDim.x) {
        sd = fmaf(dp[c], dp[c], sd);
        sm = fmaf(mp[c], mp[c], sm);
    }
    sd = warp_sum(sd);
    if (lane == 0) red[warp] = sd;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += red[w];
        inv_d = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();

    sm = warp_sum(sm);
    if (lane == 0) red[warp] = sm;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < n_warps; ++w) t += red[w];
        inv_m = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();

    float* dst = pair_out + (size_t)r * (2 * dim);
    for (int c = tid; c < dim; c += blockDim.x) {
        dst[c] = dp[c] * inv_d;
        dst[dim + c] = mp[c] * inv_m;
    }
}

__global__ void ctrl_blend_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    const float* __restrict__ gain_out,
    const float* __restrict__ forget_out,
    float* __restrict__ out,
    int32_t total
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float f = tanhf(forget_out[idx]);
    float g = tanhf(gain_out[idx]);
    out[idx] = (1.0f - f) * dest[idx] + g * msg[idx];
}

// Fused loop-controller gain + forget BF16 GEMV + tanh blend:
// 128 threads = 16 groups of 8 lanes -> 16 channels/block -> 144 blocks saturating Blackwell SMs!
// Replaces 3 serial launches (gain + forget + blend) with ONE 100%-active fused launch!
__global__ void __launch_bounds__(128) ctrl_gain_forget_blend_bf16_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    const float* __restrict__ z_f32,
    const uint16_t* __restrict__ gain_bf16,
    const uint16_t* __restrict__ forget_bf16,
    float* __restrict__ out,
    int32_t dim,
    int32_t rank
) {
    __shared__ float sz[128];
    const int tid = threadIdx.x;
    const int r = blockIdx.y;
    const float* z_row = z_f32 + (size_t)r * rank;
    if (tid < rank) sz[tid] = z_row[tid];
    __syncthreads();

    const int grp = tid >> 3;   // 0..15
    const int sub = tid & 7;    // 0..7
    const int c = blockIdx.x * 16 + grp;
    if (c >= dim) return;

    float g_acc = 0.0f;
    float f_acc = 0.0f;
    const uint16_t* gw = gain_bf16 + (size_t)c * rank;
    const uint16_t* fw = forget_bf16 + (size_t)c * rank;

    if ((rank & 7) == 0 && (((uintptr_t)gw) & 15) == 0 && (((uintptr_t)fw) & 15) == 0) {
        const uint4* gv = reinterpret_cast<const uint4*>(gw);
        const uint4* fv = reinterpret_cast<const uint4*>(fw);
        const int n8 = rank >> 3;
        for (int i = sub; i < n8; i += 8) {
            const uint4 gu = gv[i];
            const uint4 fu = fv[i];
            const float* zp = sz + (i << 3);

            __nv_bfloat162 gb0, gb1, gb2, gb3, fb0, fb1, fb2, fb3;
            *reinterpret_cast<uint32_t*>(&gb0) = gu.x;
            *reinterpret_cast<uint32_t*>(&gb1) = gu.y;
            *reinterpret_cast<uint32_t*>(&gb2) = gu.z;
            *reinterpret_cast<uint32_t*>(&gb3) = gu.w;
            *reinterpret_cast<uint32_t*>(&fb0) = fu.x;
            *reinterpret_cast<uint32_t*>(&fb1) = fu.y;
            *reinterpret_cast<uint32_t*>(&fb2) = fu.z;
            *reinterpret_cast<uint32_t*>(&fb3) = fu.w;

            float2 g0 = __bfloat1622float2(gb0);
            float2 g1 = __bfloat1622float2(gb1);
            float2 g2 = __bfloat1622float2(gb2);
            float2 g3 = __bfloat1622float2(gb3);
            float2 f0 = __bfloat1622float2(fb0);
            float2 f1 = __bfloat1622float2(fb1);
            float2 f2 = __bfloat1622float2(fb2);
            float2 f3 = __bfloat1622float2(fb3);

            g_acc = fmaf(g0.x, zp[0], g_acc); g_acc = fmaf(g0.y, zp[1], g_acc);
            g_acc = fmaf(g1.x, zp[2], g_acc); g_acc = fmaf(g1.y, zp[3], g_acc);
            g_acc = fmaf(g2.x, zp[4], g_acc); g_acc = fmaf(g2.y, zp[5], g_acc);
            g_acc = fmaf(g3.x, zp[6], g_acc); g_acc = fmaf(g3.y, zp[7], g_acc);

            f_acc = fmaf(f0.x, zp[0], f_acc); f_acc = fmaf(f0.y, zp[1], f_acc);
            f_acc = fmaf(f1.x, zp[2], f_acc); f_acc = fmaf(f1.y, zp[3], f_acc);
            f_acc = fmaf(f2.x, zp[4], f_acc); f_acc = fmaf(f2.y, zp[5], f_acc);
            f_acc = fmaf(f3.x, zp[6], f_acc); f_acc = fmaf(f3.y, zp[7], f_acc);
        }
    } else {
        for (int k = sub; k < rank; k += 8) {
            __nv_bfloat16 gb, fb;
            *reinterpret_cast<uint16_t*>(&gb) = gw[k];
            *reinterpret_cast<uint16_t*>(&fb) = fw[k];
            float zv = sz[k];
            g_acc = fmaf(__bfloat162float(gb), zv, g_acc);
            f_acc = fmaf(__bfloat162float(fb), zv, f_acc);
        }
    }

    // Reduce within the 8-lane sub-group
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 1);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 1);

    if (sub == 0) {
        const size_t idx = (size_t)r * dim + c;
        const float f = tanhf(f_acc);
        const float g = tanhf(g_acc);
        out[idx] = (1.0f - f) * dest[idx] + g * msg[idx];
    }
}

// Prepares Q, R (clipped + optional log-scaled), and K, V (4-tap short conv + key clip / value RMSNorm)
// and writes K, V directly into SWA Ring or Paged Full-Attention FP8 Page Pool.
// One block per (row, kv_head g=0..7), 128 threads (4 warps: w0=K, w1=V, w2=Q0/Q1, w3=Q2+R0..2).
__global__ void attn_prep_and_store_kernel(
    const float* __restrict__ yq,
    const float* __restrict__ yr,
    const float* __restrict__ yk,
    const float* __restrict__ yv,
    const float* __restrict__ yk_taps,
    const float* __restrict__ yv_taps,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    const int32_t* __restrict__ pos,
    int32_t is_full,
    float qk_clip,
    float rel_clip,
    float log_floor,
    float log_alpha,
    float eps,
    uint8_t* __restrict__ swa_k_fp8,
    uint8_t* __restrict__ swa_v_fp8,
    int32_t swa_cap,
    uint8_t* __restrict__ fp8_page_pool,
    const uint32_t* __restrict__ page_ids,
    int32_t full_visit_idx,
    float* __restrict__ q_out,
    float* __restrict__ r_out
) {
    const int r = blockIdx.x;
    const int g = blockIdx.y; // 0..7
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pr = pos[r];
    constexpr int kKvDim = KILN_KV_HEADS * KILN_HEAD_DIM; // 1024

    if (w < 2) {
        // w == 0 -> K, w == 1 -> V
        const float* yall = w ? yv : yk;
        const float* ring = w ? v_ring : k_ring;
        const float* conv_w = w ? v_conv_w : k_conv_w;
        const float* dyn_taps = w ? yv_taps : yk_taps;
        const float inv_k = is_full ? (1.0f / 3.0f) : rsqrtf((float)KILN_CONV_LEN + 1.0f);

        float val[4];
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = g * KILN_HEAD_DIM + lane * 4 + u;
            float acc = 0.0f;
            float raw0 = 0.0f;
#pragma unroll
            for (int j = 0; j < KILN_CONV_LEN; ++j) {
                float x_in = 0.0f;
                if (r - j >= 0) {
                    x_in = yall[(size_t)(r - j) * kKvDim + c];
                } else {
                    int p_old = pr - j;
                    if (p_old >= 0) {
                        x_in = ring[(size_t)(p_old % KILN_CONV_RING) * kKvDim + c];
                    }
                }
                if (j == 0) raw0 = x_in;
                float t = conv_w[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1 - j)];
                if (is_full && dyn_taps) {
                    t += dyn_taps[(size_t)r * (KILN_KV_HEADS * KILN_CONV_LEN) + g * KILN_CONV_LEN + j];
                }
                acc = fmaf(t, x_in, acc);
            }
            val[u] = (acc + raw0) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
        ss = warp_sum(ss);
        float factor = (w == 0)
            ? fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f)
            : rsqrtf(ss / (float)KILN_HEAD_DIM + eps);

        uint8_t* dst_row = nullptr;
        if (!is_full) {
            int cell = pr % swa_cap;
            uint8_t* base = w ? swa_v_fp8 : swa_k_fp8;
            dst_row = base + ((size_t)cell * KILN_KV_HEADS + g) * KILN_HEAD_DIM;
        } else {
            uint32_t phys_page = page_ids[pr / KILN_PAGE_TOKENS];
            int tok_in_page = pr % KILN_PAGE_TOKENS;
            // Layout: [phys_page][8 full visits][2 (K=0,V=1)][16 tokens][8 kv_heads][128]
            size_t page_stride = (size_t)kFullVisits * 2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
            size_t visit_stride = (size_t)2 * KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
            size_t kv_stride = (size_t)KILN_PAGE_TOKENS * KILN_KV_HEADS * KILN_HEAD_DIM;
            dst_row = fp8_page_pool
                + (size_t)phys_page * page_stride
                + (size_t)full_visit_idx * visit_stride
                + (size_t)w * kv_stride
                + ((size_t)tok_in_page * KILN_KV_HEADS + g) * KILN_HEAD_DIM;
        }

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            __nv_fp8_e4m3 qfp8(val[u] * factor);
            dst_row[lane * 4 + u] = *reinterpret_cast<uint8_t*>(&qfp8);
        }
    } else {
        // Warps 2 & 3: Q heads (3*g + 0,1,2) and R heads
        const float tau = is_full ? tau_of(pr, log_floor, log_alpha) : 1.0f;
        const int h0 = g * 3 + (w == 2 ? 0 : 2);
        const int nh = (w == 2) ? 2 : 1;
        const float* yq_row = yq + (size_t)r * (KILN_Q_HEADS * KILN_HEAD_DIM);
        for (int k = 0; k < nh; ++k) {
            const int h = h0 + k;
            float qv[4];
            float ss = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                int c = lane * 4 + u;
                qv[u] = yq_row[h * KILN_HEAD_DIM + c] * q_clip_w[h * KILN_HEAD_DIM + c];
                ss = fmaf(qv[u], qv[u], ss);
            }
            ss = warp_sum(ss);
            float f = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
            float* dst = q_out + ((size_t)r * KILN_Q_HEADS + h) * KILN_HEAD_DIM;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                dst[lane * 4 + u] = qv[u] * f;
            }
        }
        if (w == 3) {
            const float* yr_row = yr + (size_t)r * (KILN_Q_HEADS * KILN_REL_LEN);
            for (int k = 0; k < 3; ++k) {
                const int h = g * 3 + k;
                float rv = (lane < KILN_REL_LEN)
                    ? yr_row[h * KILN_REL_LEN + lane] * r_clip_w[h * KILN_REL_LEN + lane]
                    : 0.0f;
                float rs = warp_sum(rv * rv);
                float fr = fminf(rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
                if (lane < KILN_REL_LEN) {
                    r_out[((size_t)r * KILN_Q_HEADS + h) * KILN_REL_LEN + lane] = rv * fr;
                }
            }
        }
    }
}

__global__ void ring_update_kernel(
    const float* __restrict__ src,
    float* __restrict__ ring,
    const int32_t* __restrict__ pos,
    int32_t rows,
    int32_t width
) {
    const int start = rows > KILN_CONV_RING ? (rows - KILN_CONV_RING) : 0;
    const int r = start + blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= width) return;
    int slot = pos[r] % KILN_CONV_RING;
    ring[(size_t)slot * width + c] = src[(size_t)r * width + c];
}

__global__ void post_conv_resid_kernel(
    const float* __restrict__ x,
    const float* __restrict__ taps,
    const float* __restrict__ ring,
    const float* __restrict__ resid,
    const int32_t* __restrict__ pos,
    float* __restrict__ out,
    int32_t rows,
    int32_t dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= dim || r >= rows) return;

    const int pr = pos[r];
    const float inv = rsqrtf((float)KILN_CONV_LEN + 1.0f);
    float acc = 0.0f;
    float x0 = x[(size_t)r * dim + c];
#pragma unroll
    for (int j = 0; j < KILN_CONV_LEN; ++j) {
        float xj = 0.0f;
        if (r - j >= 0) {
            xj = x[(size_t)(r - j) * dim + c];
        } else {
            int p_old = pr - j;
            if (p_old >= 0) {
                xj = ring[(size_t)(p_old % KILN_CONV_RING) * dim + c];
            }
        }
        float wj = taps[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1 - j)];
        acc = fmaf(wj, xj, acc);
    }
    float res = (acc + x0) * inv;
    if (resid) {
        res += resid[(size_t)r * dim + c];
    }
    out[(size_t)r * dim + c] = res;
}

__global__ void logit_softcap_kernel(float* __restrict__ logits, int32_t n, float cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    logits[idx] = cap * tanhf(logits[idx] / cap);
}

} // namespace

extern "C" {

int32_t kiln_attnres_mix(
    const float* const* state_ptrs_host,
    int32_t n_states,
    const float* queries,
    int32_t n_queries,
    int32_t rows,
    int32_t dim,
    float eps,
    float* out,
    int64_t out_stride,
    void* stream
) {
    if (rows <= 0 || n_states <= 0 || n_states > kMaxMix) return 0;
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    attnres_mix_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        mp, n_states, queries, n_queries, dim, eps, out, out_stride);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_pair_norm(
    const float* dest,
    const float* msg,
    float* pair_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    ctrl_pair_norm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(dest, msg, pair_out, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_blend(
    const float* dest,
    const float* msg,
    const float* gain_out,
    const float* forget_out,
    float* out,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    int32_t total = rows * dim;
    if (total <= 0) return 0;
    ctrl_blend_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        dest, msg, gain_out, forget_out, out, total);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_gain_forget_blend_bf16(
    const float* dest,
    const float* msg,
    const float* z_f32,
    const uint16_t* gain_bf16,
    const uint16_t* forget_bf16,
    float* out,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    dim3 grid((dim + 15) / 16, rows);
    ctrl_gain_forget_blend_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        dest, msg, z_f32, gain_bf16, forget_bf16, out, dim, rank);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_attn_prep_and_store(
    const float* yq,
    const float* yr,
    const float* yk,
    const float* yv,
    const float* yk_taps,
    const float* yv_taps,
    const float* k_conv_w,
    const float* v_conv_w,
    const float* q_clip_w,
    const float* r_clip_w,
    float* k_ring,
    float* v_ring,
    const int32_t* pos,
    int32_t rows,
    int32_t is_full,
    float qk_clip,
    float rel_clip,
    float log_floor,
    float log_alpha,
    float eps,
    uint8_t* swa_k_fp8,
    uint8_t* swa_v_fp8,
    int32_t swa_cap,
    uint8_t* fp8_page_pool,
    const uint32_t* page_ids,
    int32_t full_visit_idx,
    float* q_out,
    float* r_out,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_KV_HEADS);
    attn_prep_and_store_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
        k_ring, v_ring, pos, is_full, qk_clip, rel_clip, log_floor, log_alpha, eps,
        swa_k_fp8, swa_v_fp8, swa_cap, fp8_page_pool, page_ids, full_visit_idx, q_out, r_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    const int n_upd = rows < KILN_CONV_RING ? rows : KILN_CONV_RING;
    const int kv_dim = KILN_KV_HEADS * KILN_HEAD_DIM;
    dim3 rgrid((kv_dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(yk, k_ring, pos, rows, kv_dim);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(yv, v_ring, pos, rows, kv_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_post_conv_resid(
    const float* x,
    const float* taps,
    float* ring,
    const float* resid,
    const int32_t* pos,
    float* out,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid((dim + 255) / 256, rows);
    post_conv_resid_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x, taps, ring, resid, pos, out, rows, dim);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    const int n_upd = rows < KILN_CONV_RING ? rows : KILN_CONV_RING;
    dim3 rgrid((dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(x, ring, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_logit_softcap_f32(float* logits, int32_t n, float cap, void* stream) {
    if (n <= 0 || cap <= 0.0f) return 0;
    logit_softcap_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(logits, n, cap);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
