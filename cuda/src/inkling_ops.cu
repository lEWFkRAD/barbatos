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

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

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
    const int n4 = dim >> 2;

    // Single pass per state i using float4 vectorized loads!
    for (int i = 0; i < n_states; ++i) {
        const float4* sp4 = reinterpret_cast<const float4*>(st.s[i] + (size_t)r * dim);
        float ss = 0.0f;
        float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = tid; idx < n4; idx += blockDim.x) {
            float4 v = sp4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            for (int q = 0; q < n_queries; ++q) {
                float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * dim)[idx];
                dq[q] = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq[q]))));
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

    // Weighted sum for all queries with float4 loads/stores!
    for (int idx = tid; idx < n4; idx += blockDim.x) {
        float4 sv[kMaxMix];
        for (int i = 0; i < n_states; ++i) {
            sv[i] = reinterpret_cast<const float4*>(st.s[i] + (size_t)r * dim)[idx];
        }
        for (int q = 0; q < n_queries; ++q) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                float wi = w_eff[q][i];
                a0 = fmaf(wi, sv[i].x, a0);
                a1 = fmaf(wi, sv[i].y, a1);
                a2 = fmaf(wi, sv[i].z, a2);
                a3 = fmaf(wi, sv[i].w, a3);
            }
            reinterpret_cast<float4*>(out + (size_t)q * out_stride + (size_t)r * dim)[idx] = make_float4(a0, a1, a2, a3);
        }
    }
}

// Single-row super-kernel fusing attnres_mix + rmsnorm + in-register Q8_1 quantization (eliminates 24 launches!)
__global__ void __launch_bounds__(256) attnres_rmsnorm_q8_1row_kernel(
    MixPtrs st,
    int32_t n_states,
    const float* __restrict__ queries,
    int32_t n_queries,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    SmemQ8_1* __restrict__ q8_out_base,
    int32_t rows,
    int32_t dim,
    float eps
) {
    __shared__ float s_buf[2304];
    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[3][kMaxMix];
    __shared__ float red_ss[8];
    __shared__ float red_d[3][8];
    __shared__ float w_eff[3][kMaxMix];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)dim);
    const int n4 = dim >> 2;
    const int n_blocks = dim >> 5;
    const size_t row_off = (size_t)r * dim;

    for (int i = 0; i < n_states; ++i) {
        const float4* sp4 = reinterpret_cast<const float4*>(st.s[i] + row_off);
        float ss = 0.0f;
        float dq[3] = {0.0f, 0.0f, 0.0f};
        for (int idx = tid; idx < n4; idx += 256) {
            float4 v = sp4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            for (int q = 0; q < n_queries; ++q) {
                float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * dim)[idx];
                dq[q] = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq[q]))));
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
            for (int w = 0; w < 8; ++w) total_ss += red_ss[w];
            float inv = rsqrtf(total_ss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < n_queries; ++q) {
                float total_d = 0.0f;
                for (int w = 0; w < 8; ++w) total_d += red_d[q][w];
                s_dot[q][i] = total_d * inv * scale;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int q = 0; q < n_queries; ++q) {
            float m = -INFINITY;
            for (int i = 0; i < n_states; ++i) m = fmaxf(m, s_dot[q][i]);
            float den = 0.0f;
            float ex[kMaxMix];
            for (int i = 0; i < n_states; ++i) { ex[i] = expf(s_dot[q][i] - m); den += ex[i]; }
            float inv_den = 1.0f / den;
            for (int i = 0; i < n_states; ++i) w_eff[q][i] = (ex[i] * inv_den) * s_inv[i];
        }
    }
    __syncthreads();

    for (int q = 0; q < n_queries; ++q) {
        float ss_m = 0.0f;
        float4* sb4 = reinterpret_cast<float4*>(s_buf);
        for (int idx = tid; idx < n4; idx += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                float4 v = reinterpret_cast<const float4*>(st.s[i] + row_off)[idx];
                float wi = w_eff[q][i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            sb4[idx] = make_float4(a0, a1, a2, a3);
            ss_m = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_m))));
        }
        ss_m = warp_sum(ss_m);
        if (lane == 0) red_ss[warp] = ss_m;
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += red_ss[w];
            red_ss[0] = rsqrtf(tss / (float)dim + eps);
        }
        __syncthreads();
        const float inv_n = red_ss[0];
        const float* nw = (q == 0) ? w0 : (q == 1 ? w1 : w2);
        SmemQ8_1* qdst = q8_out_base + ((size_t)q * rows + r) * n_blocks;
        for (int b = warp; b < n_blocks; b += 8) {
            const int c = (b << 5) + lane;
            const float val = s_buf[c] * inv_n * nw[c];
            const float amax = warp_max(fabsf(val));
            const float d = amax / 127.0f;
            const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
            int32_t qi = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xFF;
            int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) qdst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (lane == 0) qdst[b].d = d;
        }
        __syncthreads();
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

// 3-way parallel ctrl_pair_norm (s=0,1,2 for Q,K,V in ONE launch, float4 loads, 1 barrier instead of 4!)
__global__ void __launch_bounds__(256) ctrl_pair_norm_3x_kernel(
    const float* __restrict__ dest_base,
    int32_t dest_is_distinct,
    const float* __restrict__ msg_base,
    float* __restrict__ pair_out_3x,
    int32_t rows,
    int32_t dim,
    float eps
) {
    const int r = blockIdx.x;
    const int s = blockIdx.y; // 0, 1, 2
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float red_d[8], red_m[8];
    __shared__ float inv_d, inv_m;

    const size_t slot_stride = (size_t)rows * dim;
    const float* dp = dest_base + (dest_is_distinct ? (size_t)s * slot_stride : 0) + (size_t)r * dim;
    const float* mp = msg_base + (size_t)s * slot_stride + (size_t)r * dim;

    float sd = 0.0f, sm = 0.0f;
    const int n4 = dim >> 2;
    const float4* d4 = reinterpret_cast<const float4*>(dp);
    const float4* m4 = reinterpret_cast<const float4*>(mp);
    for (int i = tid; i < n4; i += 256) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        sd = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, sd))));
        sm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, sm))));
    }
    sd = warp_sum(sd);
    sm = warp_sum(sm);
    if (lane == 0) { red_d[warp] = sd; red_m[warp] = sm; }
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; ++w) { td += red_d[w]; tm += red_m[w]; }
        inv_d = rsqrtf(td / (float)dim + eps);
        inv_m = rsqrtf(tm / (float)dim + eps);
    }
    __syncthreads();

    float* dst = pair_out_3x + (size_t)s * ((size_t)rows * 2 * dim) + (size_t)r * (2 * dim);
    float4* dst0 = reinterpret_cast<float4*>(dst);
    float4* dst1 = reinterpret_cast<float4*>(dst + dim);
    for (int i = tid; i < n4; i += 256) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        dst0[i] = make_float4(dv.x * inv_d, dv.y * inv_d, dv.z * inv_d, dv.w * inv_d);
        dst1[i] = make_float4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
    }
}

// 4-warp Split-K BF16 controller down projection (1 or 3 slots in parallel -> 192 blocks x 128 threads across 188 SMs!)
__global__ void __launch_bounds__(128) ctrl_down_bf16_kernel(
    const uint16_t* __restrict__ d0,
    const uint16_t* __restrict__ d1,
    const uint16_t* __restrict__ d2,
    const float* __restrict__ pair_in,
    float* __restrict__ z_out,
    int32_t rows,
    int32_t rank,
    int32_t in_dim
) {
    const int o = blockIdx.x; // 0..rank-1
    const int r = blockIdx.y;
    const int s = blockIdx.z; // 0..n_slots-1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* w = (s == 0) ? d0 : (s == 1 ? d1 : d2);
    const float* xp = pair_in + (size_t)s * ((size_t)rows * in_dim) + (size_t)r * in_dim;
    const uint16_t* w_row = w + (size_t)o * in_dim;

    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const float4* xv = reinterpret_cast<const float4*>(xp);
    const int n8 = in_dim >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 u = wv[i];
        const float4 x0 = __ldg(&xv[i * 2]);
        const float4 x1 = __ldg(&xv[i * 2 + 1]);
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<uint32_t*>(&b0) = u.x;
        *reinterpret_cast<uint32_t*>(&b1) = u.y;
        *reinterpret_cast<uint32_t*>(&b2) = u.z;
        *reinterpret_cast<uint32_t*>(&b3) = u.w;
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        float2 f2 = __bfloat1622float2(b2);
        float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, acc));
        acc = fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc));
        acc = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, acc));
        acc = fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc));
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        z_out[(size_t)s * ((size_t)rows * rank) + (size_t)r * rank + o] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// 8-Row Weight-Reuse Tiled BF16 controller down projection (reads BF16 down weights ONCE across up to 8 rows!)
__global__ void __launch_bounds__(128) ctrl_down_bf16_tile8_kernel(
    const uint16_t* __restrict__ d0,
    const uint16_t* __restrict__ d1,
    const uint16_t* __restrict__ d2,
    const float* __restrict__ pair_in,
    float* __restrict__ z_out,
    int32_t rows,
    int32_t rank,
    int32_t in_dim
) {
    const int o = blockIdx.x;
    const int r0 = blockIdx.y * 8;
    const int s = blockIdx.z;
    if (r0 >= rows) return;
    const int r_cnt = min(8, rows - r0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* w = (s == 0) ? d0 : (s == 1 ? d1 : d2);
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)o * in_dim);
    const float* slot_pair = pair_in + (size_t)s * ((size_t)rows * in_dim);
    const int n8 = in_dim >> 3;

    float acc[8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) acc[ri] = 0.0f;

    for (int i = tid; i < n8; i += 128) {
        const uint4 u = wv[i];
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<uint32_t*>(&b0) = u.x;
        *reinterpret_cast<uint32_t*>(&b1) = u.y;
        *reinterpret_cast<uint32_t*>(&b2) = u.z;
        *reinterpret_cast<uint32_t*>(&b3) = u.w;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < r_cnt) {
                const float4* xv = reinterpret_cast<const float4*>(slot_pair + (size_t)(r0 + ri) * in_dim);
                const float4 x0 = __ldg(&xv[i * 2]);
                const float4 x1 = __ldg(&xv[i * 2 + 1]);
                float a = acc[ri];
                a = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, a));
                a = fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a));
                a = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, a));
                a = fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a));
                acc[ri] = a;
            }
        }
    }
    __shared__ float sm[8][4];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (ri < r_cnt) {
            const float sum = warp_sum(acc[ri]);
            if (lane == 0) sm[ri][warp] = sum;
        }
    }
    __syncthreads();
    if (tid < r_cnt) {
        z_out[(size_t)s * ((size_t)rows * rank) + (size_t)(r0 + tid) * rank + o] =
            sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    }
}

// 3-way parallel fused gain+forget+blend (432 blocks across 188 SMs in ONE launch!)
__global__ void __launch_bounds__(128) ctrl_gfb_3x_bf16_kernel(
    const float* __restrict__ dest_base,
    int32_t dest_is_distinct,
    const float* __restrict__ msg_base,
    const float* __restrict__ z_3x,
    const uint16_t* __restrict__ g0, const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ g1, const uint16_t* __restrict__ f1,
    const uint16_t* __restrict__ g2, const uint16_t* __restrict__ f2,
    float* __restrict__ out_3x,
    int32_t rows,
    int32_t dim,
    int32_t rank
) {
    __shared__ float sz[128];
    const int tid = threadIdx.x;
    const int r = blockIdx.y;
    const int s = blockIdx.z; // 0, 1, 2
    const float* z_row = z_3x + (size_t)s * ((size_t)rows * rank) + (size_t)r * rank;
    if (tid < rank) sz[tid] = z_row[tid];
    __syncthreads();

    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int c = blockIdx.x * 16 + grp;
    if (c >= dim) return;

    const uint16_t* gw = ((s == 0) ? g0 : (s == 1 ? g1 : g2)) + (size_t)c * rank;
    const uint16_t* fw = ((s == 0) ? f0 : (s == 1 ? f1 : f2)) + (size_t)c * rank;
    const uint4* gv = reinterpret_cast<const uint4*>(gw);
    const uint4* fv = reinterpret_cast<const uint4*>(fw);
    const int n8 = rank >> 3;
    float g_acc = 0.0f, f_acc = 0.0f;
    for (int i = sub; i < n8; i += 8) {
        const uint4 gu = gv[i];
        const uint4 fu = fv[i];
        const float* zp = sz + (i << 3);
        __nv_bfloat162 gb0, gb1, gb2, gb3, fb0, fb1, fb2, fb3;
        *reinterpret_cast<uint32_t*>(&gb0) = gu.x; *reinterpret_cast<uint32_t*>(&gb1) = gu.y;
        *reinterpret_cast<uint32_t*>(&gb2) = gu.z; *reinterpret_cast<uint32_t*>(&gb3) = gu.w;
        *reinterpret_cast<uint32_t*>(&fb0) = fu.x; *reinterpret_cast<uint32_t*>(&fb1) = fu.y;
        *reinterpret_cast<uint32_t*>(&fb2) = fu.z; *reinterpret_cast<uint32_t*>(&fb3) = fu.w;
        float2 p0 = __bfloat1622float2(gb0), p1 = __bfloat1622float2(gb1);
        float2 p2 = __bfloat1622float2(gb2), p3 = __bfloat1622float2(gb3);
        float2 q0 = __bfloat1622float2(fb0), q1 = __bfloat1622float2(fb1);
        float2 q2 = __bfloat1622float2(fb2), q3 = __bfloat1622float2(fb3);
        g_acc = fmaf(p0.x, zp[0], fmaf(p0.y, zp[1], fmaf(p1.x, zp[2], fmaf(p1.y, zp[3], g_acc))));
        g_acc = fmaf(p2.x, zp[4], fmaf(p2.y, zp[5], fmaf(p3.x, zp[6], fmaf(p3.y, zp[7], g_acc))));
        f_acc = fmaf(q0.x, zp[0], fmaf(q0.y, zp[1], fmaf(q1.x, zp[2], fmaf(q1.y, zp[3], f_acc))));
        f_acc = fmaf(q2.x, zp[4], fmaf(q2.y, zp[5], fmaf(q3.x, zp[6], fmaf(q3.y, zp[7], f_acc))));
    }
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 1);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 1);

    if (sub == 0) {
        const size_t slot_stride = (size_t)rows * dim;
        const size_t dst_idx = (size_t)s * slot_stride + (size_t)r * dim + c;
        const size_t src_idx = (dest_is_distinct ? (size_t)s * slot_stride : 0) + (size_t)r * dim + c;
        out_3x[dst_idx] = (1.0f - tanhf(f_acc)) * dest_base[src_idx] + tanhf(g_acc) * msg_base[dst_idx];
    }
}

// 8-Row Weight-Reuse Tiled 3-way fused gain+forget+blend (reads BF16 gain+forget ONCE across up to 8 rows!)
__global__ void __launch_bounds__(128) ctrl_gfb_3x_bf16_tile8_kernel(
    const float* __restrict__ dest_base,
    int32_t dest_is_distinct,
    const float* __restrict__ msg_base,
    const float* __restrict__ z_3x,
    const uint16_t* __restrict__ g0, const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ g1, const uint16_t* __restrict__ f1,
    const uint16_t* __restrict__ g2, const uint16_t* __restrict__ f2,
    float* __restrict__ out_3x,
    int32_t rows,
    int32_t dim,
    int32_t rank
) {
    __shared__ float sz[8][64]; // 8 rows x rank(64) = 2 KiB
    const int tid = threadIdx.x;
    const int r0 = blockIdx.y * 8;
    const int s = blockIdx.z;
    if (r0 >= rows) return;
    const int r_cnt = min(8, rows - r0);

    const float* z_slot = z_3x + (size_t)s * ((size_t)rows * rank);
    const int total_z = r_cnt * rank;
    for (int idx = tid; idx < total_z; idx += 128) {
        const int ri = idx / rank;
        const int k = idx - ri * rank;
        sz[ri][k] = z_slot[(size_t)(r0 + ri) * rank + k];
    }
    __syncthreads();

    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int c = blockIdx.x * 16 + grp;
    if (c >= dim) return;

    const uint16_t* gw = ((s == 0) ? g0 : (s == 1 ? g1 : g2)) + (size_t)c * rank;
    const uint16_t* fw = ((s == 0) ? f0 : (s == 1 ? f1 : f2)) + (size_t)c * rank;
    const uint4* gv = reinterpret_cast<const uint4*>(gw);
    const uint4* fv = reinterpret_cast<const uint4*>(fw);
    const int n8 = rank >> 3;

    float g_acc[8], f_acc[8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) { g_acc[ri] = 0.0f; f_acc[ri] = 0.0f; }

    for (int i = sub; i < n8; i += 8) {
        const uint4 gu = gv[i];
        const uint4 fu = fv[i];
        __nv_bfloat162 gb0, gb1, gb2, gb3, fb0, fb1, fb2, fb3;
        *reinterpret_cast<uint32_t*>(&gb0) = gu.x; *reinterpret_cast<uint32_t*>(&gb1) = gu.y;
        *reinterpret_cast<uint32_t*>(&gb2) = gu.z; *reinterpret_cast<uint32_t*>(&gb3) = gu.w;
        *reinterpret_cast<uint32_t*>(&fb0) = fu.x; *reinterpret_cast<uint32_t*>(&fb1) = fu.y;
        *reinterpret_cast<uint32_t*>(&fb2) = fu.z; *reinterpret_cast<uint32_t*>(&fb3) = fu.w;
        const float2 p0 = __bfloat1622float2(gb0), p1 = __bfloat1622float2(gb1);
        const float2 p2 = __bfloat1622float2(gb2), p3 = __bfloat1622float2(gb3);
        const float2 q0 = __bfloat1622float2(fb0), q1 = __bfloat1622float2(fb1);
        const float2 q2 = __bfloat1622float2(fb2), q3 = __bfloat1622float2(fb3);
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < r_cnt) {
                const float* zp = &sz[ri][i << 3];
                g_acc[ri] = fmaf(p0.x, zp[0], fmaf(p0.y, zp[1], fmaf(p1.x, zp[2], fmaf(p1.y, zp[3], g_acc[ri]))));
                g_acc[ri] = fmaf(p2.x, zp[4], fmaf(p2.y, zp[5], fmaf(p3.x, zp[6], fmaf(p3.y, zp[7], g_acc[ri]))));
                f_acc[ri] = fmaf(q0.x, zp[0], fmaf(q0.y, zp[1], fmaf(q1.x, zp[2], fmaf(q1.y, zp[3], f_acc[ri]))));
                f_acc[ri] = fmaf(q2.x, zp[4], fmaf(q2.y, zp[5], fmaf(q3.x, zp[6], fmaf(q3.y, zp[7], f_acc[ri]))));
            }
        }
    }

    const size_t slot_stride = (size_t)rows * dim;
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (ri < r_cnt) {
            float ga = g_acc[ri];
            float fa = f_acc[ri];
            ga += __shfl_xor_sync(0xffffffffu, ga, 4);
            ga += __shfl_xor_sync(0xffffffffu, ga, 2);
            ga += __shfl_xor_sync(0xffffffffu, ga, 1);
            fa += __shfl_xor_sync(0xffffffffu, fa, 4);
            fa += __shfl_xor_sync(0xffffffffu, fa, 2);
            fa += __shfl_xor_sync(0xffffffffu, fa, 1);
            if (sub == 0) {
                const int r = r0 + ri;
                const size_t dst_idx = (size_t)s * slot_stride + (size_t)r * dim + c;
                const size_t src_idx = (dest_is_distinct ? (size_t)s * slot_stride : 0) + (size_t)r * dim + c;
                out_3x[dst_idx] = (1.0f - tanhf(fa)) * dest_base[src_idx] + tanhf(ga) * msg_base[dst_idx];
            }
        }
    }
}

// Multi-slot vectorized RMSNorm + fused in-register Q8_1 quantization (eliminates 96+ quantize launches/token!)
__global__ void __launch_bounds__(256) rmsnorm_multi_f32_kernel(
    const float* __restrict__ x_base,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    float* __restrict__ out_base,
    SmemQ8_1* __restrict__ q8_out_base,
    int32_t rows,
    int32_t dim,
    float eps
) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t slot_stride = (size_t)rows * dim;
    const float* src = x_base + (size_t)s * slot_stride + (size_t)r * dim;
    float* dst = out_base ? (out_base + (size_t)s * slot_stride + (size_t)r * dim) : nullptr;
    const float* w = (s == 0) ? w0 : (s == 1 ? w1 : w2);

    const int n4 = dim >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = s4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum(ss);
    __shared__ float red[8];
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int wi = 0; wi < 8; ++wi) t += red[wi];
        red[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];

    if (q8_out_base) {
        const int n_blocks = dim >> 5;
        SmemQ8_1* qdst = q8_out_base + ((size_t)s * rows + r) * n_blocks;
        for (int b = warp; b < n_blocks; b += 8) {
            const int c = (b << 5) + lane;
            const float val = src[c] * inv * w[c];
            if (dst) dst[c] = val;
            const float amax = warp_max(fabsf(val));
            const float d = amax / 127.0f;
            const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
            int32_t qi = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xFF;
            int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) qdst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (lane == 0) qdst[b].d = d;
        }
    } else if (dst) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < n4; i += 256) {
            float4 v = s4[i];
            float4 wv = w4[i];
            d4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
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
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    const uint64_t* __restrict__ k_ring_tbl,
    const uint64_t* __restrict__ v_ring_tbl,
    const uint64_t* __restrict__ swa_k_tbl,
    const uint64_t* __restrict__ swa_v_tbl,
    const int32_t* __restrict__ batch_slots,
    int32_t batch_page_stride,
    const int32_t* __restrict__ pos,
    int32_t is_full,
    int32_t inline_ring_upd,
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
    const bool indep_batch = (batch_slots != nullptr);

    const int slot = indep_batch ? batch_slots[r] : 0;
    if (indep_batch) {
        k_ring = reinterpret_cast<float*>(k_ring_tbl[slot]);
        v_ring = reinterpret_cast<float*>(v_ring_tbl[slot]);
        if (!is_full) {
            swa_k_fp8 = reinterpret_cast<uint8_t*>(swa_k_tbl[slot]);
            swa_v_fp8 = reinterpret_cast<uint8_t*>(swa_v_tbl[slot]);
        } else if (batch_page_stride > 0) {
            page_ids += (size_t)r * batch_page_stride;
        }
    }

    if (w < 2) {
        // w == 0 -> K, w == 1 -> V
        const float* yall = w ? yv : yk;
        float* ring = w ? v_ring : k_ring;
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
                if (j == 0 || (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j)))) {
                    x_in = yall[(size_t)(r - j) * kKvDim + c];
                } else {
                    int p_old = pr - j;
                    if (p_old >= 0) {
                        x_in = ring[(size_t)(p_old & (KILN_CONV_RING - 1)) * kKvDim + c];
                    }
                }
                if (j == 0) raw0 = x_in;
                float t = conv_w[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1 - j)];
                if (is_full && dyn_taps) {
                    t += dyn_taps[(size_t)r * (KILN_KV_HEADS * KILN_CONV_LEN) + g * KILN_CONV_LEN + j];
                }
                acc = fmaf(t, x_in, acc);
            }
            if (inline_ring_upd) {
                ring[(size_t)(pr & (KILN_CONV_RING - 1)) * kKvDim + c] = raw0;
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
    float* __restrict__ ring,
    const uint64_t* __restrict__ ring_tbl,
    const int32_t* __restrict__ batch_slots,
    const float* __restrict__ resid,
    const int32_t* __restrict__ pos,
    float* __restrict__ out,
    int32_t rows,
    int32_t dim,
    int32_t inline_ring_upd
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= dim || r >= rows) return;

    const bool indep_batch = (batch_slots != nullptr);
    const int slot = indep_batch ? batch_slots[r] : 0;
    if (indep_batch) {
        ring = reinterpret_cast<float*>(ring_tbl[slot]);
    }
    const int pr = pos[r];
    const float inv = rsqrtf((float)KILN_CONV_LEN + 1.0f);
    float acc = 0.0f;
    float x0 = x[(size_t)r * dim + c];
#pragma unroll
    for (int j = 0; j < KILN_CONV_LEN; ++j) {
        float xj = 0.0f;
        if (j == 0 || (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j)))) {
            xj = x[(size_t)(r - j) * dim + c];
        } else {
            int p_old = pr - j;
            if (p_old >= 0) {
                xj = ring[(size_t)(p_old & (KILN_CONV_RING - 1)) * dim + c];
            }
        }
        float wj = taps[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1 - j)];
        acc = fmaf(wj, xj, acc);
    }
    if (inline_ring_upd) {
        ring[(size_t)(pr & (KILN_CONV_RING - 1)) * dim + c] = x0;
    }
    float res = (acc + x0) * inv;
    if (resid) {
        res += resid[(size_t)r * dim + c];
    }
    out[(size_t)r * dim + c] = res;
}

// Multi-row super-kernel fusing msg_mix(2->4) + attn_mix(N->n_in) + ctrl_pair_norm_3x into ONE launch!
__global__ void __launch_bounds__(256) loop_pre_ctrl_1row_kernel(
    const float* __restrict__ bank0,
    const float* __restrict__ bank1,
    const float* __restrict__ msg_query,
    MixPtrs st,
    int32_t n_states,
    const float* __restrict__ attn_res_query,
    int32_t n_in,
    float* __restrict__ msgs_out,
    float* __restrict__ mix_out,
    float* __restrict__ pair_out_3x,
    int32_t rows,
    int32_t dim,
    float eps
) {
    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[4][kMaxMix];
    __shared__ float red_ss[8];
    __shared__ float red_d[4][8];
    __shared__ float w_eff[4][kMaxMix];
    __shared__ float inv_m[3];
    __shared__ float inv_d[3];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)dim);
    const int n4 = dim >> 2;
    const size_t row_off = (size_t)r * dim;
    const size_t slot_stride = (size_t)rows * dim;

    // 1. msg_mix: 2 states (bank0, bank1) -> 4 queries -> msgs_out[0..4] + inv_m[0..3]
    const float* banks[2] = {bank0 + row_off, bank1 + row_off};
    for (int i = 0; i < 2; ++i) {
        const float4* b4 = reinterpret_cast<const float4*>(banks[i]);
        float ss = 0.0f;
        float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = tid; idx < n4; idx += 256) {
            float4 v = b4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 qv = reinterpret_cast<const float4*>(msg_query + (size_t)q * dim)[idx];
                dq[q] = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq[q]))));
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) red_ss[warp] = ss;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float d = warp_sum(dq[q]);
            if (lane == 0) red_d[q][warp] = d;
        }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += red_ss[w];
            float inv = rsqrtf(tss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < 4; ++q) {
                float td = 0.0f;
                for (int w = 0; w < 8; ++w) td += red_d[q][w];
                s_dot[q][i] = td * inv * scale;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int q = 0; q < 4; ++q) {
            float m = fmaxf(s_dot[q][0], s_dot[q][1]);
            float e0 = expf(s_dot[q][0] - m), e1 = expf(s_dot[q][1] - m);
            float id = 1.0f / (e0 + e1);
            w_eff[q][0] = e0 * id * s_inv[0];
            w_eff[q][1] = e1 * id * s_inv[1];
        }
    }
    __syncthreads();

    float ss_m[3] = {0.0f, 0.0f, 0.0f};
    const float4* b0_4 = reinterpret_cast<const float4*>(banks[0]);
    const float4* b1_4 = reinterpret_cast<const float4*>(banks[1]);
    for (int idx = tid; idx < n4; idx += 256) {
        float4 v0 = b0_4[idx], v1 = b1_4[idx];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float w0 = w_eff[q][0], w1 = w_eff[q][1];
            float a0 = fmaf(w1, v1.x, w0 * v0.x);
            float a1 = fmaf(w1, v1.y, w0 * v0.y);
            float a2 = fmaf(w1, v1.z, w0 * v0.z);
            float a3 = fmaf(w1, v1.w, w0 * v0.w);
            reinterpret_cast<float4*>(msgs_out + (size_t)q * slot_stride + row_off)[idx] = make_float4(a0, a1, a2, a3);
            if (q < 3) ss_m[q] = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_m[q]))));
        }
    }
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        float s = warp_sum(ss_m[q]);
        if (lane == 0) red_d[q][warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < 3; ++q) {
            float t = 0.0f;
            for (int w = 0; w < 8; ++w) t += red_d[q][w];
            inv_m[q] = rsqrtf(t / (float)dim + eps);
        }
    }
    __syncthreads();

    // 2. attn_mix: n_states -> n_in queries -> mix_out[0..n_in] + inv_d[0..n_in]
    for (int i = 0; i < n_states; ++i) {
        const float4* sp4 = reinterpret_cast<const float4*>(st.s[i] + row_off);
        float ss = 0.0f;
        float dq[3] = {0.0f, 0.0f, 0.0f};
        for (int idx = tid; idx < n4; idx += 256) {
            float4 v = sp4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            for (int q = 0; q < n_in; ++q) {
                float4 qv = reinterpret_cast<const float4*>(attn_res_query + (size_t)q * dim)[idx];
                dq[q] = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq[q]))));
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) red_ss[warp] = ss;
        for (int q = 0; q < n_in; ++q) {
            float d = warp_sum(dq[q]);
            if (lane == 0) red_d[q][warp] = d;
        }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += red_ss[w];
            float inv = rsqrtf(tss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < n_in; ++q) {
                float td = 0.0f;
                for (int w = 0; w < 8; ++w) td += red_d[q][w];
                s_dot[q][i] = td * inv * scale;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int q = 0; q < n_in; ++q) {
            float m = -INFINITY;
            for (int i = 0; i < n_states; ++i) m = fmaxf(m, s_dot[q][i]);
            float den = 0.0f;
            float ex[kMaxMix];
            for (int i = 0; i < n_states; ++i) { ex[i] = expf(s_dot[q][i] - m); den += ex[i]; }
            float inv_den = 1.0f / den;
            for (int i = 0; i < n_states; ++i) w_eff[q][i] = (ex[i] * inv_den) * s_inv[i];
        }
    }
    __syncthreads();

    float ss_d[3] = {0.0f, 0.0f, 0.0f};
    for (int idx = tid; idx < n4; idx += 256) {
        float4 sv[kMaxMix];
        for (int i = 0; i < n_states; ++i) sv[i] = reinterpret_cast<const float4*>(st.s[i] + row_off)[idx];
        for (int q = 0; q < n_in; ++q) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                float wi = w_eff[q][i];
                a0 = fmaf(wi, sv[i].x, a0); a1 = fmaf(wi, sv[i].y, a1);
                a2 = fmaf(wi, sv[i].z, a2); a3 = fmaf(wi, sv[i].w, a3);
            }
            reinterpret_cast<float4*>(mix_out + (size_t)q * slot_stride + row_off)[idx] = make_float4(a0, a1, a2, a3);
            ss_d[q] = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_d[q]))));
        }
    }
    for (int q = 0; q < n_in; ++q) {
        float s = warp_sum(ss_d[q]);
        if (lane == 0) red_d[q][warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < n_in; ++q) {
            float t = 0.0f;
            for (int w = 0; w < 8; ++w) t += red_d[q][w];
            inv_d[q] = rsqrtf(t / (float)dim + eps);
        }
    }
    __syncthreads();

    // 3. ctrl_pair_norm_3x straight from L1-resident mix_out & msgs_out!
    const size_t pair_slot_stride = (size_t)rows * 2 * dim;
    const size_t pair_row_off = (size_t)r * (2 * dim);
    for (int idx = tid; idx < n4; idx += 256) {
        float4 d0 = reinterpret_cast<const float4*>(mix_out + row_off)[idx];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int si = (n_in > 1) ? s : 0;
            float4 dv = (si == 0) ? d0 : reinterpret_cast<const float4*>(mix_out + (size_t)si * slot_stride + row_off)[idx];
            float4 mv = reinterpret_cast<const float4*>(msgs_out + (size_t)s * slot_stride + row_off)[idx];
            float id = inv_d[si], im = inv_m[s];
            float* pbase = pair_out_3x + (size_t)s * pair_slot_stride + pair_row_off;
            reinterpret_cast<float4*>(pbase)[idx] = make_float4(dv.x * id, dv.y * id, dv.z * id, dv.w * id);
            reinterpret_cast<float4*>(pbase + dim)[idx] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
        }
    }
}

// Multi-row super-kernel fusing post_conv_resid + attnres_mix (+ rmsnorm OR ctrl_pair_norm)!
// Keeps resid[2304] hot in SMEM (9 KiB) -> collapses 3-4 launches into ONE across all 48 visits!
__global__ void __launch_bounds__(256) post_conv_attnres_rmsnorm_1row_kernel(
    const float* __restrict__ x,
    const float* __restrict__ taps,
    float* __restrict__ ring,
    const uint64_t* __restrict__ ring_tbl,
    const int32_t* __restrict__ batch_slots,
    const float* __restrict__ resid_add,
    const int32_t* __restrict__ pos,
    float* __restrict__ resid_out,
    MixPtrs prior_blocks,
    int32_t n_prior,
    const float* __restrict__ res_query,
    const float* __restrict__ norm_w,
    const float* __restrict__ msg3_for_pair,
    float* __restrict__ pair_out,
    float* __restrict__ final_out,
    int32_t inline_ring_upd,
    int32_t dim,
    float eps
) {
    __shared__ float s_res[2304];
    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[kMaxMix];
    __shared__ float red_ss[8];
    __shared__ float red_d[8];
    __shared__ float w_eff[kMaxMix];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool indep_batch = (batch_slots != nullptr);
    const int slot = indep_batch ? batch_slots[r] : 0;
    if (indep_batch) {
        ring = reinterpret_cast<float*>(ring_tbl[slot]);
    }
    const int pr = pos[r];
    const size_t row_off = (size_t)r * dim;
    const float inv_conv = rsqrtf((float)KILN_CONV_LEN + 1.0f);

    // Phase 1: post_conv_resid (+ inline ring update when rows == 1 or indep_batch) + resid ss & dot(query, resid)!
    float ss_res = 0.0f;
    float d_res = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        float x0 = x[row_off + c];
        float acc = taps[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1)] * x0;
#pragma unroll
        for (int j = 1; j < KILN_CONV_LEN; ++j) {
            float xj = 0.0f;
            if (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j))) {
                xj = x[(size_t)(r - j) * dim + c];
            } else {
                int p_old = pr - j;
                if (p_old >= 0) {
                    xj = ring[(size_t)(p_old & (KILN_CONV_RING - 1)) * dim + c];
                }
            }
            acc = fmaf(taps[c * KILN_CONV_LEN + (KILN_CONV_LEN - 1 - j)], xj, acc);
        }
        if (inline_ring_upd) {
            ring[(size_t)(pr & (KILN_CONV_RING - 1)) * dim + c] = x0;
        }
        float rval = (acc + x0) * inv_conv;
        if (resid_add) rval += resid_add[row_off + c];
        resid_out[row_off + c] = rval;
        s_res[c] = rval;
        ss_res = fmaf(rval, rval, ss_res);
        d_res = fmaf(res_query[c], rval, d_res);
    }

    const float scale = rsqrtf((float)dim);
    ss_res = warp_sum(ss_res);
    d_res = warp_sum(d_res);
    if (lane == 0) { red_ss[warp] = ss_res; red_d[warp] = d_res; }
    __syncthreads();
    if (tid == 0) {
        float tss = 0.0f, td = 0.0f;
        for (int w = 0; w < 8; ++w) { tss += red_ss[w]; td += red_d[w]; }
        float inv = rsqrtf(tss / (float)dim + eps);
        s_inv[n_prior] = inv;
        s_dot[n_prior] = td * inv * scale;
    }
    __syncthreads();

    // Phase 2: prior blocks inv_rms & dot(query, block)
    const int n4 = dim >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(res_query);
    for (int i = 0; i < n_prior; ++i) {
        const float4* s4 = reinterpret_cast<const float4*>(prior_blocks.s[i] + row_off);
        float ss = 0.0f, dq = 0.0f;
        for (int idx = tid; idx < n4; idx += 256) {
            float4 v = s4[idx];
            float4 qv = q4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            dq = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq))));
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        if (lane == 0) { red_ss[warp] = ss; red_d[warp] = dq; }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f, td = 0.0f;
            for (int w = 0; w < 8; ++w) { tss += red_ss[w]; td += red_d[w]; }
            float inv = rsqrtf(tss / (float)dim + eps);
            s_inv[i] = inv;
            s_dot[i] = td * inv * scale;
        }
        __syncthreads();
    }

    const int n_total = n_prior + 1;
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < n_total; ++i) m = fmaxf(m, s_dot[i]);
        float den = 0.0f;
        float ex[kMaxMix];
        for (int i = 0; i < n_total; ++i) { ex[i] = expf(s_dot[i] - m); den += ex[i]; }
        float inv_den = 1.0f / den;
        for (int i = 0; i < n_total; ++i) w_eff[i] = (ex[i] * inv_den) * s_inv[i];
    }
    __syncthreads();

    // Phase 3: weighted sum (+ fused RMSNorm OR fused ctrl_pair_norm!)
    if (!norm_w && !msg3_for_pair) {
        float4* dst4 = reinterpret_cast<float4*>(final_out + row_off);
        const float4* sr4 = reinterpret_cast<const float4*>(s_res);
        for (int idx = tid; idx < n4; idx += 256) {
            float4 rv = sr4[idx];
            float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                float4 v = reinterpret_cast<const float4*>(prior_blocks.s[i] + row_off)[idx];
                float wi = w_eff[i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            dst4[idx] = make_float4(a0, a1, a2, a3);
        }
    } else if (msg3_for_pair) {
        // Looped FFN path: write mix -> final_out AND compute ctrl_pair_norm(mix, msg3) -> pair_out in ONE kernel!
        float ss_d = 0.0f, ss_m = 0.0f;
        float4* sr4 = reinterpret_cast<float4*>(s_res);
        float4* dst4 = reinterpret_cast<float4*>(final_out + row_off);
        const float4* m4 = reinterpret_cast<const float4*>(msg3_for_pair + row_off);
        for (int idx = tid; idx < n4; idx += 256) {
            float4 rv = sr4[idx];
            float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                float4 v = reinterpret_cast<const float4*>(prior_blocks.s[i] + row_off)[idx];
                float wi = w_eff[i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            float4 mv = m4[idx];
            sr4[idx] = make_float4(a0, a1, a2, a3);
            dst4[idx] = make_float4(a0, a1, a2, a3);
            ss_d = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_d))));
            ss_m = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ss_m))));
        }
        ss_d = warp_sum(ss_d);
        ss_m = warp_sum(ss_m);
        if (lane == 0) { red_ss[warp] = ss_d; red_d[warp] = ss_m; }
        __syncthreads();
        if (tid == 0) {
            float td = 0.0f, tm = 0.0f;
            for (int w = 0; w < 8; ++w) { td += red_ss[w]; tm += red_d[w]; }
            red_ss[0] = rsqrtf(td / (float)dim + eps);
            red_d[0] = rsqrtf(tm / (float)dim + eps);
        }
        __syncthreads();
        const float inv_d = red_ss[0], inv_m = red_d[0];
        float* p_row = pair_out + (size_t)r * (2 * dim);
        float4* p0 = reinterpret_cast<float4*>(p_row);
        float4* p1 = reinterpret_cast<float4*>(p_row + dim);
        for (int idx = tid; idx < n4; idx += 256) {
            float4 dv = sr4[idx];
            float4 mv = m4[idx];
            p0[idx] = make_float4(dv.x * inv_d, dv.y * inv_d, dv.z * inv_d, dv.w * inv_d);
            p1[idx] = make_float4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
    } else {
        float ss_mix = 0.0f;
        float4* sr4 = reinterpret_cast<float4*>(s_res);
        for (int idx = tid; idx < n4; idx += 256) {
            float4 rv = sr4[idx];
            float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                float4 v = reinterpret_cast<const float4*>(prior_blocks.s[i] + row_off)[idx];
                float wi = w_eff[i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            sr4[idx] = make_float4(a0, a1, a2, a3);
            ss_mix = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_mix))));
        }
        ss_mix = warp_sum(ss_mix);
        if (lane == 0) red_ss[warp] = ss_mix;
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += red_ss[w];
            red_ss[0] = rsqrtf(tss / (float)dim + eps);
        }
        __syncthreads();
        const float inv_n = red_ss[0];
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* dst4 = reinterpret_cast<float4*>(final_out + row_off);
        for (int idx = tid; idx < n4; idx += 256) {
            float4 v = sr4[idx];
            float4 wv = nw4[idx];
            dst4[idx] = make_float4(v.x * inv_n * wv.x, v.y * inv_n * wv.y, v.z * inv_n * wv.z, v.w * inv_n * wv.w);
        }
    }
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
    if (rows >= 2 && rank <= 64) {
        dim3 grid((dim + 15) / 16, (rows + 7) / 8, 1);
        ctrl_gfb_3x_bf16_tile8_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            dest, 0, msg, z_f32,
            gain_bf16, forget_bf16, gain_bf16, forget_bf16, gain_bf16, forget_bf16,
            out, rows, dim, rank);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid((dim + 15) / 16, rows);
    ctrl_gain_forget_blend_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        dest, msg, z_f32, gain_bf16, forget_bf16, out, dim, rank);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_pair_norm_3x(
    const float* dest_base,
    int32_t dest_is_distinct,
    const float* msg_base,
    float* pair_out_3x,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, 3);
    ctrl_pair_norm_3x_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        dest_base, dest_is_distinct, msg_base, pair_out_3x, rows, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_down_bf16(
    const uint16_t* down0,
    const uint16_t* down1,
    const uint16_t* down2,
    const float* pair_in,
    float* z_out,
    int32_t n_slots,
    int32_t rows,
    int32_t rank,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || rank <= 0 || n_slots <= 0) return 0;
    if (rows >= 2) {
        dim3 grid(rank, (rows + 7) / 8, n_slots);
        ctrl_down_bf16_tile8_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid(rank, rows, n_slots);
    ctrl_down_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_ctrl_gfb_3x_bf16(
    const float* dest_base,
    int32_t dest_is_distinct,
    const float* msg_base,
    const float* z_3x,
    const uint16_t* g0, const uint16_t* f0,
    const uint16_t* g1, const uint16_t* f1,
    const uint16_t* g2, const uint16_t* f2,
    float* out_3x,
    int32_t rows,
    int32_t dim,
    int32_t rank,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    if (rows >= 2 && rank <= 64) {
        dim3 grid((dim + 15) / 16, (rows + 7) / 8, 3);
        ctrl_gfb_3x_bf16_tile8_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            dest_base, dest_is_distinct, msg_base, z_3x,
            g0, f0, g1, f1, g2, f2, out_3x, rows, dim, rank);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid((dim + 15) / 16, rows, 3);
    ctrl_gfb_3x_bf16_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        dest_base, dest_is_distinct, msg_base, z_3x,
        g0, f0, g1, f1, g2, f2, out_3x, rows, dim, rank);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_rmsnorm_multi_f32(
    const float* x_base,
    const float* w0,
    const float* w1,
    const float* w2,
    float* out_base,
    void* q8_1_out_base,
    int32_t n_slots,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_slots <= 0) return 0;
    dim3 grid(rows, n_slots);
    rmsnorm_multi_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x_base, w0, w1, w2, out_base, (SmemQ8_1*)q8_1_out_base, rows, dim, eps);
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
    const int32_t inline_upd = (rows == 1) ? 1 : 0;
    attn_prep_and_store_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
        k_ring, v_ring, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        pos, is_full, inline_upd, qk_clip, rel_clip, log_floor, log_alpha, eps,
        swa_k_fp8, swa_v_fp8, swa_cap, fp8_page_pool, page_ids, full_visit_idx, q_out, r_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || inline_upd) return (int32_t)err;

    const int n_upd = rows < KILN_CONV_RING ? rows : KILN_CONV_RING;
    const int kv_dim = KILN_KV_HEADS * KILN_HEAD_DIM;
    dim3 rgrid((kv_dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(yk, k_ring, pos, rows, kv_dim);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(yv, v_ring, pos, rows, kv_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_attn_prep_and_store_batch(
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
    const uint64_t* k_ring_tbl,
    const uint64_t* v_ring_tbl,
    const uint64_t* swa_k_tbl,
    const uint64_t* swa_v_tbl,
    const int32_t* batch_slots,
    int32_t batch_page_stride,
    const int32_t* pos,
    int32_t rows,
    int32_t is_full,
    float qk_clip,
    float rel_clip,
    float log_floor,
    float log_alpha,
    float eps,
    int32_t swa_cap,
    uint8_t* fp8_page_pool,
    const uint32_t* batch_page_ids,
    int32_t full_visit_idx,
    float* q_out,
    float* r_out,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, KILN_KV_HEADS);
    attn_prep_and_store_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
        nullptr, nullptr, k_ring_tbl, v_ring_tbl, swa_k_tbl, swa_v_tbl, batch_slots, batch_page_stride,
        pos, is_full, 1, qk_clip, rel_clip, log_floor, log_alpha, eps,
        nullptr, nullptr, swa_cap, fp8_page_pool, batch_page_ids, full_visit_idx, q_out, r_out);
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
    const int32_t inline_upd = (rows == 1) ? 1 : 0;
    dim3 grid((dim + 255) / 256, rows);
    post_conv_resid_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x, taps, ring, nullptr, nullptr, resid, pos, out, rows, dim, inline_upd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || inline_upd) return (int32_t)err;

    const int n_upd = rows < KILN_CONV_RING ? rows : KILN_CONV_RING;
    dim3 rgrid((dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(x, ring, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_post_conv_resid_batch(
    const float* x,
    const float* taps,
    const uint64_t* ring_tbl,
    const int32_t* batch_slots,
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
        x, taps, nullptr, ring_tbl, batch_slots, resid, pos, out, rows, dim, 1);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_attnres_rmsnorm_q8_1row(
    const float* const* state_ptrs_host,
    int32_t n_states,
    const float* queries,
    int32_t n_queries,
    const float* w0,
    const float* w1,
    const float* w2,
    void* q8_1_out_base,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_states <= 0 || n_states > kMaxMix || n_queries <= 0 || n_queries > 3) return 0;
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    attnres_rmsnorm_q8_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        mp, n_states, queries, n_queries, w0, w1, w2, (SmemQ8_1*)q8_1_out_base, rows, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_loop_pre_ctrl_1row(
    const float* bank0,
    const float* bank1,
    const float* msg_query,
    const float* const* state_ptrs_host,
    int32_t n_states,
    const float* attn_res_query,
    int32_t n_in,
    float* msgs_out,
    float* mix_out,
    float* pair_out_3x,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0 || n_states <= 0 || n_states > kMaxMix) return 0;
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    loop_pre_ctrl_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        bank0, bank1, msg_query, mp, n_states, attn_res_query, n_in,
        msgs_out, mix_out, pair_out_3x, rows, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_post_conv_attnres_rmsnorm_1row(
    const float* x,
    const float* taps,
    float* ring,
    const float* resid_add,
    const int32_t* pos,
    float* resid_out,
    const float* const* prior_block_ptrs_host,
    int32_t n_prior_blocks,
    const float* res_query,
    const float* norm_w,
    const float* msg3_for_pair,
    float* pair_out,
    float* final_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    MixPtrs mp{};
    for (int i = 0; i < n_prior_blocks; ++i) mp.s[i] = prior_block_ptrs_host[i];
    const int32_t inline_upd = (rows == 1) ? 1 : 0;
    post_conv_attnres_rmsnorm_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        x, taps, ring, nullptr, nullptr, resid_add, pos, resid_out, mp, n_prior_blocks, res_query, norm_w,
        msg3_for_pair, pair_out, final_out, inline_upd, dim, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || inline_upd) return (int32_t)err;
    const int n_upd = rows < KILN_CONV_RING ? rows : KILN_CONV_RING;
    dim3 rgrid((dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(x, ring, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_post_conv_attnres_rmsnorm_batch(
    const float* x,
    const float* taps,
    const uint64_t* ring_tbl,
    const int32_t* batch_slots,
    const float* resid_add,
    const int32_t* pos,
    float* resid_out,
    const float* const* prior_block_ptrs_host,
    int32_t n_prior_blocks,
    const float* res_query,
    const float* norm_w,
    const float* msg3_for_pair,
    float* pair_out,
    float* final_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    MixPtrs mp{};
    for (int i = 0; i < n_prior_blocks; ++i) mp.s[i] = prior_block_ptrs_host[i];
    post_conv_attnres_rmsnorm_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        x, taps, nullptr, ring_tbl, batch_slots, resid_add, pos, resid_out, mp, n_prior_blocks,
        res_query, norm_w, msg3_for_pair, pair_out, final_out, 1, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_logit_softcap_f32(float* logits, int32_t n, float cap, void* stream) {
    if (n <= 0 || cap <= 0.0f) return 0;
    logit_softcap_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(logits, n, cap);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
