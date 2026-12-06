#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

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

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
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

// Multi-row super-kernel fusing attnres_mix + rmsnorm + in-register Q8_1 quantization (0B stack, 2 barriers!)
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
    __shared__ const float* sh_s[kMaxMix];
    __shared__ float red_ss[kMaxMix][8];
    __shared__ float red_d[3][kMaxMix][8];
    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[3][kMaxMix];
    __shared__ float w_eff[3][kMaxMix];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float)dim);
    const int n4 = dim >> 2;
    const int n_blocks = dim >> 5;
    const size_t row_off = (size_t)r * dim;

    if (tid == 0) {
        sh_s[0] = st.s[0]; sh_s[1] = st.s[1]; sh_s[2] = st.s[2];
        sh_s[3] = st.s[3]; sh_s[4] = st.s[4]; sh_s[5] = st.s[5];
    }
    __syncthreads();
    barbatos_pdl_wait();

    for (int i = 0; i < n_states; ++i) {
        const float4* sp4 = reinterpret_cast<const float4*>(sh_s[i] + row_off);
        float ss = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 v = sp4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            {
                const float4 qv = reinterpret_cast<const float4*>(queries)[idx];
                dq0 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq0))));
            }
            if (n_queries > 1) {
                const float4 qv = reinterpret_cast<const float4*>(queries + dim)[idx];
                dq1 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq1))));
            }
            if (n_queries > 2) {
                const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)2 * dim)[idx];
                dq2 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq2))));
            }
        }
        ss = warp_sum(ss);
        dq0 = warp_sum(dq0);
        if (n_queries > 1) dq1 = warp_sum(dq1);
        if (n_queries > 2) dq2 = warp_sum(dq2);
        if (lane == 0) {
            red_ss[i][warp] = ss;
            red_d[0][i][warp] = dq0;
            if (n_queries > 1) red_d[1][i][warp] = dq1;
            if (n_queries > 2) red_d[2][i][warp] = dq2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < n_states; ++i) {
            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total_ss += red_ss[i][w];
            const float inv = rsqrtf(total_ss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < n_queries; ++q) {
                float total_d = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) total_d += red_d[q][i][w];
                s_dot[q][i] = total_d * inv * scale;
            }
        }
        for (int q = 0; q < n_queries; ++q) {
            float m = -INFINITY;
            for (int i = 0; i < n_states; ++i) m = fmaxf(m, s_dot[q][i]);
            float den = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                const float e = __expf(s_dot[q][i] - m);
                w_eff[q][i] = e * s_inv[i];
                den += e;
            }
            const float inv_den = 1.0f / den;
            for (int i = 0; i < n_states; ++i) w_eff[q][i] *= inv_den;
        }
    }
    __syncthreads();

    for (int q = 0; q < n_queries; ++q) {
        float ss_m = 0.0f;
        float4* sb4 = reinterpret_cast<float4*>(s_buf);
        for (int idx = tid; idx < n4; idx += 256) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                const float4 v = reinterpret_cast<const float4*>(sh_s[i] + row_off)[idx];
                const float wi = w_eff[q][i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            sb4[idx] = make_float4(a0, a1, a2, a3);
            ss_m = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_m))));
        }
        ss_m = warp_sum(ss_m);
        if (lane == 0) red_ss[0][warp] = ss_m;
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tss += red_ss[0][w];
            red_ss[0][0] = rsqrtf(tss / (float)dim + eps);
        }
        __syncthreads();
        const float inv_n = red_ss[0][0];
        const float* nw = (q == 0) ? w0 : (q == 1 ? w1 : w2);
        SmemQ8_1* qdst = q8_out_base + ((size_t)q * rows + r) * n_blocks;
        if (q == n_queries - 1) barbatos_pdl_launch_dependents();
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
    int64_t total
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float f = fast_tanh(forget_out[idx]);
    float g = fast_tanh(gain_out[idx]);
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
    barbatos_pdl_wait();
    const float* z_coh = barbatos_pdl_coherent(z_row);
    if (tid < rank) sz[tid] = z_coh[tid];
    __syncthreads();

    const int grp = tid >> 3;   // 0..15
    const int sub = tid & 7;    // 0..7
    const int c = blockIdx.x * 16 + grp;

    float g_acc = 0.0f;
    float f_acc = 0.0f;
    if (c < dim) {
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
    }

    // Reduce within the 8-lane sub-group (all 32 warp lanes active!)
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 1);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 1);

    barbatos_pdl_launch_dependents();
    if (c < dim && sub == 0) {
        const size_t idx = (size_t)r * dim + c;
        const float f = fast_tanh(f_acc);
        const float g = fast_tanh(g_acc);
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

    const bool vec8 = ((in_dim & 7) == 0) && ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)xp) & 15u) == 0u);
    float acc = 0.0f;
    if (vec8) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const int n8 = in_dim >> 3;
        const float4* xv = nullptr;
        for (int i = tid; i < n8; i += 128) {
            const uint4 u = wv[i];
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<uint32_t*>(&b0) = u.x;
            *reinterpret_cast<uint32_t*>(&b1) = u.y;
            *reinterpret_cast<uint32_t*>(&b2) = u.z;
            *reinterpret_cast<uint32_t*>(&b3) = u.w;
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2);
            float2 f3 = __bfloat1622float2(b3);
            if (i == tid) {
                barbatos_pdl_wait();
                xv = reinterpret_cast<const float4*>(barbatos_pdl_coherent(xp));
            }
            const float4 x0 = xv[i * 2];
            const float4 x1 = xv[i * 2 + 1];
            acc = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, acc));
            acc = fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, acc));
            acc = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, acc));
            acc = fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, acc));
        }
        if (tid >= n8) barbatos_pdl_wait();
    } else {
        barbatos_pdl_wait();
        const float* xc = barbatos_pdl_coherent(xp);
        for (int k = tid; k < in_dim; k += 128) {
            __nv_bfloat16 b;
            *reinterpret_cast<uint16_t*>(&b) = w_row[k];
            acc = fmaf(__bfloat162float(b), xc[k], acc);
        }
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    barbatos_pdl_launch_dependents();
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
    const uint16_t* w_row = w + (size_t)o * in_dim;
    const float* slot_pair = pair_in + (size_t)s * ((size_t)rows * in_dim);
    const bool vec8 = ((in_dim & 7) == 0) && ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)slot_pair) & 15u) == 0u);

    float acc[8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) acc[ri] = 0.0f;

    if (vec8) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const int n8 = in_dim >> 3;
        const float* sp_coh = nullptr;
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
            if (i == tid) {
                barbatos_pdl_wait();
                sp_coh = barbatos_pdl_coherent(slot_pair);
            }
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < r_cnt) {
                    const float4* xv = reinterpret_cast<const float4*>(sp_coh + (size_t)(r0 + ri) * in_dim);
                    const float4 x0 = xv[i * 2];
                    const float4 x1 = xv[i * 2 + 1];
                    float a = acc[ri];
                    a = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, a));
                    a = fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a));
                    a = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, a));
                    a = fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a));
                    acc[ri] = a;
                }
            }
        }
        if (tid >= n8) barbatos_pdl_wait();
    } else {
        barbatos_pdl_wait();
        const float* sp_coh = barbatos_pdl_coherent(slot_pair);
        for (int k = tid; k < in_dim; k += 128) {
            __nv_bfloat16 b;
            *reinterpret_cast<uint16_t*>(&b) = w_row[k];
            const float wf = __bfloat162float(b);
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < r_cnt) acc[ri] = fmaf(wf, sp_coh[(size_t)(r0 + ri) * in_dim + k], acc[ri]);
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
    barbatos_pdl_launch_dependents();
    if (tid < r_cnt) {
        z_out[(size_t)s * ((size_t)rows * rank) + (size_t)(r0 + tid) * rank + o] =
            sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    }
}

// 4-Row Weight-Reuse Tiled BF16 controller down projection (high-occupancy 128-CTA path for FFN n_slots=1!)
__global__ void __launch_bounds__(128) ctrl_down_bf16_tile4_kernel(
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
    const int r0 = blockIdx.y * 4;
    const int s = blockIdx.z;
    if (r0 >= rows) return;
    const int r_cnt = min(4, rows - r0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* w = (s == 0) ? d0 : (s == 1 ? d1 : d2);
    const uint16_t* w_row = w + (size_t)o * in_dim;
    const float* slot_pair = pair_in + (size_t)s * ((size_t)rows * in_dim);
    const bool vec8 = ((in_dim & 7) == 0) && ((((uintptr_t)w_row) & 15u) == 0u) && ((((uintptr_t)slot_pair) & 15u) == 0u);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (vec8) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const int n8 = in_dim >> 3;
        const float4* p0 = nullptr;
        const float4* p1 = nullptr;
        const float4* p2 = nullptr;
        const float4* p3 = nullptr;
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
            if (i == tid) {
                barbatos_pdl_wait();
                const float* sp_coh = barbatos_pdl_coherent(slot_pair);
                p0 = reinterpret_cast<const float4*>(sp_coh + (size_t)r0 * in_dim);
                p1 = (r_cnt > 1) ? reinterpret_cast<const float4*>(sp_coh + (size_t)(r0 + 1) * in_dim) : p0;
                p2 = (r_cnt > 2) ? reinterpret_cast<const float4*>(sp_coh + (size_t)(r0 + 2) * in_dim) : p0;
                p3 = (r_cnt > 3) ? reinterpret_cast<const float4*>(sp_coh + (size_t)(r0 + 3) * in_dim) : p0;
            }
            const int i2 = i << 1;
            {
                const float4 x0 = p0[i2], x1 = p0[i2 + 1];
                a0 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a0))));
                a0 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a0))));
            }
            if (r_cnt > 1) {
                const float4 x0 = p1[i2], x1 = p1[i2 + 1];
                a1 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a1))));
                a1 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a1))));
            }
            if (r_cnt > 2) {
                const float4 x0 = p2[i2], x1 = p2[i2 + 1];
                a2 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a2))));
                a2 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a2))));
            }
            if (r_cnt > 3) {
                const float4 x0 = p3[i2], x1 = p3[i2 + 1];
                a3 = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, fmaf(f1.y, x0.w, a3))));
                a3 = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, a3))));
            }
        }
        if (tid >= n8) barbatos_pdl_wait();
    } else {
        barbatos_pdl_wait();
        const float* sp_coh = barbatos_pdl_coherent(slot_pair);
        for (int k = tid; k < in_dim; k += 128) {
            __nv_bfloat16 b;
            *reinterpret_cast<uint16_t*>(&b) = w_row[k];
            const float wf = __bfloat162float(b);
            a0 = fmaf(wf, sp_coh[(size_t)r0 * in_dim + k], a0);
            if (r_cnt > 1) a1 = fmaf(wf, sp_coh[(size_t)(r0 + 1) * in_dim + k], a1);
            if (r_cnt > 2) a2 = fmaf(wf, sp_coh[(size_t)(r0 + 2) * in_dim + k], a2);
            if (r_cnt > 3) a3 = fmaf(wf, sp_coh[(size_t)(r0 + 3) * in_dim + k], a3);
        }
    }
    __shared__ float sm[4][4];
    a0 = warp_sum(a0); if (lane == 0) sm[0][warp] = a0;
    if (r_cnt > 1) { a1 = warp_sum(a1); if (lane == 0) sm[1][warp] = a1; }
    if (r_cnt > 2) { a2 = warp_sum(a2); if (lane == 0) sm[2][warp] = a2; }
    if (r_cnt > 3) { a3 = warp_sum(a3); if (lane == 0) sm[3][warp] = a3; }
    __syncthreads();
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_wait();
    const float* z_coh = barbatos_pdl_coherent(z_row);
    if (tid < rank) sz[tid] = z_coh[tid];
    __syncthreads();

    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int c = blockIdx.x * 16 + grp;

    float g_acc = 0.0f, f_acc = 0.0f;
    if (c < dim) {
        const uint16_t* gw = ((s == 0) ? g0 : (s == 1 ? g1 : g2)) + (size_t)c * rank;
        const uint16_t* fw = ((s == 0) ? f0 : (s == 1 ? f1 : f2)) + (size_t)c * rank;
        if ((rank & 7) == 0 && (((uintptr_t)gw) & 15u) == 0u && (((uintptr_t)fw) & 15u) == 0u) {
            const uint4* gv = reinterpret_cast<const uint4*>(gw);
            const uint4* fv = reinterpret_cast<const uint4*>(fw);
            const int n8 = rank >> 3;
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
        } else {
            for (int k = sub; k < rank; k += 8) {
                __nv_bfloat16 gb, fb;
                *reinterpret_cast<uint16_t*>(&gb) = gw[k];
                *reinterpret_cast<uint16_t*>(&fb) = fw[k];
                const float zv = sz[k];
                g_acc = fmaf(__bfloat162float(gb), zv, g_acc);
                f_acc = fmaf(__bfloat162float(fb), zv, f_acc);
            }
        }
    }
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 4);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 2);
    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, 1);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 4);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 2);
    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, 1);

    barbatos_pdl_launch_dependents();
    if (c < dim && sub == 0) {
        const size_t slot_stride = (size_t)rows * dim;
        const size_t dst_idx = (size_t)s * slot_stride + (size_t)r * dim + c;
        const size_t src_idx = (dest_is_distinct ? (size_t)s * slot_stride : 0) + (size_t)r * dim + c;
        out_3x[dst_idx] = (1.0f - fast_tanh(f_acc)) * dest_base[src_idx] + fast_tanh(g_acc) * msg_base[dst_idx];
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
    barbatos_pdl_wait();
    const float* z_coh = barbatos_pdl_coherent(z_slot);
    for (int idx = tid; idx < total_z; idx += 128) {
        const int ri = idx / rank;
        const int k = idx - ri * rank;
        sz[ri][k] = z_coh[(size_t)(r0 + ri) * rank + k];
    }
    __syncthreads();

    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int c = blockIdx.x * 16 + grp;

    float g_acc[8], f_acc[8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) { g_acc[ri] = 0.0f; f_acc[ri] = 0.0f; }

    if (c < dim) {
        const uint16_t* gw = ((s == 0) ? g0 : (s == 1 ? g1 : g2)) + (size_t)c * rank;
        const uint16_t* fw = ((s == 0) ? f0 : (s == 1 ? f1 : f2)) + (size_t)c * rank;
        if ((rank & 7) == 0 && (((uintptr_t)gw) & 15u) == 0u && (((uintptr_t)fw) & 15u) == 0u) {
            const uint4* gv = reinterpret_cast<const uint4*>(gw);
            const uint4* fv = reinterpret_cast<const uint4*>(fw);
            const int n8 = rank >> 3;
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
                        const float4 z0 = *reinterpret_cast<const float4*>(&sz[ri][i << 3]);
                        const float4 z1 = *reinterpret_cast<const float4*>(&sz[ri][(i << 3) + 4]);
                        g_acc[ri] = fmaf(p0.x, z0.x, fmaf(p0.y, z0.y, fmaf(p1.x, z0.z, fmaf(p1.y, z0.w, g_acc[ri]))));
                        g_acc[ri] = fmaf(p2.x, z1.x, fmaf(p2.y, z1.y, fmaf(p3.x, z1.z, fmaf(p3.y, z1.w, g_acc[ri]))));
                        f_acc[ri] = fmaf(q0.x, z0.x, fmaf(q0.y, z0.y, fmaf(q1.x, z0.z, fmaf(q1.y, z0.w, f_acc[ri]))));
                        f_acc[ri] = fmaf(q2.x, z1.x, fmaf(q2.y, z1.y, fmaf(q3.x, z1.z, fmaf(q3.y, z1.w, f_acc[ri]))));
                    }
                }
            }
        } else {
            for (int k = sub; k < rank; k += 8) {
                __nv_bfloat16 gb, fb;
                *reinterpret_cast<uint16_t*>(&gb) = gw[k];
                *reinterpret_cast<uint16_t*>(&fb) = fw[k];
                const float gf = __bfloat162float(gb);
                const float ff = __bfloat162float(fb);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < r_cnt) {
                        const float zv = sz[ri][k];
                        g_acc[ri] = fmaf(gf, zv, g_acc[ri]);
                        f_acc[ri] = fmaf(ff, zv, f_acc[ri]);
                    }
                }
            }
        }
    }

    const size_t slot_stride = (size_t)rows * dim;
    barbatos_pdl_launch_dependents();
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
            if (c < dim && sub == 0) {
                const int r = r0 + ri;
                const size_t dst_idx = (size_t)s * slot_stride + (size_t)r * dim + c;
                const size_t src_idx = (dest_is_distinct ? (size_t)s * slot_stride : 0) + (size_t)r * dim + c;
                out_3x[dst_idx] = (1.0f - fast_tanh(fa)) * dest_base[src_idx] + fast_tanh(ga) * msg_base[dst_idx];
            }
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t u32_from_bf162(__nv_bfloat162 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

// 64x64 SMEM-Tiled SM 12.0 BF16 Tensor Core controller down projection (8x fewer weight HBM reads!)
__global__ void __launch_bounds__(128) ctrl_down_bf16_tile64_mma_kernel(
    const uint16_t* __restrict__ d0,
    const uint16_t* __restrict__ d1,
    const uint16_t* __restrict__ d2,
    const float* __restrict__ pair_in,
    float* __restrict__ z_out,
    int32_t rows,
    int32_t rank,
    int32_t in_dim
) {
    union CtrlDownSmem {
        struct {
            uint32_t s_w[64][17]; // 64 x 32 bf16 (packed as 16 u32 + 1 pad = bank-conflict-free!)
            uint32_t s_x[64][17];
        } k;
        float s_epi[32][65]; // 8.32 KiB coalesced epilogue tile (fits inside k = 8.70 KiB!)
    };
    __shared__ CtrlDownSmem sm;
    auto& s_w = sm.k.s_w;
    auto& s_x = sm.k.s_x;

    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    const int s = blockIdx.z;
    if (m0 >= rank || r0 >= rows) return;

    const uint16_t* w = (s == 0) ? d0 : (s == 1 ? d1 : d2);
    const float* slot_pair = pair_in + (size_t)s * ((size_t)rows * in_dim);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 32;

    const int ld_row = tid >> 2;      // 0..31 (2 passes for 64 rows)
    const int ld_k8 = (tid & 3) << 3; // 0, 8, 16, 24 bf16 elems (= 4 u32 words)
    const int ld_u4 = (tid & 3) << 2; // 0, 4, 8, 12 u32 words

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < in_dim; k0 += 32) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + ld_row;
            const int gm = m0 + idx;
            const int gr = r0 + idx;
            if (gm < rank) {
                const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w + (size_t)gm * in_dim + k0 + ld_k8));
                s_w[idx][ld_u4 + 0] = wu.x;
                s_w[idx][ld_u4 + 1] = wu.y;
                s_w[idx][ld_u4 + 2] = wu.z;
                s_w[idx][ld_u4 + 3] = wu.w;
            } else {
                s_w[idx][ld_u4 + 0] = 0u; s_w[idx][ld_u4 + 1] = 0u;
                s_w[idx][ld_u4 + 2] = 0u; s_w[idx][ld_u4 + 3] = 0u;
            }
            if (gr < rows) {
                const float* xp = slot_pair + (size_t)gr * in_dim + k0 + ld_k8;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
                s_x[idx][ld_u4 + 0] = u32_from_bf162(__floats2bfloat162_rn(x0.x, x0.y));
                s_x[idx][ld_u4 + 1] = u32_from_bf162(__floats2bfloat162_rn(x0.z, x0.w));
                s_x[idx][ld_u4 + 2] = u32_from_bf162(__floats2bfloat162_rn(x1.x, x1.y));
                s_x[idx][ld_u4 + 3] = u32_from_bf162(__floats2bfloat162_rn(x1.z, x1.w));
            } else {
                s_x[idx][ld_u4 + 0] = 0u; s_x[idx][ld_u4 + 1] = 0u;
                s_x[idx][ld_u4 + 2] = 0u; s_x[idx][ld_u4 + 3] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr = wm_base + mt * 16;
                a0[mt] = s_w[mr + grp    ][ks + t4    ];
                a1[mt] = s_w[mr + grp + 8][ks + t4    ];
                a2[mt] = s_w[mr + grp    ][ks + t4 + 4];
                a3[mt] = s_w[mr + grp + 8][ks + t4 + 4];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0 = s_x[nr + grp][ks + t4    ];
                const uint32_t b1 = s_x[nr + grp][ks + t4 + 4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_m16n8k16_bf16(
                        acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                        a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    float* z_slot = z_out + (size_t)s * ((size_t)rows * rank);
    const bool full_c_tile = (m0 + 64 <= rank) && ((rank & 3) == 0);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
        if ((warp & 1) == rp) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lc0 = wm_base + mt * 16 + grp;
                const int lc1 = lc0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int lr0 = nt * 8 + t4 * 2;
                    sm.s_epi[lr0    ][lc0] = acc[mt][nt][0];
                    sm.s_epi[lr0 + 1][lc0] = acc[mt][nt][1];
                    sm.s_epi[lr0    ][lc1] = acc[mt][nt][2];
                    sm.s_epi[lr0 + 1][lc1] = acc[mt][nt][3];
                }
            }
        }
        __syncthreads();
        const int r_base = r0 + rp * 32;
        if (full_c_tile) {
            for (int i4 = tid; i4 < 32 * 16; i4 += 128) {
                const int ri = i4 >> 4;
                const int gr = r_base + ri;
                if (gr < rows) {
                    const int lc = (i4 & 15) << 2;
                    *reinterpret_cast<float4*>(z_slot + (size_t)gr * rank + m0 + lc) = make_float4(
                        sm.s_epi[ri][lc + 0], sm.s_epi[ri][lc + 1],
                        sm.s_epi[ri][lc + 2], sm.s_epi[ri][lc + 3]);
                }
            }
        } else {
            for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int ri = idx >> 6;
                const int lc = idx & 63;
                const int gr = r_base + ri;
                const int gc = m0 + lc;
                if (gr < rows && gc < rank) {
                    z_slot[(size_t)gr * rank + gc] = sm.s_epi[ri][lc];
                }
            }
        }
        if (rp == 0) __syncthreads();
    }
}

// 64x64 SMEM-Tiled SM 12.0 BF16 Tensor Core fused gain+forget+blend (8x fewer weight HBM reads!)
__global__ void __launch_bounds__(128) ctrl_gfb_3x_bf16_tile64_mma_kernel(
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
    union CtrlGfbSmem {
        struct {
            uint32_t s_z[64][33]; // 64 rows x up to 64 bf16 (32 u32 + 1 pad = 8.4 KiB)
            uint32_t s_g[64][9];  // 64 ch x 16 bf16 (8 u32 + 1 pad = 2.3 KiB)
            uint32_t s_f[64][9];  // 64 ch x 16 bf16 (2.3 KiB)
        } k;
        struct {
            float g[32][65]; // 8.32 KiB coalesced float4 epilogue staging (16.64 KiB total -> 6 CTAs/SM!)
            float f[32][65]; // 8.32 KiB
        } epi;
    };
    __shared__ CtrlGfbSmem sm;
    auto& s_z = sm.k.s_z;
    auto& s_g = sm.k.s_g;
    auto& s_f = sm.k.s_f;

    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    const int s = blockIdx.z;
    if (m0 >= dim || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 32;

    // Load z[r0..r0+63, 0..rank-1] ONCE into s_z as packed bf16x2
    const float* z_slot = z_3x + (size_t)s * ((size_t)rows * rank);
    const int rank_u32 = rank >> 1;
    const int total_zu = 64 * rank_u32;
    for (int idx = tid; idx < total_zu; idx += 128) {
        const int ri = idx / rank_u32;
        const int ku = idx - ri * rank_u32;
        const int gr = r0 + ri;
        if (gr < rows) {
            const float2 zv = *reinterpret_cast<const float2*>(z_slot + (size_t)gr * rank + (ku << 1));
            s_z[ri][ku] = u32_from_bf162(__floats2bfloat162_rn(zv.x, zv.y));
        } else {
            s_z[ri][ku] = 0u;
        }
    }
    __syncthreads();

    const uint16_t* gw_base = (s == 0) ? g0 : (s == 1 ? g1 : g2);
    const uint16_t* fw_base = (s == 0) ? f0 : (s == 1 ? f1 : f2);

    float ga[2][4][4], fa[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            ga[mt][nt][0] = 0.0f; ga[mt][nt][1] = 0.0f; ga[mt][nt][2] = 0.0f; ga[mt][nt][3] = 0.0f;
            fa[mt][nt][0] = 0.0f; fa[mt][nt][1] = 0.0f; fa[mt][nt][2] = 0.0f; fa[mt][nt][3] = 0.0f;
        }
    }

    const int ld_m = tid >> 1;      // 0..63
    const int ld_h = tid & 1;       // 0 or 1 (8 bf16 = uint4 = 4 u32)
    const int gm_ld = m0 + ld_m;
    const bool vm_ld = (gm_ld < dim);

    for (int k0 = 0; k0 < rank; k0 += 16) {
        const int u0 = ld_h << 2;
        if (vm_ld) {
            const uint4 gu = __ldg(reinterpret_cast<const uint4*>(gw_base + (size_t)gm_ld * rank + k0 + (ld_h << 3)));
            const uint4 fu = __ldg(reinterpret_cast<const uint4*>(fw_base + (size_t)gm_ld * rank + k0 + (ld_h << 3)));
            s_g[ld_m][u0 + 0] = gu.x; s_g[ld_m][u0 + 1] = gu.y; s_g[ld_m][u0 + 2] = gu.z; s_g[ld_m][u0 + 3] = gu.w;
            s_f[ld_m][u0 + 0] = fu.x; s_f[ld_m][u0 + 1] = fu.y; s_f[ld_m][u0 + 2] = fu.z; s_f[ld_m][u0 + 3] = fu.w;
        } else {
            s_g[ld_m][u0 + 0] = 0u; s_g[ld_m][u0 + 1] = 0u; s_g[ld_m][u0 + 2] = 0u; s_g[ld_m][u0 + 3] = 0u;
            s_f[ld_m][u0 + 0] = 0u; s_f[ld_m][u0 + 1] = 0u; s_f[ld_m][u0 + 2] = 0u; s_f[ld_m][u0 + 3] = 0u;
        }
        __syncthreads();

        uint32_t ga0[2], ga1[2], ga2[2], ga3[2];
        uint32_t fa0[2], fa1[2], fa2[2], fa3[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int mr = wm_base + mt * 16;
            ga0[mt] = s_g[mr + grp    ][t4    ];
            ga1[mt] = s_g[mr + grp + 8][t4    ];
            ga2[mt] = s_g[mr + grp    ][t4 + 4];
            ga3[mt] = s_g[mr + grp + 8][t4 + 4];
            fa0[mt] = s_f[mr + grp    ][t4    ];
            fa1[mt] = s_f[mr + grp + 8][t4    ];
            fa2[mt] = s_f[mr + grp    ][t4 + 4];
            fa3[mt] = s_f[mr + grp + 8][t4 + 4];
        }
        const int ku0 = k0 >> 1;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nr = wn_base + nt * 8;
            const uint32_t b0 = s_z[nr + grp][ku0 + t4    ];
            const uint32_t b1 = s_z[nr + grp][ku0 + t4 + 4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k16_bf16(ga[mt][nt][0], ga[mt][nt][1], ga[mt][nt][2], ga[mt][nt][3],
                                  ga0[mt], ga1[mt], ga2[mt], ga3[mt], b0, b1);
                mma_m16n8k16_bf16(fa[mt][nt][0], fa[mt][nt][1], fa[mt][nt][2], fa[mt][nt][3],
                                  fa0[mt], fa1[mt], fa2[mt], fa3[mt], b0, b1);
            }
        }
        __syncthreads();
    }

    const size_t slot_stride = (size_t)rows * dim;
    const size_t dst_slot_off = (size_t)s * slot_stride;
    const size_t src_slot_off = dest_is_distinct ? dst_slot_off : 0;
    const bool full_c_tile = (m0 + 64 <= dim) && ((dim & 3) == 0);
#pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
        if ((warp & 1) == rp) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int lc0 = wm_base + mt * 16 + grp;
                const int lc1 = lc0 + 8;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int lr0 = nt * 8 + t4 * 2;
                    sm.epi.g[lr0    ][lc0] = fast_tanh(ga[mt][nt][0]);
                    sm.epi.g[lr0 + 1][lc0] = fast_tanh(ga[mt][nt][1]);
                    sm.epi.g[lr0    ][lc1] = fast_tanh(ga[mt][nt][2]);
                    sm.epi.g[lr0 + 1][lc1] = fast_tanh(ga[mt][nt][3]);
                    sm.epi.f[lr0    ][lc0] = 1.0f - fast_tanh(fa[mt][nt][0]);
                    sm.epi.f[lr0 + 1][lc0] = 1.0f - fast_tanh(fa[mt][nt][1]);
                    sm.epi.f[lr0    ][lc1] = 1.0f - fast_tanh(fa[mt][nt][2]);
                    sm.epi.f[lr0 + 1][lc1] = 1.0f - fast_tanh(fa[mt][nt][3]);
                }
            }
        }
        __syncthreads();
        const int r_base = r0 + rp * 32;
        if (full_c_tile) {
            for (int i4 = tid; i4 < 32 * 16; i4 += 128) {
                const int ri = i4 >> 4;
                const int gr = r_base + ri;
                if (gr < rows) {
                    const int lc = (i4 & 15) << 2;
                    const size_t off = (size_t)gr * dim + m0 + lc;
                    const float4 dv = __ldg(reinterpret_cast<const float4*>(dest_base + src_slot_off + off));
                    const float4 mv = __ldg(reinterpret_cast<const float4*>(msg_base + dst_slot_off + off));
                    *reinterpret_cast<float4*>(out_3x + dst_slot_off + off) = make_float4(
                        fmaf(sm.epi.g[ri][lc + 0], mv.x, sm.epi.f[ri][lc + 0] * dv.x),
                        fmaf(sm.epi.g[ri][lc + 1], mv.y, sm.epi.f[ri][lc + 1] * dv.y),
                        fmaf(sm.epi.g[ri][lc + 2], mv.z, sm.epi.f[ri][lc + 2] * dv.z),
                        fmaf(sm.epi.g[ri][lc + 3], mv.w, sm.epi.f[ri][lc + 3] * dv.w)
                    );
                }
            }
        } else {
            for (int idx = tid; idx < 32 * 64; idx += 128) {
                const int ri = idx >> 6;
                const int lc = idx & 63;
                const int gr = r_base + ri;
                const int gc = m0 + lc;
                if (gr < rows && gc < dim) {
                    const size_t off = (size_t)gr * dim + gc;
                    out_3x[dst_slot_off + off] = fmaf(
                        sm.epi.g[ri][lc],
                        __ldg(&msg_base[dst_slot_off + off]),
                        sm.epi.f[ri][lc] * __ldg(&dest_base[src_slot_off + off])
                    );
                }
            }
        }
        if (rp == 0) __syncthreads();
    }
}

// Single-read multi-slot vectorized RMSNorm + fused in-register Q8_1 quantization (keeps x hot in SMEM!)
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
    __shared__ float s_x[2304];
    __shared__ float red[8];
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
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    barbatos_pdl_wait();
    float ss = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const float4 v = s4[i];
        if (dim <= 2304) sx4[i] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) t += red[wi];
        red[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    const float* x_rd = (dim <= 2304) ? s_x : src;
    barbatos_pdl_launch_dependents();

    if (q8_out_base) {
        const int n_blocks = dim >> 5;
        SmemQ8_1* qdst = q8_out_base + ((size_t)s * rows + r) * n_blocks;
        for (int b = warp; b < n_blocks; b += 8) {
            const int c = (b << 5) + lane;
            const float val = x_rd[c] * inv * w[c];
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
        const float4* x4 = reinterpret_cast<const float4*>(x_rd);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            const float4 wv = w4[i];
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
    const int pr = barbatos_pdl_load_settled_i32(&pos[r]);
    constexpr int kKvDim = BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM; // 1024
    const bool indep_batch = (batch_slots != nullptr);

    const int slot = indep_batch ? barbatos_pdl_load_settled_i32(&batch_slots[r]) : 0;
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
    barbatos_pdl_wait();

    if (w < 2) {
        // w == 0 -> K, w == 1 -> V
        const float* yall = w ? yv : yk;
        float* ring = w ? v_ring : k_ring;
        const float* conv_w = w ? v_conv_w : k_conv_w;
        const float* dyn_taps = w ? yv_taps : yk_taps;
        const float inv_k = is_full ? (1.0f / 3.0f) : rsqrtf((float)BARBATOS_CONV_LEN + 1.0f);

        float val[4];
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = g * BARBATOS_HEAD_DIM + lane * 4 + u;
            float acc = 0.0f;
            float raw0 = 0.0f;
#pragma unroll
            for (int j = 0; j < BARBATOS_CONV_LEN; ++j) {
                float x_in = 0.0f;
                if (j == 0 || (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j)))) {
                    x_in = yall[(size_t)(r - j) * kKvDim + c];
                } else {
                    int p_old = pr - j;
                    if (p_old >= 0) {
                        x_in = ring[(size_t)(p_old & (BARBATOS_CONV_RING - 1)) * kKvDim + c];
                    }
                }
                if (j == 0) raw0 = x_in;
                float t = conv_w[c * BARBATOS_CONV_LEN + (BARBATOS_CONV_LEN - 1 - j)];
                if (is_full && dyn_taps) {
                    t += dyn_taps[(size_t)r * (BARBATOS_KV_HEADS * BARBATOS_CONV_LEN) + g * BARBATOS_CONV_LEN + j];
                }
                acc = fmaf(t, x_in, acc);
            }
            if (inline_ring_upd && pr >= 0) {
                ring[(size_t)(pr & (BARBATOS_CONV_RING - 1)) * kKvDim + c] = raw0;
            }
            val[u] = (acc + raw0) * inv_k;
            ss = fmaf(val[u], val[u], ss);
        }
        ss = warp_sum(ss);
        float factor = (w == 0)
            ? fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f)
            : rsqrtf(ss / (float)BARBATOS_HEAD_DIM + eps);

        uint8_t* dst_row = nullptr;
        if (!is_full) {
            int cell = (swa_cap > 0 && (swa_cap & (swa_cap - 1)) == 0) ? (pr & (swa_cap - 1)) : (pr % swa_cap);
            uint8_t* base = w ? swa_v_fp8 : swa_k_fp8;
            dst_row = base + ((size_t)cell * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
        } else {
            uint32_t phys_page = page_ids[pr / BARBATOS_PAGE_TOKENS];
            int tok_in_page = pr & (BARBATOS_PAGE_TOKENS - 1);
            // Layout: [phys_page][8 full visits][2 (K=0,V=1)][16 tokens][8 kv_heads][128]
            size_t page_stride = (size_t)kFullVisits * 2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
            size_t visit_stride = (size_t)2 * BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
            size_t kv_stride = (size_t)BARBATOS_PAGE_TOKENS * BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
            dst_row = fp8_page_pool
                + (size_t)phys_page * page_stride
                + (size_t)full_visit_idx * visit_stride
                + (size_t)w * kv_stride
                + ((size_t)tok_in_page * BARBATOS_KV_HEADS + g) * BARBATOS_HEAD_DIM;
        }

        barbatos_pdl_launch_dependents();
        __nv_fp8_e4m3 q0(val[0] * factor), q1(val[1] * factor), q2(val[2] * factor), q3(val[3] * factor);
        uint32_t packed = (uint32_t)(*reinterpret_cast<uint8_t*>(&q0))
            | ((uint32_t)(*reinterpret_cast<uint8_t*>(&q1)) << 8)
            | ((uint32_t)(*reinterpret_cast<uint8_t*>(&q2)) << 16)
            | ((uint32_t)(*reinterpret_cast<uint8_t*>(&q3)) << 24);
        *reinterpret_cast<uint32_t*>(dst_row + lane * 4) = packed;
    } else {
        // Warps 2 & 3: Q heads (3*g + 0,1,2) and R heads
        const float tau = is_full ? tau_of(pr, log_floor, log_alpha) : 1.0f;
        const int h0 = g * 3 + (w == 2 ? 0 : 2);
        const int nh = (w == 2) ? 2 : 1;
        const float* yq_row = barbatos_pdl_coherent(yq + (size_t)r * (BARBATOS_Q_HEADS * BARBATOS_HEAD_DIM));
        for (int k = 0; k < nh; ++k) {
            const int h = h0 + k;
            const float4 yv = *reinterpret_cast<const float4*>(yq_row + h * BARBATOS_HEAD_DIM + lane * 4);
            const float4 wv = __ldg(reinterpret_cast<const float4*>(q_clip_w + h * BARBATOS_HEAD_DIM + lane * 4));
            const float q0 = yv.x * wv.x, q1 = yv.y * wv.y, q2 = yv.z * wv.z, q3 = yv.w * wv.w;
            float ss = warp_sum(fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3))));
            float f = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
            float* dst = q_out + ((size_t)r * BARBATOS_Q_HEADS + h) * BARBATOS_HEAD_DIM;
            if (w == 2 && k == nh - 1) barbatos_pdl_launch_dependents();
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(q0 * f, q1 * f, q2 * f, q3 * f);
        }
        if (w == 3) {
            const float* yr_row = yr + (size_t)r * (BARBATOS_Q_HEADS * BARBATOS_REL_LEN);
            for (int k = 0; k < 3; ++k) {
                const int h = g * 3 + k;
                float rv = (lane < BARBATOS_REL_LEN)
                    ? yr_row[h * BARBATOS_REL_LEN + lane] * r_clip_w[h * BARBATOS_REL_LEN + lane]
                    : 0.0f;
                float rs = warp_sum(rv * rv);
                float fr = fminf(rel_clip / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
                if (k == 2) barbatos_pdl_launch_dependents();
                if (lane < BARBATOS_REL_LEN) {
                    r_out[((size_t)r * BARBATOS_Q_HEADS + h) * BARBATOS_REL_LEN + lane] = rv * fr;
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
    const int start = rows > BARBATOS_CONV_RING ? (rows - BARBATOS_CONV_RING) : 0;
    const int r = start + blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= width) return;
    const int p = pos[r];
    if (p < 0) return;
    const int slot = p & (BARBATOS_CONV_RING - 1);
    ring[(size_t)slot * width + c] = src[(size_t)r * width + c];
}

__global__ void ring_update_2x_kernel(
    const float* __restrict__ src0,
    float* __restrict__ ring0,
    const float* __restrict__ src1,
    float* __restrict__ ring1,
    const int32_t* __restrict__ pos,
    int32_t rows,
    int32_t width
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (c >= width) return;
    const int r = rows - 1 - k;
    if (r < 0) return;
    const int p = pos[r];
    if (p < 0) return;
    const int slot = p & (BARBATOS_CONV_RING - 1);
    ring0[(size_t)slot * width + c] = src0[(size_t)r * width + c];
    ring1[(size_t)slot * width + c] = src1[(size_t)r * width + c];
}

__global__ void ring_update_batch_kernel(
    const float* __restrict__ src,
    const uint64_t* __restrict__ ring_tbl,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ pos,
    int32_t rows,
    int32_t width
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    for (int r = 0; r < rows; ++r) {
        const int p = pos[r];
        if (p < 0) continue;
        float* ring = reinterpret_cast<float*>(ring_tbl[batch_slots[r]]);
        const int slot = p & (BARBATOS_CONV_RING - 1);
        ring[(size_t)slot * width + c] = src[(size_t)r * width + c];
    }
}

__global__ void ring_update_2x_batch_kernel(
    const float* __restrict__ src0,
    const uint64_t* __restrict__ ring0_tbl,
    const float* __restrict__ src1,
    const uint64_t* __restrict__ ring1_tbl,
    const int32_t* __restrict__ batch_slots,
    const int32_t* __restrict__ pos,
    int32_t rows,
    int32_t width
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    for (int r = 0; r < rows; ++r) {
        const int p = pos[r];
        if (p < 0) continue;
        const int bslot = batch_slots[r];
        float* ring0 = reinterpret_cast<float*>(ring0_tbl[bslot]);
        float* ring1 = reinterpret_cast<float*>(ring1_tbl[bslot]);
        const int slot = p & (BARBATOS_CONV_RING - 1);
        ring0[(size_t)slot * width + c] = src0[(size_t)r * width + c];
        ring1[(size_t)slot * width + c] = src1[(size_t)r * width + c];
    }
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
    const int slot = indep_batch ? barbatos_pdl_load_settled_i32(&batch_slots[r]) : 0;
    if (indep_batch) {
        ring = reinterpret_cast<float*>(ring_tbl[slot]);
    }
    const int pr = barbatos_pdl_load_settled_i32(&pos[r]);
    const float inv = rsqrtf((float)BARBATOS_CONV_LEN + 1.0f);
    barbatos_pdl_wait();
    float acc = 0.0f;
    float x0 = x[(size_t)r * dim + c];
#pragma unroll
    for (int j = 0; j < BARBATOS_CONV_LEN; ++j) {
        float xj = 0.0f;
        if (j == 0 || (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j)))) {
            xj = x[(size_t)(r - j) * dim + c];
        } else {
            int p_old = pr - j;
            if (p_old >= 0) {
                xj = ring[(size_t)(p_old & (BARBATOS_CONV_RING - 1)) * dim + c];
            }
        }
        float wj = taps[c * BARBATOS_CONV_LEN + (BARBATOS_CONV_LEN - 1 - j)];
        acc = fmaf(wj, xj, acc);
    }
    if (inline_ring_upd && pr >= 0) {
        ring[(size_t)(pr & (BARBATOS_CONV_RING - 1)) * dim + c] = x0;
    }
    float res = (acc + x0) * inv;
    if (resid) {
        res += resid[(size_t)r * dim + c];
    }
    barbatos_pdl_launch_dependents();
    out[(size_t)r * dim + c] = res;
}

// Multi-row super-kernel fusing msg_mix(2->4) + attn_mix(N->n_in) + ctrl_pair_norm_3x (0B stack, 6 barriers!)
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
    __shared__ const float* sh_s[kMaxMix];
    __shared__ float red_ss[kMaxMix][8];
    __shared__ float red_d[4][kMaxMix][8];
    __shared__ float s_inv[kMaxMix];
    __shared__ float s_dot[3][kMaxMix];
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

    if (tid == 0) {
        sh_s[0] = st.s[0]; sh_s[1] = st.s[1]; sh_s[2] = st.s[2];
        sh_s[3] = st.s[3]; sh_s[4] = st.s[4]; sh_s[5] = st.s[5];
    }

    // 1. msg_mix: read BOTH bank0 & bank1 in a single pass -> 1 reduction barrier!
    const float4* b0_4 = reinterpret_cast<const float4*>(bank0 + row_off);
    const float4* b1_4 = reinterpret_cast<const float4*>(bank1 + row_off);
    const float4* mq0 = reinterpret_cast<const float4*>(msg_query);
    const float4* mq1 = reinterpret_cast<const float4*>(msg_query + dim);
    const float4* mq2 = reinterpret_cast<const float4*>(msg_query + (size_t)2 * dim);
    const float4* mq3 = reinterpret_cast<const float4*>(msg_query + (size_t)3 * dim);
    barbatos_pdl_wait();
    float ss0 = 0.0f, ss1 = 0.0f;
    float d00 = 0.0f, d10 = 0.0f, d20 = 0.0f, d30 = 0.0f;
    float d01 = 0.0f, d11 = 0.0f, d21 = 0.0f, d31 = 0.0f;
    for (int idx = tid; idx < n4; idx += 256) {
        const float4 v0 = b0_4[idx];
        const float4 v1 = b1_4[idx];
        ss0 = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss0))));
        ss1 = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss1))));
        const float4 q0 = mq0[idx];
        d00 = fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q0.z, v0.z, fmaf(q0.w, v0.w, d00))));
        d01 = fmaf(q0.x, v1.x, fmaf(q0.y, v1.y, fmaf(q0.z, v1.z, fmaf(q0.w, v1.w, d01))));
        const float4 q1 = mq1[idx];
        d10 = fmaf(q1.x, v0.x, fmaf(q1.y, v0.y, fmaf(q1.z, v0.z, fmaf(q1.w, v0.w, d10))));
        d11 = fmaf(q1.x, v1.x, fmaf(q1.y, v1.y, fmaf(q1.z, v1.z, fmaf(q1.w, v1.w, d11))));
        const float4 q2 = mq2[idx];
        d20 = fmaf(q2.x, v0.x, fmaf(q2.y, v0.y, fmaf(q2.z, v0.z, fmaf(q2.w, v0.w, d20))));
        d21 = fmaf(q2.x, v1.x, fmaf(q2.y, v1.y, fmaf(q2.z, v1.z, fmaf(q2.w, v1.w, d21))));
        const float4 q3 = mq3[idx];
        d30 = fmaf(q3.x, v0.x, fmaf(q3.y, v0.y, fmaf(q3.z, v0.z, fmaf(q3.w, v0.w, d30))));
        d31 = fmaf(q3.x, v1.x, fmaf(q3.y, v1.y, fmaf(q3.z, v1.z, fmaf(q3.w, v1.w, d31))));
    }
    ss0 = warp_sum(ss0); ss1 = warp_sum(ss1);
    d00 = warp_sum(d00); d01 = warp_sum(d01);
    d10 = warp_sum(d10); d11 = warp_sum(d11);
    d20 = warp_sum(d20); d21 = warp_sum(d21);
    d30 = warp_sum(d30); d31 = warp_sum(d31);
    if (lane == 0) {
        red_ss[0][warp] = ss0; red_ss[1][warp] = ss1;
        red_d[0][0][warp] = d00; red_d[0][1][warp] = d01;
        red_d[1][0][warp] = d10; red_d[1][1][warp] = d11;
        red_d[2][0][warp] = d20; red_d[2][1][warp] = d21;
        red_d[3][0][warp] = d30; red_d[3][1][warp] = d31;
    }
    __syncthreads();
    if (tid == 0) {
        float tss0 = 0.0f, tss1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { tss0 += red_ss[0][w]; tss1 += red_ss[1][w]; }
        const float inv0 = rsqrtf(tss0 / (float)dim + eps);
        const float inv1 = rsqrtf(tss1 / (float)dim + eps);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float td0 = 0.0f, td1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { td0 += red_d[q][0][w]; td1 += red_d[q][1][w]; }
            const float s0 = td0 * inv0 * scale;
            const float s1 = td1 * inv1 * scale;
            const float m = fmaxf(s0, s1);
            const float e0 = __expf(s0 - m), e1 = __expf(s1 - m);
            const float id = 1.0f / (e0 + e1);
            w_eff[q][0] = e0 * id * inv0;
            w_eff[q][1] = e1 * id * inv1;
        }
    }
    __syncthreads();

    float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f;
    for (int idx = tid; idx < n4; idx += 256) {
        const float4 v0 = b0_4[idx], v1 = b1_4[idx];
        {
            const float w0 = w_eff[0][0], w1 = w_eff[0][1];
            const float a0 = fmaf(w1, v1.x, w0 * v0.x), a1 = fmaf(w1, v1.y, w0 * v0.y);
            const float a2 = fmaf(w1, v1.z, w0 * v0.z), a3 = fmaf(w1, v1.w, w0 * v0.w);
            reinterpret_cast<float4*>(msgs_out + row_off)[idx] = make_float4(a0, a1, a2, a3);
            sm0 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sm0))));
        }
        {
            const float w0 = w_eff[1][0], w1 = w_eff[1][1];
            const float a0 = fmaf(w1, v1.x, w0 * v0.x), a1 = fmaf(w1, v1.y, w0 * v0.y);
            const float a2 = fmaf(w1, v1.z, w0 * v0.z), a3 = fmaf(w1, v1.w, w0 * v0.w);
            reinterpret_cast<float4*>(msgs_out + slot_stride + row_off)[idx] = make_float4(a0, a1, a2, a3);
            sm1 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sm1))));
        }
        {
            const float w0 = w_eff[2][0], w1 = w_eff[2][1];
            const float a0 = fmaf(w1, v1.x, w0 * v0.x), a1 = fmaf(w1, v1.y, w0 * v0.y);
            const float a2 = fmaf(w1, v1.z, w0 * v0.z), a3 = fmaf(w1, v1.w, w0 * v0.w);
            reinterpret_cast<float4*>(msgs_out + (size_t)2 * slot_stride + row_off)[idx] = make_float4(a0, a1, a2, a3);
            sm2 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sm2))));
        }
        {
            const float w0 = w_eff[3][0], w1 = w_eff[3][1];
            const float a0 = fmaf(w1, v1.x, w0 * v0.x), a1 = fmaf(w1, v1.y, w0 * v0.y);
            const float a2 = fmaf(w1, v1.z, w0 * v0.z), a3 = fmaf(w1, v1.w, w0 * v0.w);
            reinterpret_cast<float4*>(msgs_out + (size_t)3 * slot_stride + row_off)[idx] = make_float4(a0, a1, a2, a3);
        }
    }
    sm0 = warp_sum(sm0); sm1 = warp_sum(sm1); sm2 = warp_sum(sm2);
    if (lane == 0) { red_d[0][0][warp] = sm0; red_d[1][0][warp] = sm1; red_d[2][0][warp] = sm2; }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) t += red_d[q][0][w];
            inv_m[q] = rsqrtf(t / (float)dim + eps);
        }
    }
    __syncthreads();

    // 2. attn_mix: n_states -> n_in queries (1 or 3), ZERO barriers inside the n_states loop!
    for (int i = 0; i < n_states; ++i) {
        const float4* sp4 = reinterpret_cast<const float4*>(sh_s[i] + row_off);
        float ss = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 v = sp4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            {
                const float4 qv = reinterpret_cast<const float4*>(attn_res_query)[idx];
                dq0 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq0))));
            }
            if (n_in > 1) {
                const float4 qv = reinterpret_cast<const float4*>(attn_res_query + dim)[idx];
                dq1 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq1))));
            }
            if (n_in > 2) {
                const float4 qv = reinterpret_cast<const float4*>(attn_res_query + (size_t)2 * dim)[idx];
                dq2 = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq2))));
            }
        }
        ss = warp_sum(ss);
        dq0 = warp_sum(dq0);
        if (n_in > 1) dq1 = warp_sum(dq1);
        if (n_in > 2) dq2 = warp_sum(dq2);
        if (lane == 0) {
            red_ss[i][warp] = ss;
            red_d[0][i][warp] = dq0;
            if (n_in > 1) red_d[1][i][warp] = dq1;
            if (n_in > 2) red_d[2][i][warp] = dq2;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < n_states; ++i) {
            float tss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tss += red_ss[i][w];
            const float inv = rsqrtf(tss / (float)dim + eps);
            s_inv[i] = inv;
            for (int q = 0; q < n_in; ++q) {
                float td = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) td += red_d[q][i][w];
                s_dot[q][i] = td * inv * scale;
            }
        }
        for (int q = 0; q < n_in; ++q) {
            float m = -INFINITY;
            for (int i = 0; i < n_states; ++i) m = fmaxf(m, s_dot[q][i]);
            float den = 0.0f;
            for (int i = 0; i < n_states; ++i) {
                const float e = __expf(s_dot[q][i] - m);
                w_eff[q][i] = e * s_inv[i];
                den += e;
            }
            const float inv_den = 1.0f / den;
            for (int i = 0; i < n_states; ++i) w_eff[q][i] *= inv_den;
        }
    }
    __syncthreads();

    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f;
    for (int idx = tid; idx < n4; idx += 256) {
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
        for (int i = 0; i < n_states; ++i) {
            const float4 v = reinterpret_cast<const float4*>(sh_s[i] + row_off)[idx];
            const float w0 = w_eff[0][i];
            a00 = fmaf(w0, v.x, a00); a01 = fmaf(w0, v.y, a01);
            a02 = fmaf(w0, v.z, a02); a03 = fmaf(w0, v.w, a03);
            if (n_in > 1) {
                const float w1 = w_eff[1][i];
                a10 = fmaf(w1, v.x, a10); a11 = fmaf(w1, v.y, a11);
                a12 = fmaf(w1, v.z, a12); a13 = fmaf(w1, v.w, a13);
            }
            if (n_in > 2) {
                const float w2 = w_eff[2][i];
                a20 = fmaf(w2, v.x, a20); a21 = fmaf(w2, v.y, a21);
                a22 = fmaf(w2, v.z, a22); a23 = fmaf(w2, v.w, a23);
            }
        }
        reinterpret_cast<float4*>(mix_out + row_off)[idx] = make_float4(a00, a01, a02, a03);
        sd0 = fmaf(a00, a00, fmaf(a01, a01, fmaf(a02, a02, fmaf(a03, a03, sd0))));
        if (n_in > 1) {
            reinterpret_cast<float4*>(mix_out + slot_stride + row_off)[idx] = make_float4(a10, a11, a12, a13);
            sd1 = fmaf(a10, a10, fmaf(a11, a11, fmaf(a12, a12, fmaf(a13, a13, sd1))));
        }
        if (n_in > 2) {
            reinterpret_cast<float4*>(mix_out + (size_t)2 * slot_stride + row_off)[idx] = make_float4(a20, a21, a22, a23);
            sd2 = fmaf(a20, a20, fmaf(a21, a21, fmaf(a22, a22, fmaf(a23, a23, sd2))));
        }
    }
    sd0 = warp_sum(sd0);
    if (n_in > 1) sd1 = warp_sum(sd1);
    if (n_in > 2) sd2 = warp_sum(sd2);
    if (lane == 0) {
        red_d[0][0][warp] = sd0;
        if (n_in > 1) red_d[1][0][warp] = sd1;
        if (n_in > 2) red_d[2][0][warp] = sd2;
    }
    __syncthreads();
    if (tid == 0) {
        for (int q = 0; q < n_in; ++q) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) t += red_d[q][0][w];
            inv_d[q] = rsqrtf(t / (float)dim + eps);
        }
    }
    __syncthreads();

    // 3. ctrl_pair_norm_3x straight from L1-resident mix_out & msgs_out!
    barbatos_pdl_launch_dependents();
    const size_t pair_slot_stride = (size_t)rows * 2 * dim;
    const size_t pair_row_off = (size_t)r * (2 * dim);
    for (int idx = tid; idx < n4; idx += 256) {
        const float4 d0 = reinterpret_cast<const float4*>(mix_out + row_off)[idx];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int si = (n_in > 1) ? s : 0;
            const float4 dv = (si == 0) ? d0 : reinterpret_cast<const float4*>(mix_out + (size_t)si * slot_stride + row_off)[idx];
            const float4 mv = reinterpret_cast<const float4*>(msgs_out + (size_t)s * slot_stride + row_off)[idx];
            const float id = inv_d[si], im = inv_m[s];
            float* pbase = pair_out_3x + (size_t)s * pair_slot_stride + pair_row_off;
            reinterpret_cast<float4*>(pbase)[idx] = make_float4(dv.x * id, dv.y * id, dv.z * id, dv.w * id);
            reinterpret_cast<float4*>(pbase + dim)[idx] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
        }
    }
}

// Multi-row super-kernel fusing post_conv_resid + attnres_mix (+ rmsnorm OR ctrl_pair_norm)!
// Keeps resid[2304] hot in SMEM (9 KiB), 0B stack frame, collapsed barriers!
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
    __shared__ const float* sh_p[kMaxMix];
    __shared__ float red_ss[kMaxMix + 1][8];
    __shared__ float red_d[kMaxMix + 1][8];
    __shared__ float s_inv[kMaxMix + 1];
    __shared__ float s_dot[kMaxMix + 1];
    __shared__ float w_eff[kMaxMix + 1];

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool indep_batch = (batch_slots != nullptr);
    const int slot = indep_batch ? barbatos_pdl_load_settled_i32(&batch_slots[r]) : 0;
    if (indep_batch) {
        ring = reinterpret_cast<float*>(ring_tbl[slot]);
    }
    if (tid == 0) {
        sh_p[0] = prior_blocks.s[0]; sh_p[1] = prior_blocks.s[1]; sh_p[2] = prior_blocks.s[2];
        sh_p[3] = prior_blocks.s[3]; sh_p[4] = prior_blocks.s[4]; sh_p[5] = prior_blocks.s[5];
    }
    const int pr = barbatos_pdl_load_settled_i32(&pos[r]);
    const size_t row_off = (size_t)r * dim;
    const float inv_conv = rsqrtf((float)BARBATOS_CONV_LEN + 1.0f);

    // Phase 1: post_conv_resid (+ inline ring update when rows == 1 or indep_batch) + resid ss & dot(query, resid)!
    barbatos_pdl_wait();
    float ss_res = 0.0f;
    float d_res = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        float x0 = x[row_off + c];
        float acc = taps[c * BARBATOS_CONV_LEN + (BARBATOS_CONV_LEN - 1)] * x0;
#pragma unroll
        for (int j = 1; j < BARBATOS_CONV_LEN; ++j) {
            float xj = 0.0f;
            if (r - j >= 0 && (!indep_batch || (batch_slots[r - j] == slot && pos[r - j] == pr - j))) {
                xj = x[(size_t)(r - j) * dim + c];
            } else {
                int p_old = pr - j;
                if (p_old >= 0) {
                    xj = ring[(size_t)(p_old & (BARBATOS_CONV_RING - 1)) * dim + c];
                }
            }
            acc = fmaf(taps[c * BARBATOS_CONV_LEN + (BARBATOS_CONV_LEN - 1 - j)], xj, acc);
        }
        if (inline_ring_upd && pr >= 0) {
            ring[(size_t)(pr & (BARBATOS_CONV_RING - 1)) * dim + c] = x0;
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
    if (lane == 0) { red_ss[n_prior][warp] = ss_res; red_d[n_prior][warp] = d_res; }
    __syncthreads();

    // Phase 2: prior blocks inv_rms & dot(query, block) — ZERO barriers inside the loop!
    const int n4 = dim >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(res_query);
    for (int i = 0; i < n_prior; ++i) {
        const float4* s4 = reinterpret_cast<const float4*>(sh_p[i] + row_off);
        float ss = 0.0f, dq = 0.0f;
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 v = s4[idx];
            const float4 qv = q4[idx];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            dq = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dq))));
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        if (lane == 0) { red_ss[i][warp] = ss; red_d[i][warp] = dq; }
    }
    __syncthreads();

    const int n_total = n_prior + 1;
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i < n_total; ++i) {
            float tss = 0.0f, td = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { tss += red_ss[i][w]; td += red_d[i][w]; }
            const float inv = rsqrtf(tss / (float)dim + eps);
            s_inv[i] = inv;
            const float dot = td * inv * scale;
            s_dot[i] = dot;
            m = fmaxf(m, dot);
        }
        float den = 0.0f;
        for (int i = 0; i < n_total; ++i) {
            const float e = __expf(s_dot[i] - m);
            w_eff[i] = e * s_inv[i];
            den += e;
        }
        const float inv_den = 1.0f / den;
        for (int i = 0; i < n_total; ++i) w_eff[i] *= inv_den;
    }
    __syncthreads();

    // Phase 3: weighted sum (+ fused RMSNorm OR fused ctrl_pair_norm!)
    if (!norm_w && !msg3_for_pair) {
        barbatos_pdl_launch_dependents();
        float4* dst4 = reinterpret_cast<float4*>(final_out + row_off);
        const float4* sr4 = reinterpret_cast<const float4*>(s_res);
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 rv = sr4[idx];
            const float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                const float4 v = reinterpret_cast<const float4*>(sh_p[i] + row_off)[idx];
                const float wi = w_eff[i];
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
            const float4 rv = sr4[idx];
            const float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                const float4 v = reinterpret_cast<const float4*>(sh_p[i] + row_off)[idx];
                const float wi = w_eff[i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            const float4 mv = m4[idx];
            sr4[idx] = make_float4(a0, a1, a2, a3);
            dst4[idx] = make_float4(a0, a1, a2, a3);
            ss_d = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_d))));
            ss_m = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ss_m))));
        }
        ss_d = warp_sum(ss_d);
        ss_m = warp_sum(ss_m);
        if (lane == 0) { red_ss[0][warp] = ss_d; red_d[0][warp] = ss_m; }
        __syncthreads();
        if (tid == 0) {
            float td = 0.0f, tm = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { td += red_ss[0][w]; tm += red_d[0][w]; }
            red_ss[0][0] = rsqrtf(td / (float)dim + eps);
            red_d[0][0] = rsqrtf(tm / (float)dim + eps);
        }
        __syncthreads();
        const float inv_d = red_ss[0][0], inv_m = red_d[0][0];
        float* p_row = pair_out + (size_t)r * (2 * dim);
        float4* p0 = reinterpret_cast<float4*>(p_row);
        float4* p1 = reinterpret_cast<float4*>(p_row + dim);
        barbatos_pdl_launch_dependents();
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 dv = sr4[idx];
            const float4 mv = m4[idx];
            p0[idx] = make_float4(dv.x * inv_d, dv.y * inv_d, dv.z * inv_d, dv.w * inv_d);
            p1[idx] = make_float4(mv.x * inv_m, mv.y * inv_m, mv.z * inv_m, mv.w * inv_m);
        }
    } else {
        float ss_mix = 0.0f;
        float4* sr4 = reinterpret_cast<float4*>(s_res);
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 rv = sr4[idx];
            const float wlast = w_eff[n_prior];
            float a0 = wlast * rv.x, a1 = wlast * rv.y, a2 = wlast * rv.z, a3 = wlast * rv.w;
            for (int i = 0; i < n_prior; ++i) {
                const float4 v = reinterpret_cast<const float4*>(sh_p[i] + row_off)[idx];
                const float wi = w_eff[i];
                a0 = fmaf(wi, v.x, a0); a1 = fmaf(wi, v.y, a1);
                a2 = fmaf(wi, v.z, a2); a3 = fmaf(wi, v.w, a3);
            }
            sr4[idx] = make_float4(a0, a1, a2, a3);
            ss_mix = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, ss_mix))));
        }
        ss_mix = warp_sum(ss_mix);
        if (lane == 0) red_ss[0][warp] = ss_mix;
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tss += red_ss[0][w];
            red_ss[0][0] = rsqrtf(tss / (float)dim + eps);
        }
        __syncthreads();
        const float inv_n = red_ss[0][0];
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* dst4 = reinterpret_cast<float4*>(final_out + row_off);
        barbatos_pdl_launch_dependents();
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 v = sr4[idx];
            const float4 wv = nw4[idx];
            dst4[idx] = make_float4(v.x * inv_n * wv.x, v.y * inv_n * wv.y, v.z * inv_n * wv.z, v.w * inv_n * wv.w);
        }
    }
}

__global__ void logit_softcap_kernel(float* __restrict__ logits, int32_t n, float cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    barbatos_pdl_wait();
    logits[idx] = cap * fast_tanh(logits[idx] / cap);
}

} // namespace

extern "C" {

int32_t barbatos_attnres_mix(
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
    if (rows <= 0) return 0;
    if (n_states <= 0 || n_states > kMaxMix || n_queries <= 0 || n_queries > 4 || dim <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    attnres_mix_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        mp, n_states, queries, n_queries, dim, eps, out, out_stride);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_ctrl_pair_norm(
    const float* dest,
    const float* msg,
    float* pair_out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (dim <= 0) return (int32_t)cudaErrorInvalidValue;
    ctrl_pair_norm_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(dest, msg, pair_out, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_ctrl_blend(
    const float* dest,
    const float* msg,
    const float* gain_out,
    const float* forget_out,
    float* out,
    int32_t rows,
    int32_t dim,
    void* stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    int64_t total = (int64_t)rows * dim;
    ctrl_blend_kernel<<<(uint32_t)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        dest, msg, gain_out, forget_out, out, total);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_ctrl_gain_forget_blend_bf16(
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
    if (rank <= 0 || rank > 128) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 32 && rank <= 64 && (rank & 15) == 0) {
        dim3 grid((dim + 63) / 64, (rows + 63) / 64, 1);
        ctrl_gfb_3x_bf16_tile64_mma_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            dest, 0, msg, z_f32,
            gain_bf16, forget_bf16, gain_bf16, forget_bf16, gain_bf16, forget_bf16,
            out, rows, dim, rank);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2 && rank <= 64) {
        dim3 grid((dim + 15) / 16, (rows + 7) / 8, 1);
        return (int32_t)barbatos_launch_pdl(ctrl_gfb_3x_bf16_tile8_kernel, grid, dim3(128), 0, stream,
            dest, 0, msg, z_f32,
            gain_bf16, forget_bf16, gain_bf16, forget_bf16, gain_bf16, forget_bf16,
            out, rows, dim, rank);
    }
    dim3 grid((dim + 15) / 16, rows);
    return (int32_t)barbatos_launch_pdl(ctrl_gain_forget_blend_bf16_kernel, grid, dim3(128), 0, stream,
        dest, msg, z_f32, gain_bf16, forget_bf16, out, dim, rank);
}

int32_t barbatos_ctrl_pair_norm_3x(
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
    if (dim <= 0) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, 3);
    ctrl_pair_norm_3x_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        dest_base, dest_is_distinct, msg_base, pair_out_3x, rows, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_ctrl_down_bf16(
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
    if (n_slots > 3 || in_dim <= 0) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 32 && (in_dim & 31) == 0 && (((uintptr_t)pair_in) & 15u) == 0u) {
        dim3 grid((rank + 63) / 64, (rows + 63) / 64, n_slots);
        ctrl_down_bf16_tile64_mma_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2) {
        if (n_slots == 1 && rows < 12) {
            dim3 grid(rank, (rows + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(ctrl_down_bf16_tile4_kernel, grid, dim3(128), 0, stream,
                down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
        }
        dim3 grid(rank, (rows + 7) / 8, n_slots);
        return (int32_t)barbatos_launch_pdl(ctrl_down_bf16_tile8_kernel, grid, dim3(128), 0, stream,
            down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
    }
    dim3 grid(rank, rows, n_slots);
    return (int32_t)barbatos_launch_pdl(ctrl_down_bf16_kernel, grid, dim3(128), 0, stream,
        down0, down1, down2, pair_in, z_out, rows, rank, in_dim);
}

int32_t barbatos_ctrl_gfb_3x_bf16(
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
    if (rank <= 0 || rank > 128) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 32 && rank <= 64 && (rank & 15) == 0) {
        dim3 grid((dim + 63) / 64, (rows + 63) / 64, 3);
        ctrl_gfb_3x_bf16_tile64_mma_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            dest_base, dest_is_distinct, msg_base, z_3x,
            g0, f0, g1, f1, g2, f2, out_3x, rows, dim, rank);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2 && rank <= 64) {
        dim3 grid((dim + 15) / 16, (rows + 7) / 8, 3);
        return (int32_t)barbatos_launch_pdl(ctrl_gfb_3x_bf16_tile8_kernel, grid, dim3(128), 0, stream,
            dest_base, dest_is_distinct, msg_base, z_3x,
            g0, f0, g1, f1, g2, f2, out_3x, rows, dim, rank);
    }
    dim3 grid((dim + 15) / 16, rows, 3);
    return (int32_t)barbatos_launch_pdl(ctrl_gfb_3x_bf16_kernel, grid, dim3(128), 0, stream,
        dest_base, dest_is_distinct, msg_base, z_3x,
        g0, f0, g1, f1, g2, f2, out_3x, rows, dim, rank);
}

int32_t barbatos_rmsnorm_multi_f32(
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
    if (n_slots > 3 || dim <= 0) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, n_slots);
    return (int32_t)barbatos_launch_pdl(rmsnorm_multi_f32_kernel, grid, dim3(256), 0, stream,
        x_base, w0, w1, w2, out_base, (SmemQ8_1*)q8_1_out_base, rows, dim, eps);
}

int32_t barbatos_attn_prep_and_store(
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
    if (!is_full && swa_cap <= 0) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, BARBATOS_KV_HEADS);
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(attn_prep_and_store_kernel, grid, dim3(128), 0, stream,
            yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
            k_ring, v_ring, (const uint64_t*)nullptr, (const uint64_t*)nullptr,
            (const uint64_t*)nullptr, (const uint64_t*)nullptr, (const int32_t*)nullptr, (int32_t)0,
            pos, is_full, inline_upd, qk_clip, rel_clip, log_floor, log_alpha, eps,
            swa_k_fp8, swa_v_fp8, swa_cap, fp8_page_pool, page_ids, full_visit_idx, q_out, r_out);
    }
    attn_prep_and_store_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
        k_ring, v_ring, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
        pos, is_full, inline_upd, qk_clip, rel_clip, log_floor, log_alpha, eps,
        swa_k_fp8, swa_v_fp8, swa_cap, fp8_page_pool, page_ids, full_visit_idx, q_out, r_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    const int n_upd = rows < BARBATOS_CONV_RING ? rows : BARBATOS_CONV_RING;
    const int kv_dim = BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    dim3 rgrid((kv_dim + 255) / 256, n_upd);
    ring_update_2x_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(yk, k_ring, yv, v_ring, pos, rows, kv_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_attn_prep_and_store_batch(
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
    if (!is_full && swa_cap <= 0) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, BARBATOS_KV_HEADS);
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(attn_prep_and_store_kernel, grid, dim3(128), 0, stream,
            yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
            (float*)nullptr, (float*)nullptr, k_ring_tbl, v_ring_tbl, swa_k_tbl, swa_v_tbl, batch_slots, batch_page_stride,
            pos, is_full, inline_upd, qk_clip, rel_clip, log_floor, log_alpha, eps,
            (uint8_t*)nullptr, (uint8_t*)nullptr, swa_cap, fp8_page_pool, batch_page_ids, full_visit_idx, q_out, r_out);
    }
    attn_prep_and_store_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        yq, yr, yk, yv, yk_taps, yv_taps, k_conv_w, v_conv_w, q_clip_w, r_clip_w,
        nullptr, nullptr, k_ring_tbl, v_ring_tbl, swa_k_tbl, swa_v_tbl, batch_slots, batch_page_stride,
        pos, is_full, inline_upd, qk_clip, rel_clip, log_floor, log_alpha, eps,
        nullptr, nullptr, swa_cap, fp8_page_pool, batch_page_ids, full_visit_idx, q_out, r_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    const int kv_dim = BARBATOS_KV_HEADS * BARBATOS_HEAD_DIM;
    ring_update_2x_batch_kernel<<<(kv_dim + 63) / 64, 64, 0, (cudaStream_t)stream>>>(
        yk, k_ring_tbl, yv, v_ring_tbl, batch_slots, pos, rows, kv_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_post_conv_resid(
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
    if (dim <= 0) return (int32_t)cudaErrorInvalidValue;
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    dim3 grid((dim + 255) / 256, rows);
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(post_conv_resid_kernel, grid, dim3(256), 0, stream,
            x, taps, ring, (const uint64_t*)nullptr, (const int32_t*)nullptr, resid, pos, out, rows, dim, inline_upd);
    }
    post_conv_resid_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x, taps, ring, nullptr, nullptr, resid, pos, out, rows, dim, inline_upd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    const int n_upd = rows < BARBATOS_CONV_RING ? rows : BARBATOS_CONV_RING;
    dim3 rgrid((dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(x, ring, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_post_conv_resid_batch(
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
    if (dim <= 0) return (int32_t)cudaErrorInvalidValue;
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    dim3 grid((dim + 255) / 256, rows);
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(post_conv_resid_kernel, grid, dim3(256), 0, stream,
            x, taps, (float*)nullptr, ring_tbl, batch_slots, resid, pos, out, rows, dim, inline_upd);
    }
    post_conv_resid_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        x, taps, nullptr, ring_tbl, batch_slots, resid, pos, out, rows, dim, inline_upd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    ring_update_batch_kernel<<<(dim + 63) / 64, 64, 0, (cudaStream_t)stream>>>(
        x, ring_tbl, batch_slots, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_attnres_rmsnorm_q8_1row(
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
    if (rows <= 0) return 0;
    if (n_states <= 0 || n_states > kMaxMix || n_queries <= 0 || n_queries > 3 || dim <= 0 || dim > 2304 || (dim & 31) != 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    return (int32_t)barbatos_launch_pdl(attnres_rmsnorm_q8_1row_kernel, dim3(rows), dim3(256), 0, stream,
        mp, n_states, queries, n_queries, w0, w1, w2, (SmemQ8_1*)q8_1_out_base, rows, dim, eps);
}

int32_t barbatos_loop_pre_ctrl_1row(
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
    if (rows <= 0) return 0;
    if (n_states <= 0 || n_states > kMaxMix || n_in < 1 || n_in > 3 || dim <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    MixPtrs mp{};
    for (int i = 0; i < n_states; ++i) mp.s[i] = state_ptrs_host[i];
    return (int32_t)barbatos_launch_pdl(loop_pre_ctrl_1row_kernel, dim3(rows), dim3(256), 0, stream,
        bank0, bank1, msg_query, mp, n_states, attn_res_query, n_in,
        msgs_out, mix_out, pair_out_3x, rows, dim, eps);
}

int32_t barbatos_post_conv_attnres_rmsnorm_1row(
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
    if (n_prior_blocks < 0 || n_prior_blocks > kMaxMix || dim <= 0 || dim > 2304) {
        return (int32_t)cudaErrorInvalidValue;
    }
    MixPtrs mp{};
    for (int i = 0; i < n_prior_blocks; ++i) mp.s[i] = prior_block_ptrs_host[i];
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(post_conv_attnres_rmsnorm_1row_kernel, dim3(rows), dim3(256), 0, stream,
            x, taps, ring, (const uint64_t*)nullptr, (const int32_t*)nullptr, resid_add, pos, resid_out, mp, n_prior_blocks, res_query, norm_w,
            msg3_for_pair, pair_out, final_out, inline_upd, dim, eps);
    }
    post_conv_attnres_rmsnorm_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        x, taps, ring, nullptr, nullptr, resid_add, pos, resid_out, mp, n_prior_blocks, res_query, norm_w,
        msg3_for_pair, pair_out, final_out, inline_upd, dim, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;
    const int n_upd = rows < BARBATOS_CONV_RING ? rows : BARBATOS_CONV_RING;
    dim3 rgrid((dim + 255) / 256, n_upd);
    ring_update_kernel<<<rgrid, 256, 0, (cudaStream_t)stream>>>(x, ring, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_post_conv_attnres_rmsnorm_batch(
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
    if (n_prior_blocks < 0 || n_prior_blocks > kMaxMix || dim <= 0 || dim > 2304) {
        return (int32_t)cudaErrorInvalidValue;
    }
    MixPtrs mp{};
    for (int i = 0; i < n_prior_blocks; ++i) mp.s[i] = prior_block_ptrs_host[i];
    const int32_t inline_upd = (rows <= (BARBATOS_CONV_RING - BARBATOS_CONV_LEN + 1)) ? 1 : 0;
    if (inline_upd) {
        return (int32_t)barbatos_launch_pdl(post_conv_attnres_rmsnorm_1row_kernel, dim3(rows), dim3(256), 0, stream,
            x, taps, (float*)nullptr, ring_tbl, batch_slots, resid_add, pos, resid_out, mp, n_prior_blocks,
            res_query, norm_w, msg3_for_pair, pair_out, final_out, inline_upd, dim, eps);
    }
    post_conv_attnres_rmsnorm_1row_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        x, taps, nullptr, ring_tbl, batch_slots, resid_add, pos, resid_out, mp, n_prior_blocks,
        res_query, norm_w, msg3_for_pair, pair_out, final_out, inline_upd, dim, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;
    ring_update_batch_kernel<<<(dim + 63) / 64, 64, 0, (cudaStream_t)stream>>>(
        x, ring_tbl, batch_slots, pos, rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_logit_softcap_f32(float* logits, int32_t n, float cap, void* stream) {
    if (n <= 0 || cap <= 0.0f) return 0;
    return (int32_t)barbatos_launch_pdl(logit_softcap_kernel, dim3((uint32_t)(((int64_t)n + 255) / 256)), dim3(256), 0, stream, logits, n, cap);
}

} // extern "C"
