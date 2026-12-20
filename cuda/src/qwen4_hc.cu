// barbatos/cuda/src/qwen4_hc.cu
// Qwen4-35B-A3B 4-stream Hyper-Connection Gated-Residual kernels.
// Compiled WITHOUT --use_fast_math (build.rs) for strict IEEE FP32 precision across 40 layers + loop passes.

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>

namespace {

static inline bool q8_hc_lowbatch_opt_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_QWEN4_Q8_LOWBATCH_OPT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

struct __align__(16) HcSmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float warp_max_hc(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum_hc(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoid_exact(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_exact(float x) {
    return x / (1.0f + expf(-x));
}

// Replicate single-stream token embeddings [rows, H] -> 4-stream HC state [rows, hc_count * H]
__global__ void qwen4_hc_expand_kernel(
    const float* __restrict__ x,
    float* __restrict__ h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    barbatos_pdl_wait();
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * hc_count * h_dim;
    if (idx < total) {
        const int32_t r = (int32_t)(idx / ((int64_t)hc_count * h_dim));
        const int32_t c = (int32_t)(idx % h_dim);
        h_out[idx] = x[(size_t)r * h_dim + c];
    }
    barbatos_pdl_launch_dependents();
}

// Grouped RMSNorm over `hc_count` streams of width `h_dim`:
//   out[r, s, c] = h[r, s, c] * rsqrt(mean_c(h[r, s, :]^2) + eps) * w[s * h_dim + c]
// Note: `w` already has "+1.0" folded in at pack time!
// Grid: (rows * hc_count), Block: 256
__global__ void qwen4_hc_group_rmsnorm_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t h_dim,
    int32_t hc_count,
    float eps
) {
    const int rs = blockIdx.x;
    const int s = rs % hc_count;
    const float* src = h + (size_t)rs * h_dim;
    float* dst = out + (size_t)rs * h_dim;
    const float* ws = w + (size_t)s * h_dim;

    barbatos_pdl_wait();
    const bool aligned4 = ((h_dim & 3) == 0) && ((((uintptr_t)src | (uintptr_t)ws | (uintptr_t)dst) & 15u) == 0);
    float sum_sq = 0.0f;
    if (aligned4) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int n4 = h_dim >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (int c = threadIdx.x; c < h_dim; c += blockDim.x) {
            const float v = src[c];
            sum_sq += v * v;
        }
    }
    sum_sq = warp_sum_hc(sum_sq);
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        acc = warp_sum_hc(acc);
        if (lane == 0) s_warp[0] = rsqrtf(acc / (float)h_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    barbatos_pdl_launch_dependents();
    if (aligned4) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const float4* ws4 = reinterpret_cast<const float4*>(ws);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const int n4 = h_dim >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = src4[i];
            const float4 g = ws4[i];
            dst4[i] = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y, v.z * inv_rms * g.z, v.w * inv_rms * g.w);
        }
    } else {
        for (int c = threadIdx.x; c < h_dim; c += blockDim.x) {
            dst[c] = src[c] * inv_rms * ws[c];
        }
    }
}

// In-place z[i] = silu(z[i] / hc_count) for the low-rank bottleneck [rows, hc_lowrank]
__global__ void qwen4_hc_silu_div_kernel(float* __restrict__ z, int64_t n, float inv_hc) {
    barbatos_pdl_wait();
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = silu_exact(z[i] * inv_hc);
    }
    barbatos_pdl_launch_dependents();
}

// Fused Prefill SiLU(z / hc_count) -> Q8_1 quantization + optional deterministic 4-stream inject reduction.
// Eliminates separate hc_silu_div + quantize_q8_1 + bf16_gemm(hc_inject) launches (80x per prefill chunk).
// Grid: (rows), Block: 256 (8 warps = 1 warp per 32-element Q8_1 block for lowrank=256).
__global__ void __launch_bounds__(256) qwen4_hc_silu_div_q8_kernel(
    const float* __restrict__ z_in,
    HcSmemQ8_1* __restrict__ z_q8_out,
    const float* __restrict__ inj_partials, // optional [rows, 4, 4] (may be nullptr)
    float* __restrict__ inj_out,            // optional [rows, 4] (may be nullptr)
    int32_t lowrank,
    float inv_hc
) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = lowrank >> 5;
    const float* z_row = z_in + (size_t)r * lowrank;
    HcSmemQ8_1* q_dst = z_q8_out + (size_t)r * n_blocks;
    constexpr float kInv127 = 1.0f / 127.0f;

    barbatos_pdl_wait();
    for (int b = warp; b < n_blocks; b += 8) {
        const float y = silu_exact(z_row[(b << 5) + lane] * inv_hc);
        const float amax = warp_max_hc(fabsf(y));
        const float d = (amax > 1e-30f) ? (amax * kInv127) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        const int32_t w0 = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 4);
        const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 8);
        const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 12);
        if (lane == 0 || lane == 16) {
            *reinterpret_cast<int4*>(&q_dst[b].qs[lane >> 2]) = make_int4(w0, w1, w2, w3);
        }
        if (lane == 0) q_dst[b].d = d;
    }
    if (inj_partials != nullptr && inj_out != nullptr && threadIdx.x < 4) {
        const float* p = inj_partials + (size_t)r * 16;
        const int j = threadIdx.x;
        inj_out[(size_t)r * 4 + j] = p[j] + p[4 + j] + p[8 + j] + p[12 + j];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Reduce 4-stream normed state with sigmoid mix weights:
//   mixed[r, c] = (1 / hc_count) * sum_{s=0..hc_count-1} sigmoid(up_logits[r, s, c]) * h_norm[r, s, c]
__global__ void qwen4_hc_mix_kernel(
    const float* __restrict__ h_norm,
    const float* __restrict__ up_logits,
    float* __restrict__ mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    barbatos_pdl_wait();
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * h_dim;
    if (idx < total) {
        const int32_t r = (int32_t)(idx / h_dim);
        const int32_t c = (int32_t)(idx % h_dim);
        const size_t row_off = (size_t)r * hc_count * h_dim;
        float acc = 0.0f;
        for (int s = 0; s < hc_count; ++s) {
            const size_t p = row_off + (size_t)s * h_dim + c;
            acc += sigmoid_exact(up_logits[p]) * h_norm[p];
        }
        mixed_out[idx] = acc / (float)hc_count;
    }
    barbatos_pdl_launch_dependents();
}

// Simple mean across `hc_count` hyper-connection streams: out[r, c] = (1/hc_count) * sum_s h[r, s, c]
__global__ void qwen4_hc_mean_kernel(
    const float* __restrict__ h,
    float* __restrict__ out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    barbatos_pdl_wait();
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * h_dim;
    if (idx < total) {
        const int32_t r = (int32_t)(idx / h_dim);
        const int32_t c = (int32_t)(idx % h_dim);
        const size_t row_off = (size_t)r * hc_count * h_dim;
        float acc = 0.0f;
        for (int s = 0; s < hc_count; ++s) {
            acc += h[row_off + (size_t)s * h_dim + c];
        }
        out[idx] = acc / (float)hc_count;
    }
    barbatos_pdl_launch_dependents();
}

// Post-branch gated injection into all `hc_count` streams:
//   h[r, s, c] += branch_out[r, c] * (2.0 * sigmoid(inj_logits[r, s] / hc_count))
// Grid: (rows, hc_count), Block: 256 — rows in blockIdx.x avoids 65,535 gridDim.y cap at 320K!
__global__ void __launch_bounds__(256) qwen4_hc_inject_add_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ branch_out,
    const float* __restrict__ inj_logits,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    if (s >= hc_count || r >= rows) return;
    barbatos_pdl_wait();
    const float w = 2.0f * sigmoid_exact(inj_logits[(size_t)r * hc_count + s] / (float)hc_count);
    float* h_s = h_inout + ((size_t)r * hc_count + s) * h_dim;
    const float* b_r = branch_out + (size_t)r * h_dim;
    if (((h_dim & 3) == 0) && ((((uintptr_t)h_s | (uintptr_t)b_r) & 15u) == 0)) {
        float4* h4 = reinterpret_cast<float4*>(h_s);
        const float4* b4 = reinterpret_cast<const float4*>(b_r);
        const int n4 = h_dim >> 2;
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 hv = h4[i];
            const float4 bv = b4[i];
            hv.x = fmaf(bv.x, w, hv.x);
            hv.y = fmaf(bv.y, w, hv.y);
            hv.z = fmaf(bv.z, w, hv.z);
            hv.w = fmaf(bv.w, w, hv.w);
            h4[i] = hv;
        }
    } else {
        for (int c = threadIdx.x; c < h_dim; c += 256) {
            h_s[c] = fmaf(b_r[c], w, h_s[c]);
        }
    }
    barbatos_pdl_launch_dependents();
}

// Gen-4 looped exit blend: h_out[i] = (1 - alpha) * h_pass0[i] + alpha * h_pass1[i]
__global__ void qwen4_loop_exit_blend_kernel(
    const float* __restrict__ h_pass0,
    float* __restrict__ h_pass1_inout,
    int64_t n,
    float alpha
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        h_pass1_inout[i] = (1.0f - alpha) * h_pass0[i] + alpha * h_pass1_inout[i];
    }
}

// Gen-5 Adaptive Contraction-Gated Norm-Preserving 4-Stream HC Loop Exit Blend (strict IEEE FP32):
//   For each row r and HC stream s in [0..hc_count):
//     n0 = ||h0||_2, n1 = ||h1||_2, cos = <h0,h1>/(n0*n1+eps), delta = ||h1-h0||_2/(n0+eps)
//     rho = clamp(n0 / (n1 + eps), 0.85, 1.15)  (soft radial norm preservation prevents blowup!)
//     g_stab = sigmoid(6.0 * (cos - 0.35))      (damps off-manifold / orthogonal-negative drift)
//     g_jump = 1 / (1 + max(0, delta - 0.85)^2) (damps large oscillatory jumps)
//     alpha_eff = clamp(alpha_base * g_stab * g_jump * (1.0 + 0.35 * (1.0 - fmaxf(cos, 0.0))),
//                       0.08, fminf(0.60, 1.4 * alpha_base))
//     h_out = (1 - alpha_eff) * h0 + alpha_eff * (rho * h1)
//   Also writes `out_drift[r * hc_count + s] = delta` for Level-2 LoopDivergenceProbe / EVOI!
// Grid: (rows * hc_count), Block: 256
__global__ void __launch_bounds__(256) qwen4_loop_adaptive_blend_kernel(
    const float* __restrict__ h_pass0,
    float* __restrict__ h_pass1_inout,
    float* __restrict__ out_drift,  // optional [rows * hc_count] (may be nullptr)
    int32_t h_dim,
    float alpha_base
) {
    const int rs = blockIdx.x;
    const float* a = h_pass0 + (size_t)rs * h_dim;
    float* b = h_pass1_inout + (size_t)rs * h_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float s_n0 = 0.0f, s_n1 = 0.0f, s_dot = 0.0f;
    for (int c = tid; c < h_dim; c += 256) {
        const float v0 = a[c];
        const float v1 = b[c];
        s_n0 += v0 * v0;
        s_n1 += v1 * v1;
        s_dot += v0 * v1;
    }
    s_n0 = warp_sum_hc(s_n0);
    s_n1 = warp_sum_hc(s_n1);
    s_dot = warp_sum_hc(s_dot);

    __shared__ float sm_n0[8], sm_n1[8], sm_dot[8];
    __shared__ float s_alpha_eff, s_rho;
    if (lane == 0) {
        sm_n0[warp] = s_n0;
        sm_n1[warp] = s_n1;
        sm_dot[warp] = s_dot;
    }
    __syncthreads();
    if (warp == 0) {
        float tn0 = (lane < 8) ? sm_n0[lane] : 0.0f;
        float tn1 = (lane < 8) ? sm_n1[lane] : 0.0f;
        float tdot = (lane < 8) ? sm_dot[lane] : 0.0f;
        tn0 = warp_sum_hc(tn0);
        tn1 = warp_sum_hc(tn1);
        tdot = warp_sum_hc(tdot);
        if (lane == 0) {
            const float n0 = sqrtf(fmaxf(tn0, 1e-12f));
            const float n1 = sqrtf(fmaxf(tn1, 1e-12f));
            const float cos_s = fminf(1.0f, fmaxf(-1.0f, tdot / (n0 * n1 + 1e-12f)));
            // Soft radial norm preservation without lower clamp so Pass-1 norm blowups are fully damped!
            const float rho = fminf(1.25f, n0 / (n1 + 1e-12f));
            // Pure angular divergence on norm-matched h1 (free of radial growth pollution!): sqrt(2*(1 - cos))
            const float angular_delta = sqrtf(fmaxf(0.0f, 2.0f * (1.0f - cos_s)));
            const float g_stab = (cos_s <= 0.0f) ? 0.0f : sigmoid_exact(6.0f * (cos_s - 0.35f));
            const float ex = fmaxf(0.0f, angular_delta - 0.65f);
            const float g_jump = 1.0f / (1.0f + ex * ex);
            const float boost = 1.0f + 0.35f * (1.0f - fmaxf(cos_s, 0.0f));
            const float a_max = fminf(0.60f, 1.40f * alpha_base);
            // a_min = 0.0: catastrophic divergence cleanly falls back to pure Pass 0 instead of leaking norm spikes!
            const float raw_a = alpha_base * g_stab * g_jump * boost;
            s_alpha_eff = fminf(a_max, fmaxf(0.0f, raw_a));
            s_rho = rho;
            if (out_drift != nullptr) {
                out_drift[rs] = angular_delta;
            }
        }
    }
    __syncthreads();
    const float ae = s_alpha_eff;
    const float one_m = 1.0f - ae;
    const float ae_rho = ae * s_rho;
    for (int c = tid; c < h_dim; c += 256) {
        b[c] = one_m * a[c] + ae_rho * b[c];
    }
}

// Fused 1-row HC down-proj + silu(z/hc) + optional inject-proj in ONE launch (replaces 3 launches x 144 calls!)
// Grid: (lowrank + (inject_w ? hc_count : 0)), Block: 128 (4-warp split-K = 1,040 warps saturating 188 Blackwell SMs!)
__global__ void __launch_bounds__(128) qwen4_hc_down_silu_inject_1row_kernel(
    const uint16_t* __restrict__ down_bf16,    // [lowrank, hc_dim]
    const uint16_t* __restrict__ inject_bf16,  // [hc_count, hc_dim] or nullptr
    const float* __restrict__ h_norm,          // [hc_dim]
    float* __restrict__ z_out,                 // [lowrank]
    float* __restrict__ inj_out,               // [hc_count] or nullptr
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count
) {
    const int o = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_inj = (o >= lowrank);
    const uint16_t* w_row = is_inj
        ? (inject_bf16 + (size_t)(o - lowrank) * hc_dim)
        : (down_bf16 + (size_t)o * hc_dim);

    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const float4* xv = reinterpret_cast<const float4*>(h_norm);
    const int n8 = hc_dim >> 3;

    barbatos_pdl_wait();
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 u = __ldg(&wv[i]);
        __nv_bfloat162 b0, b1, b2, b3;
        *reinterpret_cast<uint32_t*>(&b0) = u.x;
        *reinterpret_cast<uint32_t*>(&b1) = u.y;
        *reinterpret_cast<uint32_t*>(&b2) = u.z;
        *reinterpret_cast<uint32_t*>(&b3) = u.w;
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        const float4 x0 = xv[i * 2];
        const float4 x1 = xv[i * 2 + 1];
        acc = fmaf(f0.x, x0.x, acc);
        acc = fmaf(f0.y, x0.y, acc);
        acc = fmaf(f1.x, x0.z, acc);
        acc = fmaf(f1.y, x0.w, acc);
        acc = fmaf(f2.x, x1.x, acc);
        acc = fmaf(f2.y, x1.y, acc);
        acc = fmaf(f3.x, x1.z, acc);
        acc = fmaf(f3.y, x1.w, acc);
    }
    acc = warp_sum_hc(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        if (is_inj) {
            inj_out[o - lowrank] = tot;
        } else {
            z_out[o] = silu_exact(tot / (float)hc_count);
        }
    }
}

// Fused 1-row HC up-proj + sigmoid mix reduction (replaces 2 launches + eliminates 32KB hc_up write/read x 144 calls!)
// Grid: ((h_dim + 3) / 4), Block: 128 (4 warps/CTA = 1 warp per output channel c in [0..h_dim)).
// Loads hc_z ONCE into registers and computes all 4 stream up-logits + sigmoid weighted reduction in registers!
__global__ void __launch_bounds__(128) qwen4_hc_up_mix_1row_kernel(
    const uint16_t* __restrict__ up_bf16,  // [4 * h_dim, lowrank]
    const float* __restrict__ hc_z,        // [lowrank]
    const float* __restrict__ h_norm,      // [4 * h_dim]
    float* __restrict__ mixed_out,         // [h_dim]
    int32_t h_dim,
    int32_t lowrank
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    if (c >= h_dim) return;

    const float4* xv = reinterpret_cast<const float4*>(hc_z);
    const int n8 = lowrank >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(up_bf16 + (size_t)(0 * h_dim + c) * lowrank);
    const uint4* w1 = reinterpret_cast<const uint4*>(up_bf16 + (size_t)(1 * h_dim + c) * lowrank);
    const uint4* w2 = reinterpret_cast<const uint4*>(up_bf16 + (size_t)(2 * h_dim + c) * lowrank);
    const uint4* w3 = reinterpret_cast<const uint4*>(up_bf16 + (size_t)(3 * h_dim + c) * lowrank);

    barbatos_pdl_wait();
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const float4 x0 = xv[i * 2];
        const float4 x1 = xv[i * 2 + 1];

        auto acc_stream = [&](const uint4* wp, float& acc) {
            const uint4 u = __ldg(&wp[i]);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<uint32_t*>(&b0) = u.x;
            *reinterpret_cast<uint32_t*>(&b1) = u.y;
            *reinterpret_cast<uint32_t*>(&b2) = u.z;
            *reinterpret_cast<uint32_t*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            acc = fmaf(f0.x, x0.x, acc);
            acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc);
            acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc);
            acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc);
            acc = fmaf(f3.y, x1.w, acc);
        };
        acc_stream(w0, d0);
        acc_stream(w1, d1);
        acc_stream(w2, d2);
        acc_stream(w3, d3);
    }
    d0 = warp_sum_hc(d0);
    d1 = warp_sum_hc(d1);
    d2 = warp_sum_hc(d2);
    d3 = warp_sum_hc(d3);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        const float m =
            sigmoid_exact(d0) * h_norm[0 * h_dim + c] +
            sigmoid_exact(d1) * h_norm[1 * h_dim + c] +
            sigmoid_exact(d2) * h_norm[2 * h_dim + c] +
            sigmoid_exact(d3) * h_norm[3 * h_dim + c];
        mixed_out[c] = m * 0.25f;
    }
}

// ============================================================================
// Fused Q8_0 SoA 1-Row HC Kernels (2x less HBM bandwidth: 0.65 GB vs 1.22 GB/tok!)
// ============================================================================

// Fused 1-row group RMSNorm + Q8_1 quantization into `q8_out[hc_count * (h_dim/32)]` in ONE 4-CTA launch!
// Grid: (hc_count), Block: 256 (8 warps/stream -> each warp quantizes 8 Q8_1 blocks of 32 floats!)
__global__ void __launch_bounds__(256) qwen4_hc_group_rmsnorm_q8_1row_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    HcSmemQ8_1* __restrict__ out_q8,
    int32_t h_dim,
    float eps
) {
    const int s = blockIdx.x;
    const float* src = h + (size_t)s * h_dim;
    float* dst = out_f32 + (size_t)s * h_dim;
    const float* ws = w + (size_t)s * h_dim;
    const int n_blocks = h_dim >> 5;
    HcSmemQ8_1* q_dst = out_q8 + (size_t)s * n_blocks;

    barbatos_pdl_wait();
    float sum_sq = 0.0f;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const int n4 = h_dim >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float4 v = src4[i];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }
    sum_sq = warp_sum_hc(sum_sq);
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < 8) ? s_warp[lane] : 0.0f;
        acc = warp_sum_hc(acc);
        if (lane == 0) s_warp[0] = rsqrtf(acc / (float)h_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int b = warp; b < n_blocks; b += 8) {
        if (b + 8 >= n_blocks) barbatos_pdl_launch_dependents();
        const int c = (b << 5) + lane;
        const float y = src[c] * inv_rms * ws[c];
        dst[c] = y;
        const float amax = warp_max_hc(fabsf(y));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            q_dst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) q_dst[b].d = d;
    }
}

// Fused 1-row post-branch HC inject-add + next-branch group RMSNorm + Q8_1 quantize in ONE 4-CTA launch!
// Replaces `hc_inject_add` (32 CTAs) + `hc_group_rmsnorm_q8_1row` (4 CTAs) and eliminates 64 KB h_cur round-trip!
__global__ void __launch_bounds__(256) qwen4_hc_inject_rmsnorm_q8_1row_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ branch_out,
    const float* __restrict__ inj_logits,
    const float* __restrict__ next_norm_w,
    float* __restrict__ out_f32,
    HcSmemQ8_1* __restrict__ out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps
) {
    const int s = blockIdx.x;
    float* h_s = h_inout + (size_t)s * h_dim;
    float* dst = out_f32 + (size_t)s * h_dim;
    const float* ws = next_norm_w + (size_t)s * h_dim;
    const int n_blocks = h_dim >> 5;
    HcSmemQ8_1* q_dst = out_q8 + (size_t)s * n_blocks;

    barbatos_pdl_wait();
    const float w_inj = 2.0f * sigmoid_exact(inj_logits[s] / (float)hc_count);
    float sum_sq = 0.0f;
    float4* h4 = reinterpret_cast<float4*>(h_s);
    const float4* b4 = reinterpret_cast<const float4*>(branch_out);
    const int n4 = h_dim >> 2;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 hv = h4[i];
        const float4 bv = b4[i];
        hv.x = fmaf(bv.x, w_inj, hv.x);
        hv.y = fmaf(bv.y, w_inj, hv.y);
        hv.z = fmaf(bv.z, w_inj, hv.z);
        hv.w = fmaf(bv.w, w_inj, hv.w);
        h4[i] = hv;
        sum_sq = fmaf(hv.x, hv.x, sum_sq);
        sum_sq = fmaf(hv.y, hv.y, sum_sq);
        sum_sq = fmaf(hv.z, hv.z, sum_sq);
        sum_sq = fmaf(hv.w, hv.w, sum_sq);
    }
    sum_sq = warp_sum_hc(sum_sq);
    __shared__ float s_warp[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < 8) ? s_warp[lane] : 0.0f;
        acc = warp_sum_hc(acc);
        if (lane == 0) s_warp[0] = rsqrtf(acc / (float)h_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int b = warp; b < n_blocks; b += 8) {
        if (b + 8 >= n_blocks) barbatos_pdl_launch_dependents();
        const int c = (b << 5) + lane;
        const float y = h_s[c] * inv_rms * ws[c];
        dst[c] = y;
        const float amax = warp_max_hc(fabsf(y));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            q_dst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) q_dst[b].d = d;
    }
}

// Fused 1-row Q8_0 SoA HC down-proj + silu(z/hc) + optional BF16 inject-proj in ONE launch!
// Grid: (lowrank + (inject_w ? hc_count : 0)), Block: 128 (4-warp split-K = 1,040 warps across 188 SMs!)
__global__ void __launch_bounds__(128) qwen4_hc_down_q8_silu_inject_1row_kernel(
    const uint8_t* __restrict__ down_q8_soa,   // Q8_0 SoA [lowrank, hc_dim]
    const uint16_t* __restrict__ inject_bf16,  // BF16 [hc_count, hc_dim] or nullptr
    const HcSmemQ8_1* __restrict__ h_q8,       // [hc_dim / 32]
    const float* __restrict__ h_norm,          // [hc_dim] (only for inject_bf16)
    float* __restrict__ z_out,                 // [lowrank]
    float* __restrict__ inj_out,               // [hc_count] or nullptr
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count
) {
    const int o = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    barbatos_pdl_wait();
    if (o >= lowrank) {
        const uint16_t* w_row = inject_bf16 + (size_t)(o - lowrank) * hc_dim;
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const float4* xv = reinterpret_cast<const float4*>(h_norm);
        const int n8 = hc_dim >> 3;
        float acc = 0.0f;
        for (int i = tid; i < n8; i += 128) {
            const uint4 u = __ldg(&wv[i]);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<uint32_t*>(&b0) = u.x;
            *reinterpret_cast<uint32_t*>(&b1) = u.y;
            *reinterpret_cast<uint32_t*>(&b2) = u.z;
            *reinterpret_cast<uint32_t*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            const float4 x0 = xv[i * 2];
            const float4 x1 = xv[i * 2 + 1];
            acc = fmaf(f0.x, x0.x, acc);
            acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc);
            acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc);
            acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc);
            acc = fmaf(f3.y, x1.w, acc);
        }
        acc = warp_sum_hc(acc);
        __shared__ float s_w[4];
        if (lane == 0) s_w[warp] = acc;
        __syncthreads();
        barbatos_pdl_launch_dependents();
        if (tid == 0) {
            inj_out[o - lowrank] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        }
        return;
    }

    const int n_blocks = hc_dim >> 5; // 256 blocks
    const int sub_blk = tid >> 1;     // 0..63 (64 blocks per step across 128 threads!)
    const int half_b = tid & 1;       // 0 or 1
    const int4* wq4 = reinterpret_cast<const int4*>(down_q8_soa + (size_t)o * hc_dim);
    const uint16_t* wds = reinterpret_cast<const uint16_t*>(down_q8_soa + (size_t)lowrank * hc_dim)
        + (size_t)o * n_blocks;

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 64) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = __ldg(&wq4[b * 2 + half_b]);
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = __ldg(&wds[b]);
            const int4 x16 = *reinterpret_cast<const int4*>(&h_q8[b].qs[half_b * 4]);
            const float dx = h_q8[b].d;
            int32_t dot = __dp4a(w16.x, x16.x, 0);
            dot = __dp4a(w16.y, x16.y, dot);
            dot = __dp4a(w16.z, x16.z, dot);
            dot = __dp4a(w16.w, x16.w, dot);
            acc = fmaf(__half2float(dh) * dx, (float)dot, acc);
        }
    }
    acc = warp_sum_hc(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        z_out[o] = silu_exact(tot / (float)hc_count);
    }
}

// Fused 1-row Q8_0 SoA HC up-proj + sigmoid mix reduction (quantizes hc_z[256] in SMEM in 2 steps -> ZERO global Q8 write!)
// Grid: ((h_dim + 3) / 4), Block: 128 (4 warps/CTA = 1 warp/channel c; for lowrank=256, 8 Q8_1 blocks -> 1 single half-warp step!)
__global__ void __launch_bounds__(128) qwen4_hc_up_q8_mix_1row_kernel(
    const uint8_t* __restrict__ up_q8_soa, // Q8_0 SoA [4 * h_dim, lowrank]
    const float* __restrict__ hc_z,        // [lowrank]
    const float* __restrict__ h_norm,      // [4 * h_dim]
    float* __restrict__ mixed_out,         // [h_dim]
    int32_t h_dim,
    int32_t lowrank
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = lowrank >> 5; // 8 blocks for lowrank=256

    barbatos_pdl_wait();
    __shared__ HcSmemQ8_1 s_z[16]; // supports lowrank <= 512 (768 B SMEM!)
    for (int b = warp; b < n_blocks; b += 4) {
        const float v = hc_z[(b << 5) + lane];
        const float amax = warp_max_hc(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            s_z[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) s_z[b].d = d;
    }
    __syncthreads();

    const int c = blockIdx.x * 4 + warp;
    if (c >= h_dim) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)4 * h_dim * lowrank);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (n_blocks == 8) {
        // 32/32 lanes active! Lanes 0..15 do streams (0, 1); lanes 16..31 do streams (2, 3)!
        const int b = lane & 7;
        const int half_b = (lane >> 3) & 1;
        const int s_base = (lane >> 4) * 2;
        const int4 x16 = *reinterpret_cast<const int4*>(&s_z[b].qs[half_b * 4]);
        const float dx = s_z[b].d;

        const int row0 = (s_base + 0) * h_dim + c;
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row0 * lowrank) + (b * 2 + half_b));
        __half dh0; *reinterpret_cast<uint16_t*>(&dh0) = __ldg(&ds_base[(size_t)row0 * 8 + b]);
        int32_t t0 = __dp4a(w0.x, x16.x, 0);
        t0 = __dp4a(w0.y, x16.y, t0);
        t0 = __dp4a(w0.z, x16.z, t0);
        t0 = __dp4a(w0.w, x16.w, t0);
        float p0 = __half2float(dh0) * dx * (float)t0;

        const int row1 = (s_base + 1) * h_dim + c;
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row1 * lowrank) + (b * 2 + half_b));
        __half dh1; *reinterpret_cast<uint16_t*>(&dh1) = __ldg(&ds_base[(size_t)row1 * 8 + b]);
        int32_t t1 = __dp4a(w1.x, x16.x, 0);
        t1 = __dp4a(w1.y, x16.y, t1);
        t1 = __dp4a(w1.z, x16.z, t1);
        t1 = __dp4a(w1.w, x16.w, t1);
        float p1 = __half2float(dh1) * dx * (float)t1;

#pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, m);
            p1 += __shfl_xor_sync(0xffffffffu, p1, m);
        }
        d0 = p0;
        d1 = p1;
        d2 = __shfl_sync(0xffffffffu, p0, 16);
        d3 = __shfl_sync(0xffffffffu, p1, 16);
    } else {
        const int sub_blk = lane >> 1;
        const int half_b = lane & 1;
        for (int b0 = 0; b0 < n_blocks; b0 += 16) {
            const int b = b0 + sub_blk;
            if (b < n_blocks) {
                const int4 x16 = *reinterpret_cast<const int4*>(&s_z[b].qs[half_b * 4]);
                const float dx = s_z[b].d;

                auto dot_stream = [&](int s_idx, float& acc) {
                    const int row = s_idx * h_dim + c;
                    const int4* wq4 = reinterpret_cast<const int4*>(up_q8_soa + (size_t)row * lowrank);
                    const int4 w16 = __ldg(&wq4[b * 2 + half_b]);
                    __half dh; *reinterpret_cast<uint16_t*>(&dh) = __ldg(&ds_base[(size_t)row * n_blocks + b]);
                    int32_t dot = __dp4a(w16.x, x16.x, 0);
                    dot = __dp4a(w16.y, x16.y, dot);
                    dot = __dp4a(w16.z, x16.z, dot);
                    dot = __dp4a(w16.w, x16.w, dot);
                    acc = fmaf(__half2float(dh) * dx, (float)dot, acc);
                };
                dot_stream(0, d0);
                dot_stream(1, d1);
                dot_stream(2, d2);
                dot_stream(3, d3);
            }
        }
        d0 = warp_sum_hc(d0);
        d1 = warp_sum_hc(d1);
        d2 = warp_sum_hc(d2);
        d3 = warp_sum_hc(d3);
    }
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        const float m =
            sigmoid_exact(d0) * h_norm[0 * h_dim + c] +
            sigmoid_exact(d1) * h_norm[1 * h_dim + c] +
            sigmoid_exact(d2) * h_norm[2 * h_dim + c] +
            sigmoid_exact(d3) * h_norm[3 * h_dim + c];
        mixed_out[c] = m * 0.25f;
    }
}

// Fused 1-row Q8_0 SoA HC up-proj + sigmoid mix + direct Q8_1 quantization into `q8_out[h_dim / 32]`!
// Eliminates all 73 separate 1-CTA `barbatos_quantize_q8_1_f32` launches before GDN/QSA/lm_head!
// Grid: (h_dim / 32) = 64 CTAs (1 CTA per 32-element Q8_1 block), Block: 512 (16 warps = 2 channels/warp!)
__global__ void __launch_bounds__(512) qwen4_hc_up_q8_mix_q8_1row_kernel(
    const uint8_t* __restrict__ up_q8_soa, // Q8_0 SoA [4 * h_dim, lowrank]
    const float* __restrict__ hc_z,        // [lowrank]
    const float* __restrict__ h_norm,      // [4 * h_dim]
    float* __restrict__ mixed_out,         // [h_dim] (optional, may be nullptr)
    HcSmemQ8_1* __restrict__ q8_out,       // [h_dim / 32]
    int32_t h_dim,
    int32_t lowrank
) {
    const int warp = threadIdx.x >> 5;  // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const int blk_idx = blockIdx.x;     // 0..63
    const int c_base = blk_idx * 32;
    const int n_blocks = lowrank >> 5;  // 8 for lowrank=256

    barbatos_pdl_wait();
    __shared__ HcSmemQ8_1 s_z[16];
    __shared__ float s_m[32];
    if (warp < n_blocks) {
        const int b = warp;
        const float v = hc_z[(b << 5) + lane];
        const float amax = warp_max_hc(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            s_z[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) s_z[b].d = d;
    }
    __syncthreads();

    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)4 * h_dim * lowrank);
    const int b = lane & 7;
    const int half_b = (lane >> 3) & 1;
    const int s_base = (lane >> 4) * 2;
    const int4 x16 = *reinterpret_cast<const int4*>(&s_z[b].qs[half_b * 4]);
    const float dx = s_z[b].d;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_c = warp + p * 16;
        const int c = c_base + local_c;
        const int row0 = (s_base + 0) * h_dim + c;
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row0 * lowrank) + (b * 2 + half_b));
        __half dh0; *reinterpret_cast<uint16_t*>(&dh0) = __ldg(&ds_base[(size_t)row0 * 8 + b]);
        int32_t t0 = __dp4a(w0.x, x16.x, 0);
        t0 = __dp4a(w0.y, x16.y, t0);
        t0 = __dp4a(w0.z, x16.z, t0);
        t0 = __dp4a(w0.w, x16.w, t0);
        float p0 = __half2float(dh0) * dx * (float)t0;

        const int row1 = (s_base + 1) * h_dim + c;
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row1 * lowrank) + (b * 2 + half_b));
        __half dh1; *reinterpret_cast<uint16_t*>(&dh1) = __ldg(&ds_base[(size_t)row1 * 8 + b]);
        int32_t t1 = __dp4a(w1.x, x16.x, 0);
        t1 = __dp4a(w1.y, x16.y, t1);
        t1 = __dp4a(w1.z, x16.z, t1);
        t1 = __dp4a(w1.w, x16.w, t1);
        float p1 = __half2float(dh1) * dx * (float)t1;

#pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, m);
            p1 += __shfl_xor_sync(0xffffffffu, p1, m);
        }
        const float d0 = p0;
        const float d1 = p1;
        const float d2 = __shfl_sync(0xffffffffu, p0, 16);
        const float d3 = __shfl_sync(0xffffffffu, p1, 16);
        if (lane == 0) {
            const float m = (
                sigmoid_exact(d0) * h_norm[0 * h_dim + c] +
                sigmoid_exact(d1) * h_norm[1 * h_dim + c] +
                sigmoid_exact(d2) * h_norm[2 * h_dim + c] +
                sigmoid_exact(d3) * h_norm[3 * h_dim + c]) * 0.25f;
            s_m[local_c] = m;
            if (mixed_out != nullptr) mixed_out[c] = m;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float y = s_m[lane];
        const float amax = warp_max_hc(fabsf(y));
        const float scale = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        barbatos_pdl_launch_dependents();
        if ((lane & 3) == 0) {
            q8_out[blk_idx].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) q8_out[blk_idx].d = scale;
    } else {
        barbatos_pdl_launch_dependents();
    }
}

// ============================================================================
// Fused Multi-Row (rows <= 8) Q8_0 SoA HC Kernels for Speculative Block Verify!
// Eliminates 9.5 ms -> ~1.0 ms by fusing 18 -> 6 launches/layer with 8x weight reuse!
// ============================================================================

// Grid: (rows, hc_count), Block: 256 — rows in blockIdx.x avoids 65,535 gridDim.y cap at 320K!
// Register-caches h when h_dim == 2048 (eliminates second global read) and uses fast SFU __fdividef for Q8_1 scale
// while preserving strict IEEE FP32 precision for out_f32!
template <bool COMPUTE_INJ = false>
__global__ void __launch_bounds__(256) qwen4_hc_group_rmsnorm_q8_multi_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    HcSmemQ8_1* __restrict__ out_q8,
    const uint16_t* __restrict__ inject_bf16,
    float* __restrict__ inj_partials,
    int32_t h_dim,
    int32_t hc_count,
    float eps
) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int rs = r * hc_count + s;
    const float* src = h + (size_t)rs * h_dim;
    float* dst = out_f32 + (size_t)rs * h_dim;
    const float* ws = w + (size_t)s * h_dim;
    const int n_blocks = h_dim >> 5;
    HcSmemQ8_1* q_dst = out_q8 + (size_t)rs * n_blocks;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    barbatos_pdl_wait();
    const int sub_id = threadIdx.x >> 3;   // 0..31 (32 sub-warps of 8 lanes)
    const int sub_lane = threadIdx.x & 7;  // 0..7 (each lane owns 4 contiguous floats = float4!)
    float4 reg_h4[2];
    float sum_sq = 0.0f;
    if (h_dim == 2048) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = sub_id + k * 32;
            const int c4 = (b << 3) + sub_lane;
            const float4 v = src4[c4];
            reg_h4[k] = v;
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        const int n4 = h_dim >> 2;
        for (int i = threadIdx.x; i < n4; i += 256) {
            const float4 v = src4[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    }
    sum_sq = warp_sum_hc(sum_sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < 8) ? s_warp[lane] : 0.0f;
        acc = warp_sum_hc(acc);
        if (lane == 0) s_warp[0] = rsqrtf(acc / (float)h_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    constexpr float kInv127 = 1.0f / 127.0f;

    if (h_dim == 2048) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* ws4 = reinterpret_cast<const float4*>(ws);
        float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = sub_id + k * 32;
            const int c4 = (b << 3) + sub_lane;
            const float4 wv = __ldg(&ws4[c4]);
            const float4 hv = reg_h4[k];
            const float4 y = make_float4(
                hv.x * inv_rms * wv.x,
                hv.y * inv_rms * wv.y,
                hv.z * inv_rms * wv.z,
                hv.w * inv_rms * wv.w);
            dst4[c4] = y;
            if constexpr (COMPUTE_INJ) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2* wj = reinterpret_cast<const uint2*>(inject_bf16 + (size_t)(j * 4 + s) * 2048);
                    const uint2 u = __ldg(&wj[c4]);
                    __nv_bfloat162 b0, b1;
                    *reinterpret_cast<uint32_t*>(&b0) = u.x;
                    *reinterpret_cast<uint32_t*>(&b1) = u.y;
                    const float2 f0 = __bfloat1622float2(b0);
                    const float2 f1 = __bfloat1622float2(b1);
                    inj_acc[j] = fmaf(f0.x, y.x, inj_acc[j]);
                    inj_acc[j] = fmaf(f0.y, y.y, inj_acc[j]);
                    inj_acc[j] = fmaf(f1.x, y.z, inj_acc[j]);
                    inj_acc[j] = fmaf(f1.y, y.w, inj_acc[j]);
                }
            }
            float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = (amax > 1e-30f) ? (amax * kInv127) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t q0 = max(-127, min(127, __float2int_rn(y.x * inv_d))) & 0xFF;
            const int32_t q1 = max(-127, min(127, __float2int_rn(y.y * inv_d))) & 0xFF;
            const int32_t q2 = max(-127, min(127, __float2int_rn(y.z * inv_d))) & 0xFF;
            const int32_t q3 = max(-127, min(127, __float2int_rn(y.w * inv_d))) & 0xFF;
            const int32_t w0 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 2);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 3);
            if (sub_lane == 0 || sub_lane == 4) {
                *reinterpret_cast<int4*>(&q_dst[b].qs[sub_lane]) = make_int4(w0, w1, w2, w3);
            }
            if (sub_lane == 0) q_dst[b].d = d;
        }
        if constexpr (COMPUTE_INJ) {
            __shared__ float s_inj[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum_hc(inj_acc[j]);
                if (lane == 0) s_inj[j][warp] = v;
            }
            __syncthreads();
            if (threadIdx.x < 4) {
                const int j = threadIdx.x;
                const float tot = s_inj[j][0] + s_inj[j][1] + s_inj[j][2] + s_inj[j][3]
                                + s_inj[j][4] + s_inj[j][5] + s_inj[j][6] + s_inj[j][7];
                inj_partials[(size_t)r * 16 + s * 4 + j] = tot;
            }
        }
    } else {
        for (int b = warp; b < n_blocks; b += 8) {
            const int c = (b << 5) + lane;
            const float y = src[c] * inv_rms * __ldg(&ws[c]);
            dst[c] = y;
            const float amax = warp_max_hc(fabsf(y));
            const float d = (amax > 1e-30f) ? (amax * kInv127) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w0 = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 12);
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&q_dst[b].qs[lane >> 2]) = make_int4(w0, w1, w2, w3);
            }
            if (lane == 0) q_dst[b].d = d;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Grid: (rows, hc_count), Block: 256 — rows in blockIdx.x avoids 65,535 gridDim.y cap at 320K!
// Register-caches updated h_s when h_dim == 2048 (eliminates second global read of h_inout).
template <bool COMPUTE_INJ = false>
__global__ void __launch_bounds__(256) qwen4_hc_inject_rmsnorm_q8_multi_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ branch_out,
    const float* __restrict__ inj_logits,
    const float* __restrict__ next_norm_w,
    float* __restrict__ out_f32,
    HcSmemQ8_1* __restrict__ out_q8,
    const uint16_t* __restrict__ next_inject_bf16,
    float* __restrict__ inj_partials,
    int32_t h_dim,
    int32_t hc_count,
    float eps
) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int rs = r * hc_count + s;
    float* h_s = h_inout + (size_t)rs * h_dim;
    const float* br = branch_out + (size_t)r * h_dim;
    float* dst = out_f32 + (size_t)rs * h_dim;
    const float* ws = next_norm_w + (size_t)s * h_dim;
    const int n_blocks = h_dim >> 5;
    HcSmemQ8_1* q_dst = out_q8 + (size_t)rs * n_blocks;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    barbatos_pdl_wait();
    const float w_inj = 2.0f * sigmoid_exact(inj_logits[(size_t)r * hc_count + s] / (float)hc_count);
    const int sub_id = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    float4 reg_h4[2];
    float sum_sq = 0.0f;
    if (h_dim == 2048) {
        float4* h4 = reinterpret_cast<float4*>(h_s);
        const float4* b4 = reinterpret_cast<const float4*>(br);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = sub_id + k * 32;
            const int c4 = (b << 3) + sub_lane;
            float4 hv = h4[c4];
            const float4 bv = __ldg(&b4[c4]);
            hv.x = fmaf(bv.x, w_inj, hv.x);
            hv.y = fmaf(bv.y, w_inj, hv.y);
            hv.z = fmaf(bv.z, w_inj, hv.z);
            hv.w = fmaf(bv.w, w_inj, hv.w);
            h4[c4] = hv;
            reg_h4[k] = hv;
            sum_sq = fmaf(hv.x, hv.x, sum_sq);
            sum_sq = fmaf(hv.y, hv.y, sum_sq);
            sum_sq = fmaf(hv.z, hv.z, sum_sq);
            sum_sq = fmaf(hv.w, hv.w, sum_sq);
        }
    } else {
        float4* h4 = reinterpret_cast<float4*>(h_s);
        const float4* b4 = reinterpret_cast<const float4*>(br);
        const int n4 = h_dim >> 2;
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 hv = h4[i];
            const float4 bv = b4[i];
            hv.x = fmaf(bv.x, w_inj, hv.x);
            hv.y = fmaf(bv.y, w_inj, hv.y);
            hv.z = fmaf(bv.z, w_inj, hv.z);
            hv.w = fmaf(bv.w, w_inj, hv.w);
            h4[i] = hv;
            sum_sq = fmaf(hv.x, hv.x, sum_sq);
            sum_sq = fmaf(hv.y, hv.y, sum_sq);
            sum_sq = fmaf(hv.z, hv.z, sum_sq);
            sum_sq = fmaf(hv.w, hv.w, sum_sq);
        }
    }
    sum_sq = warp_sum_hc(sum_sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < 8) ? s_warp[lane] : 0.0f;
        acc = warp_sum_hc(acc);
        if (lane == 0) s_warp[0] = rsqrtf(acc / (float)h_dim + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    constexpr float kInv127 = 1.0f / 127.0f;

    if (h_dim == 2048) {
        float4* dst4 = reinterpret_cast<float4*>(dst);
        const float4* ws4 = reinterpret_cast<const float4*>(ws);
        float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = sub_id + k * 32;
            const int c4 = (b << 3) + sub_lane;
            const float4 wv = __ldg(&ws4[c4]);
            const float4 hv = reg_h4[k];
            const float4 y = make_float4(
                hv.x * inv_rms * wv.x,
                hv.y * inv_rms * wv.y,
                hv.z * inv_rms * wv.z,
                hv.w * inv_rms * wv.w);
            dst4[c4] = y;
            if constexpr (COMPUTE_INJ) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint2* wj = reinterpret_cast<const uint2*>(next_inject_bf16 + (size_t)(j * 4 + s) * 2048);
                    const uint2 u = __ldg(&wj[c4]);
                    __nv_bfloat162 b0, b1;
                    *reinterpret_cast<uint32_t*>(&b0) = u.x;
                    *reinterpret_cast<uint32_t*>(&b1) = u.y;
                    const float2 f0 = __bfloat1622float2(b0);
                    const float2 f1 = __bfloat1622float2(b1);
                    inj_acc[j] = fmaf(f0.x, y.x, inj_acc[j]);
                    inj_acc[j] = fmaf(f0.y, y.y, inj_acc[j]);
                    inj_acc[j] = fmaf(f1.x, y.z, inj_acc[j]);
                    inj_acc[j] = fmaf(f1.y, y.w, inj_acc[j]);
                }
            }
            float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = (amax > 1e-30f) ? (amax * kInv127) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t q0 = max(-127, min(127, __float2int_rn(y.x * inv_d))) & 0xFF;
            const int32_t q1 = max(-127, min(127, __float2int_rn(y.y * inv_d))) & 0xFF;
            const int32_t q2 = max(-127, min(127, __float2int_rn(y.z * inv_d))) & 0xFF;
            const int32_t q3 = max(-127, min(127, __float2int_rn(y.w * inv_d))) & 0xFF;
            const int32_t w0 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 1);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 2);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 3);
            if (sub_lane == 0 || sub_lane == 4) {
                *reinterpret_cast<int4*>(&q_dst[b].qs[sub_lane]) = make_int4(w0, w1, w2, w3);
            }
            if (sub_lane == 0) q_dst[b].d = d;
        }
        if constexpr (COMPUTE_INJ) {
            __shared__ float s_inj[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum_hc(inj_acc[j]);
                if (lane == 0) s_inj[j][warp] = v;
            }
            __syncthreads();
            if (threadIdx.x < 4) {
                const int j = threadIdx.x;
                const float tot = s_inj[j][0] + s_inj[j][1] + s_inj[j][2] + s_inj[j][3]
                                + s_inj[j][4] + s_inj[j][5] + s_inj[j][6] + s_inj[j][7];
                inj_partials[(size_t)r * 16 + s * 4 + j] = tot;
            }
        }
    } else {
        for (int b = warp; b < n_blocks; b += 8) {
            const int c = (b << 5) + lane;
            const float y = h_s[c] * inv_rms * __ldg(&ws[c]);
            dst[c] = y;
            const float amax = warp_max_hc(fabsf(y));
            const float d = (amax > 1e-30f) ? (amax * kInv127) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w0 = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 12);
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&q_dst[b].qs[lane >> 2]) = make_int4(w0, w1, w2, w3);
            }
            if (lane == 0) q_dst[b].d = d;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) qwen4_hc_down_q8_silu_inject_multi_kernel(
    const uint8_t* __restrict__ down_q8_soa,
    const uint16_t* __restrict__ inject_bf16,
    const HcSmemQ8_1* __restrict__ h_q8,
    const float* __restrict__ h_norm,
    float* __restrict__ z_out,
    float* __restrict__ inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count
) {
    const int r = blockIdx.x;
    const int o = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    barbatos_pdl_wait();
    if (o >= lowrank) {
        const int s_idx = o - lowrank;
        const uint4* wv = reinterpret_cast<const uint4*>(inject_bf16 + (size_t)s_idx * hc_dim);
        const float4* xv = reinterpret_cast<const float4*>(h_norm + (size_t)r * hc_dim);
        const int n8 = hc_dim >> 3;
        float acc = 0.0f;
        for (int i = tid; i < n8; i += 128) {
            const uint4 u = __ldg(&wv[i]);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<uint32_t*>(&b0) = u.x;
            *reinterpret_cast<uint32_t*>(&b1) = u.y;
            *reinterpret_cast<uint32_t*>(&b2) = u.z;
            *reinterpret_cast<uint32_t*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            const float4 x0 = xv[i * 2];
            const float4 x1 = xv[i * 2 + 1];
            acc = fmaf(f0.x, x0.x, acc); acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc); acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc); acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc); acc = fmaf(f3.y, x1.w, acc);
        }
        acc = warp_sum_hc(acc);
        __shared__ float s_w[4];
        if (lane == 0) s_w[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            inj_out[(size_t)r * hc_count + s_idx] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const int n_blocks = hc_dim >> 5;
    const int sub_blk = tid >> 1;
    const int half_b = tid & 1;
    const int4* wq4 = reinterpret_cast<const int4*>(down_q8_soa + (size_t)o * hc_dim);
    const uint16_t* wds = reinterpret_cast<const uint16_t*>(down_q8_soa + (size_t)lowrank * hc_dim)
        + (size_t)o * n_blocks;
    const HcSmemQ8_1* xrow = h_q8 + (size_t)r * n_blocks;

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 64) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = __ldg(&wq4[b * 2 + half_b]);
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = __ldg(&wds[b]);
            const int4 x16 = *reinterpret_cast<const int4*>(&xrow[b].qs[half_b * 4]);
            const float dx = xrow[b].d;
            int32_t dot = __dp4a(w16.x, x16.x, 0);
            dot = __dp4a(w16.y, x16.y, dot);
            dot = __dp4a(w16.z, x16.z, dot);
            dot = __dp4a(w16.w, x16.w, dot);
            acc = fmaf(__half2float(dh) * dx, (float)dot, acc);
        }
    }
    acc = warp_sum_hc(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        z_out[(size_t)r * lowrank + o] = silu_exact(tot / (float)hc_count);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// All-rows-per-CTA HC Down+SiLU+Inject kernel: 260 CTAs x 256 threads (1x weight read for all rows <= R_MAX!).
// Grid: ((rows + R_MAX - 1) / R_MAX, lowrank + (inject_bf16 ? hc_count : 0)), Block: 256
template <int R_MAX>
__global__ void __launch_bounds__(256) qwen4_hc_down_q8_silu_inject_multirow_kernel(
    const uint8_t* __restrict__ down_q8_soa,
    const uint16_t* __restrict__ inject_bf16,
    const HcSmemQ8_1* __restrict__ h_q8,
    const float* __restrict__ h_norm,
    float* __restrict__ z_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count
) {
    const int r0 = blockIdx.x * R_MAX;
    const int o = blockIdx.y;
    const int nr = min(R_MAX, rows - r0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    barbatos_pdl_wait();
    if (o >= lowrank) {
        const int s_idx = o - lowrank;
        const uint4* wv = reinterpret_cast<const uint4*>(inject_bf16 + (size_t)s_idx * hc_dim);
        const int n8 = hc_dim >> 3;
        float acc[R_MAX];
#pragma unroll
        for (int ri = 0; ri < R_MAX; ++ri) acc[ri] = 0.0f;
        for (int i = tid; i < n8; i += 256) {
            const uint4 u = __ldg(&wv[i]);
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
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < nr) {
                    const float4* xv = reinterpret_cast<const float4*>(h_norm + (size_t)(r0 + ri) * hc_dim);
                    const float4 x0 = xv[i * 2];
                    const float4 x1 = xv[i * 2 + 1];
                    acc[ri] = fmaf(f0.x, x0.x, acc[ri]); acc[ri] = fmaf(f0.y, x0.y, acc[ri]);
                    acc[ri] = fmaf(f1.x, x0.z, acc[ri]); acc[ri] = fmaf(f1.y, x0.w, acc[ri]);
                    acc[ri] = fmaf(f2.x, x1.x, acc[ri]); acc[ri] = fmaf(f2.y, x1.y, acc[ri]);
                    acc[ri] = fmaf(f3.x, x1.z, acc[ri]); acc[ri] = fmaf(f3.y, x1.w, acc[ri]);
                }
            }
        }
        __shared__ float s_w[R_MAX][8];
#pragma unroll
        for (int ri = 0; ri < R_MAX; ++ri) {
            const float v = warp_sum_hc(acc[ri]);
            if (lane == 0) s_w[ri][warp] = v;
        }
        __syncthreads();
        if (tid < nr) {
            float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                      + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
            inj_out[(size_t)(r0 + tid) * hc_count + s_idx] = tot;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const int n_blocks = hc_dim >> 5;
    const int sub_blk = tid >> 1;  // 0..127 (256 threads cover 128 Q8_0 blocks per iter -> only 2 iters!)
    const int half_b = tid & 1;
    const int4* wq4 = reinterpret_cast<const int4*>(down_q8_soa + (size_t)o * hc_dim);
    const uint16_t* wds = reinterpret_cast<const uint16_t*>(down_q8_soa + (size_t)lowrank * hc_dim)
        + (size_t)o * n_blocks;

    float acc[R_MAX];
#pragma unroll
    for (int ri = 0; ri < R_MAX; ++ri) acc[ri] = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 128) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = __ldg(&wq4[b * 2 + half_b]);
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = __ldg(&wds[b]);
            const float dw = __half2float(dh);
#pragma unroll
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < nr) {
                    const HcSmemQ8_1* xrow = h_q8 + (size_t)(r0 + ri) * n_blocks;
                    const int4 x16 = *reinterpret_cast<const int4*>(&xrow[b].qs[half_b * 4]);
                    const float dx = xrow[b].d;
                    int32_t dot = __dp4a(w16.x, x16.x, 0);
                    dot = __dp4a(w16.y, x16.y, dot);
                    dot = __dp4a(w16.z, x16.z, dot);
                    dot = __dp4a(w16.w, x16.w, dot);
                    acc[ri] = fmaf(dw * dx, (float)dot, acc[ri]);
                }
            }
        }
    }
    __shared__ float s_w[R_MAX][8];
#pragma unroll
    for (int ri = 0; ri < R_MAX; ++ri) {
        const float v = warp_sum_hc(acc[ri]);
        if (lane == 0) s_w[ri][warp] = v;
    }
    __syncthreads();
    if (tid < nr) {
        const float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                        + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
        z_out[(size_t)(r0 + tid) * lowrank + o] = silu_exact(tot / (float)hc_count);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// SM 12.0 INT8 Tensor Core mma.sync.m16n8k32 HC Down+SiLU+Inject kernel:
// 8-warp split-K with 3-stage 128-bit cp.async.cg.L2::256B (ZERO __syncthreads() in K-loop!),
// processes 16 output rows x (N_TILES * 8) batch rows per CTA (N_TILES=2 eliminates double-reads at rows=9..16!).
// Grid: (lowrank/16 + (inject_bf16 ? hc_count : 0), (rows + R_MAX - 1) / R_MAX), Block: 256 (8 warps)
template <int N_TILES = 1>
__global__ void __launch_bounds__(256) qwen4_hc_down_q8_silu_inject_mma_kernel(
    const uint8_t* __restrict__ down_q8_soa,
    const uint16_t* __restrict__ inject_bf16,
    const HcSmemQ8_1* __restrict__ h_q8,
    const float* __restrict__ h_norm,
    float* __restrict__ z_out,
    float* __restrict__ inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count
) {
    constexpr int R_MAX = N_TILES * 8;
    const int n_m_tiles = lowrank >> 4;
    const int bx = blockIdx.x;
    const int r0 = (int)blockIdx.y * R_MAX;
    const int nr = min(R_MAX, rows - r0);
    if (nr <= 0) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ union {
        alignas(16) int32_t sm_a[8][3][16][16]; // 24 KiB: 8 warps x 3 stages x 16 rows x 64B
        float sm_red[8][N_TILES][32][4];        //  4..8 KiB: 8-warp split-K reduction
        float sm_inj[R_MAX][8];                 // 256..512 B: inject_bf16 reduction
    } sm;

    if (bx >= n_m_tiles) {
        barbatos_pdl_wait();
        const int s_idx = bx - n_m_tiles;
        const uint4* wv = reinterpret_cast<const uint4*>(inject_bf16 + (size_t)s_idx * hc_dim);
        const int n8 = hc_dim >> 3;
        float acc[R_MAX];
#pragma unroll
        for (int ri = 0; ri < R_MAX; ++ri) acc[ri] = 0.0f;
        for (int i = tid; i < n8; i += 256) {
            const uint4 u = __ldg(&wv[i]);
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
            for (int ri = 0; ri < R_MAX; ++ri) {
                if (ri < nr) {
                    const float4* xv = reinterpret_cast<const float4*>(h_norm + (size_t)(r0 + ri) * hc_dim);
                    const float4 x0 = xv[i * 2];
                    const float4 x1 = xv[i * 2 + 1];
                    acc[ri] = fmaf(f0.x, x0.x, acc[ri]); acc[ri] = fmaf(f0.y, x0.y, acc[ri]);
                    acc[ri] = fmaf(f1.x, x0.z, acc[ri]); acc[ri] = fmaf(f1.y, x0.w, acc[ri]);
                    acc[ri] = fmaf(f2.x, x1.x, acc[ri]); acc[ri] = fmaf(f2.y, x1.y, acc[ri]);
                    acc[ri] = fmaf(f3.x, x1.z, acc[ri]); acc[ri] = fmaf(f3.y, x1.w, acc[ri]);
                }
            }
        }
#pragma unroll
        for (int ri = 0; ri < R_MAX; ++ri) {
            const float v = warp_sum_hc(acc[ri]);
            if (lane == 0) sm.sm_inj[ri][warp] = v;
        }
        __syncthreads();
        if (tid < nr) {
            const float tot = sm.sm_inj[tid][0] + sm.sm_inj[tid][1] + sm.sm_inj[tid][2] + sm.sm_inj[tid][3]
                            + sm.sm_inj[tid][4] + sm.sm_inj[tid][5] + sm.sm_inj[tid][6] + sm.sm_inj[tid][7];
            inj_out[(size_t)(r0 + tid) * hc_count + s_idx] = tot;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const int m0 = bx * 16;
    const int grp = lane >> 2; // 0..7
    const int tg = lane & 3;   // 0..3
    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;

    const int n_blocks = hc_dim >> 5;
    const int b_per_warp = n_blocks >> 3; // hc_dim is multiple of 512 -> b_per_warp >= 2 and even!
    const int b_start = warp * b_per_warp;
    const int n_pairs = b_per_warp >> 1;

    const int8_t* qs_base = reinterpret_cast<const int8_t*>(down_q8_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(down_q8_soa + (size_t)lowrank * hc_dim);
    const uint32_t* wd32_m0 = reinterpret_cast<const uint32_t*>(ds_base + (size_t)row_m0 * n_blocks);
    const uint32_t* wd32_m1 = reinterpret_cast<const uint32_t*>(ds_base + (size_t)row_m1 * n_blocks);

    const int c4_swiz = tg ^ ((grp >> 1) & 3);
    const int8_t* g_row0 = qs_base + (size_t)row_m0 * hc_dim + (size_t)tg * 16;
    const int8_t* g_row1 = qs_base + (size_t)row_m1 * hc_dim + (size_t)tg * 16;

    auto issue_pair = [&](int stage, int pair_idx) {
        const size_t k_byte = (size_t)(b_start + pair_idx * 2) * 32;
        const uint32_t sm0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.sm_a[warp][stage][grp][c4_swiz * 4]));
        const uint32_t sm1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.sm_a[warp][stage][grp + 8][c4_swiz * 4]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sm0), "l"(g_row0 + k_byte));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sm1), "l"(g_row1 + k_byte));
        asm volatile("cp.async.commit_group;\n");
    };

    // Prefetch first 2 weight pairs BEFORE PDL wait!
    if (n_pairs > 0) issue_pair(0, 0);
    if (n_pairs > 1) issue_pair(1, 1);
    barbatos_pdl_wait();

    const int sw_base = (grp >> 1) & 3;
    const int sw_c0 = (0 ^ sw_base) * 4 + tg;
    const int sw_c1 = (1 ^ sw_base) * 4 + tg;
    const int sw_c2 = (2 ^ sw_base) * 4 + tg;
    const int sw_c3 = (3 ^ sw_base) * 4 + tg;

    bool v_nb[N_TILES], v_r0[N_TILES], v_r1[N_TILES];
    const HcSmemQ8_1* x_row_b[N_TILES];
    const HcSmemQ8_1* x_row_0[N_TILES];
    const HcSmemQ8_1* x_row_1[N_TILES];
    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int nr0 = r0 + nt * 8;
        const int rn_b = nr0 + grp;
        const int rn0 = nr0 + tg * 2;
        const int rn1 = rn0 + 1;
        v_nb[nt] = (rn_b < rows);
        v_r0[nt] = (rn0 < rows);
        v_r1[nt] = (rn1 < rows);
        x_row_b[nt] = h_q8 + (size_t)(v_nb[nt] ? rn_b : 0) * n_blocks;
        x_row_0[nt] = h_q8 + (size_t)(v_r0[nt] ? rn0 : 0) * n_blocks;
        x_row_1[nt] = h_q8 + (size_t)(v_r1[nt] ? rn1 : 0) * n_blocks;
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int p = 0; p < n_pairs; ++p) {
        const int s = p % 3;
        const int b0_idx = b_start + p * 2;
        if (p + 2 < n_pairs) {
            issue_pair((p + 2) % 3, p + 2);
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (p + 1 < n_pairs) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncwarp();

        const uint32_t wd_u0 = __ldg(&wd32_m0[b0_idx >> 1]);
        const uint32_t wd_u1 = __ldg(&wd32_m1[b0_idx >> 1]);
        __half2 h2_0, h2_1;
        *reinterpret_cast<uint32_t*>(&h2_0) = wd_u0;
        *reinterpret_cast<uint32_t*>(&h2_1) = wd_u1;
        const float2 dw0 = __half22float2(h2_0);
        const float2 dw1 = __half22float2(h2_1);

        // Block 0 of pair
        {
            const int32_t qa0 = sm.sm_a[warp][s][grp    ][sw_c0];
            const int32_t qa1 = sm.sm_a[warp][s][grp + 8][sw_c0];
            const int32_t qa2 = sm.sm_a[warp][s][grp    ][sw_c1];
            const int32_t qa3 = sm.sm_a[warp][s][grp + 8][sw_c1];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int32_t qb0 = v_nb[nt] ? x_row_b[nt][b0_idx].qs[tg]     : 0;
                const int32_t qb1 = v_nb[nt] ? x_row_b[nt][b0_idx].qs[tg + 4] : 0;
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3),
                      "r"(qb0), "r"(qb1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const float dx0 = v_r0[nt] ? x_row_0[nt][b0_idx].d : 0.0f;
                const float dx1 = v_r1[nt] ? x_row_1[nt][b0_idx].d : 0.0f;
                acc[nt][0] = fmaf(dw0.x * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0.x * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1.x * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1.x * dx1, (float)d3, acc[nt][3]);
            }
        }
        // Block 1 of pair
        {
            const int b1_idx = b0_idx + 1;
            const int32_t qa0 = sm.sm_a[warp][s][grp    ][sw_c2];
            const int32_t qa1 = sm.sm_a[warp][s][grp + 8][sw_c2];
            const int32_t qa2 = sm.sm_a[warp][s][grp    ][sw_c3];
            const int32_t qa3 = sm.sm_a[warp][s][grp + 8][sw_c3];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int32_t qb0 = v_nb[nt] ? x_row_b[nt][b1_idx].qs[tg]     : 0;
                const int32_t qb1 = v_nb[nt] ? x_row_b[nt][b1_idx].qs[tg + 4] : 0;
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3),
                      "r"(qb0), "r"(qb1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const float dx0 = v_r0[nt] ? x_row_0[nt][b1_idx].d : 0.0f;
                const float dx1 = v_r1[nt] ? x_row_1[nt][b1_idx].d : 0.0f;
                acc[nt][0] = fmaf(dw0.y * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0.y * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1.y * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1.y * dx1, (float)d3, acc[nt][3]);
            }
        }
        __syncwarp();
    }

    __syncthreads(); // Ensure all 8 warps finished reading sm.sm_a before writing union sm.sm_red
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sm.sm_red[warp][nt][lane][0] = acc[nt][0];
        sm.sm_red[warp][nt][lane][1] = acc[nt][1];
        sm.sm_red[warp][nt][lane][2] = acc[nt][2];
        sm.sm_red[warp][nt][lane][3] = acc[nt][3];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    if (warp == 0) {
        const float denom = (float)hc_count;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float s0 = sm.sm_red[0][nt][lane][0], s1 = sm.sm_red[0][nt][lane][1];
            float s2 = sm.sm_red[0][nt][lane][2], s3 = sm.sm_red[0][nt][lane][3];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                s0 += sm.sm_red[w][nt][lane][0];
                s1 += sm.sm_red[w][nt][lane][1];
                s2 += sm.sm_red[w][nt][lane][2];
                s3 += sm.sm_red[w][nt][lane][3];
            }
            const int rn0 = r0 + nt * 8 + tg * 2;
            const int rn1 = rn0 + 1;
            if (v_r0[nt]) {
                z_out[(size_t)rn0 * lowrank + row_m0] = silu_exact(s0 / denom);
                z_out[(size_t)rn0 * lowrank + row_m1] = silu_exact(s2 / denom);
            }
            if (v_r1[nt]) {
                z_out[(size_t)rn1 * lowrank + row_m0] = silu_exact(s1 / denom);
                z_out[(size_t)rn1 * lowrank + row_m1] = silu_exact(s3 / denom);
            }
        }
    }
}

// Grid: (rows, h_dim / 32) — rows in blockIdx.x avoids 65,535 gridDim.y cap at 320K!
__global__ void __launch_bounds__(512) qwen4_hc_up_q8_mix_q8_multi_kernel(
    const uint8_t* __restrict__ up_q8_soa,
    const float* __restrict__ hc_z,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
    HcSmemQ8_1* __restrict__ q8_out,
    int32_t h_dim,
    int32_t lowrank
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x;
    const int blk_idx = blockIdx.y;
    const int c_base = blk_idx * 32;
    const int n_blocks = lowrank >> 5;
    const int out_blocks = h_dim >> 5;

    barbatos_pdl_wait();
    __shared__ HcSmemQ8_1 s_z[16];
    __shared__ float s_m[32];
    if (warp < n_blocks) {
        const int b = warp;
        const float v = hc_z[(size_t)r * lowrank + (b << 5) + lane];
        const float amax = warp_max_hc(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            s_z[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) s_z[b].d = d;
    }
    __syncthreads();

    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)4 * h_dim * lowrank);
    const int b = lane & 7;
    const int half_b = (lane >> 3) & 1;
    const int s_base = (lane >> 4) * 2;
    const int4 x16 = *reinterpret_cast<const int4*>(&s_z[b].qs[half_b * 4]);
    const float dx = s_z[b].d;
    const float* hn = h_norm + (size_t)r * 4 * h_dim;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_c = warp + p * 16;
        const int c = c_base + local_c;
        const int row0 = (s_base + 0) * h_dim + c;
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row0 * lowrank) + (b * 2 + half_b));
        __half dh0; *reinterpret_cast<uint16_t*>(&dh0) = __ldg(&ds_base[(size_t)row0 * 8 + b]);
        int32_t t0 = __dp4a(w0.x, x16.x, 0);
        t0 = __dp4a(w0.y, x16.y, t0);
        t0 = __dp4a(w0.z, x16.z, t0);
        t0 = __dp4a(w0.w, x16.w, t0);
        float p0 = __half2float(dh0) * dx * (float)t0;

        const int row1 = (s_base + 1) * h_dim + c;
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row1 * lowrank) + (b * 2 + half_b));
        __half dh1; *reinterpret_cast<uint16_t*>(&dh1) = __ldg(&ds_base[(size_t)row1 * 8 + b]);
        int32_t t1 = __dp4a(w1.x, x16.x, 0);
        t1 = __dp4a(w1.y, x16.y, t1);
        t1 = __dp4a(w1.z, x16.z, t1);
        t1 = __dp4a(w1.w, x16.w, t1);
        float p1 = __half2float(dh1) * dx * (float)t1;

#pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            p0 += __shfl_xor_sync(0xffffffffu, p0, m);
            p1 += __shfl_xor_sync(0xffffffffu, p1, m);
        }
        const float d0 = p0;
        const float d1 = p1;
        const float d2 = __shfl_sync(0xffffffffu, p0, 16);
        const float d3 = __shfl_sync(0xffffffffu, p1, 16);
        if (lane == 0) {
            const float m = (
                sigmoid_exact(d0) * hn[0 * h_dim + c] +
                sigmoid_exact(d1) * hn[1 * h_dim + c] +
                sigmoid_exact(d2) * hn[2 * h_dim + c] +
                sigmoid_exact(d3) * hn[3 * h_dim + c]) * 0.25f;
            s_m[local_c] = m;
            if (mixed_out != nullptr) mixed_out[(size_t)r * h_dim + c] = m;
        }
    }
    if (q8_out != nullptr) {
        __syncthreads();
        if (warp == 0) {
            const float y = s_m[lane];
            const float amax = warp_max_hc(fabsf(y));
            const float scale = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            HcSmemQ8_1* dst = q8_out + (size_t)r * out_blocks + blk_idx;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// 4-row-per-CTA HC Up+Mix+Q8 kernel: 4x weight reuse on up_q8_soa (192 CTAs at B=12 = 1 CTA/SM on Blackwell!).
// Grid: ((rows + 3) / 4, h_dim / 32), Block: 512
__global__ void __launch_bounds__(512) qwen4_hc_up_q8_mix_q8_4row_kernel(
    const uint8_t* __restrict__ up_q8_soa,
    const float* __restrict__ hc_z,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
    HcSmemQ8_1* __restrict__ q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank
) {
    const int warp = threadIdx.x >> 5;  // 0..15
    const int lane = threadIdx.x & 31;  // 0..31
    const int r0 = blockIdx.x * 4;
    const int nr = min(4, rows - r0);
    const int blk_idx = blockIdx.y;
    const int c_base = blk_idx * 32;
    const int out_blocks = h_dim >> 5;

    barbatos_pdl_wait();
    // lowrank == 256 -> 8 Q8_1 blocks per row x 4 rows = 32 blocks (quantized in 2 passes by 16 warps!)
    __shared__ HcSmemQ8_1 s_z[4][8];
    __shared__ float s_m[4][32];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 16 + warp;  // 0..31
        const int ri = idx >> 3;           // 0..3
        const int b = idx & 7;             // 0..7
        if (ri < nr) {
            const float v = hc_z[(size_t)(r0 + ri) * lowrank + (b << 5) + lane];
            const float amax = warp_max_hc(fabsf(v));
            const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) {
                s_z[ri][b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
            if (lane == 0) s_z[ri][b].d = d;
        }
    }
    __syncthreads();

    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)4 * h_dim * lowrank);
    const int b = lane & 7;
    const int half_b = (lane >> 3) & 1;
    const int s_base = (lane >> 4) * 2;

    int4 x16[4];
    float dx[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < nr) {
            x16[ri] = *reinterpret_cast<const int4*>(&s_z[ri][b].qs[half_b * 4]);
            dx[ri] = s_z[ri][b].d;
        } else {
            x16[ri] = make_int4(0, 0, 0, 0);
            dx[ri] = 0.0f;
        }
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int local_c = warp + p * 16;
        const int c = c_base + local_c;
        const int row0 = (s_base + 0) * h_dim + c;
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row0 * lowrank) + (b * 2 + half_b));
        __half dh0; *reinterpret_cast<uint16_t*>(&dh0) = __ldg(&ds_base[(size_t)row0 * 8 + b]);
        const float dw0 = __half2float(dh0);

        const int row1 = (s_base + 1) * h_dim + c;
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(up_q8_soa + (size_t)row1 * lowrank) + (b * 2 + half_b));
        __half dh1; *reinterpret_cast<uint16_t*>(&dh1) = __ldg(&ds_base[(size_t)row1 * 8 + b]);
        const float dw1 = __half2float(dh1);

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (ri < nr) {
                int32_t t0 = __dp4a(w0.x, x16[ri].x, 0);
                t0 = __dp4a(w0.y, x16[ri].y, t0);
                t0 = __dp4a(w0.z, x16[ri].z, t0);
                t0 = __dp4a(w0.w, x16[ri].w, t0);
                float p0 = dw0 * dx[ri] * (float)t0;

                int32_t t1 = __dp4a(w1.x, x16[ri].x, 0);
                t1 = __dp4a(w1.y, x16[ri].y, t1);
                t1 = __dp4a(w1.z, x16[ri].z, t1);
                t1 = __dp4a(w1.w, x16[ri].w, t1);
                float p1 = dw1 * dx[ri] * (float)t1;

#pragma unroll
                for (int m = 8; m > 0; m >>= 1) {
                    p0 += __shfl_xor_sync(0xffffffffu, p0, m);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, m);
                }
                const float d0 = p0;
                const float d1 = p1;
                const float d2 = __shfl_sync(0xffffffffu, p0, 16);
                const float d3 = __shfl_sync(0xffffffffu, p1, 16);
                if (lane == 0) {
                    const float* hn = h_norm + (size_t)(r0 + ri) * 4 * h_dim;
                    const float m = (
                        sigmoid_exact(d0) * hn[0 * h_dim + c] +
                        sigmoid_exact(d1) * hn[1 * h_dim + c] +
                        sigmoid_exact(d2) * hn[2 * h_dim + c] +
                        sigmoid_exact(d3) * hn[3 * h_dim + c]) * 0.25f;
                    s_m[ri][local_c] = m;
                    if (mixed_out != nullptr) mixed_out[(size_t)(r0 + ri) * h_dim + c] = m;
                }
            }
        }
    }
    if (q8_out != nullptr) {
        __syncthreads();
        if (warp < nr) {
            const float y = s_m[warp][lane];
            const float amax = warp_max_hc(fabsf(y));
            const float scale = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            HcSmemQ8_1* dst = q8_out + (size_t)(r0 + warp) * out_blocks + blk_idx;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// SM 12.0 INT8 Tensor Core mma.sync.m16n8k32 HC Up+Mix+Q8 kernel:
// Splits 8-row tiles across blockIdx.y so all 188 Blackwell SMs saturate (64x3 = 192 CTAs at B=17..24)
// with tiny 4 KiB SMEM, minimal register pressure, and 100% L2 hit on the 2.1 MiB up_q8_soa matrix!
// Grid: (h_dim / 32, (rows + 7) / 8), Block: 256 (8 warps = 4 streams x 2 halves of 16 channels)
template <int N_TILES>
__global__ void __launch_bounds__(256) qwen4_hc_up_q8_mix_q8_mma_kernel(
    const uint8_t* __restrict__ up_q8_soa,
    const float* __restrict__ hc_z,
    const float* __restrict__ h_norm,
    float* __restrict__ mixed_out,
    HcSmemQ8_1* __restrict__ q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank
) {
    constexpr int R_MAX = N_TILES * 8;
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int blk_idx = blockIdx.x;
    const int r0 = (int)blockIdx.y * R_MAX;
    const int nr = min(R_MAX, rows - r0);
    if (nr <= 0) return;
    const int c_base = blk_idx * 32;
    const int out_blocks = h_dim >> 5;

    barbatos_pdl_wait();
    __shared__ union {
        struct {
            HcSmemQ8_1 s_z[R_MAX][8];          // 3..6 KiB
            alignas(16) int32_t s_w[8][16][16]; // 8 KiB: 128-bit coalesced XOR-swizzled weight staging
        } st;
        float s_sig[4][R_MAX][32];             // 4..8 KiB
    } sm;

    // Step 1: Quantize hc_z[r0..r0+nr-1][0..255] into SMEM sm.st.s_z[ri][0..7]
    const int total_zb = nr * 8;
    for (int idx = warp; idx < total_zb; idx += 8) {
        const int ri = idx >> 3;
        const int b = idx & 7;
        const float v = hc_z[(size_t)(r0 + ri) * lowrank + (b << 5) + lane];
        const float amax = warp_max_hc(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            sm.st.s_z[ri][b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) sm.st.s_z[ri][b].d = d;
    }
    __syncthreads();

    // Step 2: 8 warps = 4 streams x 2 halves of 16 channels compute up_q8_soa * s_z via mma.m16n8k32
    // Vectorized 128-bit int4 weight loads (4x fewer LDG ops) + single 128-bit uint4 scale load (8x fewer scale LDGs)!
    const int stream_id = warp & 3;
    const int half_id = warp >> 2;
    const int grp = lane >> 2;  // 0..7
    const int tg = lane & 3;    // 0..3
    const int row_m0 = stream_id * h_dim + c_base + half_id * 16 + grp;
    const int row_m1 = row_m0 + 8;

    const int4* wq4_m0 = reinterpret_cast<const int4*>(up_q8_soa + (size_t)row_m0 * 256);
    const int4* wq4_m1 = reinterpret_cast<const int4*>(up_q8_soa + (size_t)row_m1 * 256);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)4 * h_dim * 256);
    const uint4 wd_u4_0 = __ldg(reinterpret_cast<const uint4*>(ds_base + (size_t)row_m0 * 8));
    const uint4 wd_u4_1 = __ldg(reinterpret_cast<const uint4*>(ds_base + (size_t)row_m1 * 8));

    const int sw_base = (grp >> 1) & 3;
    const int c4_swiz = tg ^ sw_base;
    const int sw_c0 = (0 ^ sw_base) * 4 + tg;
    const int sw_c1 = (1 ^ sw_base) * 4 + tg;
    const int sw_c2 = (2 ^ sw_base) * 4 + tg;
    const int sw_c3 = (3 ^ sw_base) * 4 + tg;

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        const int4 v0 = __ldg(&wq4_m0[bp * 4 + tg]);
        const int4 v1 = __ldg(&wq4_m1[bp * 4 + tg]);
        *reinterpret_cast<int4*>(&sm.st.s_w[warp][grp    ][c4_swiz * 4]) = v0;
        *reinterpret_cast<int4*>(&sm.st.s_w[warp][grp + 8][c4_swiz * 4]) = v1;
        __syncwarp();

        __half2 h2_0, h2_1;
        *reinterpret_cast<uint32_t*>(&h2_0) = (bp == 0) ? wd_u4_0.x : (bp == 1) ? wd_u4_0.y : (bp == 2) ? wd_u4_0.z : wd_u4_0.w;
        *reinterpret_cast<uint32_t*>(&h2_1) = (bp == 0) ? wd_u4_1.x : (bp == 1) ? wd_u4_1.y : (bp == 2) ? wd_u4_1.z : wd_u4_1.w;
        const float2 dw0 = __half22float2(h2_0);
        const float2 dw1 = __half22float2(h2_1);

        // Block 0 of pair
        {
            const int b = bp * 2;
            const int32_t a0 = sm.st.s_w[warp][grp    ][sw_c0];
            const int32_t a1 = sm.st.s_w[warp][grp + 8][sw_c0];
            const int32_t a2 = sm.st.s_w[warp][grp    ][sw_c1];
            const int32_t a3 = sm.st.s_w[warp][grp + 8][sw_c1];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int nr0 = nt * 8;
                const int rn_b = nr0 + grp;
                const bool v_nb = (rn_b < nr);
                const int32_t b0 = v_nb ? sm.st.s_z[rn_b][b].qs[tg]     : 0;
                const int32_t b1 = v_nb ? sm.st.s_z[rn_b][b].qs[tg + 4] : 0;
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const int rn0 = nr0 + tg * 2;
                const int rn1 = rn0 + 1;
                const float dx0 = (rn0 < nr) ? sm.st.s_z[rn0][b].d : 0.0f;
                const float dx1 = (rn1 < nr) ? sm.st.s_z[rn1][b].d : 0.0f;
                acc[nt][0] = fmaf(dw0.x * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0.x * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1.x * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1.x * dx1, (float)d3, acc[nt][3]);
            }
        }
        // Block 1 of pair
        {
            const int b = bp * 2 + 1;
            const int32_t a0 = sm.st.s_w[warp][grp    ][sw_c2];
            const int32_t a1 = sm.st.s_w[warp][grp + 8][sw_c2];
            const int32_t a2 = sm.st.s_w[warp][grp    ][sw_c3];
            const int32_t a3 = sm.st.s_w[warp][grp + 8][sw_c3];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int nr0 = nt * 8;
                const int rn_b = nr0 + grp;
                const bool v_nb = (rn_b < nr);
                const int32_t b0 = v_nb ? sm.st.s_z[rn_b][b].qs[tg]     : 0;
                const int32_t b1 = v_nb ? sm.st.s_z[rn_b][b].qs[tg + 4] : 0;
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const int rn0 = nr0 + tg * 2;
                const int rn1 = rn0 + 1;
                const float dx0 = (rn0 < nr) ? sm.st.s_z[rn0][b].d : 0.0f;
                const float dx1 = (rn1 < nr) ? sm.st.s_z[rn1][b].d : 0.0f;
                acc[nt][0] = fmaf(dw0.y * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0.y * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1.y * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1.y * dx1, (float)d3, acc[nt][3]);
            }
        }
        __syncwarp();
    }
    __syncthreads();  // Finish all reads of sm.st before writing union member sm.s_sig!

    // Step 3: Write sigmoid_exact(acc) into sm.s_sig[stream][ri][local_c]
    const int lc0 = half_id * 16 + grp;
    const int lc1 = lc0 + 8;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int rn0 = nt * 8 + tg * 2;
        const int rn1 = rn0 + 1;
        if (rn0 < nr) {
            sm.s_sig[stream_id][rn0][lc0] = sigmoid_exact(acc[nt][0]);
            sm.s_sig[stream_id][rn0][lc1] = sigmoid_exact(acc[nt][2]);
        }
        if (rn1 < nr) {
            sm.s_sig[stream_id][rn1][lc0] = sigmoid_exact(acc[nt][1]);
            sm.s_sig[stream_id][rn1][lc1] = sigmoid_exact(acc[nt][3]);
        }
    }
    __syncthreads();

    // Step 4: Mix 4 streams with h_norm + write mixed_out + warp-quantize directly to q8_out
    const int c = c_base + lane;
    for (int ri = warp; ri < nr; ri += 8) {
        const int r = r0 + ri;
        const float* hn = h_norm + (size_t)r * 4 * h_dim;
        const float m = (
            sm.s_sig[0][ri][lane] * hn[0 * h_dim + c] +
            sm.s_sig[1][ri][lane] * hn[1 * h_dim + c] +
            sm.s_sig[2][ri][lane] * hn[2 * h_dim + c] +
            sm.s_sig[3][ri][lane] * hn[3 * h_dim + c]) * 0.25f;
        if (mixed_out != nullptr) mixed_out[(size_t)r * h_dim + c] = m;
        if (q8_out != nullptr) {
            const float amax = warp_max_hc(fabsf(m));
            const float scale = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(m * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            HcSmemQ8_1* dst = q8_out + (size_t)r * out_blocks + blk_idx;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Fused Prefill HC Up Q8_0 SoA GEMM + 4-Stream Sigmoid Mix (eliminates 67 MB hc_up buffer write+read per visit!)
// Tile: 16 channels x 4 streams (=64 M-rows) x 128 token rows, K=128 coalesced 128B/row.
// Each thread accumulates all 4 streams for its (c, r) outputs in registers and fuses sigmoid(up) * h_norm * 0.25!
__global__ void __launch_bounds__(256, 2) qwen4_hc_up_q8_mix_preq_kernel(
    const uint8_t* __restrict__ up_q8_soa, // Q8_0 SoA [4 * h_dim, lowrank]
    const HcSmemQ8_1* __restrict__ z_q8_1, // [rows, lowrank / 32]
    const float* __restrict__ h_norm,      // [rows, 4 * h_dim]
    float* __restrict__ mixed_out,         // [rows, h_dim]
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank
) {
    const int c0 = blockIdx.x * 16;
    const int r0 = blockIdx.y * 128;
    if (c0 >= h_dim || r0 >= rows) return;

    __shared__ int32_t s_wq[4][64][9];
    __shared__ float s_wd[4][64];
    __shared__ int32_t s_xq[4][128][9];
    __shared__ float s_xd[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int wn_base = warp * 16;
    const int n_blocks = lowrank >> 5;

    const int w_r_loc = tid >> 3;
    const int w_c16 = tid & 7;
    const int w_kb = w_c16 >> 1;
    const int w_q0 = (w_c16 & 1) << 2;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)(4 * h_dim) * lowrank);

    float acc[4][2][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[s][nt][0] = 0.0f;
            acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f;
            acc[s][nt][3] = 0.0f;
        }
    }

    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int blk_group = b0 >> 2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = p * 32 + w_r_loc;
            const int s = lr >> 4;
            const int ci = lr & 15;
            const int gm = s * h_dim + c0 + ci;
            if (c0 + ci < h_dim) {
                const int4* wq = reinterpret_cast<const int4*>(up_q8_soa + (size_t)gm * lowrank);
                const int4 wv = __ldg(&wq[b0 * 2 + w_c16]);
                s_wq[w_kb][lr][w_q0 + 0] = wv.x;
                s_wq[w_kb][lr][w_q0 + 1] = wv.y;
                s_wq[w_kb][lr][w_q0 + 2] = wv.z;
                s_wq[w_kb][lr][w_q0 + 3] = wv.w;
                if (w_c16 == 0) {
                    const uint64_t* wd = reinterpret_cast<const uint64_t*>(wd_base + (size_t)gm * n_blocks);
                    const uint64_t d4 = __ldg(&wd[blk_group]);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        __half dh;
                        *reinterpret_cast<uint16_t*>(&dh) = (uint16_t)((d4 >> (k * 16)) & 0xffffu);
                        s_wd[k][lr] = __half2float(dh);
                    }
                }
            } else {
                s_wq[w_kb][lr][w_q0 + 0] = 0;
                s_wq[w_kb][lr][w_q0 + 1] = 0;
                s_wq[w_kb][lr][w_q0 + 2] = 0;
                s_wq[w_kb][lr][w_q0 + 3] = 0;
                if (w_c16 == 0) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) s_wd[k][lr] = 0.0f;
                }
            }
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lr = p * 32 + w_r_loc;
            const int gr = r0 + lr;
            if (gr < rows) {
                const HcSmemQ8_1* xb = &z_q8_1[(size_t)gr * n_blocks + b0 + w_kb];
                const int4 xv = __ldg(reinterpret_cast<const int4*>(&xb->qs[w_q0]));
                s_xq[w_kb][lr][w_q0 + 0] = xv.x;
                s_xq[w_kb][lr][w_q0 + 1] = xv.y;
                s_xq[w_kb][lr][w_q0 + 2] = xv.z;
                s_xq[w_kb][lr][w_q0 + 3] = xv.w;
                if (w_q0 == 0) s_xd[w_kb][lr] = __ldg(&xb->d);
            } else {
                s_xq[w_kb][lr][w_q0 + 0] = 0;
                s_xq[w_kb][lr][w_q0 + 1] = 0;
                s_xq[w_kb][lr][w_q0 + 2] = 0;
                s_xq[w_kb][lr][w_q0 + 3] = 0;
                if (w_q0 == 0) s_xd[w_kb][lr] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b0v[2], b1v[2];
            float dx0[2], dx1[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = wn_base + nt * 8;
                b0v[nt] = (uint32_t)s_xq[k][nr + grp][tg    ];
                b1v[nt] = (uint32_t)s_xq[k][nr + grp][tg + 4];
                dx0[nt] = s_xd[k][nr + tg * 2];
                dx1[nt] = s_xd[k][nr + tg * 2 + 1];
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int mr = s * 16;
                const uint32_t a0 = (uint32_t)s_wq[k][mr + grp    ][tg    ];
                const uint32_t a1 = (uint32_t)s_wq[k][mr + grp + 8][tg    ];
                const uint32_t a2 = (uint32_t)s_wq[k][mr + grp    ][tg + 4];
                const uint32_t a3 = (uint32_t)s_wq[k][mr + grp + 8][tg + 4];
                const float dw0 = s_wd[k][mr + grp];
                const float dw1 = s_wd[k][mr + grp + 8];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int32_t d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0v[nt]), "r"(b1v[nt]), "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    acc[s][nt][0] = fmaf(dw0 * dx0[nt], (float)d0, acc[s][nt][0]);
                    acc[s][nt][1] = fmaf(dw0 * dx1[nt], (float)d1, acc[s][nt][1]);
                    acc[s][nt][2] = fmaf(dw1 * dx0[nt], (float)d2, acc[s][nt][2]);
                    acc[s][nt][3] = fmaf(dw1 * dx1[nt], (float)d3, acc[s][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    const int ch0 = c0 + grp;
    const int ch1 = ch0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int nr0 = r0 + wn_base + nt * 8 + tg * 2;
        const int nr1 = nr0 + 1;
        if (nr0 < rows) {
            const size_t rb = (size_t)nr0 * 4 * h_dim;
            if (ch0 < h_dim) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    m = fmaf(sigmoid_exact(acc[s][nt][0]), __ldg(&h_norm[rb + (size_t)s * h_dim + ch0]), m);
                mixed_out[(size_t)nr0 * h_dim + ch0] = m * 0.25f;
            }
            if (ch1 < h_dim) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    m = fmaf(sigmoid_exact(acc[s][nt][2]), __ldg(&h_norm[rb + (size_t)s * h_dim + ch1]), m);
                mixed_out[(size_t)nr0 * h_dim + ch1] = m * 0.25f;
            }
        }
        if (nr1 < rows) {
            const size_t rb = (size_t)nr1 * 4 * h_dim;
            if (ch0 < h_dim) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    m = fmaf(sigmoid_exact(acc[s][nt][1]), __ldg(&h_norm[rb + (size_t)s * h_dim + ch0]), m);
                mixed_out[(size_t)nr1 * h_dim + ch0] = m * 0.25f;
            }
            if (ch1 < h_dim) {
                float m = 0.0f;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    m = fmaf(sigmoid_exact(acc[s][nt][3]), __ldg(&h_norm[rb + (size_t)s * h_dim + ch1]), m);
                mixed_out[(size_t)nr1 * h_dim + ch1] = m * 0.25f;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// Coalesced 32-ch x 64-row Prefill HC Up Q8_0 SoA GEMM + 4-Stream Sigmoid Mix + Fused Q8_1 Output!
// Fixes 8x uncoalesced scalar h_norm loads in the legacy 16-ch kernel via SMEM sigmoid staging,
// emits 128-byte coalesced mixed_out stores (optional, skipped when nullptr), and writes q8_out
// directly per 32-channel warp block — eliminating 80x quantize_q8_1(branch_in) launches per prefill!
// Grid: (h_dim / 32, (rows + 63) / 64), Block: 256 (8 warps = 4 streams x 2 halves of 16 channels)
__global__ void __launch_bounds__(256, 2) qwen4_hc_up_q8_mix_q8_preq_kernel(
    const uint8_t* __restrict__ up_q8_soa, // Q8_0 SoA [4 * h_dim, lowrank]
    const HcSmemQ8_1* __restrict__ z_q8_1, // [rows, lowrank / 32] (disjoint from q8_out!)
    const float* __restrict__ h_norm,      // [rows, 4 * h_dim]
    float* __restrict__ mixed_out,         // optional [rows, h_dim] (may be nullptr)
    HcSmemQ8_1* __restrict__ q8_out,       // optional [rows, h_dim / 32] (may be nullptr)
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank
) {
    const int blk_idx = blockIdx.x;
    const int c0 = blk_idx * 32;
    const int r0 = blockIdx.y * 64;
    if (c0 >= h_dim || r0 >= rows) return;

    __shared__ union {
        struct {
            int32_t wq[2][128][9]; // 9,216 B (padded stride 9 -> bank-conflict-free)
            float wd[2][128];      // 1,024 B
            int32_t xq[2][64][9];  // 4,608 B
            float xd[2][64];       //   512 B (total 15,360 B)
        } st;
        float sig[4][32][33];      // 16,896 B (2 passes x 32 rows x 32 ch, stride 33 -> bank-conflict-free)
    } sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int stream_id = warp & 3;
    const int half_c = warp >> 2;
    const int n_blocks = lowrank >> 5;

    const int w_r = tid >> 1;      // 0..127 (4 streams x 32 channels)
    const int w_kb = tid & 1;      // 0..1 (2 Q8_0 blocks per K-step)
    const int w_s = w_r >> 5;      // 0..3
    const int w_ci = w_r & 31;     // 0..31
    const int w_gm = w_s * h_dim + c0 + w_ci;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(up_q8_soa + (size_t)(4 * h_dim) * lowrank);

    const int x_r = tid >> 2;      // 0..63
    const int x_c = tid & 3;       // 0..3
    const int x_kb = x_c >> 1;     // 0..1
    const int x_q0 = (x_c & 1) << 2;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int b0 = 0; b0 < n_blocks; b0 += 2) {
        {
            const int4* wq = reinterpret_cast<const int4*>(up_q8_soa + (size_t)w_gm * lowrank);
            const int4 v0 = __ldg(&wq[(b0 + w_kb) * 2 + 0]);
            const int4 v1 = __ldg(&wq[(b0 + w_kb) * 2 + 1]);
            sm.st.wq[w_kb][w_r][0] = v0.x;
            sm.st.wq[w_kb][w_r][1] = v0.y;
            sm.st.wq[w_kb][w_r][2] = v0.z;
            sm.st.wq[w_kb][w_r][3] = v0.w;
            sm.st.wq[w_kb][w_r][4] = v1.x;
            sm.st.wq[w_kb][w_r][5] = v1.y;
            sm.st.wq[w_kb][w_r][6] = v1.z;
            sm.st.wq[w_kb][w_r][7] = v1.w;
            if (w_kb == 0) {
                const uint32_t d2 = __ldg(reinterpret_cast<const uint32_t*>(wd_base + (size_t)w_gm * n_blocks + b0));
                __half h0, h1;
                *reinterpret_cast<uint16_t*>(&h0) = (uint16_t)(d2 & 0xffffu);
                *reinterpret_cast<uint16_t*>(&h1) = (uint16_t)(d2 >> 16);
                sm.st.wd[0][w_r] = __half2float(h0);
                sm.st.wd[1][w_r] = __half2float(h1);
            }
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
        }
        {
            const int gr = r0 + x_r;
            if (gr < rows) {
                const HcSmemQ8_1* xb = &z_q8_1[(size_t)gr * n_blocks + b0 + x_kb];
                const int4 xv = __ldg(reinterpret_cast<const int4*>(&xb->qs[x_q0]));
                sm.st.xq[x_kb][x_r][x_q0 + 0] = xv.x;
                sm.st.xq[x_kb][x_r][x_q0 + 1] = xv.y;
                sm.st.xq[x_kb][x_r][x_q0 + 2] = xv.z;
                sm.st.xq[x_kb][x_r][x_q0 + 3] = xv.w;
                if (x_q0 == 0) sm.st.xd[x_kb][x_r] = __ldg(&xb->d);
            } else {
                sm.st.xq[x_kb][x_r][x_q0 + 0] = 0;
                sm.st.xq[x_kb][x_r][x_q0 + 1] = 0;
                sm.st.xq[x_kb][x_r][x_q0 + 2] = 0;
                sm.st.xq[x_kb][x_r][x_q0 + 3] = 0;
                if (x_q0 == 0) sm.st.xd[x_kb][x_r] = 0.0f;
            }
        }
        __syncthreads();

        const int mr = stream_id * 32 + half_c * 16;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t a0 = (uint32_t)sm.st.wq[k][mr + grp    ][tg    ];
            const uint32_t a1 = (uint32_t)sm.st.wq[k][mr + grp + 8][tg    ];
            const uint32_t a2 = (uint32_t)sm.st.wq[k][mr + grp    ][tg + 4];
            const uint32_t a3 = (uint32_t)sm.st.wq[k][mr + grp + 8][tg + 4];
            const float dw0 = sm.st.wd[k][mr + grp];
            const float dw1 = sm.st.wd[k][mr + grp + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int nr = nt * 8;
                const uint32_t b0v = (uint32_t)sm.st.xq[k][nr + grp][tg    ];
                const uint32_t b1v = (uint32_t)sm.st.xq[k][nr + grp][tg + 4];
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0v), "r"(b1v), "r"(0), "r"(0), "r"(0), "r"(0)
                );
                const float dx0 = sm.st.xd[k][nr + tg * 2];
                const float dx1 = sm.st.xd[k][nr + tg * 2 + 1];
                acc[nt][0] = fmaf(dw0 * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float)d3, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int lc0 = half_c * 16 + grp;
    const int lc1 = lc0 + 8;
    const int c = c0 + lane;
    const int out_blocks = h_dim >> 5;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int row_base = r0 + pass * 32;
        if (row_base >= rows) break;
        const int nr_pass = min(32, rows - row_base);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int nt = pass * 4 + t;
            const int rn0 = t * 8 + tg * 2;
            const int rn1 = rn0 + 1;
            if (rn0 < nr_pass) {
                sm.sig[stream_id][rn0][lc0] = sigmoid_exact(acc[nt][0]);
                sm.sig[stream_id][rn0][lc1] = sigmoid_exact(acc[nt][2]);
            }
            if (rn1 < nr_pass) {
                sm.sig[stream_id][rn1][lc0] = sigmoid_exact(acc[nt][1]);
                sm.sig[stream_id][rn1][lc1] = sigmoid_exact(acc[nt][3]);
            }
        }
        __syncthreads();
        for (int ri = warp; ri < nr_pass; ri += 8) {
            const int r = row_base + ri;
            const float* hn = h_norm + (size_t)r * 4 * h_dim;
            const float m = (
                sm.sig[0][ri][lane] * __ldg(&hn[0 * h_dim + c]) +
                sm.sig[1][ri][lane] * __ldg(&hn[1 * h_dim + c]) +
                sm.sig[2][ri][lane] * __ldg(&hn[2 * h_dim + c]) +
                sm.sig[3][ri][lane] * __ldg(&hn[3 * h_dim + c])) * 0.25f;
            if (mixed_out != nullptr) mixed_out[(size_t)r * h_dim + c] = m;
            if (q8_out != nullptr) {
                const float amax = warp_max_hc(fabsf(m));
                const float scale = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_s = (amax > 1e-30f) ? __fdividef(127.0f, amax) : 0.0f;
                const int32_t qi = max(-127, min(127, __float2int_rn(m * inv_s))) & 0xFF;
                const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
                const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
                const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
                const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
                const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
                const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
                const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
                HcSmemQ8_1* dst = q8_out + (size_t)r * out_blocks + blk_idx;
                if (lane == 0 || lane == 16) {
                    *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
                }
                if (lane == 0) dst->d = scale;
            }
        }
        __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_hc_expand_f32(
    const float* x,
    float* h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    const int64_t total = (int64_t)rows * hc_count * h_dim;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_expand_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
        x, h_out, rows, h_dim, hc_count);
}

int32_t barbatos_qwen4_hc_group_rmsnorm_f32(
    const float* h,
    const float* w,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_group_rmsnorm_kernel, dim3((unsigned)((int64_t)rows * hc_count)), dim3(256), 0, stream,
        h, w, out, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_silu_div_f32(
    float* z,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || lowrank <= 0 || hc_count <= 0) return 0;
    const int64_t n = (int64_t)rows * lowrank;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_silu_div_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, stream,
        z, n, 1.0f / (float)hc_count);
}

int32_t barbatos_qwen4_hc_silu_div_q8_f32(
    const float* z_in,
    void* z_q8_out,
    const float* inj_partials,
    float* inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0) return 0;
    if (lowrank <= 0 || (lowrank & 31) != 0 || hc_count <= 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_silu_div_q8_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
        z_in, (HcSmemQ8_1*)z_q8_out, inj_partials, inj_out, lowrank, 1.0f / (float)hc_count);
}

int32_t barbatos_qwen4_hc_mix_f32(
    const float* h_norm,
    const float* up_logits,
    float* mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    const int64_t total = (int64_t)rows * h_dim;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_mix_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
        h_norm, up_logits, mixed_out, rows, h_dim, hc_count);
}

int32_t barbatos_qwen4_hc_mean_f32(
    const float* h,
    float* out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    const int64_t total = (int64_t)rows * h_dim;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_mean_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
        h, out, rows, h_dim, hc_count);
}

int32_t barbatos_qwen4_hc_inject_add_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_inject_add_kernel, dim3((unsigned)rows, (unsigned)hc_count), dim3(256), 0, stream,
        h_inout, branch_out, inj_logits, rows, h_dim, hc_count);
}

int32_t barbatos_qwen4_loop_exit_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    int32_t n_elems,
    float alpha,
    void* stream
) {
    if (n_elems <= 0) return 0;
    const int64_t n = (int64_t)(uint32_t)n_elems;
    qwen4_loop_exit_blend_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h_pass0, h_pass1_inout, n, alpha);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_loop_adaptive_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    float* out_drift,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float alpha_base,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    qwen4_loop_adaptive_blend_kernel<<<(unsigned)((int64_t)rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
        h_pass0, h_pass1_inout, out_drift, h_dim, alpha_base);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_hc_down_silu_inject_1row_f32(
    const uint16_t* down_bf16,
    const uint16_t* inject_bf16,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    if (lowrank <= 0 || hc_dim <= 0 || hc_count <= 0) return (int32_t)cudaErrorInvalidValue;
    const unsigned grid = (unsigned)(lowrank + (inject_bf16 != nullptr ? hc_count : 0));
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_down_silu_inject_1row_kernel, dim3(grid), dim3(128), 0, stream,
        down_bf16, inject_bf16, h_norm, z_out, inj_out, lowrank, hc_dim, hc_count);
}

int32_t barbatos_qwen4_hc_up_mix_1row_f32(
    const uint16_t* up_bf16,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (h_dim <= 0 || lowrank <= 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_mix_1row_kernel, dim3((unsigned)((h_dim + 3) / 4)), dim3(128), 0, stream,
        up_bf16, hc_z, h_norm, mixed_out, h_dim, lowrank);
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (hc_count <= 0 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_group_rmsnorm_q8_1row_kernel, dim3((unsigned)hc_count), dim3(256), 0, stream,
        h, w, out_f32, (HcSmemQ8_1*)out_q8, h_dim, eps);
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (hc_count <= 0 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_inject_rmsnorm_q8_1row_kernel, dim3((unsigned)hc_count), dim3(256), 0, stream,
        h_inout, branch_out, inj_logits, next_norm_w, out_f32, (HcSmemQ8_1*)out_q8, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    if (lowrank <= 0 || hc_dim <= 0 || (hc_dim & 31) != 0 || hc_count <= 0) return (int32_t)cudaErrorInvalidValue;
    const unsigned grid = (unsigned)(lowrank + (inject_bf16 != nullptr ? hc_count : 0));
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_down_q8_silu_inject_1row_kernel, dim3(grid), dim3(128), 0, stream,
        (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm,
        z_out, inj_out, lowrank, hc_dim, hc_count);
}

int32_t barbatos_qwen4_hc_up_q8_mix_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (h_dim <= 0 || lowrank <= 0 || lowrank > 512 || (lowrank & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_1row_kernel, dim3((unsigned)((h_dim + 3) / 4)), dim3(128), 0, stream,
        (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, h_dim, lowrank);
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (lowrank != 256 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_1row_kernel, dim3((unsigned)(h_dim / 32)), dim3(512), 0, stream,
        (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, h_dim, lowrank);
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (hc_count <= 0 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_group_rmsnorm_q8_multi_kernel<false>, dim3((unsigned)rows, (unsigned)hc_count), dim3(256), 0, stream,
        h, w, out_f32, (HcSmemQ8_1*)out_q8, (const uint16_t*)nullptr, (float*)nullptr, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_group_rmsnorm_q8_inj_multi_f32(
    const float* h,
    const float* w,
    float* out_f32,
    void* out_q8,
    const uint16_t* inject_bf16,
    float* inj_partials,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (hc_count != 4 || h_dim != 2048 || !inject_bf16 || !inj_partials) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_group_rmsnorm_q8_multi_kernel<true>, dim3((unsigned)rows, 4u), dim3(256), 0, stream,
        h, w, out_f32, (HcSmemQ8_1*)out_q8, inject_bf16, inj_partials, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (hc_count <= 0 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_inject_rmsnorm_q8_multi_kernel<false>, dim3((unsigned)rows, (unsigned)hc_count), dim3(256), 0, stream,
        h_inout, branch_out, inj_logits, next_norm_w, out_f32, (HcSmemQ8_1*)out_q8,
        (const uint16_t*)nullptr, (float*)nullptr, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_inject_rmsnorm_q8_inj_multi_f32(
    float* h_inout,
    const float* branch_out,
    const float* inj_logits,
    const float* next_norm_w,
    float* out_f32,
    void* out_q8,
    const uint16_t* next_inject_bf16,
    float* inj_partials,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (hc_count != 4 || h_dim != 2048 || !next_inject_bf16 || !inj_partials) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_inject_rmsnorm_q8_multi_kernel<true>, dim3((unsigned)rows, 4u), dim3(256), 0, stream,
        h_inout, branch_out, inj_logits, next_norm_w, out_f32, (HcSmemQ8_1*)out_q8,
        next_inject_bf16, inj_partials, h_dim, hc_count, eps);
}

int32_t barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
    const void* down_q8_soa,
    const uint16_t* inject_bf16,
    const void* h_q8,
    const float* h_norm,
    float* z_out,
    float* inj_out,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0) return 0;
    if (lowrank <= 0 || hc_dim <= 0 || (hc_dim & 31) != 0 || hc_count <= 0) return (int32_t)cudaErrorInvalidValue;
    const unsigned grid = (unsigned)(lowrank + (inject_bf16 != nullptr ? hc_count : 0));
    const bool lowbatch_opt = q8_hc_lowbatch_opt_enabled();
    // For lowrank<=512 (Qwen4 lowrank=256 -> only 20 MMA CTAs on 188 Blackwell SMs at rows<=8
    // and 40 CTAs at rows=9..16!), multirow<8> launches 260/520 CTAs with 100% SM saturation,
    // 128-bit coalesced int4 loads, and single weight pass. Only switch to MMA at rows>=17
    // (or lowrank>512) where m_grid*n_tiles saturates the GPU.
    const bool use_mma = (rows <= 24 && (lowrank & 15) == 0 && (hc_dim & 511) == 0)
        && ((lowrank > 512 && (rows >= 5 || (lowbatch_opt && rows == 4)))
            || (lowrank <= 512 && rows >= 17));
    if (use_mma) {
        const unsigned m_grid = (unsigned)((lowrank >> 4) + (inject_bf16 != nullptr ? hc_count : 0));
        if (lowbatch_opt && rows >= 9 && rows <= 16 && m_grid >= 36) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_down_q8_silu_inject_mma_kernel<2>,
                dim3(m_grid, 1u), dim3(256), 0, stream,
                (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
                rows, lowrank, hc_dim, hc_count);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_down_q8_silu_inject_mma_kernel<1>,
            dim3(m_grid, (unsigned)((rows + 7) / 8)), dim3(256), 0, stream,
            (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
            rows, lowrank, hc_dim, hc_count);
    }
    if (rows >= 2 && (hc_dim & 31) == 0) {
        if (rows <= 4) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_down_q8_silu_inject_multirow_kernel<4>,
                dim3(1u, grid), dim3(256), 0, stream,
                (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
                rows, lowrank, hc_dim, hc_count);
        }
        if (rows <= 8) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_down_q8_silu_inject_multirow_kernel<8>,
                dim3(1u, grid), dim3(256), 0, stream,
                (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
                rows, lowrank, hc_dim, hc_count);
        }
        if (rows <= 16) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_down_q8_silu_inject_multirow_kernel<8>,
                dim3((unsigned)((rows + 7) / 8), grid), dim3(256), 0, stream,
                (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
                rows, lowrank, hc_dim, hc_count);
        }
        if (rows <= 24) {
            // 2 waves of 260 CTAs (520 CTAs, 9..12 rows/CTA) instead of 3 waves -> eliminates r=16->17 cliff!
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_down_q8_silu_inject_multirow_kernel<12>,
                dim3((unsigned)((rows + 11) / 12), grid), dim3(256), 0, stream,
                (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
                rows, lowrank, hc_dim, hc_count);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_down_q8_silu_inject_multirow_kernel<4>,
            dim3((unsigned)((rows + 3) / 4), grid), dim3(256), 0, stream,
            (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
            rows, lowrank, hc_dim, hc_count);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_down_q8_silu_inject_multi_kernel, dim3((unsigned)rows, grid), dim3(128), 0, stream,
        (const uint8_t*)down_q8_soa, inject_bf16, (const HcSmemQ8_1*)h_q8, h_norm, z_out, inj_out,
        lowrank, hc_dim, hc_count);
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
    const void* up_q8_soa,
    const float* hc_z,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (rows <= 0) return 0;
    if (lowrank != 256 || h_dim <= 0 || (h_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const bool lowbatch_opt = q8_hc_lowbatch_opt_enabled();
    if (rows >= (lowbatch_opt ? 4 : 5) && rows <= 24) {
        // For h_dim=2048 (64 x-tiles on 188 SMs, 2.2 MB L2-hot weights), grid.y=2 (128 CTAs)
        // doubles SM occupancy vs grid.y=1 (64 CTAs); use N_TILES=2 only when x-tiles >= 128.
        if (lowbatch_opt && rows >= 9 && rows <= 16 && (h_dim / 32) >= 128) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_hc_up_q8_mix_q8_mma_kernel<2>,
                dim3((unsigned)(h_dim / 32), 1u), dim3(256), 0, stream,
                (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, rows, h_dim, lowrank);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_up_q8_mix_q8_mma_kernel<1>,
            dim3((unsigned)(h_dim / 32), (unsigned)((rows + 7) / 8)), dim3(256), 0, stream,
            (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, rows, h_dim, lowrank);
    }
    if (rows >= 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_up_q8_mix_q8_4row_kernel, dim3((unsigned)((rows + 3) / 4), (unsigned)(h_dim / 32)), dim3(512), 0, stream,
            (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, rows, h_dim, lowrank);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_multi_kernel, dim3((unsigned)rows, (unsigned)(h_dim / 32)), dim3(512), 0, stream,
        (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, h_dim, lowrank);
}


#if defined(__linux__)
// Separate entry point: ordinary multi-row and prefill calls retain their old dispatch.
// Eight-row tiles use nr=min(8,rows-r0); no per-CTA storage scales with grid.y.
int32_t barbatos_qwen4_hc_verify32_f32(
    const void* down, const void* up, const uint16_t* inject,
    const float* norm, void* acts, float* z, float* inj, float* mixed,
    int32_t rows, void* stream
) {
    if (rows < 26 || rows > 32 || (rows & 1) || !down || !up || !norm || !acts || !z
        || (inject && !inj)) return (int32_t)cudaErrorInvalidValue;
    const unsigned tiles = (unsigned)((rows + 7) / 8);
    // Input [rows,8192] Q8_1 is dead after the down projection. As in the
    // original two-launch HC path, reuse it for [rows,2048] Q8_1 on the same stream.
    const cudaError_t rc = barbatos_launch_pdl(
        qwen4_hc_down_q8_silu_inject_mma_kernel<1>,
        dim3(16u + (inject ? 4u : 0u), tiles), dim3(256), 0, stream,
        (const uint8_t*)down, inject, (const HcSmemQ8_1*)acts, norm, z, inj,
        rows, 256, 8192, 4);
    if (rc != cudaSuccess) return (int32_t)rc;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_mma_kernel<1>, dim3(64u, tiles), dim3(256), 0, stream,
        (const uint8_t*)up, z, norm, mixed, (HcSmemQ8_1*)acts, rows, 2048, 256);
}

// Linux CUDA 64/128-slot entry point: same two-launch HC path as verify32, but accepts
// any row count in 25..=128 (odd and even). Eight-row tiles use nr=min(8,rows-r0);
// no per-CTA storage scales with grid.y.
int32_t barbatos_qwen4_hc_batch64_f32(
    const void* down, const void* up, const uint16_t* inject,
    const float* norm, void* acts, float* z, float* inj, float* mixed,
    int32_t rows, void* stream
) {
    if (rows < 25 || rows > 128 || !down || !up || !norm || !acts || !z
        || (inject && !inj)) return (int32_t)cudaErrorInvalidValue;
    const unsigned tiles = (unsigned)((rows + 7) / 8);
    // Input [rows,8192] Q8_1 is dead after the down projection. As in the
    // original two-launch HC path, reuse it for [rows,2048] Q8_1 on the same stream.
    const cudaError_t rc = barbatos_launch_pdl(
        qwen4_hc_down_q8_silu_inject_mma_kernel<1>,
        dim3(16u + (inject ? 4u : 0u), tiles), dim3(256), 0, stream,
        (const uint8_t*)down, inject, (const HcSmemQ8_1*)acts, norm, z, inj,
        rows, 256, 8192, 4);
    if (rc != cudaSuccess) return (int32_t)rc;
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_mma_kernel<1>, dim3(64u, tiles), dim3(256), 0, stream,
        (const uint8_t*)up, z, norm, mixed, (HcSmemQ8_1*)acts, rows, 2048, 256);
}
#endif

int32_t barbatos_qwen4_hc_up_q8_mix_preq_f32(
    const void* up_q8_soa,
    const void* z_q8_1,
    const float* h_norm,
    float* mixed_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0) return 0;
    if (lowrank <= 0 || (lowrank & 127) != 0) return (int32_t)cudaErrorInvalidValue;
    if ((h_dim & 31) == 0) {
        dim3 grid((unsigned)(h_dim / 32), (unsigned)((rows + 63) / 64));
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_up_q8_mix_q8_preq_kernel,
            grid,
            dim3(256),
            0,
            stream,
            (const uint8_t*)up_q8_soa, (const HcSmemQ8_1*)z_q8_1, h_norm, mixed_out, (HcSmemQ8_1*)nullptr, rows, h_dim, lowrank);
    }
    dim3 grid((unsigned)((h_dim + 15) / 16), (unsigned)((rows + 127) / 128));
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_preq_kernel,
        grid,
        dim3(256),
        0,
        stream,
        (const uint8_t*)up_q8_soa, (const HcSmemQ8_1*)z_q8_1, h_norm, mixed_out, rows, h_dim, lowrank);
}

int32_t barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
    const void* up_q8_soa,
    const void* z_q8_1,
    const float* h_norm,
    float* mixed_out,
    void* q8_out,
    int32_t rows,
    int32_t h_dim,
    int32_t lowrank,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0) return 0;
    if ((h_dim & 31) != 0 || lowrank <= 0 || (lowrank & 63) != 0) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(h_dim / 32), (unsigned)((rows + 63) / 64));
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_preq_kernel,
        grid,
        dim3(256),
        0,
        stream,
        (const uint8_t*)up_q8_soa, (const HcSmemQ8_1*)z_q8_1, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, rows, h_dim, lowrank);
}

}  // extern "C"
