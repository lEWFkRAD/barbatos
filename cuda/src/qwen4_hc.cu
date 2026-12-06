// barbatos/cuda/src/qwen4_hc.cu
// Qwen4-35B-A3B 4-stream Hyper-Connection Gated-Residual kernels.
// Compiled WITHOUT --use_fast_math (build.rs) for strict IEEE FP32 precision across 40 layers + loop passes.

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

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
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * hc_count * h_dim;
    if (idx >= total) return;
    const int32_t r = (int32_t)(idx / ((int64_t)hc_count * h_dim));
    const int32_t c = (int32_t)(idx % h_dim);
    h_out[idx] = x[(size_t)r * h_dim + c];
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
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        z[i] = silu_exact(z[i] * inv_hc);
    }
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
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * h_dim;
    if (idx >= total) return;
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

// Simple mean across `hc_count` hyper-connection streams: out[r, c] = (1/hc_count) * sum_s h[r, s, c]
__global__ void qwen4_hc_mean_kernel(
    const float* __restrict__ h,
    float* __restrict__ out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * h_dim;
    if (idx >= total) return;
    const int32_t r = (int32_t)(idx / h_dim);
    const int32_t c = (int32_t)(idx % h_dim);
    const size_t row_off = (size_t)r * hc_count * h_dim;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        acc += h[row_off + (size_t)s * h_dim + c];
    }
    out[idx] = acc / (float)hc_count;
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

// ============================================================================
// Open-Channel v4 Pure-Recurrence Loop Kernels (Looped-Qwen4-35B-A3B, T=3)
// Exact bit-parity with looped_qwen_next/mlx_sidecar.py & loop_math.py
// ============================================================================

// Step 1 of HCWorkspaceEntry: grouped RMSNorm(s_prev, 1+w_s) & RMSNorm(anchor, 1+w_a),
// concatenate [ns, na] -> cat_out[rows, 2*hc_count*h_dim], and compute s_hat[rows, hc_count*h_dim].
// Grid: (rows * hc_count), Block: 256
__global__ void __launch_bounds__(256) qwen4_loop_v4_entry_prep_kernel(
    const float* __restrict__ anchor,
    const float* __restrict__ s_prev,
    const float* __restrict__ norm_a_w1p,
    const float* __restrict__ norm_s_w1p,
    float* __restrict__ cat_out,
    float* __restrict__ s_hat_out,
    int32_t h_dim,
    int32_t hc_count,
    int32_t s_hat_rms_match,
    float eps
) {
    const int rs = blockIdx.x;
    const int r = rs / hc_count;
    const int s = rs % hc_count;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* af = anchor + (size_t)rs * h_dim;
    const float* sf = s_prev + (size_t)rs * h_dim;
    const float* wa = norm_a_w1p + (size_t)s * h_dim;
    const float* ws = norm_s_w1p + (size_t)s * h_dim;
    const size_t hc_dim = (size_t)hc_count * h_dim;
    float* cat_ns = cat_out + (size_t)r * (2 * hc_dim) + (size_t)s * h_dim;
    float* cat_na = cat_out + (size_t)r * (2 * hc_dim) + hc_dim + (size_t)s * h_dim;
    float* sh_dst = s_hat_out + (size_t)rs * h_dim;

    float sum_a = 0.0f, sum_s = 0.0f;
    for (int c = tid; c < h_dim; c += 256) {
        const float va = af[c];
        const float vs = sf[c];
        sum_a += va * va;
        sum_s += vs * vs;
    }
    sum_a = warp_sum_hc(sum_a);
    sum_s = warp_sum_hc(sum_s);

    __shared__ float sm_a[8], sm_s[8], s_rms_a, s_inv_a, s_inv_s, s_scale;
    if (lane == 0) {
        sm_a[warp] = sum_a;
        sm_s[warp] = sum_s;
    }
    __syncthreads();
    if (warp == 0) {
        float ta = (lane < 8) ? sm_a[lane] : 0.0f;
        float ts = (lane < 8) ? sm_s[lane] : 0.0f;
        ta = warp_sum_hc(ta);
        ts = warp_sum_hc(ts);
        if (lane == 0) {
            const float rms_a = sqrtf(ta / (float)h_dim + eps);
            s_rms_a = rms_a;
            s_inv_a = 1.0f / rms_a;
            s_inv_s = rsqrtf(ts / (float)h_dim + eps);
        }
    }
    __syncthreads();

    const float inv_a = s_inv_a;
    const float inv_s = s_inv_s;
    float sum_ns = 0.0f;
    for (int c = tid; c < h_dim; c += 256) {
        const float ns = sf[c] * inv_s * ws[c];
        const float na = af[c] * inv_a * wa[c];
        cat_ns[c] = ns;
        cat_na[c] = na;
        sum_ns += ns * ns;
    }
    if (s_hat_rms_match) {
        sum_ns = warp_sum_hc(sum_ns);
        if (lane == 0) sm_s[warp] = sum_ns;
        __syncthreads();
        if (warp == 0) {
            float tns = (lane < 8) ? sm_s[lane] : 0.0f;
            tns = warp_sum_hc(tns);
            if (lane == 0) {
                const float rms_ns = sqrtf(tns / (float)h_dim + eps);
                s_scale = s_rms_a / rms_ns;
            }
        }
        __syncthreads();
    } else if (tid == 0) {
        s_scale = s_rms_a;
    }
    if (!s_hat_rms_match) __syncthreads();

    const float sc = s_scale;
    for (int c = tid; c < h_dim; c += 256) {
        sh_dst[c] = cat_ns[c] * sc;
    }
}

// Step 3 of HCWorkspaceEntry: optional per-stream delta_rms_match + gated residual blend
//   out = anchor + gs_tanh * (s_hat - anchor) + gm_eff * (delta * scale)
// Grid: (rows * hc_count), Block: 256
__global__ void __launch_bounds__(256) qwen4_loop_v4_entry_finish_kernel(
    const float* __restrict__ anchor,
    const float* __restrict__ s_hat,
    const float* __restrict__ delta,
    const float* __restrict__ gs_tanh,
    const float* __restrict__ gm_eff,
    float* __restrict__ h_out,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps
) {
    const int rs = blockIdx.x;
    const int s = rs % hc_count;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* af = anchor + (size_t)rs * h_dim;
    const float* sh = s_hat + (size_t)rs * h_dim;
    const float* dl = delta + (size_t)rs * h_dim;
    const float* gs = gs_tanh + (size_t)s * h_dim;
    const float* gm = gm_eff + (size_t)s * h_dim;
    float* dst = h_out + (size_t)rs * h_dim;

    float scale = 1.0f;
    if (delta_rms_match) {
        float sum_a = 0.0f, sum_d = 0.0f;
        for (int c = tid; c < h_dim; c += 256) {
            const float va = af[c];
            const float vd = dl[c];
            sum_a += va * va;
            sum_d += vd * vd;
        }
        sum_a = warp_sum_hc(sum_a);
        sum_d = warp_sum_hc(sum_d);
        __shared__ float sm_a[8], sm_d[8], s_sc;
        if (lane == 0) {
            sm_a[warp] = sum_a;
            sm_d[warp] = sum_d;
        }
        __syncthreads();
        if (warp == 0) {
            float ta = (lane < 8) ? sm_a[lane] : 0.0f;
            float td = (lane < 8) ? sm_d[lane] : 0.0f;
            ta = warp_sum_hc(ta);
            td = warp_sum_hc(td);
            if (lane == 0) {
                s_sc = sqrtf(ta / (float)h_dim + eps) / sqrtf(td / (float)h_dim + eps);
            }
        }
        __syncthreads();
        scale = s_sc;
    }

    for (int c = tid; c < h_dim; c += 256) {
        const float va = af[c];
        dst[c] = va + gs[c] * (sh[c] - va) + gm[c] * (dl[c] * scale);
    }
}

// Final step of HCCrossPassMixer: optional per-stream delta_rms_match + gated cross-pass mix
//   h_inout = one_plus_dk_eff * h_inout + gamma_eff * (delta * scale)
// Grid: (rows * hc_count), Block: 256
__global__ void __launch_bounds__(256) qwen4_loop_v4_mixer_finish_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ delta,
    const float* __restrict__ one_plus_dk_eff,
    const float* __restrict__ gamma_eff,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps
) {
    const int rs = blockIdx.x;
    const int s = rs % hc_count;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float* hx = h_inout + (size_t)rs * h_dim;
    const float* dl = delta + (size_t)rs * h_dim;
    const float* dk = one_plus_dk_eff + (size_t)s * h_dim;
    const float* gm = gamma_eff + (size_t)s * h_dim;

    float scale = 1.0f;
    if (delta_rms_match) {
        float sum_x = 0.0f, sum_d = 0.0f;
        for (int c = tid; c < h_dim; c += 256) {
            const float vx = hx[c];
            const float vd = dl[c];
            sum_x += vx * vx;
            sum_d += vd * vd;
        }
        sum_x = warp_sum_hc(sum_x);
        sum_d = warp_sum_hc(sum_d);
        __shared__ float sm_x[8], sm_d[8], s_sc;
        if (lane == 0) {
            sm_x[warp] = sum_x;
            sm_d[warp] = sum_d;
        }
        __syncthreads();
        if (warp == 0) {
            float tx = (lane < 8) ? sm_x[lane] : 0.0f;
            float td = (lane < 8) ? sm_d[lane] : 0.0f;
            tx = warp_sum_hc(tx);
            td = warp_sum_hc(td);
            if (lane == 0) {
                s_sc = sqrtf(tx / (float)h_dim + eps) / sqrtf(td / (float)h_dim + eps);
            }
        }
        __syncthreads();
        scale = s_sc;
    }

    for (int c = tid; c < h_dim; c += 256) {
        hx[c] = dk[c] * hx[c] + gm[c] * (dl[c] * scale);
    }
}

// Optional LoopCD-Hidden right before Coda:
//   ext = h + omega * (h - h_ref), h_inout = rms_match(ext, h)
// Grid: per_stream ? (rows * hc_count) : rows, Block: 256
__global__ void __launch_bounds__(256) qwen4_loop_v4_loop_cd_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ h_ref,
    int32_t span_dim,
    float omega,
    float eps
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float* hx = h_inout + (size_t)blk * span_dim;
    const float* hr = h_ref + (size_t)blk * span_dim;

    float sum_h = 0.0f, sum_ext = 0.0f;
    for (int c = tid; c < span_dim; c += 256) {
        const float vh = hx[c];
        const float ve = vh + omega * (vh - hr[c]);
        sum_h += vh * vh;
        sum_ext += ve * ve;
    }
    sum_h = warp_sum_hc(sum_h);
    sum_ext = warp_sum_hc(sum_ext);

    __shared__ float sm_h[8], sm_e[8], s_sc;
    if (lane == 0) {
        sm_h[warp] = sum_h;
        sm_e[warp] = sum_ext;
    }
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? sm_h[lane] : 0.0f;
        float te = (lane < 8) ? sm_e[lane] : 0.0f;
        th = warp_sum_hc(th);
        te = warp_sum_hc(te);
        if (lane == 0) {
            s_sc = sqrtf(th / (float)span_dim + eps) / sqrtf(te / (float)span_dim + eps);
        }
    }
    __syncthreads();

    const float sc = s_sc;
    for (int c = tid; c < span_dim; c += 256) {
        const float vh = hx[c];
        hx[c] = (vh + omega * (vh - hr[c])) * sc;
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
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
        const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
__global__ void __launch_bounds__(256) qwen4_hc_group_rmsnorm_q8_multi_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    HcSmemQ8_1* __restrict__ out_q8,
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
        const int c = (b << 5) + lane;
        const float y = src[c] * inv_rms * __ldg(&ws[c]);
        dst[c] = y;
        const float amax = warp_max_hc(fabsf(y));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
        const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
        const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
        if (lane == 0 || lane == 16) {
            *reinterpret_cast<int4*>(&q_dst[b].qs[lane >> 2]) = make_int4(w, w1, w2, w3);
        }
        if (lane == 0) q_dst[b].d = d;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Grid: (rows, hc_count), Block: 256 — rows in blockIdx.x avoids 65,535 gridDim.y cap at 320K!
__global__ void __launch_bounds__(256) qwen4_hc_inject_rmsnorm_q8_multi_kernel(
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
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    const int rs = r * hc_count + s;
    float* h_s = h_inout + (size_t)rs * h_dim;
    float* dst = out_f32 + (size_t)rs * h_dim;
    const float* ws = next_norm_w + (size_t)s * h_dim;
    const int n_blocks = h_dim >> 5;
    HcSmemQ8_1* q_dst = out_q8 + (size_t)rs * n_blocks;

    barbatos_pdl_wait();
    const float w_inj = 2.0f * sigmoid_exact(inj_logits[(size_t)r * hc_count + s] / (float)hc_count);
    float sum_sq = 0.0f;
    float4* h4 = reinterpret_cast<float4*>(h_s);
    const float4* b4 = reinterpret_cast<const float4*>(branch_out + (size_t)r * h_dim);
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
        const int c = (b << 5) + lane;
        const float y = h_s[c] * inv_rms * __ldg(&ws[c]);
        dst[c] = y;
        const float amax = warp_max_hc(fabsf(y));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
        const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
        const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
        if (lane == 0 || lane == 16) {
            *reinterpret_cast<int4*>(&q_dst[b].qs[lane >> 2]) = make_int4(w, w1, w2, w3);
        }
        if (lane == 0) q_dst[b].d = d;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Grid: (rows, lowrank + (inject_bf16 ? hc_count : 0)), Block: 128 — rows in blockIdx.x avoids 65,535 gridDim.y cap!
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

// 4-row-per-CTA HC Down+SiLU+Inject kernel: 520 CTAs x 256 threads (2 K-iters/thread, 4x weight reuse!).
// Grid: ((rows + 3) / 4, lowrank + (inject_bf16 ? hc_count : 0)), Block: 256
__global__ void __launch_bounds__(256) qwen4_hc_down_q8_silu_inject_4row_kernel(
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
    const int r0 = blockIdx.x * 4;
    const int o = blockIdx.y;
    const int nr = min(4, rows - r0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    barbatos_pdl_wait();
    if (o >= lowrank) {
        const int s_idx = o - lowrank;
        const uint4* wv = reinterpret_cast<const uint4*>(inject_bf16 + (size_t)s_idx * hc_dim);
        const int n8 = hc_dim >> 3;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
            for (int ri = 0; ri < 4; ++ri) {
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
        __shared__ float s_w[4][8];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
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

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b0 = 0; b0 < n_blocks; b0 += 128) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = __ldg(&wq4[b * 2 + half_b]);
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = __ldg(&wds[b]);
            const float dw = __half2float(dh);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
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
    __shared__ float s_w[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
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
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
            const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
            const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
            const float scale = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv_s = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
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
    qwen4_hc_expand_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        x, h_out, rows, h_dim, hc_count);
    return (int32_t)cudaGetLastError();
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
    qwen4_hc_silu_div_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        z, n, 1.0f / (float)hc_count);
    return (int32_t)cudaGetLastError();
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
    qwen4_hc_mix_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h_norm, up_logits, mixed_out, rows, h_dim, hc_count);
    return (int32_t)cudaGetLastError();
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
    qwen4_hc_mean_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h, out, rows, h_dim, hc_count);
    return (int32_t)cudaGetLastError();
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

int32_t barbatos_qwen4_loop_v4_entry_prep_f32(
    const float* anchor,
    const float* s_prev,
    const float* norm_a_w1p,
    const float* norm_s_w1p,
    float* cat_out,
    float* s_hat_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t s_hat_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    qwen4_loop_v4_entry_prep_kernel<<<(unsigned)((int64_t)rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
        anchor, s_prev, norm_a_w1p, norm_s_w1p, cat_out, s_hat_out, h_dim, hc_count, s_hat_rms_match, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_loop_v4_entry_finish_f32(
    const float* anchor,
    const float* s_hat,
    const float* delta,
    const float* gs_tanh,
    const float* gm_eff,
    float* h_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    qwen4_loop_v4_entry_finish_kernel<<<(unsigned)((int64_t)rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
        anchor, s_hat, delta, gs_tanh, gm_eff, h_out, h_dim, hc_count, delta_rms_match, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_loop_v4_mixer_finish_f32(
    float* h_inout,
    const float* delta,
    const float* one_plus_dk_eff,
    const float* gamma_eff,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t delta_rms_match,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    qwen4_loop_v4_mixer_finish_kernel<<<(unsigned)((int64_t)rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
        h_inout, delta, one_plus_dk_eff, gamma_eff, h_dim, hc_count, delta_rms_match, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_loop_v4_loop_cd_f32(
    float* h_inout,
    const float* h_ref,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    int32_t per_stream,
    float omega,
    float eps,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    const int32_t span_dim = per_stream ? h_dim : (hc_count * h_dim);
    const unsigned grid = (unsigned)(per_stream ? ((int64_t)rows * hc_count) : (int64_t)rows);
    qwen4_loop_v4_loop_cd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        h_inout, h_ref, span_dim, omega, eps);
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
        qwen4_hc_group_rmsnorm_q8_multi_kernel, dim3((unsigned)rows, (unsigned)hc_count), dim3(256), 0, stream,
        h, w, out_f32, (HcSmemQ8_1*)out_q8, h_dim, hc_count, eps);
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
        qwen4_hc_inject_rmsnorm_q8_multi_kernel, dim3((unsigned)rows, (unsigned)hc_count), dim3(256), 0, stream,
        h_inout, branch_out, inj_logits, next_norm_w, out_f32, (HcSmemQ8_1*)out_q8, h_dim, hc_count, eps);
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
    if (rows >= 2 && (hc_dim & 31) == 0) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_down_q8_silu_inject_4row_kernel,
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
    if (rows >= 2) {
        return (int32_t)barbatos_launch_pdl(
            qwen4_hc_up_q8_mix_q8_4row_kernel, dim3((unsigned)((rows + 3) / 4), (unsigned)(h_dim / 32)), dim3(512), 0, stream,
            (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, rows, h_dim, lowrank);
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_hc_up_q8_mix_q8_multi_kernel, dim3((unsigned)rows, (unsigned)(h_dim / 32)), dim3(512), 0, stream,
        (const uint8_t*)up_q8_soa, hc_z, h_norm, mixed_out, (HcSmemQ8_1*)q8_out, h_dim, lowrank);
}

}  // extern "C"
