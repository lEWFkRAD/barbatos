// barbatos/cuda/src/qwen4_hc.cu
// Qwen4-35B-A3B 4-stream Hyper-Connection Gated-Residual kernels.
// Compiled WITHOUT --use_fast_math (build.rs) for strict IEEE FP32 precision across 40 layers + loop passes.

#include "barbatos_cuda.h"

#include <cuda_runtime.h>
#include <cmath>

namespace {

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

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < h_dim; c += blockDim.x) {
        const float v = src[c];
        sum_sq += v * v;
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
    for (int c = threadIdx.x; c < h_dim; c += blockDim.x) {
        dst[c] = src[c] * inv_rms * ws[c];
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

// Post-branch gated injection into all `hc_count` streams:
//   h[r, s, c] += branch_out[r, c] * (2.0 * sigmoid(inj_logits[r, s] / hc_count))
__global__ void qwen4_hc_inject_add_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ branch_out,
    const float* __restrict__ inj_logits,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * hc_count * h_dim;
    if (idx >= total) return;
    const int32_t r = (int32_t)(idx / ((int64_t)hc_count * h_dim));
    const int32_t rem = (int32_t)(idx % ((int64_t)hc_count * h_dim));
    const int32_t s = rem / h_dim;
    const int32_t c = rem % h_dim;
    const float w = 2.0f * sigmoid_exact(inj_logits[(size_t)r * hc_count + s] / (float)hc_count);
    h_inout[idx] += branch_out[(size_t)r * h_dim + c] * w;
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

    float s_n0 = 0.0f, s_n1 = 0.0f, s_dot = 0.0f, s_diff = 0.0f;
    for (int c = tid; c < h_dim; c += 256) {
        const float v0 = a[c];
        const float v1 = b[c];
        const float dv = v1 - v0;
        s_n0 += v0 * v0;
        s_n1 += v1 * v1;
        s_dot += v0 * v1;
        s_diff += dv * dv;
    }
    s_n0 = warp_sum_hc(s_n0);
    s_n1 = warp_sum_hc(s_n1);
    s_dot = warp_sum_hc(s_dot);
    s_diff = warp_sum_hc(s_diff);

    __shared__ float sm_n0[8], sm_n1[8], sm_dot[8], sm_diff[8];
    __shared__ float s_alpha_eff, s_rho;
    if (lane == 0) {
        sm_n0[warp] = s_n0;
        sm_n1[warp] = s_n1;
        sm_dot[warp] = s_dot;
        sm_diff[warp] = s_diff;
    }
    __syncthreads();
    if (warp == 0) {
        float tn0 = (lane < 8) ? sm_n0[lane] : 0.0f;
        float tn1 = (lane < 8) ? sm_n1[lane] : 0.0f;
        float tdot = (lane < 8) ? sm_dot[lane] : 0.0f;
        float tdiff = (lane < 8) ? sm_diff[lane] : 0.0f;
        tn0 = warp_sum_hc(tn0);
        tn1 = warp_sum_hc(tn1);
        tdot = warp_sum_hc(tdot);
        tdiff = warp_sum_hc(tdiff);
        if (lane == 0) {
            const float n0 = sqrtf(fmaxf(tn0, 1e-12f));
            const float n1 = sqrtf(fmaxf(tn1, 1e-12f));
            const float cos_s = fminf(1.0f, fmaxf(-1.0f, tdot / (n0 * n1 + 1e-12f)));
            // Soft radial norm preservation widened to [0.50, 1.25] so Qwen4's real 1.54x pass-1 norm (n0/n1~0.65) isn't clipped!
            const float rho = fminf(1.25f, fmaxf(0.50f, n0 / (n1 + 1e-12f)));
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
    qwen4_hc_group_rmsnorm_kernel<<<(unsigned)(rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
        h, w, out, h_dim, hc_count, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_hc_silu_div_f32(
    float* z,
    int32_t rows,
    int32_t lowrank,
    int32_t hc_count,
    void* stream
) {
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
    const int64_t total = (int64_t)rows * h_dim;
    qwen4_hc_mix_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h_norm, up_logits, mixed_out, rows, h_dim, hc_count);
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
    const int64_t total = (int64_t)rows * hc_count * h_dim;
    qwen4_hc_inject_add_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h_inout, branch_out, inj_logits, rows, h_dim, hc_count);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_loop_exit_blend_f32(
    const float* h_pass0,
    float* h_pass1_inout,
    int32_t n_elems,
    float alpha,
    void* stream
) {
    qwen4_loop_exit_blend_kernel<<<(unsigned)((n_elems + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        h_pass0, h_pass1_inout, n_elems, alpha);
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
    qwen4_loop_adaptive_blend_kernel<<<(unsigned)(rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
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
    qwen4_loop_v4_entry_prep_kernel<<<(unsigned)(rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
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
    qwen4_loop_v4_entry_finish_kernel<<<(unsigned)(rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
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
    qwen4_loop_v4_mixer_finish_kernel<<<(unsigned)(rows * hc_count), 256, 0, (cudaStream_t)stream>>>(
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
    const int32_t span_dim = per_stream ? h_dim : (hc_count * h_dim);
    const unsigned grid = (unsigned)(per_stream ? (rows * hc_count) : rows);
    qwen4_loop_v4_loop_cd_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        h_inout, h_ref, span_dim, omega, eps);
    return (int32_t)cudaGetLastError();
}

}  // extern "C"
