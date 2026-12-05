// barbatos/cuda/src/qwen4_gdn.cu
// Qwen4-35B-A3B Gated DeltaNet (GDN) linear-attention kernels:
//   - 16 K-heads, 32 V-heads (tiled mapping: k_head = v_head % 16), head_dim = 128, conv_kernel = 4
//   - Causal depthwise conv1d + SiLU with per-slot 3-tap history state [conv_dim, 3]
//   - Exact Gated Delta Rule recurrence (decode rows=1 & multi-token prefill rows=N)
//   - Gated RMSNorm (`ssm_norm.weight` has NO +1 offset; gate activation = sigmoid!)

#include "barbatos_cuda.h"

#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum_gdn(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Causal depthwise conv1d (K=4) over `qkv[rows, C]` with persistent state `conv_state[C, 3]` (oldest..newest).
// Weight `conv_w[C, 4]` where index 0 is oldest tap (t-3) and index 3 is current tap (t).
// Applies SiLU after conv1d and updates `conv_state` to hold the last 3 pre-conv inputs.
__global__ void qwen4_gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv_in,    // [rows, C]
    const float* __restrict__ conv_w,    // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    float* __restrict__ qkv_out,         // [rows, C]
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = conv_state + (size_t)c * 3;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    for (int r = 0; r < rows; ++r) {
        const float x = qkv_in[(size_t)r * C + c];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(size_t)r * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Exact Gated Delta Rule recurrence for all 32 V-heads (1 CTA per V-head, 128 threads = 1 thread per V-dim column!).
// State layout: `ssm_state[num_v_heads, 128, 128]` indexed `[hv * 16384 + k * 128 + v]` -> 100% coalesced across v=0..127!
// Inputs:
//   qkv_silu: [rows, 8192] = [Q(2048) | K(2048) | V(4096)] (V already in tiled GGUF head order: k_head = hv % 16)
//   alpha:    [rows, 32]   (pre-reordered to tiled V-head order)
//   beta_raw: [rows, 32]   (pre-reordered to tiled V-head order)
//   ssm_a:    [32]         (-exp(A_log), pre-reordered)
//   dt_bias:  [32]         (pre-reordered)
// Output:
//   out:      [rows, 4096] (32 V-heads x 128)
__global__ void __launch_bounds__(128) qwen4_gdn_recurrence_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim
) {
    const int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    const int hk = hv % num_k_heads;
    const int v = threadIdx.x;  // 0..127
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * head_dim; // 8192
    const int q_off = hk * head_dim;
    const int k_off = num_k_heads * head_dim + hk * head_dim;
    const int v_off = num_k_heads * 2 * head_dim + hv * head_dim;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf((float)head_dim);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

    // Load thread's 128-float column S[:, v] into registers ONCE across all `rows` tokens!
    float* st_head = ssm_state + (size_t)hv * head_dim * head_dim;
    float col[128];
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        col[k] = st_head[(size_t)k * 128 + v];
    }

    const int lane = v & 31;
    const int warp = v >> 5;

    for (int r = 0; r < rows; ++r) {
        const float* row_qkv = qkv_silu + (size_t)r * conv_dim;
        const float qv = row_qkv[q_off + v];
        const float kv = row_qkv[k_off + v];

        // L2-normalize Q and K in FP32 (eps = 1e-6), plus Q *= 1/sqrt(128)
        float q_sq = warp_sum_gdn(qv * qv);
        if (lane == 0) s_red[warp] = q_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_gdn(tot);
            if (lane == 0) s_q_inv = rsqrtf(tot + 1e-6f) * q_scale;
        }
        __syncthreads();
        s_q[v] = qv * s_q_inv;

        float k_sq = warp_sum_gdn(kv * kv);
        if (lane == 0) s_red[warp] = k_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_gdn(tot);
            if (lane == 0) s_k_inv = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        s_k[v] = kv * s_k_inv;
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)r * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)r * num_v_heads + hv]);
        const float vt = row_qkv[v_off + v];

        // 1. Decay state and compute kv_mem = S^T k
        float kv_mem = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            const float sv = col[k] * decay;
            col[k] = sv;
            kv_mem = fmaf(sv, s_k[k], kv_mem);
        }

        // 2. Delta update: S[:, v] += k * ((vt - kv_mem) * beta) and compute out[v] = S^T q
        const float delta = (vt - kv_mem) * beta;
        float ov = 0.0f;
#pragma unroll 4
        for (int k = 0; k < 128; ++k) {
            const float sv = fmaf(s_k[k], delta, col[k]);
            col[k] = sv;
            ov = fmaf(sv, s_q[k], ov);
        }

        out[(size_t)r * num_v_heads * head_dim + hv * head_dim + v] = ov;
        __syncthreads();
    }

    // Store updated recurrent state column back to global VRAM
#pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        st_head[(size_t)k * 128 + v] = col[k];
    }
}

// High-occupancy zero-spill Gated Delta Rule recurrence for head_dim == 128.
// Grid: (num_v_heads, 4) = 128 CTAs (4x SM occupancy on Blackwell!), Block: 128 threads (4 warps x 32 lanes).
//   - blockIdx.x = hv (0..31), blockIdx.y = v_blk (0..3) -> v = v_blk*32 + lane (100% coalesced across lane 0..31!)
//   - warp (0..3) owns k_base = warp*32 .. k_base+31 -> ONLY 32 floats per thread (ZERO local-memory register spill!)
__global__ void __launch_bounds__(128, 4) qwen4_gdn_recurrence_128_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    if (hv >= num_v_heads || v_blk >= 4) return;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;    // 0..127
    const int lane = tid & 31;      // 0..31 -> v_local
    const int warp = tid >> 5;      // 0..3  -> k_blk
    const int v = v_blk * 32 + lane;
    const int k_base = warp * 32;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    __shared__ float s_part[4][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

    float* st_head = ssm_state + (size_t)hv * 128 * 128;
    float col[32];
#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
        col[kk] = st_head[(size_t)(k_base + kk) * 128 + v];
    }

    for (int r = 0; r < rows; ++r) {
        const float* row_qkv = qkv_silu + (size_t)r * conv_dim;
        const float qv = row_qkv[q_off + tid];
        const float kv = row_qkv[k_off + tid];

        // L2-normalize Q and K in FP32 (eps = 1e-6), plus Q *= 1/sqrt(128)
        float q_sq = warp_sum_gdn(qv * qv);
        if (lane == 0) s_red[warp] = q_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_gdn(tot);
            if (lane == 0) s_q_inv = rsqrtf(tot + 1e-6f) * q_scale;
        }
        float k_sq = warp_sum_gdn(kv * kv);
        __syncthreads();
        if (lane == 0) s_red[warp] = k_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum_gdn(tot);
            if (lane == 0) s_k_inv = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = kv * s_k_inv;
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)r * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)r * num_v_heads + hv]);
        const float vt = row_qkv[v_off + v];

        // 1. Decay state and compute partial kv_mem across k_base..k_base+31
        float kv_p = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fmaf(sv, s_k[k_base + kk], kv_p);
        }
        s_part[warp][lane] = kv_p;
        __syncthreads();
        const float kv_mem = s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];

        // 2. Delta update and partial output across k_base..k_base+31
        const float delta = (vt - kv_mem) * beta;
        float ov_p = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const float sv = fmaf(s_k[k_base + kk], delta, col[kk]);
            col[kk] = sv;
            ov_p = fmaf(sv, s_q[k_base + kk], ov_p);
        }
        __syncthreads();
        s_part[warp][lane] = ov_p;
        __syncthreads();
        if (warp == 0) {
            out[(size_t)r * num_v_heads * 128 + hv * 128 + v] =
                s_part[0][lane] + s_part[1][lane] + s_part[2][lane] + s_part[3][lane];
        }
        __syncthreads();
    }

#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
        st_head[(size_t)(k_base + kk) * 128 + v] = col[kk];
    }
}

// Per-head RMSNorm (ssm_norm WITHOUT +1!) + sigmoid(z) gate:
//   out[r, hv, d] = rmsnorm(x[r, hv, :], ssm_norm, eps)[d] * sigmoid(z[r, hv, d])
// Grid: (rows * num_v_heads), Block: 128
__global__ void __launch_bounds__(128) qwen4_gdn_norm_gate_kernel(
    float* __restrict__ x_inout,       // [rows, num_v_heads * 128]
    const float* __restrict__ z,       // [rows, num_v_heads * 128]
    const float* __restrict__ norm_w,  // [128] (NO +1 offset!)
    int32_t head_dim,
    float eps
) {
    const int rh = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = (size_t)rh * head_dim;
    const float xv = x_inout[base + d];

    __shared__ float s_red[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_gdn(xv * xv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum_gdn(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    const float normed = xv * s_red[0] * norm_w[d];
    x_inout[base + d] = normed * sigmoid_f(z[base + d]);
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_gdn_conv1d_silu_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    qwen4_gdn_conv1d_silu_kernel<<<(unsigned)((conv_dim + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        qkv_in, conv_w, conv_state, qkv_out, rows, conv_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_gdn_recurrence_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (head_dim == 128) {
        dim3 grid((unsigned)num_v_heads, 4);
        qwen4_gdn_recurrence_128_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, out,
            rows, num_k_heads, num_v_heads);
        return (int32_t)cudaGetLastError();
    }
    qwen4_gdn_recurrence_kernel<<<(unsigned)num_v_heads, 128, 0, (cudaStream_t)stream>>>(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, out,
        rows, num_k_heads, num_v_heads, head_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen4_gdn_norm_gate_f32(
    float* x_inout,
    const float* z,
    const float* norm_w,
    int32_t rows,
    int32_t num_v_heads,
    int32_t head_dim,
    float eps,
    void* stream
) {
    qwen4_gdn_norm_gate_kernel<<<(unsigned)(rows * num_v_heads), 128, 0, (cudaStream_t)stream>>>(
        x_inout, z, norm_w, head_dim, eps);
    return (int32_t)cudaGetLastError();
}

}  // extern "C"
