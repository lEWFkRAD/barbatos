// barbatos/cuda/src/qwen4_gdn.cu
// Qwen4-35B-A3B Gated DeltaNet (GDN) linear-attention kernels:
//   - 16 K-heads, 32 V-heads (tiled mapping: k_head = v_head % 16), head_dim = 128, conv_kernel = 4
//   - Causal depthwise conv1d + SiLU with per-slot 3-tap history state [conv_dim, 3]
//   - Exact Gated Delta Rule recurrence (decode rows=1 & multi-token prefill rows=N)
//   - Gated RMSNorm (`ssm_norm.weight` has NO +1 offset; gate activation = sigmoid!)

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

#include <cuda_runtime.h>
#include <cmath>

namespace {

struct __align__(16) GdnSmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

__device__ __forceinline__ float warp_max_gdn(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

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

    barbatos_pdl_wait();
    for (int r = 0; r < rows; ++r) {
        const float x = qkv_in[(size_t)r * C + c];
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        qkv_out[(size_t)r * C + c] = silu_f(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    barbatos_pdl_launch_dependents();
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Snapshot-capturing causal depthwise conv1d + SiLU for speculative block verify (rows <= 16).
// Writes intermediate post-step state `r < rows - 1` into `conv_snaps[r * C * 3 + c * 3 .. +3]`
// and final state `r == rows - 1` into `conv_state` (so full acceptance requires ZERO rollback copy!).
__global__ void qwen4_gdn_conv1d_silu_snap_kernel(
    const float* __restrict__ qkv_in,    // [rows, C]
    const float* __restrict__ conv_w,    // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    float* __restrict__ conv_snaps,      // [rows, C, 3] (out, steps 0..rows-2)
    float* __restrict__ qkv_out,         // [rows, C]
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* w = conv_w + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = conv_state + (size_t)c * 3;
    barbatos_pdl_wait();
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
        if (conv_snaps != nullptr && r + 1 < rows) {
            float* sn = conv_snaps + ((size_t)r * C + c) * 3;
            sn[0] = s0;
            sn[1] = s1;
            sn[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    barbatos_pdl_launch_dependents();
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
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_part_kv[4][32];
    __shared__ float s_part_ov[4][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

    barbatos_pdl_wait();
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

        // Combined Q + K L2-norm reduction (1 barrier instead of 4!)
        const float q_sq = warp_sum_gdn(qv * qv);
        const float k_sq = warp_sum_gdn(kv * kv);
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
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
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        const float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];

        // 2. Delta update and partial output across k_base..k_base+31
        const float delta = (vt - kv_mem) * beta;
        float ov_p = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const float sv = fmaf(s_k[k_base + kk], delta, col[kk]);
            col[kk] = sv;
            ov_p = fmaf(sv, s_q[k_base + kk], ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if (warp == 0) {
            out[(size_t)r * num_v_heads * 128 + hv * 128 + v] =
                s_part_ov[0][lane] + s_part_ov[1][lane] + s_part_ov[2][lane] + s_part_ov[3][lane];
        }
        __syncthreads();
    }

#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
        st_head[(size_t)(k_base + kk) * 128 + v] = col[kk];
    }
    barbatos_pdl_launch_dependents();
}

// Snapshot-capturing zero-spill Gated Delta Rule recurrence for speculative block verify (rows <= 16).
// Writes intermediate post-step state `r < rows - 1` into `ssm_snaps[r * num_v_heads * 16384 + hv * 16384 + ...]`
// and final post-step state `r == rows - 1` into `ssm_state` (so full acceptance needs ZERO rollback copy!).
__global__ void __launch_bounds__(128, 4) qwen4_gdn_recurrence_128_snap_kernel(
    const float* __restrict__ qkv_silu,
    const float* __restrict__ alpha,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snaps,
    float* __restrict__ out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads
) {
    const int hv = blockIdx.x;
    const int v_blk = blockIdx.y;
    if (hv >= num_v_heads || v_blk >= 4) return;
    const int hk = hv % num_k_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int v = v_blk * 32 + lane;
    const int k_base = warp * 32;
    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);
    const size_t state_stride = (size_t)num_v_heads * 128 * 128;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_part_kv[4][32];
    __shared__ float s_part_ov[4][32];
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;

    barbatos_pdl_wait();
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

        const float q_sq = warp_sum_gdn(qv * qv);
        const float k_sq = warp_sum_gdn(kv * kv);
        if (lane == 0) {
            s_red_q[warp] = q_sq;
            s_red_k[warp] = k_sq;
        }
        __syncthreads();
        if (warp == 0) {
            float tq = (lane < 4) ? s_red_q[lane] : 0.0f;
            float tk = (lane < 4) ? s_red_k[lane] : 0.0f;
            tq = warp_sum_gdn(tq);
            tk = warp_sum_gdn(tk);
            if (lane == 0) {
                s_q_inv = rsqrtf(tq + 1e-6f) * q_scale;
                s_k_inv = rsqrtf(tk + 1e-6f);
            }
        }
        __syncthreads();
        s_q[tid] = qv * s_q_inv;
        s_k[tid] = kv * s_k_inv;
        __syncthreads();

        const float decay = __expf(a_val * softplus_f(alpha[(size_t)r * num_v_heads + hv] + dt_b));
        const float beta = sigmoid_f(beta_raw[(size_t)r * num_v_heads + hv]);
        const float vt = row_qkv[v_off + v];

        float kv_p = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const float sv = col[kk] * decay;
            col[kk] = sv;
            kv_p = fmaf(sv, s_k[k_base + kk], kv_p);
        }
        s_part_kv[warp][lane] = kv_p;
        __syncthreads();
        const float kv_mem = s_part_kv[0][lane] + s_part_kv[1][lane] + s_part_kv[2][lane] + s_part_kv[3][lane];

        const float delta = (vt - kv_mem) * beta;
        float ov_p = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 32; ++kk) {
            const float sv = fmaf(s_k[k_base + kk], delta, col[kk]);
            col[kk] = sv;
            ov_p = fmaf(sv, s_q[k_base + kk], ov_p);
        }
        s_part_ov[warp][lane] = ov_p;
        __syncthreads();
        if (warp == 0) {
            out[(size_t)r * num_v_heads * 128 + hv * 128 + v] =
                s_part_ov[0][lane] + s_part_ov[1][lane] + s_part_ov[2][lane] + s_part_ov[3][lane];
        }
        if (ssm_snaps != nullptr && r + 1 < rows) {
            float* sn_head = ssm_snaps + (size_t)r * state_stride + (size_t)hv * 128 * 128;
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                sn_head[(size_t)(k_base + kk) * 128 + v] = col[kk];
            }
        }
        __syncthreads();
    }

#pragma unroll 4
    for (int kk = 0; kk < 32; ++kk) {
        st_head[(size_t)(k_base + kk) * 128 + v] = col[kk];
    }
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Chunked Parallel WY-Transform GDN Prefill (BT=16, SM 12.0 TF32 Tensor Cores)
// Exact algebraic equivalent of token-serial Gated Delta Rule recurrence!
// Grid: (num_v_heads, 4) = 128 CTAs, Block: 256 threads (8 warps), ~42 KiB SMEM (2 CTAs/SM -> 1 wave!).
// ============================================================================
__device__ __forceinline__ uint32_t gdn_f32_to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ void gdn_mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__global__ void __launch_bounds__(256, 2) qwen4_gdn_prefill_wy16_kernel(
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
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int grp = lane >> 2;     // 0..7
    const int t4 = lane & 3;       // 0..3

    const int conv_dim = (num_k_heads * 2 + num_v_heads) * 128;
    const int q_off = hk * 128;
    const int k_off = num_k_heads * 128 + hk * 128;
    const int v_off = num_k_heads * 2 * 128 + hv * 128 + v_blk * 32;
    const float a_val = ssm_a[hv];
    const float dt_b = dt_bias[hv];
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_S[128][33];   // 16,896 B: recurrent state S[k, v_local]
    __shared__ float s_k[16][129];   //  8,256 B: L2-normalized K
    __shared__ float s_qw[16][129];  //  8,256 B: L2-normalized Q (then overwritten by W)
    __shared__ float s_u[16][33];    //  2,112 B: U -> U_tilde
    __shared__ float s_o[16][33];    //  2,112 B: O_inter
    __shared__ float s_tmp[16][33];  //  2,112 B: split-K partial merge buffer
    __shared__ float s_T[16][17];    //  1,088 B: A -> T = (I + A)^-1
    __shared__ float s_M[16][17];    //  1,088 B: intra-chunk causal attention M
    __shared__ float s_G[16];        //     64 B: cumulative log-decay G_i
    __shared__ float s_beta[16];     //     64 B: beta_i
    __shared__ float s_bexpG[16];    //     64 B: beta_i * exp(G_i)
    __shared__ float s_expG[16];     //     64 B: exp(G_i)

    barbatos_pdl_wait();
    float* st_head = ssm_state + (size_t)hv * 128 * 128;
    for (int idx = tid; idx < 128 * 32; idx += 256) {
        const int kk = idx >> 5;
        const int vl = idx & 31;
        s_S[kk][vl] = st_head[(size_t)kk * 128 + v_blk * 32 + vl];
    }
    __syncthreads();

    for (int c0 = 0; c0 < rows; c0 += 16) {
        const int B = min(16, rows - c0);

        // 1. Load & L2-normalize Q and K for 16 tokens (8 warps x 2 rows each, zero block barriers!)
        for (int pass = 0; pass < 2; ++pass) {
            const int i = warp + pass * 8;
            if (i < B) {
                const float* rq = qkv_silu + (size_t)(c0 + i) * conv_dim;
                float q0 = rq[q_off + lane], q1 = rq[q_off + lane + 32],
                      q2 = rq[q_off + lane + 64], q3 = rq[q_off + lane + 96];
                float k0 = rq[k_off + lane], k1 = rq[k_off + lane + 32],
                      k2 = rq[k_off + lane + 64], k3 = rq[k_off + lane + 96];
                float q_inv = rsqrtf(warp_sum_gdn(q0*q0 + q1*q1 + q2*q2 + q3*q3) + 1e-6f) * q_scale;
                float k_inv = rsqrtf(warp_sum_gdn(k0*k0 + k1*k1 + k2*k2 + k3*k3) + 1e-6f);
                s_qw[i][lane] = q0 * q_inv;
                s_qw[i][lane + 32] = q1 * q_inv;
                s_qw[i][lane + 64] = q2 * q_inv;
                s_qw[i][lane + 96] = q3 * q_inv;
                s_k[i][lane] = k0 * k_inv;
                s_k[i][lane + 32] = k1 * k_inv;
                s_k[i][lane + 64] = k2 * k_inv;
                s_k[i][lane + 96] = k3 * k_inv;
            } else {
                s_qw[i][lane] = 0.0f; s_qw[i][lane + 32] = 0.0f;
                s_qw[i][lane + 64] = 0.0f; s_qw[i][lane + 96] = 0.0f;
                s_k[i][lane] = 0.0f; s_k[i][lane + 32] = 0.0f;
                s_k[i][lane + 64] = 0.0f; s_k[i][lane + 96] = 0.0f;
            }
        }
        if (tid == 0) {
            float g_acc = 0.0f;
            for (int i = 0; i < 16; ++i) {
                if (i < B) {
                    const float gi = a_val * softplus_f(alpha[(size_t)(c0 + i) * num_v_heads + hv] + dt_b);
                    g_acc += gi;
                    s_G[i] = g_acc;
                    const float bi = sigmoid_f(beta_raw[(size_t)(c0 + i) * num_v_heads + hv]);
                    const float egi = __expf(g_acc);
                    s_beta[i] = bi;
                    s_expG[i] = egi;
                    s_bexpG[i] = bi * egi;
                } else {
                    s_G[i] = g_acc;
                    s_beta[i] = 0.0f;
                    s_expG[i] = 0.0f;
                    s_bexpG[i] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 2a. M[16, 16] = lower(e^{G_i - G_j} * Q @ K^T) via SM 12.0 TF32 Tensor Cores (4 K-splits x 2 N-tiles = 8 warps!)
        {
            const int wk = warp & 3;   // 0..3 -> d = wk*32 .. +31
            const int nt = warp >> 2;  // 0 (cols 0..7) or 1 (cols 8..15)
            const int n0 = nt * 8;
            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            float kk0 = 0.0f, kk1 = 0.0f, kk2 = 0.0f, kk3 = 0.0f;
#pragma unroll
            for (int k0 = wk * 32; k0 < (wk + 1) * 32; k0 += 8) {
                const uint32_t b0 = gdn_f32_to_tf32(s_k[n0 + grp][k0 + t4    ]);
                const uint32_t b1 = gdn_f32_to_tf32(s_k[n0 + grp][k0 + t4 + 4]);
                const uint32_t qa0 = gdn_f32_to_tf32(s_qw[grp    ][k0 + t4    ]);
                const uint32_t qa1 = gdn_f32_to_tf32(s_qw[grp + 8][k0 + t4    ]);
                const uint32_t qa2 = gdn_f32_to_tf32(s_qw[grp    ][k0 + t4 + 4]);
                const uint32_t qa3 = gdn_f32_to_tf32(s_qw[grp + 8][k0 + t4 + 4]);
                gdn_mma_m16n8k8_tf32(qk0, qk1, qk2, qk3, qa0, qa1, qa2, qa3, b0, b1);

                const uint32_t ka0 = gdn_f32_to_tf32(s_k[grp    ][k0 + t4    ]);
                const uint32_t ka1 = gdn_f32_to_tf32(s_k[grp + 8][k0 + t4    ]);
                const uint32_t ka2 = gdn_f32_to_tf32(s_k[grp    ][k0 + t4 + 4]);
                const uint32_t ka3 = gdn_f32_to_tf32(s_k[grp + 8][k0 + t4 + 4]);
                gdn_mma_m16n8k8_tf32(kk0, kk1, kk2, kk3, ka0, ka1, ka2, ka3, b0, b1);
            }
            // Store QK partials into s_o (nt=0) / s_u (nt=1)
            float (*dst_qk)[33] = (nt == 0) ? s_o : s_u;
            dst_qk[grp    ][wk * 8 + 2 * t4    ] = qk0;
            dst_qk[grp    ][wk * 8 + 2 * t4 + 1] = qk1;
            dst_qk[grp + 8][wk * 8 + 2 * t4    ] = qk2;
            dst_qk[grp + 8][wk * 8 + 2 * t4 + 1] = qk3;
            __syncthreads();
            const int i = tid >> 4;
            const int j = tid & 15;
            if (i < B && j <= i) {
                const float (*src_qk)[33] = (j < 8) ? s_o : s_u;
                const int jc = j & 7;
                const float d_qk = src_qk[i][jc] + src_qk[i][8 + jc] + src_qk[i][16 + jc] + src_qk[i][24 + jc];
                s_M[i][j] = __expf(s_G[i] - s_G[j]) * d_qk;
            } else {
                s_M[i][j] = 0.0f;
            }
            __syncthreads();
            // Store KK partials into s_o (nt=0) / s_u (nt=1)
            dst_qk[grp    ][wk * 8 + 2 * t4    ] = kk0;
            dst_qk[grp    ][wk * 8 + 2 * t4 + 1] = kk1;
            dst_qk[grp + 8][wk * 8 + 2 * t4    ] = kk2;
            dst_qk[grp + 8][wk * 8 + 2 * t4 + 1] = kk3;
            __syncthreads();
            if (i < B && j < i) {
                const float (*src_kk)[33] = (j < 8) ? s_o : s_u;
                const int jc = j & 7;
                const float d_kk = src_kk[i][jc] + src_kk[i][8 + jc] + src_kk[i][16 + jc] + src_kk[i][24 + jc];
                s_T[i][j] = s_beta[i] * __expf(s_G[i] - s_G[j]) * d_kk;
            } else {
                s_T[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Exact unit lower-triangular inversion T = (I + A)^-1 (16 columns solved independently in registers!)
        {
            float col_t[16];
            if (tid < 16) {
                const int j = tid;
#pragma unroll
                for (int i = 0; i < 16; ++i) col_t[i] = 0.0f;
                if (j < B) {
                    col_t[j] = 1.0f;
                    for (int i = j + 1; i < B; ++i) {
                        float sum = -s_T[i][j];
                        for (int m = j + 1; m < i; ++m) {
                            sum = fmaf(-s_T[i][m], col_t[m], sum);
                        }
                        col_t[i] = sum;
                    }
                }
            }
            __syncthreads();
            if (tid < 16) {
                const int j = tid;
#pragma unroll
                for (int i = 0; i < 16; ++i) s_T[i][j] = col_t[i];
            }
        }
        __syncthreads();

        // 4. O_inter[16, 32] = (diag(e^G) * Q) @ S via SM 12.0 TF32 Tensor Cores (4 V-tiles x 2 K-splits = 8 warps!)
        {
            const int wv = warp & 3;
            const int wk = warp >> 2;
            const int v0 = wv * 8;
            const float g0 = s_expG[grp];
            const float g1 = s_expG[grp + 8];
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int k0 = wk * 64; k0 < (wk + 1) * 64; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(g0 * s_qw[grp    ][k0 + t4    ]);
                const uint32_t a1 = gdn_f32_to_tf32(g1 * s_qw[grp + 8][k0 + t4    ]);
                const uint32_t a2 = gdn_f32_to_tf32(g0 * s_qw[grp    ][k0 + t4 + 4]);
                const uint32_t a3 = gdn_f32_to_tf32(g1 * s_qw[grp + 8][k0 + t4 + 4]);
                const uint32_t b0 = gdn_f32_to_tf32(s_S[k0 + t4    ][v0 + grp]);
                const uint32_t b1 = gdn_f32_to_tf32(s_S[k0 + t4 + 4][v0 + grp]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            if (wk == 1) {
                s_tmp[grp    ][v0 + 2 * t4    ] = acc0;
                s_tmp[grp    ][v0 + 2 * t4 + 1] = acc1;
                s_tmp[grp + 8][v0 + 2 * t4    ] = acc2;
                s_tmp[grp + 8][v0 + 2 * t4 + 1] = acc3;
            }
            __syncthreads();
            if (wk == 0) {
                s_o[grp    ][v0 + 2 * t4    ] = acc0 + s_tmp[grp    ][v0 + 2 * t4    ];
                s_o[grp    ][v0 + 2 * t4 + 1] = acc1 + s_tmp[grp    ][v0 + 2 * t4 + 1];
                s_o[grp + 8][v0 + 2 * t4    ] = acc2 + s_tmp[grp + 8][v0 + 2 * t4    ];
                s_o[grp + 8][v0 + 2 * t4 + 1] = acc3 + s_tmp[grp + 8][v0 + 2 * t4 + 1];
            }
        }
        __syncthreads();

        // 5. W[16, 128] = T @ (diag(beta*e^G)*K) via TF32 MMA + load V ONCE into s_tmp -> U[16, 32] = T @ (diag(beta)*V)!
        {
            // Load V[16, 32] * beta ONCE into s_tmp (2 coalesced loads/thread!)
            const int vl = tid & 31;
            const int rb = (tid >> 5) * 2;
            for (int p = 0; p < 2; ++p) {
                const int i = rb + p;
                s_tmp[i][vl] = (i < B) ? (s_beta[i] * qkv_silu[(size_t)(c0 + i) * conv_dim + v_off + vl]) : 0.0f;
            }
            // Simultaneously compute W[16, 128] = T @ (diag(bexpG) * K) via 4 MMA instructions/warp!
            const int d0 = warp * 16;
            float w0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k0 = 0; k0 < 16; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(s_T[grp    ][k0 + t4    ]);
                const uint32_t a1 = gdn_f32_to_tf32(s_T[grp + 8][k0 + t4    ]);
                const uint32_t a2 = gdn_f32_to_tf32(s_T[grp    ][k0 + t4 + 4]);
                const uint32_t a3 = gdn_f32_to_tf32(s_T[grp + 8][k0 + t4 + 4]);
                const float s0 = s_bexpG[k0 + t4    ];
                const float s1 = s_bexpG[k0 + t4 + 4];
                const uint32_t b00 = gdn_f32_to_tf32(s0 * s_k[k0 + t4    ][d0 + grp]);
                const uint32_t b01 = gdn_f32_to_tf32(s1 * s_k[k0 + t4 + 4][d0 + grp]);
                gdn_mma_m16n8k8_tf32(w0[0], w0[1], w0[2], w0[3], a0, a1, a2, a3, b00, b01);
                const uint32_t b10 = gdn_f32_to_tf32(s0 * s_k[k0 + t4    ][d0 + 8 + grp]);
                const uint32_t b11 = gdn_f32_to_tf32(s1 * s_k[k0 + t4 + 4][d0 + 8 + grp]);
                gdn_mma_m16n8k8_tf32(w1[0], w1[1], w1[2], w1[3], a0, a1, a2, a3, b10, b11);
            }
            s_qw[grp    ][d0 + 2 * t4    ] = w0[0];
            s_qw[grp    ][d0 + 2 * t4 + 1] = w0[1];
            s_qw[grp + 8][d0 + 2 * t4    ] = w0[2];
            s_qw[grp + 8][d0 + 2 * t4 + 1] = w0[3];
            s_qw[grp    ][d0 + 8 + 2 * t4    ] = w1[0];
            s_qw[grp    ][d0 + 8 + 2 * t4 + 1] = w1[1];
            s_qw[grp + 8][d0 + 8 + 2 * t4    ] = w1[2];
            s_qw[grp + 8][d0 + 8 + 2 * t4 + 1] = w1[3];
            __syncthreads();
            // Compute U[16, 32] = T @ s_tmp directly from SMEM (zero global loads!)
            for (int p = 0; p < 2; ++p) {
                const int i = rb + p;
                float uv = 0.0f;
                if (i < B) {
                    for (int j = 0; j <= i; ++j) {
                        uv = fmaf(s_T[i][j], s_tmp[j][vl], uv);
                    }
                }
                s_u[i][vl] = uv;
            }
        }
        __syncthreads();

        // 6. U_tilde[16, 32] = U - W @ S via SM 12.0 TF32 Tensor Cores!
        {
            const int wv = warp & 3;
            const int wk = warp >> 2;
            const int v0 = wv * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int k0 = wk * 64; k0 < (wk + 1) * 64; k0 += 8) {
                const uint32_t a0 = gdn_f32_to_tf32(s_qw[grp    ][k0 + t4    ]);
                const uint32_t a1 = gdn_f32_to_tf32(s_qw[grp + 8][k0 + t4    ]);
                const uint32_t a2 = gdn_f32_to_tf32(s_qw[grp    ][k0 + t4 + 4]);
                const uint32_t a3 = gdn_f32_to_tf32(s_qw[grp + 8][k0 + t4 + 4]);
                const uint32_t b0 = gdn_f32_to_tf32(s_S[k0 + t4    ][v0 + grp]);
                const uint32_t b1 = gdn_f32_to_tf32(s_S[k0 + t4 + 4][v0 + grp]);
                gdn_mma_m16n8k8_tf32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
            }
            if (wk == 1) {
                s_tmp[grp    ][v0 + 2 * t4    ] = acc0;
                s_tmp[grp    ][v0 + 2 * t4 + 1] = acc1;
                s_tmp[grp + 8][v0 + 2 * t4    ] = acc2;
                s_tmp[grp + 8][v0 + 2 * t4 + 1] = acc3;
            }
            __syncthreads();
            if (wk == 0) {
                s_u[grp    ][v0 + 2 * t4    ] -= (acc0 + s_tmp[grp    ][v0 + 2 * t4    ]);
                s_u[grp    ][v0 + 2 * t4 + 1] -= (acc1 + s_tmp[grp    ][v0 + 2 * t4 + 1]);
                s_u[grp + 8][v0 + 2 * t4    ] -= (acc2 + s_tmp[grp + 8][v0 + 2 * t4    ]);
                s_u[grp + 8][v0 + 2 * t4 + 1] -= (acc3 + s_tmp[grp + 8][v0 + 2 * t4 + 1]);
            }
        }
        __syncthreads();

        // 7. Final chunk outputs O[16, 32] = O_inter + M @ U_tilde -> write to global out!
        {
            const int vl = tid & 31;
            const int row_base = (tid >> 5) * 2;
            for (int p = 0; p < 2; ++p) {
                const int i = row_base + p;
                if (i < B) {
                    float ov = s_o[i][vl];
                    for (int j = 0; j <= i; ++j) {
                        ov = fmaf(s_M[i][j], s_u[j][vl], ov);
                    }
                    out[(size_t)(c0 + i) * num_v_heads * 128 + hv * 128 + v_blk * 32 + vl] = ov;
                }
            }
        }

        // 8. State update S[128, 32] = e^{G_{B-1}} * S + (diag(e^{G_{B-1} - G_i}) * K)^T @ U_tilde via TF32 MMA!
        {
            const int wk = warp >> 1;  // 0..3 -> k_base = wk * 32
            const int wv = warp & 1;   // 0..1 -> v_base = wv * 16
            const int kb0 = wk * 32;
            const int vb0 = wv * 16;
            const float g_end = s_G[B - 1];
            const float decay_end = __expf(g_end);

            float s_acc[2][2][4];
#pragma unroll
            for (int mk = 0; mk < 2; ++mk) {
                const int kr = kb0 + mk * 16;
#pragma unroll
                for (int nv = 0; nv < 2; ++nv) {
                    const int vr = vb0 + nv * 8;
                    s_acc[mk][nv][0] = decay_end * s_S[kr + grp    ][vr + 2 * t4    ];
                    s_acc[mk][nv][1] = decay_end * s_S[kr + grp    ][vr + 2 * t4 + 1];
                    s_acc[mk][nv][2] = decay_end * s_S[kr + grp + 8][vr + 2 * t4    ];
                    s_acc[mk][nv][3] = decay_end * s_S[kr + grp + 8][vr + 2 * t4 + 1];
                }
            }
#pragma unroll
            for (int i0 = 0; i0 < 16; i0 += 8) {
                const float eg0 = (i0 + t4 < B) ? __expf(g_end - s_G[i0 + t4]) : 0.0f;
                const float eg1 = (i0 + t4 + 4 < B) ? __expf(g_end - s_G[i0 + t4 + 4]) : 0.0f;
#pragma unroll
                for (int mk = 0; mk < 2; ++mk) {
                    const int kr = kb0 + mk * 16;
                    const uint32_t a0 = gdn_f32_to_tf32(eg0 * s_k[i0 + t4    ][kr + grp    ]);
                    const uint32_t a1 = gdn_f32_to_tf32(eg0 * s_k[i0 + t4    ][kr + grp + 8]);
                    const uint32_t a2 = gdn_f32_to_tf32(eg1 * s_k[i0 + t4 + 4][kr + grp    ]);
                    const uint32_t a3 = gdn_f32_to_tf32(eg1 * s_k[i0 + t4 + 4][kr + grp + 8]);
#pragma unroll
                    for (int nv = 0; nv < 2; ++nv) {
                        const int vr = vb0 + nv * 8;
                        const uint32_t b0 = gdn_f32_to_tf32(s_u[i0 + t4    ][vr + grp]);
                        const uint32_t b1 = gdn_f32_to_tf32(s_u[i0 + t4 + 4][vr + grp]);
                        gdn_mma_m16n8k8_tf32(
                            s_acc[mk][nv][0], s_acc[mk][nv][1], s_acc[mk][nv][2], s_acc[mk][nv][3],
                            a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int mk = 0; mk < 2; ++mk) {
                const int kr = kb0 + mk * 16;
#pragma unroll
                for (int nv = 0; nv < 2; ++nv) {
                    const int vr = vb0 + nv * 8;
                    s_S[kr + grp    ][vr + 2 * t4    ] = s_acc[mk][nv][0];
                    s_S[kr + grp    ][vr + 2 * t4 + 1] = s_acc[mk][nv][1];
                    s_S[kr + grp + 8][vr + 2 * t4    ] = s_acc[mk][nv][2];
                    s_S[kr + grp + 8][vr + 2 * t4 + 1] = s_acc[mk][nv][3];
                }
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 128 * 32; idx += 256) {
        const int kk = idx >> 5;
        const int vl = idx & 31;
        st_head[(size_t)kk * 128 + v_blk * 32 + vl] = s_S[kk][vl];
    }
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_wait();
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
    barbatos_pdl_launch_dependents();
    x_inout[base + d] = normed * sigmoid_f(z[base + d]);
}

// Fused 1-row GDN per-head RMSNorm + sigmoid(z) gate + direct Q8_1 quantization into `out_q8[num_v_heads * 4]`!
// Eliminates separate `barbatos_quantize_q8_1_f32` launch + 16 KB VRAM round-trip x 54 GDN visits/token!
__global__ void __launch_bounds__(128) qwen4_gdn_norm_gate_q8_1row_kernel(
    const float* __restrict__ x_in,    // [num_v_heads * 128]
    const float* __restrict__ z,       // [num_v_heads * 128]
    const float* __restrict__ norm_w,  // [128]
    GdnSmemQ8_1* __restrict__ out_q8,  // [num_v_heads * 4]
    float eps
) {
    const int hv = blockIdx.x;
    const int d = threadIdx.x;  // 0..127 (4 warps = 4 Q8_1 blocks of 32!)
    const size_t base = (size_t)hv * 128;
    barbatos_pdl_wait();
    const float xv = x_in[base + d];

    __shared__ float s_red[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float sq = warp_sum_gdn(xv * xv);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum_gdn(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    const float y = (xv * s_red[0] * norm_w[d]) * sigmoid_f(z[base + d]);
    const float amax = warp_max_gdn(fabsf(y));
    const float scale = amax / 127.0f;
    const float inv_s = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
    const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    barbatos_pdl_launch_dependents();
    GdnSmemQ8_1* dst = out_q8 + hv * 4 + warp;
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) dst->d = scale;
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
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_kernel, dim3((unsigned)((conv_dim + 255) / 256)), dim3(256), 0, stream,
        qkv_in, conv_w, conv_state, qkv_out, rows, conv_dim);
}

int32_t barbatos_qwen4_gdn_conv1d_silu_snap_f32(
    const float* qkv_in,
    const float* conv_w,
    float* conv_state,
    float* conv_snaps,
    float* qkv_out,
    int32_t rows,
    int32_t conv_dim,
    void* stream
) {
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_conv1d_silu_snap_kernel, dim3((unsigned)((conv_dim + 255) / 256)), dim3(256), 0, stream,
        qkv_in, conv_w, conv_state, conv_snaps, qkv_out, rows, conv_dim);
}

int32_t barbatos_qwen4_gdn_recurrence_snap_f32(
    const float* qkv_silu,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* dt_bias,
    float* ssm_state,
    float* ssm_snaps,
    float* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t head_dim,
    void* stream
) {
    if (head_dim == 128) {
        dim3 grid((unsigned)num_v_heads, 4);
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_snap_kernel, grid, dim3(128), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, ssm_snaps, out,
            rows, num_k_heads, num_v_heads);
    }
    return barbatos_qwen4_gdn_recurrence_f32(
        qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, out,
        rows, num_k_heads, num_v_heads, head_dim, stream);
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
        static const bool force_serial = (std::getenv("BARBATOS_QWEN4_GDN_SERIAL") != nullptr);
        dim3 grid((unsigned)num_v_heads, 4);
        if (rows >= 32 && !force_serial) {
            return (int32_t)barbatos_launch_pdl(
                qwen4_gdn_prefill_wy16_kernel, grid, dim3(256), 0, stream,
                qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, out,
                rows, num_k_heads, num_v_heads);
        }
        return (int32_t)barbatos_launch_pdl(
            qwen4_gdn_recurrence_128_kernel, grid, dim3(128), 0, stream,
            qkv_silu, alpha, beta_raw, ssm_a, dt_bias, ssm_state, out,
            rows, num_k_heads, num_v_heads);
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
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_norm_gate_kernel, dim3((unsigned)(rows * num_v_heads)), dim3(128), 0, stream,
        x_inout, z, norm_w, head_dim, eps);
}

int32_t barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
    const float* x_in,
    const float* z,
    const float* norm_w,
    void* out_q8,
    int32_t num_v_heads,
    float eps,
    void* stream
) {
    return (int32_t)barbatos_launch_pdl(
        qwen4_gdn_norm_gate_q8_1row_kernel, dim3((unsigned)num_v_heads), dim3(128), 0, stream,
        x_in, z, norm_w, (GdnSmemQ8_1*)out_q8, eps);
}

}  // extern "C"
