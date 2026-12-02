#include "kiln_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// OCP FP4 E2M1 lookup table (4-bit code -> signed float)
__device__ __constant__ float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Decode UE4M3 / E4M3 sub-block scale byte (positive scale, same exponent bias 7 as FP8 E4M3)
__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = b;
    return (float)v;
}

// Sigmoid router + bias top-k selection + normalized weights * weight_scale
// One block per token row, 128 threads (1 thread per expert, supports up to 256).
__global__ void moe_route_sigmoid_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t n_expert,
    int32_t k,
    float weight_scale
) {
    const int r = blockIdx.x;
    const int e = threadIdx.x;
    __shared__ float s_score[256];
    __shared__ float s_biased[256];

    if (e < n_expert) {
        float p = sigmoidf_(logits[(size_t)r * n_expert + e]);
        s_score[e] = p;
        s_biased[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (e == 0) {
        int32_t ids[16];
        float ws[16];
        bool used[256];
        for (int i = 0; i < n_expert; ++i) used[i] = false;
        float wsum = 0.0f;
        for (int j = 0; j < k; ++j) {
            int best = -1;
            float best_val = -INFINITY;
            for (int i = 0; i < n_expert; ++i) {
                if (!used[i] && s_biased[i] > best_val) {
                    best_val = s_biased[i];
                    best = i;
                }
            }
            used[best] = true;
            ids[j] = best;
            ws[j] = s_score[best];
            wsum += ws[j];
        }
        float norm = wsum > 1e-12f ? (weight_scale / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[(size_t)r * k + j] = ids[j];
            out_weights[(size_t)r * k + j] = ws[j] * norm;
        }
    }
}

// Dot product of one NVFP4 row (in_dim values, in_dim/64 blocks of 36 bytes) against FP32 x.
// Executed cooperatively by 1 warp (32 lanes).
__device__ __forceinline__ float warp_dot_nvfp4_row(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    int32_t in_dim,
    int lane
) {
    const int n_blocks = in_dim >> 6; // in_dim / 64
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 36;
        // 4 sub-blocks of 16 values; 32 lanes -> lane / 8 = sub-block s (0..3), lane % 8 = byte j (0..7)
        const int s = lane >> 3;
        const int j = lane & 7;
        const float d = ue4m3_to_f32(blk[s]);
        const uint8_t qbyte = blk[4 + s * 8 + j];
        const float w_lo = kE2M1[qbyte & 0x0F] * d;
        const float w_hi = kE2M1[qbyte >> 4] * d;
        const int base_c = (b << 6) + (s << 4);
        acc = fmaf(w_lo, x[base_c + j], acc);
        acc = fmaf(w_hi, x[base_c + j + 8], acc);
    }
    return warp_sum(acc);
}

// Dot product of one Q8_0 row (in_dim values, in_dim/32 blocks of 34 bytes) against FP32 x.
__device__ __forceinline__ float warp_dot_q8_0_row(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x,
    int32_t in_dim,
    int lane
) {
    const int n_blocks = in_dim >> 5;
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 34;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        __half dh;
        *reinterpret_cast<uint16_t*>(&dh) = d_bits;
        float d = __half2float(dh);
        int8_t q = (int8_t)blk[2 + lane];
        acc = fmaf(d * (float)q, x[(b << 5) + lane], acc);
    }
    return warp_sum(acc);
}

// Stage 1: Gate + Up + Softcapped SwiGLU for each (row, slot) pair.
// Grid: ((n_ff + 3) / 4, rows * k), 128 threads (4 warps = 4 hidden units per block).
__global__ void moe_gate_up_swiglu_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ expert_ids,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_out, // [rows * k, n_ff]
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    const int pair = blockIdx.y;
    if (j >= n_ff) return;

    const int row = pair / k;
    const int exp_id = expert_ids[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const float* x = x_f32 + (size_t)row * n_embd;

    float g_val, u_val;
    if (quant_type == 40) {
        const size_t row_bytes = (size_t)(n_embd / 64) * 36;
        const size_t gu_bytes = (size_t)n_ff * row_bytes;
        const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
        const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
        const float* tail = reinterpret_cast<const float*>(blob + tail_off);
        g_val = warp_dot_nvfp4_row(blob + (size_t)j * row_bytes, x, n_embd, lane) * tail[0];
        u_val = warp_dot_nvfp4_row(blob + gu_bytes + (size_t)j * row_bytes, x, n_embd, lane) * tail[1];
    } else {
        const size_t row_bytes = (size_t)(n_embd / 32) * 34;
        const size_t gu_bytes = (size_t)n_ff * row_bytes;
        g_val = warp_dot_q8_0_row(blob + (size_t)j * row_bytes, x, n_embd, lane);
        u_val = warp_dot_q8_0_row(blob + gu_bytes + (size_t)j * row_bytes, x, n_embd, lane);
    }

    if (lane == 0) {
        // Exact Inkling 2 softcapped SwiGLU:
        // h = gate_softcap * tanh(g / gate_softcap) * sigmoid(g) * up_softcap * tanh(u / up_softcap)
        float g_act = (gate_softcap > 0.0f)
            ? (gate_softcap * tanhf(g_val / gate_softcap) * sigmoidf_(g_val))
            : (g_val * sigmoidf_(g_val));
        float u_act = (up_softcap > 0.0f)
            ? (up_softcap * tanhf(u_val / up_softcap))
            : u_val;
        h_out[(size_t)pair * n_ff + j] = g_act * u_act;
    }
}

// Stage 2: Down projection + weighted sum over k selected experts -> out_f32[rows, n_embd].
// Grid: ((n_embd + 3) / 4, rows), 128 threads (4 warps = 4 output channels per block).
__global__ void moe_down_sum_kernel(
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (c >= n_embd) return;

    float sum = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int pair = row * k + s;
        const int exp_id = expert_ids[pair];
        const float w = expert_weights[pair];
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
        const float* h = h_in + (size_t)pair * n_ff;

        float d_val;
        if (quant_type == 40) {
            const size_t gu_row_bytes = (size_t)(n_embd / 64) * 36;
            const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
            const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
            const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
            const float* tail = reinterpret_cast<const float*>(blob + tail_off);
            d_val = warp_dot_nvfp4_row(blob + down_off + (size_t)c * d_row_bytes, h, n_ff, lane) * tail[2];
        } else {
            const size_t gu_row_bytes = (size_t)(n_embd / 32) * 34;
            const size_t d_row_bytes = (size_t)(n_ff / 32) * 34;
            const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
            d_val = warp_dot_q8_0_row(blob + down_off + (size_t)c * d_row_bytes, h, n_ff, lane);
        }
        if (lane == 0) {
            sum = fmaf(w, d_val, sum);
        }
    }
    if (lane == 0) {
        out_f32[(size_t)row * n_embd + c] = sum;
    }
}

} // namespace

extern "C" {

int32_t kiln_moe_route_sigmoid(
    const float* logits,
    const float* bias,
    int32_t* out_ids,
    float* out_weights,
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    float weight_scale,
    void* stream
) {
    if (rows <= 0) return 0;
    int threads = n_expert <= 128 ? 128 : 256;
    moe_route_sigmoid_kernel<<<rows, threads, 0, (cudaStream_t)stream>>>(
        logits, bias, out_ids, out_weights, n_expert, k, weight_scale);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_moe_forward_overlay(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 g1((n_ff + 3) / 4, rows * k);
    moe_gate_up_swiglu_kernel<<<g1, 128, 0, (cudaStream_t)stream>>>(
        x_f32, expert_ids, expert_ptrs, scratch_gu,
        n_embd, n_ff, k, quant_type, gate_softcap, up_softcap);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    dim3 g2((n_embd + 3) / 4, rows);
    moe_down_sum_kernel<<<g2, 128, 0, (cudaStream_t)stream>>>(
        scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
        n_embd, n_ff, k, quant_type);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
