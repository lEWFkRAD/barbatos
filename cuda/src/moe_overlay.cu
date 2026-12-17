#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"
#include "barbatos_ptx_compat.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>

namespace {

static std::atomic<int32_t> g_moe_m_tile_override{0};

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

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// SM-portable FP4 E2M1x2 -> __half2 (native hardware on SM 12.0+, exact bit-unpack LUT on SM < 12.0).
__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t byte) {
    return barbatos_ptx::fp4x2_to_half2(byte);
}

__device__ __forceinline__ float half2_sum(__half2 v) {
    float2 f = __half22float2(v);
    return f.x + f.y;
}

__device__ __forceinline__ float clamp_f16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ __half2 floats2half2_clamped(float a, float b) {
    return __floats2half2_rn(clamp_f16(a), clamp_f16(b));
}

__device__ __forceinline__ float h2_dot_f32(__half2 a, __half2 b, float acc) {
    const float2 fa = __half22float2(a);
    const float2 fb = __half22float2(b);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}

__device__ __forceinline__ float fp4_subblock_dot_f32(
    uint32_t w0, uint32_t w1,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    float s = 0.0f;
    float2 f;
    f = __half22float2(fp4x2_to_half2((uint8_t)(w0      ))); s = fmaf(f.x, x0.x, fmaf(f.y, x2.x, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w0 >>  8))); s = fmaf(f.x, x0.y, fmaf(f.y, x2.y, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w0 >> 16))); s = fmaf(f.x, x0.z, fmaf(f.y, x2.z, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w0 >> 24))); s = fmaf(f.x, x0.w, fmaf(f.y, x2.w, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w1      ))); s = fmaf(f.x, x1.x, fmaf(f.y, x3.x, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w1 >>  8))); s = fmaf(f.x, x1.y, fmaf(f.y, x3.y, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w1 >> 16))); s = fmaf(f.x, x1.z, fmaf(f.y, x3.z, s));
    f = __half22float2(fp4x2_to_half2((uint8_t)(w1 >> 24))); s = fmaf(f.x, x1.w, fmaf(f.y, x3.w, s));
    return s;
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t raw2) {
    return barbatos_ptx::fp8x2_e4m3_to_half2(raw2);
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    return __low2float(fp8x2_e4m3_to_half2((uint16_t)b));
}

__device__ __forceinline__ void atomic_add_f32x2(float* addr, float v0, float v1) {
    barbatos_ptx::atomic_add_f32x2(addr, v0, v1);
}

struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float d;
    float _pad[3];
};

// Warp-parallel sigmoid router + bias top-k selection (1 warp = 32 lanes, 4 experts/lane -> 8 warp reductions!)
__global__ void __launch_bounds__(32) moe_route_sigmoid_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t n_expert,
    int32_t k,
    float weight_scale
) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x & 31;

    float score[8];
    float biased[8];
    int n_local = 0;
    barbatos_pdl_wait();
    for (int e = lane; e < n_expert; e += 32) {
        float p = sigmoidf_(logits[(size_t)r * n_expert + e]);
        score[n_local] = p;
        biased[n_local] = p + (bias ? bias[e] : 0.0f);
        ++n_local;
    }

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        float best_sc = 0.0f;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (biased[i] > best_val) {
                best_val = biased[i];
                best_idx = lane + i * 32;
                best_sc = score[i];
                best_slot = i;
            }
        }
        // Warp-level argmax reduction
        float cur_val = best_val;
        int cur_idx = best_idx;
        float cur_sc = best_sc;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, cur_val, m);
            int oi = __shfl_xor_sync(0xffffffffu, cur_idx, m);
            float os = __shfl_xor_sync(0xffffffffu, cur_sc, m);
            if (ov > cur_val || (ov == cur_val && oi < cur_idx)) {
                cur_val = ov;
                cur_idx = oi;
                cur_sc = os;
            }
        }
        if (best_idx == cur_idx && best_slot >= 0) {
            biased[best_slot] = -INFINITY;
        }
        if (lane == 0) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_sc;
            wsum += cur_sc;
        }
    }
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        float norm = wsum > 1e-12f ? (weight_scale / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[(size_t)r * k + j] = ids[j];
            out_weights[(size_t)r * k + j] = ws[j] * norm;
        }
    }
}

// Warp-parallel softmax router + top-k selection + renormalization (supports up to 256 experts: 8/lane)
__global__ void __launch_bounds__(32) moe_route_softmax_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t n_expert,
    int32_t k
) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x & 31;

    float vals[8];
    int n_local = 0;
    float lmax = -INFINITY;
    barbatos_pdl_wait();
    for (int e = lane; e < n_expert; e += 32) {
        float v = logits[(size_t)r * n_expert + e];
        vals[n_local++] = v;
        lmax = fmaxf(lmax, v);
    }
    const float gmax = warp_max(lmax);

    float lsum = 0.0f;
    for (int i = 0; i < n_local; ++i) {
        float ex = __expf(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    const float inv_z = 1.0f / fmaxf(warp_sum(lsum), 1e-20f);
    for (int i = 0; i < n_local; ++i) {
        vals[i] *= inv_z;
    }

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = lane + i * 32;
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int cur_idx = best_idx;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, cur_val, m);
            int oi = __shfl_xor_sync(0xffffffffu, cur_idx, m);
            if (ov > cur_val || (ov == cur_val && oi < cur_idx)) {
                cur_val = ov;
                cur_idx = oi;
            }
        }
        if (best_idx == cur_idx && best_slot >= 0) {
            vals[best_slot] = -INFINITY;
        }
        if (lane == 0) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_val;
            wsum += cur_val;
        }
    }
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        const float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[(size_t)r * k + j] = ids[j];
            out_weights[(size_t)r * k + j] = ws[j] * inv;
        }
    }
}

// Fused 1-row softmax router + top-k selection + zero out_f32[0..zero_elems) in ONE 256-thread launch!
// Warp 0 runs exact softmax + top-k while warps 1..7 zero out_f32 in parallel -> eliminates 72 cudaMemsetAsync launches!
__global__ void __launch_bounds__(256) moe_route_softmax_zero_1row_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_zero,
    int32_t zero_elems,
    int32_t n_expert,
    int32_t k
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (warp > 0) {
        barbatos_pdl_wait();
        // Warps 1..7 (224 threads) zero out_zero in float4 stores (2048 floats = 512 float4 = 2.3 stores/thread!)
        const int z_tid = tid - 32;
        if ((((uintptr_t)out_zero) & 15u) == 0u) {
            const int n4 = zero_elems >> 2;
            float4* z4 = reinterpret_cast<float4*>(out_zero);
            const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = z_tid; i < n4; i += 224) {
                z4[i] = z0;
            }
            const int tail = n4 << 2;
            for (int i = tail + z_tid; i < zero_elems; i += 224) {
                out_zero[i] = 0.0f;
            }
        } else {
            for (int i = z_tid; i < zero_elems; i += 224) {
                out_zero[i] = 0.0f;
            }
        }
        barbatos_pdl_launch_dependents();
        return;
    }

    float vals[8];
    int n_local = 0;
    float lmax = -INFINITY;
    barbatos_pdl_wait();
    for (int e = lane; e < n_expert; e += 32) {
        float v = logits[e];
        vals[n_local++] = v;
        lmax = fmaxf(lmax, v);
    }
    const float gmax = warp_max(lmax);

    float lsum = 0.0f;
    for (int i = 0; i < n_local; ++i) {
        float ex = __expf(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    const float inv_z = 1.0f / fmaxf(warp_sum(lsum), 1e-20f);
    for (int i = 0; i < n_local; ++i) {
        vals[i] *= inv_z;
    }

    int32_t ids[16];
    float ws[16];
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = lane + i * 32;
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int cur_idx = best_idx;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, cur_val, m);
            int oi = __shfl_xor_sync(0xffffffffu, cur_idx, m);
            if (ov > cur_val || (ov == cur_val && oi < cur_idx)) {
                cur_val = ov;
                cur_idx = oi;
            }
        }
        if (best_idx == cur_idx && best_slot >= 0) {
            vals[best_slot] = -INFINITY;
        }
        if (lane == 0) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_val;
            wsum += cur_val;
        }
    }
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        const float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[j] = ids[j];
            out_weights[j] = ws[j] * inv;
        }
    }
}

// SM 12.0 Hardware-FP4 + FP32 FMA vectorized row dot against L1/L2-cached float4 x (overflow-proof!)
__device__ __forceinline__ float warp_dot_nvfp4_fast(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ sx,
    int32_t in_dim,
    int lane
) {
    const int n_blocks = in_dim >> 6; // in_dim / 64 (36 for 2304, 18 for 1152)
    const int blk_off = lane >> 2;    // 0..7
    const int s = lane & 3;           // sub-block 0..3 inside the 64-elem block

    float acc = 0.0f;
    const float* sx_coh = nullptr;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        float d = 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
        if (b < n_blocks) {
            const uint8_t* blk = row_ptr + (size_t)b * 36;
            d = ue4m3_to_f32(blk[s]);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + s * 8);
            w0 = qp[0];
            w1 = qp[1];
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
            sx_coh = barbatos_pdl_coherent(sx);
        }
        if (b < n_blocks) {
            const float4* x4 = reinterpret_cast<const float4*>(sx_coh + (b << 6) + (s << 4));
            const float4 x0 = x4[0]; // xp[0..3]
            const float4 x1 = x4[1]; // xp[4..7]
            const float4 x2 = x4[2]; // xp[8..11]
            const float4 x3 = x4[3]; // xp[12..15]
            acc = fmaf(d, fp4_subblock_dot_f32(w0, w1, x0, x1, x2, x3), acc);
        }
    }
    return warp_sum(acc);
}

// Fast __dp4a Q8_0 row dot against SMEM Q8_1 activation!
__device__ __forceinline__ float warp_dot_q8_0_dp4a(
    const uint8_t* __restrict__ row_ptr,
    const SmemQ8_1* __restrict__ sx,
    int32_t in_dim,
    int lane
) {
    const int n_blocks = in_dim >> 5;
    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const uint8_t* blk = row_ptr + (size_t)b * 34;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = d_bits;
            const float dw = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
            const int32_t dot4 = __dp4a(w4, sx[b].qs[sub_w], 0);
            acc = fmaf(dw * sx[b].d, (float)dot4, acc);
        }
    }
    return warp_sum(acc);
}

// Fused single-pass SM 12.0 FP4 + FP32 FMA Gate+Up dot product (overflow-proof!)
__device__ __forceinline__ void warp_dot_nvfp4_gate_up(
    const uint8_t* __restrict__ gate_row,
    const uint8_t* __restrict__ up_row,
    const float* __restrict__ sx,
    int32_t in_dim,
    int lane,
    float& out_g,
    float& out_u
) {
    const int n_blocks = in_dim >> 6;
    const int blk_off = lane >> 2;
    const int s = lane & 3;

    const float* sx_coh = barbatos_pdl_coherent(sx);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        if (b < n_blocks) {
            const float4* x4 = reinterpret_cast<const float4*>(sx_coh + (b << 6) + (s << 4));
            const float4 x0 = x4[0];
            const float4 x1 = x4[1];
            const float4 x2 = x4[2];
            const float4 x3 = x4[3];

            const uint8_t* gblk = gate_row + (size_t)b * 36;
            const float dg = ue4m3_to_f32(gblk[s]);
            const uint32_t* gqp = reinterpret_cast<const uint32_t*>(gblk + 4 + s * 8);
            acc_g = fmaf(dg, fp4_subblock_dot_f32(gqp[0], gqp[1], x0, x1, x2, x3), acc_g);

            const uint8_t* ublk = up_row + (size_t)b * 36;
            const float du = ue4m3_to_f32(ublk[s]);
            const uint32_t* uqp = reinterpret_cast<const uint32_t*>(ublk + 4 + s * 8);
            acc_u = fmaf(du, fp4_subblock_dot_f32(uqp[0], uqp[1], x0, x1, x2, x3), acc_u);
        }
    }
    out_g = warp_sum(acc_g);
    out_u = warp_sum(acc_u);
}

// Zero-SMEM SM 12.0 NVFP4 Stage 1: Fused single-pass Gate + Up + Softcapped SwiGLU!
__global__ void __launch_bounds__(128) moe_gate_up_swiglu_nvfp4_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ expert_ids,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.y;
    const int j = blockIdx.x * 4 + warp;
    if (j >= n_ff) return;

    const int row = pair / k;
    const float* x = x_f32 + (size_t)row * n_embd;
    barbatos_pdl_wait();
    const int exp_id = expert_ids[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);

    const size_t row_bytes = (size_t)(n_embd / 64) * 36;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
    const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    float g_raw, u_raw;
    warp_dot_nvfp4_gate_up(
        blob + (size_t)j * row_bytes,
        blob + gu_bytes + (size_t)j * row_bytes,
        x, n_embd, lane, g_raw, u_raw
    );

    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        float g_val = g_raw * tail[0];
        float u_val = u_raw * tail[1];
        float g_act = (gate_softcap > 0.0f)
            ? (gate_softcap * fast_tanh(g_val / gate_softcap) * sigmoidf_(g_val))
            : (g_val * sigmoidf_(g_val));
        float u_act = (up_softcap > 0.0f)
            ? (up_softcap * fast_tanh(u_val / up_softcap))
            : u_val;
        h_out[(size_t)pair * n_ff + j] = g_act * u_act;
    }
}

// Parallel-K (k=8 across blockIdx.z -> 4,608 blocks across 188 SMs!) Zero-SMEM NVFP4 Down + atomicAdd!
__global__ void __launch_bounds__(128) moe_down_sum_nvfp4_kernel(
    const float* __restrict__ h_in,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.y; // row * k + s (all k experts run in parallel!)
    const int row = pair / k;
    const int c = blockIdx.x * 4 + warp;
    if (c >= n_embd) return;

    const size_t gu_row_bytes = (size_t)(n_embd / 64) * 36;
    const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;

    const int exp_id = barbatos_pdl_load_settled_i32(&expert_ids[pair]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const float* hs = h_in + (size_t)pair * n_ff;
    float d_val = warp_dot_nvfp4_fast(blob + down_off + (size_t)c * d_row_bytes, hs, n_ff, lane) * tail[2];
    const float w = expert_weights[pair];
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        atomicAdd(&out_f32[(size_t)row * n_embd + c], w * d_val);
    }
}

// Zero-SMEM Pre-Quantized Q8_0 Stage 1 (L20..23 coda experts — eliminates 1,152-block SMEM re-quantization!)
__global__ void __launch_bounds__(128) moe_gate_up_swiglu_q8_preq_kernel(
    const SmemQ8_1* __restrict__ x_q8_1,
    const int32_t* __restrict__ expert_ids,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.y;
    const int j = blockIdx.x * 4 + warp;
    if (j >= n_ff) return;

    const int row = pair / k;
    const int n_blocks = n_embd >> 5;
    const SmemQ8_1* xq = x_q8_1 + (size_t)row * n_blocks;
    barbatos_pdl_wait();
    const SmemQ8_1* xq_c = barbatos_pdl_coherent(xq);
    const int exp_id = expert_ids[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t row_bytes = (size_t)n_blocks * 34;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;

    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
    float acc_g = 0.0f, acc_u = 0.0f;
    const uint8_t* gr = blob + (size_t)j * row_bytes;
    const uint8_t* ur = blob + gu_bytes + (size_t)j * row_bytes;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int32_t x4 = xq_c[b].qs[sub_w];
            const float dx = xq_c[b].d;

            const uint8_t* gblk = gr + (size_t)b * 34;
            __half gdh; *reinterpret_cast<uint16_t*>(&gdh) = *reinterpret_cast<const uint16_t*>(gblk);
            const uint16_t* gp16 = reinterpret_cast<const uint16_t*>(gblk + 2 + sub_w * 4);
            const int32_t gw4 = (int32_t)((uint32_t)gp16[0] | ((uint32_t)gp16[1] << 16));
            acc_g = fmaf(__half2float(gdh) * dx, (float)__dp4a(gw4, x4, 0), acc_g);

            const uint8_t* ublk = ur + (size_t)b * 34;
            __half udh; *reinterpret_cast<uint16_t*>(&udh) = *reinterpret_cast<const uint16_t*>(ublk);
            const uint16_t* up16 = reinterpret_cast<const uint16_t*>(ublk + 2 + sub_w * 4);
            const int32_t uw4 = (int32_t)((uint32_t)up16[0] | ((uint32_t)up16[1] << 16));
            acc_u = fmaf(__half2float(udh) * dx, (float)__dp4a(uw4, x4, 0), acc_u);
        }
    }
    float g_val = warp_sum(acc_g);
    float u_val = warp_sum(acc_u);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        float g_act = (gate_softcap > 0.0f)
            ? (gate_softcap * tanhf(g_val / gate_softcap) * sigmoidf_(g_val))
            : (g_val * sigmoidf_(g_val));
        float u_act = (up_softcap > 0.0f)
            ? (up_softcap * tanhf(u_val / up_softcap))
            : u_val;
        h_out[(size_t)pair * n_ff + j] = g_act * u_act;
    }
}

// Parallel-K Zero-SMEM Pre-Quantized Q8_0 Stage 2 (L20..23 coda experts -> 4,608 blocks across 188 SMs!)
__global__ void __launch_bounds__(128) moe_down_sum_q8_preq_kernel(
    const SmemQ8_1* __restrict__ h_q8_1,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.y;
    const int row = pair / k;
    const int c = blockIdx.x * 4 + warp;
    if (c >= n_embd) return;

    const int n_blocks = n_ff >> 5;
    const SmemQ8_1* hq = h_q8_1 + (size_t)pair * n_blocks;
    const int exp_id = barbatos_pdl_load_settled_i32(&expert_ids[pair]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t gu_row_bytes = (size_t)(n_embd / 32) * 34;
    const size_t d_row_bytes = (size_t)n_blocks * 34;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const uint8_t* dr = blob + down_off + (size_t)c * d_row_bytes;

    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
    const SmemQ8_1* hq_c = nullptr;
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        float df = 0.0f;
        int32_t w4 = 0;
        if (b < n_blocks) {
            const uint8_t* blk = dr + (size_t)b * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            df = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
            hq_c = barbatos_pdl_coherent(hq);
        }
        if (b < n_blocks) {
            const int32_t x4 = hq_c[b].qs[sub_w];
            const float dx = hq_c[b].d;
            acc = fmaf(df * dx, (float)__dp4a(w4, x4, 0), acc);
        }
    }
    const float w = expert_weights[pair];
    float d_val = warp_sum(acc);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        atomicAdd(&out_f32[(size_t)row * n_embd + c], w * d_val);
    }
}

// Stage 1: Gate + Up + Softcapped SwiGLU — tuned for 188-SM Blackwell occupancy (2 warps/block, zero giant SMEM!)
__global__ void __launch_bounds__(64) moe_gate_up_swiglu_kernel(
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ expert_ids,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap
) {
    __shared__ SmemQ8_1 sx_q8[72]; // 2.5 KiB (only used for Q8_0 layers 20..23)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.y;
    const int row = pair / k;
    const float* x = x_f32 + (size_t)row * n_embd;

    if (quant_type != 40) {
        const int nb = n_embd >> 5;
        for (int b = warp; b < nb; b += 2) {
            float v = x[(b << 5) + lane];
            float amax = warp_max(fabsf(v));
            float d = amax / 127.0f;
            float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
            int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
            int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) sx_q8[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (lane == 0) sx_q8[b].d = d;
        }
        __syncthreads();
    }

    const int j = blockIdx.x * 2 + warp;
    if (j >= n_ff) return;

    const int exp_id = expert_ids[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);

    float g_val, u_val;
    if (quant_type == 40) {
        const size_t row_bytes = (size_t)(n_embd / 64) * 36;
        const size_t gu_bytes = (size_t)n_ff * row_bytes;
        const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
        const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
        const float* tail = reinterpret_cast<const float*>(blob + tail_off);
        g_val = warp_dot_nvfp4_fast(blob + (size_t)j * row_bytes, x, n_embd, lane) * tail[0];
        u_val = warp_dot_nvfp4_fast(blob + gu_bytes + (size_t)j * row_bytes, x, n_embd, lane) * tail[1];
    } else {
        const size_t row_bytes = (size_t)(n_embd / 32) * 34;
        const size_t gu_bytes = (size_t)n_ff * row_bytes;
        g_val = warp_dot_q8_0_dp4a(blob + (size_t)j * row_bytes, sx_q8, n_embd, lane);
        u_val = warp_dot_q8_0_dp4a(blob + gu_bytes + (size_t)j * row_bytes, sx_q8, n_embd, lane);
    }

    if (lane == 0) {
        float g_act = (gate_softcap > 0.0f)
            ? (gate_softcap * tanhf(g_val / gate_softcap) * sigmoidf_(g_val))
            : (g_val * sigmoidf_(g_val));
        float u_act = (up_softcap > 0.0f)
            ? (up_softcap * tanhf(u_val / up_softcap))
            : u_val;
        h_out[(size_t)pair * n_ff + j] = g_act * u_act;
    }
}

// Stage 2: Down projection + weighted sum over k selected experts — 2 warps/block (1152 blocks across 188 SMs!)
__global__ void __launch_bounds__(64) moe_down_sum_kernel(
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
    __shared__ SmemQ8_1 sh_q8[8][36]; // 10.3 KiB (only used for Q8_0 layers 20..23)

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y;

    if (quant_type != 40) {
        const int nb = n_ff >> 5;
        for (int s = 0; s < k; ++s) {
            const float* hs = h_in + (size_t)(row * k + s) * n_ff;
            for (int b = warp; b < nb; b += 2) {
                float v = hs[(b << 5) + lane];
                float amax = warp_max(fabsf(v));
                float d = amax / 127.0f;
                float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
                int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
                int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
                int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
                int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
                if ((lane & 3) == 0) sh_q8[s][b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (lane == 0) sh_q8[s][b].d = d;
            }
        }
        __syncthreads();
    }

    const int c = blockIdx.x * 2 + warp;
    if (c >= n_embd) return;

    float sum = 0.0f;
    for (int s = 0; s < k; ++s) {
        const int pair = row * k + s;
        const int exp_id = expert_ids[pair];
        const float w = expert_weights[pair];
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);

        float d_val;
        if (quant_type == 40) {
            const size_t gu_row_bytes = (size_t)(n_embd / 64) * 36;
            const size_t d_row_bytes = (size_t)(n_ff / 64) * 36;
            const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
            const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
            const float* tail = reinterpret_cast<const float*>(blob + tail_off);
            const float* hs = h_in + (size_t)pair * n_ff;
            d_val = warp_dot_nvfp4_fast(blob + down_off + (size_t)c * d_row_bytes, hs, n_ff, lane) * tail[2];
        } else {
            const size_t gu_row_bytes = (size_t)(n_embd / 32) * 34;
            const size_t d_row_bytes = (size_t)(n_ff / 32) * 34;
            const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
            d_val = warp_dot_q8_0_dp4a(blob + down_off + (size_t)c * d_row_bytes, sh_q8[s], n_ff, lane);
        }
        if (lane == 0) sum = fmaf(w, d_val, sum);
    }
    if (lane == 0) {
        out_f32[(size_t)row * n_embd + c] = sum;
    }
}

// ---- Expert-Grouped Weight-Reuse Tiled MoE (rows in 2..=32, CNT in 1..=8, 100% CUDA-Graph-capturable!) ----
// Deduplicates active experts into groups of size CNT in {1..8} so every shared expert's
// NVFP4/Q8_0 weights are loaded & decoded ONCE and reused across all matching tokens in pure
// scalar registers (0 bytes stack frame -> maximum SM 12.0 Blackwell occupancy!).
struct __align__(16) MoeGroupMeta {
    int32_t n_groups;
    int32_t _pad[3];
    int32_t grp_exp[320];
    int32_t grp_cnt[320];
    int32_t grp_pairs[320][8];
};

// Fused Prep Kernel for Grouped NVFP4 MoE (rows in 2..=64, total_pairs <= 512):
// Replaces 3 sequential grid launches (cudaMemsetAsync(out_f32, 0) + moe_group_experts + pack_nvfp4_h2)
// with ONE launch! Block `rows` groups experts; blocks `0..rows-1` pack x_f32->x_h2 AND zero out_f32 in parallel!
__global__ void __launch_bounds__(256) moe_prep_nvfp4_grouped_kernel(
    const float* __restrict__ x_f32,
    __half2* __restrict__ x_h2,
    float* __restrict__ out_f32,
    const int32_t* __restrict__ expert_ids,
    int32_t rows,
    int32_t dim,
    int32_t total_pairs,
    int32_t max_cnt,
    MoeGroupMeta* __restrict__ meta
) {
    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    if (bx == rows) {
        __shared__ int32_t s_ids[512];
        __shared__ int32_t s_ng;
        if (tid == 0) s_ng = 0;
        for (int p = tid; p < total_pairs; p += 256) {
            s_ids[p] = expert_ids[p];
        }
        __syncthreads();
        if (tid < 256) {
            int32_t cur_p[8];
            int cur_c = 0;
            for (int p = 0; p < total_pairs; ++p) {
                if (s_ids[p] == tid) {
                    cur_p[cur_c++] = p;
                    if (cur_c == max_cnt) {
                        const int g = atomicAdd(&s_ng, 1);
                        if (g < 320) {
                            meta->grp_exp[g] = tid;
                            meta->grp_cnt[g] = max_cnt;
                            for (int u = 0; u < max_cnt; ++u) meta->grp_pairs[g][u] = cur_p[u];
                        }
                        cur_c = 0;
                    }
                }
            }
            if (cur_c > 0) {
                const int g = atomicAdd(&s_ng, 1);
                if (g < 320) {
                    meta->grp_exp[g] = tid;
                    meta->grp_cnt[g] = cur_c;
                    for (int u = 0; u < cur_c; ++u) meta->grp_pairs[g][u] = cur_p[u];
                }
            }
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        if (tid == 0) meta->n_groups = s_ng < 320 ? s_ng : 320;
        return;
    }

    // Blocks 0..rows-1: pack x_f32 -> interleaved __half2 AND zero out_f32 in parallel!
    const int n_blocks = dim >> 6;
    const int total_h2 = n_blocks * 32;
    const float* sr = x_f32 + (size_t)bx * dim;
    __half2* dr = x_h2 + (size_t)bx * total_h2;
    for (int idx = tid; idx < total_h2; idx += 256) {
        const int b = idx >> 5;
        const int s = (idx >> 3) & 3;
        const int u = idx & 7;
        const int base = (b << 6) + (s << 4) + u;
        dr[idx] = floats2half2_clamped(sr[base], sr[base + 8]);
    }
    barbatos_pdl_launch_dependents();
    float4* o4 = reinterpret_cast<float4*>(out_f32 + (size_t)bx * dim);
    const int n4 = dim >> 2;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) {
        o4[i] = z4;
    }
}

// Fused Prep Kernel for Grouped Q8_0 Coda MoE (rows in 2..=64, total_pairs <= 512):
// Replaces 3 sequential grid launches (cudaMemsetAsync(out_f32, 0) + quantize_q8_1_f32 + moe_group_experts)
// with ONE launch! Block `rows` groups experts; blocks `0..rows-1` quantize x_f32->x_q8_1 AND zero out_f32!
__global__ void __launch_bounds__(256) moe_prep_q8_grouped_kernel(
    const float* __restrict__ x_f32,
    SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out_f32,
    const int32_t* __restrict__ expert_ids,
    int32_t rows,
    int32_t dim,
    int32_t total_pairs,
    MoeGroupMeta* __restrict__ meta
) {
    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    if (bx == rows) {
        __shared__ int32_t s_ids[512];
        __shared__ int32_t s_ng;
        if (tid == 0) s_ng = 0;
        for (int p = tid; p < total_pairs; p += 256) {
            s_ids[p] = expert_ids[p];
        }
        __syncthreads();
        if (tid < 256) {
            int32_t cur_p[8];
            int cur_c = 0;
            for (int p = 0; p < total_pairs; ++p) {
                if (s_ids[p] == tid) {
                    cur_p[cur_c++] = p;
                    if (cur_c == 8) {
                        const int g = atomicAdd(&s_ng, 1);
                        if (g < 320) {
                            meta->grp_exp[g] = tid;
                            meta->grp_cnt[g] = 8;
#pragma unroll
                            for (int u = 0; u < 8; ++u) meta->grp_pairs[g][u] = cur_p[u];
                        }
                        cur_c = 0;
                    }
                }
            }
            if (cur_c > 0) {
                const int g = atomicAdd(&s_ng, 1);
                if (g < 320) {
                    meta->grp_exp[g] = tid;
                    meta->grp_cnt[g] = cur_c;
                    for (int u = 0; u < cur_c; ++u) meta->grp_pairs[g][u] = cur_p[u];
                }
            }
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        if (tid == 0) meta->n_groups = s_ng < 320 ? s_ng : 320;
        return;
    }

    // Blocks 0..rows-1: quantize x_f32 -> Q8_1 AND zero out_f32 in parallel!
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = dim >> 5;
    const float* x_row = x_f32 + (size_t)bx * dim;
    SmemQ8_1* dst = x_q8_1 + (size_t)bx * n_blocks;
    for (int b = warp; b < n_blocks; b += 8) {
        const float v = x_row[(b << 5) + lane];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            dst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) dst[b].d = d;
    }
    barbatos_pdl_launch_dependents();
    float4* o4 = reinterpret_cast<float4*>(out_f32 + (size_t)bx * dim);
    const int n4 = dim >> 2;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < n4; i += 256) {
        o4[i] = z4;
    }
}

__device__ __forceinline__ __half2 h2_from_u32(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

template <int CNT>
__device__ __forceinline__ void nvfp4_dot_row_grouped(
    const uint8_t* __restrict__ w_row,
    const __half2* __restrict__ x_h2,
    const int32_t* s_rows,
    int32_t n_blocks,
    int32_t row_h2_stride,
    int lane,
    float (&acc)[CNT]
) {
    const int blk_off = lane >> 2;
    const int s = lane & 3;
#pragma unroll
    for (int i = 0; i < CNT; ++i) acc[i] = 0.0f;

    const __half2* x_coh = nullptr;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        float d = 0.0f;
        __half2 f0, f1, f2, f3, f4, f5, f6, f7;
        if (b < n_blocks) {
            const uint8_t* blk = w_row + (size_t)b * 36;
            d = ue4m3_to_f32(blk[s]);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + s * 8);
            const uint32_t w0 = qp[0], w1 = qp[1];
            f0 = fp4x2_to_half2((uint8_t)(w0      ));
            f1 = fp4x2_to_half2((uint8_t)(w0 >>  8));
            f2 = fp4x2_to_half2((uint8_t)(w0 >> 16));
            f3 = fp4x2_to_half2((uint8_t)(w0 >> 24));
            f4 = fp4x2_to_half2((uint8_t)(w1      ));
            f5 = fp4x2_to_half2((uint8_t)(w1 >>  8));
            f6 = fp4x2_to_half2((uint8_t)(w1 >> 16));
            f7 = fp4x2_to_half2((uint8_t)(w1 >> 24));
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
            x_coh = barbatos_pdl_coherent(x_h2);
        }
        if (b < n_blocks) {
            const int x_off = b * 32 + s * 8;
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_coh + (size_t)s_rows[i] * row_h2_stride + x_off);
                const uint4 h03 = x4[0];
                const uint4 h47 = x4[1];
                float sub = 0.0f;
                sub = h2_dot_f32(f0, h2_from_u32(h03.x), sub);
                sub = h2_dot_f32(f1, h2_from_u32(h03.y), sub);
                sub = h2_dot_f32(f2, h2_from_u32(h03.z), sub);
                sub = h2_dot_f32(f3, h2_from_u32(h03.w), sub);
                sub = h2_dot_f32(f4, h2_from_u32(h47.x), sub);
                sub = h2_dot_f32(f5, h2_from_u32(h47.y), sub);
                sub = h2_dot_f32(f6, h2_from_u32(h47.z), sub);
                sub = h2_dot_f32(f7, h2_from_u32(h47.w), sub);
                acc[i] = fmaf(d, sub, acc[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < CNT; ++i) acc[i] = warp_sum(acc[i]);
}

template <int CNT>
__device__ __forceinline__ void nvfp4_gu_epilogue_h2(
    const uint8_t* __restrict__ gate_row,
    const uint8_t* __restrict__ up_row,
    const __half2* __restrict__ x_h2,
    const int32_t* s_rows,
    const int32_t* s_pairs,
    float s_lo[4][8],
    int32_t n_blocks,
    int32_t row_h2_stride,
    int32_t n_ff_h2,
    int32_t h2_idx,
    int w4,
    int is_hi,
    float tg,
    float tu,
    float gate_softcap,
    float up_softcap,
    int lane,
    __half2* __restrict__ h_h2_out
) {
    float ag[CNT], au[CNT];
    if constexpr (CNT == 1) {
        const int blk_off = lane >> 2;
        const int s = lane & 3;
        const __half2* xr = barbatos_pdl_coherent(x_h2 + (size_t)s_rows[0] * row_h2_stride);
        float acc_g = 0.0f, acc_u = 0.0f;
        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            const int b = b0 + blk_off;
            if (b < n_blocks) {
                const uint4* x4 = reinterpret_cast<const uint4*>(xr + b * 32 + s * 8);
                const uint4 h03 = x4[0];
                const uint4 h47 = x4[1];
                const __half2 x0 = h2_from_u32(h03.x), x1 = h2_from_u32(h03.y);
                const __half2 x2 = h2_from_u32(h03.z), x3 = h2_from_u32(h03.w);
                const __half2 x4v = h2_from_u32(h47.x), x5 = h2_from_u32(h47.y);
                const __half2 x6 = h2_from_u32(h47.z), x7 = h2_from_u32(h47.w);

                const uint8_t* gblk = gate_row + (size_t)b * 36;
                const float dg = ue4m3_to_f32(gblk[s]);
                const uint32_t* gqp = reinterpret_cast<const uint32_t*>(gblk + 4 + s * 8);
                const uint32_t gw0 = gqp[0], gw1 = gqp[1];
                float sg = 0.0f;
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0      )), x0, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >>  8)), x1, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >> 16)), x2, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >> 24)), x3, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1      )), x4v, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >>  8)), x5, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >> 16)), x6, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >> 24)), x7, sg);
                acc_g = fmaf(dg, sg, acc_g);

                const uint8_t* ublk = up_row + (size_t)b * 36;
                const float du = ue4m3_to_f32(ublk[s]);
                const uint32_t* uqp = reinterpret_cast<const uint32_t*>(ublk + 4 + s * 8);
                const uint32_t uw0 = uqp[0], uw1 = uqp[1];
                float su = 0.0f;
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0      )), x0, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >>  8)), x1, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >> 16)), x2, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >> 24)), x3, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1      )), x4v, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >>  8)), x5, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >> 16)), x6, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >> 24)), x7, su);
                acc_u = fmaf(du, su, acc_u);
            }
        }
        ag[0] = warp_sum(acc_g);
        au[0] = warp_sum(acc_u);
    } else {
        nvfp4_dot_row_grouped<CNT>(gate_row, x_h2, s_rows, n_blocks, row_h2_stride, lane, ag);
        nvfp4_dot_row_grouped<CNT>(up_row, x_h2, s_rows, n_blocks, row_h2_stride, lane, au);
    }

    float val[CNT];
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const float g_val = ag[i] * tg;
            const float u_val = au[i] * tu;
            const float g_act = (gate_softcap > 0.0f)
                ? (gate_softcap * fast_tanh(g_val / gate_softcap) * sigmoidf_(g_val))
                : (g_val * sigmoidf_(g_val));
            const float u_act = (up_softcap > 0.0f)
                ? (up_softcap * fast_tanh(u_val / up_softcap))
                : u_val;
            val[i] = g_act * u_act;
            if (!is_hi) s_lo[w4][i] = val[i];
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (is_hi && lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            h_h2_out[(size_t)s_pairs[i] * n_ff_h2 + h2_idx] = floats2half2_clamped(s_lo[w4][i], val[i]);
        }
    }
}

// Grouped Weight-Reuse NVFP4 Stage 1 with FUSED __half2 output packing (eliminates scratch_gu + pack_nvfp4_h2_kernel!)
// 8 warps/CTA = 4 paired (j_lo, j_lo + 8) channels -> writes h_h2 directly from registers!
__global__ void __launch_bounds__(256) moe_gate_up_swiglu_nvfp4_grouped_kernel(
    const __half2* __restrict__ x_h2,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    __half2* __restrict__ h_h2_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int g = blockIdx.y;
    barbatos_pdl_wait();
    if (g >= meta->n_groups) return;

    __shared__ int32_t s_pairs[8];
    __shared__ int32_t s_rows[8];
    __shared__ float s_lo[4][8];
    const int cnt = meta->grp_cnt[g];
    if (threadIdx.x < cnt) {
        const int p = meta->grp_pairs[g][threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_rows[threadIdx.x] = p / k;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int w4 = warp & 3;
    const int is_hi = warp >> 2;
    const int tile16 = blockIdx.x >> 1;
    const int half8 = blockIdx.x & 1;
    const int j = tile16 * 16 + half8 * 4 + w4 + is_hi * 8;
    const int h2_idx = blockIdx.x * 4 + w4;
    const int n_ff_h2 = n_ff >> 1;

    const int exp_id = meta->grp_exp[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_embd >> 6;
    const int row_h2_stride = n_embd >> 1;
    const size_t row_bytes = (size_t)n_blocks * 36;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const size_t d_row_bytes = (size_t)(n_ff >> 6) * 36;
    const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const uint8_t* gate_row = blob + (size_t)j * row_bytes;
    const uint8_t* up_row = blob + gu_bytes + (size_t)j * row_bytes;

    switch (cnt) {
        case 1: nvfp4_gu_epilogue_h2<1>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 2: nvfp4_gu_epilogue_h2<2>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 3: nvfp4_gu_epilogue_h2<3>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 4: nvfp4_gu_epilogue_h2<4>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 5: nvfp4_gu_epilogue_h2<5>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 6: nvfp4_gu_epilogue_h2<6>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 7: nvfp4_gu_epilogue_h2<7>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        default: nvfp4_gu_epilogue_h2<8>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
    }
}

template <int CNT>
__device__ __forceinline__ void nvfp4_down_epilogue(
    const uint8_t* __restrict__ d_row,
    const __half2* __restrict__ h_h2,
    const int32_t* s_pairs,
    const float* __restrict__ expert_weights,
    int32_t n_blocks,
    int32_t row_h2_stride,
    int32_t n_embd,
    int32_t k,
    int32_t c,
    float td,
    int lane,
    float* __restrict__ out_f32
) {
    float acc[CNT];
    nvfp4_dot_row_grouped<CNT>(d_row, h_h2, s_pairs, n_blocks, row_h2_stride, lane, acc);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const int p = s_pairs[i];
            const int row = p / k;
            atomicAdd(&out_f32[(size_t)row * n_embd + c], expert_weights[p] * (acc[i] * td));
        }
    }
}

// Grouped Weight-Reuse NVFP4 Stage 2: ZERO stack frame, <= 44 regs!
__global__ void __launch_bounds__(128) moe_down_sum_nvfp4_grouped_kernel(
    const __half2* __restrict__ h_h2,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int g = blockIdx.y;
    if (g >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ int32_t s_pairs[8];
    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[g]);
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = barbatos_pdl_load_settled_i32(&meta->grp_pairs[g][threadIdx.x]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    if (c >= n_embd) return;

    const int exp_id = barbatos_pdl_load_settled_i32(&meta->grp_exp[g]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_ff >> 6;
    const int row_h2_stride = n_ff >> 1;
    const size_t gu_row_bytes = (size_t)(n_embd >> 6) * 36;
    const size_t d_row_bytes = (size_t)n_blocks * 36;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const uint8_t* d_row = blob + down_off + (size_t)c * d_row_bytes;

    switch (cnt) {
        case 1: nvfp4_down_epilogue<1>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 2: nvfp4_down_epilogue<2>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 3: nvfp4_down_epilogue<3>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 4: nvfp4_down_epilogue<4>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 5: nvfp4_down_epilogue<5>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 6: nvfp4_down_epilogue<6>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 7: nvfp4_down_epilogue<7>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        default: nvfp4_down_epilogue<8>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
    }
}

// Low-register MAX_CNT=4 single-pass fused Gate+Up NVFP4 grouped verify kernels (rows <= 16):
// Reads x_h2 ONCE across both Gate & Up, decodes w_gate & w_up ONCE across CNT rows, drops regs 78/72 -> ~46!
template <int CNT>
__device__ __forceinline__ void nvfp4_gu_epilogue_h2_fused(
    const uint8_t* __restrict__ gate_row,
    const uint8_t* __restrict__ up_row,
    const __half2* __restrict__ x_h2,
    const int32_t* s_rows,
    const int32_t* s_pairs,
    float s_lo[4][4],
    int32_t n_blocks,
    int32_t row_h2_stride,
    int32_t n_ff_h2,
    int32_t h2_idx,
    int w4,
    int is_hi,
    float tg,
    float tu,
    float gate_softcap,
    float up_softcap,
    int lane,
    __half2* __restrict__ h_h2_out
) {
    const int blk_off = lane >> 2;
    const int s = lane & 3;
    float ag[CNT], au[CNT];
#pragma unroll
    for (int i = 0; i < CNT; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        if (b < n_blocks) {
            const uint8_t* gblk = gate_row + (size_t)b * 36;
            const float dg = ue4m3_to_f32(gblk[s]);
            const uint32_t* gqp = reinterpret_cast<const uint32_t*>(gblk + 4 + s * 8);
            const uint32_t gw0 = gqp[0], gw1 = gqp[1];

            const uint8_t* ublk = up_row + (size_t)b * 36;
            const float du = ue4m3_to_f32(ublk[s]);
            const uint32_t* uqp = reinterpret_cast<const uint32_t*>(ublk + 4 + s * 8);
            const uint32_t uw0 = uqp[0], uw1 = uqp[1];

            const int x_off = b * 32 + s * 8;
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_h2 + (size_t)s_rows[i] * row_h2_stride + x_off);
                const uint4 h03 = x4[0];
                const uint4 h47 = x4[1];
                const __half2 x0 = h2_from_u32(h03.x), x1 = h2_from_u32(h03.y);
                const __half2 x2 = h2_from_u32(h03.z), x3 = h2_from_u32(h03.w);
                const __half2 x4v = h2_from_u32(h47.x), x5 = h2_from_u32(h47.y);
                const __half2 x6 = h2_from_u32(h47.z), x7 = h2_from_u32(h47.w);

                float sg = 0.0f;
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0      )), x0, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >>  8)), x1, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >> 16)), x2, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw0 >> 24)), x3, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1      )), x4v, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >>  8)), x5, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >> 16)), x6, sg);
                sg = h2_dot_f32(fp4x2_to_half2((uint8_t)(gw1 >> 24)), x7, sg);
                ag[i] = fmaf(dg, sg, ag[i]);

                float su = 0.0f;
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0      )), x0, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >>  8)), x1, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >> 16)), x2, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw0 >> 24)), x3, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1      )), x4v, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >>  8)), x5, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >> 16)), x6, su);
                su = h2_dot_f32(fp4x2_to_half2((uint8_t)(uw1 >> 24)), x7, su);
                au[i] = fmaf(du, su, au[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < CNT; ++i) {
        ag[i] = warp_sum(ag[i]);
        au[i] = warp_sum(au[i]);
    }
    float val[CNT];
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const float g_val = ag[i] * tg;
            const float u_val = au[i] * tu;
            const float g_act = (gate_softcap > 0.0f)
                ? (gate_softcap * fast_tanh(g_val / gate_softcap) * sigmoidf_(g_val))
                : (g_val * sigmoidf_(g_val));
            const float u_act = (up_softcap > 0.0f)
                ? (up_softcap * fast_tanh(u_val / up_softcap))
                : u_val;
            val[i] = g_act * u_act;
            if (!is_hi) s_lo[w4][i] = val[i];
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (is_hi && lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            h_h2_out[(size_t)s_pairs[i] * n_ff_h2 + h2_idx] = floats2half2_clamped(s_lo[w4][i], val[i]);
        }
    }
}

__global__ void __launch_bounds__(256) moe_gate_up_swiglu_nvfp4_grouped_c4_kernel(
    const __half2* __restrict__ x_h2,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    __half2* __restrict__ h_h2_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int g = blockIdx.y;
    barbatos_pdl_wait();
    if (g >= meta->n_groups) return;

    __shared__ int32_t s_pairs[4];
    __shared__ int32_t s_rows[4];
    __shared__ float s_lo[4][4];
    const int cnt = meta->grp_cnt[g];
    if (threadIdx.x < cnt) {
        const int p = meta->grp_pairs[g][threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_rows[threadIdx.x] = p / k;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w4 = warp & 3;
    const int is_hi = warp >> 2;
    const int tile16 = blockIdx.x >> 1;
    const int half8 = blockIdx.x & 1;
    const int j = tile16 * 16 + half8 * 4 + w4 + is_hi * 8;
    const int h2_idx = blockIdx.x * 4 + w4;
    const int n_ff_h2 = n_ff >> 1;

    const int exp_id = meta->grp_exp[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_embd >> 6;
    const int row_h2_stride = n_embd >> 1;
    const size_t row_bytes = (size_t)n_blocks * 36;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const size_t d_row_bytes = (size_t)(n_ff >> 6) * 36;
    const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const uint8_t* gate_row = blob + (size_t)j * row_bytes;
    const uint8_t* up_row = blob + gu_bytes + (size_t)j * row_bytes;

    switch (cnt) {
        case 1: nvfp4_gu_epilogue_h2_fused<1>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 2: nvfp4_gu_epilogue_h2_fused<2>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        case 3: nvfp4_gu_epilogue_h2_fused<3>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
        default: nvfp4_gu_epilogue_h2_fused<4>(gate_row, up_row, x_h2, s_rows, s_pairs, s_lo, n_blocks, row_h2_stride, n_ff_h2, h2_idx, w4, is_hi, tail[0], tail[1], gate_softcap, up_softcap, lane, h_h2_out); break;
    }
}

__global__ void __launch_bounds__(128) moe_down_sum_nvfp4_grouped_c4_kernel(
    const __half2* __restrict__ h_h2,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int g = blockIdx.y;
    if (g >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ int32_t s_pairs[4];
    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[g]);
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = barbatos_pdl_load_settled_i32(&meta->grp_pairs[g][threadIdx.x]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    if (c >= n_embd) return;

    const int exp_id = barbatos_pdl_load_settled_i32(&meta->grp_exp[g]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_ff >> 6;
    const int row_h2_stride = n_ff >> 1;
    const size_t gu_row_bytes = (size_t)(n_embd >> 6) * 36;
    const size_t d_row_bytes = (size_t)n_blocks * 36;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const uint8_t* d_row = blob + down_off + (size_t)c * d_row_bytes;

    switch (cnt) {
        case 1: nvfp4_down_epilogue<1>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 2: nvfp4_down_epilogue<2>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        case 3: nvfp4_down_epilogue<3>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
        default: nvfp4_down_epilogue<4>(d_row, h_h2, s_pairs, expert_weights, n_blocks, row_h2_stride, n_embd, k, c, tail[2], lane, out_f32); break;
    }
}

// High-ILP 4-channel-per-warp NVFP4 Stage-2 Down kernel for n_ff == 512 (n_blocks == 8, exact Qwen4 shape!):
// Loads h_h2[CNT] ONCE into registers across 4 consecutive output channels (4x fewer h_h2 reads, 4x fewer CTAs),
// and emits paired float2 vector atomics (red.relaxed.gpu.global.add.v2.f32 -> 2x fewer global atomics!).
template <int CNT>
__device__ __forceinline__ void nvfp4_down_fast512_epilogue(
    const uint8_t* __restrict__ d_row0,
    const __half2* __restrict__ h_h2,
    const int32_t* s_pairs,
    const float* __restrict__ expert_weights,
    int32_t n_embd,
    int32_t k,
    int32_t c_base,
    float td,
    int lane,
    float* __restrict__ out_f32
) {
    const int b = lane >> 2;  // 0..7 covers ALL 8 blocks of n_ff=512 in 1 pass!
    const int s = lane & 3;
    const int x_off = b * 32 + s * 8;
    constexpr size_t d_row_bytes = 8 * 36; // 288 B

    const __half2* h_coh = barbatos_pdl_coherent(h_h2);
    uint4 h03[CNT], h47[CNT];
#pragma unroll
    for (int i = 0; i < CNT; ++i) {
        const uint4* x4 = reinterpret_cast<const uint4*>(h_coh + (size_t)s_pairs[i] * 256 + x_off);
        h03[i] = x4[0];
        h47[i] = x4[1];
    }

    // Process 2 pairs of consecutive channels: (c_base+0, c_base+1) and (c_base+2, c_base+3)
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const uint8_t* blk0 = d_row0 + (size_t)(pair * 2 + 0) * d_row_bytes + (size_t)b * 36;
        const uint8_t* blk1 = d_row0 + (size_t)(pair * 2 + 1) * d_row_bytes + (size_t)b * 36;
        const float d0 = ue4m3_to_f32(__ldg(&blk0[s]));
        const float d1 = ue4m3_to_f32(__ldg(&blk1[s]));
        const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(blk0 + 4 + s * 8);
        const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(blk1 + 4 + s * 8);
        const uint32_t w00 = __ldg(&qp0[0]), w01 = __ldg(&qp0[1]);
        const uint32_t w10 = __ldg(&qp1[0]), w11 = __ldg(&qp1[1]);

        const __half2 f00 = fp4x2_to_half2((uint8_t)(w00      ));
        const __half2 f01 = fp4x2_to_half2((uint8_t)(w00 >>  8));
        const __half2 f02 = fp4x2_to_half2((uint8_t)(w00 >> 16));
        const __half2 f03 = fp4x2_to_half2((uint8_t)(w00 >> 24));
        const __half2 f04 = fp4x2_to_half2((uint8_t)(w01      ));
        const __half2 f05 = fp4x2_to_half2((uint8_t)(w01 >>  8));
        const __half2 f06 = fp4x2_to_half2((uint8_t)(w01 >> 16));
        const __half2 f07 = fp4x2_to_half2((uint8_t)(w01 >> 24));

        const __half2 f10 = fp4x2_to_half2((uint8_t)(w10      ));
        const __half2 f11 = fp4x2_to_half2((uint8_t)(w10 >>  8));
        const __half2 f12 = fp4x2_to_half2((uint8_t)(w10 >> 16));
        const __half2 f13 = fp4x2_to_half2((uint8_t)(w10 >> 24));
        const __half2 f14 = fp4x2_to_half2((uint8_t)(w11      ));
        const __half2 f15 = fp4x2_to_half2((uint8_t)(w11 >>  8));
        const __half2 f16 = fp4x2_to_half2((uint8_t)(w11 >> 16));
        const __half2 f17 = fp4x2_to_half2((uint8_t)(w11 >> 24));

        float a0[CNT], a1[CNT];
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const __half2 x0 = h2_from_u32(h03[i].x), x1 = h2_from_u32(h03[i].y);
            const __half2 x2 = h2_from_u32(h03[i].z), x3 = h2_from_u32(h03[i].w);
            const __half2 x4 = h2_from_u32(h47[i].x), x5 = h2_from_u32(h47[i].y);
            const __half2 x6 = h2_from_u32(h47[i].z), x7 = h2_from_u32(h47[i].w);

            float s0 = 0.0f;
            s0 = h2_dot_f32(f00, x0, s0); s0 = h2_dot_f32(f01, x1, s0);
            s0 = h2_dot_f32(f02, x2, s0); s0 = h2_dot_f32(f03, x3, s0);
            s0 = h2_dot_f32(f04, x4, s0); s0 = h2_dot_f32(f05, x5, s0);
            s0 = h2_dot_f32(f06, x6, s0); s0 = h2_dot_f32(f07, x7, s0);
            a0[i] = warp_sum(d0 * s0);

            float s1 = 0.0f;
            s1 = h2_dot_f32(f10, x0, s1); s1 = h2_dot_f32(f11, x1, s1);
            s1 = h2_dot_f32(f12, x2, s1); s1 = h2_dot_f32(f13, x3, s1);
            s1 = h2_dot_f32(f14, x4, s1); s1 = h2_dot_f32(f15, x5, s1);
            s1 = h2_dot_f32(f16, x6, s1); s1 = h2_dot_f32(f17, x7, s1);
            a1[i] = warp_sum(d1 * s1);
        }
        if (pair == 1) barbatos_pdl_launch_dependents();
        if (lane == 0) {
            const int c0 = c_base + pair * 2;
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const int p = s_pairs[i];
                const int row = p / k;
                const float wt = expert_weights[p] * td;
                atomic_add_f32x2(&out_f32[(size_t)row * n_embd + c0], wt * a0[i], wt * a1[i]);
            }
        }
    }
}

__global__ void __launch_bounds__(128) moe_down_sum_nvfp4_grouped_c4_fast512_kernel(
    const __half2* __restrict__ h_h2,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t k
) {
    const int g = blockIdx.y;
    barbatos_pdl_wait();
    if (g >= meta->n_groups) return;

    __shared__ int32_t s_pairs[4];
    const int cnt = meta->grp_cnt[g];
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = meta->grp_pairs[g][threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_base = blockIdx.x * 16 + warp * 4;
    if (c_base >= n_embd) return;

    const int exp_id = meta->grp_exp[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t gu_row_bytes = (size_t)(n_embd >> 6) * 36;
    constexpr size_t d_row_bytes = 8 * 36;
    const size_t down_off = 2 * (size_t)512 * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const uint8_t* d_row0 = blob + down_off + (size_t)c_base * d_row_bytes;

    switch (cnt) {
        case 1: nvfp4_down_fast512_epilogue<1>(d_row0, h_h2, s_pairs, expert_weights, n_embd, k, c_base, tail[2], lane, out_f32); break;
        case 2: nvfp4_down_fast512_epilogue<2>(d_row0, h_h2, s_pairs, expert_weights, n_embd, k, c_base, tail[2], lane, out_f32); break;
        case 3: nvfp4_down_fast512_epilogue<3>(d_row0, h_h2, s_pairs, expert_weights, n_embd, k, c_base, tail[2], lane, out_f32); break;
        default: nvfp4_down_fast512_epilogue<4>(d_row0, h_h2, s_pairs, expert_weights, n_embd, k, c_base, tail[2], lane, out_f32); break;
    }
}

template <int CNT>
__device__ __forceinline__ void q8_dot_row_grouped(
    const uint8_t* __restrict__ w_row,
    const SmemQ8_1* __restrict__ x_q8_1,
    const int32_t* s_idx,
    int32_t n_blocks,
    int lane,
    float (&acc)[CNT]
) {
    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
#pragma unroll
    for (int i = 0; i < CNT; ++i) acc[i] = 0.0f;
    const SmemQ8_1* xq_coh = nullptr;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        float df = 0.0f;
        int32_t w4 = 0;
        if (b < n_blocks) {
            const uint8_t* blk = w_row + (size_t)b * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            df = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
        }
        if (b0 == 0) {
            barbatos_pdl_wait();
            xq_coh = barbatos_pdl_coherent(x_q8_1);
        }
        if (b < n_blocks) {
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const SmemQ8_1* xq = xq_coh + (size_t)s_idx[i] * n_blocks;
                const int32_t x4 = xq[b].qs[sub_w];
                const float dx = xq[b].d;
                acc[i] = fmaf(df * dx, (float)__dp4a(w4, x4, 0), acc[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < CNT; ++i) acc[i] = warp_sum(acc[i]);
}

template <int CNT>
__device__ __forceinline__ void q8_gu_epilogue(
    const uint8_t* __restrict__ gr,
    const uint8_t* __restrict__ ur,
    const SmemQ8_1* __restrict__ x_q8_1,
    const int32_t* s_rows,
    const int32_t* s_pairs,
    int32_t n_blocks,
    int32_t n_ff,
    int32_t j,
    float gate_softcap,
    float up_softcap,
    int lane,
    float* __restrict__ h_out
) {
    float ag[CNT], au[CNT];
    q8_dot_row_grouped<CNT>(gr, x_q8_1, s_rows, n_blocks, lane, ag);
    q8_dot_row_grouped<CNT>(ur, x_q8_1, s_rows, n_blocks, lane, au);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const float g_val = ag[i], u_val = au[i];
            const float g_act = (gate_softcap > 0.0f)
                ? (gate_softcap * fast_tanh(g_val / gate_softcap) * sigmoidf_(g_val))
                : (g_val * sigmoidf_(g_val));
            const float u_act = (up_softcap > 0.0f)
                ? (up_softcap * fast_tanh(u_val / up_softcap))
                : u_val;
            h_out[(size_t)s_pairs[i] * n_ff + j] = g_act * u_act;
        }
    }
}

// Grouped Weight-Reuse Q8_0 Stage 1 (L20..23 coda experts): ZERO stack frame!
__global__ void __launch_bounds__(128) moe_gate_up_swiglu_q8_grouped_kernel(
    const SmemQ8_1* __restrict__ x_q8_1,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ h_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int g = blockIdx.y;
    barbatos_pdl_wait();
    if (g >= meta->n_groups) return;

    __shared__ int32_t s_pairs[8];
    __shared__ int32_t s_rows[8];
    const int cnt = meta->grp_cnt[g];
    if (threadIdx.x < cnt) {
        const int p = meta->grp_pairs[g][threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_rows[threadIdx.x] = p / k;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= n_ff) return;

    const int exp_id = meta->grp_exp[g];
    const int n_blocks = n_embd >> 5;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t row_bytes = (size_t)n_blocks * 34;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const uint8_t* gr = blob + (size_t)j * row_bytes;
    const uint8_t* ur = blob + gu_bytes + (size_t)j * row_bytes;

    switch (cnt) {
        case 1: q8_gu_epilogue<1>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 2: q8_gu_epilogue<2>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 3: q8_gu_epilogue<3>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 4: q8_gu_epilogue<4>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 5: q8_gu_epilogue<5>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 6: q8_gu_epilogue<6>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        case 7: q8_gu_epilogue<7>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
        default: q8_gu_epilogue<8>(gr, ur, x_q8_1, s_rows, s_pairs, n_blocks, n_ff, j, gate_softcap, up_softcap, lane, h_out); break;
    }
}

template <int CNT>
__device__ __forceinline__ void q8_down_epilogue(
    const uint8_t* __restrict__ dr,
    const SmemQ8_1* __restrict__ h_q8_1,
    const int32_t* s_pairs,
    const float* __restrict__ expert_weights,
    int32_t n_blocks,
    int32_t n_embd,
    int32_t k,
    int32_t c,
    int lane,
    float* __restrict__ out_f32
) {
    float acc[CNT];
    q8_dot_row_grouped<CNT>(dr, h_q8_1, s_pairs, n_blocks, lane, acc);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const int p = s_pairs[i];
            const int row = p / k;
            atomicAdd(&out_f32[(size_t)row * n_embd + c], expert_weights[p] * acc[i]);
        }
    }
}

// Grouped Weight-Reuse Q8_0 Stage 2 (L20..23 coda experts): ZERO stack frame!
__global__ void __launch_bounds__(128) moe_down_sum_q8_grouped_kernel(
    const SmemQ8_1* __restrict__ h_q8_1,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int g = blockIdx.y;
    if (g >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ int32_t s_pairs[8];
    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[g]);
    if (threadIdx.x < cnt) s_pairs[threadIdx.x] = barbatos_pdl_load_settled_i32(&meta->grp_pairs[g][threadIdx.x]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    if (c >= n_embd) return;

    const int exp_id = barbatos_pdl_load_settled_i32(&meta->grp_exp[g]);
    const int n_blocks = n_ff >> 5;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t gu_row_bytes = (size_t)(n_embd >> 5) * 34;
    const size_t d_row_bytes = (size_t)n_blocks * 34;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const uint8_t* dr = blob + down_off + (size_t)c * d_row_bytes;

    switch (cnt) {
        case 1: q8_down_epilogue<1>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 2: q8_down_epilogue<2>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 3: q8_down_epilogue<3>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 4: q8_down_epilogue<4>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 5: q8_down_epilogue<5>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 6: q8_down_epilogue<6>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        case 7: q8_down_epilogue<7>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
        default: q8_down_epilogue<8>(dr, h_q8_1, s_pairs, expert_weights, n_blocks, n_embd, k, c, lane, out_f32); break;
    }
}

// ---- Large-Batch SM 12.0 Tensor Core Tile-Parallel MoE (rows in 33..=3584, M_TILE=128 parallel tiles!) ----
// Emits 128-token tiles per active expert so every weight load + NVFP4/Q8 decode is reused across up to
// 128 tokens (8x m16n8k16 / 8x m16n8k32 MMAs per decode!) while hot experts split across parallel CTAs!
struct __align__(16) MoeExpertBuckets {
    int32_t n_tiles;
    int32_t _pad[3];
    int32_t tile_exp[1024];
    int32_t tile_off[1024];
    int32_t tile_cnt[1024];
    int32_t sorted_pairs[28672];
};

__global__ void __launch_bounds__(256) moe_bucket_experts_kernel(
    const int32_t* __restrict__ expert_ids,
    int32_t total_pairs,
    int32_t m_tile,
    MoeExpertBuckets* __restrict__ bkt
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wcnt[8];
    __shared__ int32_t s_wtile[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    barbatos_pdl_wait();
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 8-warp parallel exclusive prefix scan over 256 experts (for both pair offsets and tile offsets)
    const int c_e = s_cnt[tid];
    const int nt_e = (c_e > 0) ? ((c_e + m_tile - 1) / m_tile) : 0;
    int c_inc = c_e;
    int t_inc = nt_e;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int cv = __shfl_up_sync(0xffffffffu, c_inc, off);
        const int tv = __shfl_up_sync(0xffffffffu, t_inc, off);
        if (lane >= off) {
            c_inc += cv;
            t_inc += tv;
        }
    }
    if (lane == 31) {
        s_wcnt[warp] = c_inc;
        s_wtile[warp] = t_inc;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? s_wcnt[lane] : 0;
        int wt = (lane < 8) ? s_wtile[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int wcv = __shfl_up_sync(0xffffffffu, wc, off);
            const int wtv = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off && lane < 8) {
                wc += wcv;
                wt += wtv;
            }
        }
        if (lane < 8) {
            const int orig_c = s_wcnt[lane];
            const int orig_t = s_wtile[lane];
            s_wcnt[lane] = wc - orig_c;
            s_wtile[lane] = wt - orig_t;
            if (lane == 7) {
                bkt->n_tiles = (wt < 1024) ? wt : 1024;
            }
        }
    }
    __syncthreads();

    const int pair_off0 = s_wcnt[warp] + (c_inc - c_e);
    const int tile_off0 = s_wtile[warp] + (t_inc - nt_e);
    s_cur[tid] = pair_off0;

    if (c_e > 0 && tile_off0 < 1024) {
        int rem = c_e;
        int cur = pair_off0;
        int nt = tile_off0;
        while (rem > 0 && nt < 1024) {
            const int take = rem < m_tile ? rem : m_tile;
            bkt->tile_exp[nt] = tid;
            bkt->tile_off[nt] = cur;
            bkt->tile_cnt[nt] = take;
            cur += take;
            rem -= take;
            ++nt;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        const int e = expert_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            bkt->sorted_pairs[dst] = i;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__global__ void __launch_bounds__(256) cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int64_t total_elems
) {
    barbatos_pdl_wait();
    const int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 < total_elems) {
        const float2 v = *reinterpret_cast<const float2*>(src + idx);
        *reinterpret_cast<__half2*>(dst + idx) = floats2half2_clamped(v.x, v.y);
    } else if (idx < total_elems) {
        dst[idx] = __float2half_rn(clamp_f16(src[idx]));
    }
    barbatos_pdl_launch_dependents();
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

__device__ __forceinline__ uint32_t u32_from_h2(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float swiglu_softcap_f32(
    float g_val, float u_val, float gate_softcap, float up_softcap
) {
    const float g_act = (gate_softcap > 0.0f)
        ? (gate_softcap * fast_tanh(g_val / gate_softcap) * sigmoidf_(g_val))
        : (g_val * sigmoidf_(g_val));
    const float u_act = (up_softcap > 0.0f)
        ? (up_softcap * fast_tanh(u_val / up_softcap))
        : u_val;
    return g_act * u_act;
}

__device__ __forceinline__ void ldmatrix_x4_f16(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __half* smem_ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// Helper: decode NVFP4 sub-block s (from coalesced uint2 q_s loaded across t4=0..3) into m16n8k16 B-fragment (b0, b1).
__device__ __forceinline__ void nvfp4_decode_subblk_b(
    __half2 d_h2,
    uint2 q_s,
    int s,
    int group,
    int t4,
    uint32_t& b0,
    uint32_t& b1
) {
    const uint32_t q_lo = __shfl_sync(0xffffffffu, q_s.x, group * 4 + s);
    const uint32_t q_hi = __shfl_sync(0xffffffffu, q_s.y, group * 4 + s);
    const uint32_t pair16 = (t4 < 2) ? (q_lo >> (t4 * 16)) : (q_hi >> ((t4 - 2) * 16));
    const __half2 he = fp4x2_to_half2((uint8_t)(pair16 & 0xFFu));
    const __half2 ho = fp4x2_to_half2((uint8_t)((pair16 >> 8) & 0xFFu));
    b0 = u32_from_h2(__hmul2(__lows2half2(he, ho), d_h2));
    b1 = u32_from_h2(__hmul2(__highs2half2(he, ho), d_h2));
}

// SM 12.0 Tensor Core NVFP4 Stage 1: 8 warps = 64 ch/CTA, adaptive M_TILE in {32, 64, 128} + ldmatrix.x4!
template <int M_TILE>
__global__ void __launch_bounds__(256) moe_gate_up_swiglu_nvfp4_mma_kernel(
    const __half* __restrict__ x_f16,
    const MoeExpertBuckets* __restrict__ bkt,
    const uint64_t* __restrict__ expert_ptrs,
    __half* __restrict__ h_f16_out,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    constexpr int N_MT = M_TILE >> 4;
    constexpr int LD_PASSES = M_TILE >> 5;
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4;
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[M_TILE];
    __shared__ int32_t s_rows[M_TILE];
    __shared__ __align__(16) __half s_a[2][M_TILE][72];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int ld_m_off = lane & 15;
    const int ld_k_off = (lane >> 4) << 3;

    if (tid < M_TILE) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }
    __syncthreads();

    const int j_base = blockIdx.x * 64 + warp * 8;
    const int j_w = j_base + group;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_embd >> 6;
    const size_t row_bytes = (size_t)n_blocks * 36;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const size_t d_row_bytes = (size_t)(n_ff >> 6) * 36;
    const size_t tail_off = 2 * gu_bytes + (size_t)n_embd * d_row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const float tg = tail[0];
    const float tu = tail[1];
    const uint8_t* gate_row = blob + (size_t)j_w * row_bytes;
    const uint8_t* up_row = blob + gu_bytes + (size_t)j_w * row_bytes;

    const int load_m = tid >> 3;
    const int load_k8 = (tid & 7) << 3;

    float cg[N_MT][4], cu[N_MT][4];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        cg[mt][0] = cg[mt][1] = cg[mt][2] = cg[mt][3] = 0.0f;
        cu[mt][0] = cu[mt][1] = cu[mt][2] = cu[mt][3] = 0.0f;
    }

    // Prologue: prefetch K-block 0 into stage 0 + weights into cur registers
#pragma unroll
    for (int ld = 0; ld < LD_PASSES; ++ld) {
        const int m_idx = ld * 32 + load_m;
        if (m_idx < m_lim) {
            cp_async_ca_16(&s_a[0][m_idx][load_k8], x_f16 + (size_t)s_rows[m_idx] * n_embd + load_k8);
        }
    }
    cp_async_commit();
    uint32_t g_scales4 = __ldg(reinterpret_cast<const uint32_t*>(gate_row));
    const uint32_t* gq32_0 = reinterpret_cast<const uint32_t*>(gate_row + 4 + t4 * 8);
    uint2 g_qs = make_uint2(__ldg(&gq32_0[0]), __ldg(&gq32_0[1]));
    uint32_t u_scales4 = __ldg(reinterpret_cast<const uint32_t*>(up_row));
    const uint32_t* uq32_0 = reinterpret_cast<const uint32_t*>(up_row + 4 + t4 * 8);
    uint2 u_qs = make_uint2(__ldg(&uq32_0[0]), __ldg(&uq32_0[1]));
    cp_async_wait_0();
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        uint32_t ng_scales4 = 0, nu_scales4 = 0;
        uint2 ng_qs = make_uint2(0, 0), nu_qs = make_uint2(0, 0);
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
#pragma unroll
            for (int ld = 0; ld < LD_PASSES; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    cp_async_ca_16(&s_a[nxt][m_idx][load_k8], x_f16 + (size_t)s_rows[m_idx] * n_embd + bn * 64 + load_k8);
                }
            }
            cp_async_commit();
            const uint8_t* gblk = gate_row + (size_t)bn * 36;
            ng_scales4 = __ldg(reinterpret_cast<const uint32_t*>(gblk));
            const uint32_t* gq32 = reinterpret_cast<const uint32_t*>(gblk + 4 + t4 * 8);
            ng_qs = make_uint2(__ldg(&gq32[0]), __ldg(&gq32[1]));

            const uint8_t* ublk = up_row + (size_t)bn * 36;
            nu_scales4 = __ldg(reinterpret_cast<const uint32_t*>(ublk));
            const uint32_t* uq32 = reinterpret_cast<const uint32_t*>(ublk + 4 + t4 * 8);
            nu_qs = make_uint2(__ldg(&uq32[0]), __ldg(&uq32[1]));
        }

        const __half2 gd01 = fp8x2_e4m3_to_half2((uint16_t)(g_scales4 & 0xFFFFu));
        const __half2 gd23 = fp8x2_e4m3_to_half2((uint16_t)(g_scales4 >> 16));
        const __half2 ud01 = fp8x2_e4m3_to_half2((uint16_t)(u_scales4 & 0xFFFFu));
        const __half2 ud23 = fp8x2_e4m3_to_half2((uint16_t)(u_scales4 >> 16));

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k0 = s * 16;
            const __half2 gd = (s == 0) ? __low2half2(gd01) : (s == 1) ? __high2half2(gd01)
                             : (s == 2) ? __low2half2(gd23) : __high2half2(gd23);
            const __half2 ud = (s == 0) ? __low2half2(ud01) : (s == 1) ? __high2half2(ud01)
                             : (s == 2) ? __low2half2(ud23) : __high2half2(ud23);
            uint32_t gb0, gb1, ub0, ub1;
            nvfp4_decode_subblk_b(gd, g_qs, s, group, t4, gb0, gb1);
            nvfp4_decode_subblk_b(ud, u_qs, s, group, t4, ub0, ub1);
#pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
                if (mt < n_mt) {
                    const int mr = mt * 16;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_f16(a0, a1, a2, a3, &s_a[cur][mr + ld_m_off][k0 + ld_k_off]);
                    mma_m16n8k16_f16(cg[mt][0], cg[mt][1], cg[mt][2], cg[mt][3], a0, a1, a2, a3, gb0, gb1);
                    mma_m16n8k16_f16(cu[mt][0], cu[mt][1], cu[mt][2], cu[mt][3], a0, a1, a2, a3, ub0, ub1);
                }
            }
        }
        if (b + 1 < n_blocks) {
            cp_async_wait_0();
            __syncthreads();
            g_scales4 = ng_scales4;
            g_qs = ng_qs;
            u_scales4 = nu_scales4;
            u_qs = nu_qs;
        }
    }

    const int n0 = j_base + t4 * 2;
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        if (mt < n_mt) {
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                const float y0 = swiglu_softcap_f32(cg[mt][0] * tg, cu[mt][0] * tu, gate_softcap, up_softcap);
                const float y1 = swiglu_softcap_f32(cg[mt][1] * tg, cu[mt][1] * tu, gate_softcap, up_softcap);
                *reinterpret_cast<__half2*>(h_f16_out + (size_t)s_pairs[m0] * n_ff + n0) = floats2half2_clamped(y0, y1);
            }
            if (m0 + 8 < chunk) {
                const float y2 = swiglu_softcap_f32(cg[mt][2] * tg, cu[mt][2] * tu, gate_softcap, up_softcap);
                const float y3 = swiglu_softcap_f32(cg[mt][3] * tg, cu[mt][3] * tu, gate_softcap, up_softcap);
                *reinterpret_cast<__half2*>(h_f16_out + (size_t)s_pairs[m0 + 8] * n_ff + n0) = floats2half2_clamped(y2, y3);
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// SM 12.0 Tensor Core NVFP4 Stage 2: 8 warps x 16 ch = 128 output ch/CTA, adaptive M_TILE + ldmatrix.x4 + red.v2.f32!
template <int M_TILE>
__global__ void __launch_bounds__(256) moe_down_sum_nvfp4_mma_kernel(
    const __half* __restrict__ h_f16,
    const MoeExpertBuckets* __restrict__ bkt,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    constexpr int N_MT = M_TILE >> 4;
    constexpr int LD_PASSES = M_TILE >> 5;
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4;
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[M_TILE];
    __shared__ int32_t s_rows[M_TILE];
    __shared__ float s_ew[M_TILE];
    __shared__ __align__(16) __half s_a[2][M_TILE][72];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int ld_m_off = lane & 15;
    const int ld_k_off = (lane >> 4) << 3;

    const int c_base0 = blockIdx.x * 128 + warp * 16;
    const int c_w0 = min(c_base0 + group, n_embd - 1);
    const int c_w1 = min(c_base0 + 8 + group, n_embd - 1);

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_ff >> 6;
    const size_t gu_row_bytes = (size_t)(n_embd >> 6) * 36;
    const size_t d_row_bytes = (size_t)n_blocks * 36;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const size_t tail_off = down_off + (size_t)n_embd * d_row_bytes;
    const float td = *reinterpret_cast<const float*>(blob + tail_off + 8);
    const uint8_t* d_row0 = blob + down_off + (size_t)c_w0 * d_row_bytes;
    const uint8_t* d_row1 = blob + down_off + (size_t)c_w1 * d_row_bytes;

    if (tid < M_TILE) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_ew[tid] = (tid < chunk) ? (expert_weights[p] * td) : 0.0f;
    }
    __syncthreads();

    const int load_m = tid >> 3;
    const int load_k8 = (tid & 7) << 3;

    float c0[N_MT][4], c1[N_MT][4];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0.0f;
        c1[mt][0] = c1[mt][1] = c1[mt][2] = c1[mt][3] = 0.0f;
    }

    // Prologue: prefetch K-block 0 into stage 0 + weights into cur registers
#pragma unroll
    for (int ld = 0; ld < LD_PASSES; ++ld) {
        const int m_idx = ld * 32 + load_m;
        if (m_idx < m_lim) {
            cp_async_ca_16(&s_a[0][m_idx][load_k8], h_f16 + (size_t)s_pairs[m_idx] * n_ff + load_k8);
        }
    }
    cp_async_commit();
    uint32_t s4_0 = __ldg(reinterpret_cast<const uint32_t*>(d_row0));
    const uint32_t* dq32_00 = reinterpret_cast<const uint32_t*>(d_row0 + 4 + t4 * 8);
    uint2 qs_0 = make_uint2(__ldg(&dq32_00[0]), __ldg(&dq32_00[1]));
    uint32_t s4_1 = __ldg(reinterpret_cast<const uint32_t*>(d_row1));
    const uint32_t* dq32_10 = reinterpret_cast<const uint32_t*>(d_row1 + 4 + t4 * 8);
    uint2 qs_1 = make_uint2(__ldg(&dq32_10[0]), __ldg(&dq32_10[1]));
    cp_async_wait_0();
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        uint32_t ns4_0 = 0, ns4_1 = 0;
        uint2 nqs_0 = make_uint2(0, 0), nqs_1 = make_uint2(0, 0);
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
#pragma unroll
            for (int ld = 0; ld < LD_PASSES; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    cp_async_ca_16(&s_a[nxt][m_idx][load_k8], h_f16 + (size_t)s_pairs[m_idx] * n_ff + bn * 64 + load_k8);
                }
            }
            cp_async_commit();
            const uint8_t* dblk0 = d_row0 + (size_t)bn * 36;
            ns4_0 = __ldg(reinterpret_cast<const uint32_t*>(dblk0));
            const uint32_t* dq32_0 = reinterpret_cast<const uint32_t*>(dblk0 + 4 + t4 * 8);
            nqs_0 = make_uint2(__ldg(&dq32_0[0]), __ldg(&dq32_0[1]));

            const uint8_t* dblk1 = d_row1 + (size_t)bn * 36;
            ns4_1 = __ldg(reinterpret_cast<const uint32_t*>(dblk1));
            const uint32_t* dq32_1 = reinterpret_cast<const uint32_t*>(dblk1 + 4 + t4 * 8);
            nqs_1 = make_uint2(__ldg(&dq32_1[0]), __ldg(&dq32_1[1]));
        }

        const __half2 d0_01 = fp8x2_e4m3_to_half2((uint16_t)(s4_0 & 0xFFFFu));
        const __half2 d0_23 = fp8x2_e4m3_to_half2((uint16_t)(s4_0 >> 16));
        const __half2 d1_01 = fp8x2_e4m3_to_half2((uint16_t)(s4_1 & 0xFFFFu));
        const __half2 d1_23 = fp8x2_e4m3_to_half2((uint16_t)(s4_1 >> 16));

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int k0 = s * 16;
            const __half2 sc0 = (s == 0) ? __low2half2(d0_01) : (s == 1) ? __high2half2(d0_01)
                              : (s == 2) ? __low2half2(d0_23) : __high2half2(d0_23);
            const __half2 sc1 = (s == 0) ? __low2half2(d1_01) : (s == 1) ? __high2half2(d1_01)
                              : (s == 2) ? __low2half2(d1_23) : __high2half2(d1_23);
            uint32_t b00, b01, b10, b11;
            nvfp4_decode_subblk_b(sc0, qs_0, s, group, t4, b00, b01);
            nvfp4_decode_subblk_b(sc1, qs_1, s, group, t4, b10, b11);
#pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
                if (mt < n_mt) {
                    const int mr = mt * 16;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4_f16(a0, a1, a2, a3, &s_a[cur][mr + ld_m_off][k0 + ld_k_off]);
                    mma_m16n8k16_f16(c0[mt][0], c0[mt][1], c0[mt][2], c0[mt][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f16(c1[mt][0], c1[mt][1], c1[mt][2], c1[mt][3], a0, a1, a2, a3, b10, b11);
                }
            }
        }
        if (b + 1 < n_blocks) {
            cp_async_wait_0();
            __syncthreads();
            s4_0 = ns4_0;
            qs_0 = nqs_0;
            s4_1 = ns4_1;
            qs_1 = nqs_1;
        }
    }

    const int n0 = c_base0 + t4 * 2;
    const int n1 = c_base0 + 8 + t4 * 2;
    const bool v0 = (n0 + 1 < n_embd);
    const bool v1 = (n1 + 1 < n_embd);
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        if (mt < n_mt) {
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                const float sc = s_ew[m0];
                float* row_out = out_f32 + (size_t)s_rows[m0] * n_embd;
                if (v0) atomic_add_f32x2(row_out + n0, sc * c0[mt][0], sc * c0[mt][1]);
                if (v1) atomic_add_f32x2(row_out + n1, sc * c1[mt][0], sc * c1[mt][1]);
            }
            if (m0 + 8 < chunk) {
                const float sc = s_ew[m0 + 8];
                float* row_out = out_f32 + (size_t)s_rows[m0 + 8] * n_embd;
                if (v0) atomic_add_f32x2(row_out + n0, sc * c0[mt][2], sc * c0[mt][3]);
                if (v1) atomic_add_f32x2(row_out + n1, sc * c1[mt][2], sc * c1[mt][3]);
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

__device__ __forceinline__ uint32_t load_u32_unaligned2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return ((uint32_t)__ldg(&p16[1]) << 16) | (uint32_t)__ldg(&p16[0]);
}

// SM 12.0 Tensor Core Q8_0 Coda Stage 1 (L20..23): 8 warps = 64 ch/CTA, parallel 128-token tiles!
// When FUSED_Q8 == true (n_ff % 64 == 0), quantizes SwiGLU output directly to SmemQ8_1 via SMEM union
// (zero extra SMEM, eliminates FP32 scratch_gu roundtrip + barbatos_quantize_q8_1_f32 launch!).
template <bool FUSED_Q8>
__global__ void __launch_bounds__(256) moe_gate_up_swiglu_q8_mma_kernel(
    const SmemQ8_1* __restrict__ x_q8,
    const MoeExpertBuckets* __restrict__ bkt,
    const uint64_t* __restrict__ expert_ptrs,
    void* __restrict__ out_buf,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4; // 1..8
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[128];
    __shared__ int32_t s_rows[128];
    __shared__ union {
        int32_t aq[2][128][9]; // 9.2 KiB 2-stage double buffer
        float out[16][64];     // 4.0 KiB epilogue staging for fused Q8_1 quantization
    } s_u;
    __shared__ float s_da[2][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int j_base = blockIdx.x * 64 + warp * 8;
    const int j_w = min(j_base + group, n_ff - 1);

    if (tid < 128) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }
    __syncthreads();

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_embd >> 5;
    const size_t row_bytes = (size_t)n_blocks * 34;
    const size_t gu_bytes = (size_t)n_ff * row_bytes;
    const uint8_t* gate_row = blob + (size_t)j_w * row_bytes;
    const uint8_t* up_row = blob + gu_bytes + (size_t)j_w * row_bytes;

    const int load_m = tid >> 3;
    const int load_q = tid & 7;

    float cg[8][4], cu[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        cg[mt][0] = cg[mt][1] = cg[mt][2] = cg[mt][3] = 0.0f;
        cu[mt][0] = cu[mt][1] = cu[mt][2] = cu[mt][3] = 0.0f;
    }

    // Prologue: load K-block 0 into stage 0
#pragma unroll
    for (int ld = 0; ld < 4; ++ld) {
        const int m_idx = ld * 32 + load_m;
        if (m_idx < m_lim) {
            const SmemQ8_1& xb = x_q8[(size_t)s_rows[m_idx] * n_blocks];
            s_u.aq[0][m_idx][load_q] = xb.qs[load_q];
            if (load_q == 0) s_da[0][m_idx] = xb.d;
        }
    }
    float dg_mine = __half2float(__ldg(reinterpret_cast<const __half*>(gate_row)));
    uint32_t gb0 = load_u32_unaligned2(gate_row + 2 + t4 * 4);
    uint32_t gb1 = load_u32_unaligned2(gate_row + 18 + t4 * 4);
    float du_mine = __half2float(__ldg(reinterpret_cast<const __half*>(up_row)));
    uint32_t ub0 = load_u32_unaligned2(up_row + 2 + t4 * 4);
    uint32_t ub1 = load_u32_unaligned2(up_row + 18 + t4 * 4);
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        int32_t nq_ld[4];
        float nd_ld[4];
        float ndg_mine = 0.0f, ndu_mine = 0.0f;
        uint32_t ngb0 = 0, ngb1 = 0, nub0 = 0, nub1 = 0;
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
#pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    const SmemQ8_1& xb = x_q8[(size_t)s_rows[m_idx] * n_blocks + bn];
                    nq_ld[ld] = xb.qs[load_q];
                    if (load_q == 0) nd_ld[ld] = xb.d;
                }
            }
            const uint8_t* gblk = gate_row + (size_t)bn * 34;
            ndg_mine = __half2float(__ldg(reinterpret_cast<const __half*>(gblk)));
            ngb0 = load_u32_unaligned2(gblk + 2 + t4 * 4);
            ngb1 = load_u32_unaligned2(gblk + 18 + t4 * 4);
            const uint8_t* ublk = up_row + (size_t)bn * 34;
            ndu_mine = __half2float(__ldg(reinterpret_cast<const __half*>(ublk)));
            nub0 = load_u32_unaligned2(ublk + 2 + t4 * 4);
            nub1 = load_u32_unaligned2(ublk + 18 + t4 * 4);
        }

        const float dg0 = __shfl_sync(0xffffffffu, dg_mine, (t4 * 2) * 4);
        const float dg1 = __shfl_sync(0xffffffffu, dg_mine, (t4 * 2 + 1) * 4);
        const float du0 = __shfl_sync(0xffffffffu, du_mine, (t4 * 2) * 4);
        const float du1 = __shfl_sync(0xffffffffu, du_mine, (t4 * 2 + 1) * 4);

#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt < n_mt) {
                const int mr = mt * 16;
                const uint32_t a0 = (uint32_t)s_u.aq[cur][mr + group    ][t4    ];
                const uint32_t a1 = (uint32_t)s_u.aq[cur][mr + group + 8][t4    ];
                const uint32_t a2 = (uint32_t)s_u.aq[cur][mr + group    ][t4 + 4];
                const uint32_t a3 = (uint32_t)s_u.aq[cur][mr + group + 8][t4 + 4];
                const float da0 = s_da[cur][mr + group];
                const float da1 = s_da[cur][mr + group + 8];

                int32_t ig0, ig1, ig2, ig3;
                mma_m16n8k32_s8(ig0, ig1, ig2, ig3, a0, a1, a2, a3, gb0, gb1);
                cg[mt][0] = fmaf(da0 * dg0, (float)ig0, cg[mt][0]);
                cg[mt][1] = fmaf(da0 * dg1, (float)ig1, cg[mt][1]);
                cg[mt][2] = fmaf(da1 * dg0, (float)ig2, cg[mt][2]);
                cg[mt][3] = fmaf(da1 * dg1, (float)ig3, cg[mt][3]);

                int32_t iu0, iu1, iu2, iu3;
                mma_m16n8k32_s8(iu0, iu1, iu2, iu3, a0, a1, a2, a3, ub0, ub1);
                cu[mt][0] = fmaf(da0 * du0, (float)iu0, cu[mt][0]);
                cu[mt][1] = fmaf(da0 * du1, (float)iu1, cu[mt][1]);
                cu[mt][2] = fmaf(da1 * du0, (float)iu2, cu[mt][2]);
                cu[mt][3] = fmaf(da1 * du1, (float)iu3, cu[mt][3]);
            }
        }
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    s_u.aq[nxt][m_idx][load_q] = nq_ld[ld];
                    if (load_q == 0) s_da[nxt][m_idx] = nd_ld[ld];
                }
            }
            dg_mine = ndg_mine; gb0 = ngb0; gb1 = ngb1;
            du_mine = ndu_mine; ub0 = nub0; ub1 = nub1;
            __syncthreads();
        }
    }

    if constexpr (FUSED_Q8) {
        SmemQ8_1* h_q8_out = reinterpret_cast<SmemQ8_1*>(out_buf);
        const int n_ff_blks = n_ff >> 5;
        const int blk_base = blockIdx.x * 2;
        const int col = warp * 8 + t4 * 2;
        constexpr float kInv127 = 1.0f / 127.0f;
        for (int mt = 0; mt < n_mt; ++mt) {
            __syncthreads();
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                s_u.out[group][col    ] = swiglu_softcap_f32(cg[mt][0], cu[mt][0], gate_softcap, up_softcap);
                s_u.out[group][col + 1] = swiglu_softcap_f32(cg[mt][1], cu[mt][1], gate_softcap, up_softcap);
            }
            if (m0 + 8 < chunk) {
                s_u.out[group + 8][col    ] = swiglu_softcap_f32(cg[mt][2], cu[mt][2], gate_softcap, up_softcap);
                s_u.out[group + 8][col + 1] = swiglu_softcap_f32(cg[mt][3], cu[mt][3], gate_softcap, up_softcap);
            }
            __syncthreads();
#pragma unroll
            for (int idx = warp; idx < 32; idx += 8) {
                const int rm = idx >> 1;
                const int b_loc = idx & 1;
                const int m_abs = mt * 16 + rm;
                if (m_abs < chunk && blk_base + b_loc < n_ff_blks) {
                    const float y = s_u.out[rm][b_loc * 32 + lane];
                    float amax = fabsf(y);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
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
                    SmemQ8_1* dst_blk = &h_q8_out[(size_t)s_pairs[m_abs] * n_ff_blks + blk_base + b_loc];
                    if (lane == 0 || lane == 16) {
                        *reinterpret_cast<int4*>(&dst_blk->qs[lane >> 2]) = make_int4(w0, w1, w2, w3);
                    }
                    if (lane == 0) dst_blk->d = d;
                }
            }
        }
    } else {
        float* scratch_gu = reinterpret_cast<float*>(out_buf);
        const int n0 = j_base + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt < n_mt) {
                const int m0 = mt * 16 + group;
                if (m0 < chunk) {
                    if (n0 < n_ff) scratch_gu[(size_t)s_pairs[m0] * n_ff + n0] = swiglu_softcap_f32(cg[mt][0], cu[mt][0], gate_softcap, up_softcap);
                    if (n0 + 1 < n_ff) scratch_gu[(size_t)s_pairs[m0] * n_ff + n0 + 1] = swiglu_softcap_f32(cg[mt][1], cu[mt][1], gate_softcap, up_softcap);
                }
                if (m0 + 8 < chunk) {
                    if (n0 < n_ff) scratch_gu[(size_t)s_pairs[m0 + 8] * n_ff + n0] = swiglu_softcap_f32(cg[mt][2], cu[mt][2], gate_softcap, up_softcap);
                    if (n0 + 1 < n_ff) scratch_gu[(size_t)s_pairs[m0 + 8] * n_ff + n0 + 1] = swiglu_softcap_f32(cg[mt][3], cu[mt][3], gate_softcap, up_softcap);
                }
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// SM 12.0 Tensor Core Q8_0 Coda Stage 2 (L20..23): 8 warps = 128 ch/CTA, parallel 128-token tiles!
__global__ void __launch_bounds__(256) moe_down_sum_q8_mma_kernel(
    const SmemQ8_1* __restrict__ h_q8,
    const MoeExpertBuckets* __restrict__ bkt,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k
) {
    const int ti = blockIdx.y;
    barbatos_pdl_wait();
    if (ti >= bkt->n_tiles) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int exp_id = bkt->tile_exp[ti];
    const int off0 = bkt->tile_off[ti];
    const int chunk = bkt->tile_cnt[ti];
    const int n_mt = (chunk + 15) >> 4;
    const int m_lim = n_mt << 4;

    __shared__ int32_t s_pairs[128];
    __shared__ int32_t s_rows[128];
    __shared__ float s_ew[128];
    __shared__ int32_t s_aq[2][128][9]; // 9.2 KiB 2-stage double buffer
    __shared__ float s_da[2][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int c_base0 = blockIdx.x * 128 + warp * 16;
    const int c_w0 = min(c_base0 + group, n_embd - 1);
    const int c_w1 = min(c_base0 + 8 + group, n_embd - 1);

    if (tid < 128) {
        const int p = (tid < chunk) ? bkt->sorted_pairs[off0 + tid] : bkt->sorted_pairs[off0];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_ew[tid] = (tid < chunk) ? expert_weights[p] : 0.0f;
    }
    __syncthreads();

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const int n_blocks = n_ff >> 5;
    const size_t gu_row_bytes = (size_t)(n_embd >> 5) * 34;
    const size_t d_row_bytes = (size_t)n_blocks * 34;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const uint8_t* d_row0 = blob + down_off + (size_t)c_w0 * d_row_bytes;
    const uint8_t* d_row1 = blob + down_off + (size_t)c_w1 * d_row_bytes;

    const int load_m = tid >> 3;
    const int load_q = tid & 7;

    float c0[8][4], c1[8][4];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0.0f;
        c1[mt][0] = c1[mt][1] = c1[mt][2] = c1[mt][3] = 0.0f;
    }

    // Prologue: load K-block 0 into stage 0
#pragma unroll
    for (int ld = 0; ld < 4; ++ld) {
        const int m_idx = ld * 32 + load_m;
        if (m_idx < m_lim) {
            const SmemQ8_1& hb = h_q8[(size_t)s_pairs[m_idx] * n_blocks];
            s_aq[0][m_idx][load_q] = hb.qs[load_q];
            if (load_q == 0) s_da[0][m_idx] = hb.d;
        }
    }
    float dd0_m = __half2float(*reinterpret_cast<const __half*>(d_row0));
    uint32_t b00 = load_u32_unaligned2(d_row0 + 2 + t4 * 4);
    uint32_t b01 = load_u32_unaligned2(d_row0 + 18 + t4 * 4);
    float dd1_m = __half2float(*reinterpret_cast<const __half*>(d_row1));
    uint32_t b10 = load_u32_unaligned2(d_row1 + 2 + t4 * 4);
    uint32_t b11 = load_u32_unaligned2(d_row1 + 18 + t4 * 4);
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        int32_t nq_ld[4];
        float nd_ld[4];
        float ndd0_m = 0.0f, ndd1_m = 0.0f;
        uint32_t nb00 = 0, nb01 = 0, nb10 = 0, nb11 = 0;
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
#pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    const SmemQ8_1& hb = h_q8[(size_t)s_pairs[m_idx] * n_blocks + bn];
                    nq_ld[ld] = hb.qs[load_q];
                    if (load_q == 0) nd_ld[ld] = hb.d;
                }
            }
            const uint8_t* dblk0 = d_row0 + (size_t)bn * 34;
            ndd0_m = __half2float(*reinterpret_cast<const __half*>(dblk0));
            nb00 = load_u32_unaligned2(dblk0 + 2 + t4 * 4);
            nb01 = load_u32_unaligned2(dblk0 + 18 + t4 * 4);
            const uint8_t* dblk1 = d_row1 + (size_t)bn * 34;
            ndd1_m = __half2float(*reinterpret_cast<const __half*>(dblk1));
            nb10 = load_u32_unaligned2(dblk1 + 2 + t4 * 4);
            nb11 = load_u32_unaligned2(dblk1 + 18 + t4 * 4);
        }

        const float dd00 = __shfl_sync(0xffffffffu, dd0_m, (t4 * 2) * 4);
        const float dd01 = __shfl_sync(0xffffffffu, dd0_m, (t4 * 2 + 1) * 4);
        const float dd10 = __shfl_sync(0xffffffffu, dd1_m, (t4 * 2) * 4);
        const float dd11 = __shfl_sync(0xffffffffu, dd1_m, (t4 * 2 + 1) * 4);

#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt < n_mt) {
                const int mr = mt * 16;
                const uint32_t a0 = (uint32_t)s_aq[cur][mr + group    ][t4    ];
                const uint32_t a1 = (uint32_t)s_aq[cur][mr + group + 8][t4    ];
                const uint32_t a2 = (uint32_t)s_aq[cur][mr + group    ][t4 + 4];
                const uint32_t a3 = (uint32_t)s_aq[cur][mr + group + 8][t4 + 4];
                const float da0 = s_da[cur][mr + group];
                const float da1 = s_da[cur][mr + group + 8];

                int32_t id0, id1, id2, id3;
                mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, b00, b01);
                c0[mt][0] = fmaf(da0 * dd00, (float)id0, c0[mt][0]);
                c0[mt][1] = fmaf(da0 * dd01, (float)id1, c0[mt][1]);
                c0[mt][2] = fmaf(da1 * dd00, (float)id2, c0[mt][2]);
                c0[mt][3] = fmaf(da1 * dd01, (float)id3, c0[mt][3]);

                int32_t je0, je1, je2, je3;
                mma_m16n8k32_s8(je0, je1, je2, je3, a0, a1, a2, a3, b10, b11);
                c1[mt][0] = fmaf(da0 * dd10, (float)je0, c1[mt][0]);
                c1[mt][1] = fmaf(da0 * dd11, (float)je1, c1[mt][1]);
                c1[mt][2] = fmaf(da1 * dd10, (float)je2, c1[mt][2]);
                c1[mt][3] = fmaf(da1 * dd11, (float)je3, c1[mt][3]);
            }
        }
        if (b + 1 < n_blocks) {
#pragma unroll
            for (int ld = 0; ld < 4; ++ld) {
                const int m_idx = ld * 32 + load_m;
                if (m_idx < m_lim) {
                    s_aq[nxt][m_idx][load_q] = nq_ld[ld];
                    if (load_q == 0) s_da[nxt][m_idx] = nd_ld[ld];
                }
            }
            dd0_m = ndd0_m; b00 = nb00; b01 = nb01;
            dd1_m = ndd1_m; b10 = nb10; b11 = nb11;
            __syncthreads();
        }
    }

    const int n0 = c_base0 + t4 * 2;
    const int n1 = c_base0 + 8 + t4 * 2;
    const bool v0 = (n0 + 1 < n_embd);
    const bool v1 = (n1 + 1 < n_embd);
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        if (mt < n_mt) {
            const int m0 = mt * 16 + group;
            if (m0 < chunk) {
                const float sc = s_ew[m0];
                float* row_out = out_f32 + (size_t)s_rows[m0] * n_embd;
                if (v0) atomic_add_f32x2(row_out + n0, sc * c0[mt][0], sc * c0[mt][1]);
                if (v1) atomic_add_f32x2(row_out + n1, sc * c1[mt][0], sc * c1[mt][1]);
            }
            if (m0 + 8 < chunk) {
                const float sc = s_ew[m0 + 8];
                float* row_out = out_f32 + (size_t)s_rows[m0 + 8] * n_embd;
                if (v0) atomic_add_f32x2(row_out + n0, sc * c0[mt][2], sc * c0[mt][3]);
                if (v1) atomic_add_f32x2(row_out + n1, sc * c1[mt][2], sc * c1[mt][3]);
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Blackwell SM 12.0a Tensor Core Deduplicated NVFP4 MoE (M = 1..8, k = 8)
// Native cvt.rn.bf16x2.e2m1x2 + __hmul2 + mma.sync.aligned.m16n8k16 (BF16xBF16->F32)
// 64-bit warp-ballot expert deduplication (0 prep kernel, 0 memset, 0 atomics!),
// fenced PDL prefetching + L1::no_allocate.L2::256B streaming loads.
// Operates directly on Barbatos's 36-byte/64-elem NVFP4 blobs (zero weight repack!).
// ============================================================================

struct BarbatosChunkNvfp4 {
    uint4 q;     // 32 E2M1 nibbles (even element in low nibble)
    uint16_t s;  // 2 E4M3 block scales (16 elements each)
};

__device__ __forceinline__ BarbatosChunkNvfp4 load_chunk_barbatos_nvfp4(
    const uint8_t* row_ptr, int c
) {
    const uint8_t* blk = row_ptr + (size_t)(c >> 1) * 36;
    const int half = c & 1;
    BarbatosChunkNvfp4 ch;
    ch.s = barbatos_ld_stream_u16(blk + half * 2);
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + half * 16);
    ch.q.x = barbatos_ld_stream_u32(qp + 0);
    ch.q.y = barbatos_ld_stream_u32(qp + 1);
    ch.q.z = barbatos_ld_stream_u32(qp + 2);
    ch.q.w = barbatos_ld_stream_u32(qp + 3);
    return ch;
}

__device__ __forceinline__ void f16x2_from_e2m1x4_sm120(uint32_t w, uint32_t (&b)[4]) {
    barbatos_ptx::f16x2_from_e2m1x4_sm120(w, b);
}

__device__ __forceinline__ void decode_barbatos_nvfp4_f16(
    const BarbatosChunkNvfp4& ch, uint32_t (&o)[16]
) {
    const __half2 sh = barbatos_ptx::fp8x2_e4m3_to_half2(ch.s);
    const __half2 slo = __low2half2(sh);
    const __half2 shi = __high2half2(sh);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4_sm120(words[w], h);
        const __half2 sc = (w < 2) ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), sc);
            o[4 * w + b] = *reinterpret_cast<const uint32_t*>(&cs);
        }
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Nvfp4MmaFrag {
    BarbatosChunkNvfp4 r0, r1;
    uint32_t x[16];
};

__device__ __forceinline__ void load_frag_x_f16(
    Nvfp4MmaFrag& f, const __half* xrow, int c
) {
    if (xrow) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = barbatos_ld_dep_u4(xp + 16 * v);
            f.x[4 * v + 0] = q.x;
            f.x[4 * v + 1] = q.y;
            f.x[4 * v + 2] = q.z;
            f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

__device__ __forceinline__ void load_x_f16_regs(
    uint32_t (&x)[16], const __half* xrow, int c
) {
    if (xrow) {
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = barbatos_ld_dep_u4(xp + 16 * v);
            x[4 * v + 0] = q.x;
            x[4 * v + 1] = q.y;
            x[4 * v + 2] = q.z;
            x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

__device__ __forceinline__ void mma_nvfp4_with_x(
    const BarbatosChunkNvfp4& r0,
    const BarbatosChunkNvfp4& r1,
    const uint32_t (&x)[16],
    float (&d)[4]
) {
    uint32_t a[16], b[16];
    decode_barbatos_nvfp4_f16(r0, a);
    decode_barbatos_nvfp4_f16(r1, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_f16_m16n8k16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], x[2 * i], x[2 * i + 1]);
    }
}

__device__ __forceinline__ void mma_nvfp4_with_x_interleaved(
    const BarbatosChunkNvfp4& r0,
    const BarbatosChunkNvfp4& r1,
    const uint32_t (&x)[16],
    float (&d)[4]
) {
    // Word-by-word interleaved FP4->FP16 decode + scale + mma.m16n8k16:
    // keeps only 8 live decoded regs (vs 32) and overlaps VALU cvt/hmul2 with TC MMA issue!
    const __half2 sh0 = barbatos_ptx::fp8x2_e4m3_to_half2(r0.s);
    const __half2 sh1 = barbatos_ptx::fp8x2_e4m3_to_half2(r1.s);
    const __half2 s0_lo = __low2half2(sh0);
    const __half2 s0_hi = __high2half2(sh0);
    const __half2 s1_lo = __low2half2(sh1);
    const __half2 s1_hi = __high2half2(sh1);
    const uint32_t w0[4] = {r0.q.x, r0.q.y, r0.q.z, r0.q.w};
    const uint32_t w1[4] = {r1.q.x, r1.q.y, r1.q.z, r1.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t a[4], b[4];
        f16x2_from_e2m1x4_sm120(w0[w], a);
        f16x2_from_e2m1x4_sm120(w1[w], b);
        const __half2 sc0 = (w < 2) ? s0_lo : s0_hi;
        const __half2 sc1 = (w < 2) ? s1_lo : s1_hi;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 ca = __hmul2(*reinterpret_cast<const __half2*>(&a[k]), sc0);
            const __half2 cb = __hmul2(*reinterpret_cast<const __half2*>(&b[k]), sc1);
            a[k] = *reinterpret_cast<const uint32_t*>(&ca);
            b[k] = *reinterpret_cast<const uint32_t*>(&cb);
        }
        mma_f16_m16n8k16(d, a[0], b[0], a[1], b[1], x[4 * w + 0], x[4 * w + 1]);
        mma_f16_m16n8k16(d, a[2], b[2], a[3], b[3], x[4 * w + 2], x[4 * w + 3]);
    }
}

__device__ __forceinline__ void mma_frag_nvfp4(const Nvfp4MmaFrag& f, float (&d)[4]) {
    mma_nvfp4_with_x(f.r0, f.r1, f.x, d);
}

__device__ __forceinline__ uint64_t moe_slot_mask_u64(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return uint64_t(m0) | (uint64_t(m1) << 32);
}

// Pack x_f32 -> split-8 paired __half2 layout matching Barbatos NVFP4 sub-blocks:
// For each 16-element sub-block: half2[j] = (x[j], x[j+8]) for j=0..7 (1 thread per 16 floats!).
__global__ void __launch_bounds__(256) cast_f32_to_f16_pdl_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n_elems,
    uint32_t zero
) {
    barbatos_pdl_wait_fenced(zero);
    barbatos_pdl_launch_dependents();
    const float* s = barbatos_pdl_coherent(src);
    const int64_t blk16 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n16 = n_elems >> 4;
    if (blk16 < n16) {
        const float4* s4 = reinterpret_cast<const float4*>(s + (size_t)blk16 * 16);
        const float4 x0 = s4[0];
        const float4 x1 = s4[1];
        const float4 x2 = s4[2];
        const float4 x3 = s4[3];
        auto cl = [](float v) { return fminf(fmaxf(v, -65504.f), 65504.f); };
        const __half2 h0 = __floats2half2_rn(cl(x0.x), cl(x2.x));
        const __half2 h1 = __floats2half2_rn(cl(x0.y), cl(x2.y));
        const __half2 h2 = __floats2half2_rn(cl(x0.z), cl(x2.z));
        const __half2 h3 = __floats2half2_rn(cl(x0.w), cl(x2.w));
        const __half2 h4 = __floats2half2_rn(cl(x1.x), cl(x3.x));
        const __half2 h5 = __floats2half2_rn(cl(x1.y), cl(x3.y));
        const __half2 h6 = __floats2half2_rn(cl(x1.z), cl(x3.z));
        const __half2 h7 = __floats2half2_rn(cl(x1.w), cl(x3.w));
        uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)blk16 * 16);
        uint4 p0, p1;
        p0.x = *reinterpret_cast<const uint32_t*>(&h0);
        p0.y = *reinterpret_cast<const uint32_t*>(&h1);
        p0.z = *reinterpret_cast<const uint32_t*>(&h2);
        p0.w = *reinterpret_cast<const uint32_t*>(&h3);
        p1.x = *reinterpret_cast<const uint32_t*>(&h4);
        p1.y = *reinterpret_cast<const uint32_t*>(&h5);
        p1.z = *reinterpret_cast<const uint32_t*>(&h6);
        p1.w = *reinterpret_cast<const uint32_t*>(&h7);
        d4[0] = p0;
        d4[1] = p1;
    }
}

template <int H, int I, int UP_WARPS>
__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS <= 4 ? 6 : 4)
moe_up_nvfp4_f16_mma_kernel(
    const __half* __restrict__ x,
    const int32_t* __restrict__ idx,
    const uint64_t* __restrict__ expert_ptrs,
    __half* __restrict__ out,
    int32_t M,
    float gate_softcap,
    float up_softcap,
    uint32_t zero
) {
    constexpr int TOPK = 8;
    constexpr int UP_ITERS = (H / 128) / UP_WARPS;
    constexpr size_t ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t GU_B = (size_t)I * ROW_B;
    constexpr size_t TAIL_OFF = 2 * GU_B + (size_t)H * (size_t)(I / 64) * 36;
    __shared__ float red[UP_WARPS][32][4];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int slot = blockIdx.y;
    const int nslots = M * TOPK;

    barbatos_pdl_wait_fenced(zero);
    barbatos_pdl_launch_dependents();

    const int lo = lane < nslots ? barbatos_ld_dep_i32(idx + lane) : -1;
    const int hi = (lane + 32 < nslots) ? barbatos_ld_dep_i32(idx + lane + 32) : -1;
    const int e = barbatos_ld_dep_i32(idx + slot);
    const uint64_t mask = moe_slot_mask_u64(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const float* tail = reinterpret_cast<const float*>(blob + TAIL_OFF);
    const float factor = (g & 1) ? __ldg(&tail[1]) : __ldg(&tail[0]);
    const uint8_t* mat_base = (g & 1) ? (blob + GU_B) : blob;
    const int r0_idx = tile * 8 + (g >> 1);
    const int r1_idx = r0_idx + 4;
    const uint8_t* wrow0 = mat_base + (size_t)r0_idx * ROW_B;
    const uint8_t* wrow1 = mat_base + (size_t)r1_idx * ROW_B;

    const bool on = (g < M) && (((mask >> (8 * g)) & 0xffu) != 0u);
    const __half* xrow = on ? (x + (size_t)g * H) : nullptr;

    Nvfp4MmaFrag nxt;
    const int c0 = 4 * warp + t;
    nxt.r0 = load_chunk_barbatos_nvfp4(wrow0, c0);
    nxt.r1 = load_chunk_barbatos_nvfp4(wrow1, c0);
    load_frag_x_f16(nxt, xrow, c0);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Nvfp4MmaFrag cur = nxt;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            nxt.r0 = load_chunk_barbatos_nvfp4(wrow0, cn);
            nxt.r1 = load_chunk_barbatos_nvfp4(wrow1, cn);
            load_frag_x_f16(nxt, xrow, cn);
        }
        mma_frag_nvfp4(cur, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();

    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * 8 + (g >> 1);
            const int p1 = p0 + 4;
            // Write into split-8 paired layout directly so moe_down consumes Barbatos NVFP4 with zero shuffles!
            const int s0 = (p0 & ~15) + ((p0 & 7) << 1) + ((p0 >> 3) & 1);
            const int s1 = (p1 & ~15) + ((p1 & 7) << 1) + ((p1 >> 3) & 1);
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            auto swiglu_f16 = [&](float gv, float uv) -> __half {
                float g_act = (gate_softcap > 0.f)
                    ? (gate_softcap * fast_tanh(gv / gate_softcap) * sigmoidf_(gv))
                    : (gv * sigmoidf_(gv));
                float u_act = (up_softcap > 0.f) ? (up_softcap * fast_tanh(uv / up_softcap)) : uv;
                float val = g_act * u_act;
                return __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
            };
            uint32_t km0 = (n0 < M) ? (uint32_t(mask >> (8 * n0)) & 0xffu) : 0u;
            if (km0) {
                const __half a0 = swiglu_f16(s[0], u0);
                const __half a2 = swiglu_f16(s[2], u2);
                while (km0) {
                    const int kk = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    const size_t base = ((size_t)n0 * TOPK + kk) * I;
                    out[base + s0] = a0;
                    out[base + s1] = a2;
                }
            }
            uint32_t km1 = (n1 < M) ? (uint32_t(mask >> (8 * n1)) & 0xffu) : 0u;
            if (km1) {
                const __half a1 = swiglu_f16(s[1], u1);
                const __half a3 = swiglu_f16(s[3], u3);
                while (km1) {
                    const int kk = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    const size_t base = ((size_t)n1 * TOPK + kk) * I;
                    out[base + s0] = a1;
                    out[base + s1] = a3;
                }
            }
        }
    }
}

template <int H, int I, int DOWN_PAR, int MaxM>
__global__ void __launch_bounds__((I / 128) * DOWN_PAR * 32)
moe_down_nvfp4_f16_mma_kernel(
    const __half* __restrict__ act,
    const int32_t* __restrict__ idx,
    const float* __restrict__ wts,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t M,
    uint32_t zero
) {
    constexpr int TOPK = 8;
    constexpr int TILE = 16;
    constexpr int DOWN_GROUPS = I / 128;
    constexpr int DOWN_WARPS = DOWN_GROUPS * DOWN_PAR;
    constexpr int kYbufStride = TILE + 2; // 18 -> zero bank conflicts on epilogue reads
    constexpr size_t GU_ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t D_ROW_B = (size_t)(I / 64) * 36;
    constexpr size_t DOWN_OFF = 2 * (size_t)I * GU_ROW_B;
    constexpr size_t TAIL_OFF = DOWN_OFF + (size_t)H * D_ROW_B;

    __shared__ float part[2][DOWN_WARPS][32][4];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int32_t uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ int32_t nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        // idx is already settled from router (before moe_up), so deduplicate & prefetch W2 ahead of pdl_wait!
        const int lo = lane < nslots ? barbatos_pdl_load_settled_i32(idx + lane) : -1;
        const int hi = (MaxM > 4 && lane + 32 < nslots) ? barbatos_pdl_load_settled_i32(idx + lane + 32) : -1;
        uint64_t remaining = (nslots == 64) ? ~0ull : ((1ull << nslots) - 1ull);
        int u = 0;
        for (; remaining; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const uint64_t mask = moe_slot_mask_u64(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) {
                uexp[u] = e;
                umask[u] = mask;
            }
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS;
    const int c = 4 * (warp % DOWN_GROUPS) + t;

    auto xrow = [&](int u) -> const __half* {
        const uint32_t kmask = (g < M) ? (uint32_t(umask[u] >> (8 * g)) & 0xffu) : 0u;
        return kmask ? (act + ((size_t)g * TOPK + (__ffs(kmask) - 1)) * I) : nullptr;
    };
    auto load_w_down = [&](int u, Nvfp4MmaFrag& f) {
        const int e = uexp[u];
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
        const uint8_t* dbase = blob + DOWN_OFF;
        const size_t r0 = (size_t)(tile * TILE + g);
        const size_t r1 = r0 + 8;
        f.r0 = load_chunk_barbatos_nvfp4(dbase + r0 * D_ROW_B, c);
        f.r1 = load_chunk_barbatos_nvfp4(dbase + r1 * D_ROW_B, c);
    };

    Nvfp4MmaFrag nxt;
    if (p < U) load_w_down(p, nxt);
    barbatos_pdl_wait_fenced(zero);
    barbatos_pdl_launch_dependents();
    if (p < U) load_frag_x_f16(nxt, xrow(p), c);

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DOWN_PAR) {
        const int st = stage;
        const Nvfp4MmaFrag cur = nxt;
        const int u = base + p;
        if (u + DOWN_PAR < U) {
            load_w_down(u + DOWN_PAR, nxt);
            load_frag_x_f16(nxt, xrow(u + DOWN_PAR), c);
        }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag_nvfp4(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][lane][v] = d[v];
        __syncthreads();
        if (threadIdx.x < DOWN_PAR * 32 && base + (threadIdx.x >> 5) < U) {
            const int pp = threadIdx.x >> 5;
            const int uu = base + pp;
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[uexp[uu]]);
            const float wf = __ldg(&reinterpret_cast<const float*>(blob + TAIL_OFF)[2]);
            const uint64_t um = umask[uu];
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < DOWN_GROUPS; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[st][pp * DOWN_GROUPS + j][lane][v];
            }
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= wf;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            if (n0 < MaxM) {
                uint32_t km0 = uint32_t(um >> (8 * n0)) & 0xffu;
                while (km0) {
                    const int kk = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    ybuf[n0][kk][g]     = s[0];
                    ybuf[n0][kk][g + 8] = s[2];
                }
            }
            if (n1 < MaxM) {
                uint32_t km1 = uint32_t(um >> (8 * n1)) & 0xffu;
                while (km1) {
                    const int kk = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    ybuf[n1][kk][g]     = s[1];
                    ybuf[n1][kk][g + 8] = s[3];
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int kk = 0; kk < TOPK; ++kk) {
            const int sl = n * TOPK + kk;
            acc = fmaf(barbatos_ld_dep_f32(wts + sl), ybuf[n][kk][r], acc);
        }
        out_f32[(size_t)n * H + ch] = acc;
    }
}

static inline bool barbatos_moe_mma_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_DISABLE_MOE_MMA");
        return !(v && v[0] != '\0' && v[0] != '0');
    }();
    return enabled;
}

static inline cudaError_t launch_nvfp4_f16_mma_decode(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    __half* x_f16,
    __half* act_f16,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    const uint32_t zero = 0u;
    const int64_t total_x = (int64_t)rows * n_embd;
    cudaError_t err = barbatos_launch_pdl(
        cast_f32_to_f16_pdl_kernel, dim3((uint32_t)((total_x / 16 + 255) / 256)), dim3(256), 0, stream,
        x_f32, x_f16, total_x, zero);
    if (err != cudaSuccess) return err;

    if (n_embd == 2048 && n_ff == 512) {
        dim3 g1(2 * 512 / 16, rows * 8);
        err = barbatos_launch_pdl(
            moe_up_nvfp4_f16_mma_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
            x_f16, expert_ids, expert_ptrs, act_f16, rows, gate_softcap, up_softcap, zero);
        if (err != cudaSuccess) return err;
        dim3 g2(2048 / 16);
        if (rows <= 4) {
            return barbatos_launch_pdl(
                moe_down_nvfp4_f16_mma_kernel<2048, 512, 4, 4>, g2, dim3(512), 0, stream,
                act_f16, expert_ids, expert_weights, expert_ptrs, out_f32, rows, zero);
        }
        return barbatos_launch_pdl(
            moe_down_nvfp4_f16_mma_kernel<2048, 512, 4, 8>, g2, dim3(512), 0, stream,
            act_f16, expert_ids, expert_weights, expert_ptrs, out_f32, rows, zero);
    } else {
        // Inkling 2 Mini NVFP4 shape: H=2304, I=1152 (UP_WARPS=6 -> UP_ITERS=3, DOWN_GROUPS=9, DOWN_PAR=2 -> 18 warps)
        dim3 g1(2 * 1152 / 16, rows * 8);
        err = barbatos_launch_pdl(
            moe_up_nvfp4_f16_mma_kernel<2304, 1152, 6>, g1, dim3(192), 0, stream,
            x_f16, expert_ids, expert_ptrs, act_f16, rows, gate_softcap, up_softcap, zero);
        if (err != cudaSuccess) return err;
        dim3 g2(2304 / 16);
        if (rows <= 4) {
            return barbatos_launch_pdl(
                moe_down_nvfp4_f16_mma_kernel<2304, 1152, 2, 4>, g2, dim3(576), 0, stream,
                act_f16, expert_ids, expert_weights, expert_ptrs, out_f32, rows, zero);
        }
        return barbatos_launch_pdl(
            moe_down_nvfp4_f16_mma_kernel<2304, 1152, 2, 8>, g2, dim3(576), 0, stream,
            act_f16, expert_ids, expert_weights, expert_ptrs, out_f32, rows, zero);
    }
}

// ============================================================================
// Grouped Small-Batch SM 12.0 Blackwell Tensor Core NVFP4 MoE (rows in 2..=64, max_cnt = 8!)
// Consumes `MoeGroupMeta` + split-8 paired `x_h2` from `moe_prep_nvfp4_grouped_kernel` and runs
// hardware `cvt.rn.f16x2.e4m3x2` + `__nv_cvt_fp4x2_to_halfraw2` + `mma.sync.m16n8k16` with
// streaming `ld.global.cs` weight loads and 8x weight reuse across matching tokens!
// ============================================================================
__device__ __forceinline__ BarbatosChunkNvfp4 load_chunk_smem_nvfp4(
    const uint8_t* row_smem, int c_loc
) {
    const uint8_t* blk = row_smem + (c_loc >> 1) * 36;
    const int half = c_loc & 1;
    BarbatosChunkNvfp4 ch;
    ch.s = *reinterpret_cast<const uint16_t*>(blk + half * 2);
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + half * 16);
    ch.q.x = qp[0];
    ch.q.y = qp[1];
    ch.q.z = qp[2];
    ch.q.w = qp[3];
    return ch;
}

template <int H, int I, int UP_WARPS>
__global__ void __launch_bounds__(UP_WARPS * 32, 4)
moe_up_nvfp4_f16_mma_grouped_kernel(
    const __half* __restrict__ x,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    __half* __restrict__ out,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    // 4 tiles per CTA (32 gate + 32 up rows): 100% coalesced 128-bit cp.async.cg double-buffered
    // SMEM staging (288B = 18 uint4 = exact 9 L2 sectors per row slice, zero sector waste!)
    // + register x reuse across 4 tiles + 4-warp parallel SwiGLU epilogue!
    constexpr int UP_ITERS = (H / 128) / UP_WARPS;
    constexpr int SLICE_B = 288; // 8 NVFP4 blocks (512 elems) = 288B = 18 uint4
    constexpr size_t ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t GU_B = (size_t)I * ROW_B;
    constexpr size_t TAIL_OFF = 2 * GU_B + (size_t)H * (size_t)(I / 64) * 36;

    __shared__ union {
        __align__(16) uint8_t s_w[2][16][SLICE_B];
        float red[4][UP_WARPS][32][4];
    } sm;
    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];

    const int grp_idx = blockIdx.y;
    barbatos_pdl_wait();
    if (grp_idx >= meta->n_groups) return;

    const int tid = threadIdx.x;
    const int cnt = meta->grp_cnt[grp_idx];
    if (tid < cnt) {
        const int p = meta->grp_pairs[grp_idx][tid];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile_base = blockIdx.x * 4;
    const int c_loc = 4 * warp + t;
    const int smem_r0 = ((g & 1) << 3) + (g >> 1);
    const int smem_r1 = smem_r0 + 4;

    const int e = meta->grp_exp[grp_idx];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const float* tail = reinterpret_cast<const float*>(blob + TAIL_OFF);
    const float factor = (g & 1) ? __ldg(&tail[1]) : __ldg(&tail[0]);
    const __half* xrow = (g < cnt) ? (x + (size_t)s_rows[g] * H) : nullptr;

    // Precompute coalesced 16B load coordinates for 16 rows x 18 uint4 = 288 uint4 per tile
    const int r0_ld = tid / 18, u0_ld = tid % 18;
    const int r1_ld = (tid + 128) / 18, u1_ld = (tid + 128) % 18;
    const int r2_ld = (tid + 256) / 18, u2_ld = (tid + 256) % 18;
    const size_t off0 = ((r0_ld & 8) ? GU_B : 0) + (size_t)(r0_ld & 7) * ROW_B + (size_t)u0_ld * 16;
    const size_t off1 = ((r1_ld & 8) ? GU_B : 0) + (size_t)(r1_ld & 7) * ROW_B + (size_t)u1_ld * 16;
    const size_t off2 = ((r2_ld & 8) ? GU_B : 0) + (size_t)(r2_ld & 7) * ROW_B + (size_t)u2_ld * 16;

    auto issue_up_tile = [&](int buf, int it, int ti) {
        const uint8_t* tbase = blob + (size_t)((tile_base + ti) * 8) * ROW_B + (size_t)it * SLICE_B;
        uint4* dst = reinterpret_cast<uint4*>(&sm.s_w[buf][0][0]);
        cp_async_cg_16(dst + tid, tbase + off0);
        cp_async_cg_16(dst + tid + 128, tbase + off1);
        if (tid < 32) cp_async_cg_16(dst + tid + 256, tbase + off2);
        cp_async_commit();
    };

    float d[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    uint32_t xregs[16];
    issue_up_tile(0, 0, 0);
    load_x_f16_regs(xregs, xrow, c_loc);

#pragma unroll 1
    for (int it = 0; it < UP_ITERS; ++it) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncthreads();
            if (ti + 1 < 4) {
                issue_up_tile(nxt, it, ti + 1);
            } else if (it + 1 < UP_ITERS) {
                issue_up_tile(nxt, it + 1, 0);
            }
            const BarbatosChunkNvfp4 cur_r0 = load_chunk_smem_nvfp4(sm.s_w[cur][smem_r0], c_loc);
            const BarbatosChunkNvfp4 cur_r1 = load_chunk_smem_nvfp4(sm.s_w[cur][smem_r1], c_loc);
            mma_nvfp4_with_x(cur_r0, cur_r1, xregs, d[ti]);
        }
        if (it + 1 < UP_ITERS) {
            load_x_f16_regs(xregs, xrow, 4 * (warp + (it + 1) * UP_WARPS) + t);
        }
    }
    __syncthreads();

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int v = 0; v < 4; ++v) sm.red[ti][warp][lane][v] = d[ti][v];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    // All 4 warps reduce & SwiGLU their tile in parallel!
    const int tile = tile_base + warp;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < UP_WARPS; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += sm.red[warp][ww][lane][v];
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] *= factor;
    const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
    const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
    const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
    const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
    if ((g & 1) == 0) {
        const int p0 = tile * 8 + (g >> 1);
        const int p1 = p0 + 4;
        const int s0 = (p0 & ~15) + ((p0 & 7) << 1) + ((p0 >> 3) & 1);
        const int s1 = (p1 & ~15) + ((p1 & 7) << 1) + ((p1 >> 3) & 1);
        const int n0 = 2 * t;
        const int n1 = 2 * t + 1;
        auto swiglu_f16 = [&](float gv, float uv) -> __half {
            float g_act = (gate_softcap > 0.f)
                ? (gate_softcap * fast_tanh(gv / gate_softcap) * sigmoidf_(gv))
                : (gv * sigmoidf_(gv));
            float u_act = (up_softcap > 0.f) ? (up_softcap * fast_tanh(uv / up_softcap)) : uv;
            float val = g_act * u_act;
            return __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
        };
        if (n0 < cnt) {
            const size_t base = (size_t)s_pairs[n0] * I;
            out[base + s0] = swiglu_f16(s[0], u0);
            out[base + s1] = swiglu_f16(s[2], u2);
        }
        if (n1 < cnt) {
            const size_t base = (size_t)s_pairs[n1] * I;
            out[base + s0] = swiglu_f16(s[1], u1);
            out[base + s1] = swiglu_f16(s[3], u3);
        }
    }
}

template <int H, int I>
__global__ void __launch_bounds__((I / 128) * 32, 6)
moe_down_nvfp4_f16_mma_grouped_kernel(
    const __half* __restrict__ act,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t k
) {
    // 4 tiles (64 contiguous output rows) per CTA: 100% coalesced 128-bit cp.async.cg double-buffered
    // SMEM staging (16 rows * 288B = 4608B = 36 contiguous cache lines per tile, 0 sector waste!),
    // act loaded ONCE into registers, 4-warp parallel reduce + 64-bit red.global.add.v2.f32!
    constexpr int DOWN_WARPS = I / 128; // 4 warps = 128 threads for Qwen4 I=512
    constexpr size_t GU_ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t D_ROW_B = (size_t)(I / 64) * 36; // 288B
    constexpr size_t DOWN_OFF = 2 * (size_t)I * GU_ROW_B;
    constexpr size_t TAIL_OFF = DOWN_OFF + (size_t)H * D_ROW_B;

    const int grp_idx = blockIdx.y;
    if (grp_idx >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ union {
        __align__(16) uint8_t s_w[2][16][D_ROW_B];
        float red[4][DOWN_WARPS][32][4];
    } sm;
    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];
    __shared__ float s_wts[8];

    const int tid = threadIdx.x;
    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[grp_idx]);
    if (tid < cnt) {
        const int p = barbatos_pdl_load_settled_i32(&meta->grp_pairs[grp_idx][tid]);
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_wts[tid] = __ldg(&expert_weights[p]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile_base = blockIdx.x * 4;
    const int c = 4 * warp + t;

    const int e = barbatos_pdl_load_settled_i32(&meta->grp_exp[grp_idx]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const uint8_t* dbase = blob + DOWN_OFF;

    auto issue_down_tile = [&](int buf, int ti) {
        const uint4* src = reinterpret_cast<const uint4*>(dbase + (size_t)((tile_base + ti) * 16) * D_ROW_B);
        uint4* dst = reinterpret_cast<uint4*>(&sm.s_w[buf][0][0]);
        cp_async_cg_16(dst + tid, src + tid);
        cp_async_cg_16(dst + tid + 128, src + tid + 128);
        if (tid < 32) cp_async_cg_16(dst + tid + 256, src + tid + 256);
        cp_async_commit();
    };

    // Prefetch tile 0 W2 via 128-bit cp.async.cg BEFORE waiting on Stage-1 act!
    issue_down_tile(0, 0);

    barbatos_pdl_wait();
    uint32_t xregs[16];
    const __half* arow = (g < cnt) ? (act + (size_t)s_pairs[g] * I) : nullptr;
    load_x_f16_regs(xregs, arow, c);

    float d[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();
        if (ti + 1 < 4) issue_down_tile(nxt, ti + 1);
        const BarbatosChunkNvfp4 cur_r0 = load_chunk_smem_nvfp4(sm.s_w[cur][g], c);
        const BarbatosChunkNvfp4 cur_r1 = load_chunk_smem_nvfp4(sm.s_w[cur][g + 8], c);
        mma_nvfp4_with_x(cur_r0, cur_r1, xregs, d[ti]);
    }
    __syncthreads();

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int v = 0; v < 4; ++v) sm.red[ti][warp][lane][v] = d[ti][v];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    // All 4 warps reduce & fire-and-forget 64-bit red.global.add.v2.f32 scatter in parallel (2x fewer atomics!)
    const float wf = __ldg(&reinterpret_cast<const float*>(blob + TAIL_OFF)[2]);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < DOWN_WARPS; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += sm.red[warp][ww][lane][v];
    }
    // Pair adjacent channels (ch0, ch0+1) and (ch1, ch1+1) across lane ^ 4 for 64-bit red.add.v2.f32!
    const float s0_hi = __shfl_xor_sync(0xffffffffu, s[0], 4);
    const float s1_hi = __shfl_xor_sync(0xffffffffu, s[1], 4);
    const float s2_hi = __shfl_xor_sync(0xffffffffu, s[2], 4);
    const float s3_hi = __shfl_xor_sync(0xffffffffu, s[3], 4);
    if ((g & 1) == 0) {
        const int n0 = 2 * t;
        const int n1 = 2 * t + 1;
        const int ch0 = (tile_base + warp) * 16 + g;
        const int ch1 = ch0 + 8;
        if (n0 < cnt) {
            const float w0 = wf * s_wts[n0];
            float* dst = out_f32 + (size_t)s_rows[n0] * H;
            atomic_add_f32x2(&dst[ch0], s[0] * w0, s0_hi * w0);
            atomic_add_f32x2(&dst[ch1], s[2] * w0, s2_hi * w0);
        }
        if (n1 < cnt) {
            const float w1 = wf * s_wts[n1];
            float* dst = out_f32 + (size_t)s_rows[n1] * H;
            atomic_add_f32x2(&dst[ch0], s[1] * w1, s1_hi * w1);
            atomic_add_f32x2(&dst[ch1], s[3] * w1, s3_hi * w1);
        }
    }
}

// ---- Lean Low-Batch Coalesced 2-Tile + Interleaved-Decode Grouped NVFP4 MMA (rows=2..31, H=2048, I=512) ----
// Preserves 100% coalesced 128-bit cp.async.cg SMEM staging (zero L2 sector waste) while:
//   1. Interleaving word-by-word FP4->FP16 decode+scale with mma.m16n8k16 (-24 live regs + VALU/TC overlap!),
//   2. Halving up-kernel tiles/CTA (4 -> 2: 8 __syncthreads() vs 16, 2x CTA parallelism on 188 SMs,
//      REG <= 80 vs 106 -> 6 CTAs/SM occupancy vs 4-5!), and
//   3. Enforcing PDL coherence on producer-written meta/x/act across CUDA Graph replays.
static inline bool barbatos_moe_lean_small_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_QWEN4_MOE_LEAN_SMALL");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

// Grid: ((2 * 512 / 16) / 4 = 16, max_groups), Block: 128 (4 warps, 4 tiles = 32 gate + 32 up rows/CTA).
// Coalesced 128-bit cp.async.cg double-buffered SMEM + word-by-word interleaved FP4->FP16 decode + TC MMA
// + 6-CTA/SM launch_bounds (cuts regs from 100 -> <=80 -> +50% occupancy!) + PDL-coherent reads.
template <int H, int I, int UP_WARPS>
__global__ void __launch_bounds__(UP_WARPS * 32, 6)
moe_up_nvfp4_vec_grouped_kernel(
    const __half* __restrict__ x,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    __half* __restrict__ out,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    constexpr int UP_ITERS = (H / 128) / UP_WARPS;
    constexpr int SLICE_B = 288; // 8 NVFP4 blocks (512 elems) = 288B = 18 uint4 (exact 9 L2 sectors!)
    constexpr size_t ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t GU_B = (size_t)I * ROW_B;
    constexpr size_t TAIL_OFF = 2 * GU_B + (size_t)H * (size_t)(I / 64) * 36;

    __shared__ union {
        __align__(16) uint8_t s_w[2][16][SLICE_B];
        float red[4][UP_WARPS][32][4];
    } sm;
    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];

    const int grp_idx = blockIdx.y;
    barbatos_pdl_wait();
    const MoeGroupMeta* meta_coh = barbatos_pdl_coherent(meta);
    if (grp_idx >= meta_coh->n_groups) return;
    const __half* x_coh = barbatos_pdl_coherent(x);

    const int tid = threadIdx.x;
    const int cnt = meta_coh->grp_cnt[grp_idx];
    if (tid < cnt) {
        const int p = meta_coh->grp_pairs[grp_idx][tid];
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile_base = blockIdx.x * 4;
    const int c_loc = 4 * warp + t;
    const int smem_r0 = ((g & 1) << 3) + (g >> 1);
    const int smem_r1 = smem_r0 + 4;

    const int e = meta_coh->grp_exp[grp_idx];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const float* tail = reinterpret_cast<const float*>(blob + TAIL_OFF);
    const float factor = (g & 1) ? __ldg(&tail[1]) : __ldg(&tail[0]);
    const __half* xrow = (g < cnt) ? (x_coh + (size_t)s_rows[g] * H) : nullptr;

    const int r0_ld = tid / 18, u0_ld = tid % 18;
    const int r1_ld = (tid + 128) / 18, u1_ld = (tid + 128) % 18;
    const int r2_ld = (tid + 256) / 18, u2_ld = (tid + 256) % 18;
    const size_t off0 = ((r0_ld & 8) ? GU_B : 0) + (size_t)(r0_ld & 7) * ROW_B + (size_t)u0_ld * 16;
    const size_t off1 = ((r1_ld & 8) ? GU_B : 0) + (size_t)(r1_ld & 7) * ROW_B + (size_t)u1_ld * 16;
    const size_t off2 = ((r2_ld & 8) ? GU_B : 0) + (size_t)(r2_ld & 7) * ROW_B + (size_t)u2_ld * 16;

    auto issue_up_tile = [&](int buf, int it, int ti) {
        const uint8_t* tbase = blob + (size_t)((tile_base + ti) * 8) * ROW_B + (size_t)it * SLICE_B;
        uint4* dst = reinterpret_cast<uint4*>(&sm.s_w[buf][0][0]);
        cp_async_cg_16(dst + tid, tbase + off0);
        cp_async_cg_16(dst + tid + 128, tbase + off1);
        if (tid < 32) cp_async_cg_16(dst + tid + 256, tbase + off2);
        cp_async_commit();
    };

    float d[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    uint32_t xregs[16];
    issue_up_tile(0, 0, 0);
    load_x_f16_regs(xregs, xrow, c_loc);

#pragma unroll 1
    for (int it = 0; it < UP_ITERS; ++it) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int cur = ti & 1;
            const int nxt = cur ^ 1;
            cp_async_wait_0();
            __syncthreads();
            if (ti + 1 < 4) {
                issue_up_tile(nxt, it, ti + 1);
            } else if (it + 1 < UP_ITERS) {
                issue_up_tile(nxt, it + 1, 0);
            }
            const BarbatosChunkNvfp4 cur_r0 = load_chunk_smem_nvfp4(sm.s_w[cur][smem_r0], c_loc);
            const BarbatosChunkNvfp4 cur_r1 = load_chunk_smem_nvfp4(sm.s_w[cur][smem_r1], c_loc);
            mma_nvfp4_with_x_interleaved(cur_r0, cur_r1, xregs, d[ti]);
        }
        if (it + 1 < UP_ITERS) {
            load_x_f16_regs(xregs, xrow, 4 * (warp + (it + 1) * UP_WARPS) + t);
        }
    }
    __syncthreads();

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int v = 0; v < 4; ++v) sm.red[ti][warp][lane][v] = d[ti][v];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    const int tile = tile_base + warp;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < UP_WARPS; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += sm.red[warp][ww][lane][v];
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) s[v] *= factor;
    const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
    const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
    const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
    const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
    if ((g & 1) == 0) {
        const int p0 = tile * 8 + (g >> 1);
        const int p1 = p0 + 4;
        const int s0 = (p0 & ~15) + ((p0 & 7) << 1) + ((p0 >> 3) & 1);
        const int s1 = (p1 & ~15) + ((p1 & 7) << 1) + ((p1 >> 3) & 1);
        const int n0 = 2 * t;
        const int n1 = 2 * t + 1;
        auto swiglu_f16 = [&](float gv, float uv) -> __half {
            float g_act = (gate_softcap > 0.f)
                ? (gate_softcap * fast_tanh(gv / gate_softcap) * sigmoidf_(gv))
                : (gv * sigmoidf_(gv));
            float u_act = (up_softcap > 0.f) ? (up_softcap * fast_tanh(uv / up_softcap)) : uv;
            float val = g_act * u_act;
            return __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
        };
        if (n0 < cnt) {
            const size_t base = (size_t)s_pairs[n0] * I;
            out[base + s0] = swiglu_f16(s[0], u0);
            out[base + s1] = swiglu_f16(s[2], u2);
        }
        if (n1 < cnt) {
            const size_t base = (size_t)s_pairs[n1] * I;
            out[base + s0] = swiglu_f16(s[1], u1);
            out[base + s1] = swiglu_f16(s[3], u3);
        }
    }
}

// Grid: ((2048 / 16) / 4 = 32, max_groups), Block: 128 (4 warps, 4 tiles = 64 output rows/CTA).
// Coalesced 128-bit cp.async.cg double-buffered SMEM + interleaved FP4->FP16 decode + TC MMA!
template <int H, int I>
__global__ void __launch_bounds__((I / 128) * 32, 6)
moe_down_nvfp4_vec_grouped_kernel(
    const __half* __restrict__ act,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t k
) {
    constexpr int DOWN_WARPS = I / 128;
    constexpr size_t GU_ROW_B = (size_t)(H / 64) * 36;
    constexpr size_t D_ROW_B = (size_t)(I / 64) * 36;
    constexpr size_t DOWN_OFF = 2 * (size_t)I * GU_ROW_B;
    constexpr size_t TAIL_OFF = DOWN_OFF + (size_t)H * D_ROW_B;

    const int grp_idx = blockIdx.y;
    if (grp_idx >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ union {
        __align__(16) uint8_t s_w[2][16][D_ROW_B];
        float red[4][DOWN_WARPS][32][4];
    } sm;
    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];
    __shared__ float s_wts[8];

    const int tid = threadIdx.x;
    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[grp_idx]);
    if (tid < cnt) {
        const int p = barbatos_pdl_load_settled_i32(&meta->grp_pairs[grp_idx][tid]);
        s_pairs[tid] = p;
        s_rows[tid] = p / k;
        s_wts[tid] = __ldg(&expert_weights[p]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile_base = blockIdx.x * 4;
    const int c = 4 * warp + t;

    const int e = barbatos_pdl_load_settled_i32(&meta->grp_exp[grp_idx]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const uint8_t* dbase = blob + DOWN_OFF;

    auto issue_down_tile = [&](int buf, int ti) {
        const uint4* src = reinterpret_cast<const uint4*>(dbase + (size_t)((tile_base + ti) * 16) * D_ROW_B);
        uint4* dst = reinterpret_cast<uint4*>(&sm.s_w[buf][0][0]);
        cp_async_cg_16(dst + tid, src + tid);
        cp_async_cg_16(dst + tid + 128, src + tid + 128);
        if (tid < 32) cp_async_cg_16(dst + tid + 256, src + tid + 256);
        cp_async_commit();
    };

    issue_down_tile(0, 0);

    barbatos_pdl_wait();
    const __half* act_coh = barbatos_pdl_coherent(act);
    uint32_t xregs[16];
    const __half* arow = (g < cnt) ? (act_coh + (size_t)s_pairs[g] * I) : nullptr;
    load_x_f16_regs(xregs, arow, c);

    float d[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        cp_async_wait_0();
        __syncthreads();
        if (ti + 1 < 4) issue_down_tile(nxt, ti + 1);
        const BarbatosChunkNvfp4 cur_r0 = load_chunk_smem_nvfp4(sm.s_w[cur][g], c);
        const BarbatosChunkNvfp4 cur_r1 = load_chunk_smem_nvfp4(sm.s_w[cur][g + 8], c);
        mma_nvfp4_with_x_interleaved(cur_r0, cur_r1, xregs, d[ti]);
    }
    __syncthreads();

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int v = 0; v < 4; ++v) sm.red[ti][warp][lane][v] = d[ti][v];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    const float wf = __ldg(&reinterpret_cast<const float*>(blob + TAIL_OFF)[2]);
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ww = 0; ww < DOWN_WARPS; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += sm.red[warp][ww][lane][v];
    }
    const float s0_hi = __shfl_xor_sync(0xffffffffu, s[0], 4);
    const float s1_hi = __shfl_xor_sync(0xffffffffu, s[1], 4);
    const float s2_hi = __shfl_xor_sync(0xffffffffu, s[2], 4);
    const float s3_hi = __shfl_xor_sync(0xffffffffu, s[3], 4);
    if ((g & 1) == 0) {
        const int n0 = 2 * t;
        const int n1 = 2 * t + 1;
        const int ch0 = (tile_base + warp) * 16 + g;
        const int ch1 = ch0 + 8;
        if (n0 < cnt) {
            const float w0 = wf * s_wts[n0];
            float* dst = out_f32 + (size_t)s_rows[n0] * H;
            atomic_add_f32x2(&dst[ch0], s[0] * w0, s0_hi * w0);
            atomic_add_f32x2(&dst[ch1], s[2] * w0, s2_hi * w0);
        }
        if (n1 < cnt) {
            const float w1 = wf * s_wts[n1];
            float* dst = out_f32 + (size_t)s_rows[n1] * H;
            atomic_add_f32x2(&dst[ch0], s[1] * w1, s1_hi * w1);
            atomic_add_f32x2(&dst[ch1], s[3] * w1, s3_hi * w1);
        }
    }
}

// ---- Coalesced LDG.128 (uint4) + L1::no_allocate Grouped Q8_0 Coda MoE (rows=2..64, H=2048, I=512) ----
// Every Q8_0 row is a multiple of 32 bytes (H=2048 -> 2176B = 4x544B; I=512 -> 544B = 34x16B), so one warp
// streams 16 contiguous Q8_0 blocks (544B) via 1.06 coalesced 128-bit non-allocating loads into SMEM while
// keeping x_q8/h_q8 hot in L1/SMEM, and Stage 1 fuses SwiGLU + Q8_1 quantization directly into h_q8!
struct CompactQ8_1 {
    int32_t qs[8];
    float d;
};

template <int CNT>
__device__ __forceinline__ void q8_vec_gu_row(
    const uint8_t* __restrict__ gr,
    const uint8_t* __restrict__ ur,
    const SmemQ8_1* __restrict__ x_q8,
    const int32_t* s_rows,
    uint8_t* s_w,
    int lane,
    float gate_softcap,
    float up_softcap,
    float (&s_swiglu)[8][33],
    int out_ch
) {
    const int sub_blk = lane >> 3; // 0..3
    const int sub_w = lane & 7;    // 0..7
    float ag[CNT], au[CNT];
#pragma unroll
    for (int i = 0; i < CNT; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    uint4* dst4 = reinterpret_cast<uint4*>(s_w);
    // 64 Q8_0 blocks = 4 chunks of 16 blocks (544B = 34 uint4s each)
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const int b_base = ch * 16;
        // Stream 16 gate blocks (544B) with coalesced LDG.128 (L1::no_allocate keeps x_q8 pinned in L1!)
        const uint4* gsrc = reinterpret_cast<const uint4*>(gr + (size_t)ch * 544);
        dst4[lane] = barbatos_ld_stream_u4(gsrc + lane);
        if (lane < 2) dst4[32 + lane] = barbatos_ld_stream_u4(gsrc + 32 + lane);
        __syncwarp();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lb = p * 4 + sub_blk;
            const int gb = b_base + lb;
            const uint8_t* blk = s_w + lb * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            const float df = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const SmemQ8_1& xb = x_q8[(size_t)s_rows[i] * 64 + gb];
                ag[i] = fmaf(df * xb.d, (float)__dp4a(w4, xb.qs[sub_w], 0), ag[i]);
            }
        }
        __syncwarp();
        // Stream 16 up blocks (544B) reusing the exact same L1-hot x_q8 chunk!
        const uint4* usrc = reinterpret_cast<const uint4*>(ur + (size_t)ch * 544);
        dst4[lane] = barbatos_ld_stream_u4(usrc + lane);
        if (lane < 2) dst4[32 + lane] = barbatos_ld_stream_u4(usrc + 32 + lane);
        __syncwarp();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int lb = p * 4 + sub_blk;
            const int gb = b_base + lb;
            const uint8_t* blk = s_w + lb * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            const float df = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const SmemQ8_1& xb = x_q8[(size_t)s_rows[i] * 64 + gb];
                au[i] = fmaf(df * xb.d, (float)__dp4a(w4, xb.qs[sub_w], 0), au[i]);
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < CNT; ++i) {
        const float gv = warp_sum(ag[i]);
        const float uv = warp_sum(au[i]);
        if (lane == 0) {
            s_swiglu[i][out_ch] = swiglu_softcap_f32(gv, uv, gate_softcap, up_softcap);
        }
    }
}

__global__ void __launch_bounds__(128, 4)
moe_gate_up_swiglu_q8_vec_grouped_kernel(
    const SmemQ8_1* __restrict__ x_q8,
    const MoeGroupMeta* __restrict__ meta,
    const uint64_t* __restrict__ expert_ptrs,
    SmemQ8_1* __restrict__ h_q8,
    int32_t k,
    float gate_softcap,
    float up_softcap
) {
    constexpr size_t ROW_B = 64 * 34; // 2176B (128B aligned)
    constexpr size_t GU_B = 512 * ROW_B;

    const int grp_idx = blockIdx.y;
    barbatos_pdl_wait();
    if (grp_idx >= meta->n_groups) return;

    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];
    __shared__ __align__(16) uint8_t s_w[4][544];
    __shared__ float s_swiglu[8][33];

    const int cnt = meta->grp_cnt[grp_idx];
    if (threadIdx.x < cnt) {
        const int p = meta->grp_pairs[grp_idx][threadIdx.x];
        s_pairs[threadIdx.x] = p;
        s_rows[threadIdx.x] = p / k;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x; // 0..15 -> 32 output channels = 1 Q8_1 block
    const int e = meta->grp_exp[grp_idx];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    uint8_t* my_sw = s_w[warp];

    for (int r = 0; r < 8; ++r) {
        const int out_ch = warp * 8 + r;
        const int j = blk * 32 + out_ch;
        const uint8_t* gr = blob + (size_t)j * ROW_B;
        const uint8_t* ur = blob + GU_B + (size_t)j * ROW_B;
        switch (cnt) {
            case 1: q8_vec_gu_row<1>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 2: q8_vec_gu_row<2>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 3: q8_vec_gu_row<3>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 4: q8_vec_gu_row<4>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 5: q8_vec_gu_row<5>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 6: q8_vec_gu_row<6>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            case 7: q8_vec_gu_row<7>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
            default: q8_vec_gu_row<8>(gr, ur, x_q8, s_rows, my_sw, lane, gate_softcap, up_softcap, s_swiglu, out_ch); break;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();

    // Fused in-warp Q8_1 quantization directly into h_q8 (0 extra launch, 0 scratch_gu traffic!)
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int n = warp + step * 4;
        if (n < cnt) {
            const float v = s_swiglu[n][lane];
            const float amax = warp_max(fabsf(v));
            const float d = amax / 127.0f;
            const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
            int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
            int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            SmemQ8_1* dst = &h_q8[(size_t)s_pairs[n] * 16 + blk];
            if ((lane & 3) == 0) {
                dst->qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
            if (lane == 0) dst->d = d;
        }
    }
}

template <int CNT>
__device__ __forceinline__ void q8_vec_down_8rows(
    const uint8_t* __restrict__ d_base,
    const CompactQ8_1 (&s_hq8)[8][16],
    const int32_t* s_rows,
    const float* s_wts,
    uint8_t* s_w,
    int lane,
    int c_base,
    float* __restrict__ out_f32
) {
    const int sub_blk = lane >> 3; // 0..3
    const int sub_w = lane & 7;    // 0..7
    uint4* dst4 = reinterpret_cast<uint4*>(s_w);

    float prev_v[CNT];
    for (int r = 0; r < 8; ++r) {
        const uint4* dsrc = reinterpret_cast<const uint4*>(d_base + (size_t)r * 544);
        dst4[lane] = barbatos_ld_stream_u4(dsrc + lane);
        if (lane < 2) dst4[32 + lane] = barbatos_ld_stream_u4(dsrc + 32 + lane);
        __syncwarp();

        float acc[CNT];
#pragma unroll
        for (int i = 0; i < CNT; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int b = p * 4 + sub_blk;
            const uint8_t* blk = s_w + b * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            const float df = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
#pragma unroll
            for (int i = 0; i < CNT; ++i) {
                const CompactQ8_1& hb = s_hq8[i][b];
                acc[i] = fmaf(df * hb.d, (float)__dp4a(w4, hb.qs[sub_w], 0), acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < CNT; ++i) {
            const float v = warp_sum(acc[i]);
            if ((r & 1) == 0) {
                prev_v[i] = v;
            } else if (lane == 0) {
                atomic_add_f32x2(
                    &out_f32[(size_t)s_rows[i] * 2048 + c_base + r - 1],
                    s_wts[i] * prev_v[i],
                    s_wts[i] * v
                );
            }
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128, 6)
moe_down_sum_q8_vec_grouped_kernel(
    const SmemQ8_1* __restrict__ h_q8,
    const MoeGroupMeta* __restrict__ meta,
    const float* __restrict__ expert_weights,
    const uint64_t* __restrict__ expert_ptrs,
    float* __restrict__ out_f32,
    int32_t k
) {
    constexpr size_t GU_ROW_B = 64 * 34;
    constexpr size_t D_ROW_B = 16 * 34; // 544B (32B aligned)
    constexpr size_t DOWN_OFF = 2 * 512 * GU_ROW_B;

    const int grp_idx = blockIdx.y;
    if (grp_idx >= barbatos_pdl_load_settled_i32(&meta->n_groups)) return;

    __shared__ int32_t s_rows[8];
    __shared__ int32_t s_pairs[8];
    __shared__ float s_wts[8];
    __shared__ CompactQ8_1 s_hq8[8][16];
    __shared__ __align__(16) uint8_t s_w[4][544];

    const int cnt = barbatos_pdl_load_settled_i32(&meta->grp_cnt[grp_idx]);
    if (threadIdx.x < cnt) {
        const int p = barbatos_pdl_load_settled_i32(&meta->grp_pairs[grp_idx][threadIdx.x]);
        s_pairs[threadIdx.x] = p;
        s_rows[threadIdx.x] = p / k;
        s_wts[threadIdx.x] = __ldg(&expert_weights[p]);
    }
    __syncthreads();

    barbatos_pdl_wait();
    // Cooperatively load ALL cnt x 16 Q8_1 blocks of h_q8 into SMEM ONCE for all 32 output rows!
    const int total_blks = cnt * 16;
    for (int idx = threadIdx.x; idx < total_blks; idx += 128) {
        const int i = idx >> 4;
        const int b = idx & 15;
        const SmemQ8_1& src = h_q8[(size_t)s_pairs[i] * 16 + b];
#pragma unroll
        for (int w = 0; w < 8; ++w) s_hq8[i][b].qs[w] = src.qs[w];
        s_hq8[i][b].d = src.d;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c_base = blockIdx.x * 32 + warp * 8;
    const int e = barbatos_pdl_load_settled_i32(&meta->grp_exp[grp_idx]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[e]);
    const uint8_t* d_base = blob + DOWN_OFF + (size_t)c_base * D_ROW_B;

    switch (cnt) {
        case 1: q8_vec_down_8rows<1>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 2: q8_vec_down_8rows<2>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 3: q8_vec_down_8rows<3>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 4: q8_vec_down_8rows<4>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 5: q8_vec_down_8rows<5>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 6: q8_vec_down_8rows<6>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        case 7: q8_vec_down_8rows<7>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
        default: q8_vec_down_8rows<8>(d_base, s_hq8, s_rows, s_wts, s_w[warp], lane, c_base, out_f32); break;
    }
    barbatos_pdl_launch_dependents();
}

// ============================================================================
// Wave 3: Fused 1-Launch MoE Router BF16 GEMM + Top-8 Softmax + Grouped Prep
//   (rows = 1..=64, H = 2048, E = 256, k = 8, Blackwell SM 12.0 PDL-enabled)
//
// Eliminates 2 kernel launches/layer (-80 launches/step across 40 layers):
//   Before: bf16_gemm -> moe_route_softmax -> moe_prep_nvfp4_grouped (or cast_f32_to_f16)
//   After : 1-launch fused router + top8_softmax + x_pack + out_zero + MoeGroupMeta!
//
// Uses 2-level grid arrival atomics (100% CUDA Graph safe, self-resetting via atomicExch,
// L2-coherent ld.global.cg cross-CTA reads, zero cudaLaunchCooperativeKernel overhead).
// ============================================================================

__device__ uint32_t g_moe_router_tile_done[8];
__device__ uint32_t g_moe_router_all_done;

__device__ __forceinline__ float moe_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t moe_ld_cg_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t moe_u32_from_bf162(__nv_bfloat162 v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ float moe_bf16_u16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t moe_router_cvt_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out;
    asm("{ .reg .b8 __$mr_t; cvt.rn.satfinite.e2m1x2.f32 __$mr_t, %2, %1; mov.b16 %0, {__$mr_t, 0}; }"
        : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    auto enc = [](float x) -> uint32_t {
        const uint32_t s = (x < 0.0f) ? 8u : 0u;
        const float ax = fminf(fabsf(x), 6.0f);
        uint32_t c;
        if (ax < 0.25f) c = 0u;
        else if (ax < 0.75f) c = 1u;
        else if (ax < 1.25f) c = 2u;
        else if (ax < 1.75f) c = 3u;
        else if (ax < 2.5f) c = 4u;
        else if (ax < 3.5f) c = 5u;
        else if (ax < 5.0f) c = 6u;
        else c = 7u;
        return s | c;
    };
    return (uint16_t)((enc(lo) & 0xFu) | ((enc(hi) & 0xFu) << 4));
#endif
}

__device__ __forceinline__ uint32_t moe_router_cvt_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return (uint32_t)out;
#else
    auto enc = [](float x) -> uint32_t {
        if (!(x > 0.0f)) return 0u;
        if (x >= 448.0f) return 0x7Eu;
        int exp = 0;
        const float frac = frexpf(x, &exp);
        int e = (exp - 1) + 7;
        float m = (frac * 2.0f - 1.0f) * 8.0f;
        if (e <= 0) return (uint32_t)fminf(fmaxf(x * 512.0f + 0.5f, 0.0f), 7.0f);
        uint32_t mant = (uint32_t)(m + 0.5f);
        if (mant >= 8u) { mant = 0u; e += 1; }
        if (e >= 15) return 0x7Eu;
        return ((uint32_t)e << 3) | mant;
    };
    return enc(lo) | (enc(hi) << 8);
#endif
}

__device__ __forceinline__ float moe_router_e4m3_to_f32(uint32_t b) {
    const uint32_t exp = (b >> 3) & 15u;
    const uint32_t mant = b & 7u;
    if (exp == 0u) return (float)mant * (1.0f / 512.0f);
    if (exp == 15u && mant == 7u) return 448.0f;
    return (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, (int)exp - 7);
}

// Pack 1 row of x_f32 (dim=2048) into split-8 paired __half2 + zero out_zero[r] (256 threads).
// Slice-parallel x_f32 -> split-8 __half2 pack + out_zero across `n_slices` CTAs (zero stragglers!).
__device__ __forceinline__ void moe_pack_row_h2_and_zero_slice(
    const float* __restrict__ x_f32,
    __half2* __restrict__ x_h2,
    float* __restrict__ out_zero,
    int32_t r,
    int32_t dim,
    int slice_id,
    int n_slices,
    int tid
) {
    const int n_blocks = dim >> 6;
    const int total_h2 = n_blocks * 32;
    const float* sr = x_f32 + (size_t)r * dim;
    if (x_h2) {
        const int per_slice = total_h2 / n_slices;
        const int idx0 = slice_id * per_slice;
        const int idx1 = (slice_id + 1 == n_slices) ? total_h2 : (idx0 + per_slice);
        __half2* dr = x_h2 + (size_t)r * total_h2;
        for (int idx = idx0 + tid; idx < idx1; idx += 256) {
            const int b = idx >> 5;
            const int s = (idx >> 3) & 3;
            const int u = idx & 7;
            const int base = (b << 6) + (s << 4) + u;
            dr[idx] = floats2half2_clamped(sr[base], sr[base + 8]);
        }
    }
    if (out_zero) {
        const int n4 = dim >> 2;
        const int per_slice4 = n4 / n_slices;
        const int i0 = slice_id * per_slice4;
        const int i1 = (slice_id + 1 == n_slices) ? n4 : (i0 + per_slice4);
        float4* o4 = reinterpret_cast<float4*>(out_zero + (size_t)r * dim);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = i0 + tid; i < i1; i += 256) {
            o4[i] = z4;
        }
    }
}

// Pack 1 row of x_f32 (dim=2048) into split-half 36B NVFP4 + x_scale + zero out_zero[r] (256 threads).
__device__ __forceinline__ void moe_pack_row_mxf4_and_zero_256(
    const float* __restrict__ x_f32,
    uint8_t* __restrict__ x_nvfp4,
    float* __restrict__ x_scale,
    float* __restrict__ out_zero,
    int32_t r,
    int32_t dim,
    int tid,
    float* s_wmax
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = x_f32 + (size_t)r * dim;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int n4 = dim >> 2;
    float4* o4 = out_zero ? reinterpret_cast<float4*>(out_zero + (size_t)r * dim) : nullptr;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float local_max = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        const float4 v4 = row4[i];
        if (o4) o4[i] = z4;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w))));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_wmax[0] = v;
    }
    __syncthreads();

    const float row_max = s_wmax[0];
    const float row_scale = (row_max > 1e-30f) ? (row_max / (6.0f * 448.0f)) : 1.0f;
    if (tid == 0) x_scale[r] = row_scale;

    const int n_blocks = dim >> 6;
    const int n_sub = dim >> 4;
    for (int sb = tid; sb < n_sub; sb += 256) {
        const int blk = sb >> 2;
        const int s = sb & 3;
        const float4* p4 = reinterpret_cast<const float4*>(row + (size_t)blk * 64 + s * 16);
        const float4 q0 = p4[0], q1 = p4[1], q2 = p4[2], q3 = p4[3];
        const float v[16] = {
            q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
            q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w
        };
        float smax = fmaxf(
            fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
            fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w)))
        );
        smax = fmaxf(smax, fmaxf(
            fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q2.z), fabsf(q2.w))),
            fmaxf(fmaxf(fabsf(q3.x), fabsf(q3.y)), fmaxf(fabsf(q3.z), fabsf(q3.w)))
        ));
        uint8_t sbyte = 0;
        uint64_t packed = 0;
        if (smax > 0.0f) {
            float s_raw = smax / (row_scale * 6.0f);
            if (s_raw > 448.0f) s_raw = 448.0f;
            sbyte = (uint8_t)(moe_router_cvt_e4m3x2(s_raw, 0.0f) & 0xFFu);
            const float s_dec = moe_router_e4m3_to_f32(sbyte);
            if (s_dec > 0.0f) {
                const float inv = 1.0f / (row_scale * s_dec);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint16_t pair = moe_router_cvt_e2m1x2(v[b] * inv, v[b + 8] * inv);
                    packed |= ((uint64_t)(pair & 0xFFu)) << (b * 8);
                }
            } else {
                sbyte = 0;
            }
        }
        uint8_t* ob = x_nvfp4 + ((size_t)r * n_blocks + blk) * 36;
        ob[s] = sbyte;
        *reinterpret_cast<uint32_t*>(ob + 4 + s * 8) = (uint32_t)(packed & 0xFFFFFFFFu);
        *reinterpret_cast<uint32_t*>(ob + 8 + s * 8) = (uint32_t)(packed >> 32);
    }
}

// Warp-parallel softmax + top-8 selection matching moe_route_softmax_kernel bit-for-bit,
// using L2-coherent ld.global.cg loads so cross-CTA writes from the same grid are visible.
__device__ __forceinline__ void moe_warp_top8_softmax_cg(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t r,
    int32_t n_expert,
    int32_t k,
    int lane
) {
    float vals[8];
    int n_local = 0;
    float lmax = -INFINITY;
    for (int e = lane; e < n_expert; e += 32) {
        const float v = moe_ld_cg_f32(logits + (size_t)r * n_expert + e);
        vals[n_local++] = v;
        lmax = fmaxf(lmax, v);
    }
    const float gmax = warp_max(lmax);

    float lsum = 0.0f;
    for (int i = 0; i < n_local; ++i) {
        const float ex = __expf(vals[i] - gmax);
        vals[i] = ex;
        lsum += ex;
    }
    const float inv_z = 1.0f / fmaxf(warp_sum(lsum), 1e-20f);
    for (int i = 0; i < n_local; ++i) {
        vals[i] *= inv_z;
    }

    int32_t ids[8];
    float ws[8];
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        int best_slot = -1;
        for (int i = 0; i < n_local; ++i) {
            if (vals[i] > best_val) {
                best_val = vals[i];
                best_idx = lane + i * 32;
                best_slot = i;
            }
        }
        float cur_val = best_val;
        int cur_idx = best_idx;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cur_val, m);
            const int oi = __shfl_xor_sync(0xffffffffu, cur_idx, m);
            if (ov > cur_val || (ov == cur_val && oi < cur_idx)) {
                cur_val = ov;
                cur_idx = oi;
            }
        }
        if (best_idx == cur_idx && best_slot >= 0) {
            vals[best_slot] = -INFINITY;
        }
        if (lane == 0) {
            ids[j] = (cur_idx >= 0 && cur_idx < n_expert) ? cur_idx : 0;
            ws[j] = cur_val;
            wsum += cur_val;
        }
    }
    if (lane == 0) {
        const float inv = (wsum > 1e-20f) ? (1.0f / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[(size_t)r * k + j] = ids[j];
            out_weights[(size_t)r * k + j] = ws[j] * inv;
        }
    }
}

// Zero-spill O(total_pairs/256) SMEM histogram + warp-scan expert grouping into MoeGroupMeta.
struct MoeGroupSmem {
    int32_t ids[512];
    uint32_t cnt[256];
    uint32_t off[256];
    uint16_t list[512];
    int32_t wcnt[8];
    int32_t wgrp[8];
};

__device__ __forceinline__ void moe_group_meta_256_cg(
    const int32_t* __restrict__ out_ids,
    int32_t total_pairs,
    int32_t max_cnt,
    MoeGroupMeta* __restrict__ meta,
    MoeGroupSmem& gs,
    int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    gs.cnt[tid] = 0u;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int32_t e = moe_ld_cg_i32(out_ids + p);
        gs.ids[p] = e;
        if ((uint32_t)e < 256u) {
            atomicAdd(&gs.cnt[e], 1u);
        }
    }
    __syncthreads();

    const int c_e = (int)gs.cnt[tid];
    const int g_e = (c_e > 0) ? ((c_e + max_cnt - 1) / max_cnt) : 0;
    int c_inc = c_e;
    int g_inc = g_e;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int cv = __shfl_up_sync(0xffffffffu, c_inc, off);
        const int gv = __shfl_up_sync(0xffffffffu, g_inc, off);
        if (lane >= off) {
            c_inc += cv;
            g_inc += gv;
        }
    }
    if (lane == 31) {
        gs.wcnt[warp] = c_inc;
        gs.wgrp[warp] = g_inc;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? gs.wcnt[lane] : 0;
        int wg = (lane < 8) ? gs.wgrp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int wcv = __shfl_up_sync(0xffffffffu, wc, off);
            const int wgv = __shfl_up_sync(0xffffffffu, wg, off);
            if (lane >= off && lane < 8) {
                wc += wcv;
                wg += wgv;
            }
        }
        if (lane < 8) {
            const int oc = gs.wcnt[lane];
            const int og = gs.wgrp[lane];
            gs.wcnt[lane] = wc - oc;
            gs.wgrp[lane] = wg - og;
            if (lane == 7) {
                meta->n_groups = (wg < 320) ? wg : 320;
            }
        }
    }
    __syncthreads();

    const int p_off0 = gs.wcnt[warp] + (c_inc - c_e);
    const int g_off0 = gs.wgrp[warp] + (g_inc - g_e);
    gs.off[tid] = (uint32_t)p_off0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int32_t e = gs.ids[p];
        if ((uint32_t)e < 256u) {
            const uint32_t pos = atomicAdd(&gs.off[e], 1u);
            gs.list[pos] = (uint16_t)p;
        }
    }
    __syncthreads();

    if (c_e > 0) {
        int rem = c_e;
        int cur = p_off0;
        int g = g_off0;
        while (rem > 0 && g < 320) {
            const int take = (rem < max_cnt) ? rem : max_cnt;
            meta->grp_exp[g] = tid;
            meta->grp_cnt[g] = take;
            for (int u = 0; u < take; ++u) {
                meta->grp_pairs[g][u] = (int32_t)gs.list[cur + u];
            }
            cur += take;
            rem -= take;
            ++g;
        }
    }
    __syncthreads();
    if (tid == 0) __threadfence();
    __syncthreads();
}

// Small-M (rows = 1..=3, H = 2048, E = 256, k = 8) fused 1-launch router + top8_softmax + prep:
// Grid: (128), Block: (256) -> 2 experts/CTA x 4 warps/expert split-K FP32 FMA (saturates 128 SMs on Blackwell!).
// All 128 CTAs pack x_f32 and zero out_zero in parallel; last CTA runs top8_softmax (+ MoeGroupMeta if rows>=2).
__global__ void __launch_bounds__(256) moe_router_top8_prep_small_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ router_logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_zero,
    void* __restrict__ x_packed_dst,
    float* __restrict__ x_scale_dst,
    MoeGroupMeta* __restrict__ meta,
    int32_t rows,
    int32_t n_embd,
    int32_t n_expert,
    int32_t k,
    int32_t prep_mode,
    int32_t max_cnt
) {
    __shared__ union {
        float s_part[2][4][3];
        float s_wmax[8];
        MoeGroupSmem grp;
    } sm;
    __shared__ int s_is_last;

    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    barbatos_pdl_wait();
    const float* x_coh = barbatos_pdl_coherent(x_f32);

    // 2 experts per CTA (4 warps per expert split-K across n_embd -> 128 CTAs saturate Blackwell SMs!)
    const int e_local = warp >> 2;      // 0..1
    const int k_part = warp & 3;        // 0..3
    const int exp_id = bx * 2 + e_local;

    if (exp_id < n_expert) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + (size_t)exp_id * n_embd);
        const int n8 = n_embd >> 3;
        const int i_start = (n8 * k_part) >> 2;
        const int i_end = (n8 * (k_part + 1)) >> 2;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        const float4* xv0 = reinterpret_cast<const float4*>(x_coh);
        const float4* xv1 = (rows > 1) ? reinterpret_cast<const float4*>(x_coh + (size_t)n_embd) : nullptr;
        const float4* xv2 = (rows > 2) ? reinterpret_cast<const float4*>(x_coh + (size_t)2 * n_embd) : nullptr;

        for (int i = i_start + lane; i < i_end; i += 32) {
            const uint4 w4 = __ldg(&wv[i]);
            const float w0 = moe_bf16_u16_to_f32((uint16_t)(w4.x & 0xFFFFu));
            const float w1 = moe_bf16_u16_to_f32((uint16_t)(w4.x >> 16));
            const float w2 = moe_bf16_u16_to_f32((uint16_t)(w4.y & 0xFFFFu));
            const float w3 = moe_bf16_u16_to_f32((uint16_t)(w4.y >> 16));
            const float w4f = moe_bf16_u16_to_f32((uint16_t)(w4.z & 0xFFFFu));
            const float w5 = moe_bf16_u16_to_f32((uint16_t)(w4.z >> 16));
            const float w6 = moe_bf16_u16_to_f32((uint16_t)(w4.w & 0xFFFFu));
            const float w7 = moe_bf16_u16_to_f32((uint16_t)(w4.w >> 16));

            {
                const float4 x0 = xv0[i * 2];
                const float4 x1 = xv0[i * 2 + 1];
                acc0 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc0))));
                acc0 = fmaf(w4f, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc0))));
            }
            if (xv1) {
                const float4 x0 = xv1[i * 2];
                const float4 x1 = xv1[i * 2 + 1];
                acc1 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc1))));
                acc1 = fmaf(w4f, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc1))));
            }
            if (xv2) {
                const float4 x0 = xv2[i * 2];
                const float4 x1 = xv2[i * 2 + 1];
                acc2 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc2))));
                acc2 = fmaf(w4f, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc2))));
            }
        }
        acc0 = warp_sum(acc0);
        if (rows > 1) acc1 = warp_sum(acc1);
        if (rows > 2) acc2 = warp_sum(acc2);
        if (lane == 0) {
            sm.s_part[e_local][k_part][0] = acc0;
            if (rows > 1) sm.s_part[e_local][k_part][1] = acc1;
            if (rows > 2) sm.s_part[e_local][k_part][2] = acc2;
        }
    }
    __syncthreads();

    if (tid < 2 && (bx * 2 + tid) < n_expert) {
        const int e = bx * 2 + tid;
        router_logits[e] = (sm.s_part[tid][0][0] + sm.s_part[tid][1][0])
                         + (sm.s_part[tid][2][0] + sm.s_part[tid][3][0]);
        if (rows > 1) {
            router_logits[n_expert + e] = (sm.s_part[tid][0][1] + sm.s_part[tid][1][1])
                                        + (sm.s_part[tid][2][1] + sm.s_part[tid][3][1]);
        }
        if (rows > 2) {
            router_logits[2 * n_expert + e] = (sm.s_part[tid][0][2] + sm.s_part[tid][1][2])
                                            + (sm.s_part[tid][2][2] + sm.s_part[tid][3][2]);
        }
    }
    __syncthreads();

    // Pack x_f32 and zero out_zero in parallel across CTAs (slice-parallel for h2, row-parallel for mxf4)!
    if (prep_mode == 2 && x_packed_dst && x_scale_dst) {
        if (bx < rows) {
            moe_pack_row_mxf4_and_zero_256(
                x_coh, static_cast<uint8_t*>(x_packed_dst), x_scale_dst, out_zero, bx, n_embd, tid, sm.s_wmax);
        }
    } else if (x_packed_dst || out_zero) {
        for (int r = 0; r < rows; ++r) {
            moe_pack_row_h2_and_zero_slice(
                x_coh, static_cast<__half2*>(x_packed_dst), out_zero, r, n_embd, bx, (int)gridDim.x, tid);
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&g_moe_router_all_done, 1u);
        s_is_last = (prev == (uint32_t)(gridDim.x - 1)) ? 1 : 0;
        if (s_is_last) {
            atomicExch(&g_moe_router_all_done, 0u);
        }
    }
    __syncthreads();

    if (!s_is_last) {
        barbatos_pdl_launch_dependents();
        return;
    }

    // Last CTA: warps 0..rows-1 run exact top-8 softmax in parallel!
    if (warp < rows) {
        moe_warp_top8_softmax_cg(router_logits, out_ids, out_weights, warp, n_expert, k, lane);
    }
    __syncthreads();

    if (meta && rows >= 2 && prep_mode != 1) {
        if (tid == 0) __threadfence();
        __syncthreads();
        moe_group_meta_256_cg(out_ids, rows * k, max_cnt, meta, sm.grp, tid);
    } else {
        if (tid == 0) __threadfence();
        __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

// Batched (rows = 4..=64, H = 2048, E = 256, k = 8) fused 1-launch BF16 TC router + top8_softmax + prep:
// Grid: (16, (rows + 7) / 8), Block: (256) (SPLIT_K = 8, exact bf16_gemm_rows8_mma_splitk_kernel<8> math!).
// CTAs bx < nr pack x_f32[row_base + bx] and zero out_zero[row_base + bx].
// Level-1 arrival per row-tile `by` runs parallel 8-warp top8_softmax; Level-2 arrival builds MoeGroupMeta!
__global__ void __launch_bounds__(256) moe_router_top8_prep_mma_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ router_logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_zero,
    void* __restrict__ x_packed_dst,
    float* __restrict__ x_scale_dst,
    MoeGroupMeta* __restrict__ meta,
    int32_t rows,
    int32_t n_embd,
    int32_t n_expert,
    int32_t k,
    int32_t prep_mode,
    int32_t max_cnt
) {
    constexpr int SPLIT_K = 8;
    __shared__ union {
        float sm_out[SPLIT_K][16][8];
        float s_wmax[8];
        MoeGroupSmem grp;
    } sm;
    __shared__ int s_is_tile_last;
    __shared__ int s_is_all_last;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int m0 = bx * 16;
    const int row_base = by * 8;
    const int nr = min(8, rows - row_base);

    barbatos_pdl_wait();
    if (m0 >= n_expert || nr <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const float* x_coh = barbatos_pdl_coherent(x_f32);

    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < n_expert);
    const bool v_m1 = (row_m1 < n_expert);
    const bool v_nr = (grp < nr);

    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(w_bf16 + (size_t)(v_m0 ? row_m0 : 0) * n_embd);
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(w_bf16 + (size_t)(v_m1 ? row_m1 : 0) * n_embd);
    const float* xr = x_coh + (size_t)(v_nr ? (row_base + grp) : 0) * n_embd;

    const int n16 = n_embd >> 4;
    const int k_start = (n16 * warp) / SPLIT_K;
    const int k_end = (n16 * (warp + 1)) / SPLIT_K;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    for (int kb = k_start; kb < k_end; ++kb) {
        const int w_off = (kb << 3) + t4;
        const uint32_t a0 = v_m0 ? __ldg(&w0[w_off])     : 0u;
        const uint32_t a1 = v_m1 ? __ldg(&w1[w_off])     : 0u;
        const uint32_t a2 = v_m0 ? __ldg(&w0[w_off + 4]) : 0u;
        const uint32_t a3 = v_m1 ? __ldg(&w1[w_off + 4]) : 0u;

        uint32_t b0 = 0u, b1 = 0u;
        if (v_nr) {
            const int x_off = (kb << 4) + (t4 << 1);
            const float2 xf0 = *reinterpret_cast<const float2*>(xr + x_off);
            const float2 xf1 = *reinterpret_cast<const float2*>(xr + x_off + 8);
            b0 = moe_u32_from_bf162(__floats2bfloat162_rn(xf0.x, xf0.y));
            b1 = moe_u32_from_bf162(__floats2bfloat162_rn(xf1.x, xf1.y));
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
#else
    for (int kb = k_start; kb < k_end; ++kb) {
        const int k0 = kb << 4;
        for (int kk = 0; kk < 16; ++kk) {
            const float wf0 = v_m0 ? moe_bf16_u16_to_f32(w_bf16[(size_t)row_m0 * n_embd + k0 + kk]) : 0.0f;
            const float wf1 = v_m1 ? moe_bf16_u16_to_f32(w_bf16[(size_t)row_m1 * n_embd + k0 + kk]) : 0.0f;
            const int r0i = t4 * 2;
            const int r1i = r0i + 1;
            const float xf0 = (r0i < nr) ? x_coh[(size_t)(row_base + r0i) * n_embd + k0 + kk] : 0.0f;
            const float xf1 = (r1i < nr) ? x_coh[(size_t)(row_base + r1i) * n_embd + k0 + kk] : 0.0f;
            c0 = fmaf(wf0, xf0, c0);
            c1 = fmaf(wf0, xf1, c1);
            c2 = fmaf(wf1, xf0, c2);
            c3 = fmaf(wf1, xf1, c3);
        }
    }
#endif

    const int r0 = t4 * 2;
    const int r1 = r0 + 1;
    if (warp > 0) {
        sm.sm_out[warp][grp][r0] = c0;
        sm.sm_out[warp][grp][r1] = c1;
        sm.sm_out[warp][grp + 8][r0] = c2;
        sm.sm_out[warp][grp + 8][r1] = c3;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            c0 += sm.sm_out[w][grp][r0];
            c1 += sm.sm_out[w][grp][r1];
            c2 += sm.sm_out[w][grp + 8][r0];
            c3 += sm.sm_out[w][grp + 8][r1];
        }
        if (v_m0 && r0 < nr) router_logits[(size_t)(row_base + r0) * n_expert + row_m0] = c0;
        if (v_m0 && r1 < nr) router_logits[(size_t)(row_base + r1) * n_expert + row_m0] = c1;
        if (v_m1 && r0 < nr) router_logits[(size_t)(row_base + r0) * n_expert + row_m1] = c2;
        if (v_m1 && r1 < nr) router_logits[(size_t)(row_base + r1) * n_expert + row_m1] = c3;
    }
    __syncthreads();

    // All 16 CTAs per row-tile `by` pack x_f32 and zero out_zero in parallel (zero stragglers!).
    if (prep_mode == 2 && x_packed_dst && x_scale_dst) {
        if (bx < nr) {
            moe_pack_row_mxf4_and_zero_256(
                x_coh, static_cast<uint8_t*>(x_packed_dst), x_scale_dst, out_zero, row_base + bx, n_embd, tid, sm.s_wmax);
        }
    } else if (x_packed_dst || out_zero) {
        for (int ri = 0; ri < nr; ++ri) {
            moe_pack_row_h2_and_zero_slice(
                x_coh, static_cast<__half2*>(x_packed_dst), out_zero, row_base + ri, n_embd, bx, (int)gridDim.x, tid);
        }
    }
    __syncthreads();

    // Level-1 arrival per row-tile `by` (16 CTAs per `by`).
    if (tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&g_moe_router_tile_done[by], 1u);
        s_is_tile_last = (prev == (uint32_t)(gridDim.x - 1)) ? 1 : 0;
        if (s_is_tile_last) {
            atomicExch(&g_moe_router_tile_done[by], 0u);
        }
    }
    __syncthreads();

    if (!s_is_tile_last) {
        barbatos_pdl_launch_dependents();
        return;
    }

    // Winning CTA of row-tile `by`: all `nr <= 8` warps compute top-8 softmax IN PARALLEL!
    if (warp < nr) {
        moe_warp_top8_softmax_cg(router_logits, out_ids, out_weights, row_base + warp, n_expert, k, lane);
    }
    __syncthreads();

    if (!meta || prep_mode == 1) {
        if (tid == 0) __threadfence();
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    // Level-2 arrival across row-tiles `by` (skip redundant fence/atomic when gridDim.y == 1!).
    if (gridDim.y > 1) {
        if (tid == 0) {
            __threadfence();
            const uint32_t prev = atomicAdd(&g_moe_router_all_done, 1u);
            s_is_all_last = (prev == (uint32_t)(gridDim.y - 1)) ? 1 : 0;
            if (s_is_all_last) {
                atomicExch(&g_moe_router_all_done, 0u);
            }
        }
        __syncthreads();

        if (!s_is_all_last) {
            barbatos_pdl_launch_dependents();
            return;
        }
    }

    // Final CTA: build MoeGroupMeta across all `rows * k` routed pairs!
    moe_group_meta_256_cg(out_ids, rows * k, max_cnt, meta, sm.grp, tid);
    barbatos_pdl_launch_dependents();
}

} // namespace

extern "C" {

void barbatos_set_moe_m_tile(int32_t m_tile) {
    if (m_tile == 32 || m_tile == 64 || m_tile == 128) {
        g_moe_m_tile_override.store(m_tile, std::memory_order_relaxed);
    } else {
        g_moe_m_tile_override.store(0, std::memory_order_relaxed);
    }
}

int32_t barbatos_moe_route_sigmoid(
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
    if (n_expert <= 0 || n_expert > 256 || k <= 0 || k > 16 || k > n_expert) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(moe_route_sigmoid_kernel, dim3(rows), dim3(32), 0, stream,
        logits, bias, out_ids, out_weights, n_expert, k, weight_scale);
}

int32_t barbatos_moe_route_softmax(
    const float* logits,
    int32_t* out_ids,
    float* out_weights,
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    void* stream
) {
    if (rows <= 0) return 0;
    if (n_expert <= 0 || n_expert > 256 || k <= 0 || k > 16 || k > n_expert) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(moe_route_softmax_kernel, dim3(rows), dim3(32), 0, stream,
        logits, out_ids, out_weights, n_expert, k);
}

int32_t barbatos_moe_route_softmax_zero_1row(
    const float* logits,
    int32_t* out_ids,
    float* out_weights,
    float* out_zero,
    int32_t zero_elems,
    int32_t n_expert,
    int32_t k,
    void* stream
) {
    if (n_expert <= 0 || n_expert > 256 || k <= 0 || k > 16 || k > n_expert || zero_elems < 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(moe_route_softmax_zero_1row_kernel, dim3(1), dim3(256), 0, stream,
        logits, out_ids, out_weights, out_zero, zero_elems, n_expert, k);
}

int32_t barbatos_moe_forward_nvfp4_1row_prezeroed(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    if (n_embd <= 0 || n_ff <= 0 || k <= 0 || (n_embd & 63) != 0 || (n_ff & 63) != 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (barbatos_moe_mma_enabled() && k == 8
        && ((n_embd == 2048 && n_ff == 512) || (n_embd == 2304 && n_ff == 1152))) {
        // Reuse scratch_gu (16KB for Qwen4 / 36KB for Inkling) for act_f16 + x_f16!
        uint8_t* base = reinterpret_cast<uint8_t*>(scratch_gu);
        const size_t act_bytes = (size_t)8 * n_ff * sizeof(__half);
        auto* act_f16 = reinterpret_cast<__half*>(base);
        auto* x_f16 = reinterpret_cast<__half*>(base + act_bytes);
        return (int32_t)launch_nvfp4_f16_mma_decode(
            x_f32, expert_ids, expert_weights, expert_ptrs, x_f16, act_f16, out_f32,
            1, n_embd, n_ff, gate_softcap, up_softcap, stream);
    }
    dim3 g1((n_ff + 3) / 4, k);
    cudaError_t err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_kernel, g1, dim3(128), 0, stream,
        x_f32, expert_ids, expert_ptrs, scratch_gu,
        n_embd, n_ff, k, gate_softcap, up_softcap);
    if (err != cudaSuccess) return (int32_t)err;
    dim3 g2((n_embd + 3) / 4, k);
    return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_kernel, g2, dim3(128), 0, stream,
        scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
        n_embd, n_ff, k);
}

extern "C" int32_t barbatos_moe_prefill_fp4_enabled(void);
extern "C" int32_t barbatos_moe_prefill_fp4_decode_enabled(void);
extern "C" int32_t barbatos_moe_prefill_mxf4_f32(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_h_f32,
    float* out_f32,
    void* scratch_aux,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
);
extern "C" int32_t barbatos_moe_prefill_mxf4_prepped_f32(
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* out_f32,
    void* scratch_aux,
    size_t scratch_bytes,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float gate_softcap,
    float up_softcap,
    void* stream
);

int32_t barbatos_moe_forward_overlay(
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    void* scratch_q8_1,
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
    if (n_embd <= 0 || n_ff <= 0 || k <= 0) return (int32_t)cudaErrorInvalidValue;

    if (quant_type == 40) {
        if ((n_embd & 63) != 0 || (n_ff & 63) != 0) return (int32_t)cudaErrorInvalidValue;
        const bool fp4_prefill = rows > 64 && barbatos_moe_prefill_fp4_enabled();
        const bool fp4_batch_decode = rows >= 2 && rows <= 64 && barbatos_moe_prefill_fp4_decode_enabled();
        if (fp4_prefill || fp4_batch_decode) {
            // Opt-in native Blackwell OMMA.SF.16864 (mxf4nvf4) NVFP4 prefill/decode path.
            // Default OFF; BARBATOS_QWEN4_PREFILL_FP4=1 for rows > 64 and
            // BARBATOS_QWEN4_MOE_FP4_DECODE=1 for rows 2..=64 (Weight-in-A grouped OMMA).
            // Falls through on any unsupported shape/budget.
            const size_t aux_budget = (rows <= 64) ? (8u * 1024u * 1024u) : (36u * 1024u * 1024u);
            const int32_t mxf4_rc = barbatos_moe_prefill_mxf4_f32(
                x_f32, expert_ids, expert_weights, expert_ptrs,
                scratch_gu, out_f32, scratch_q8_1, aux_budget,
                rows, n_embd, n_ff, k, gate_softcap, up_softcap, stream);
            if (mxf4_rc == 0) return 0;
        }
        const size_t nv_x_bytes = (size_t)rows * n_embd * sizeof(__half);
        const size_t nv_h_bytes = (size_t)rows * k * n_ff * sizeof(__half);
        if (rows > 64 && rows <= 3584 && k <= 8 && scratch_q8_1 != nullptr
            && nv_x_bytes <= 18u * 1024u * 1024u
            && nv_h_bytes <= 68u * 1024u * 1024u) {
            // Large-Batch SM 12.0 Tensor Core NVFP4 MoE (M_TILE=128 parallel tiles, 2-stage cp.async double buffer!)
            cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
            if (err != cudaSuccess) return (int32_t)err;
            uint8_t* aux = static_cast<uint8_t*>(scratch_q8_1);
            auto* bkt = reinterpret_cast<MoeExpertBuckets*>(aux);
            auto* x_f16 = reinterpret_cast<__half*>(aux + 131072);
            const size_t x_aligned = (nv_x_bytes + 4095u) & ~size_t(4095u);
            auto* h_f16 = reinterpret_cast<__half*>(aux + 131072 + x_aligned);
            const int32_t total_pairs = rows * k;
            const int32_t m_tile_ov = g_moe_m_tile_override.load(std::memory_order_relaxed);
            const int32_t m_tile = (m_tile_ov == 32 || m_tile_ov == 64 || m_tile_ov == 128)
                ? m_tile_ov
                : ((total_pairs <= 4096) ? 32 : (total_pairs <= 8192 ? 64 : 128));
            err = barbatos_launch_pdl(moe_bucket_experts_kernel, dim3(1), dim3(256), 0, stream,
                expert_ids, total_pairs, m_tile, bkt);
            if (err != cudaSuccess) return (int32_t)err;
            const int64_t total_x = (int64_t)rows * n_embd;
            err = barbatos_launch_pdl(cast_f32_to_f16_kernel, dim3((uint32_t)((total_x + 511) / 512)), dim3(256), 0, stream,
                x_f32, x_f16, total_x);
            if (err != cudaSuccess) return (int32_t)err;
            const int32_t raw_tiles = 256 + (total_pairs + m_tile - 1) / m_tile;
            const int32_t max_tiles = raw_tiles < 1024 ? raw_tiles : 1024;

            dim3 g1(n_ff / 64, max_tiles);
            dim3 g2((n_embd + 127) / 128, max_tiles);
            if (m_tile == 32) {
                err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_mma_kernel<32>, g1, dim3(256), 0, stream,
                    x_f16, bkt, expert_ptrs, h_f16, n_embd, n_ff, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;
                return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_mma_kernel<32>, g2, dim3(256), 0, stream,
                    h_f16, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
            } else if (m_tile == 64) {
                err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_mma_kernel<64>, g1, dim3(256), 0, stream,
                    x_f16, bkt, expert_ptrs, h_f16, n_embd, n_ff, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;
                return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_mma_kernel<64>, g2, dim3(256), 0, stream,
                    h_f16, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
            } else {
                err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_mma_kernel<128>, g1, dim3(256), 0, stream,
                    x_f16, bkt, expert_ptrs, h_f16, n_embd, n_ff, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;
                return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_mma_kernel<128>, g2, dim3(256), 0, stream,
                    h_f16, bkt, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
            }
        }
        if (barbatos_moe_mma_enabled() && rows == 1 && k == 8 && scratch_q8_1 != nullptr
            && ((n_embd == 2048 && n_ff == 512) || (n_embd == 2304 && n_ff == 1152))) {
            uint8_t* aux = static_cast<uint8_t*>(scratch_q8_1);
            auto* x_f16 = reinterpret_cast<__half*>(aux);
            const size_t x_aligned = ((size_t)rows * n_embd * sizeof(__half) + 255u) & ~size_t(255u);
            auto* act_f16 = reinterpret_cast<__half*>(aux + x_aligned);
            return (int32_t)launch_nvfp4_f16_mma_decode(
                x_f32, expert_ids, expert_weights, expert_ptrs, x_f16, act_f16, out_f32,
                rows, n_embd, n_ff, gate_softcap, up_softcap, stream);
        }
        if (rows >= 2 && rows <= 64 && k <= 8 && scratch_q8_1 != nullptr) {
            // Fused Prep (group + pack_h2 + zero out_f32 in 1 launch!) + Expert-Grouped Weight-Reuse NVFP4 MoE!
            uint8_t* aux = static_cast<uint8_t*>(scratch_q8_1);
            auto* meta = reinterpret_cast<MoeGroupMeta*>(aux);
            const size_t x_h2_aligned = ((size_t)rows * (n_embd >> 1) * sizeof(__half2) + 4095u) & ~size_t(4095u);
            const size_t meta_aligned = ((sizeof(MoeGroupMeta) + 4095u) & ~size_t(4095u));
            auto* x_h2 = reinterpret_cast<__half2*>(aux + meta_aligned);
            auto* h_h2 = reinterpret_cast<__half2*>(aux + meta_aligned + x_h2_aligned);
            const int32_t total_pairs = rows * k;
            const int32_t max_groups = total_pairs < 320 ? total_pairs : 320;

            if (barbatos_moe_mma_enabled() && rows >= 2 && n_embd == 2048 && n_ff == 512) {
                cudaError_t err = barbatos_launch_pdl(moe_prep_nvfp4_grouped_kernel, dim3(rows + 1), dim3(256), 0, stream,
                    x_f32, x_h2, out_f32, expert_ids, rows, n_embd, total_pairs, 8, meta);
                if (err != cudaSuccess) return (int32_t)err;

                if (rows <= 31 && barbatos_moe_lean_small_enabled()) {
                    dim3 g1((2 * 512 / 16) / 4, max_groups);
                    err = barbatos_launch_pdl(moe_up_nvfp4_vec_grouped_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
                        reinterpret_cast<const __half*>(x_h2), meta, expert_ptrs, reinterpret_cast<__half*>(h_h2),
                        k, gate_softcap, up_softcap);
                    if (err != cudaSuccess) return (int32_t)err;

                    dim3 g2((2048 / 16) / 4, max_groups);
                    return (int32_t)barbatos_launch_pdl(moe_down_nvfp4_vec_grouped_kernel<2048, 512>, g2, dim3(128), 0, stream,
                        reinterpret_cast<const __half*>(h_h2), meta, expert_weights, expert_ptrs, out_f32, k);
                }

                dim3 g1((2 * 512 / 16) / 4, max_groups);
                err = barbatos_launch_pdl(moe_up_nvfp4_f16_mma_grouped_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
                    reinterpret_cast<const __half*>(x_h2), meta, expert_ptrs, reinterpret_cast<__half*>(h_h2),
                    k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;

                dim3 g2((2048 / 16) / 4, max_groups);
                return (int32_t)barbatos_launch_pdl(moe_down_nvfp4_f16_mma_grouped_kernel<2048, 512>, g2, dim3(128), 0, stream,
                    reinterpret_cast<const __half*>(h_h2), meta, expert_weights, expert_ptrs, out_f32, k);
            }

            const bool use_c4 = (rows <= 16);
            const int32_t max_cnt = use_c4 ? 4 : 8;

            cudaError_t err = barbatos_launch_pdl(moe_prep_nvfp4_grouped_kernel, dim3(rows + 1), dim3(256), 0, stream,
                x_f32, x_h2, out_f32, expert_ids, rows, n_embd, total_pairs, max_cnt, meta);
            if (err != cudaSuccess) return (int32_t)err;

            dim3 g1(n_ff / 8, max_groups);
            dim3 g2((n_embd + 3) / 4, max_groups);
            if (use_c4) {
                err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_grouped_c4_kernel, g1, dim3(256), 0, stream,
                    x_h2, meta, expert_ptrs, h_h2, n_embd, n_ff, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;
                if (n_ff == 512 && (n_embd & 15) == 0) {
                    dim3 g2_fast(n_embd / 16, max_groups);
                    return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_grouped_c4_fast512_kernel, g2_fast, dim3(128), 0, stream,
                        h_h2, meta, expert_weights, expert_ptrs, out_f32, n_embd, k);
                }
                return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_grouped_c4_kernel, g2, dim3(128), 0, stream,
                    h_h2, meta, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
            }
            err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_grouped_kernel, g1, dim3(256), 0, stream,
                x_h2, meta, expert_ptrs, h_h2, n_embd, n_ff, k, gate_softcap, up_softcap);
            if (err != cudaSuccess) return (int32_t)err;

            return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_grouped_kernel, g2, dim3(128), 0, stream,
                h_h2, meta, expert_weights, expert_ptrs, out_f32, n_embd, n_ff, k);
        }
        if (rows == 1) {
            if (barbatos_moe_mma_enabled() && k == 8
                && ((n_embd == 2048 && n_ff == 512) || (n_embd == 2304 && n_ff == 1152))) {
                // Reuse scratch_gu (16KB for Qwen4 / 36KB for Inkling) for act_f16 + x_f16!
                // Direct-write MMA down kernel overwrites out_f32 (no memset needed).
                uint8_t* base = reinterpret_cast<uint8_t*>(scratch_gu);
                const size_t act_bytes = (size_t)8 * n_ff * sizeof(__half);
                auto* act_f16 = reinterpret_cast<__half*>(base);
                auto* x_f16 = reinterpret_cast<__half*>(base + act_bytes);
                return (int32_t)launch_nvfp4_f16_mma_decode(
                    x_f32, expert_ids, expert_weights, expert_ptrs, x_f16, act_f16, out_f32,
                    1, n_embd, n_ff, gate_softcap, up_softcap, stream);
            }
            cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)n_embd * sizeof(float), (cudaStream_t)stream);
            if (err != cudaSuccess) return (int32_t)err;
            dim3 g1((n_ff + 3) / 4, k);
            err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_kernel, g1, dim3(128), 0, stream,
                x_f32, expert_ids, expert_ptrs, scratch_gu,
                n_embd, n_ff, k, gate_softcap, up_softcap);
            if (err != cudaSuccess) return (int32_t)err;

            dim3 g2((n_embd + 3) / 4, k);
            return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_kernel, g2, dim3(128), 0, stream,
                scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
                n_embd, n_ff, k);
        }
        cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g1((n_ff + 3) / 4, rows * k);
        err = barbatos_launch_pdl(moe_gate_up_swiglu_nvfp4_kernel, g1, dim3(128), 0, stream,
            x_f32, expert_ids, expert_ptrs, scratch_gu,
            n_embd, n_ff, k, gate_softcap, up_softcap);
        if (err != cudaSuccess) return (int32_t)err;

        dim3 g2((n_embd + 3) / 4, rows * k);
        return (int32_t)barbatos_launch_pdl(moe_down_sum_nvfp4_kernel, g2, dim3(128), 0, stream,
            scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
            n_embd, n_ff, k);
    }

    if ((n_embd & 31) != 0 || (n_ff & 31) != 0) return (int32_t)cudaErrorInvalidValue;

    if (scratch_q8_1 != nullptr) {
        if (rows >= 2 && rows <= 64 && k <= 8) {
            // Fused Prep (quantize x->Q8_1 + group experts + zero out_f32 in 1 launch!) + Grouped Q8_0 Coda MoE!
            const int32_t total_pairs = rows * k;
            const size_t x_q8_bytes = (size_t)rows * (n_embd >> 5) * sizeof(SmemQ8_1);
            const size_t h_q8_bytes = (size_t)total_pairs * (n_ff >> 5) * sizeof(SmemQ8_1);
            const int32_t max_groups = total_pairs < (256 + total_pairs / 8) ? (total_pairs < 320 ? total_pairs : 320) : 320;

            if (barbatos_moe_mma_enabled() && n_embd == 2048 && n_ff == 512) {
                uint8_t* aux = static_cast<uint8_t*>(scratch_q8_1);
                const size_t x_q8_aligned = (x_q8_bytes + 4095u) & ~size_t(4095u);
                const size_t h_q8_aligned = (h_q8_bytes + 4095u) & ~size_t(4095u);
                auto* x_q8_ptr = reinterpret_cast<SmemQ8_1*>(aux);
                auto* h_q8_ptr = reinterpret_cast<SmemQ8_1*>(aux + x_q8_aligned);
                auto* meta = reinterpret_cast<MoeGroupMeta*>(aux + x_q8_aligned + h_q8_aligned);

                cudaError_t err = barbatos_launch_pdl(moe_prep_q8_grouped_kernel, dim3(rows + 1), dim3(256), 0, stream,
                    x_f32, x_q8_ptr, out_f32, expert_ids, rows, n_embd, total_pairs, meta);
                if (err != cudaSuccess) return (int32_t)err;

                dim3 g1(512 / 32, max_groups);
                err = barbatos_launch_pdl(moe_gate_up_swiglu_q8_vec_grouped_kernel, g1, dim3(128), 0, stream,
                    x_q8_ptr, meta, expert_ptrs, h_q8_ptr, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;

                dim3 g2(2048 / 32, max_groups);
                return (int32_t)barbatos_launch_pdl(moe_down_sum_q8_vec_grouped_kernel, g2, dim3(128), 0, stream,
                    h_q8_ptr, meta, expert_weights, expert_ptrs, out_f32, k);
            }

            const size_t q8_off = ((x_q8_bytes > h_q8_bytes ? x_q8_bytes : h_q8_bytes) + 4095u) & ~size_t(4095u);
            auto* meta = reinterpret_cast<MoeGroupMeta*>(static_cast<uint8_t*>(scratch_q8_1) + q8_off);

            cudaError_t err = barbatos_launch_pdl(moe_prep_q8_grouped_kernel, dim3(rows + 1), dim3(256), 0, stream,
                x_f32, (SmemQ8_1*)scratch_q8_1, out_f32, expert_ids, rows, n_embd, total_pairs, meta);
            if (err != cudaSuccess) return (int32_t)err;

            dim3 g1((n_ff + 3) / 4, max_groups);
            err = barbatos_launch_pdl(moe_gate_up_swiglu_q8_grouped_kernel, g1, dim3(128), 0, stream,
                (const SmemQ8_1*)scratch_q8_1, meta, expert_ptrs, scratch_gu,
                n_embd, n_ff, k, gate_softcap, up_softcap);
            if (err != cudaSuccess) return (int32_t)err;

            int32_t qerr = barbatos_quantize_q8_1_f32(scratch_gu, scratch_q8_1, total_pairs, n_ff, stream);
            if (qerr != 0) return qerr;
            dim3 g2((n_embd + 3) / 4, max_groups);
            return (int32_t)barbatos_launch_pdl(moe_down_sum_q8_grouped_kernel, g2, dim3(128), 0, stream,
                (const SmemQ8_1*)scratch_q8_1, meta, expert_weights, expert_ptrs, out_f32,
                n_embd, n_ff, k);
        }

        cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
        if (err != cudaSuccess) return (int32_t)err;
        int32_t qerr = barbatos_quantize_q8_1_f32(x_f32, scratch_q8_1, rows, n_embd, stream);
        if (qerr != 0) return qerr;
        const size_t q8_aux_off = (rows <= 512) ? (8u * 1024u * 1024u)
            : (rows <= 1024) ? (16u * 1024u * 1024u)
            : (rows <= 2048) ? (32u * 1024u * 1024u) : (48u * 1024u * 1024u);
        if (rows > 64 && rows <= 3584 && k <= 8
            && (size_t)rows * (n_embd >> 5) * sizeof(SmemQ8_1) <= q8_aux_off
            && (size_t)rows * k * (n_ff >> 5) * sizeof(SmemQ8_1) <= q8_aux_off) {
            // Large-Batch SM 12.0 Tensor Core Q8_0 Coda MoE (M_TILE=128 parallel tiles, 8 warps/CTA!)
            uint8_t* aux = static_cast<uint8_t*>(scratch_q8_1) + q8_aux_off;
            auto* bkt = reinterpret_cast<MoeExpertBuckets*>(aux);
            const int32_t total_pairs = rows * k;
            err = barbatos_launch_pdl(moe_bucket_experts_kernel, dim3(1), dim3(256), 0, stream,
                expert_ids, total_pairs, 128, bkt);
            if (err != cudaSuccess) return (int32_t)err;
            const int32_t max_tiles = (256 + (total_pairs + 127) / 128) < 512 ? (256 + (total_pairs + 127) / 128) : 512;

            dim3 g1((n_ff + 63) / 64, max_tiles);
            dim3 g2((n_embd + 127) / 128, max_tiles);
            if ((n_ff & 63) == 0) {
                // Fused SwiGLU -> SmemQ8_1 directly into scratch_gu (eliminates FP32 roundtrip + quantize launch!)
                err = barbatos_launch_pdl(moe_gate_up_swiglu_q8_mma_kernel<true>, g1, dim3(256), 0, stream,
                    (const SmemQ8_1*)scratch_q8_1, bkt, expert_ptrs, (void*)scratch_gu,
                    n_embd, n_ff, k, gate_softcap, up_softcap);
                if (err != cudaSuccess) return (int32_t)err;
                return (int32_t)barbatos_launch_pdl(moe_down_sum_q8_mma_kernel, g2, dim3(256), 0, stream,
                    (const SmemQ8_1*)scratch_gu, bkt, expert_weights, expert_ptrs, out_f32,
                    n_embd, n_ff, k);
            }
            err = barbatos_launch_pdl(moe_gate_up_swiglu_q8_mma_kernel<false>, g1, dim3(256), 0, stream,
                (const SmemQ8_1*)scratch_q8_1, bkt, expert_ptrs, (void*)scratch_gu,
                n_embd, n_ff, k, gate_softcap, up_softcap);
            if (err != cudaSuccess) return (int32_t)err;

            qerr = barbatos_quantize_q8_1_f32(scratch_gu, scratch_q8_1, total_pairs, n_ff, stream);
            if (qerr != 0) return qerr;
            return (int32_t)barbatos_launch_pdl(moe_down_sum_q8_mma_kernel, g2, dim3(256), 0, stream,
                (const SmemQ8_1*)scratch_q8_1, bkt, expert_weights, expert_ptrs, out_f32,
                n_embd, n_ff, k);
        }
        dim3 g1((n_ff + 3) / 4, rows * k);
        err = barbatos_launch_pdl(moe_gate_up_swiglu_q8_preq_kernel, g1, dim3(128), 0, stream,
            (const SmemQ8_1*)scratch_q8_1, expert_ids, expert_ptrs, scratch_gu,
            n_embd, n_ff, k, gate_softcap, up_softcap);
        if (err != cudaSuccess) return (int32_t)err;

        qerr = barbatos_quantize_q8_1_f32(scratch_gu, scratch_q8_1, rows * k, n_ff, stream);
        if (qerr != 0) return qerr;
        dim3 g2((n_embd + 3) / 4, rows * k);
        return (int32_t)barbatos_launch_pdl(moe_down_sum_q8_preq_kernel, g2, dim3(128), 0, stream,
            (const SmemQ8_1*)scratch_q8_1, expert_ids, expert_weights, expert_ptrs, out_f32,
            n_embd, n_ff, k);
    }

    if (n_embd > 2304 || n_ff > 1152 || k > 8) return (int32_t)cudaErrorInvalidValue;

    cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
    if (err != cudaSuccess) return (int32_t)err;

    dim3 g1((n_ff + 1) / 2, rows * k);
    moe_gate_up_swiglu_kernel<<<g1, 64, 0, (cudaStream_t)stream>>>(
        x_f32, expert_ids, expert_ptrs, scratch_gu,
        n_embd, n_ff, k, quant_type, gate_softcap, up_softcap);
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int32_t)err;

    dim3 g2((n_embd + 1) / 2, rows);
    moe_down_sum_kernel<<<g2, 64, 0, (cudaStream_t)stream>>>(
        scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
        n_embd, n_ff, k, quant_type);
    return (int32_t)cudaGetLastError();
}

// Fused 1-launch MoE router BF16 GEMM + top-k softmax + grouped NVFP4/MXF4 prep.
// prep_mode:
//   0 = NVFP4 grouped f16_h2 prep (rows>=2: meta @ aux+0, x_h2 @ aux+align4096(sizeof(MoeGroupMeta));
//                                   rows==1: x_f16 @ aux+0) + zero out_zero
//   1 = route + zero out_zero only (no grouped meta / no x_pack)
//   2 = MXF4 grouped prep (rows>=2: meta @ aux+0, x_nvfp4 @ aux+align256(sizeof(MoeGroupMeta)),
//                                   x_scale @ aux+align256(off_x + rows*(n_embd/64)*36)) + zero out_zero
int32_t barbatos_moe_router_top8_prep_nvfp4_f32(
    const uint16_t* w_router_bf16,
    const float* x_f32,
    float* router_logits_scratch,
    int32_t* out_ids,
    float* out_weights,
    float* out_zero,
    void* scratch_aux,
    int32_t rows,
    int32_t n_embd,
    int32_t n_expert,
    int32_t k,
    int32_t prep_mode,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows > 64 || n_embd <= 0 || (n_embd & 127) != 0) return (int32_t)cudaErrorInvalidValue;
    if (n_expert < 16 || n_expert > 256 || (n_expert & 15) != 0) return (int32_t)cudaErrorInvalidValue;
    if (k <= 0 || k > 8 || k > n_expert) return (int32_t)cudaErrorInvalidValue;
    if (prep_mode < 0 || prep_mode > 2) return (int32_t)cudaErrorInvalidValue;
    if (!w_router_bf16 || !x_f32 || !router_logits_scratch || !out_ids || !out_weights) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if ((((uintptr_t)w_router_bf16) & 15u) != 0u || (((uintptr_t)x_f32) & 15u) != 0u) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (out_zero && ((((uintptr_t)out_zero) & 15u) != 0u)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if ((prep_mode == 0 || prep_mode == 2) && !scratch_aux) {
        return (int32_t)cudaErrorInvalidValue;
    }

    MoeGroupMeta* meta = nullptr;
    void* x_packed_dst = nullptr;
    float* x_scale_dst = nullptr;
    if (prep_mode == 0) {
        uint8_t* aux = static_cast<uint8_t*>(scratch_aux);
        if (rows == 1) {
            x_packed_dst = aux;
        } else {
            meta = reinterpret_cast<MoeGroupMeta*>(aux);
            const size_t meta_aligned = (sizeof(MoeGroupMeta) + 4095u) & ~size_t(4095u);
            x_packed_dst = aux + meta_aligned;
        }
    } else if (prep_mode == 2) {
        uint8_t* aux = static_cast<uint8_t*>(scratch_aux);
        meta = (rows >= 2) ? reinterpret_cast<MoeGroupMeta*>(aux) : nullptr;
        const size_t off_x_blocks = (sizeof(MoeGroupMeta) + 255u) & ~size_t(255u);
        const size_t x_blocks_bytes = (size_t)rows * (size_t)(n_embd >> 6) * 36u;
        const size_t off_x_scale = (off_x_blocks + x_blocks_bytes + 255u) & ~size_t(255u);
        x_packed_dst = aux + off_x_blocks;
        x_scale_dst = reinterpret_cast<float*>(aux + off_x_scale);
    }

    const int32_t max_cnt = 8;
    if (rows <= 3) {
        const uint32_t gx = (uint32_t)((n_expert + 1) / 2);
        return (int32_t)barbatos_launch_pdl(
            moe_router_top8_prep_small_kernel, dim3(gx), dim3(256), 0, stream,
            w_router_bf16, x_f32, router_logits_scratch, out_ids, out_weights,
            out_zero, x_packed_dst, x_scale_dst, meta,
            rows, n_embd, n_expert, k, prep_mode, max_cnt);
    }
    const dim3 grid((uint32_t)((n_expert + 15) / 16), (uint32_t)((rows + 7) / 8));
    return (int32_t)barbatos_launch_pdl(
        moe_router_top8_prep_mma_kernel, grid, dim3(256), 0, stream,
        w_router_bf16, x_f32, router_logits_scratch, out_ids, out_weights,
        out_zero, x_packed_dst, x_scale_dst, meta,
        rows, n_embd, n_expert, k, prep_mode, max_cnt);
}

// End-to-end fused Qwen4 NVFP4 MoE (rows 1..=64, H=2048, I=512, E=256, k=8):
// 3 launches total per layer instead of 5 (-80 launches/step across 40 layers)!
int32_t barbatos_moe_router_top8_forward_overlay_f32(
    const uint16_t* w_router_bf16,
    const float* x_f32,
    float* router_logits_scratch,
    int32_t* out_ids,
    float* out_weights,
    const uint64_t* expert_ptrs,
    float* scratch_gu,
    float* out_f32,
    void* scratch_aux,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t n_expert,
    int32_t k,
    int32_t quant_type,
    float gate_softcap,
    float up_softcap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (quant_type != 40 || rows > 64 || n_embd != 2048 || n_ff != 512 || n_expert != 256 || k != 8) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!w_router_bf16 || !x_f32 || !router_logits_scratch || !out_ids || !out_weights
        || !expert_ptrs || !scratch_gu || !out_f32 || !scratch_aux) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (!barbatos_moe_mma_enabled()) {
        return (int32_t)cudaErrorInvalidValue;
    }

    if (rows == 1) {
        // Reuse scratch_gu (16KB) for act_f16 (8KB) + x_f16 (4KB), matching 1row_prezeroed!
        uint8_t* base = reinterpret_cast<uint8_t*>(scratch_gu);
        const size_t act_bytes = (size_t)8 * (size_t)n_ff * sizeof(__half);
        auto* act_f16 = reinterpret_cast<__half*>(base);
        auto* x_f16 = reinterpret_cast<__half*>(base + act_bytes);

        // Launch 1: fused router BF16 GEMV + top-8 softmax + pack x_f32->x_f16 (down overwrites out_f32).
        const int32_t rc = barbatos_moe_router_top8_prep_nvfp4_f32(
            w_router_bf16, x_f32, router_logits_scratch, out_ids, out_weights,
            nullptr, x_f16, 1, n_embd, n_expert, k, 0, stream);
        if (rc != 0) return rc;

        const uint32_t zero = 0u;
        dim3 g1(2 * 512 / 16, 8);
        cudaError_t err = barbatos_launch_pdl(
            moe_up_nvfp4_f16_mma_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
            x_f16, out_ids, expert_ptrs, act_f16, 1, gate_softcap, up_softcap, zero);
        if (err != cudaSuccess) return (int32_t)err;

        dim3 g2(2048 / 16);
        return (int32_t)barbatos_launch_pdl(
            moe_down_nvfp4_f16_mma_kernel<2048, 512, 4, 4>, g2, dim3(512), 0, stream,
            act_f16, out_ids, out_weights, expert_ptrs, out_f32, 1, zero);
    }

    if (barbatos_moe_prefill_fp4_decode_enabled()) {
        // Opt-in MXF4 decode path: 1-launch fused router+top8+mxf4_prep + 2-launch fused-epilogue OMMA!
        const int32_t rc = barbatos_moe_router_top8_prep_nvfp4_f32(
            w_router_bf16, x_f32, router_logits_scratch, out_ids, out_weights,
            out_f32, scratch_aux, rows, n_embd, n_expert, k, 2, stream);
        if (rc != 0) return rc;
        return barbatos_moe_prefill_mxf4_prepped_f32(
            out_weights, expert_ptrs, out_f32, scratch_aux, 8u * 1024u * 1024u,
            rows, n_embd, n_ff, k, gate_softcap, up_softcap, stream);
    }

    // Default prod NVFP4 grouped path (rows 2..=64): 3 launches total!
    const int32_t rc = barbatos_moe_router_top8_prep_nvfp4_f32(
        w_router_bf16, x_f32, router_logits_scratch, out_ids, out_weights,
        out_f32, scratch_aux, rows, n_embd, n_expert, k, 0, stream);
    if (rc != 0) return rc;

    uint8_t* aux = static_cast<uint8_t*>(scratch_aux);
    auto* meta = reinterpret_cast<MoeGroupMeta*>(aux);
    const size_t meta_aligned = (sizeof(MoeGroupMeta) + 4095u) & ~size_t(4095u);
    const size_t x_h2_aligned = ((size_t)rows * (size_t)(n_embd >> 1) * sizeof(__half2) + 4095u) & ~size_t(4095u);
    auto* x_h2 = reinterpret_cast<__half2*>(aux + meta_aligned);
    auto* h_h2 = reinterpret_cast<__half2*>(aux + meta_aligned + x_h2_aligned);
    const int32_t total_pairs = rows * k;
    const int32_t max_groups = total_pairs < 320 ? total_pairs : 320;

    if (rows <= 31 && barbatos_moe_lean_small_enabled()) {
        dim3 g1((2 * 512 / 16) / 4, max_groups);
        cudaError_t err = barbatos_launch_pdl(
            moe_up_nvfp4_vec_grouped_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
            reinterpret_cast<const __half*>(x_h2), meta, expert_ptrs, reinterpret_cast<__half*>(h_h2),
            k, gate_softcap, up_softcap);
        if (err != cudaSuccess) return (int32_t)err;
        dim3 g2((2048 / 16) / 4, max_groups);
        return (int32_t)barbatos_launch_pdl(
            moe_down_nvfp4_vec_grouped_kernel<2048, 512>, g2, dim3(128), 0, stream,
            reinterpret_cast<const __half*>(h_h2), meta, out_weights, expert_ptrs, out_f32, k);
    }

    dim3 g1((2 * 512 / 16) / 4, max_groups);
    cudaError_t err = barbatos_launch_pdl(
        moe_up_nvfp4_f16_mma_grouped_kernel<2048, 512, 4>, g1, dim3(128), 0, stream,
        reinterpret_cast<const __half*>(x_h2), meta, expert_ptrs, reinterpret_cast<__half*>(h_h2),
        k, gate_softcap, up_softcap);
    if (err != cudaSuccess) return (int32_t)err;
    dim3 g2((2048 / 16) / 4, max_groups);
    return (int32_t)barbatos_launch_pdl(
        moe_down_nvfp4_f16_mma_grouped_kernel<2048, 512>, g2, dim3(128), 0, stream,
        reinterpret_cast<const __half*>(h_h2), meta, out_weights, expert_ptrs, out_f32, k);
}

} // extern "C"
