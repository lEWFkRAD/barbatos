#include "kiln_cuda.h"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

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
    return 1.0f / (1.0f + expf(-x));
}

// SM 12.0 Blackwell native hardware FP4 E2M1x2 -> __half2 (cvt.rn.f16x2.e2m1x2)!
// Stays in __half2 for native __hfma2 (2x ALU throughput, 0 h2f conversions, half the registers!)
__device__ __forceinline__ __half2 fp4x2_to_half2(uint8_t byte) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
}

__device__ __forceinline__ float half2_sum(__half2 v) {
    float2 f = __half22float2(v);
    return f.x + f.y;
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = b;
    return (float)v;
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
        int best_idx = -1;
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
            ids[j] = cur_idx;
            ws[j] = cur_sc;
            wsum += cur_sc;
        }
    }
    if (lane == 0) {
        float norm = wsum > 1e-12f ? (weight_scale / wsum) : 0.0f;
        for (int j = 0; j < k; ++j) {
            out_ids[(size_t)r * k + j] = ids[j];
            out_weights[(size_t)r * k + j] = ws[j] * norm;
        }
    }
}

// SM 12.0 Hardware-FP4 + native __hfma2 vectorized row dot against L1/L2-cached float4 x!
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
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        if (b < n_blocks) {
            const uint8_t* blk = row_ptr + (size_t)b * 36;
            const float d = ue4m3_to_f32(blk[s]);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(blk + 4 + s * 8);
            const uint32_t w0 = qp[0];
            const uint32_t w1 = qp[1];

            const float4* x4 = reinterpret_cast<const float4*>(sx + (b << 6) + (s << 4));
            const float4 x0 = __ldg(&x4[0]); // xp[0..3]
            const float4 x1 = __ldg(&x4[1]); // xp[4..7]
            const float4 x2 = __ldg(&x4[2]); // xp[8..11]
            const float4 x3 = __ldg(&x4[3]); // xp[12..15]

            __half2 sub = __hmul2(fp4x2_to_half2((uint8_t)(w0      )), __floats2half2_rn(x0.x, x2.x));
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w0 >>  8)), __floats2half2_rn(x0.y, x2.y), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w0 >> 16)), __floats2half2_rn(x0.z, x2.z), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w0 >> 24)), __floats2half2_rn(x0.w, x2.w), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w1      )), __floats2half2_rn(x1.x, x3.x), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w1 >>  8)), __floats2half2_rn(x1.y, x3.y), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w1 >> 16)), __floats2half2_rn(x1.z, x3.z), sub);
            sub = __hfma2(fp4x2_to_half2((uint8_t)(w1 >> 24)), __floats2half2_rn(x1.w, x3.w), sub);
            acc = fmaf(d, half2_sum(sub), acc);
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

// Fused single-pass SM 12.0 FP4 + __hfma2 Gate+Up dot product:
// Converts x0..x3 -> 8 __half2 registers ONCE and dots BOTH gate & up via native __hfma2!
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

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int b = b0 + blk_off;
        if (b < n_blocks) {
            const float4* x4 = reinterpret_cast<const float4*>(sx + (b << 6) + (s << 4));
            const float4 x0 = __ldg(&x4[0]);
            const float4 x1 = __ldg(&x4[1]);
            const float4 x2 = __ldg(&x4[2]);
            const float4 x3 = __ldg(&x4[3]);
            const __half2 h0 = __floats2half2_rn(x0.x, x2.x);
            const __half2 h1 = __floats2half2_rn(x0.y, x2.y);
            const __half2 h2 = __floats2half2_rn(x0.z, x2.z);
            const __half2 h3 = __floats2half2_rn(x0.w, x2.w);
            const __half2 h4 = __floats2half2_rn(x1.x, x3.x);
            const __half2 h5 = __floats2half2_rn(x1.y, x3.y);
            const __half2 h6 = __floats2half2_rn(x1.z, x3.z);
            const __half2 h7 = __floats2half2_rn(x1.w, x3.w);

            const uint8_t* gblk = gate_row + (size_t)b * 36;
            const float dg = ue4m3_to_f32(gblk[s]);
            const uint32_t* gqp = reinterpret_cast<const uint32_t*>(gblk + 4 + s * 8);
            const uint32_t gw0 = gqp[0], gw1 = gqp[1];
            __half2 sg = __hmul2(fp4x2_to_half2((uint8_t)(gw0      )), h0);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw0 >>  8)), h1, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw0 >> 16)), h2, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw0 >> 24)), h3, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw1      )), h4, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw1 >>  8)), h5, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw1 >> 16)), h6, sg);
            sg = __hfma2(fp4x2_to_half2((uint8_t)(gw1 >> 24)), h7, sg);
            acc_g = fmaf(dg, half2_sum(sg), acc_g);

            const uint8_t* ublk = up_row + (size_t)b * 36;
            const float du = ue4m3_to_f32(ublk[s]);
            const uint32_t* uqp = reinterpret_cast<const uint32_t*>(ublk + 4 + s * 8);
            const uint32_t uw0 = uqp[0], uw1 = uqp[1];
            __half2 su = __hmul2(fp4x2_to_half2((uint8_t)(uw0      )), h0);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw0 >>  8)), h1, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw0 >> 16)), h2, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw0 >> 24)), h3, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw1      )), h4, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw1 >>  8)), h5, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw1 >> 16)), h6, su);
            su = __hfma2(fp4x2_to_half2((uint8_t)(uw1 >> 24)), h7, su);
            acc_u = fmaf(du, half2_sum(su), acc_u);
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

    if (lane == 0) {
        float g_val = g_raw * tail[0];
        float u_val = u_raw * tail[1];
        float g_act = (gate_softcap > 0.0f)
            ? (gate_softcap * tanhf(g_val / gate_softcap) * sigmoidf_(g_val))
            : (g_val * sigmoidf_(g_val));
        float u_act = (up_softcap > 0.0f)
            ? (up_softcap * tanhf(u_val / up_softcap))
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

    const int exp_id = expert_ids[pair];
    const float w = expert_weights[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const float* hs = h_in + (size_t)pair * n_ff;
    float d_val = warp_dot_nvfp4_fast(blob + down_off + (size_t)c * d_row_bytes, hs, n_ff, lane) * tail[2];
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
            const int32_t x4 = __ldg(&xq[b].qs[sub_w]);
            const float dx = __ldg(&xq[b].d);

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
    const int exp_id = expert_ids[pair];
    const float w = expert_weights[pair];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(expert_ptrs[exp_id]);
    const size_t gu_row_bytes = (size_t)(n_embd / 32) * 34;
    const size_t d_row_bytes = (size_t)n_blocks * 34;
    const size_t down_off = 2 * (size_t)n_ff * gu_row_bytes;
    const uint8_t* dr = blob + down_off + (size_t)c * d_row_bytes;

    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const uint8_t* blk = dr + (size_t)b * 34;
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = *reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
            const int32_t x4 = __ldg(&hq[b].qs[sub_w]);
            const float dx = __ldg(&hq[b].d);
            acc = fmaf(__half2float(dh) * dx, (float)__dp4a(w4, x4, 0), acc);
        }
    }
    float d_val = warp_sum(acc);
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
    moe_route_sigmoid_kernel<<<rows, 32, 0, (cudaStream_t)stream>>>(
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
    cudaError_t err = cudaMemsetAsync(out_f32, 0, (size_t)rows * n_embd * sizeof(float), (cudaStream_t)stream);
    if (err != cudaSuccess) return (int32_t)err;

    if (quant_type == 40) {
        dim3 g1((n_ff + 3) / 4, rows * k);
        moe_gate_up_swiglu_nvfp4_kernel<<<g1, 128, 0, (cudaStream_t)stream>>>(
            x_f32, expert_ids, expert_ptrs, scratch_gu,
            n_embd, n_ff, k, gate_softcap, up_softcap);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int32_t)err;

        dim3 g2((n_embd + 3) / 4, rows * k);
        moe_down_sum_nvfp4_kernel<<<g2, 128, 0, (cudaStream_t)stream>>>(
            scratch_gu, expert_ids, expert_weights, expert_ptrs, out_f32,
            n_embd, n_ff, k);
        return (int32_t)cudaGetLastError();
    }

    if (scratch_q8_1 != nullptr) {
        int32_t qerr = kiln_quantize_q8_1_f32(x_f32, scratch_q8_1, rows, n_embd, stream);
        if (qerr != 0) return qerr;
        dim3 g1((n_ff + 3) / 4, rows * k);
        moe_gate_up_swiglu_q8_preq_kernel<<<g1, 128, 0, (cudaStream_t)stream>>>(
            (const SmemQ8_1*)scratch_q8_1, expert_ids, expert_ptrs, scratch_gu,
            n_embd, n_ff, k, gate_softcap, up_softcap);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int32_t)err;

        qerr = kiln_quantize_q8_1_f32(scratch_gu, scratch_q8_1, rows * k, n_ff, stream);
        if (qerr != 0) return qerr;
        dim3 g2((n_embd + 3) / 4, rows * k);
        moe_down_sum_q8_preq_kernel<<<g2, 128, 0, (cudaStream_t)stream>>>(
            (const SmemQ8_1*)scratch_q8_1, expert_ids, expert_weights, expert_ptrs, out_f32,
            n_embd, n_ff, k);
        return (int32_t)cudaGetLastError();
    }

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

} // extern "C"
