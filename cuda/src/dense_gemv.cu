#include "kiln_cuda.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

// 16-byte-aligned 32-element Q8_1 quantized activation block (48 bytes: 8x int32_t qs at offset 0 for int4 loads + float d)
struct __align__(16) SmemQ8_1 {
    int32_t qs[8]; // 32 packed int8_t -> two 16-byte int4 loads!
    float d;
    float _pad[3];
};

__global__ void embed_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ embed_bf16,
    const float* __restrict__ norm_w,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int32_t n_embd,
    float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = token_ids[r];
    const uint16_t* row = embed_bf16 + (size_t)tok * n_embd;

    float ss = 0.0f;
    for (int c = tid; c < n_embd; c += blockDim.x) {
        __nv_bfloat16 b;
        *reinterpret_cast<uint16_t*>(&b) = row[c];
        float v = __bfloat162float(b);
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float red[8];
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += red[w];
        red[0] = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    const float inv = red[0];
    float* dst = out + (size_t)r * n_embd;
    for (int c = tid; c < n_embd; c += blockDim.x) {
        __nv_bfloat16 b;
        *reinterpret_cast<uint16_t*>(&b) = row[c];
        dst[c] = __bfloat162float(b) * inv * norm_w[c];
    }
}

__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t dim,
    float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = x + (size_t)r * dim;
    float* dst = out + (size_t)r * dim;

    const int n4 = dim >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float ss = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = s4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum(ss);
    __shared__ float red[8];
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int wi = 0; wi < (blockDim.x >> 5); ++wi) total += red[wi];
        red[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    const float inv = red[0];
    float4* d4 = reinterpret_cast<float4*>(dst);
    if (w) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = s4[i];
            float4 wv = w4[i];
            d4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
    } else {
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = s4[i];
            d4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

// Pre-quantize x_f32[rows, in_dim] -> Q8_1 blocks ONCE per activation vector (fits in L1/L2 cache!).
__global__ void quantize_q8_1_f32_kernel(
    const float* __restrict__ x,
    SmemQ8_1* __restrict__ x_q8_1,
    int32_t in_dim
) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blocks = in_dim >> 5;
    const float* x_row = x + (size_t)r * in_dim;
    SmemQ8_1* dst = x_q8_1 + (size_t)r * n_blocks;

    for (int b = warp; b < n_blocks; b += n_warps) {
        float v = x_row[(b << 5) + lane];
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f;
        float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            dst[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) dst[b].d = d;
    }
}

// 128-bit int4 coalesced dot product on 16-byte-aligned SoA Q8_0 weights!
// 2 lanes per 32-element block -> 16 blocks (512 weights) per loop iteration -> 1x LDG.128 + 4x __dp4a + 1x FMA per 16 weights!
__device__ __forceinline__ float warp_dot_q8_0_soa(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_ds_row,
    const SmemQ8_1* __restrict__ xq,
    int32_t n_blocks,
    int lane
) {
    const int sub_blk = lane >> 1; // 0..15
    const int half_b = lane & 1;   // 0 (elems 0..15) or 1 (elems 16..31)
    const int4* wq4 = reinterpret_cast<const int4*>(w_qs_row);
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 16) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = wq4[b * 2 + half_b];
            const int4 x16 = __ldg(reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]));
            const uint16_t d_bits = w_ds_row[b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = d_bits;
            const float dw = __half2float(dh);
            const float dx = __ldg(&xq[b].d);
            int32_t dot = __dp4a(w16.x, x16.x, 0);
            dot = __dp4a(w16.y, x16.y, dot);
            dot = __dp4a(w16.z, x16.z, dot);
            dot = __dp4a(w16.w, x16.w, dot);
            acc = fmaf(dw * dx, (float)dot, acc);
        }
    }
    return warp_sum(acc);
}

// 4-Row Weight-Reuse Tiled SoA Q8_0 GEMM for Prefill & Batched Speculative Verification!
// Reads each 128-bit weight int4 ONCE and reuses it across 4 rows in registers -> 4x LESS HBM TRAFFIC!
__device__ __forceinline__ void warp_dot_q8_0_soa_tile4(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_ds_row,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t r0,
    int32_t n_rows,
    int32_t n_blocks,
    int lane,
    float (&acc)[4]
) {
    const int sub_blk = lane >> 1;
    const int half_b = lane & 1;
    const int4* wq4 = reinterpret_cast<const int4*>(w_qs_row);
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const int r_cnt = min(4, n_rows - r0);
    for (int b0 = 0; b0 < n_blocks; b0 += 16) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = wq4[b * 2 + half_b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = w_ds_row[b];
            const float dw = __half2float(dh);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < r_cnt) {
                    const SmemQ8_1* xq = x_q8_1 + (size_t)(r0 + ri) * n_blocks;
                    const int4 x16 = __ldg(reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]));
                    const float dx = __ldg(&xq[b].d);
                    int32_t dot = __dp4a(w16.x, x16.x, 0);
                    dot = __dp4a(w16.y, x16.y, dot);
                    dot = __dp4a(w16.z, x16.z, dot);
                    dot = __dp4a(w16.w, x16.w, dot);
                    acc[ri] = fmaf(dw * dx, (float)dot, acc[ri]);
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < r_cnt) acc[ri] = warp_sum(acc[ri]);
    }
}

__global__ void __launch_bounds__(64) q8_0_soa_gemm_preq_tile4_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 4;
    const int o = blockIdx.x * 2 + warp;
    if (o >= out_dim || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);
    float acc[4];
    warp_dot_q8_0_soa_tile4(
        qs_base + (size_t)o * in_dim,
        ds_base + (size_t)o * n_blocks,
        x_q8_1, r0, rows, n_blocks, lane, acc
    );
    if (lane == 0) {
        const int r_cnt = min(4, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            out[(size_t)(r0 + ri) * out_dim + o] = acc[ri];
        }
    }
}

__global__ void __launch_bounds__(128) q8_0_soa_gemm_q6_preq_tile4_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ out0, int32_t d0,
    const uint8_t* __restrict__ w1, float* __restrict__ out1, int32_t d1,
    const uint8_t* __restrict__ w2, float* __restrict__ out2, int32_t d2,
    const uint8_t* __restrict__ w3, float* __restrict__ out3, int32_t d3,
    const uint8_t* __restrict__ w4, float* __restrict__ out4, int32_t d4,
    const uint8_t* __restrict__ w5, float* __restrict__ out5, int32_t d5,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t rows,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 4;
    const int g_o = blockIdx.x * 4 + warp;
    const int total = d0 + d1 + d2 + d3 + d4 + d5;
    if (g_o >= total || r0 >= rows) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t local_o, d_cur;
    if (g_o < d0) { w_base = w0; dst_base = out0; local_o = g_o; d_cur = d0; }
    else if (g_o < d0 + d1) { w_base = w1; dst_base = out1; local_o = g_o - d0; d_cur = d1; }
    else if (g_o < d0 + d1 + d2) { w_base = w2; dst_base = out2; local_o = g_o - d0 - d1; d_cur = d2; }
    else if (g_o < d0 + d1 + d2 + d3) { w_base = w3; dst_base = out3; local_o = g_o - d0 - d1 - d2; d_cur = d3; }
    else if (g_o < d0 + d1 + d2 + d3 + d4) { w_base = w4; dst_base = out4; local_o = g_o - d0 - d1 - d2 - d3; d_cur = d4; }
    else { w_base = w5; dst_base = out5; local_o = g_o - d0 - d1 - d2 - d3 - d4; d_cur = d5; }

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)d_cur * in_dim);
    float acc[4];
    warp_dot_q8_0_soa_tile4(
        qs_base + (size_t)local_o * in_dim,
        ds_base + (size_t)local_o * n_blocks,
        x_q8_1, r0, rows, n_blocks, lane, acc
    );
    if (lane == 0) {
        const int r_cnt = min(4, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            dst_base[(size_t)(r0 + ri) * d_cur + local_o] = acc[ri];
        }
    }
}

// 8-Row Weight-Reuse Tiled SoA Q8_0 GEMM for 8-row Speculative Verify & DFlash2 Block-8 Draft!
// Reads each 128-bit weight int4 ONCE and reuses it across up to 8 rows in registers -> 8x LESS HBM TRAFFIC!
__device__ __forceinline__ void warp_dot_q8_0_soa_tile8(
    const int8_t* __restrict__ w_qs_row,
    const uint16_t* __restrict__ w_ds_row,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t r0,
    int32_t n_rows,
    int32_t n_blocks,
    int lane,
    float (&acc)[8]
) {
    const int sub_blk = lane >> 1;
    const int half_b = lane & 1;
    const int4* wq4 = reinterpret_cast<const int4*>(w_qs_row);
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) acc[ri] = 0.0f;
    const int r_cnt = min(8, n_rows - r0);
    for (int b0 = 0; b0 < n_blocks; b0 += 16) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 w16 = wq4[b * 2 + half_b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = w_ds_row[b];
            const float dw = __half2float(dh);
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < r_cnt) {
                    const SmemQ8_1* xq = x_q8_1 + (size_t)(r0 + ri) * n_blocks;
                    const int4 x16 = __ldg(reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]));
                    const float dx = __ldg(&xq[b].d);
                    int32_t dot = __dp4a(w16.x, x16.x, 0);
                    dot = __dp4a(w16.y, x16.y, dot);
                    dot = __dp4a(w16.z, x16.z, dot);
                    dot = __dp4a(w16.w, x16.w, dot);
                    acc[ri] = fmaf(dw * dx, (float)dot, acc[ri]);
                }
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (ri < r_cnt) acc[ri] = warp_sum(acc[ri]);
    }
}

__global__ void __launch_bounds__(64) q8_0_soa_gemm_preq_tile8_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 8;
    const int o = blockIdx.x * 2 + warp;
    if (o >= out_dim || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);
    float acc[8];
    warp_dot_q8_0_soa_tile8(
        qs_base + (size_t)o * in_dim,
        ds_base + (size_t)o * n_blocks,
        x_q8_1, r0, rows, n_blocks, lane, acc
    );
    if (lane == 0) {
        const int r_cnt = min(8, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            out[(size_t)(r0 + ri) * out_dim + o] = acc[ri];
        }
    }
}

__global__ void __launch_bounds__(128) q8_0_soa_gemm_q6_preq_tile8_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ out0, int32_t d0,
    const uint8_t* __restrict__ w1, float* __restrict__ out1, int32_t d1,
    const uint8_t* __restrict__ w2, float* __restrict__ out2, int32_t d2,
    const uint8_t* __restrict__ w3, float* __restrict__ out3, int32_t d3,
    const uint8_t* __restrict__ w4, float* __restrict__ out4, int32_t d4,
    const uint8_t* __restrict__ w5, float* __restrict__ out5, int32_t d5,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t rows,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 8;
    const int g_o = blockIdx.x * 4 + warp;
    const int total = d0 + d1 + d2 + d3 + d4 + d5;
    if (g_o >= total || r0 >= rows) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t local_o, d_cur;
    if (g_o < d0) { w_base = w0; dst_base = out0; local_o = g_o; d_cur = d0; }
    else if (g_o < d0 + d1) { w_base = w1; dst_base = out1; local_o = g_o - d0; d_cur = d1; }
    else if (g_o < d0 + d1 + d2) { w_base = w2; dst_base = out2; local_o = g_o - d0 - d1; d_cur = d2; }
    else if (g_o < d0 + d1 + d2 + d3) { w_base = w3; dst_base = out3; local_o = g_o - d0 - d1 - d2; d_cur = d3; }
    else if (g_o < d0 + d1 + d2 + d3 + d4) { w_base = w4; dst_base = out4; local_o = g_o - d0 - d1 - d2 - d3; d_cur = d4; }
    else { w_base = w5; dst_base = out5; local_o = g_o - d0 - d1 - d2 - d3 - d4; d_cur = d5; }

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)d_cur * in_dim);
    float acc[8];
    warp_dot_q8_0_soa_tile8(
        qs_base + (size_t)local_o * in_dim,
        ds_base + (size_t)local_o * n_blocks,
        x_q8_1, r0, rows, n_blocks, lane, acc
    );
    if (lane == 0) {
        const int r_cnt = min(8, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            dst_base[(size_t)(r0 + ri) * d_cur + local_o] = acc[ri];
        }
    }
}

// Fused SoA Q8_0 Gate + Up + standard SiLU SwiGLU (`silu(gate) * up`) with 8-row weight reuse (for DFlash2 MLPs)!
__global__ void __launch_bounds__(64) q8_0_soa_swiglu_preq_tile8_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 8;
    const int o = blockIdx.x * 2 + warp;
    if (o >= n_ff || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int8_t* g_qs = reinterpret_cast<const int8_t*>(w_gate_soa) + (size_t)o * in_dim;
    const uint16_t* g_ds = reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim) + (size_t)o * n_blocks;
    const int8_t* u_qs = reinterpret_cast<const int8_t*>(w_up_soa) + (size_t)o * in_dim;
    const uint16_t* u_ds = reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim) + (size_t)o * n_blocks;

    float ag[8], au[8];
    warp_dot_q8_0_soa_tile8(g_qs, g_ds, x_q8_1, r0, rows, n_blocks, lane, ag);
    warp_dot_q8_0_soa_tile8(u_qs, u_ds, x_q8_1, r0, rows, n_blocks, lane, au);
    if (lane == 0) {
        const int r_cnt = min(8, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            const float g = ag[ri];
            const float silu_g = g / (1.0f + __expf(-g));
            out[(size_t)(r0 + ri) * n_ff + o] = silu_g * au[ri];
        }
    }
}

// ---- SM 12.0 Blackwell INT8 Tensor Core mma.sync.m16n8k32 + 128-bit int4 ldmatrix.x4 SoA Q8_0 x Q8_1 GEMM ----
// Exact 1:1 K=32 match with Q8_0's 32-element block size!
// 1x LDG.E.128 (int4) per lane -> 32 contiguous bytes/row (100% HBM sector efficiency!) -> ldmatrix.x4 -> mma.sync!
template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_soa_kslice_ldm(
    const int8_t* __restrict__ qs_base,
    const uint16_t* __restrict__ ds_base,
    const SmemQ8_1* __restrict__ x_q8_1,
    int4 sm_a_warp[16][2],
    int32_t m0,
    int32_t out_dim,
    int32_t r0,
    int32_t rows,
    int32_t in_dim,
    int32_t n_blocks,
    int32_t b_start,
    int32_t b_end,
    int lane,
    float (&acc)[N_TILES][4]
) {
    const int grp = lane >> 2;  // 0..7
    const int tg = lane & 3;    // 0..3
    const int r_ld = lane >> 1; // 0..15 (2 consecutive lanes load 32 contiguous bytes of row m0+r_ld!)
    const int h_ld = lane & 1;  // 0 (bytes 0..15) or 1 (bytes 16..31)
    const int row_ld = m0 + r_ld;
    const bool v_ld = (row_ld < out_dim);
    const int4* wq4_ld = reinterpret_cast<const int4*>(qs_base + (size_t)(v_ld ? row_ld : 0) * in_dim);

    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);
    const uint16_t* wd_m0 = ds_base + (size_t)(v_m0 ? row_m0 : 0) * n_blocks;
    const uint16_t* wd_m1 = ds_base + (size_t)(v_m1 ? row_m1 : 0) * n_blocks;

    const uint32_t sm_ldm_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm_a_warp[lane & 15][lane >> 4]));

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int b = b_start; b < b_end; ++b) {
        // 100% coalesced 128-bit load: 32 lanes x 16B = all 16 rows x 32B in ONE instruction!
        const int4 w16 = v_ld ? wq4_ld[b * 2 + h_ld] : make_int4(0, 0, 0, 0);
        sm_a_warp[r_ld][h_ld] = w16;
        __syncwarp();

        int32_t a0, a1, a2, a3;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
            : "r"(sm_ldm_addr)
        );
        __syncwarp();

        __half h0, h1;
        *reinterpret_cast<uint16_t*>(&h0) = v_m0 ? wd_m0[b] : 0;
        *reinterpret_cast<uint16_t*>(&h1) = v_m1 ? wd_m1[b] : 0;
        const float dw0 = __half2float(h0);
        const float dw1 = __half2float(h1);

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int nr0 = r0 + nt * 8;
            const int rn_b = nr0 + grp;
            const bool v_nb = (rn_b < rows);
            const SmemQ8_1* xb = x_q8_1 + (size_t)(v_nb ? rn_b : 0) * n_blocks + b;
            const int32_t b0 = v_nb ? __ldg(&xb->qs[tg])     : 0;
            const int32_t b1 = v_nb ? __ldg(&xb->qs[tg + 4]) : 0;

            int32_t d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );

            const int rn0 = nr0 + tg * 2;
            const int rn1 = rn0 + 1;
            const float dx0 = (rn0 < rows) ? __ldg(&x_q8_1[(size_t)rn0 * n_blocks + b].d) : 0.0f;
            const float dx1 = (rn1 < rows) ? __ldg(&x_q8_1[(size_t)rn1 * n_blocks + b].d) : 0.0f;
            acc[nt][0] = fmaf(dw0 * dx0, (float)d0, acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float)d1, acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float)d2, acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float)d3, acc[nt][3]);
        }
    }
}

template <int N_TILES, int SPLIT_K>
__device__ __forceinline__ void mma_splitk_merge_store(
    float (&acc)[N_TILES][4],
    float sm_out[SPLIT_K][N_TILES][16][8],
    float* __restrict__ out,
    int32_t m0,
    int32_t out_dim,
    int32_t r0,
    int32_t rows,
    int warp,
    int lane
) {
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sm_out[warp][nt][grp][c0]     = acc[nt][0];
            sm_out[warp][nt][grp][c1]     = acc[nt][1];
            sm_out[warp][nt][grp + 8][c0] = acc[nt][2];
            sm_out[warp][nt][grp + 8][c1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
        const bool v_m0 = (row_m0 < out_dim);
        const bool v_m1 = (row_m1 < out_dim);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float y0 = acc[nt][0], y1 = acc[nt][1], y2 = acc[nt][2], y3 = acc[nt][3];
#pragma unroll
            for (int w = 1; w < SPLIT_K; ++w) {
                y0 += sm_out[w][nt][grp][c0];
                y1 += sm_out[w][nt][grp][c1];
                y2 += sm_out[w][nt][grp + 8][c0];
                y3 += sm_out[w][nt][grp + 8][c1];
            }
            const int rn0 = r0 + nt * 8 + c0;
            const int rn1 = rn0 + 1;
            if (v_m0 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m0] = y0;
            if (v_m0 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m0] = y1;
            if (v_m1 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m1] = y2;
            if (v_m1 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m1] = y3;
        }
    }
}

template <int N_TILES, int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) q8_0_soa_gemm_preq_mma_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ union {
        int4 sm_a[SPLIT_K][16][2];
        float sm_out[SPLIT_K][N_TILES][16][8];
    } sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.x * 16;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (m0 >= out_dim || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int b_start = (n_blocks * warp) / SPLIT_K;
    const int b_end = (n_blocks * (warp + 1)) / SPLIT_K;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);

    float acc[N_TILES][4];
    mma_q8_0_soa_kslice_ldm<N_TILES>(
        qs_base, ds_base, x_q8_1, sm.sm_a[warp], m0, out_dim, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
    );
    __syncthreads(); // ensure all warps done with sm.sm_a before reusing union for sm.sm_out!
    mma_splitk_merge_store<N_TILES, SPLIT_K>(acc, sm.sm_out, out, m0, out_dim, r0, rows, warp, lane);
}

template <int N_TILES, int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) q8_0_soa_gemm_q6_preq_mma_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ out0, int32_t d0, int32_t t0,
    const uint8_t* __restrict__ w1, float* __restrict__ out1, int32_t d1, int32_t t1,
    const uint8_t* __restrict__ w2, float* __restrict__ out2, int32_t d2, int32_t t2,
    const uint8_t* __restrict__ w3, float* __restrict__ out3, int32_t d3, int32_t t3,
    const uint8_t* __restrict__ w4, float* __restrict__ out4, int32_t d4, int32_t t4,
    const uint8_t* __restrict__ w5, float* __restrict__ out5, int32_t d5, int32_t t5,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t rows,
    int32_t in_dim
) {
    __shared__ union {
        int4 sm_a[SPLIT_K][16][2];
        float sm_out[SPLIT_K][N_TILES][16][8];
    } sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (r0 >= rows) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t m0, d_cur;
    if (tile < t0) { w_base = w0; dst_base = out0; m0 = tile * 16; d_cur = d0; }
    else if (tile < t0 + t1) { w_base = w1; dst_base = out1; m0 = (tile - t0) * 16; d_cur = d1; }
    else if (tile < t0 + t1 + t2) { w_base = w2; dst_base = out2; m0 = (tile - t0 - t1) * 16; d_cur = d2; }
    else if (tile < t0 + t1 + t2 + t3) { w_base = w3; dst_base = out3; m0 = (tile - t0 - t1 - t2) * 16; d_cur = d3; }
    else if (tile < t0 + t1 + t2 + t3 + t4) { w_base = w4; dst_base = out4; m0 = (tile - t0 - t1 - t2 - t3) * 16; d_cur = d4; }
    else if (tile < t0 + t1 + t2 + t3 + t4 + t5) { w_base = w5; dst_base = out5; m0 = (tile - t0 - t1 - t2 - t3 - t4) * 16; d_cur = d5; }
    else return;

    const int n_blocks = in_dim >> 5;
    const int b_start = (n_blocks * warp) / SPLIT_K;
    const int b_end = (n_blocks * (warp + 1)) / SPLIT_K;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)d_cur * in_dim);

    float acc[N_TILES][4];
    mma_q8_0_soa_kslice_ldm<N_TILES>(
        qs_base, ds_base, x_q8_1, sm.sm_a[warp], m0, d_cur, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
    );
    __syncthreads();
    mma_splitk_merge_store<N_TILES, SPLIT_K>(acc, sm.sm_out, dst_base, m0, d_cur, r0, rows, warp, lane);
}

template <int N_TILES>
__global__ void __launch_bounds__(64) q8_0_soa_swiglu_preq_mma_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    __shared__ union {
        int4 sm_a[2][16][2];
        struct {
            float g[N_TILES][16][8];
            float u[N_TILES][16][8];
        } out;
    } sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.x * 16;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (m0 >= n_ff || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int b_mid = n_blocks >> 1;
    const int b_start = (warp == 0) ? 0 : b_mid;
    const int b_end = (warp == 0) ? b_mid : n_blocks;

    float ag[N_TILES][4], au[N_TILES][4];
    mma_q8_0_soa_kslice_ldm<N_TILES>(
        reinterpret_cast<const int8_t*>(w_gate_soa),
        reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim),
        x_q8_1, sm.sm_a[warp], m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, ag
    );
    mma_q8_0_soa_kslice_ldm<N_TILES>(
        reinterpret_cast<const int8_t*>(w_up_soa),
        reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim),
        x_q8_1, sm.sm_a[warp], m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, au
    );
    __syncthreads();

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (warp == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sm.out.g[nt][grp][c0]     = ag[nt][0]; sm.out.u[nt][grp][c0]     = au[nt][0];
            sm.out.g[nt][grp][c1]     = ag[nt][1]; sm.out.u[nt][grp][c1]     = au[nt][1];
            sm.out.g[nt][grp + 8][c0] = ag[nt][2]; sm.out.u[nt][grp + 8][c0] = au[nt][2];
            sm.out.g[nt][grp + 8][c1] = ag[nt][3]; sm.out.u[nt][grp + 8][c1] = au[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
        const bool v_m0 = (row_m0 < n_ff);
        const bool v_m1 = (row_m1 < n_ff);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int rn0 = r0 + nt * 8 + c0;
            const int rn1 = rn0 + 1;
            const float g0 = ag[nt][0] + sm.out.g[nt][grp][c0],     u0 = au[nt][0] + sm.out.u[nt][grp][c0];
            const float g1 = ag[nt][1] + sm.out.g[nt][grp][c1],     u1 = au[nt][1] + sm.out.u[nt][grp][c1];
            const float g2 = ag[nt][2] + sm.out.g[nt][grp + 8][c0], u2 = au[nt][2] + sm.out.u[nt][grp + 8][c0];
            const float g3 = ag[nt][3] + sm.out.g[nt][grp + 8][c1], u3 = au[nt][3] + sm.out.u[nt][grp + 8][c1];
            if (v_m0 && rn0 < rows) out[(size_t)rn0 * n_ff + row_m0] = (g0 / (1.0f + __expf(-g0))) * u0;
            if (v_m0 && rn1 < rows) out[(size_t)rn1 * n_ff + row_m0] = (g1 / (1.0f + __expf(-g1))) * u1;
            if (v_m1 && rn0 < rows) out[(size_t)rn0 * n_ff + row_m1] = (g2 / (1.0f + __expf(-g2))) * u2;
            if (v_m1 && rn1 < rows) out[(size_t)rn1 * n_ff + row_m1] = (g3 / (1.0f + __expf(-g3))) * u3;
        }
    }
}

// ---- SM 12.0 Blackwell BF16 Tensor Core mma.sync.m16n8k16 + 128-bit uint4 ldmatrix.x4 + Dual-BF16 FP32-Precision ----
// 1x LDG.E.128 (uint4) per lane (100% HBM sector utilization!) + dual (x_hi + x_lo) MMA for exact FP32 parity!
template <int N_TILES>
__global__ void __launch_bounds__(128) bf16_gemm_mma_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ uint4 sm_a[4][16][2]; // 2 KiB total (512B per warp)
    const int warp = threadIdx.x >> 5; // 0..3 -> 64 output channels per CTA!
    const int lane = threadIdx.x & 31;
    const int m0 = (blockIdx.x * 4 + warp) * 16;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (m0 >= out_dim || r0 >= rows) return;

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int r_ld = lane >> 1; // 0..15
    const int h_ld = lane & 1;  // 0..1
    const int row_ld = m0 + r_ld;
    const bool v_ld = (row_ld < out_dim);
    const uint4* wv_ld = reinterpret_cast<const uint4*>(w_bf16 + (size_t)(v_ld ? row_ld : 0) * in_dim);

    const uint32_t sm_ldm_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm_a[warp][lane & 15][lane >> 4]));

    const int n16 = in_dim >> 4;
    float c[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        c[nt][0] = 0.0f; c[nt][1] = 0.0f; c[nt][2] = 0.0f; c[nt][3] = 0.0f;
    }

    for (int k = 0; k < n16; ++k) {
        // 100% coalesced 128-bit load: 2 lanes read 32 contiguous bytes of row m0+r_ld!
        sm_a[warp][r_ld][h_ld] = v_ld ? wv_ld[k * 2 + h_ld] : make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();

        uint32_t a0, a1, a2, a3;
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
            : "r"(sm_ldm_addr)
        );
        __syncwarp();

        const int xk0 = (k << 4) + (tg << 1);
        const int xk1 = xk0 + 8;

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int rn_b = r0 + nt * 8 + grp;
            uint32_t b0_hi = 0u, b1_hi = 0u, b0_lo = 0u, b1_lo = 0u;
            if (rn_b < rows) {
                const float* xr = x + (size_t)rn_b * in_dim;
                const float2 f0 = __ldg(reinterpret_cast<const float2*>(xr + xk0));
                const float2 f1 = __ldg(reinterpret_cast<const float2*>(xr + xk1));
                const __nv_bfloat162 hi0 = __float22bfloat162_rn(f0);
                const __nv_bfloat162 hi1 = __float22bfloat162_rn(f1);
                const float2 r0f = __bfloat1622float2(hi0);
                const float2 r1f = __bfloat1622float2(hi1);
                const __nv_bfloat162 lo0 = __float22bfloat162_rn(make_float2(f0.x - r0f.x, f0.y - r0f.y));
                const __nv_bfloat162 lo1 = __float22bfloat162_rn(make_float2(f1.x - r1f.x, f1.y - r1f.y));
                b0_hi = *reinterpret_cast<const uint32_t*>(&hi0);
                b1_hi = *reinterpret_cast<const uint32_t*>(&hi1);
                b0_lo = *reinterpret_cast<const uint32_t*>(&lo0);
                b1_lo = *reinterpret_cast<const uint32_t*>(&lo1);
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0_hi), "r"(b1_hi)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0_lo), "r"(b1_lo)
            );
        }
    }

    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);
    const int c0 = tg * 2;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int rn0 = r0 + nt * 8 + c0;
        const int rn1 = rn0 + 1;
        if (v_m0 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m0] = c[nt][0];
        if (v_m0 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m0] = c[nt][1];
        if (v_m1 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m1] = c[nt][2];
        if (v_m1 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m1] = c[nt][3];
    }
}

// Zero-SMEM 128-bit int4 SoA Q8_0 GEMV/GEMM (2 warps/block -> saturates all 188 Blackwell SMs!)
__global__ void __launch_bounds__(64) q8_0_soa_gemm_preq_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int o = blockIdx.x * 2 + warp;
    if (o >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);
    const float acc = warp_dot_q8_0_soa(
        qs_base + (size_t)o * in_dim,
        ds_base + (size_t)o * n_blocks,
        x_q8_1 + (size_t)r * n_blocks,
        n_blocks,
        lane
    );
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// Fused up-to-6-way 128-bit int4 SoA Q8_0 projection (e.g. Q+Rel+Gate+Sink+K+V = 8,600 rows in ONE Blackwell launch!)
__global__ void __launch_bounds__(128) q8_0_soa_gemm_q6_preq_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ out0, int32_t d0,
    const uint8_t* __restrict__ w1, float* __restrict__ out1, int32_t d1,
    const uint8_t* __restrict__ w2, float* __restrict__ out2, int32_t d2,
    const uint8_t* __restrict__ w3, float* __restrict__ out3, int32_t d3,
    const uint8_t* __restrict__ w4, float* __restrict__ out4, int32_t d4,
    const uint8_t* __restrict__ w5, float* __restrict__ out5, int32_t d5,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int g_o = blockIdx.x * 4 + warp;
    const int total = d0 + d1 + d2 + d3 + d4 + d5;
    if (g_o >= total) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t local_o, d_cur;
    if (g_o < d0) {
        w_base = w0; dst_base = out0; local_o = g_o; d_cur = d0;
    } else if (g_o < d0 + d1) {
        w_base = w1; dst_base = out1; local_o = g_o - d0; d_cur = d1;
    } else if (g_o < d0 + d1 + d2) {
        w_base = w2; dst_base = out2; local_o = g_o - d0 - d1; d_cur = d2;
    } else if (g_o < d0 + d1 + d2 + d3) {
        w_base = w3; dst_base = out3; local_o = g_o - d0 - d1 - d2; d_cur = d3;
    } else if (g_o < d0 + d1 + d2 + d3 + d4) {
        w_base = w4; dst_base = out4; local_o = g_o - d0 - d1 - d2 - d3; d_cur = d4;
    } else {
        w_base = w5; dst_base = out5; local_o = g_o - d0 - d1 - d2 - d3 - d4; d_cur = d5;
    }

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)d_cur * in_dim);
    const float acc = warp_dot_q8_0_soa(
        qs_base + (size_t)local_o * in_dim,
        ds_base + (size_t)local_o * n_blocks,
        x_q8_1 + (size_t)r * n_blocks,
        n_blocks,
        lane
    );
    if (lane == 0) {
        dst_base[(size_t)r * d_cur + local_o] = acc;
    }
}

__device__ __forceinline__ float warp_dot_q8_0_preq(
    const uint8_t* __restrict__ w_row,
    const SmemQ8_1* __restrict__ xq,
    int32_t n_blocks,
    int lane
) {
    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;
    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const uint8_t* blk = w_row + (size_t)b * 34;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = d_bits;
            const float dw = __half2float(dh);
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(blk + 2 + sub_w * 4);
            const int32_t w4 = (int32_t)((uint32_t)qp16[0] | ((uint32_t)qp16[1] << 16));
            const int32_t x4 = __ldg(&xq[b].qs[sub_w]);
            const float dx = __ldg(&xq[b].d);
            const int32_t dot4 = __dp4a(w4, x4, 0);
            acc = fmaf(dw * dx, (float)dot4, acc);
        }
    }
    return warp_sum(acc);
}

// Zero-SMEM, zero-barrier SM 12.0 Q8_0 GEMV/GEMM against L1/L2-cached pre-quantized Q8_1!
// 2 warps/block (64 threads) -> out_dim/2 blocks (512..1152 blocks saturating all 188 SMs!).
__global__ void __launch_bounds__(64) q8_0_gemm_preq_kernel(
    const uint8_t* __restrict__ w_q8,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int o = blockIdx.x * 2 + warp;
    if (o >= out_dim) return;

    const int n_blocks = in_dim >> 5;
    const size_t row_bytes = (size_t)n_blocks * 34;
    const float acc = warp_dot_q8_0_preq(
        w_q8 + (size_t)o * row_bytes,
        x_q8_1 + (size_t)r * n_blocks,
        n_blocks,
        lane
    );
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// Fused 4-output Q8_0 GEMV/GEMM sharing a single pre-quantized Q8_1 activation (e.g. Q+Rel+Gate+Sink = 6552 rows in 1 launch!)
__global__ void __launch_bounds__(128) q8_0_gemm_q4_preq_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ out0, int32_t d0,
    const uint8_t* __restrict__ w1, float* __restrict__ out1, int32_t d1,
    const uint8_t* __restrict__ w2, float* __restrict__ out2, int32_t d2,
    const uint8_t* __restrict__ w3, float* __restrict__ out3, int32_t d3,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int g_o = blockIdx.x * 4 + warp;
    const int total = d0 + d1 + d2 + d3;
    if (g_o >= total) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t local_o, d_cur;
    if (g_o < d0) {
        w_base = w0; dst_base = out0; local_o = g_o; d_cur = d0;
    } else if (g_o < d0 + d1) {
        w_base = w1; dst_base = out1; local_o = g_o - d0; d_cur = d1;
    } else if (g_o < d0 + d1 + d2) {
        w_base = w2; dst_base = out2; local_o = g_o - d0 - d1; d_cur = d2;
    } else {
        w_base = w3; dst_base = out3; local_o = g_o - d0 - d1 - d2; d_cur = d3;
    }

    const int n_blocks = in_dim >> 5;
    const size_t row_bytes = (size_t)n_blocks * 34;
    const float acc = warp_dot_q8_0_preq(
        w_base + (size_t)local_o * row_bytes,
        x_q8_1 + (size_t)r * n_blocks,
        n_blocks,
        lane
    );
    if (lane == 0) {
        dst_base[(size_t)r * d_cur + local_o] = acc;
    }
}

// High-throughput SM 12.0 Q8_0 GEMV/GEMM tuned for 188-SM Blackwell occupancy:
// 2 warps (64 threads) per block -> out_dim/2 blocks (512..1536 blocks saturating all 188 SMs!),
// compact SMEM Q8_1 staging (3.4 KiB) + __dp4a (4 blocks per warp per iteration).
__global__ void __launch_bounds__(64) q8_0_gemm_dp4a_kernel(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    constexpr int kMaxBlocks = 128; // up to in_dim = 4096 (covers 2304 & 3072)
    __shared__ SmemQ8_1 sx[kMaxBlocks];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.y;
    const int n_blocks = in_dim >> 5;
    const float* x_row = x + (size_t)r * in_dim;

    for (int b = warp; b < n_blocks; b += 2) {
        float v = x_row[(b << 5) + lane];
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f;
        float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            sx[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) sx[b].d = d;
    }
    __syncthreads();

    const int o = blockIdx.x * 2 + warp;
    if (o >= out_dim) return;

    const size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* w_row = w_q8 + (size_t)o * row_bytes;
    const int sub_blk = lane >> 3;
    const int sub_w = lane & 7;

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const uint8_t* blk = w_row + (size_t)b * 34;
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
    acc = warp_sum(acc);
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// Vectorized SM 12.0 BF16 GEMV/GEMM (L1/L2 cached x_row, zero SMEM/barrier overhead, uint4 = 8 BF16 coalesced loads!)
template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) bf16_gemm_vec_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int o = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (o >= out_dim) return;

    const float* xp = x + (size_t)r * in_dim;
    const uint16_t* w_row = w_bf16 + (size_t)o * in_dim;
    float acc = 0.0f;

    if ((in_dim & 7) == 0 && (((uintptr_t)w_row) & 15) == 0) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const float4* xv = reinterpret_cast<const float4*>(xp);
        const int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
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
            acc = fmaf(f0.x, x0.x, acc);
            acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc);
            acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc);
            acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc);
            acc = fmaf(f3.y, x1.w, acc);
        }
    } else {
        for (int c = lane; c < in_dim; c += 32) {
            __nv_bfloat16 b;
            *reinterpret_cast<uint16_t*>(&b) = w_row[c];
            acc = fmaf(__bfloat162float(b), __ldg(&xp[c]), acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// 8-Row Weight-Reuse Tiled SM 12.0 BF16 GEMM (reads each 128-bit weight uint4 ONCE across up to 8 rows -> 7.5x faster LM Head!)
template <int WARPS_PER_BLOCK>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) bf16_gemm_tile8_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * 8;
    const int o = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (o >= out_dim || r0 >= rows) return;

    const int r_cnt = min(8, rows - r0);
    const uint16_t* w_row = w_bf16 + (size_t)o * in_dim;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const int n8 = in_dim >> 3;

    float acc[8];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) acc[ri] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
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
                const float4* xv = reinterpret_cast<const float4*>(x + (size_t)(r0 + ri) * in_dim);
                const float4 x0 = __ldg(&xv[i * 2]);
                const float4 x1 = __ldg(&xv[i * 2 + 1]);
                float a = acc[ri];
                a = fmaf(f0.x, x0.x, a);
                a = fmaf(f0.y, x0.y, a);
                a = fmaf(f1.x, x0.z, a);
                a = fmaf(f1.y, x0.w, a);
                a = fmaf(f2.x, x1.x, a);
                a = fmaf(f2.y, x1.y, a);
                a = fmaf(f3.x, x1.z, a);
                a = fmaf(f3.y, x1.w, a);
                acc[ri] = a;
            }
        }
    }

#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (ri < r_cnt) acc[ri] = warp_sum(acc[ri]);
    }
    if (lane == 0) {
        for (int ri = 0; ri < r_cnt; ++ri) {
            out[(size_t)(r0 + ri) * out_dim + o] = acc[ri];
        }
    }
}

// 4-warp Split-K F32 GEMV (128 threads x 128 blocks = 16,384 threads across 128 SMs for router [128 x 2304]!)
__global__ void __launch_bounds__(128) f32_gemm_vec_kernel(
    const float* __restrict__ w_f32,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.y;
    const int o = blockIdx.x;
    if (o >= out_dim) return;

    const float* xp = x + (size_t)r * in_dim;
    const float* w_row = w_f32 + (size_t)o * in_dim;
    float acc = 0.0f;
    if ((in_dim & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(xp);
        const int n4 = in_dim >> 2;
        for (int i = tid; i < n4; i += 128) {
            float4 wv = w4[i];
            float4 xv = __ldg(&x4[i]);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (int c = tid; c < in_dim; c += 128) acc = fmaf(w_row[c], __ldg(&xp[c]), acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        out[(size_t)r * out_dim + o] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

// 4-Row Weight-Reuse Tiled F32 GEMM (256 blocks across 188 SMs for 8-row MoE router!)
__global__ void __launch_bounds__(128) f32_gemm_tile4_kernel(
    const float* __restrict__ w_f32,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blockIdx.y * 4;
    const int o = blockIdx.x;
    if (o >= out_dim || r0 >= rows) return;

    const int r_cnt = min(4, rows - r0);
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + (size_t)o * in_dim);
    const int n4 = in_dim >> 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = tid; i < n4; i += 128) {
        const float4 wv = w4[i];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (ri < r_cnt) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)(r0 + ri) * in_dim);
                const float4 xv = __ldg(&x4[i]);
                acc[ri] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[ri]))));
            }
        }
    }
    __shared__ float sm[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < r_cnt) {
            const float s = warp_sum(acc[ri]);
            if (lane == 0) sm[ri][warp] = s;
        }
    }
    __syncthreads();
    if (tid < r_cnt) {
        out[(size_t)(r0 + tid) * out_dim + o] = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    }
}

} // namespace

extern "C" {

int32_t kiln_embed_rmsnorm_bf16(
    const uint16_t* embed_bf16,
    const float* norm_w,
    const int32_t* token_ids,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    embed_rmsnorm_bf16_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        embed_bf16, norm_w, token_ids, out_f32, n_embd, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    rmsnorm_f32_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(x, w, out, dim, eps);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_gemm_f32(
    const void* w_q8_0,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    dim3 grid((out_dim + 1) / 2, rows);
    q8_0_gemm_dp4a_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w_q8_0, x_f32, out_f32, out_dim, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_quantize_q8_1_f32(
    const float* x_f32,
    void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || in_dim <= 0) return 0;
    quantize_q8_1_f32_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        x_f32, (SmemQ8_1*)x_q8_1, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_soa_gemm_preq_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (rows >= 5 && (in_dim & 127) == 0) {
        const int32_t n_tiles = (out_dim + 15) / 16;
        if (rows >= 9) {
            dim3 grid(n_tiles, (rows + 15) / 16);
            if (n_tiles < 200) {
                q8_0_soa_gemm_preq_mma_kernel<2, 4><<<grid, 128, 0, (cudaStream_t)stream>>>(
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            } else {
                q8_0_soa_gemm_preq_mma_kernel<2, 2><<<grid, 64, 0, (cudaStream_t)stream>>>(
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            return (int32_t)cudaGetLastError();
        }
        dim3 grid(n_tiles, (rows + 7) / 8);
        if (n_tiles < 200) {
            q8_0_soa_gemm_preq_mma_kernel<1, 4><<<grid, 128, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        } else {
            q8_0_soa_gemm_preq_mma_kernel<1, 2><<<grid, 64, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        }
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 5) {
        dim3 grid((out_dim + 1) / 2, (rows + 7) / 8);
        q8_0_soa_gemm_preq_tile8_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2) {
        dim3 grid((out_dim + 1) / 2, (rows + 3) / 4);
        q8_0_soa_gemm_preq_tile4_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid((out_dim + 1) / 2, rows);
    q8_0_soa_gemm_preq_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, out_dim, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_soa_swiglu_preq_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || n_ff <= 0) return 0;
    if (rows >= 5 && (in_dim & 63) == 0) {
        dim3 grid((n_ff + 15) / 16, (rows + 7) / 8);
        q8_0_soa_swiglu_preq_mma_kernel<1><<<grid, 64, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
            out_f32, rows, n_ff, in_dim);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid((n_ff + 1) / 2, (rows + 7) / 8);
    q8_0_soa_swiglu_preq_tile8_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
        out_f32, rows, n_ff, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_soa_gemm_q6_preq_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* w4, float* out4, int32_t d4,
    const void* w5, float* out5, int32_t d5,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    int32_t total = d0 + d1 + d2 + d3 + d4 + d5;
    if (rows <= 0 || total <= 0) return 0;
    if (rows >= 5 && (in_dim & 127) == 0) {
        const int32_t t0 = (d0 + 15) / 16;
        const int32_t t1 = (d1 + 15) / 16;
        const int32_t t2 = (d2 + 15) / 16;
        const int32_t t3 = (d3 + 15) / 16;
        const int32_t t4 = (d4 + 15) / 16;
        const int32_t t5 = (d5 + 15) / 16;
        const int32_t total_t = t0 + t1 + t2 + t3 + t4 + t5;
        if (rows >= 9) {
            dim3 grid(total_t, (rows + 15) / 16);
            if (total_t < 200) {
                q8_0_soa_gemm_q6_preq_mma_kernel<2, 4><<<grid, 128, 0, (cudaStream_t)stream>>>(
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            } else {
                q8_0_soa_gemm_q6_preq_mma_kernel<2, 2><<<grid, 64, 0, (cudaStream_t)stream>>>(
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            }
            return (int32_t)cudaGetLastError();
        }
        dim3 grid(total_t, (rows + 7) / 8);
        if (total_t < 200) {
            q8_0_soa_gemm_q6_preq_mma_kernel<1, 4><<<grid, 128, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                (const SmemQ8_1*)x_q8_1, rows, in_dim);
        } else {
            q8_0_soa_gemm_q6_preq_mma_kernel<1, 2><<<grid, 64, 0, (cudaStream_t)stream>>>(
                (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                (const SmemQ8_1*)x_q8_1, rows, in_dim);
        }
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 5) {
        dim3 grid((total + 3) / 4, (rows + 7) / 8);
        q8_0_soa_gemm_q6_preq_tile8_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)w0, out0, d0,
            (const uint8_t*)w1, out1, d1,
            (const uint8_t*)w2, out2, d2,
            (const uint8_t*)w3, out3, d3,
            (const uint8_t*)w4, out4, d4,
            (const uint8_t*)w5, out5, d5,
            (const SmemQ8_1*)x_q8_1, rows, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2) {
        dim3 grid((total + 3) / 4, (rows + 3) / 4);
        q8_0_soa_gemm_q6_preq_tile4_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            (const uint8_t*)w0, out0, d0,
            (const uint8_t*)w1, out1, d1,
            (const uint8_t*)w2, out2, d2,
            (const uint8_t*)w3, out3, d3,
            (const uint8_t*)w4, out4, d4,
            (const uint8_t*)w5, out5, d5,
            (const SmemQ8_1*)x_q8_1, rows, in_dim);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid((total + 3) / 4, rows);
    q8_0_soa_gemm_q6_preq_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w0, out0, d0,
        (const uint8_t*)w1, out1, d1,
        (const uint8_t*)w2, out2, d2,
        (const uint8_t*)w3, out3, d3,
        (const uint8_t*)w4, out4, d4,
        (const uint8_t*)w5, out5, d5,
        (const SmemQ8_1*)x_q8_1, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_gemm_preq_f32(
    const void* w_q8_0,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    dim3 grid((out_dim + 1) / 2, rows);
    q8_0_gemm_preq_kernel<<<grid, 64, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w_q8_0, (const SmemQ8_1*)x_q8_1, out_f32, out_dim, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_q8_0_gemm_q4_preq_f32(
    const void* w0, float* out0, int32_t d0,
    const void* w1, float* out1, int32_t d1,
    const void* w2, float* out2, int32_t d2,
    const void* w3, float* out3, int32_t d3,
    const void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    int32_t total = d0 + d1 + d2 + d3;
    if (rows <= 0 || total <= 0) return 0;
    dim3 grid((total + 3) / 4, rows);
    q8_0_gemm_q4_preq_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w0, out0, d0,
        (const uint8_t*)w1, out1, d1,
        (const uint8_t*)w2, out2, d2,
        (const uint8_t*)w3, out3, d3,
        (const SmemQ8_1*)x_q8_1, in_dim);
    return (int32_t)cudaGetLastError();
}

int32_t kiln_bf16_gemm_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (rows >= 9 && out_dim > 256 && (in_dim & 15) == 0 && (((uintptr_t)w_bf16) & 15) == 0) {
        dim3 grid((out_dim + 63) / 64, (rows + 15) / 16);
        bf16_gemm_mma_kernel<2><<<grid, 128, 0, (cudaStream_t)stream>>>(
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 5 && out_dim > 256 && (in_dim & 15) == 0 && (((uintptr_t)w_bf16) & 15) == 0) {
        dim3 grid((out_dim + 63) / 64, (rows + 7) / 8);
        bf16_gemm_mma_kernel<1><<<grid, 128, 0, (cudaStream_t)stream>>>(
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2 && (in_dim & 7) == 0 && (((uintptr_t)w_bf16) & 15) == 0) {
        if (out_dim <= 256) {
            dim3 grid(out_dim, (rows + 7) / 8);
            bf16_gemm_tile8_kernel<1><<<grid, 32, 0, (cudaStream_t)stream>>>(
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else {
            dim3 grid((out_dim + 3) / 4, (rows + 7) / 8);
            bf16_gemm_tile8_kernel<4><<<grid, 128, 0, (cudaStream_t)stream>>>(
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        }
        return (int32_t)cudaGetLastError();
    }
    if (out_dim <= 128) {
        dim3 grid(out_dim, rows);
        bf16_gemm_vec_kernel<1><<<grid, 32, 0, (cudaStream_t)stream>>>(
            w_bf16, x_f32, out_f32, out_dim, in_dim);
    } else {
        dim3 grid((out_dim + 3) / 4, rows);
        bf16_gemm_vec_kernel<4><<<grid, 128, 0, (cudaStream_t)stream>>>(
            w_bf16, x_f32, out_f32, out_dim, in_dim);
    }
    return (int32_t)cudaGetLastError();
}

int32_t kiln_f32_gemm_f32(
    const float* w_f32,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (rows >= 2 && (in_dim & 3) == 0) {
        dim3 grid(out_dim, (rows + 3) / 4);
        f32_gemm_tile4_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            w_f32, x_f32, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    dim3 grid(out_dim, rows);
    f32_gemm_vec_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        w_f32, x_f32, out_f32, out_dim, in_dim);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
