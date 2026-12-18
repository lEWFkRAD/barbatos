#include "barbatos_cuda.h"
#include "barbatos_dsv41_dense_cta.h"
#include "barbatos_pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<int32_t> g_qwen4_dense_cta_fix_override{-1};

// SM120 (188 SMs) dense Q8_0 SoA CTA occupancy fixes (ported from dsv41 r9+r10
// + DFlash2 q6 tile64 CTA-count guard). Default ON; opt-out via
// BARBATOS_QWEN4_DENSE_CTA_FIX=0.
static inline bool qwen4_dense_cta_fix_enabled() {
    const int32_t ov = g_qwen4_dense_cta_fix_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_QWEN4_DENSE_CTA_FIX");
        if (!v) return true;
        while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') ++v;
        if (v[0] == '0' && v[1] == '\0') return false;
        if ((v[0] == 'f' || v[0] == 'F') && (v[1] == 'a' || v[1] == 'A') &&
            (v[2] == 'l' || v[2] == 'L') && (v[3] == 's' || v[3] == 'S') &&
            (v[4] == 'e' || v[4] == 'E') && v[5] == '\0') return false;
        return true;
    }();
    return enabled;
}

static inline bool q8_lowbatch_opt_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_QWEN4_Q8_LOWBATCH_OPT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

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

__device__ __forceinline__ void dg_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void dg_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void dg_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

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
    const bool vec4 = ((((uintptr_t)src) & 15u) == 0u)
        && ((((uintptr_t)dst) & 15u) == 0u)
        && (!w || (((uintptr_t)w) & 15u) == 0u);
    barbatos_pdl_wait();
    const float* src_c = barbatos_pdl_coherent(src);
    float ss = 0.0f;
    if (vec4) {
        const float4* s4 = reinterpret_cast<const float4*>(src_c);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = s4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const int tail = n4 << 2;
        for (int c = tail + tid; c < dim; c += blockDim.x) {
            float v = src_c[c];
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int c = tid; c < dim; c += blockDim.x) {
            float v = src_c[c];
            ss = fmaf(v, v, ss);
        }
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
    barbatos_pdl_launch_dependents();
    if (vec4) {
        const float4* s4 = reinterpret_cast<const float4*>(src_c);
        float4* d4 = reinterpret_cast<float4*>(dst);
        const int tail = n4 << 2;
        if (w) {
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = s4[i];
                float4 wv = w4[i];
                d4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            }
            for (int c = tail + tid; c < dim; c += blockDim.x) {
                dst[c] = src_c[c] * inv * w[c];
            }
        } else {
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = s4[i];
                d4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
            for (int c = tail + tid; c < dim; c += blockDim.x) {
                dst[c] = src_c[c] * inv;
            }
        }
    } else {
        if (w) {
            for (int c = tid; c < dim; c += blockDim.x) dst[c] = src_c[c] * inv * w[c];
        } else {
            for (int c = tid; c < dim; c += blockDim.x) dst[c] = src_c[c] * inv;
        }
    }
}

// Pre-quantize x_f32[rows, in_dim] -> Q8_1 blocks ONCE per activation vector (fits in L1/L2 cache!).
// Supports 2D grid (blockIdx.x = block-group of 8 Q8_1 blocks, blockIdx.y = row) for small rows (1..32)
// so all 188 Blackwell SMs stay saturated even at rows=1..8, and 1D grid (blockIdx.x = row) for large rows!
__global__ void __launch_bounds__(256) quantize_q8_1_f32_kernel(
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
    barbatos_pdl_wait();

    for (int b = warp; b < n_blocks; b += n_warps) {
        if (b + n_warps >= n_blocks) barbatos_pdl_launch_dependents();
        float v = x_row[(b << 5) + lane];
        float amax = warp_max(fabsf(v));
        float d = amax / 127.0f;
        float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
        int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
        int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
        int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
        if (lane == 0 || lane == 16) {
            *reinterpret_cast<int4*>(&dst[b].qs[lane >> 2]) = make_int4(w, w1, w2, w3);
        }
        if (lane == 0) dst[b].d = d;
    }
}

__global__ void __launch_bounds__(256) quantize_q8_1_f32_2d_kernel(
    const float* __restrict__ x,
    SmemQ8_1* __restrict__ x_q8_1,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = in_dim >> 5;
    const int b = blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;
    const int r = blockIdx.y;
    const float* x_row = x + (size_t)r * in_dim;
    SmemQ8_1* dst = x_q8_1 + (size_t)r * n_blocks;
    barbatos_pdl_wait();
    float v = x_row[(b << 5) + lane];
    float amax = warp_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
    int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
    int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
    int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
    int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
    int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
    barbatos_pdl_launch_dependents();
    if (lane == 0 || lane == 16) {
        *reinterpret_cast<int4*>(&dst[b].qs[lane >> 2]) = make_int4(w, w1, w2, w3);
    }
    if (lane == 0) dst[b].d = d;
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
        int4 w16 = make_int4(0, 0, 0, 0);
        float dw = 0.0f;
        if (b < n_blocks) {
            w16 = wq4[b * 2 + half_b];
            const uint16_t d_bits = w_ds_row[b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = d_bits;
            dw = __half2float(dh);
        }
        if (b0 == 0) barbatos_pdl_wait();
        if (b < n_blocks) {
            const int4 x16 = *reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]);
            const float dx = xq[b].d;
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
        int4 w16 = make_int4(0, 0, 0, 0);
        float dw = 0.0f;
        if (b < n_blocks) {
            w16 = wq4[b * 2 + half_b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = w_ds_row[b];
            dw = __half2float(dh);
        }
        if (b0 == 0) barbatos_pdl_wait();
        if (b < n_blocks) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                if (ri < r_cnt) {
                    const SmemQ8_1* xq = x_q8_1 + (size_t)(r0 + ri) * n_blocks;
                    const int4 x16 = *reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]);
                    const float dx = xq[b].d;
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
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_launch_dependents();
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
        int4 w16 = make_int4(0, 0, 0, 0);
        float dw = 0.0f;
        if (b < n_blocks) {
            w16 = wq4[b * 2 + half_b];
            __half dh;
            *reinterpret_cast<uint16_t*>(&dh) = w_ds_row[b];
            dw = __half2float(dh);
        }
        if (b0 == 0) barbatos_pdl_wait();
        if (b < n_blocks) {
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                if (ri < r_cnt) {
                    const SmemQ8_1* xq = x_q8_1 + (size_t)(r0 + ri) * n_blocks;
                    const int4 x16 = *reinterpret_cast<const int4*>(&xq[b].qs[half_b * 4]);
                    const float dx = xq[b].d;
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
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        const int r_cnt = min(8, rows - r0);
        for (int ri = 0; ri < r_cnt; ++ri) {
            const float g = ag[ri];
            const float silu_g = g / (1.0f + __expf(-g));
            out[(size_t)(r0 + ri) * n_ff + o] = silu_g * au[ri];
        }
    }
}

// ---- SM 12.0 Blackwell INT8 Tensor Core mma.sync.m16n8k32 SoA Q8_0 x Q8_1 GEMM ----
// Exact 1:1 K=32 match with Q8_0's 32-element block size! Zero SMEM in K-loop (direct register loads -> mma.sync)!
template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_soa_kslice(
    const int8_t* __restrict__ qs_base,
    const uint16_t* __restrict__ ds_base,
    const SmemQ8_1* __restrict__ x_q8_1,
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
    const int grp = lane >> 2; // 0..7
    const int tg = lane & 3;   // 0..3
    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);

    const int32_t* wq_m0 = reinterpret_cast<const int32_t*>(qs_base + (size_t)(v_m0 ? row_m0 : 0) * in_dim);
    const int32_t* wq_m1 = reinterpret_cast<const int32_t*>(qs_base + (size_t)(v_m1 ? row_m1 : 0) * in_dim);
    const uint16_t* wd_m0 = ds_base + (size_t)(v_m0 ? row_m0 : 0) * n_blocks;
    const uint16_t* wd_m1 = ds_base + (size_t)(v_m1 ? row_m1 : 0) * n_blocks;

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    barbatos_pdl_wait();
    for (int b = b_start; b < b_end; ++b) {
        const int w_off = (b << 3) + tg;
        const int32_t a0 = v_m0 ? __ldg(&wq_m0[w_off])     : 0;
        const int32_t a1 = v_m1 ? __ldg(&wq_m1[w_off])     : 0;
        const int32_t a2 = v_m0 ? __ldg(&wq_m0[w_off + 4]) : 0;
        const int32_t a3 = v_m1 ? __ldg(&wq_m1[w_off + 4]) : 0;
        __half h0, h1;
        *reinterpret_cast<uint16_t*>(&h0) = v_m0 ? __ldg(&wd_m0[b]) : 0;
        *reinterpret_cast<uint16_t*>(&h1) = v_m1 ? __ldg(&wd_m1[b]) : 0;
        const float dw0 = __half2float(h0);
        const float dw1 = __half2float(h1);

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int nr0 = r0 + nt * 8;
            const int rn_b = nr0 + grp;
            const bool v_nb = (rn_b < rows);
            const SmemQ8_1* xb = x_q8_1 + (size_t)(v_nb ? rn_b : 0) * n_blocks + b;
            const int32_t b0 = v_nb ? xb->qs[tg]     : 0;
            const int32_t b1 = v_nb ? xb->qs[tg + 4] : 0;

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
            const float dx0 = (rn0 < rows) ? x_q8_1[(size_t)rn0 * n_blocks + b].d : 0.0f;
            const float dx1 = (rn1 < rows) ? x_q8_1[(size_t)rn1 * n_blocks + b].d : 0.0f;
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
    barbatos_pdl_launch_dependents();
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

template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_soa_kslice_vec128(
    const int8_t* __restrict__ qs_base,
    const uint16_t* __restrict__ ds_base,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t sm_a[3][16][16],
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
);

template <int N_TILES, int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) q8_0_soa_swiglu_preq_mma_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    __shared__ union {
        alignas(16) int32_t sm_a[SPLIT_K][3][16][16];
        struct {
            float g[SPLIT_K][N_TILES][16][8];
            float u[SPLIT_K][N_TILES][16][8];
        } red;
    } sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.x * 16;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (m0 >= n_ff || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int b_start = (n_blocks * warp) / SPLIT_K;
    const int b_end = (n_blocks * (warp + 1)) / SPLIT_K;

    float ag[N_TILES][4], au[N_TILES][4];
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_gate_soa),
            reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim),
            x_q8_1, sm.sm_a[warp], m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, ag
        );
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_up_soa),
            reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim),
            x_q8_1, sm.sm_a[warp], m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, au
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_gate_soa),
            reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim),
            x_q8_1, m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, ag
        );
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_up_soa),
            reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim),
            x_q8_1, m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, au
        );
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sm.red.g[warp][nt][grp][c0]     = ag[nt][0]; sm.red.g[warp][nt][grp][c1]     = ag[nt][1];
            sm.red.g[warp][nt][grp + 8][c0] = ag[nt][2]; sm.red.g[warp][nt][grp + 8][c1] = ag[nt][3];
            sm.red.u[warp][nt][grp][c0]     = au[nt][0]; sm.red.u[warp][nt][grp][c1]     = au[nt][1];
            sm.red.u[warp][nt][grp + 8][c0] = au[nt][2]; sm.red.u[warp][nt][grp + 8][c1] = au[nt][3];
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (warp == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
        const bool v_m0 = (row_m0 < n_ff);
        const bool v_m1 = (row_m1 < n_ff);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            float g0 = ag[nt][0], g1 = ag[nt][1], g2 = ag[nt][2], g3 = ag[nt][3];
            float u0 = au[nt][0], u1 = au[nt][1], u2 = au[nt][2], u3 = au[nt][3];
#pragma unroll
            for (int w = 1; w < SPLIT_K; ++w) {
                g0 += sm.red.g[w][nt][grp][c0];     g1 += sm.red.g[w][nt][grp][c1];
                g2 += sm.red.g[w][nt][grp + 8][c0]; g3 += sm.red.g[w][nt][grp + 8][c1];
                u0 += sm.red.u[w][nt][grp][c0];     u1 += sm.red.u[w][nt][grp][c1];
                u2 += sm.red.u[w][nt][grp + 8][c0]; u3 += sm.red.u[w][nt][grp + 8][c1];
            }
            const int rn0 = r0 + nt * 8 + c0;
            const int rn1 = rn0 + 1;
            if (v_m0 && rn0 < rows) out[(size_t)rn0 * n_ff + row_m0] = (g0 / (1.0f + __expf(-g0))) * u0;
            if (v_m0 && rn1 < rows) out[(size_t)rn1 * n_ff + row_m0] = (g1 / (1.0f + __expf(-g1))) * u1;
            if (v_m1 && rn0 < rows) out[(size_t)rn0 * n_ff + row_m1] = (g2 / (1.0f + __expf(-g2))) * u2;
            if (v_m1 && rn1 < rows) out[(size_t)rn1 * n_ff + row_m1] = (g3 / (1.0f + __expf(-g3))) * u3;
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
        alignas(16) int32_t sm_a[SPLIT_K][3][16][16];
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
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            qs_base, ds_base, x_q8_1, sm.sm_a[warp], m0, out_dim, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            qs_base, ds_base, x_q8_1, m0, out_dim, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
        );
    }
    mma_splitk_merge_store<N_TILES, SPLIT_K>(acc, sm.sm_out, out, m0, out_dim, r0, rows, warp, lane);
}

// High-bandwidth SM 12.0 128-bit cp.async.cg 3-stage pipelined INT8 Tensor Core Q8_0 SoA K-slice!
// Every 4 consecutive lanes load 64 contiguous bytes (2 Q8_0 blocks = 2 full 32B HBM3e sectors, 100% sector efficiency)
// into a bank-conflict-free XOR-swizzled 3 KiB/warp SMEM ring (ZERO __syncthreads() across warps!).
// Precondition: (b_end - b_start) > 0, ((b_end - b_start) & 1) == 0, (b_start & 1) == 0, (n_blocks & 3) == 0.
template <int N_TILES>
__device__ __forceinline__ void mma_q8_0_soa_kslice_vec128(
    const int8_t* __restrict__ qs_base,
    const uint16_t* __restrict__ ds_base,
    const SmemQ8_1* __restrict__ x_q8_1,
    int32_t sm_a[3][16][16],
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
    const int grp = lane >> 2; // 0..7
    const int tg = lane & 3;   // 0..3
    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);

    const uint32_t* wd32_m0 = reinterpret_cast<const uint32_t*>(ds_base + (size_t)(v_m0 ? row_m0 : 0) * n_blocks);
    const uint32_t* wd32_m1 = reinterpret_cast<const uint32_t*>(ds_base + (size_t)(v_m1 ? row_m1 : 0) * n_blocks);

    // 4 consecutive lanes load 64B (2 Q8_0 blocks) of 1 row: r_in0 = grp (0..7), r_in1 = grp + 8 (8..15), c4 = tg (0..3)
    const int c4_swiz = tg ^ ((grp >> 1) & 3);
    const int8_t* g_row0 = qs_base + (size_t)(v_m0 ? row_m0 : 0) * in_dim + (size_t)tg * 16;
    const int8_t* g_row1 = qs_base + (size_t)(v_m1 ? row_m1 : 0) * in_dim + (size_t)tg * 16;
    const int src_b0 = v_m0 ? 16 : 0;
    const int src_b1 = v_m1 ? 16 : 0;

    auto issue_pair = [&](int stage, int pair_idx) {
        const size_t k_byte = (size_t)(b_start + pair_idx * 2) * 32;
        const uint32_t sm0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_a[stage][grp][c4_swiz * 4]));
        const uint32_t sm1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_a[stage][grp + 8][c4_swiz * 4]));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(sm0), "l"(g_row0 + k_byte), "r"(src_b0));
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(sm1), "l"(g_row1 + k_byte), "r"(src_b1));
        asm volatile("cp.async.commit_group;\n");
    };

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int n_pairs = (b_end - b_start) >> 1;
    // Overlap initial read-only weight prefetch with producer kernel epilogue before PDL wait!
    if (n_pairs > 0) issue_pair(0, 0);
    if (n_pairs > 1) issue_pair(1, 1);
    barbatos_pdl_wait();

    const int sw_base = (grp >> 1) & 3;
    const int sw_c0 = (0 ^ sw_base) * 4 + tg;
    const int sw_c1 = (1 ^ sw_base) * 4 + tg;
    const int sw_c2 = (2 ^ sw_base) * 4 + tg;
    const int sw_c3 = (3 ^ sw_base) * 4 + tg;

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

        // Load 2 consecutive FP16 weight scales per row in 1 LDG.32 -> float2!
        const uint32_t wd_u0 = v_m0 ? __ldg(&wd32_m0[b0_idx >> 1]) : 0u;
        const uint32_t wd_u1 = v_m1 ? __ldg(&wd32_m1[b0_idx >> 1]) : 0u;
        __half2 h2_0, h2_1;
        *reinterpret_cast<uint32_t*>(&h2_0) = wd_u0;
        *reinterpret_cast<uint32_t*>(&h2_1) = wd_u1;
        const float2 dw0_pair = __half22float2(h2_0);
        const float2 dw1_pair = __half22float2(h2_1);

        // Block 0 of pair
        {
            const int32_t a0 = sm_a[s][grp    ][sw_c0];
            const int32_t a1 = sm_a[s][grp + 8][sw_c0];
            const int32_t a2 = sm_a[s][grp    ][sw_c1];
            const int32_t a3 = sm_a[s][grp + 8][sw_c1];
            const int b = b0_idx;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int nr0 = r0 + nt * 8;
                const int rn_b = nr0 + grp;
                const bool v_nb = (rn_b < rows);
                const SmemQ8_1* xb = x_q8_1 + (size_t)(v_nb ? rn_b : 0) * n_blocks + b;
                const int32_t b0 = v_nb ? xb->qs[tg]     : 0;
                const int32_t b1 = v_nb ? xb->qs[tg + 4] : 0;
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
                const float dx0 = (rn0 < rows) ? x_q8_1[(size_t)rn0 * n_blocks + b].d : 0.0f;
                const float dx1 = (rn1 < rows) ? x_q8_1[(size_t)rn1 * n_blocks + b].d : 0.0f;
                acc[nt][0] = fmaf(dw0_pair.x * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0_pair.x * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1_pair.x * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1_pair.x * dx1, (float)d3, acc[nt][3]);
            }
        }
        // Block 1 of pair
        {
            const int32_t a0 = sm_a[s][grp    ][sw_c2];
            const int32_t a1 = sm_a[s][grp + 8][sw_c2];
            const int32_t a2 = sm_a[s][grp    ][sw_c3];
            const int32_t a3 = sm_a[s][grp + 8][sw_c3];
            const int b = b0_idx + 1;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int nr0 = r0 + nt * 8;
                const int rn_b = nr0 + grp;
                const bool v_nb = (rn_b < rows);
                const SmemQ8_1* xb = x_q8_1 + (size_t)(v_nb ? rn_b : 0) * n_blocks + b;
                const int32_t b0 = v_nb ? xb->qs[tg]     : 0;
                const int32_t b1 = v_nb ? xb->qs[tg + 4] : 0;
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
                const float dx0 = (rn0 < rows) ? x_q8_1[(size_t)rn0 * n_blocks + b].d : 0.0f;
                const float dx1 = (rn1 < rows) ? x_q8_1[(size_t)rn1 * n_blocks + b].d : 0.0f;
                acc[nt][0] = fmaf(dw0_pair.y * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0_pair.y * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1_pair.y * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1_pair.y * dx1, (float)d3, acc[nt][3]);
            }
        }
        __syncwarp();
    }
}

// High-bandwidth 4-warp 128-bit cp.async INT8 Tensor Core Q8_0 SoA GEMM for wide out_dim (e.g. lm_head [248320, 2048]) at rows=5..8!
// Each warp streams 16 output channels independently via 3-stage 128-bit cp.async (12 KiB SMEM/CTA, 0 __syncthreads())!
template <int N_TILES>
__global__ void __launch_bounds__(128) q8_0_soa_gemm_preq_mma_nosmem_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ alignas(16) int32_t sm_a[4][3][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.x * 64 + warp * 16;
    const int r0 = blockIdx.y * (N_TILES * 8);
    if (m0 >= out_dim || r0 >= rows) return;

    const int n_blocks = in_dim >> 5;
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_soa);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);

    float acc[N_TILES][4];
    mma_q8_0_soa_kslice_vec128<N_TILES>(
        qs_base, ds_base, x_q8_1, sm_a[warp], m0, out_dim, r0, rows, in_dim, n_blocks, 0, n_blocks, lane, acc
    );
    barbatos_pdl_launch_dependents();
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int rn0 = r0 + nt * 8 + tg * 2;
        const int rn1 = rn0 + 1;
        if (v_m0 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m0] = acc[nt][0];
        if (v_m0 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m0] = acc[nt][1];
        if (v_m1 && rn0 < rows) out[(size_t)rn0 * out_dim + row_m1] = acc[nt][2];
        if (v_m1 && rn1 < rows) out[(size_t)rn1 * out_dim + row_m1] = acc[nt][3];
    }
}

// High-occupancy 32x32 SMEM-Tiled INT8 Tensor Core Q8_0 SoA GEMM for narrow projections (e.g. hc_down [256, 8192]) at rows>=64!
// 4 warps (2x2 of 16x16), coalesced K=128 (4 K-blocks = 1 full 128B cache line/row, 4x fewer barriers), 10 KiB SMEM -> 8+ CTAs/SM!
__global__ void __launch_bounds__(128, 4) q8_0_soa_gemm_preq_tile32_mma_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int m0 = blockIdx.x * 32;
    const int r0 = blockIdx.y * 32;
    if (m0 >= out_dim || r0 >= rows) return;

    __shared__ int32_t s_wq[4][32][9];
    __shared__ float s_wd[4][32];
    __shared__ int32_t s_xq[4][32][9];
    __shared__ float s_xd[4][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 16;
    const int n_blocks = in_dim >> 5;

    const int r_loc = tid >> 3; // 0..15 (2 passes -> 32 rows)
    const int c16 = tid & 7;    // 0..7 (8 adjacent threads = 128B coalesced cache line!)
    const int kb = c16 >> 1;    // 0..3
    const int q0 = (c16 & 1) << 2;
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(w_soa + (size_t)out_dim * in_dim);

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    barbatos_pdl_wait();
    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
        const int blk_group = b0 >> 2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = p * 16 + r_loc;
            const int gm = m0 + lr;
            if (gm < out_dim) {
                const int4* wq = reinterpret_cast<const int4*>(w_soa + (size_t)gm * in_dim);
                const int4 wv = __ldg(&wq[b0 * 2 + c16]);
                s_wq[kb][lr][q0 + 0] = wv.x;
                s_wq[kb][lr][q0 + 1] = wv.y;
                s_wq[kb][lr][q0 + 2] = wv.z;
                s_wq[kb][lr][q0 + 3] = wv.w;
                if (c16 == 0) {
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
                s_wq[kb][lr][q0 + 0] = 0;
                s_wq[kb][lr][q0 + 1] = 0;
                s_wq[kb][lr][q0 + 2] = 0;
                s_wq[kb][lr][q0 + 3] = 0;
                if (c16 == 0) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) s_wd[k][lr] = 0.0f;
                }
            }
            const int gr = r0 + lr;
            if (gr < rows) {
                const SmemQ8_1* xb = &x_q8_1[(size_t)gr * n_blocks + b0 + kb];
                const int4 xv = __ldg(reinterpret_cast<const int4*>(&xb->qs[q0]));
                s_xq[kb][lr][q0 + 0] = xv.x;
                s_xq[kb][lr][q0 + 1] = xv.y;
                s_xq[kb][lr][q0 + 2] = xv.z;
                s_xq[kb][lr][q0 + 3] = xv.w;
                if (q0 == 0) s_xd[kb][lr] = __ldg(&xb->d);
            } else {
                s_xq[kb][lr][q0 + 0] = 0;
                s_xq[kb][lr][q0 + 1] = 0;
                s_xq[kb][lr][q0 + 2] = 0;
                s_xq[kb][lr][q0 + 3] = 0;
                if (q0 == 0) s_xd[kb][lr] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t a0 = (uint32_t)s_wq[k][wm_base + grp    ][tg    ];
            const uint32_t a1 = (uint32_t)s_wq[k][wm_base + grp + 8][tg    ];
            const uint32_t a2 = (uint32_t)s_wq[k][wm_base + grp    ][tg + 4];
            const uint32_t a3 = (uint32_t)s_wq[k][wm_base + grp + 8][tg + 4];
            const float dw0 = s_wd[k][wm_base + grp];
            const float dw1 = s_wd[k][wm_base + grp + 8];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0v = (uint32_t)s_xq[k][nr + grp][tg    ];
                const uint32_t b1v = (uint32_t)s_xq[k][nr + grp][tg + 4];
                const float dx0 = s_xd[k][nr + tg * 2];
                const float dx1 = s_xd[k][nr + tg * 2 + 1];
                int32_t d0, d1, d2, d3;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[nt][0] = fmaf(dw0 * dx0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float)d3, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int om0 = m0 + wm_base + grp;
    const int om1 = om0 + 8;
    const bool v0 = (om0 < out_dim);
    const bool v1 = (om1 < out_dim);
    barbatos_pdl_launch_dependents();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int or0 = r0 + wn_base + nt * 8 + tg * 2;
        const int or1 = or0 + 1;
        if (v0 && or0 < rows) out[(size_t)or0 * out_dim + om0] = acc[nt][0];
        if (v0 && or1 < rows) out[(size_t)or1 * out_dim + om0] = acc[nt][1];
        if (v1 && or0 < rows) out[(size_t)or0 * out_dim + om1] = acc[nt][2];
        if (v1 && or1 < rows) out[(size_t)or1 * out_dim + om1] = acc[nt][3];
    }
}

// High-occupancy 32x32 SMEM-Tiled INT8 Tensor Core Fused SwiGLU for Prefill (shares s_xq across Gate+Up in 1 K-loop!)
// 4 warps (2x2 of 16x16), double-buffered SMEM (~9 KiB -> 6 CTAs/SM), 8x less weight HBM + 2x less activation traffic!
template <bool EMIT_Q8 = false>
__global__ void __launch_bounds__(128) q8_0_soa_swiglu_preq_tile32_mma_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    SmemQ8_1* __restrict__ out_q8,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    __shared__ union {
        struct {
            int32_t wg[2][32][9];
            float wdg[2][32];
            int32_t wu[2][32][9];
            float wdu[2][32];
            int32_t xq[2][32][9];
            float xd[2][32];
        } st;
        float out_tile[32][33];
    } sm;

    const int m0 = blockIdx.x * 32;
    const int r0 = blockIdx.y * 32;
    if (m0 >= n_ff || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int wm_base = (warp >> 1) * 16;
    const int wn_base = (warp & 1) * 16;

    const int ld_idx = (tid >> 1) & 31;
    const int ld_h = tid & 1;
    const int q0 = ld_h << 2;
    const bool is_w = (tid < 64);
    const int ld_m = m0 + ld_idx;
    const int ld_r = r0 + ld_idx;
    const bool vm_ld = is_w && (ld_m < n_ff);
    const bool vr_ld = (!is_w) && (ld_r < rows);

    const int n_blocks = in_dim >> 5;
    const int4* gq4_row = reinterpret_cast<const int4*>(w_gate_soa + (size_t)(vm_ld ? ld_m : 0) * in_dim);
    const uint16_t* gd_row = reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim)
        + (size_t)(vm_ld ? ld_m : 0) * n_blocks;
    const int4* uq4_row = reinterpret_cast<const int4*>(w_up_soa + (size_t)(vm_ld ? ld_m : 0) * in_dim);
    const uint16_t* ud_row = reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim)
        + (size_t)(vm_ld ? ld_m : 0) * n_blocks;
    const SmemQ8_1* xq_row = x_q8_1 + (size_t)(vr_ld ? ld_r : 0) * n_blocks;

    float ag[2][4], au[2][4];
    ag[0][0] = ag[0][1] = ag[0][2] = ag[0][3] = 0.0f;
    ag[1][0] = ag[1][1] = ag[1][2] = ag[1][3] = 0.0f;
    au[0][0] = au[0][1] = au[0][2] = au[0][3] = 0.0f;
    au[1][0] = au[1][1] = au[1][2] = au[1][3] = 0.0f;

    barbatos_pdl_wait();
    if (is_w) {
        if (vm_ld) {
            const int4 g16 = __ldg(&gq4_row[ld_h]);
            const int4 u16 = __ldg(&uq4_row[ld_h]);
            sm.st.wg[0][ld_idx][q0 + 0] = g16.x; sm.st.wg[0][ld_idx][q0 + 1] = g16.y;
            sm.st.wg[0][ld_idx][q0 + 2] = g16.z; sm.st.wg[0][ld_idx][q0 + 3] = g16.w;
            sm.st.wu[0][ld_idx][q0 + 0] = u16.x; sm.st.wu[0][ld_idx][q0 + 1] = u16.y;
            sm.st.wu[0][ld_idx][q0 + 2] = u16.z; sm.st.wu[0][ld_idx][q0 + 3] = u16.w;
            if (ld_h == 0) {
                __half dgh; *reinterpret_cast<uint16_t*>(&dgh) = __ldg(&gd_row[0]);
                __half duh; *reinterpret_cast<uint16_t*>(&duh) = __ldg(&ud_row[0]);
                sm.st.wdg[0][ld_idx] = __half2float(dgh);
                sm.st.wdu[0][ld_idx] = __half2float(duh);
            }
        } else {
            sm.st.wg[0][ld_idx][q0 + 0] = 0; sm.st.wg[0][ld_idx][q0 + 1] = 0;
            sm.st.wg[0][ld_idx][q0 + 2] = 0; sm.st.wg[0][ld_idx][q0 + 3] = 0;
            sm.st.wu[0][ld_idx][q0 + 0] = 0; sm.st.wu[0][ld_idx][q0 + 1] = 0;
            sm.st.wu[0][ld_idx][q0 + 2] = 0; sm.st.wu[0][ld_idx][q0 + 3] = 0;
            if (ld_h == 0) { sm.st.wdg[0][ld_idx] = 0.0f; sm.st.wdu[0][ld_idx] = 0.0f; }
        }
    } else {
        if (vr_ld) {
            const int4 x16 = __ldg(reinterpret_cast<const int4*>(&xq_row[0].qs[q0]));
            sm.st.xq[0][ld_idx][q0 + 0] = x16.x; sm.st.xq[0][ld_idx][q0 + 1] = x16.y;
            sm.st.xq[0][ld_idx][q0 + 2] = x16.z; sm.st.xq[0][ld_idx][q0 + 3] = x16.w;
            if (ld_h == 0) sm.st.xd[0][ld_idx] = __ldg(&xq_row[0].d);
        } else {
            sm.st.xq[0][ld_idx][q0 + 0] = 0; sm.st.xq[0][ld_idx][q0 + 1] = 0;
            sm.st.xq[0][ld_idx][q0 + 2] = 0; sm.st.xq[0][ld_idx][q0 + 3] = 0;
            if (ld_h == 0) sm.st.xd[0][ld_idx] = 0.0f;
        }
    }
    __syncthreads();

    for (int b = 0; b < n_blocks; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        int4 ng16 = make_int4(0, 0, 0, 0), nu16 = make_int4(0, 0, 0, 0);
        uint16_t ngd = 0, nud = 0;
        float nxd = 0.0f;
        if (b + 1 < n_blocks) {
            const int bn = b + 1;
            if (vm_ld) {
                ng16 = __ldg(&gq4_row[bn * 2 + ld_h]);
                nu16 = __ldg(&uq4_row[bn * 2 + ld_h]);
                if (ld_h == 0) { ngd = __ldg(&gd_row[bn]); nud = __ldg(&ud_row[bn]); }
            } else if (vr_ld) {
                ng16 = __ldg(reinterpret_cast<const int4*>(&xq_row[bn].qs[q0]));
                if (ld_h == 0) nxd = __ldg(&xq_row[bn].d);
            }
        }

        const uint32_t g0 = (uint32_t)sm.st.wg[cur][wm_base + grp    ][tg    ];
        const uint32_t g1 = (uint32_t)sm.st.wg[cur][wm_base + grp + 8][tg    ];
        const uint32_t g2 = (uint32_t)sm.st.wg[cur][wm_base + grp    ][tg + 4];
        const uint32_t g3 = (uint32_t)sm.st.wg[cur][wm_base + grp + 8][tg + 4];
        const float dwg0 = sm.st.wdg[cur][wm_base + grp];
        const float dwg1 = sm.st.wdg[cur][wm_base + grp + 8];

        const uint32_t u0 = (uint32_t)sm.st.wu[cur][wm_base + grp    ][tg    ];
        const uint32_t u1 = (uint32_t)sm.st.wu[cur][wm_base + grp + 8][tg    ];
        const uint32_t u2 = (uint32_t)sm.st.wu[cur][wm_base + grp    ][tg + 4];
        const uint32_t u3 = (uint32_t)sm.st.wu[cur][wm_base + grp + 8][tg + 4];
        const float dwu0 = sm.st.wdu[cur][wm_base + grp];
        const float dwu1 = sm.st.wdu[cur][wm_base + grp + 8];

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn_base + nt * 8;
            const uint32_t b0 = (uint32_t)sm.st.xq[cur][nr + grp][tg    ];
            const uint32_t b1 = (uint32_t)sm.st.xq[cur][nr + grp][tg + 4];
            const float dx0 = sm.st.xd[cur][nr + tg * 2];
            const float dx1 = sm.st.xd[cur][nr + tg * 2 + 1];
            int32_t dg0, dg1, dg2, dg3, du0, du1, du2, du3;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(dg0), "=r"(dg1), "=r"(dg2), "=r"(dg3)
                : "r"(g0), "r"(g1), "r"(g2), "r"(g3), "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                : "=r"(du0), "=r"(du1), "=r"(du2), "=r"(du3)
                : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            ag[nt][0] = fmaf(dwg0 * dx0, (float)dg0, ag[nt][0]);
            ag[nt][1] = fmaf(dwg0 * dx1, (float)dg1, ag[nt][1]);
            ag[nt][2] = fmaf(dwg1 * dx0, (float)dg2, ag[nt][2]);
            ag[nt][3] = fmaf(dwg1 * dx1, (float)dg3, ag[nt][3]);
            au[nt][0] = fmaf(dwu0 * dx0, (float)du0, au[nt][0]);
            au[nt][1] = fmaf(dwu0 * dx1, (float)du1, au[nt][1]);
            au[nt][2] = fmaf(dwu1 * dx0, (float)du2, au[nt][2]);
            au[nt][3] = fmaf(dwu1 * dx1, (float)du3, au[nt][3]);
        }

        if (b + 1 < n_blocks) {
            if (is_w) {
                sm.st.wg[nxt][ld_idx][q0 + 0] = ng16.x; sm.st.wg[nxt][ld_idx][q0 + 1] = ng16.y;
                sm.st.wg[nxt][ld_idx][q0 + 2] = ng16.z; sm.st.wg[nxt][ld_idx][q0 + 3] = ng16.w;
                sm.st.wu[nxt][ld_idx][q0 + 0] = nu16.x; sm.st.wu[nxt][ld_idx][q0 + 1] = nu16.y;
                sm.st.wu[nxt][ld_idx][q0 + 2] = nu16.z; sm.st.wu[nxt][ld_idx][q0 + 3] = nu16.w;
                if (ld_h == 0) {
                    __half dgh; *reinterpret_cast<uint16_t*>(&dgh) = ngd;
                    __half duh; *reinterpret_cast<uint16_t*>(&duh) = nud;
                    sm.st.wdg[nxt][ld_idx] = vm_ld ? __half2float(dgh) : 0.0f;
                    sm.st.wdu[nxt][ld_idx] = vm_ld ? __half2float(duh) : 0.0f;
                }
            } else {
                sm.st.xq[nxt][ld_idx][q0 + 0] = ng16.x; sm.st.xq[nxt][ld_idx][q0 + 1] = ng16.y;
                sm.st.xq[nxt][ld_idx][q0 + 2] = ng16.z; sm.st.xq[nxt][ld_idx][q0 + 3] = ng16.w;
                if (ld_h == 0) sm.st.xd[nxt][ld_idx] = nxd;
            }
            __syncthreads();
        }
    }

    // Coalesced SMEM epilogue: union-reuse dead K-loop SMEM for 100% coalesced 128B stores (or direct Q8_1 quant!)
    __syncthreads();
    const int lc0 = wm_base + grp;
    const int lc1 = lc0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int rl0 = wn_base + nt * 8 + tg * 2;
        sm.out_tile[rl0    ][lc0] = (ag[nt][0] / (1.0f + __expf(-ag[nt][0]))) * au[nt][0];
        sm.out_tile[rl0 + 1][lc0] = (ag[nt][1] / (1.0f + __expf(-ag[nt][1]))) * au[nt][1];
        sm.out_tile[rl0    ][lc1] = (ag[nt][2] / (1.0f + __expf(-ag[nt][2]))) * au[nt][2];
        sm.out_tile[rl0 + 1][lc1] = (ag[nt][3] / (1.0f + __expf(-ag[nt][3]))) * au[nt][3];
    }
    __syncthreads();
    if constexpr (EMIT_Q8) {
        const int n_out_blocks = n_ff >> 5;
        const int blk_idx = blockIdx.x;
        for (int ri = warp; ri < 32; ri += 4) {
            const int gr = r0 + ri;
            if (gr >= rows) break;
            const float y = sm.out_tile[ri][lane];
            const float amax = warp_max(fabsf(y));
            const float scale = amax / 127.0f;
            const float inv_s = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w0 = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w0, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w0, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w0, 12);
            SmemQ8_1* dst = out_q8 + (size_t)gr * n_out_blocks + blk_idx;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w0, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
    } else {
        const int gc = m0 + lane;
        if (gc < n_ff) {
            for (int ri = warp; ri < 32; ri += 4) {
                const int gr = r0 + ri;
                if (gr < rows) out[(size_t)gr * n_ff + gc] = sm.out_tile[ri][lane];
            }
        }
    }
    barbatos_pdl_launch_dependents();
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
        alignas(16) int32_t sm_a[SPLIT_K][3][16][16];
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
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            qs_base, ds_base, x_q8_1, sm.sm_a[warp], m0, d_cur, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            qs_base, ds_base, x_q8_1, m0, d_cur, r0, rows, in_dim, n_blocks, b_start, b_end, lane, acc
        );
    }
    mma_splitk_merge_store<N_TILES, SPLIT_K>(acc, sm.sm_out, dst_base, m0, d_cur, r0, rows, warp, lane);
}

// High-bandwidth 4-warp 128-bit cp.async INT8 TC Q6 GEMM (ZERO __syncthreads(), 16 rows/warp -> 64 rows/CTA)!
template <int N_TILES>
__global__ void __launch_bounds__(128) q8_0_soa_gemm_q6_preq_mma_vec128_kernel(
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
    __shared__ alignas(16) int32_t sm_a[4][3][16][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x * 4 + warp;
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
    const int8_t* qs_base = reinterpret_cast<const int8_t*>(w_base);
    const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)d_cur * in_dim);

    float acc[N_TILES][4];
    mma_q8_0_soa_kslice_vec128<N_TILES>(
        qs_base, ds_base, x_q8_1, sm_a[warp], m0, d_cur, r0, rows, in_dim, n_blocks, 0, n_blocks, lane, acc
    );
    barbatos_pdl_launch_dependents();
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < d_cur);
    const bool v_m1 = (row_m1 < d_cur);
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int rn0 = r0 + nt * 8 + tg * 2;
        const int rn1 = rn0 + 1;
        if (v_m0 && rn0 < rows) dst_base[(size_t)rn0 * d_cur + row_m0] = acc[nt][0];
        if (v_m0 && rn1 < rows) dst_base[(size_t)rn1 * d_cur + row_m0] = acc[nt][1];
        if (v_m1 && rn0 < rows) dst_base[(size_t)rn0 * d_cur + row_m1] = acc[nt][2];
        if (v_m1 && rn1 < rows) dst_base[(size_t)rn1 * d_cur + row_m1] = acc[nt][3];
    }
}

// ---- Prefill 64x128 SMEM-Tiled SM 12.0 INT8 Tensor Core GEMM (2-stage cp.async.cg.L2::256B + XOR-swizzled bank-free LDS!) ----
// 8 warps (256 threads, 2x4 warp grid): each warp computes 32 M (out_dim) x 32 N (rows) across K=64 per double-buffered stage (27.6 KiB SMEM -> 3 CTAs/SM!).
__device__ __forceinline__ void q8_0_soa_gemm_tile64_mma_body(
    const uint8_t* __restrict__ w_base,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t m0,
    int32_t out_dim,
    int32_t r0,
    int32_t rows,
    int32_t in_dim
) {
    __shared__ union {
        struct {
            __align__(16) int32_t wq[2][2][64][8];   // 8,192 B (16B-aligned for cp.async, XOR-swizzled!)
            float wd[2][2][64];                      // 1,024 B
            __align__(16) int32_t xq[2][2][128][8];  // 16,384 B
            float xd[2][2][128];                     // 2,048 B (total 27.6 KiB -> 3 CTAs/SM!)
        } st;
        float out_tile[64][65];                      // 16,640 B (stride 65 = bank-conflict-free coalesced epilogue)
    } sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int wm_base = (warp >> 2) * 32; // 0 or 32
    const int wn_base = (warp & 3) * 32;  // 0, 32, 64, 96
    const int n_blocks = in_dim >> 5;     // multiple of 4 (dispatch requires in_dim % 128 == 0)

    const int w_r = tid >> 2;             // 0..63 (1 pass covers all 64 M-rows!)
    const int w_c = tid & 3;              // 0..3 (2 Q8_0 blocks x 2 16B halves = 64B coalesced!)
    const int w_kb = w_c >> 1;            // 0 or 1
    const int w_h = w_c & 1;              // 0 or 1
    const int w_q0 = w_h << 2;            // 0 or 4
    const int swz_w = w_q0 ^ (w_r & 4);   // bank-conflict-free 16B-aligned swizzle
    const int gm = m0 + w_r;
    const bool vm = (gm < out_dim);
    const int4* wq_row = reinterpret_cast<const int4*>(w_base + (size_t)(vm ? gm : 0) * in_dim);
    const uint16_t* wd_base = reinterpret_cast<const uint16_t*>(w_base + (size_t)out_dim * in_dim);
    const uint32_t* wd2_row = reinterpret_cast<const uint32_t*>(wd_base + (size_t)(vm ? gm : 0) * n_blocks);

    const int gr0 = r0 + w_r;
    const int gr1 = r0 + 64 + w_r;
    const bool vr0 = (gr0 < rows);
    const bool vr1 = (gr1 < rows);
    const SmemQ8_1* xb0_row = x_q8_1 + (size_t)(vr0 ? gr0 : 0) * n_blocks;
    const SmemQ8_1* xb1_row = x_q8_1 + (size_t)(vr1 ? gr1 : 0) * n_blocks;

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    barbatos_pdl_wait();
    auto stage_load = [&](int stg, int b0) {
        if (vm) {
            dg_cp_async_cg_16(&sm.st.wq[stg][w_kb][w_r][swz_w], &wq_row[b0 * 2 + w_c]);
        } else {
            *reinterpret_cast<int4*>(&sm.st.wq[stg][w_kb][w_r][swz_w]) = make_int4(0, 0, 0, 0);
        }
        if (w_c == 0) {
            const uint32_t d2 = vm ? __ldg(&wd2_row[b0 >> 1]) : 0u;
            __half h0, h1;
            *reinterpret_cast<uint16_t*>(&h0) = (uint16_t)(d2 & 0xffffu);
            *reinterpret_cast<uint16_t*>(&h1) = (uint16_t)(d2 >> 16);
            sm.st.wd[stg][0][w_r] = vm ? __half2float(h0) : 0.0f;
            sm.st.wd[stg][1][w_r] = vm ? __half2float(h1) : 0.0f;
        }
        if (vr0) {
            dg_cp_async_cg_16(&sm.st.xq[stg][w_kb][w_r][swz_w], &xb0_row[b0 + w_kb].qs[w_q0]);
            if (w_h == 0) sm.st.xd[stg][w_kb][w_r] = __ldg(&xb0_row[b0 + w_kb].d);
        } else {
            *reinterpret_cast<int4*>(&sm.st.xq[stg][w_kb][w_r][swz_w]) = make_int4(0, 0, 0, 0);
            if (w_h == 0) sm.st.xd[stg][w_kb][w_r] = 0.0f;
        }
        if (vr1) {
            dg_cp_async_cg_16(&sm.st.xq[stg][w_kb][64 + w_r][swz_w], &xb1_row[b0 + w_kb].qs[w_q0]);
            if (w_h == 0) sm.st.xd[stg][w_kb][64 + w_r] = __ldg(&xb1_row[b0 + w_kb].d);
        } else {
            *reinterpret_cast<int4*>(&sm.st.xq[stg][w_kb][64 + w_r][swz_w]) = make_int4(0, 0, 0, 0);
            if (w_h == 0) sm.st.xd[stg][w_kb][64 + w_r] = 0.0f;
        }
        dg_cp_async_commit();
    };

    stage_load(0, 0);
    dg_cp_async_wait_0();
    __syncthreads();

    const int s0 = grp & 4;
    const int s1 = s0 ^ 4;

    for (int b0 = 0; b0 < n_blocks; b0 += 2) {
        const int cur = (b0 >> 1) & 1;
        const int nxt = cur ^ 1;
        if (b0 + 2 < n_blocks) {
            stage_load(nxt, b0 + 2);
        }

#pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            float dw0[2], dw1[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr = wm_base + mt * 16;
                a0[mt] = (uint32_t)sm.st.wq[cur][k][mr + grp    ][tg + s0];
                a1[mt] = (uint32_t)sm.st.wq[cur][k][mr + grp + 8][tg + s0];
                a2[mt] = (uint32_t)sm.st.wq[cur][k][mr + grp    ][tg + s1];
                a3[mt] = (uint32_t)sm.st.wq[cur][k][mr + grp + 8][tg + s1];
                dw0[mt] = sm.st.wd[cur][k][mr + grp];
                dw1[mt] = sm.st.wd[cur][k][mr + grp + 8];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0v = (uint32_t)sm.st.xq[cur][k][nr + grp][tg + s0];
                const uint32_t b1v = (uint32_t)sm.st.xq[cur][k][nr + grp][tg + s1];
                const float dx0 = sm.st.xd[cur][k][nr + tg * 2];
                const float dx1 = sm.st.xd[cur][k][nr + tg * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int32_t d0, d1, d2, d3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0[mt]), "r"(a1[mt]), "r"(a2[mt]), "r"(a3[mt]),
                          "r"(b0v), "r"(b1v),
                          "r"(0), "r"(0), "r"(0), "r"(0)
                    );
                    acc[mt][nt][0] = fmaf(dw0[mt] * dx0, (float)d0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw0[mt] * dx1, (float)d1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw1[mt] * dx0, (float)d2, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw1[mt] * dx1, (float)d3, acc[mt][nt][3]);
                }
            }
        }
        if (b0 + 2 < n_blocks) {
            dg_cp_async_wait_0();
            __syncthreads();
        }
    }

    // Coalesced SMEM epilogue: union-reuse dead K-loop SMEM for 100% coalesced 128B global stores!
    __syncthreads();
    const int wn_idx = warp & 3;
    const int om_c0 = m0 + lane;
    const int om_c1 = m0 + lane + 32;
    const bool vc0 = (om_c0 < out_dim);
    const bool vc1 = (om_c1 < out_dim);
#pragma unroll
    for (int half_n = 0; half_n < 2; ++half_n) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int lc0 = wm_base + mt * 16 + grp;
            const int lc1 = lc0 + 8;
#pragma unroll
            for (int nt_i = 0; nt_i < 2; ++nt_i) {
                const int nt = half_n * 2 + nt_i;
                const int rl0 = wn_idx * 16 + nt_i * 8 + tg * 2;
                sm.out_tile[rl0    ][lc0] = acc[mt][nt][0];
                sm.out_tile[rl0 + 1][lc0] = acc[mt][nt][1];
                sm.out_tile[rl0    ][lc1] = acc[mt][nt][2];
                sm.out_tile[rl0 + 1][lc1] = acc[mt][nt][3];
            }
        }
        __syncthreads();
        for (int wr = warp; wr < 64; wr += 8) {
            const int w_n = wr >> 4;
            const int r_in_w = wr & 15;
            const int gr = r0 + w_n * 32 + half_n * 16 + r_in_w;
            if (gr < rows) {
                float* dst_row = out + (size_t)gr * out_dim;
                if (vc0) dst_row[om_c0] = sm.out_tile[wr][lane];
                if (vc1) dst_row[om_c1] = sm.out_tile[wr][lane + 32];
            }
        }
        if (half_n == 0) __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) q8_0_soa_gemm_preq_tile64_mma_kernel(
    const uint8_t* __restrict__ w_soa,
    const SmemQ8_1* __restrict__ x_q8_1,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 128;
    if (m0 >= out_dim || r0 >= rows) return;
    q8_0_soa_gemm_tile64_mma_body(w_soa, x_q8_1, out, m0, out_dim, r0, rows, in_dim);
}

__global__ void __launch_bounds__(256) q8_0_soa_gemm_q6_preq_tile64_mma_kernel(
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
    const int tile = blockIdx.x;
    const int r0 = blockIdx.y * 128;
    if (r0 >= rows) return;

    const uint8_t* w_base;
    float* dst_base;
    int32_t m0, d_cur;
    if (tile < t0) { w_base = w0; dst_base = out0; m0 = tile * 64; d_cur = d0; }
    else if (tile < t0 + t1) { w_base = w1; dst_base = out1; m0 = (tile - t0) * 64; d_cur = d1; }
    else if (tile < t0 + t1 + t2) { w_base = w2; dst_base = out2; m0 = (tile - t0 - t1) * 64; d_cur = d2; }
    else if (tile < t0 + t1 + t2 + t3) { w_base = w3; dst_base = out3; m0 = (tile - t0 - t1 - t2) * 64; d_cur = d3; }
    else if (tile < t0 + t1 + t2 + t3 + t4) { w_base = w4; dst_base = out4; m0 = (tile - t0 - t1 - t2 - t3) * 64; d_cur = d4; }
    else if (tile < t0 + t1 + t2 + t3 + t4 + t5) { w_base = w5; dst_base = out5; m0 = (tile - t0 - t1 - t2 - t3 - t4) * 64; d_cur = d5; }
    else return;

    q8_0_soa_gemm_tile64_mma_body(w_base, x_q8_1, dst_base, m0, d_cur, r0, rows, in_dim);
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
    barbatos_pdl_launch_dependents();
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
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        dst_base[(size_t)r * d_cur + local_o] = acc;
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

    if ((in_dim & 7) == 0 && (((uintptr_t)w_row) & 15u) == 0u && (((uintptr_t)xp) & 15u) == 0u) {
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        const float4* xv = nullptr;
        const int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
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
            if (i == lane) {
                barbatos_pdl_wait();
                xv = reinterpret_cast<const float4*>(barbatos_pdl_coherent(xp));
            }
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
        if (lane >= n8) barbatos_pdl_wait();
    } else {
        barbatos_pdl_wait();
        const float* xc = barbatos_pdl_coherent(xp);
        for (int c = lane; c < in_dim; c += 32) {
            __nv_bfloat16 b;
            *reinterpret_cast<uint16_t*>(&b) = w_row[c];
            acc = fmaf(__bfloat162float(b), xc[c], acc);
        }
    }

    acc = warp_sum(acc);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// 4-warp split-K BF16 GEMV for medium out_dim (128..512, e.g. Qwen4 [256, 2048] router -> 256 CTAs = 1,024 warps!)
__global__ void __launch_bounds__(128) bf16_gemm_vec_splitk_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t in_dim
) {
    const int o = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + (size_t)o * in_dim);
    const int n8 = in_dim >> 3;

    barbatos_pdl_wait();
    const float4* xv = reinterpret_cast<const float4*>(barbatos_pdl_coherent(x));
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
    acc = warp_sum(acc);
    __shared__ float s_w[4];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid == 0) {
        out[o] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    }
}

// Specialized K-Row Weight-Reuse Tiled SM 12.0 BF16 GEMM (128-bit uint4 weight loads, zero branch/register waste for K=2,4,6,8!)
template <int WARPS_PER_BLOCK, int K_ROWS>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) bf16_gemm_tilek_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * K_ROWS;
    const int o = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (o >= out_dim || r0 >= rows) return;

    const int r_cnt = min(K_ROWS, rows - r0);
    const uint16_t* w_row = w_bf16 + (size_t)o * in_dim;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const int n8 = in_dim >> 3;

    float acc[K_ROWS];
#pragma unroll
    for (int ri = 0; ri < K_ROWS; ++ri) acc[ri] = 0.0f;

    const float* x_coh = nullptr;
    for (int i = lane; i < n8; i += 32) {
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
        if (i == lane) {
            barbatos_pdl_wait();
            x_coh = barbatos_pdl_coherent(x);
        }
#pragma unroll
        for (int ri = 0; ri < K_ROWS; ++ri) {
            if (ri < r_cnt) {
                const float4* xv = reinterpret_cast<const float4*>(x_coh + (size_t)(r0 + ri) * in_dim);
                const float4 x0 = xv[i * 2];
                const float4 x1 = xv[i * 2 + 1];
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
    if (lane >= n8) barbatos_pdl_wait();

#pragma unroll
    for (int ri = 0; ri < K_ROWS; ++ri) {
        if (ri < r_cnt) acc[ri] = warp_sum(acc[ri]);
    }
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
        for (int ri = 0; ri < K_ROWS; ++ri) {
            if (ri < r_cnt) out[(size_t)(r0 + ri) * out_dim + o] = acc[ri];
        }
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

    const float* x_coh = nullptr;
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
        if (i == lane) {
            barbatos_pdl_wait();
            x_coh = barbatos_pdl_coherent(x);
        }
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            if (ri < r_cnt) {
                const float4* xv = reinterpret_cast<const float4*>(x_coh + (size_t)(r0 + ri) * in_dim);
                const float4 x0 = xv[i * 2];
                const float4 x1 = xv[i * 2 + 1];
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
    if (lane >= n8) barbatos_pdl_wait();

#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (ri < r_cnt) acc[ri] = warp_sum(acc[ri]);
    }
    barbatos_pdl_launch_dependents();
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
    if ((in_dim & 3) == 0 && (((uintptr_t)w_row) & 15u) == 0u && (((uintptr_t)xp) & 15u) == 0u) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = nullptr;
        const int n4 = in_dim >> 2;
        for (int i = tid; i < n4; i += 128) {
            float4 wv = w4[i];
            if (i == tid) {
                barbatos_pdl_wait();
                x4 = reinterpret_cast<const float4*>(barbatos_pdl_coherent(xp));
            }
            float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        if (tid >= n4) barbatos_pdl_wait();
    } else {
        barbatos_pdl_wait();
        const float* xc = barbatos_pdl_coherent(xp);
        for (int c = tid; c < in_dim; c += 128) acc = fmaf(w_row[c], xc[c], acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    barbatos_pdl_launch_dependents();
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

    const float* x_coh = nullptr;
    for (int i = tid; i < n4; i += 128) {
        const float4 wv = w4[i];
        if (i == tid) {
            barbatos_pdl_wait();
            x_coh = barbatos_pdl_coherent(x);
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (ri < r_cnt) {
                const float4* x4 = reinterpret_cast<const float4*>(x_coh + (size_t)(r0 + ri) * in_dim);
                const float4 xv = x4[i];
                acc[ri] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[ri]))));
            }
        }
    }
    if (tid >= n4) barbatos_pdl_wait();
    __shared__ float sm[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        if (ri < r_cnt) {
            const float s = warp_sum(acc[ri]);
            if (lane == 0) sm[ri][warp] = s;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid < r_cnt) {
        out[(size_t)(r0 + tid) * out_dim + o] = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
    }
}

// 64x64 SMEM-Tiled SM 12.0 TF32 Tensor Core F32 GEMM (16x fewer router weight HBM reads!)
__device__ __forceinline__ uint32_t f32_to_tf32_u32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

__global__ void __launch_bounds__(128) f32_gemm_tile64_mma_kernel(
    const float* __restrict__ w_f32,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ uint32_t s_w[64][17]; // 4,352 B (bank-conflict-free LDS.32, K_BLK=16 TF32)
    __shared__ uint32_t s_x[64][17]; // 4,352 B

    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    if (m0 >= out_dim || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2; // 0..7
    const int t4 = lane & 3;   // 0..3
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 32;

    const int ld_row = tid >> 2;       // 0..31 (128 threads load 32 rows x 16 floats = 2 passes for 64 rows!)
    const int ld_k4 = (tid & 3) << 2;  // 0, 4, 8, 12

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < in_dim; k0 += 16) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + ld_row;
            const int gm = m0 + idx;
            const int gr = r0 + idx;
            if (gm < out_dim) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(w_f32 + (size_t)gm * in_dim + k0 + ld_k4));
                s_w[idx][ld_k4 + 0] = f32_to_tf32_u32(wv.x);
                s_w[idx][ld_k4 + 1] = f32_to_tf32_u32(wv.y);
                s_w[idx][ld_k4 + 2] = f32_to_tf32_u32(wv.z);
                s_w[idx][ld_k4 + 3] = f32_to_tf32_u32(wv.w);
            } else {
                s_w[idx][ld_k4 + 0] = 0u; s_w[idx][ld_k4 + 1] = 0u;
                s_w[idx][ld_k4 + 2] = 0u; s_w[idx][ld_k4 + 3] = 0u;
            }
            if (gr < rows) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32 + (size_t)gr * in_dim + k0 + ld_k4));
                s_x[idx][ld_k4 + 0] = f32_to_tf32_u32(xv.x);
                s_x[idx][ld_k4 + 1] = f32_to_tf32_u32(xv.y);
                s_x[idx][ld_k4 + 2] = f32_to_tf32_u32(xv.z);
                s_x[idx][ld_k4 + 3] = f32_to_tf32_u32(xv.w);
            } else {
                s_x[idx][ld_k4 + 0] = 0u; s_x[idx][ld_k4 + 1] = 0u;
                s_x[idx][ld_k4 + 2] = 0u; s_x[idx][ld_k4 + 3] = 0u;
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
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(a0[mt]), "r"(a1[mt]), "r"(a2[mt]), "r"(a3[mt]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int om0 = m0 + wm_base + mt * 16 + grp;
        const int om1 = om0 + 8;
        const bool v0 = (om0 < out_dim);
        const bool v1 = (om1 < out_dim);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int or0 = r0 + wn_base + nt * 8 + t4 * 2;
            const int or1 = or0 + 1;
            if (v0 && or0 < rows) out[(size_t)or0 * out_dim + om0] = acc[mt][nt][0];
            if (v0 && or1 < rows) out[(size_t)or1 * out_dim + om0] = acc[mt][nt][1];
            if (v1 && or0 < rows) out[(size_t)or0 * out_dim + om1] = acc[mt][nt][2];
            if (v1 && or1 < rows) out[(size_t)or1 * out_dim + om1] = acc[mt][nt][3];
        }
    }
}

// ---- SM 12.0 Blackwell INT8 Tensor Core mma.sync.m16n8k32 AoS Q8_0 x Q8_1 GEMM ----
// Eliminates 1-row GEMV weight re-reading during Qwen4 prefill (up to 64x less HBM traffic!).
// 4 warps/CTA = 64 output channels x (8 * N_TILES) token rows per CTA, zero SMEM needed!
// ---- SM 12.0 Blackwell BF16 Tensor Core 64x64 SMEM-Tiled GEMM (8x less HBM traffic vs tile8!) ----
__device__ __forceinline__ uint32_t u32_from_bf162_dg(__nv_bfloat162 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void __launch_bounds__(128) bf16_gemm_tile64_mma_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ __align__(16) uint32_t s_w[2][64][16]; // 8,192 B (2-stage cp.async.cg.L2::256B, XOR-swizzled)
    __shared__ uint32_t s_x[2][64][17];               // 8,704 B (total 16.9 KiB -> 4 CTAs/SM!)

    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    if (m0 >= out_dim || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm_base = (warp >> 1) * 32;
    const int wn_base = (warp & 1) * 32;

    const int ld_row = tid >> 2;      // 0..31
    const int ld_k8 = (tid & 3) << 3; // 0, 8, 16, 24
    const int ld_u4 = (tid & 3) << 2; // 0, 4, 8, 12

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }

    barbatos_pdl_wait();
    const float* x_coh = barbatos_pdl_coherent(x_f32);
    auto stage_load = [&](int stg, int k0) {
        const bool k_valid = (k0 + ld_k8) < in_dim;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + ld_row;
            const int gm = m0 + idx;
            const int gr = r0 + idx;
            const int swz_u4 = ld_u4 ^ ((idx & 3) << 2);
            if (gm < out_dim && k_valid) {
                dg_cp_async_cg_16(&s_w[stg][idx][swz_u4], w_bf16 + (size_t)gm * in_dim + k0 + ld_k8);
            } else {
                *reinterpret_cast<uint4*>(&s_w[stg][idx][swz_u4]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gr < rows && k_valid) {
                const float* xp = x_coh + (size_t)gr * in_dim + k0 + ld_k8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                s_x[stg][idx][ld_u4 + 0] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.x, x0.y));
                s_x[stg][idx][ld_u4 + 1] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.z, x0.w));
                s_x[stg][idx][ld_u4 + 2] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.x, x1.y));
                s_x[stg][idx][ld_u4 + 3] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.z, x1.w));
            } else {
                s_x[stg][idx][ld_u4 + 0] = 0u; s_x[stg][idx][ld_u4 + 1] = 0u;
                s_x[stg][idx][ld_u4 + 2] = 0u; s_x[stg][idx][ld_u4 + 3] = 0u;
            }
        }
        dg_cp_async_commit();
    };

    stage_load(0, 0);
    dg_cp_async_wait_0();
    __syncthreads();

    const int sw = (grp & 3) << 2;
    for (int k0 = 0; k0 < in_dim; k0 += 32) {
        const int cur = (k0 >> 5) & 1;
        const int nxt = cur ^ 1;
        if (k0 + 32 < in_dim) {
            stage_load(nxt, k0 + 32);
        }

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const int c0 = (ks ^ sw) + t4;
            const int c1 = ((ks + 4) ^ sw) + t4;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr = wm_base + mt * 16;
                a0[mt] = s_w[cur][mr + grp    ][c0];
                a1[mt] = s_w[cur][mr + grp + 8][c0];
                a2[mt] = s_w[cur][mr + grp    ][c1];
                a3[mt] = s_w[cur][mr + grp + 8][c1];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0 = s_x[cur][nr + grp][ks + t4    ];
                const uint32_t b1 = s_x[cur][nr + grp][ks + t4 + 4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(a0[mt]), "r"(a1[mt]), "r"(a2[mt]), "r"(a3[mt]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        if (k0 + 32 < in_dim) {
            dg_cp_async_wait_0();
            __syncthreads();
        }
    }

    barbatos_pdl_launch_dependents();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int om0 = m0 + wm_base + mt * 16 + grp;
        const int om1 = om0 + 8;
        const bool v0 = (om0 < out_dim);
        const bool v1 = (om1 < out_dim);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int or0 = r0 + wn_base + nt * 8 + t4 * 2;
            const int or1 = or0 + 1;
            if (v0 && or0 < rows) out[(size_t)or0 * out_dim + om0] = acc[mt][nt][0];
            if (v0 && or1 < rows) out[(size_t)or1 * out_dim + om0] = acc[mt][nt][1];
            if (v1 && or0 < rows) out[(size_t)or0 * out_dim + om1] = acc[mt][nt][2];
            if (v1 && or1 < rows) out[(size_t)or1 * out_dim + om1] = acc[mt][nt][3];
        }
    }
}

// 64x32 BF16 Tensor Core GEMM with 2-stage cp.async.cg.L2::256B weight prefetch:
// Ideal for 248K LM-head at B=9..32 (BatchSpec / batched verify: 2x less padded MMA compute vs tile64!).
__global__ void __launch_bounds__(128) bf16_gemm_tile64x32_mma_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ __align__(16) uint32_t s_w[2][64][16]; // 8,192 B
    __shared__ uint32_t s_x[2][32][17];               // 4,352 B (total 12.5 KiB -> 5+ CTAs/SM!)

    const int m0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 32;
    if (m0 >= out_dim || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm_base = (warp >> 1) * 32; // 0 or 32
    const int wn_base = (warp & 1) * 16;  // 0 or 16

    const int ld_row = tid >> 2;      // 0..31
    const int ld_k8 = (tid & 3) << 3; // 0, 8, 16, 24
    const int ld_u4 = (tid & 3) << 2; // 0, 4, 8, 12

    float acc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }

    barbatos_pdl_wait();
    const float* x_coh = barbatos_pdl_coherent(x_f32);
    auto stage_load = [&](int stg, int k0) {
        const bool k_valid = (k0 + ld_k8) < in_dim;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 32 + ld_row;
            const int gm = m0 + idx;
            const int swz_u4 = ld_u4 ^ ((idx & 3) << 2);
            if (gm < out_dim && k_valid) {
                dg_cp_async_cg_16(&s_w[stg][idx][swz_u4], w_bf16 + (size_t)gm * in_dim + k0 + ld_k8);
            } else {
                *reinterpret_cast<uint4*>(&s_w[stg][idx][swz_u4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int gr = r0 + ld_row;
        if (gr < rows && k_valid) {
            const float* xp = x_coh + (size_t)gr * in_dim + k0 + ld_k8;
            const float4 x0 = *reinterpret_cast<const float4*>(xp);
            const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            s_x[stg][ld_row][ld_u4 + 0] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.x, x0.y));
            s_x[stg][ld_row][ld_u4 + 1] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.z, x0.w));
            s_x[stg][ld_row][ld_u4 + 2] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.x, x1.y));
            s_x[stg][ld_row][ld_u4 + 3] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.z, x1.w));
        } else {
            s_x[stg][ld_row][ld_u4 + 0] = 0u; s_x[stg][ld_row][ld_u4 + 1] = 0u;
            s_x[stg][ld_row][ld_u4 + 2] = 0u; s_x[stg][ld_row][ld_u4 + 3] = 0u;
        }
        dg_cp_async_commit();
    };

    stage_load(0, 0);
    dg_cp_async_wait_0();
    __syncthreads();

    const int sw = (grp & 3) << 2;
    for (int k0 = 0; k0 < in_dim; k0 += 32) {
        const int cur = (k0 >> 5) & 1;
        const int nxt = cur ^ 1;
        if (k0 + 32 < in_dim) {
            stage_load(nxt, k0 + 32);
        }

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const int c0 = (ks ^ sw) + t4;
            const int c1 = ((ks + 4) ^ sw) + t4;
            uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int mr = wm_base + mt * 16;
                a0[mt] = s_w[cur][mr + grp    ][c0];
                a1[mt] = s_w[cur][mr + grp + 8][c0];
                a2[mt] = s_w[cur][mr + grp    ][c1];
                a3[mt] = s_w[cur][mr + grp + 8][c1];
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0 = s_x[cur][nr + grp][ks + t4    ];
                const uint32_t b1 = s_x[cur][nr + grp][ks + t4 + 4];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                        : "r"(a0[mt]), "r"(a1[mt]), "r"(a2[mt]), "r"(a3[mt]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        if (k0 + 32 < in_dim) {
            dg_cp_async_wait_0();
            __syncthreads();
        }
    }

    barbatos_pdl_launch_dependents();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int om0 = m0 + wm_base + mt * 16 + grp;
        const int om1 = om0 + 8;
        const bool v0 = (om0 < out_dim);
        const bool v1 = (om1 < out_dim);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int or0 = r0 + wn_base + nt * 8 + t4 * 2;
            const int or1 = or0 + 1;
            if (v0 && or0 < rows) out[(size_t)or0 * out_dim + om0] = acc[mt][nt][0];
            if (v0 && or1 < rows) out[(size_t)or1 * out_dim + om0] = acc[mt][nt][1];
            if (v1 && or0 < rows) out[(size_t)or0 * out_dim + om1] = acc[mt][nt][2];
            if (v1 && or1 < rows) out[(size_t)or1 * out_dim + om1] = acc[mt][nt][3];
        }
    }
}

// High-occupancy 32x32 BF16 Tensor Core GEMM for narrow/medium projections (hc_down 256x8192, router 256x2048, alpha/beta 32x2048).
// 4x more CTAs than tile64 (128 CTAs vs 32 CTAs on 512x256!), 2-stage SMEM, 4 warps (2x2 of 16x16)!
__global__ void __launch_bounds__(128) bf16_gemm_tile32_mma_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ uint32_t s_w[32][17];
    __shared__ uint32_t s_x[32][17];

    const int m0 = blockIdx.x * 32;
    const int r0 = blockIdx.y * 32;
    if (m0 >= out_dim || r0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm_base = (warp >> 1) * 16; // 0 or 16
    const int wn_base = (warp & 1) * 16;  // 0 or 16

    const int ld_row = tid >> 2;      // 0..31
    const int ld_k8 = (tid & 3) << 3; // 0, 8, 16, 24
    const int ld_u4 = (tid & 3) << 2; // 0, 4, 8, 12
    const int gm = m0 + ld_row;
    const int gr = r0 + ld_row;

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    barbatos_pdl_wait();
    const float* x_coh = barbatos_pdl_coherent(x_f32);
    for (int k0 = 0; k0 < in_dim; k0 += 32) {
        const bool k_valid = (k0 + ld_k8) < in_dim;
        if (gm < out_dim && k_valid) {
            const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_bf16 + (size_t)gm * in_dim + k0 + ld_k8));
            s_w[ld_row][ld_u4 + 0] = wu.x;
            s_w[ld_row][ld_u4 + 1] = wu.y;
            s_w[ld_row][ld_u4 + 2] = wu.z;
            s_w[ld_row][ld_u4 + 3] = wu.w;
        } else {
            s_w[ld_row][ld_u4 + 0] = 0u; s_w[ld_row][ld_u4 + 1] = 0u;
            s_w[ld_row][ld_u4 + 2] = 0u; s_w[ld_row][ld_u4 + 3] = 0u;
        }
        if (gr < rows && k_valid) {
            const float* xp = x_coh + (size_t)gr * in_dim + k0 + ld_k8;
            const float4 x0 = *reinterpret_cast<const float4*>(xp);
            const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
            s_x[ld_row][ld_u4 + 0] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.x, x0.y));
            s_x[ld_row][ld_u4 + 1] = u32_from_bf162_dg(__floats2bfloat162_rn(x0.z, x0.w));
            s_x[ld_row][ld_u4 + 2] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.x, x1.y));
            s_x[ld_row][ld_u4 + 3] = u32_from_bf162_dg(__floats2bfloat162_rn(x1.z, x1.w));
        } else {
            s_x[ld_row][ld_u4 + 0] = 0u; s_x[ld_row][ld_u4 + 1] = 0u;
            s_x[ld_row][ld_u4 + 2] = 0u; s_x[ld_row][ld_u4 + 3] = 0u;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            const uint32_t a0 = s_w[wm_base + grp    ][ks + t4    ];
            const uint32_t a1 = s_w[wm_base + grp + 8][ks + t4    ];
            const uint32_t a2 = s_w[wm_base + grp    ][ks + t4 + 4];
            const uint32_t a3 = s_w[wm_base + grp + 8][ks + t4 + 4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = wn_base + nt * 8;
                const uint32_t b0 = s_x[nr + grp][ks + t4    ];
                const uint32_t b1 = s_x[nr + grp][ks + t4 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    barbatos_pdl_launch_dependents();
    const int om0 = m0 + wm_base + grp;
    const int om1 = om0 + 8;
    const bool v0 = (om0 < out_dim);
    const bool v1 = (om1 < out_dim);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int or0 = r0 + wn_base + nt * 8 + t4 * 2;
        const int or1 = or0 + 1;
        if (v0 && or0 < rows) out[(size_t)or0 * out_dim + om0] = acc[nt][0];
        if (v0 && or1 < rows) out[(size_t)or1 * out_dim + om0] = acc[nt][1];
        if (v1 && or0 < rows) out[(size_t)or0 * out_dim + om1] = acc[nt][2];
        if (v1 && or1 < rows) out[(size_t)or1 * out_dim + om1] = acc[nt][3];
    }
}

// Direct-register SM 12.0 BF16 Tensor Core GEMM for rows=4..8 (routers, loop_v4, and Inkling BF16 lm_head!)
// SPLIT_K warps collaborate on a 16M x 8N tile (SPLIT_K=4 for narrow out_dim <= 2048; SPLIT_K=1 zero-SMEM 4-warp for wide lm_head!)
template <int SPLIT_K>
__global__ void __launch_bounds__(SPLIT_K * 32) bf16_gemm_rows8_mma_splitk_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim
) {
    __shared__ float sm_out[SPLIT_K][16][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2; // 0..7
    const int t4 = lane & 3;   // 0..3
    const int m0 = blockIdx.x * 16;
    const int row_base = (int)blockIdx.y * 8;
    const int nr = min(8, rows - row_base);
    if (m0 >= out_dim || nr <= 0) return;

    const int row_m0 = m0 + grp;
    const int row_m1 = m0 + grp + 8;
    const bool v_m0 = (row_m0 < out_dim);
    const bool v_m1 = (row_m1 < out_dim);
    const bool v_nr = (grp < nr);

    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(w_bf16 + (size_t)(v_m0 ? row_m0 : 0) * in_dim);
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(w_bf16 + (size_t)(v_m1 ? row_m1 : 0) * in_dim);
    const float* xr = x_f32 + (size_t)(v_nr ? (row_base + grp) : 0) * in_dim;

    const int n16 = in_dim >> 4; // number of K=16 chunks
    const int k_start = (n16 * warp) / SPLIT_K;
    const int k_end = (n16 * (warp + 1)) / SPLIT_K;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    barbatos_pdl_wait();
    for (int kb = k_start; kb < k_end; ++kb) {
        const int w_off = (kb << 3) + t4; // 8 uint32_t (= 16 BF16) per K=16 chunk
        const uint32_t a0 = v_m0 ? __ldg(&w0[w_off])     : 0u;
        const uint32_t a1 = v_m1 ? __ldg(&w1[w_off])     : 0u;
        const uint32_t a2 = v_m0 ? __ldg(&w0[w_off + 4]) : 0u;
        const uint32_t a3 = v_m1 ? __ldg(&w1[w_off + 4]) : 0u;

        uint32_t b0 = 0u, b1 = 0u;
        if (v_nr) {
            const int x_off = (kb << 4) + (t4 << 1);
            const float2 xf0 = *reinterpret_cast<const float2*>(xr + x_off);
            const float2 xf1 = *reinterpret_cast<const float2*>(xr + x_off + 8);
            b0 = u32_from_bf162_dg(__floats2bfloat162_rn(xf0.x, xf0.y));
            b1 = u32_from_bf162_dg(__floats2bfloat162_rn(xf1.x, xf1.y));
        }
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }

    const int r0 = t4 * 2;
    const int r1 = r0 + 1;
    if (warp > 0) {
        sm_out[warp][grp][r0] = c0;
        sm_out[warp][grp][r1] = c1;
        sm_out[warp][grp + 8][r0] = c2;
        sm_out[warp][grp + 8][r1] = c3;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            c0 += sm_out[w][grp][r0];
            c1 += sm_out[w][grp][r1];
            c2 += sm_out[w][grp + 8][r0];
            c3 += sm_out[w][grp + 8][r1];
        }
        if (v_m0 && r0 < nr) out[(size_t)(row_base + r0) * out_dim + row_m0] = c0;
        if (v_m0 && r1 < nr) out[(size_t)(row_base + r1) * out_dim + row_m0] = c1;
        if (v_m1 && r0 < nr) out[(size_t)(row_base + r0) * out_dim + row_m1] = c2;
        if (v_m1 && r1 < nr) out[(size_t)(row_base + r1) * out_dim + row_m1] = c3;
    }
}

// Single-pass small-output BF16 GEMM (out_dim <= 8, e.g. hc_inject [4, 8192] & shexp_scalar [1, 2048]):
// Grid: (rows), Block: 256 -> reads x[r] ONCE from HBM and dots against all `out_dim` weight rows in registers!
__global__ void __launch_bounds__(256) bf16_gemm_small_out_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n8 = in_dim >> 3;
    const float4* xv = reinterpret_cast<const float4*>(x_f32 + (size_t)r * in_dim);

    barbatos_pdl_wait();
    float acc[8];
#pragma unroll
    for (int o = 0; o < 8; ++o) acc[o] = 0.0f;

    for (int i = tid; i < n8; i += 256) {
        const float4 x0 = xv[i * 2];
        const float4 x1 = xv[i * 2 + 1];
        for (int o = 0; o < out_dim; ++o) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(w_bf16 + (size_t)o * in_dim) + i);
            __nv_bfloat162 b0, b1, b2, b3;
            *reinterpret_cast<uint32_t*>(&b0) = u.x;
            *reinterpret_cast<uint32_t*>(&b1) = u.y;
            *reinterpret_cast<uint32_t*>(&b2) = u.z;
            *reinterpret_cast<uint32_t*>(&b3) = u.w;
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            acc[o] = fmaf(f0.x, x0.x, acc[o]);
            acc[o] = fmaf(f0.y, x0.y, acc[o]);
            acc[o] = fmaf(f1.x, x0.z, acc[o]);
            acc[o] = fmaf(f1.y, x0.w, acc[o]);
            acc[o] = fmaf(f2.x, x1.x, acc[o]);
            acc[o] = fmaf(f2.y, x1.y, acc[o]);
            acc[o] = fmaf(f3.x, x1.z, acc[o]);
            acc[o] = fmaf(f3.y, x1.w, acc[o]);
        }
    }
    __shared__ float s_red[8][8];
    for (int o = 0; o < out_dim; ++o) {
        float ws = warp_sum(acc[o]);
        if (lane == 0) s_red[o][warp] = ws;
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (warp == 0 && lane < out_dim) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[lane][w];
        out[(size_t)r * out_dim + lane] = tot;
    }
}

// ---- Fused 1-Row Qwen4 Shared Expert (replaces 6 kernel launches with 2 launches!) ----
// Stage 1: quantize x_f32[in_dim] in SMEM + SwiGLU(gate, up) -> shexp_h[n_ff] AND extra CTA computes sigmoid(gate_inp . x)!
// Grid: ((n_ff + 1) / 2 + 1) = 257 CTAs (saturates ALL 188 Blackwell SMs!), Block: 64 (2 warps/CTA!)
__global__ void __launch_bounds__(64) q8_0_soa_shexp_swiglu_scalar_1row_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const uint16_t* __restrict__ w_gate_inp_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ shexp_h_out,
    float* __restrict__ shexp_sig_out,
    int32_t n_ff,
    int32_t in_dim
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_ff_blocks = (n_ff + 1) >> 1;

    barbatos_pdl_wait();
    const float* x_coh = barbatos_pdl_coherent(x_f32);
    if (blockIdx.x == (unsigned)n_ff_blocks) {
        const int n8 = in_dim >> 3;
        float acc = 0.0f;
        if ((((uintptr_t)w_gate_inp_bf16) & 15u) == 0u && (((uintptr_t)x_coh) & 15u) == 0u) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_gate_inp_bf16);
            const float4* xv = reinterpret_cast<const float4*>(x_coh);
            for (int i = tid; i < n8; i += 64) {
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
        } else {
            for (int c = tid; c < in_dim; c += 64) {
                __nv_bfloat16 b;
                *reinterpret_cast<uint16_t*>(&b) = w_gate_inp_bf16[c];
                acc = fmaf(__bfloat162float(b), x_coh[c], acc);
            }
        }
        acc = warp_sum(acc);
        __shared__ float s_sc[2];
        if (lane == 0) s_sc[warp] = acc;
        __syncthreads();
        barbatos_pdl_launch_dependents();
        if (tid == 0) {
            const float g = s_sc[0] + s_sc[1];
            *shexp_sig_out = 1.0f / (1.0f + __expf(-g));
        }
        return;
    }

    const int n_blocks = in_dim >> 5;
    __shared__ SmemQ8_1 s_x[64];
    for (int b = warp; b < n_blocks; b += 2) {
        const float v = x_coh[(b << 5) + lane];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            s_x[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) s_x[b].d = d;
    }
    __syncthreads();

    const int j = blockIdx.x * 2 + warp;
    if (j >= n_ff) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int sub_blk = lane >> 1;
    const int half_b = lane & 1;
    const int4* gq4 = reinterpret_cast<const int4*>(w_gate_soa + (size_t)j * in_dim);
    const uint16_t* gds = reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim) + (size_t)j * n_blocks;
    const int4* uq4 = reinterpret_cast<const int4*>(w_up_soa + (size_t)j * in_dim);
    const uint16_t* uds = reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim) + (size_t)j * n_blocks;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 16) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 x16 = *reinterpret_cast<const int4*>(&s_x[b].qs[half_b * 4]);
            const float dx = s_x[b].d;

            const int4 gw = gq4[b * 2 + half_b];
            __half gdh; *reinterpret_cast<uint16_t*>(&gdh) = gds[b];
            int32_t dg = __dp4a(gw.x, x16.x, 0);
            dg = __dp4a(gw.y, x16.y, dg);
            dg = __dp4a(gw.z, x16.z, dg);
            dg = __dp4a(gw.w, x16.w, dg);
            acc_g = fmaf(__half2float(gdh) * dx, (float)dg, acc_g);

            const int4 uw = uq4[b * 2 + half_b];
            __half udh; *reinterpret_cast<uint16_t*>(&udh) = uds[b];
            int32_t du = __dp4a(uw.x, x16.x, 0);
            du = __dp4a(uw.y, x16.y, du);
            du = __dp4a(uw.z, x16.z, du);
            du = __dp4a(uw.w, x16.w, du);
            acc_u = fmaf(__half2float(udh) * dx, (float)du, acc_u);
        }
    }
    const float gv = warp_sum(acc_g);
    const float uv = warp_sum(acc_u);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        shexp_h_out[j] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Stage 2: quantize shexp_h[n_ff] in SMEM + Q8_0 SoA down-proj + fused gated add into branch_out!
// Grid: ((out_dim + 3) / 4), Block: 128 (supports n_ff <= 1024 -> 32 Q8_1 blocks = 1.5 KiB SMEM!)
__global__ void __launch_bounds__(128) q8_0_soa_shexp_down_add_1row_kernel(
    const uint8_t* __restrict__ w_down_soa,
    const float* __restrict__ shexp_h,
    const float* __restrict__ shexp_sig,
    float* __restrict__ branch_out_inout,
    int32_t out_dim,
    int32_t n_ff
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = n_ff >> 5;

    barbatos_pdl_wait();
    const float* sh_coh = barbatos_pdl_coherent(shexp_h);
    __shared__ SmemQ8_1 s_h[32];
    for (int b = warp; b < n_blocks; b += 4) {
        const float v = sh_coh[(b << 5) + lane];
        const float amax = warp_max(fabsf(v));
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t qi = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;
        const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
        const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
        const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
        if ((lane & 3) == 0) {
            s_h[b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) s_h[b].d = d;
    }
    __syncthreads();

    const int c = blockIdx.x * 4 + warp;
    if (c >= out_dim) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int sub_blk = lane >> 1;
    const int half_b = lane & 1;
    const int4* wq4 = reinterpret_cast<const int4*>(w_down_soa + (size_t)c * n_ff);
    const uint16_t* wds = reinterpret_cast<const uint16_t*>(w_down_soa + (size_t)out_dim * n_ff) + (size_t)c * n_blocks;

    float acc = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 16) {
        const int b = b0 + sub_blk;
        if (b < n_blocks) {
            const int4 x16 = *reinterpret_cast<const int4*>(&s_h[b].qs[half_b * 4]);
            const float dx = s_h[b].d;
            const int4 w16 = wq4[b * 2 + half_b];
            __half dh; *reinterpret_cast<uint16_t*>(&dh) = wds[b];
            int32_t dot = __dp4a(w16.x, x16.x, 0);
            dot = __dp4a(w16.y, x16.y, dot);
            dot = __dp4a(w16.z, x16.z, dot);
            dot = __dp4a(w16.w, x16.w, dot);
            acc = fmaf(__half2float(dh) * dx, (float)dot, acc);
        }
    }
    const float y = warp_sum(acc);
    barbatos_pdl_launch_dependents();
    if (lane == 0) {
        branch_out_inout[c] += (*shexp_sig) * y;
    }
}

// ---- Fused 2-Launch Multi-Row (2..8 rows) Qwen4 Shared Expert (replaces 5 launches with 2!) ----
// Stage 1: INT8 TC vec128 SwiGLU(gate, up) -> direct Q8_1 `shexp_h_q8` (1 CTA per 32 n_ff channels = 1 Q8_1 block)
//          + extra CTA computes `shexp_sig[0..rows-1] = sigmoid(w_gate_inp_bf16 . x_f32[r])` in parallel!
// Grid: (n_ff / 32 + 1), Block: 256 (8 warps = 2 M-tiles x 4 K-splits)
template <int N_TILES>
__global__ void __launch_bounds__(256) q8_0_soa_shexp_swiglu_q8_scalar_multi_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const uint16_t* __restrict__ w_gate_inp_bf16,
    const SmemQ8_1* __restrict__ x_q8_1,
    const float* __restrict__ x_f32,
    SmemQ8_1* __restrict__ shexp_h_q8,
    float* __restrict__ shexp_sig_out,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    constexpr int R_MAX = N_TILES * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int n_ff_blocks = n_ff >> 5;

    if (blockIdx.x == (unsigned)n_ff_blocks) {
        barbatos_pdl_wait();
        const int n8 = in_dim >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(w_gate_inp_bf16);
        float acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;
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
            for (int r = 0; r < R_MAX; ++r) {
                if (r < rows) {
                    const float4* xv = reinterpret_cast<const float4*>(x_f32 + (size_t)r * in_dim);
                    const float4 x0 = xv[i * 2];
                    const float4 x1 = xv[i * 2 + 1];
                    acc[r] = fmaf(f0.x, x0.x, acc[r]); acc[r] = fmaf(f0.y, x0.y, acc[r]);
                    acc[r] = fmaf(f1.x, x0.z, acc[r]); acc[r] = fmaf(f1.y, x0.w, acc[r]);
                    acc[r] = fmaf(f2.x, x1.x, acc[r]); acc[r] = fmaf(f2.y, x1.y, acc[r]);
                    acc[r] = fmaf(f3.x, x1.z, acc[r]); acc[r] = fmaf(f3.y, x1.w, acc[r]);
                }
            }
        }
        __shared__ float s_sc[R_MAX][8];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const float v = warp_sum(acc[r]);
            if (lane == 0) s_sc[r][warp] = v;
        }
        __syncthreads();
        if (tid < rows) {
            const float g = s_sc[tid][0] + s_sc[tid][1] + s_sc[tid][2] + s_sc[tid][3]
                          + s_sc[tid][4] + s_sc[tid][5] + s_sc[tid][6] + s_sc[tid][7];
            shexp_sig_out[tid] = 1.0f / (1.0f + __expf(-g));
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ union {
        alignas(16) int32_t sm_a[8][3][16][16];
        struct {
            float g[2][4][16][R_MAX];
            float u[2][4][16][R_MAX];
        } red;
    } sm;
    __shared__ float s_y[R_MAX][33];

    const int blk = blockIdx.x;
    const int m_half = warp >> 2;  // 0 or 1
    const int wk = warp & 3;       // 0..3
    const int m0 = blk * 32 + m_half * 16;
    const int n_blocks = in_dim >> 5;
    const int b_start = (n_blocks * wk) / 4;
    const int b_end = (n_blocks * (wk + 1)) / 4;

    float ag[N_TILES][4], au[N_TILES][4];
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_gate_soa),
            reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim),
            x_q8_1, sm.sm_a[warp], m0, n_ff, 0, rows, in_dim, n_blocks, b_start, b_end, lane, ag
        );
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_up_soa),
            reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim),
            x_q8_1, sm.sm_a[warp], m0, n_ff, 0, rows, in_dim, n_blocks, b_start, b_end, lane, au
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_gate_soa),
            reinterpret_cast<const uint16_t*>(w_gate_soa + (size_t)n_ff * in_dim),
            x_q8_1, m0, n_ff, 0, rows, in_dim, n_blocks, b_start, b_end, lane, ag
        );
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_up_soa),
            reinterpret_cast<const uint16_t*>(w_up_soa + (size_t)n_ff * in_dim),
            x_q8_1, m0, n_ff, 0, rows, in_dim, n_blocks, b_start, b_end, lane, au
        );
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (wk > 0) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            sm.red.g[m_half][wk][grp][col0]     = ag[nt][0]; sm.red.g[m_half][wk][grp][col1]     = ag[nt][1];
            sm.red.g[m_half][wk][grp + 8][col0] = ag[nt][2]; sm.red.g[m_half][wk][grp + 8][col1] = ag[nt][3];
            sm.red.u[m_half][wk][grp][col0]     = au[nt][0]; sm.red.u[m_half][wk][grp][col1]     = au[nt][1];
            sm.red.u[m_half][wk][grp + 8][col0] = au[nt][2]; sm.red.u[m_half][wk][grp + 8][col1] = au[nt][3];
        }
    }
    __syncthreads();
    if (wk == 0) {
        const int lc0 = m_half * 16 + grp;
        const int lc1 = lc0 + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            float g0 = ag[nt][0], g1 = ag[nt][1], g2 = ag[nt][2], g3 = ag[nt][3];
            float u0 = au[nt][0], u1 = au[nt][1], u2 = au[nt][2], u3 = au[nt][3];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                g0 += sm.red.g[m_half][w][grp][col0];     g1 += sm.red.g[m_half][w][grp][col1];
                g2 += sm.red.g[m_half][w][grp + 8][col0]; g3 += sm.red.g[m_half][w][grp + 8][col1];
                u0 += sm.red.u[m_half][w][grp][col0];     u1 += sm.red.u[m_half][w][grp][col1];
                u2 += sm.red.u[m_half][w][grp + 8][col0]; u3 += sm.red.u[m_half][w][grp + 8][col1];
            }
            if (col0 < rows) {
                s_y[col0][lc0] = (g0 / (1.0f + __expf(-g0))) * u0;
                s_y[col0][lc1] = (g2 / (1.0f + __expf(-g2))) * u2;
            }
            if (col1 < rows) {
                s_y[col1][lc0] = (g1 / (1.0f + __expf(-g1))) * u1;
                s_y[col1][lc1] = (g3 / (1.0f + __expf(-g3))) * u3;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int r = nt * 8 + warp;
        if (r < rows) {
            const float y = s_y[r][lane];
            const float amax = warp_max(fabsf(y));
            const float scale = amax / 127.0f;
            const float inv_s = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            const int32_t w = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int32_t w1 = __shfl_down_sync(0xffffffffu, w, 4);
            const int32_t w2 = __shfl_down_sync(0xffffffffu, w, 8);
            const int32_t w3 = __shfl_down_sync(0xffffffffu, w, 12);
            SmemQ8_1* dst = shexp_h_q8 + (size_t)r * n_ff_blocks + blk;
            if (lane == 0 || lane == 16) {
                *reinterpret_cast<int4*>(&dst->qs[lane >> 2]) = make_int4(w, w1, w2, w3);
            }
            if (lane == 0) dst->d = scale;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Stage 2: INT8 TC vec128 Q8_0 SoA down-proj + fused `branch_out += sig * y` epilogue!
// Grid: ((out_dim + 15) / 16), Block: 64 (SPLIT_K = 2 warps)
template <int N_TILES>
__global__ void __launch_bounds__(64) q8_0_soa_shexp_down_gate_add_multi_kernel(
    const uint8_t* __restrict__ w_down_soa,
    const SmemQ8_1* __restrict__ shexp_h_q8,
    const float* __restrict__ shexp_sig,
    float* __restrict__ branch_out_inout,
    int32_t rows,
    int32_t out_dim,
    int32_t n_ff
) {
    constexpr int R_MAX = N_TILES * 8;
    __shared__ union {
        alignas(16) int32_t sm_a[2][3][16][16];
        float sm_out[2][16][R_MAX];
    } sm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.x * 16;
    if (m0 >= out_dim) return;

    const int n_blocks = n_ff >> 5;
    const int b_start = (n_blocks * warp) / 2;
    const int b_end = (n_blocks * (warp + 1)) / 2;

    float acc[N_TILES][4];
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_down_soa),
            reinterpret_cast<const uint16_t*>(w_down_soa + (size_t)out_dim * n_ff),
            shexp_h_q8, sm.sm_a[warp], m0, out_dim, 0, rows, n_ff, n_blocks, b_start, b_end, lane, acc
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_down_soa),
            reinterpret_cast<const uint16_t*>(w_down_soa + (size_t)out_dim * n_ff),
            shexp_h_q8, m0, out_dim, 0, rows, n_ff, n_blocks, b_start, b_end, lane, acc
        );
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (warp == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            sm.sm_out[1][grp][col0]     = acc[nt][0];
            sm.sm_out[1][grp][col1]     = acc[nt][1];
            sm.sm_out[1][grp + 8][col0] = acc[nt][2];
            sm.sm_out[1][grp + 8][col1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            const float v0 = acc[nt][0] + sm.sm_out[1][grp][col0];
            const float v1 = acc[nt][1] + sm.sm_out[1][grp][col1];
            const float v2 = acc[nt][2] + sm.sm_out[1][grp + 8][col0];
            const float v3 = acc[nt][3] + sm.sm_out[1][grp + 8][col1];
            const float sig0 = (col0 < rows) ? shexp_sig[col0] : 0.0f;
            const float sig1 = (col1 < rows) ? shexp_sig[col1] : 0.0f;
            if (row_m0 < out_dim && col0 < rows) branch_out_inout[(size_t)col0 * out_dim + row_m0] += sig0 * v0;
            if (row_m0 < out_dim && col1 < rows) branch_out_inout[(size_t)col1 * out_dim + row_m0] += sig1 * v1;
            if (row_m1 < out_dim && col0 < rows) branch_out_inout[(size_t)col0 * out_dim + row_m1] += sig0 * v2;
            if (row_m1 < out_dim && col1 < rows) branch_out_inout[(size_t)col1 * out_dim + row_m1] += sig1 * v3;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Parallel Gate+Up Stage 1 (rows = 9..24, n_ff = 512): 32 M-tiles of 16 channels + 1 scalar CTA = 33 CTAs (2x SMs vs 17!).
// 8 warps = 4 warps on w_gate + 4 warps on w_up in PARALLEL -> half register pressure (ZERO spill) & 2x parallel HBM!
// Writes full FP32 SwiGLU(g, u) to `shexp_f32_out[rows, n_ff]` (L2-resident for Stage 2 in-SMEM Q8_1 quant!).
template <int N_TILES>
__global__ void __launch_bounds__(256) q8_0_soa_shexp_swiglu_parallel_f32_kernel(
    const uint8_t* __restrict__ w_gate_soa,
    const uint8_t* __restrict__ w_up_soa,
    const uint16_t* __restrict__ w_gate_inp_bf16,
    const SmemQ8_1* __restrict__ x_q8_1,
    const float* __restrict__ x_f32,
    float* __restrict__ shexp_f32_out,
    float* __restrict__ shexp_sig_out,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim
) {
    constexpr int R_MAX = N_TILES * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31
    const int n_m_tiles = n_ff >> 4;
    const int r0 = (int)blockIdx.y * R_MAX;
    const int nr = min(R_MAX, rows - r0);
    if (nr <= 0) return;

    if (blockIdx.x == (unsigned)n_m_tiles) {
        barbatos_pdl_wait();
        const int n8 = in_dim >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(w_gate_inp_bf16);
        float acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;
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
            for (int r = 0; r < R_MAX; ++r) {
                if (r < nr) {
                    const float4* xv = reinterpret_cast<const float4*>(x_f32 + (size_t)(r0 + r) * in_dim);
                    const float4 x0 = xv[i * 2];
                    const float4 x1 = xv[i * 2 + 1];
                    acc[r] = fmaf(f0.x, x0.x, acc[r]); acc[r] = fmaf(f0.y, x0.y, acc[r]);
                    acc[r] = fmaf(f1.x, x0.z, acc[r]); acc[r] = fmaf(f1.y, x0.w, acc[r]);
                    acc[r] = fmaf(f2.x, x1.x, acc[r]); acc[r] = fmaf(f2.y, x1.y, acc[r]);
                    acc[r] = fmaf(f3.x, x1.z, acc[r]); acc[r] = fmaf(f3.y, x1.w, acc[r]);
                }
            }
        }
        __shared__ float s_sc[R_MAX][8];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const float v = warp_sum(acc[r]);
            if (lane == 0) s_sc[r][warp] = v;
        }
        __syncthreads();
        if (tid < nr) {
            const float g = s_sc[tid][0] + s_sc[tid][1] + s_sc[tid][2] + s_sc[tid][3]
                          + s_sc[tid][4] + s_sc[tid][5] + s_sc[tid][6] + s_sc[tid][7];
            shexp_sig_out[r0 + tid] = 1.0f / (1.0f + __expf(-g));
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    __shared__ union {
        alignas(16) int32_t sm_a[8][3][16][16];
        float red[2][4][16][R_MAX];
    } sm;

    const int is_up = warp >> 2;  // 0 = gate, 1 = up
    const int wk = warp & 3;      // 0..3 K-split
    const int m0 = (int)blockIdx.x * 16;
    const int n_blocks = in_dim >> 5;
    const int b_start = (n_blocks * wk) / 4;
    const int b_end = (n_blocks * (wk + 1)) / 4;
    const uint8_t* w_base = is_up ? w_up_soa : w_gate_soa;

    float a[N_TILES][4];
    if (((b_end - b_start) & 1) == 0 && (b_start & 1) == 0 && (n_blocks & 3) == 0 && b_end > b_start) {
        mma_q8_0_soa_kslice_vec128<N_TILES>(
            reinterpret_cast<const int8_t*>(w_base),
            reinterpret_cast<const uint16_t*>(w_base + (size_t)n_ff * in_dim),
            x_q8_1, sm.sm_a[warp], m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, a
        );
        __syncthreads();
    } else {
        mma_q8_0_soa_kslice<N_TILES>(
            reinterpret_cast<const int8_t*>(w_base),
            reinterpret_cast<const uint16_t*>(w_base + (size_t)n_ff * in_dim),
            x_q8_1, m0, n_ff, r0, rows, in_dim, n_blocks, b_start, b_end, lane, a
        );
    }

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int col0 = nt * 8 + c0;
        const int col1 = nt * 8 + c1;
        sm.red[is_up][wk][grp][col0]     = a[nt][0];
        sm.red[is_up][wk][grp][col1]     = a[nt][1];
        sm.red[is_up][wk][grp + 8][col0] = a[nt][2];
        sm.red[is_up][wk][grp + 8][col1] = a[nt][3];
    }
    __syncthreads();

    if (warp == 0) {
        const int ch0 = m0 + grp;
        const int ch1 = ch0 + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            const float g0 = sm.red[0][0][grp][col0] + sm.red[0][1][grp][col0] + sm.red[0][2][grp][col0] + sm.red[0][3][grp][col0];
            const float g1 = sm.red[0][0][grp][col1] + sm.red[0][1][grp][col1] + sm.red[0][2][grp][col1] + sm.red[0][3][grp][col1];
            const float g2 = sm.red[0][0][grp + 8][col0] + sm.red[0][1][grp + 8][col0] + sm.red[0][2][grp + 8][col0] + sm.red[0][3][grp + 8][col0];
            const float g3 = sm.red[0][0][grp + 8][col1] + sm.red[0][1][grp + 8][col1] + sm.red[0][2][grp + 8][col1] + sm.red[0][3][grp + 8][col1];
            const float u0 = sm.red[1][0][grp][col0] + sm.red[1][1][grp][col0] + sm.red[1][2][grp][col0] + sm.red[1][3][grp][col0];
            const float u1 = sm.red[1][0][grp][col1] + sm.red[1][1][grp][col1] + sm.red[1][2][grp][col1] + sm.red[1][3][grp][col1];
            const float u2 = sm.red[1][0][grp + 8][col0] + sm.red[1][1][grp + 8][col0] + sm.red[1][2][grp + 8][col0] + sm.red[1][3][grp + 8][col0];
            const float u3 = sm.red[1][0][grp + 8][col1] + sm.red[1][1][grp + 8][col1] + sm.red[1][2][grp + 8][col1] + sm.red[1][3][grp + 8][col1];
            if (col0 < nr) {
                shexp_f32_out[(size_t)(r0 + col0) * n_ff + ch0] = (g0 / (1.0f + __expf(-g0))) * u0;
                shexp_f32_out[(size_t)(r0 + col0) * n_ff + ch1] = (g2 / (1.0f + __expf(-g2))) * u2;
            }
            if (col1 < nr) {
                shexp_f32_out[(size_t)(r0 + col1) * n_ff + ch0] = (g1 / (1.0f + __expf(-g1))) * u1;
                shexp_f32_out[(size_t)(r0 + col1) * n_ff + ch1] = (g3 / (1.0f + __expf(-g3))) * u3;
            }
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// High-occupancy Stage 2 (n_ff == 512): splits 8-row tiles across blockIdx.y (128x3 = 384 CTAs at B=17..24!),
// quantizes each warp's 4-block K-slice of L2-hot FP32 `shexp_f32` directly into tiny 6.1 KiB SMEM Q8_1,
// then runs INT8 TC vec128 Q8_0 SoA down-proj + fused `branch_out += sig * y` with SPLIT_K = 4 warps!
// Grid: ((out_dim + 15) / 16, (rows + 7) / 8), Block: 128
template <int N_TILES>
__global__ void __launch_bounds__(128) q8_0_soa_shexp_down_gate_add_f32_split4_kernel(
    const uint8_t* __restrict__ w_down_soa,
    const float* __restrict__ shexp_f32,
    const float* __restrict__ shexp_sig,
    float* __restrict__ branch_out_inout,
    int32_t rows,
    int32_t out_dim
) {
    constexpr int R_MAX = N_TILES * 8;
    constexpr int N_FF = 512;
    constexpr int N_BLOCKS = 16;
    __shared__ union {
        alignas(16) int32_t sm_a[4][3][16][16];
        float sm_out[4][16][R_MAX];
    } sm;
    __shared__ SmemQ8_1 s_h[R_MAX][N_BLOCKS];

    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int m0 = blockIdx.x * 16;
    const int r0 = (int)blockIdx.y * R_MAX;
    const int nr = min(R_MAX, rows - r0);
    if (m0 >= out_dim || nr <= 0) return;

    const int b_start = warp * 4;
    const int b_end = b_start + 4;

    barbatos_pdl_wait();
    // Each warp quantizes ONLY its own 4 K-blocks [b_start..b_end) for this CTA's 8-row slice!
    for (int ri = 0; ri < nr; ++ri) {
        const float* xrow = shexp_f32 + (size_t)(r0 + ri) * N_FF;
#pragma unroll
        for (int b = b_start; b < b_end; ++b) {
            const float y = xrow[(b << 5) + lane];
            const float amax = warp_max(fabsf(y));
            const float scale = amax / 127.0f;
            const float inv_s = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
            const int32_t qi = max(-127, min(127, __float2int_rn(y * inv_s))) & 0xFF;
            const int32_t q1 = __shfl_down_sync(0xffffffffu, qi, 1);
            const int32_t q2 = __shfl_down_sync(0xffffffffu, qi, 2);
            const int32_t q3 = __shfl_down_sync(0xffffffffu, qi, 3);
            if ((lane & 3) == 0) {
                s_h[ri][b].qs[lane >> 2] = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
            }
            if (lane == 0) s_h[ri][b].d = scale;
        }
    }
    __syncwarp();

    float acc[N_TILES][4];
    mma_q8_0_soa_kslice_vec128<N_TILES>(
        reinterpret_cast<const int8_t*>(w_down_soa),
        reinterpret_cast<const uint16_t*>(w_down_soa + (size_t)out_dim * N_FF),
        &s_h[0][0], sm.sm_a[warp], m0, out_dim, 0, nr, N_FF, N_BLOCKS, b_start, b_end, lane, acc
    );
    __syncthreads();

    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (warp > 0) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            sm.sm_out[warp][grp][col0]     = acc[nt][0];
            sm.sm_out[warp][grp][col1]     = acc[nt][1];
            sm.sm_out[warp][grp + 8][col0] = acc[nt][2];
            sm.sm_out[warp][grp + 8][col1] = acc[nt][3];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int row_m0 = m0 + grp;
        const int row_m1 = m0 + grp + 8;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int col0 = nt * 8 + c0;
            const int col1 = nt * 8 + c1;
            const float v0 = acc[nt][0] + sm.sm_out[1][grp][col0] + sm.sm_out[2][grp][col0] + sm.sm_out[3][grp][col0];
            const float v1 = acc[nt][1] + sm.sm_out[1][grp][col1] + sm.sm_out[2][grp][col1] + sm.sm_out[3][grp][col1];
            const float v2 = acc[nt][2] + sm.sm_out[1][grp + 8][col0] + sm.sm_out[2][grp + 8][col0] + sm.sm_out[3][grp + 8][col0];
            const float v3 = acc[nt][3] + sm.sm_out[1][grp + 8][col1] + sm.sm_out[2][grp + 8][col1] + sm.sm_out[3][grp + 8][col1];
            const float sig0 = (col0 < nr) ? shexp_sig[r0 + col0] : 0.0f;
            const float sig1 = (col1 < nr) ? shexp_sig[r0 + col1] : 0.0f;
            if (row_m0 < out_dim && col0 < nr) branch_out_inout[(size_t)(r0 + col0) * out_dim + row_m0] += sig0 * v0;
            if (row_m0 < out_dim && col1 < nr) branch_out_inout[(size_t)(r0 + col1) * out_dim + row_m0] += sig1 * v1;
            if (row_m1 < out_dim && col0 < nr) branch_out_inout[(size_t)(r0 + col0) * out_dim + row_m1] += sig0 * v2;
            if (row_m1 < out_dim && col1 < nr) branch_out_inout[(size_t)(r0 + col1) * out_dim + row_m1] += sig1 * v3;
        }
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

} // namespace

extern "C" {

int32_t barbatos_embed_rmsnorm_bf16(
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
    if (n_embd <= 0) return (int32_t)cudaErrorInvalidValue;
    embed_rmsnorm_bf16_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        embed_bf16, norm_w, token_ids, out_f32, n_embd, eps);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t dim,
    float eps,
    void* stream
) {
    if (rows <= 0) return 0;
    if (dim <= 0) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(rmsnorm_f32_kernel, dim3(rows), dim3(256), 0, stream, x, w, out, dim, eps);
}

int32_t barbatos_qwen4_dense_cta_fix_set_override(int32_t mode) {
    g_qwen4_dense_cta_fix_override.store(mode, std::memory_order_relaxed);
    return 0;
}

int32_t barbatos_quantize_q8_1_f32(
    const float* x_f32,
    void* x_q8_1,
    int32_t rows,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0) return 0;
    if (in_dim <= 0 || (in_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const int32_t n_blocks = in_dim >> 5;
    if ((rows <= 64 || (qwen4_dense_cta_fix_enabled() && rows <= 65535)) && n_blocks > 8) {
        dim3 grid((unsigned)((n_blocks + 7) / 8), (unsigned)rows);
        return (int32_t)barbatos_launch_pdl(quantize_q8_1_f32_2d_kernel, grid, dim3(256), 0, stream,
            x_f32, (SmemQ8_1*)x_q8_1, in_dim);
    }
    return (int32_t)barbatos_launch_pdl(quantize_q8_1_f32_kernel, dim3(rows), dim3(256), 0, stream,
        x_f32, (SmemQ8_1*)x_q8_1, in_dim);
}

int32_t barbatos_q8_0_soa_gemm_preq_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (in_dim <= 0 || (in_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const bool cta_fix = qwen4_dense_cta_fix_enabled() || barbatos_dsv41_dense_cta_fix_enabled();
    const int32_t tile64_ctas = ((out_dim + 63) / 64) * ((rows + 127) / 128);
    if (rows >= 64 && tile64_ctas >= 188 && (in_dim & 127) == 0) {
        dim3 grid((out_dim + 63) / 64, (rows + 127) / 128);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_tile64_mma_kernel, grid, dim3(256), 0, stream,
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
    }
    const int32_t tile32_ctas = ((out_dim + 31) / 32) * ((rows + 31) / 32);
    if (rows >= 64 && tile32_ctas >= 188 && (in_dim & 127) == 0) {
        dim3 grid((out_dim + 31) / 32, (rows + 31) / 32);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_tile32_mma_kernel, grid, dim3(128), 0, stream,
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
    }
    const bool lowbatch_opt = q8_lowbatch_opt_enabled();
    if (rows >= (lowbatch_opt ? 4 : 5) && (in_dim & 127) == 0) {
        const int32_t n_tiles = (out_dim + 15) / 16;
        // SM120 occupancy fix: only take the 4-warp nosmem path when it actually
        // supplies >= 188 CTAs; hc_up (out_dim=8192) would otherwise launch only
        // 128 CTAs on 188 SMs!
        const bool nosmem_wide = cta_fix
            ? ((out_dim + 63) / 64) >= 188
            : (out_dim >= 4096);
        // SM120 rows=17..128 path when tile32_ctas < 188:
        // - wide (nosmem_wide, >=188 CTAs): single-pass nosmem<4>/<8>.
        // - narrow (n_tiles < 200): 8-row tiles x 16 output rows at 4 warps (SPLIT_K=4)
        //   to fill all 188 SMs while hitting L2-hot weights.
        // - medium (n_tiles >= 200, e.g. hc_up 512 tiles): 16-row tiles x 2 warps
        //   already launches 1024+ CTAs with 2x fewer weight reads!
        if (cta_fix && rows >= 17 && rows <= 128) {
            if (nosmem_wide) {
                const int nt = rows <= 32 ? 4 : 8;
                dim3 grid((out_dim + 63) / 64, (rows + nt * 8 - 1) / (nt * 8));
                if (nt == 4)
                    return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_nosmem_kernel<4>, grid, dim3(128), 0, stream,
                        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_nosmem_kernel<8>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            if (n_tiles < 200) {
                dim3 grid(n_tiles, (rows + 7) / 8);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            dim3 grid(n_tiles, (rows + 15) / 16);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<2, 2>, grid, dim3(64), 0, stream,
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        }
        if (rows >= 17 && rows <= 24) {
            if (nosmem_wide) {
                dim3 grid((out_dim + 63) / 64, 1);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_nosmem_kernel<3>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            if (n_tiles < 200) {
                // Split 8-row tiles across blockIdx.y (e.g. out_proj 128x3=384 CTAs on 188 SMs, L2 weight reuse!)
                dim3 grid(n_tiles, (rows + 7) / 8);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            } else {
                dim3 grid(n_tiles, 1);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<3, 2>, grid, dim3(64), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
        }
        if (rows >= 9) {
            if (rows <= 16 && nosmem_wide) {
                dim3 grid((out_dim + 63) / 64, 1);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_nosmem_kernel<2>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            if (rows <= 16 && n_tiles < 200 && lowbatch_opt) {
                // Single weight pass (N_TILES=2, grid.y=1) eliminates 2x HBM/L2 weight double-read at rows=9..16!
                dim3 grid(n_tiles, 1);
                if (in_dim >= 2048 && (in_dim & 511) == 0) {
                    return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<2, 8>, grid, dim3(256), 0, stream,
                        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
                }
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<2, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            if (n_tiles < 200) {
                dim3 grid(n_tiles, (rows + 7) / 8);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            } else {
                dim3 grid(n_tiles, (rows + 15) / 16);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<2, 2>, grid, dim3(64), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
        }
        // rows = 4..8: SM 12.0 INT8 Tensor Core mma.sync.m16n8k32
        if (nosmem_wide) {
            dim3 grid((out_dim + 63) / 64, 1);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_nosmem_kernel<1>, grid, dim3(128), 0, stream,
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        } else if (n_tiles < 200) {
            dim3 grid(n_tiles, 1);
            if (lowbatch_opt && in_dim >= 2048 && (in_dim & 511) == 0) {
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 8>, grid, dim3(256), 0, stream,
                    (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
            }
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        } else {
            dim3 grid(n_tiles, 1);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_mma_kernel<1, 2>, grid, dim3(64), 0, stream,
                (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
        }
    }
    if (rows >= 5) {
        dim3 grid((out_dim + 1) / 2, (rows + 7) / 8);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_tile8_kernel, grid, dim3(64), 0, stream,
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
    }
    if (rows >= 2) {
        dim3 grid((out_dim + 1) / 2, (rows + 3) / 4);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_tile4_kernel, grid, dim3(64), 0, stream,
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
    }
    dim3 grid((out_dim + 1) / 2, rows);
    return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_preq_kernel, grid, dim3(64), 0, stream,
        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, out_dim, in_dim);
}

#if defined(__linux__)
// Explicit 32-row (rows 25..=32) attn_out Q8_0 preq GEMM entry point (Linux CUDA only).
// Audit finding: barbatos_q8_0_soa_gemm_preq_f32 already routes rows 25..=32 with
// out_dim <= 4096 (n_tiles < 200) onto the same <1, 4> 8-row-tiled split-K MMA kernel
// as rows 17..=24, so this entry point pins and validates that proven rectangle rather
// than switching to the wide-out_dim nosmem kernel (which yields only 32-64 CTAs for
// out_dim=2048, far below Blackwell's 188 SMs).
int32_t barbatos_q8_0_soa_gemm_preq_outproj32_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows < 25 || rows > 32) return (int32_t)cudaErrorInvalidValue;
    if (out_dim < 512 || out_dim > 4096) return (int32_t)cudaErrorInvalidValue;
    if (in_dim <= 0 || (in_dim & 127) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!w_q8_soa || !x_q8_1 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    if ((((uintptr_t)w_q8_soa) & 15) != 0 || (((uintptr_t)x_q8_1) & 15) != 0)
        return (int32_t)cudaErrorInvalidValue;
    const int32_t n_tiles = (out_dim + 15) / 16;
    dim3 grid((unsigned)n_tiles, (unsigned)((rows + 7) / 8));
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
}
#endif

int32_t barbatos_q8_0_soa_swiglu_preq_f32(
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
    if (in_dim <= 0 || (in_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const bool cta_fix = qwen4_dense_cta_fix_enabled() || barbatos_dsv41_dense_cta_fix_enabled();
    const int32_t swiglu_tile32_ctas = ((n_ff + 31) / 32) * ((rows + 31) / 32);
    if ((!cta_fix || swiglu_tile32_ctas >= 188) && rows >= 64 && (in_dim & 127) == 0) {
        dim3 grid((n_ff + 31) / 32, (rows + 31) / 32);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_tile32_mma_kernel<false>, grid, dim3(128), 0, stream,
            (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
            out_f32, (SmemQ8_1*)nullptr, rows, n_ff, in_dim);
    }
    if (rows >= 5 && (in_dim & 127) == 0) {
        const int32_t n_tiles = (n_ff + 15) / 16;
        if (cta_fix && rows >= 17 && rows <= 128) {
            // When tile32_ctas < 188 (or rows=17..63), prefer 16-row tiles at SPLIT_K=4
            // when they supply >= 188 CTAs (2x less weight traffic than 8-row tiles!),
            // else 8-row tiles at SPLIT_K=4 for narrow n_ff (e.g. 512).
            const int32_t ctas16 = n_tiles * ((rows + 15) / 16);
            if (ctas16 >= 188) {
                dim3 grid(n_tiles, (rows + 15) / 16);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<2, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                    out_f32, rows, n_ff, in_dim);
            }
            dim3 grid(n_tiles, (rows + 7) / 8);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                out_f32, rows, n_ff, in_dim);
        }
        if (rows >= 9) {
            dim3 grid(n_tiles, (rows + 15) / 16);
            if (cta_fix) {
                return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<2, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                    out_f32, rows, n_ff, in_dim);
            }
            return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<2, 2>, grid, dim3(64), 0, stream,
                (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                out_f32, rows, n_ff, in_dim);
        }
        dim3 grid(n_tiles, 1);
        if (n_tiles < 128) {
            return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
                (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                out_f32, rows, n_ff, in_dim);
        } else {
            return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_mma_kernel<1, 2>, grid, dim3(64), 0, stream,
                (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
                out_f32, rows, n_ff, in_dim);
        }
    }
    dim3 grid((n_ff + 1) / 2, (rows + 7) / 8);
    return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_tile8_kernel, grid, dim3(64), 0, stream,
        (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
        out_f32, rows, n_ff, in_dim);
}

int32_t barbatos_q8_0_soa_swiglu_preq_q8_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* x_q8_1,
    void* out_q8_1,
    int32_t rows,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || n_ff <= 0) return 0;
    if ((n_ff & 31) != 0 || in_dim <= 0 || (in_dim & 127) != 0 || !w_gate_soa || !w_up_soa || !x_q8_1 || !out_q8_1) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(n_ff / 32), (unsigned)((rows + 31) / 32));
    return (int32_t)barbatos_launch_pdl(q8_0_soa_swiglu_preq_tile32_mma_kernel<true>, grid, dim3(128), 0, stream,
        (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, (const SmemQ8_1*)x_q8_1,
        (float*)nullptr, (SmemQ8_1*)out_q8_1, rows, n_ff, in_dim);
}

int32_t barbatos_q8_0_soa_gemm_q6_preq_f32(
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
    if (in_dim <= 0 || (in_dim & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const bool cta_fix = qwen4_dense_cta_fix_enabled();
    if (rows >= 64 && (in_dim & 127) == 0) {
        const int32_t t0 = (d0 + 63) / 64;
        const int32_t t1 = (d1 + 63) / 64;
        const int32_t t2 = (d2 + 63) / 64;
        const int32_t t3 = (d3 + 63) / 64;
        const int32_t t4 = (d4 + 63) / 64;
        const int32_t t5 = (d5 + 63) / 64;
        const int32_t total_t = t0 + t1 + t2 + t3 + t4 + t5;
        const int32_t tile64_ctas = total_t * ((rows + 127) / 128);
        // Critical DFlash2 SM120 occupancy guard: DFlash2 QKV has total_t=40
        // (only 40/188 = 21.3% SM occupancy at rows=64..128 without this check!).
        if (!cta_fix || tile64_ctas >= 188) {
            dim3 grid(total_t, (rows + 127) / 128);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_tile64_mma_kernel, grid, dim3(256), 0, stream,
                (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                (const SmemQ8_1*)x_q8_1, rows, in_dim);
        }
    }
    if (rows >= 4 && (in_dim & 127) == 0) {
        const int32_t t0 = (d0 + 15) / 16;
        const int32_t t1 = (d1 + 15) / 16;
        const int32_t t2 = (d2 + 15) / 16;
        const int32_t t3 = (d3 + 15) / 16;
        const int32_t t4 = (d4 + 15) / 16;
        const int32_t t5 = (d5 + 15) / 16;
        const int32_t total_t = t0 + t1 + t2 + t3 + t4 + t5;
        if (rows >= 17 && rows <= 24) {
            if (total_t >= 200) {
                // 772 CTAs x 2 warps (SPLIT_K=2 vec128) eliminates the 193-CTA (188+5) tail wave on Blackwell!
                dim3 grid(total_t, 1);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<3, 2>, grid, dim3(64), 0, stream,
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            }
            dim3 grid(total_t, 1);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<3, 4>, grid, dim3(128), 0, stream,
                (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                (const SmemQ8_1*)x_q8_1, rows, in_dim);
        }
        if (rows >= 9) {
            if (rows <= 16 && total_t >= 200) {
                dim3 grid(total_t, 1);
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<2, 2>, grid, dim3(64), 0, stream,
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            }
            dim3 grid(total_t, (rows + 15) / 16);
            if (total_t < 200) {
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<2, 4>, grid, dim3(128), 0, stream,
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            } else {
                return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<2, 2>, grid, dim3(64), 0, stream,
                    (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                    (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                    (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                    (const SmemQ8_1*)x_q8_1, rows, in_dim);
            }
        }
        // For rows = 4..8, use 128-bit cp.async 4-warp INT8 Tensor Core kernel when wide (GDN/QSA q6), else split-K MMA!
        if (total_t >= 200) {
            dim3 grid((total_t + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_vec128_kernel<1>, grid, dim3(128), 0, stream,
                (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
                (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
                (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
                (const SmemQ8_1*)x_q8_1, rows, in_dim);
        }
        dim3 grid(total_t, 1);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
            (const uint8_t*)w0, out0, d0, t0, (const uint8_t*)w1, out1, d1, t1,
            (const uint8_t*)w2, out2, d2, t2, (const uint8_t*)w3, out3, d3, t3,
            (const uint8_t*)w4, out4, d4, t4, (const uint8_t*)w5, out5, d5, t5,
            (const SmemQ8_1*)x_q8_1, rows, in_dim);
    }
    if (rows >= 5) {
        dim3 grid((total + 3) / 4, (rows + 7) / 8);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_tile8_kernel, grid, dim3(128), 0, stream,
            (const uint8_t*)w0, out0, d0, (const uint8_t*)w1, out1, d1,
            (const uint8_t*)w2, out2, d2, (const uint8_t*)w3, out3, d3,
            (const uint8_t*)w4, out4, d4, (const uint8_t*)w5, out5, d5,
            (const SmemQ8_1*)x_q8_1, rows, in_dim);
    }
    if (rows >= 2) {
        dim3 grid((total + 3) / 4, (rows + 3) / 4);
        return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_tile4_kernel, grid, dim3(128), 0, stream,
            (const uint8_t*)w0, out0, d0, (const uint8_t*)w1, out1, d1,
            (const uint8_t*)w2, out2, d2, (const uint8_t*)w3, out3, d3,
            (const uint8_t*)w4, out4, d4, (const uint8_t*)w5, out5, d5,
            (const SmemQ8_1*)x_q8_1, rows, in_dim);
    }
    dim3 grid((total + 3) / 4, rows);
    return (int32_t)barbatos_launch_pdl(q8_0_soa_gemm_q6_preq_kernel, grid, dim3(128), 0, stream,
        (const uint8_t*)w0, out0, d0, (const uint8_t*)w1, out1, d1,
        (const uint8_t*)w2, out2, d2, (const uint8_t*)w3, out3, d3,
        (const uint8_t*)w4, out4, d4, (const uint8_t*)w5, out5, d5,
        (const SmemQ8_1*)x_q8_1, in_dim);
}

#if defined(__linux__)
// Single-pass 32-row Q8_0 preq verification GEMM (Linux CUDA only).
int32_t barbatos_qwen4_gemm_preq_verify32_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows < 26 || rows > 32 || (rows & 1) != 0) return (int32_t)cudaErrorInvalidValue;
    if (out_dim < 4096 || in_dim <= 0 || (in_dim & 127) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!w_q8_soa || !x_q8_1 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(((int64_t)out_dim + 63) / 64), 1u);
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_gemm_preq_mma_nosmem_kernel<4>, grid, dim3(128), 0, stream,
        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
}

// Single-pass 32-row Q6 verification GEMM (Linux CUDA only).
int32_t barbatos_qwen4_gemm_q6_verify32_f32(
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
    if (rows < 26 || rows > 32 || (rows & 1) != 0) return (int32_t)cudaErrorInvalidValue;
    if (in_dim <= 0 || (in_dim & 127) != 0 || !x_q8_1) return (int32_t)cudaErrorInvalidValue;

    const void* w[6] = {w0, w1, w2, w3, w4, w5};
    float* out[6] = {out0, out1, out2, out3, out4, out5};
    const int32_t d[6] = {d0, d1, d2, d3, d4, d5};
    int32_t t[6];
    int64_t total_t = 0;
    for (int i = 0; i < 6; ++i) {
        if (d[i] < 0) return (int32_t)cudaErrorInvalidValue;
        if (d[i] > 0 && (!w[i] || !out[i])) return (int32_t)cudaErrorInvalidValue;
        t[i] = (int32_t)(((int64_t)d[i] + 15) / 16);
        total_t += (int64_t)t[i];
    }
    if (total_t < 200 || total_t > 2147483647LL) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(int32_t)total_t, 1u);
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_gemm_q6_preq_mma_kernel<4, 2>, grid, dim3(64), 0, stream,
        (const uint8_t*)w0, out0, d0, t[0],
        (const uint8_t*)w1, out1, d1, t[1],
        (const uint8_t*)w2, out2, d2, t[2],
        (const uint8_t*)w3, out3, d3, t[3],
        (const uint8_t*)w4, out4, d4, t[4],
        (const uint8_t*)w5, out5, d5, t[5],
        (const SmemQ8_1*)x_q8_1, rows, in_dim);
}
#endif

#if defined(__linux__)
// ---- 64/128-lane helper entry points (rows 25..=128, odd and even) ----
// Every helper below keeps the <=32 dispatch of the generic entry points untouched.
int32_t barbatos_qwen4_shexp_batch64_f32(
    const void* gate, const void* up, const void* down, const uint16_t* gate_inp,
    const void* x_q8, const float* x, float* hidden, float* sig, float* out,
    int32_t rows, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream
) {
    if (rows < 25 || rows > 128 || in_dim != 2048 || out_dim != 2048
        || n_ff != 512 || !gate || !up || !down || !gate_inp || !x_q8 || !x
        || !hidden || !sig || !out) return (int32_t)cudaErrorInvalidValue;
    const unsigned tiles = (unsigned)((rows + 7) / 8);
    const cudaError_t rc = barbatos_launch_pdl(
        q8_0_soa_shexp_swiglu_parallel_f32_kernel<1>, dim3(33u, tiles), dim3(256), 0, stream,
        (const uint8_t*)gate, (const uint8_t*)up, gate_inp, (const SmemQ8_1*)x_q8,
        x, hidden, sig, rows, n_ff, in_dim);
    if (rc != cudaSuccess) return (int32_t)rc;
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_shexp_down_gate_add_f32_split4_kernel<1>, dim3(128u, tiles), dim3(128), 0, stream,
        (const uint8_t*)down, (const float*)hidden, (const float*)sig, out, rows, out_dim);
}

// Wide Q8_0 preq GEMM for 25..=128 rows: out_dim >= 4096 (LM head) uses the
// 4-row-tiled nosmem<4> kernel across blockIdx.y = (rows+31)/32; narrower shapes
// (attn_out) use the split-K <1,4> 8-row-tiled MMA kernel across (rows+7)/8.
int32_t barbatos_qwen4_gemm_preq_batch64_f32(
    const void* w_q8_soa,
    const void* x_q8_1,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows < 25 || rows > 128) return (int32_t)cudaErrorInvalidValue;
    if (out_dim <= 0 || in_dim <= 0 || (in_dim & 127) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!w_q8_soa || !x_q8_1 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    if (out_dim >= 4096) {
        dim3 grid((unsigned)(((int64_t)out_dim + 63) / 64), (unsigned)((rows + 31) / 32));
        return (int32_t)barbatos_launch_pdl(
            q8_0_soa_gemm_preq_mma_nosmem_kernel<4>, grid, dim3(128), 0, stream,
            (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
    }
    dim3 grid((unsigned)((out_dim + 15) / 16), (unsigned)((rows + 7) / 8));
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_gemm_preq_mma_kernel<1, 4>, grid, dim3(128), 0, stream,
        (const uint8_t*)w_q8_soa, (const SmemQ8_1*)x_q8_1, out_f32, rows, out_dim, in_dim);
}

// Six-way Q6 preq GEMM for 25..=128 rows: q6<4,2> across blockIdx.y = (rows+31)/32.
int32_t barbatos_qwen4_gemm_q6_batch64_f32(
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
    if (rows < 25 || rows > 128) return (int32_t)cudaErrorInvalidValue;
    if (in_dim <= 0 || (in_dim & 127) != 0 || !x_q8_1) return (int32_t)cudaErrorInvalidValue;

    const void* w[6] = {w0, w1, w2, w3, w4, w5};
    float* out[6] = {out0, out1, out2, out3, out4, out5};
    const int32_t d[6] = {d0, d1, d2, d3, d4, d5};
    int32_t t[6];
    int64_t total_t = 0;
    for (int i = 0; i < 6; ++i) {
        if (d[i] < 0) return (int32_t)cudaErrorInvalidValue;
        if (d[i] > 0 && (!w[i] || !out[i])) return (int32_t)cudaErrorInvalidValue;
        t[i] = (int32_t)(((int64_t)d[i] + 15) / 16);
        total_t += (int64_t)t[i];
    }
    if (total_t < 200 || total_t > 2147483647LL) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(int32_t)total_t, (unsigned)((rows + 31) / 32));
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_gemm_q6_preq_mma_kernel<4, 2>, grid, dim3(64), 0, stream,
        (const uint8_t*)w0, out0, d0, t[0],
        (const uint8_t*)w1, out1, d1, t[1],
        (const uint8_t*)w2, out2, d2, t[2],
        (const uint8_t*)w3, out3, d3, t[3],
        (const uint8_t*)w4, out4, d4, t[4],
        (const uint8_t*)w5, out5, d5, t[5],
        (const SmemQ8_1*)x_q8_1, rows, in_dim);
}

// Wide BF16 GEMM for 25..=128 rows using the rows8 MMA split-K kernel
// across blockIdx.y = (rows+7)/8 (proven 6.78x faster than tile32 at 26..32).
int32_t barbatos_bf16_gemm_64_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows < 25 || rows > 128) return (int32_t)cudaErrorInvalidValue;
    if (out_dim < 32 || out_dim > 8192) return (int32_t)cudaErrorInvalidValue;
    if (in_dim <= 0 || (in_dim & 63) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!w_bf16 || !x_f32 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    if ((((uintptr_t)w_bf16) & 15) != 0 || (((uintptr_t)x_f32) & 15) != 0)
        return (int32_t)cudaErrorInvalidValue;
    dim3 grid((out_dim + 15) / 16, (rows + 7) / 8);
    if ((in_dim & 127) == 0 && out_dim <= 512) {
        return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<8>, grid, dim3(256), 0, stream,
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
    }
    return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<4>, grid, dim3(128), 0, stream,
        w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
}
#endif

int32_t barbatos_q8_0_soa_shexp_fused_1row_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const float* x_f32,
    float* shexp_h_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (in_dim <= 0 || n_ff <= 0 || out_dim <= 0) return (int32_t)cudaErrorInvalidValue;
    if (in_dim > 2048 || n_ff > 1024 || (in_dim & 31) != 0 || (n_ff & 31) != 0) return (int32_t)cudaErrorInvalidValue;
    const unsigned g1 = (unsigned)((n_ff + 1) / 2 + 1);
    cudaError_t err = barbatos_launch_pdl(
        q8_0_soa_shexp_swiglu_scalar_1row_kernel, dim3(g1), dim3(64), 0, stream,
        (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
        x_f32, shexp_h_buf, shexp_sig_buf, n_ff, in_dim);
    if (err != cudaSuccess) return (int32_t)err;
    const unsigned g2 = (unsigned)((out_dim + 3) / 4);
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_shexp_down_add_1row_kernel, dim3(g2), dim3(128), 0, stream,
        (const uint8_t*)w_down_soa, shexp_h_buf, shexp_sig_buf, branch_out_inout, out_dim, n_ff);
}

#if defined(__linux__)
// Only the FP32 intermediate, 512-wide path has an audited fourth 8-row tile.
// Do not route these shapes through the <=24 Q8_1 scratch fallback.
int32_t barbatos_qwen4_shexp_verify32_f32(
    const void* gate, const void* up, const void* down, const uint16_t* gate_inp,
    const void* x_q8, const float* x, float* hidden, float* sig, float* out,
    int32_t rows, int32_t out_dim, int32_t n_ff, int32_t in_dim, void* stream
) {
    if (rows < 26 || rows > 32 || (rows & 1) || in_dim != 2048 || out_dim != 2048
        || n_ff != 512 || !gate || !up || !down || !gate_inp || !x_q8 || !x
        || !hidden || !sig || !out) return (int32_t)cudaErrorInvalidValue;
    const unsigned tiles = (unsigned)((rows + 7) / 8);
    const cudaError_t rc = barbatos_launch_pdl(
        q8_0_soa_shexp_swiglu_parallel_f32_kernel<1>, dim3(33u, tiles), dim3(256), 0, stream,
        (const uint8_t*)gate, (const uint8_t*)up, gate_inp, (const SmemQ8_1*)x_q8,
        x, hidden, sig, rows, n_ff, in_dim);
    if (rc != cudaSuccess) return (int32_t)rc;
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_shexp_down_gate_add_f32_split4_kernel<1>, dim3(128u, tiles), dim3(128), 0, stream,
        (const uint8_t*)down, (const float*)hidden, (const float*)sig, out, rows, out_dim);
}
#endif

int32_t barbatos_q8_0_soa_shexp_fused_multi_f32(
    const void* w_gate_soa,
    const void* w_up_soa,
    const void* w_down_soa,
    const uint16_t* w_gate_inp_bf16,
    const void* x_q8_1,
    const float* x_f32,
    void* shexp_h_q8_buf,
    float* shexp_sig_buf,
    float* branch_out_inout,
    int32_t rows,
    int32_t out_dim,
    int32_t n_ff,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0) return 0;
    if (rows > 24 || in_dim <= 0 || n_ff <= 0 || out_dim <= 0 || (in_dim & 31) != 0 || (n_ff & 31) != 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const unsigned g1 = (unsigned)((n_ff >> 5) + 1);
    const unsigned g2 = (unsigned)((out_dim + 15) / 16);
    if (rows <= 8) {
        cudaError_t err = barbatos_launch_pdl(
            q8_0_soa_shexp_swiglu_q8_scalar_multi_kernel<1>, dim3(g1), dim3(256), 0, stream,
            (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
            (const SmemQ8_1*)x_q8_1, x_f32, (SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
            rows, n_ff, in_dim);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            q8_0_soa_shexp_down_gate_add_multi_kernel<1>, dim3(g2), dim3(64), 0, stream,
            (const uint8_t*)w_down_soa, (const SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
            branch_out_inout, rows, out_dim, n_ff);
    }
    if (rows >= 9 && n_ff == 512) {
        const unsigned gp = (unsigned)((n_ff >> 4) + 1);
        const unsigned gy = (unsigned)((rows + 7) / 8);
        if (rows <= 16 && q8_lowbatch_opt_enabled()) {
            // Stage 1 only has gp=33 x-tiles on 188 SMs, so keep gy=2 (66 CTAs) for SM occupancy;
            // Stage 2 has g2=128 x-tiles, so N_TILES=2 (grid.y=1) eliminates w_down double-read!
            cudaError_t err = barbatos_launch_pdl(
                q8_0_soa_shexp_swiglu_parallel_f32_kernel<1>, dim3(gp, gy), dim3(256), 0, stream,
                (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
                (const SmemQ8_1*)x_q8_1, x_f32, (float*)shexp_h_q8_buf, shexp_sig_buf,
                rows, n_ff, in_dim);
            if (err != cudaSuccess) return (int32_t)err;
            return (int32_t)barbatos_launch_pdl(
                q8_0_soa_shexp_down_gate_add_f32_split4_kernel<2>, dim3(g2, 1u), dim3(128), 0, stream,
                (const uint8_t*)w_down_soa, (const float*)shexp_h_q8_buf, shexp_sig_buf,
                branch_out_inout, rows, out_dim);
        }
        cudaError_t err = barbatos_launch_pdl(
            q8_0_soa_shexp_swiglu_parallel_f32_kernel<1>, dim3(gp, gy), dim3(256), 0, stream,
            (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
            (const SmemQ8_1*)x_q8_1, x_f32, (float*)shexp_h_q8_buf, shexp_sig_buf,
            rows, n_ff, in_dim);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            q8_0_soa_shexp_down_gate_add_f32_split4_kernel<1>, dim3(g2, gy), dim3(128), 0, stream,
            (const uint8_t*)w_down_soa, (const float*)shexp_h_q8_buf, shexp_sig_buf,
            branch_out_inout, rows, out_dim);
    }
    if (rows <= 16) {
        cudaError_t err = barbatos_launch_pdl(
            q8_0_soa_shexp_swiglu_q8_scalar_multi_kernel<2>, dim3(g1), dim3(256), 0, stream,
            (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
            (const SmemQ8_1*)x_q8_1, x_f32, (SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
            rows, n_ff, in_dim);
        if (err != cudaSuccess) return (int32_t)err;
        return (int32_t)barbatos_launch_pdl(
            q8_0_soa_shexp_down_gate_add_multi_kernel<2>, dim3(g2), dim3(64), 0, stream,
            (const uint8_t*)w_down_soa, (const SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
            branch_out_inout, rows, out_dim, n_ff);
    }
    cudaError_t err = barbatos_launch_pdl(
        q8_0_soa_shexp_swiglu_q8_scalar_multi_kernel<3>, dim3(g1), dim3(256), 0, stream,
        (const uint8_t*)w_gate_soa, (const uint8_t*)w_up_soa, w_gate_inp_bf16,
        (const SmemQ8_1*)x_q8_1, x_f32, (SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
        rows, n_ff, in_dim);
    if (err != cudaSuccess) return (int32_t)err;
    return (int32_t)barbatos_launch_pdl(
        q8_0_soa_shexp_down_gate_add_multi_kernel<3>, dim3(g2), dim3(64), 0, stream,
        (const uint8_t*)w_down_soa, (const SmemQ8_1*)shexp_h_q8_buf, shexp_sig_buf,
        branch_out_inout, rows, out_dim, n_ff);
}

int32_t barbatos_bf16_gemm_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (in_dim <= 0) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 1 && out_dim <= 8 && (in_dim & 7) == 0
        && (((uintptr_t)w_bf16) & 15) == 0 && (((uintptr_t)x_f32) & 15) == 0) {
        return (int32_t)barbatos_launch_pdl(bf16_gemm_small_out_kernel, dim3((unsigned)rows), dim3(256), 0, stream,
            w_bf16, x_f32, out_f32, out_dim, in_dim);
    }
    if (rows >= 4 && rows <= 24 && out_dim >= 32 && out_dim <= 2048 && (in_dim & 63) == 0
        && (((uintptr_t)w_bf16) & 15) == 0 && (((uintptr_t)x_f32) & 15) == 0) {
        dim3 grid((out_dim + 15) / 16, (rows + 7) / 8);
        if ((in_dim & 127) == 0 && out_dim <= 512) {
            return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<8>, grid, dim3(256), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        }
        return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<4>, grid, dim3(128), 0, stream,
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
    }
    if (rows >= 9 && out_dim >= 32 && (in_dim & 15) == 0
        && (((uintptr_t)w_bf16) & 15) == 0 && (((uintptr_t)x_f32) & 15) == 0) {
        if (rows <= 32 && out_dim >= 4096) {
            dim3 grid((out_dim + 63) / 64, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tile64x32_mma_kernel, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        }
        const int32_t tile64_ctas = ((out_dim + 63) / 64) * ((rows + 63) / 64);
        if (tile64_ctas >= 128) {
            dim3 grid((out_dim + 63) / 64, (rows + 63) / 64);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tile64_mma_kernel, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        }
        dim3 grid((out_dim + 31) / 32, (rows + 31) / 32);
        return (int32_t)barbatos_launch_pdl(bf16_gemm_tile32_mma_kernel, grid, dim3(128), 0, stream,
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
    }
    if (rows >= 2 && (in_dim & 7) == 0 && (((uintptr_t)w_bf16) & 15) == 0 && (((uintptr_t)x_f32) & 15) == 0) {
        if (out_dim <= 256) {
            dim3 grid(out_dim, (rows + 7) / 8);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tile8_kernel<1>, grid, dim3(32), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 2) {
            dim3 grid((out_dim + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 2>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 4) {
            dim3 grid((out_dim + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 4>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 6) {
            dim3 grid((out_dim + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 6>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 8) {
            dim3 grid((out_dim + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 8>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else if (rows <= 16) {
            // Single HBM pass over 922 MB lm_head for batched 15/16-row speculative verify (2x less HBM than 2x tile8)!
            dim3 grid((out_dim + 3) / 4, 1);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 16>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        } else {
            dim3 grid((out_dim + 3) / 4, (rows + 7) / 8);
            return (int32_t)barbatos_launch_pdl(bf16_gemm_tilek_kernel<4, 8>, grid, dim3(128), 0, stream,
                w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
        }
    }
    if (rows == 1 && out_dim >= 128 && out_dim <= 512 && (in_dim & 31) == 0
        && (((uintptr_t)w_bf16) & 15) == 0 && (((uintptr_t)x_f32) & 15) == 0) {
        // 4-warp split-K (e.g. 256 CTAs x 4 warps = 1,024 warps for Qwen4 256x2048 router!)
        return (int32_t)barbatos_launch_pdl(bf16_gemm_vec_splitk_kernel, dim3((unsigned)out_dim), dim3(128), 0, stream,
            w_bf16, x_f32, out_f32, in_dim);
    }
    if (out_dim <= 128) {
        dim3 grid(out_dim, rows);
        return (int32_t)barbatos_launch_pdl(bf16_gemm_vec_kernel<1>, grid, dim3(32), 0, stream,
            w_bf16, x_f32, out_f32, out_dim, in_dim);
    } else {
        dim3 grid((out_dim + 3) / 4, rows);
        return (int32_t)barbatos_launch_pdl(bf16_gemm_vec_kernel<4>, grid, dim3(128), 0, stream,
            w_bf16, x_f32, out_f32, out_dim, in_dim);
    }
}

#if defined(__linux__)
// Explicit 32-row (rows 25..=32) BF16 GEMM entry point (Linux CUDA only).
// The rows8_mma_splitk_kernel is already shape-generic for any rows via
// blockIdx.y = 0..ceil(rows/8) and tail guards nr = min(8, rows - row_base), so both
// even and odd rows 25..=32 work. Previously rows > 24 fell out of the rows8 fast
// branch into bf16_gemm_tile32_mma_kernel (only 8 CTAs for 256x2048 on 188 SMs).
int32_t barbatos_bf16_gemm_32_f32(
    const uint16_t* w_bf16,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows < 25 || rows > 32) return (int32_t)cudaErrorInvalidValue;
    if (out_dim < 32 || out_dim > 8192) return (int32_t)cudaErrorInvalidValue;
    if (in_dim <= 0 || (in_dim & 63) != 0) return (int32_t)cudaErrorInvalidValue;
    if (!w_bf16 || !x_f32 || !out_f32) return (int32_t)cudaErrorInvalidValue;
    if ((((uintptr_t)w_bf16) & 15) != 0 || (((uintptr_t)x_f32) & 15) != 0)
        return (int32_t)cudaErrorInvalidValue;
    dim3 grid((out_dim + 15) / 16, (rows + 7) / 8);
    if ((in_dim & 127) == 0 && out_dim <= 512) {
        return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<8>, grid, dim3(256), 0, stream,
            w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
    }
    return (int32_t)barbatos_launch_pdl(bf16_gemm_rows8_mma_splitk_kernel<4>, grid, dim3(128), 0, stream,
        w_bf16, x_f32, out_f32, rows, out_dim, in_dim);
}
#endif

int32_t barbatos_f32_gemm_f32(
    const float* w_f32,
    const float* x_f32,
    float* out_f32,
    int32_t rows,
    int32_t out_dim,
    int32_t in_dim,
    void* stream
) {
    if (rows <= 0 || out_dim <= 0) return 0;
    if (in_dim <= 0) return (int32_t)cudaErrorInvalidValue;
    if (rows >= 32 && (in_dim & 15) == 0 && (((uintptr_t)w_f32) & 15u) == 0u && (((uintptr_t)x_f32) & 15u) == 0u) {
        dim3 grid((out_dim + 63) / 64, (rows + 63) / 64);
        f32_gemm_tile64_mma_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
            w_f32, x_f32, out_f32, rows, out_dim, in_dim);
        return (int32_t)cudaGetLastError();
    }
    if (rows >= 2 && (in_dim & 3) == 0 && (((uintptr_t)w_f32) & 15u) == 0u && (((uintptr_t)x_f32) & 15u) == 0u) {
        dim3 grid(out_dim, (rows + 3) / 4);
        return (int32_t)barbatos_launch_pdl(f32_gemm_tile4_kernel, grid, dim3(128), 0, stream,
            w_f32, x_f32, out_f32, rows, out_dim, in_dim);
    }
    dim3 grid(out_dim, rows);
    return (int32_t)barbatos_launch_pdl(f32_gemm_vec_kernel, grid, dim3(128), 0, stream,
        w_f32, x_f32, out_f32, out_dim, in_dim);
}

} // extern "C"
