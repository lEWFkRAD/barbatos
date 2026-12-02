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

struct __align__(2) BlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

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

    float ss = 0.0f;
    for (int c = tid; c < dim; c += blockDim.x) {
        float v = src[c];
        ss = fmaf(v, v, ss);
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
    for (int c = tid; c < dim; c += blockDim.x) {
        dst[c] = src[c] * inv * (w ? w[c] : 1.0f);
    }
}

// One warp per output row (4 warps = 4 output rows per block), grid.y = token rows.
// Exact Q8_0 dequant dot product with FP32 activations.
__global__ void q8_0_gemm_f32_kernel(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp;
    const int r = blockIdx.y;
    if (o >= out_dim) return;

    const int n_blocks = in_dim >> 5; // in_dim / 32
    const size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* w_row = w_q8 + (size_t)o * row_bytes;
    const float* x_row = x + (size_t)r * in_dim;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        __half dh;
        *reinterpret_cast<uint16_t*>(&dh) = d_bits;
        float d = __half2float(dh);
        int8_t q = (int8_t)blk[2 + lane];
        acc = fmaf(d * (float)q, x_row[(b << 5) + lane], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

// One warp per output row (4 warps = 4 output rows per block), grid.y = token rows.
__global__ void bf16_gemm_f32_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp;
    const int r = blockIdx.y;
    if (o >= out_dim) return;

    const uint16_t* w_row = w_bf16 + (size_t)o * in_dim;
    const float* x_row = x + (size_t)r * in_dim;

    float acc = 0.0f;
    for (int c = lane; c < in_dim; c += 32) {
        __nv_bfloat16 b;
        *reinterpret_cast<uint16_t*>(&b) = w_row[c];
        acc = fmaf(__bfloat162float(b), x_row[c], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
    }
}

__global__ void f32_gemm_f32_kernel(
    const float* __restrict__ w_f32,
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t out_dim,
    int32_t in_dim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp;
    const int r = blockIdx.y;
    if (o >= out_dim) return;

    const float* w_row = w_f32 + (size_t)o * in_dim;
    const float* x_row = x + (size_t)r * in_dim;

    float acc = 0.0f;
    for (int c = lane; c < in_dim; c += 32) {
        acc = fmaf(w_row[c], x_row[c], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out[(size_t)r * out_dim + o] = acc;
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
    dim3 grid((out_dim + 3) / 4, rows);
    q8_0_gemm_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)w_q8_0, x_f32, out_f32, out_dim, in_dim);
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
    dim3 grid((out_dim + 3) / 4, rows);
    bf16_gemm_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        w_bf16, x_f32, out_f32, out_dim, in_dim);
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
    dim3 grid((out_dim + 3) / 4, rows);
    f32_gemm_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        w_f32, x_f32, out_f32, out_dim, in_dim);
    return (int32_t)cudaGetLastError();
}

} // extern "C"
