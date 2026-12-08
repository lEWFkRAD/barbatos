// barbatos/cuda/src/qwen4_vision.cu
// Qwen3-VL vision tower (ViT + qwen3vl_merger) forward kernels for the Qwen4 pack.
// Phase 2 of the Barbatos native-vision program (see docs/vision-design.md).
//
// Activations are F32 throughout; weights are BF16 exactly as stored in the
// pack's `vision/mmproj` section (GGUF memory layout: a linear weight with
// meta shape [in, out] is stored row-major [out][in], which is what
// barbatos_bf16_gemm_f32 consumes, so all tower GEMMs reuse that kernel).
//
// Reference behavior is pinned to the estate llama.cpp fork's qwen3vl mtmd
// graph (tools/mtmd/models/qwen3vl.cpp), NOT to upstream HF:
//  - token order: spatial-merge permutation (2x2 blocks, (dx,dy) with dx
//    fastest inside a block) applied right after patch embedding;
//  - position embedding: learned 48x48 table, bilinear interpolation with
//    GGML_SCALE_FLAG_ALIGN_CORNERS (ggml upscale bilinear branch);
//  - attention: bidirectional, scale 1/sqrt(head_dim), vision M-RoPE
//    (ggml rope_vision: split-half pairing, first half of pairs rotated by
//    the row (y) position, second half by the column (x) position,
//    theta 10000 with per-axis full frequency range);
//  - MLP/merger activation: ggml_gelu == tanh-approximation GELU.

#include "barbatos_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    __nv_bfloat16 b;
    *reinterpret_cast<uint16_t*>(&b) = v;
    return __bfloat162float(b);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Block-wide sum: blockDim.x must be a multiple of 32 and <= 1024.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float warp_partials[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_partials[warp] = v;
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float p = (lane < n_warps) ? warp_partials[lane] : 0.0f;
        p = warp_sum(p);
        if (lane == 0) warp_partials[0] = p;
    }
    __syncthreads();
    return warp_partials[0];
}

// out[row] = (x[row] - mean) * rsqrt(var + eps) * w + b   (biased variance)
// Grid: (rows), Block: 256. w/b may be nullptr (then 1 / 0).
__global__ void __launch_bounds__(256) vit_layernorm_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ b_bf16,
    float* __restrict__ out,
    int32_t dim,
    float eps
) {
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* orow = out + (size_t)row * dim;

    float local = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) local += xr[c];
    const float mean = block_sum(local) / (float)dim;

    float local_var = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float d = xr[c] - mean;
        local_var += d * d;
    }
    const float var = block_sum(local_var) / (float)dim;
    const float rstd = rsqrtf(var + eps);

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float wgt = w_bf16 ? bf16_to_f32(w_bf16[c]) : 1.0f;
        const float bias = b_bf16 ? bf16_to_f32(b_bf16[c]) : 0.0f;
        orow[c] = (xr[c] - mean) * rstd * wgt + bias;
    }
}

__global__ void vit_add_bias_kernel(
    float* __restrict__ x,
    const uint16_t* __restrict__ bias_bf16,
    int32_t dim,
    int64_t total
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] += bf16_to_f32(bias_bf16[i % dim]);
}

__global__ void vit_gelu_tanh_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    // ggml_gelu (ggml-cpu vec.h / ggml-cuda unary.cuh): tanh approximation.
    out[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
}

// dst[p] = src[perm[p]] row-wise.
__global__ void vit_permute_rows_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ perm,
    int32_t dim
) {
    const int row = blockIdx.x;
    const float* srow = src + (size_t)perm[row] * dim;
    float* drow = dst + (size_t)row * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) drow[c] = srow[c];
}

// x[row] += bilinear_sample(pos_table, gx[row], gy[row]) with the ggml
// upscale bilinear + ALIGN_CORNERS coordinate mapping:
//   src_coord = dst_coord * (side - 1) / (grid - 1)   (grid > 1)
// pos_table is [pos_side * pos_side, dim] BF16, row-major over (y, x).
__global__ void __launch_bounds__(256) vit_pos_embed_add_kernel(
    float* __restrict__ x,
    const uint16_t* __restrict__ pos_bf16,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    int32_t dim,
    int32_t pos_side,
    int32_t grid_w,
    int32_t grid_h
) {
    const int row = blockIdx.x;
    const float sx = grid_w > 1 ? (float)pos_x[row] * (float)(pos_side - 1) / (float)(grid_w - 1) : 0.0f;
    const float sy = grid_h > 1 ? (float)pos_y[row] * (float)(pos_side - 1) / (float)(grid_h - 1) : 0.0f;

    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = max(0, min(x0, pos_side - 1));
    x1 = max(0, min(x1, pos_side - 1));
    y0 = max(0, min(y0, pos_side - 1));
    y1 = max(0, min(y1, pos_side - 1));
    float dx = sx - (float)((int)floorf(sx));
    float dy = sy - (float)((int)floorf(sy));
    dx = fmaxf(0.0f, fminf(dx, 1.0f));
    dy = fmaxf(0.0f, fminf(dy, 1.0f));

    const uint16_t* pa = pos_bf16 + (size_t)(y0 * pos_side + x0) * dim;
    const uint16_t* pb = pos_bf16 + (size_t)(y0 * pos_side + x1) * dim;
    const uint16_t* pc = pos_bf16 + (size_t)(y1 * pos_side + x0) * dim;
    const uint16_t* pd = pos_bf16 + (size_t)(y1 * pos_side + x1) * dim;
    const float wa = (1.0f - dx) * (1.0f - dy);
    const float wb = dx * (1.0f - dy);
    const float wc = (1.0f - dx) * dy;
    const float wd = dx * dy;

    float* xrow = x + (size_t)row * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = wa * bf16_to_f32(pa[c]) + wb * bf16_to_f32(pb[c])
                      + wc * bf16_to_f32(pc[c]) + wd * bf16_to_f32(pd[c]);
        xrow[c] += v;
    }
}

// Vision M-RoPE (ggml rope_vision), in place on one slice (Q or K) of the
// fused QKV buffer. Layout per row: [slice_offset + head * head_dim + d].
// Pair j in [0, head_dim/2) rotates components (j, j + head_dim/2):
//   j < head_dim/4:        angle = pos_y * theta^(-j / (head_dim/4))
//   j >= head_dim/4:       angle = pos_x * theta^(-(j - head_dim/4) / (head_dim/4))
// Grid: (rows * n_heads), Block: 64 (one thread per pair, head_dim/2 <= 64).
__global__ void __launch_bounds__(64) vit_rope_kernel(
    float* __restrict__ qk,
    int32_t slice_offset,
    int32_t row_stride,
    int32_t n_heads,
    int32_t head_dim,
    const int32_t* __restrict__ pos_x,
    const int32_t* __restrict__ pos_y,
    float theta_base
) {
    const int row = blockIdx.x / n_heads;
    const int head = blockIdx.x % n_heads;
    const int j = threadIdx.x;
    const int half = head_dim / 2;
    if (j >= half) return;
    const int sect = head_dim / 4;
    float pos;
    int p;
    if (j < sect) {
        pos = (float)pos_y[row];
        p = j;
    } else {
        pos = (float)pos_x[row];
        p = j - sect;
    }
    const float angle = pos * powf(theta_base, -(float)p / (float)sect);
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    float* v = qk + (size_t)row * row_stride + slice_offset + (size_t)head * head_dim;
    const float x0 = v[j];
    const float x1 = v[j + half];
    v[j] = x0 * cs - x1 * sn;
    v[j + half] = x0 * sn + x1 * cs;
}

// Full bidirectional scaled-dot-product attention over the fused QKV buffer.
// qkv row layout: [Q (hidden) | K (hidden) | V (hidden)], hidden = n_heads * head_dim.
// One block per (row, head); online softmax; head_dim <= 128.
__global__ void __launch_bounds__(128) vit_sdpa_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int32_t rows,
    int32_t hidden,
    int32_t n_heads,
    int32_t head_dim,
    float scale
) {
    const int row = blockIdx.x / n_heads;
    const int head = blockIdx.x % n_heads;
    const int tid = threadIdx.x;

    const float* q = qkv + (size_t)row * (3 * hidden) + (size_t)head * head_dim;

    __shared__ float sdata[128];
    __shared__ float s_score;
    __shared__ float s_alpha;
    __shared__ float s_p;

    float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    for (int s = 0; s < rows; ++s) {
        const float* k = qkv + (size_t)s * (3 * hidden) + hidden + (size_t)head * head_dim;
        float part = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) part += q[d] * k[d];
        // block reduce
        sdata[tid] = part;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) sdata[tid] += sdata[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            const float score = sdata[0] * scale;
            const float m_new = fmaxf(m, score);
            s_alpha = __expf(m - m_new);
            s_p = __expf(score - m_new);
            s_score = m_new;
        }
        __syncthreads();
        const float alpha = s_alpha;
        const float p = s_p;
        m = s_score;
        l = l * alpha + p;

        const float* v = qkv + (size_t)s * (3 * hidden) + 2 * hidden + (size_t)head * head_dim;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[d] = acc[d] * alpha + p * v[d];
        }
        __syncthreads();
    }

    float* orow = out + (size_t)row * hidden + (size_t)head * head_dim;
    const float inv_l = 1.0f / l;
    for (int d = tid; d < head_dim; d += blockDim.x) orow[d] = acc[d] * inv_l;
}

cudaStream_t to_stream(void* stream) {
    return reinterpret_cast<cudaStream_t>(stream);
}

} // namespace

extern "C" int32_t barbatos_vit_layernorm_f32(
    const float* x, const uint16_t* w_bf16, const uint16_t* b_bf16, float* out,
    int32_t rows, int32_t dim, float eps, void* stream
) {
    if (rows <= 0 || dim <= 0) return (int32_t)cudaErrorInvalidValue;
    vit_layernorm_kernel<<<(unsigned)rows, 256, 0, to_stream(stream)>>>(x, w_bf16, b_bf16, out, dim, eps);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_add_bias_bf16_f32(
    float* x_inout, const uint16_t* bias_bf16, int32_t rows, int32_t dim, void* stream
) {
    if (rows <= 0 || dim <= 0) return (int32_t)cudaErrorInvalidValue;
    const int64_t total = (int64_t)rows * dim;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    vit_add_bias_kernel<<<blocks, 256, 0, to_stream(stream)>>>(x_inout, bias_bf16, dim, total);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_gelu_tanh_f32(const float* x, float* out, int32_t n, void* stream) {
    if (n <= 0) return (int32_t)cudaErrorInvalidValue;
    const unsigned blocks = (unsigned)(((int64_t)n + 255) / 256);
    vit_gelu_tanh_kernel<<<blocks, 256, 0, to_stream(stream)>>>(x, out, (int64_t)n);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_permute_rows_f32(
    const float* src, float* dst, const int32_t* perm, int32_t rows, int32_t dim, void* stream
) {
    if (rows <= 0 || dim <= 0) return (int32_t)cudaErrorInvalidValue;
    vit_permute_rows_kernel<<<(unsigned)rows, 256, 0, to_stream(stream)>>>(src, dst, perm, dim);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_pos_embed_add_bf16(
    float* x_inout, const uint16_t* pos_bf16, const int32_t* pos_x, const int32_t* pos_y,
    int32_t rows, int32_t dim, int32_t pos_side, int32_t grid_w, int32_t grid_h, void* stream
) {
    if (rows <= 0 || dim <= 0 || pos_side <= 0 || grid_w <= 0 || grid_h <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    vit_pos_embed_add_kernel<<<(unsigned)rows, 256, 0, to_stream(stream)>>>(
        x_inout, pos_bf16, pos_x, pos_y, dim, pos_side, grid_w, grid_h);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_rope_f32(
    float* qk, int32_t slice_offset, int32_t row_stride, int32_t rows, int32_t n_heads,
    int32_t head_dim, const int32_t* pos_x, const int32_t* pos_y, float theta_base, void* stream
) {
    if (rows <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim % 4) != 0 || head_dim / 2 > 64) {
        return (int32_t)cudaErrorInvalidValue;
    }
    vit_rope_kernel<<<(unsigned)(rows * n_heads), 64, 0, to_stream(stream)>>>(
        qk, slice_offset, row_stride, n_heads, head_dim, pos_x, pos_y, theta_base);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t barbatos_vit_sdpa_f32(
    const float* qkv, float* out, int32_t rows, int32_t hidden, int32_t n_heads, float scale, void* stream
) {
    if (rows <= 0 || hidden <= 0 || n_heads <= 0 || (hidden % n_heads) != 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t head_dim = hidden / n_heads;
    if (head_dim > 128) return (int32_t)cudaErrorInvalidValue;
    vit_sdpa_kernel<<<(unsigned)(rows * n_heads), 128, 0, to_stream(stream)>>>(
        qkv, out, rows, hidden, n_heads, head_dim, scale);
    return (int32_t)cudaGetLastError();
}
