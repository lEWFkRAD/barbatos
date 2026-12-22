// Qwen3-Embedding encode-only kernels (MOD-1075).
//
// Small, single-purpose kernels that complement the existing dense GEMM /
// RMSNorm / embedding FFI: QK-norm + RoPE, head split/merge, a 2D transpose
// (for the attention PV product), causal softmax, and SwiGLU. Correctness
// first; the projection GEMMs do the heavy lifting.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "barbatos_qwen3_embed.h"

namespace {

// One block per (row, head): RMSNorm over head_dim with per-dim weight, then
// rotate-half RoPE at position = row.
__global__ void qk_norm_rope_kernel(
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    int rows,
    int heads,
    int head_dim,
    float eps,
    double theta) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= rows || head >= heads) return;
    float* v = x + ((size_t)row * heads + head) * head_dim;

    __shared__ float sdata[128];
    float local = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        local += v[i] * v[i];
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sdata[0] / (float)head_dim + eps);
    const int half = head_dim / 2;
    const double pos = (double)row;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float a = v[i] * inv * norm_w[i];
        const float b = v[i + half] * inv * norm_w[i + half];
        const double freq = pow(theta, -2.0 * (double)i / (double)head_dim);
        const double ang = pos * freq;
        const float c = (float)cos(ang);
        const float s = (float)sin(ang);
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

__global__ void split_heads_kernel(
    const float* __restrict__ x, float* __restrict__ out,
    int rows, int heads, int head_dim) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * heads * head_dim;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int h = (idx / head_dim) % heads;
    const int r = idx / (head_dim * heads);
    out[((size_t)h * rows + r) * head_dim + d] = x[idx];
}

__global__ void merge_heads_kernel(
    const float* __restrict__ x, float* __restrict__ out,
    int rows, int heads, int head_dim) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * heads * head_dim;
    if (idx >= total) return;
    const int d = idx % head_dim;
    const int r = (idx / head_dim) % rows;
    const int h = idx / (head_dim * rows);
    out[((size_t)r * heads + h) * head_dim + d] = x[idx];
}

__global__ void transpose_kernel(
    const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    const int c = idx % cols;
    const int r = idx / cols;
    out[(size_t)c * rows + r] = x[idx];
}

// One block per (head, query row). Block size 128 assumed by the reduction.
__global__ void causal_softmax_kernel(
    float* __restrict__ scores, int rows, float scale) {
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    float* v = scores + ((size_t)head * rows + row) * rows;
    const int n = row + 1;  // causal: cols 0..=row

    __shared__ float sdata[128];
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        local_max = fmaxf(local_max, v[i] * scale);
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        __syncthreads();
    }
    const float mx = sdata[0];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(v[i] * scale - mx);
        v[i] = e;
        local_sum += e;
    }
    sdata[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.0f / sdata[0];
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        v[i] = (i < n) ? v[i] * inv : 0.0f;
    }
}

__global__ void swiglu_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n) return;
    const float g = gate[idx];
    const float silu = g / (1.0f + expf(-g));
    out[idx] = silu * up[idx];
}

}  // namespace

extern "C" {

int32_t barbatos_qwen3_qk_norm_rope_f32(
    float* x, const float* norm_w, int32_t rows, int32_t heads, int32_t head_dim,
    float eps, double theta, void* stream) {
    if (rows <= 0 || heads <= 0) return 0;
    dim3 grid(rows, heads);
    qk_norm_rope_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        x, norm_w, rows, heads, head_dim, eps, theta);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen3_split_heads_f32(
    const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream) {
    const size_t total = (size_t)rows * heads * head_dim;
    if (total == 0) return 0;
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    split_heads_kernel<<<(unsigned)blocks, threads, 0, (cudaStream_t)stream>>>(
        x, out, rows, heads, head_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen3_merge_heads_f32(
    const float* x, float* out, int32_t rows, int32_t heads, int32_t head_dim, void* stream) {
    const size_t total = (size_t)rows * heads * head_dim;
    if (total == 0) return 0;
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    merge_heads_kernel<<<(unsigned)blocks, threads, 0, (cudaStream_t)stream>>>(
        x, out, rows, heads, head_dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen3_transpose_f32(
    const float* x, float* out, int32_t rows, int32_t cols, void* stream) {
    const size_t total = (size_t)rows * cols;
    if (total == 0) return 0;
    const int threads = 256;
    const size_t blocks = (total + threads - 1) / threads;
    transpose_kernel<<<(unsigned)blocks, threads, 0, (cudaStream_t)stream>>>(x, out, rows, cols);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen3_causal_softmax_f32(
    float* scores, int32_t heads, int32_t rows, float scale, void* stream) {
    if (rows <= 0 || heads <= 0) return 0;
    dim3 grid(rows, heads);
    causal_softmax_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(scores, rows, scale);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qwen3_swiglu_f32(
    const float* gate, const float* up, float* out, int32_t n, void* stream) {
    if (n <= 0) return 0;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(gate, up, out, n);
    return (int32_t)cudaGetLastError();
}

}  // extern "C"
