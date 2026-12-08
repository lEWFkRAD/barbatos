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
#include <cstring>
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

__device__ __forceinline__ uint32_t vit_pack_bf162(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ uint16_t vit_f32_to_bf16_bits(float a) {
    const __nv_bfloat16 v = __float2bfloat16_rn(a);
    uint16_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

// FlashAttention-2 BF16 Tensor Core bidirectional SDPA over fused QKV [rows, 3*hidden].
// 4 warps (128 threads) compute BR=64 query rows per CTA against BC key/value rows per tile,
// using mma.sync.m16n8k16 (BF16 inputs, FP32 accumulation) and register-direct P @ V with
// warp-local FP32 online softmax (zero __syncthreads() during softmax).
template <int D_PAD, int BC>
__global__ void __launch_bounds__(128) vit_sdpa_fa2_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int32_t rows,
    int32_t hidden,
    int32_t head_dim,
    float scale
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BR = 64;
    constexpr int D_U32 = D_PAD / 2;
    constexpr int QK_STRIDE = D_U32 + 2;
    constexpr int V_STRIDE = BC + 4;
    constexpr int N_NT = BC / 8;
    constexpr int N_KT = BC / 16;
    constexpr int N_DT = D_PAD / 8;

    __shared__ uint32_t s_q[BR][QK_STRIDE];
    __shared__ uint32_t s_k[BC][QK_STRIDE];
    __shared__ uint16_t s_v[D_PAD][V_STRIDE];

    const int q_base = (int)blockIdx.x * BR;
    const int head = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int qw = warp * 16;

    const size_t stride3 = (size_t)3 * (size_t)hidden;
    const size_t h_off = (size_t)head * (size_t)head_dim;

    // Cooperative load Q tile [BR, head_dim] -> BF162 in s_q.
    for (int idx = tid; idx < BR * D_U32; idx += 128) {
        const int r = idx / D_U32;
        const int c = idx % D_U32;
        const int d0 = c * 2;
        const int gr = q_base + r;
        if (gr < rows && d0 < head_dim) {
            const float* qp = qkv + (size_t)gr * stride3 + h_off + d0;
            const float v0 = qp[0];
            const float v1 = (d0 + 1 < head_dim) ? qp[1] : 0.0f;
            s_q[r][c] = vit_pack_bf162(v0, v1);
        } else {
            s_q[r][c] = 0u;
        }
    }
    __syncthreads();

    float o_acc[N_DT][4];
#pragma unroll
    for (int dt = 0; dt < N_DT; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (int k_start = 0; k_start < rows; k_start += BC) {
        // Cooperative load K tile [BC, head_dim] -> BF162 in s_k.
        for (int idx = tid; idx < BC * D_U32; idx += 128) {
            const int r = idx / D_U32;
            const int c = idx % D_U32;
            const int d0 = c * 2;
            const int gk = k_start + r;
            if (gk < rows && d0 < head_dim) {
                const float* kp = qkv + (size_t)gk * stride3 + (size_t)hidden + h_off + d0;
                const float v0 = kp[0];
                const float v1 = (d0 + 1 < head_dim) ? kp[1] : 0.0f;
                s_k[r][c] = vit_pack_bf162(v0, v1);
            } else {
                s_k[r][c] = 0u;
            }
        }
        // Cooperative load V tile [BC, head_dim] -> transposed BF16 in s_v[d][r].
        for (int idx = tid; idx < BC * D_PAD; idx += 128) {
            const int r = idx / D_PAD;
            const int d = idx % D_PAD;
            const int gk = k_start + r;
            if (gk < rows && d < head_dim) {
                const float val = qkv[(size_t)gk * stride3 + (size_t)(2 * hidden) + h_off + d];
                s_v[d][r] = vit_f32_to_bf16_bits(val);
            } else {
                s_v[d][r] = 0u;
            }
        }
        __syncthreads();

        // Phase A: S = Q_warp @ K^T [16, BC] in FP32.
        float s_acc[N_NT][4];
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int dk = 0; dk < D_U32; dk += 8) {
            const uint32_t a0 = s_q[qw + grp    ][dk + t4    ];
            const uint32_t a1 = s_q[qw + grp + 8][dk + t4    ];
            const uint32_t a2 = s_q[qw + grp    ][dk + t4 + 4];
            const uint32_t a3 = s_q[qw + grp + 8][dk + t4 + 4];
#pragma unroll
            for (int nt = 0; nt < N_NT; ++nt) {
                const uint32_t b0 = s_k[nt * 8 + grp][dk + t4    ];
                const uint32_t b1 = s_k[nt * 8 + grp][dk + t4 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s_acc[nt][0]), "+f"(s_acc[nt][1]), "+f"(s_acc[nt][2]), "+f"(s_acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        // Phase B: Warp-local online softmax across the 4 lanes sharing `grp`.
        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            const int c0 = k_start + nt * 8 + 2 * t4;
            const int c1 = c0 + 1;
            const float v0 = (c0 < rows) ? (s_acc[nt][0] * scale) : -INFINITY;
            const float v1 = (c1 < rows) ? (s_acc[nt][1] * scale) : -INFINITY;
            const float v2 = (c0 < rows) ? (s_acc[nt][2] * scale) : -INFINITY;
            const float v3 = (c1 < rows) ? (s_acc[nt][3] * scale) : -INFINITY;
            s_acc[nt][0] = v0;
            s_acc[nt][1] = v1;
            s_acc[nt][2] = v2;
            s_acc[nt][3] = v3;
            m_tile0 = fmaxf(m_tile0, fmaxf(v0, v1));
            m_tile1 = fmaxf(m_tile1, fmaxf(v2, v3));
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

        const float m_new0 = fmaxf(m0, m_tile0);
        const float m_new1 = fmaxf(m1, m_tile1);
        const float alpha0 = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m_new0);
        const float alpha1 = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m_new1);
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = m_new0;
        m1 = m_new1;
#pragma unroll
        for (int dt = 0; dt < N_DT; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < N_NT; ++nt) {
            const float p0 = __expf(s_acc[nt][0] - m0);
            const float p1 = __expf(s_acc[nt][1] - m0);
            const float p2 = __expf(s_acc[nt][2] - m1);
            const float p3 = __expf(s_acc[nt][3] - m1);
            s_acc[nt][0] = p0;
            s_acc[nt][1] = p1;
            s_acc[nt][2] = p2;
            s_acc[nt][3] = p3;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0;
        l1 += sum1;

        // Phase C: Register-direct O += P @ V [16, D_PAD] via BF16 MMA.
#pragma unroll
        for (int kt = 0; kt < N_KT; ++kt) {
            const uint32_t a0 = vit_pack_bf162(s_acc[2 * kt    ][0], s_acc[2 * kt    ][1]);
            const uint32_t a1 = vit_pack_bf162(s_acc[2 * kt    ][2], s_acc[2 * kt    ][3]);
            const uint32_t a2 = vit_pack_bf162(s_acc[2 * kt + 1][0], s_acc[2 * kt + 1][1]);
            const uint32_t a3 = vit_pack_bf162(s_acc[2 * kt + 1][2], s_acc[2 * kt + 1][3]);
            const int k_off = kt * 16 + 2 * t4;
#pragma unroll
            for (int dt = 0; dt < N_DT; ++dt) {
                const int d_row = dt * 8 + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_v[d_row][k_off    ]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_v[d_row][k_off + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[dt][0]), "+f"(o_acc[dt][1]), "+f"(o_acc[dt][2]), "+f"(o_acc[dt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize and write O[r, head, d].
    const int r_lo = q_base + qw + grp;
    const int r_hi = r_lo + 8;
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    if (r_lo < rows) {
        float* orow = out + (size_t)r_lo * (size_t)hidden + h_off;
#pragma unroll
        for (int dt = 0; dt < N_DT; ++dt) {
            const int d0 = dt * 8 + 2 * t4;
            if (d0 < head_dim) orow[d0] = o_acc[dt][0] * inv_l0;
            if (d0 + 1 < head_dim) orow[d0 + 1] = o_acc[dt][1] * inv_l0;
        }
    }
    if (r_hi < rows) {
        float* orow = out + (size_t)r_hi * (size_t)hidden + h_off;
#pragma unroll
        for (int dt = 0; dt < N_DT; ++dt) {
            const int d0 = dt * 8 + 2 * t4;
            if (d0 < head_dim) orow[d0] = o_acc[dt][2] * inv_l1;
            if (d0 + 1 < head_dim) orow[d0 + 1] = o_acc[dt][3] * inv_l1;
        }
    }
#endif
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
    const dim3 grid((unsigned)((rows + 63) / 64), (unsigned)n_heads);
    if (head_dim <= 80) {
        vit_sdpa_fa2_kernel<80, 64><<<grid, 128, 0, to_stream(stream)>>>(
            qkv, out, rows, hidden, head_dim, scale);
    } else {
        vit_sdpa_fa2_kernel<128, 32><<<grid, 128, 0, to_stream(stream)>>>(
            qkv, out, rows, hidden, head_dim, scale);
    }
    return (int32_t)cudaGetLastError();
}
