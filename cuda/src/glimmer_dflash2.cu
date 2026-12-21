// Muse Glimmer 1.5 30B NVFP4 paired DFlash-2 drafter (Meta checkpoint).
//
// Exact math follows Meta's DFlash2DraftModel reference:
//   * 5-layer block-16 non-causal block-diffusion drafter (anchor row 0 + 15
//     mask rows), 32 Q / 8 KV heads x 128 dims, SWA-2048 over committed context
//     + all 16 in-block keys, NeoX RoPE theta=500000, per-head RMSNorm.
//   * 2-tap group-16 dynamic causal convolutions on both attention and MLP
//     inputs (pre/post sides), with the dynamic kernel projected from the
//     normalized layer input (attention) / post-attention normed hidden (MLP).
//   * Shared target LM head / token embedding + rank-256 top-16 bilinear
//     candidate selector (predecessor_codebook * hidden_projection, dotted with
//     successor_codebook).
//   * All NVFP4 projections run on native Blackwell cublasLt NVFP4 Tensor Cores
//     (`barbatos_glimmer_lt_*`) when `GdfDescriptor.lt` is enabled: fc, all 5
//     layers (q/k/v/o/gate/up/down) and the shared 202048x6656 LM head. The
//     activation quantizer is shared across q/k/v and gate/up per sublayer.
//     Rows >= 4 always use cublasLt (the block-16 forward always has rows =
//     16*B >= 16). `BARBATOS_GLIMMER_DF2_CUBLASLT=0` (or missing lt_ctx)
//     falls back to the exact barbatos_qwen4_nvfp4_dense_gemm_f32 path.

#include "barbatos_glimmer_dflash2.h"
#include "barbatos_glimmer_cublaslt.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

extern "C" int barbatos_qwen4_nvfp4_dense_gemm_f32(const void *, float,
                                                   const float *, float *, int,
                                                   int, int, void *, void *);

namespace {

constexpr int H = 6656;
constexpr int I = 19968;
constexpr int Q = 4096;
constexpr int D = 1024;
constexpr int V = 202048;
constexpr int G = 416; // H / 16
constexpr int kLayers = 5;
constexpr int kBlock = 16;
constexpr int kMaskId = 201818;
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr int kWindow = 2048;
constexpr int kRingCap = 4096;
constexpr int kKVHeads = 8;
constexpr float kRmsEps = 1e-5f;
constexpr float kRopeTheta = 500000.0f;
constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(unsigned short w) {
  return __uint_as_float((unsigned)w << 16);
}

// Exact positive UE4M3 (NVFP4 subblock scale) decode; code 0x7F is never
// emitted by the packer.
__device__ __forceinline__ float ue4m3_to_f32(unsigned char code) {
  const unsigned e = ((unsigned)code >> 3) & 15u;
  const unsigned m = (unsigned)code & 7u;
  if (e == 0u)
    return (float)m * 0.001953125f;
  const unsigned bits = ((e + 120u) << 23) | (m << 20);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float nvfp4_weight_row(const uint8_t *row,
                                                  long long col,
                                                  float gscale) {
  const uint8_t *p = row + (col >> 6) * 36ll;
  const int s = (int)((col >> 4) & 3ll);
  const int e = (int)(col & 15ll);
  const int byte = (int)p[4 + s * 8 + (e & 7)];
  const int nib = (byte >> (e >= 8 ? 4 : 0)) & 15;
  constexpr float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = mag[nib & 7] * ue4m3_to_f32(p[s]) * gscale;
  return (nib & 8) ? -v : v;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

// ---------------------------------------------------------------------------
// Work layout (all F32, row-major). Must stay 256-byte aligned at scratch.
// ---------------------------------------------------------------------------

constexpr int kUsedFloatsPerRow = 3 * H + 4 * G + 2 * Q + 2 * D + 2 * I + V;
constexpr int kScratchFloatsPerRow = 24448;
constexpr int kStride = kUsedFloatsPerRow + kScratchFloatsPerRow;
static_assert(kUsedFloatsPerRow == 273856, "Work used size");
static_assert(kScratchFloatsPerRow * 4 >= 18720, "Work scratch reserve");
static_assert((kStride * 4) % 256 == 0, "Work row stride alignment");
static_assert(((kUsedFloatsPerRow * 4) % 256) == 0,
              "Work scratch offset alignment");

struct Work {
  float *x, *z, *a, *dyn, *q, *k, *v, *att, *gate, *up, *logits, *scratch;
  __host__ __device__ Work(float *p, int n)
      : x(p), z(x + (size_t)n * H), a(z + (size_t)n * H),
        dyn(a + (size_t)n * H), q(dyn + (size_t)n * 4 * G),
        k(q + (size_t)n * Q), v(k + (size_t)n * D), att(v + (size_t)n * D),
        gate(att + (size_t)n * Q), up(gate + (size_t)n * I),
        logits(up + (size_t)n * I), scratch(logits + (size_t)n * V) {}
};

// ---------------------------------------------------------------------------
// Embedding, norms, linear BF16, conv, silu
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) embed_kernel(GdfMatrix w,
                                                    const int *anchors,
                                                    float *x) {
  const int r = blockIdx.x;
  const int lane_t = r % kBlock;
  const int b = r / kBlock;
  const int id = lane_t == 0 ? anchors[b] : kMaskId;
  const uint8_t *row = w.data + (size_t)id * (size_t)(H / 64) * 36u;
  float *dst = x + (size_t)r * H;
  for (int i = threadIdx.x; i < H; i += 256)
    dst[i] = nvfp4_weight_row(row, i, w.scale);
}

// RMSNorm. When k > 0, row r maps to block row (r/k)*16 + (r%k) + 1, skipping
// the anchor row 0 and compacting draft rows of each lane.
__global__ void __launch_bounds__(256) norm_kernel(const float *x,
                                                   const float *w, float *y,
                                                   int k) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int row = k ? (r / k) * kBlock + (r % k) + 1 : r;
  const float *xr = x + (size_t)row * H;
  float *yr = y + (size_t)r * H;
  __shared__ float red[256];
  float v = 0.f;
  for (int i = t; i < H; i += 256) {
    const float a = xr[i];
    v = fmaf(a, a, v);
  }
  red[t] = v;
  __syncthreads();
  for (int i = 128; i; i /= 2) {
    if (t < i)
      red[t] += red[t + i];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] * (1.f / (float)H) + kRmsEps);
  for (int i = t; i < H; i += 256)
    yr[i] = xr[i] * inv * w[i];
}

// BF16 [m, n] x F32 [rows, n]^T -> F32 [rows, m]. One warp per output row.
__global__ void __launch_bounds__(256) bf16_linear_kernel(
    const uint16_t *__restrict__ w, const float *__restrict__ x,
    float *__restrict__ y, int rows, int m, int n) {
  const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  const int r = blockIdx.y;
  if (j >= m || r >= rows)
    return;
  const uint16_t *wr = w + (size_t)j * n;
  const float *xr = x + (size_t)r * n;
  float acc = 0.f;
  for (int i = l; i < n; i += 32)
    acc = fmaf(bf16_to_f32(__ldg(wr + i)), xr[i], acc);
  acc = warp_sum(acc);
  if (l == 0)
    y[(size_t)r * m + j] = acc;
}

// Scalar NVFP4 fallback (fast == 0); one warp per output row.
__global__ void __launch_bounds__(256) nvfp4_linear_kernel(
    GdfMatrix w, const float *__restrict__ x, float *__restrict__ y, int rows,
    int m, int n) {
  const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  const int r = blockIdx.y;
  if (j >= m || r >= rows)
    return;
  const uint8_t *wr = w.data + (size_t)j * (size_t)(n / 64) * 36u;
  const float *xr = x + (size_t)r * n;
  float acc = 0.f;
  for (int i = l; i < n; i += 32)
    acc = fmaf(nvfp4_weight_row(wr, i, w.scale), xr[i], acc);
  acc = warp_sum(acc);
  if (l == 0)
    y[(size_t)r * m + j] = acc;
}

// 2-tap group-16 dynamic causal convolution.
//   post=0: pre-conv on normalized input, y = conv
//   post=1: post-conv on sublayer output, y += conv
template <bool Z_BF16>
__global__ void __launch_bounds__(256) conv_kernel(
    const void *__restrict__ z_ptr, const float *__restrict__ dyn,
    const float *__restrict__ base, float *__restrict__ y, int post,
    int rows) {
  const int r = blockIdx.x;
  if (r >= rows)
    return;
  const float *dr = dyn + (size_t)r * 4 * G;
  const float *br = base + post * 2 * H;
  float *yr = y + (size_t)r * H;
  const int dyn_off = post * 2 * G;
  const bool has_prev = (r % kBlock) != 0;
  if constexpr (Z_BF16) {
    const uint16_t *zr =
        reinterpret_cast<const uint16_t *>(z_ptr) + (size_t)r * H;
    const uint16_t *zp = has_prev ? (zr - H) : zr;
    for (int i = threadIdx.x; i < H; i += 256) {
      const int g = i >> 4;
      float acc = (br[i] + dr[dyn_off + g]) * bf16_to_f32(zr[i]);
      if (has_prev)
        acc = fmaf(br[H + i] + dr[dyn_off + G + g], bf16_to_f32(zp[i]), acc);
      if (post)
        yr[i] += acc;
      else
        yr[i] = acc;
    }
  } else {
    const float *zr = reinterpret_cast<const float *>(z_ptr) + (size_t)r * H;
    const float *zp = has_prev ? (zr - H) : zr;
    for (int i = threadIdx.x; i < H; i += 256) {
      const int g = i >> 4;
      float acc = (br[i] + dr[dyn_off + g]) * zr[i];
      if (has_prev)
        acc = fmaf(br[H + i] + dr[dyn_off + G + g], zp[i], acc);
      if (post)
        yr[i] += acc;
      else
        yr[i] = acc;
    }
  }
}

__global__ void __launch_bounds__(256) silu_mul_kernel(float *__restrict__ g,
                                                       const float *__restrict__ u) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  g[i] = (g[i] / (1.f + __expf(-g[i]))) * u[i];
}

__global__ void __launch_bounds__(256) silu_mul_bf16_to_f32_kernel(
    const uint16_t *__restrict__ g_bf16, const uint16_t *__restrict__ u_bf16,
    float *__restrict__ out_f32, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float gv = bf16_to_f32(g_bf16[i]);
    const float uv = bf16_to_f32(u_bf16[i]);
    out_f32[i] = (gv / (1.f + __expf(-gv))) * uv;
  }
}

// Per-head RMSNorm + NeoX RoPE for Q/K in the block forward.
__global__ void __launch_bounds__(64) qk_norm_rope_kernel(
    float *__restrict__ x, const float *__restrict__ norm_w,
    const int *__restrict__ positions, int heads) {
  const int row = blockIdx.y;
  const int h = blockIdx.x;
  const int t = threadIdx.x; // 0..63
  const int b = row / kBlock;
  const int tr = row % kBlock;
  const int pos = positions[b] + tr;
  float *v = x + ((size_t)row * heads + h) * 128;
  float u = v[t];
  float w = v[t + 64];
  __shared__ float red[64];
  red[t] = u * u + w * w;
  __syncthreads();
  for (int i = 32; i; i /= 2) {
    if (t < i)
      red[t] += red[t + i];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] * (1.f / 128.f) + kRmsEps);
  u *= inv * norm_w[t];
  w *= inv * norm_w[t + 64];
  const float freq = powf(kRopeTheta, -(float)t / 64.f);
  float sn, cs;
  sincosf((float)pos * freq, &sn, &cs);
  v[t] = u * cs - w * sn;
  v[t + 64] = w * cs + u * sn;
}

// ---------------------------------------------------------------------------
// Context commit: per-layer KV projection output -> norm + rope + ring write
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
  return __bfloat16_as_ushort(__float2bfloat16(x));
}

__global__ void __launch_bounds__(64) commit_kv_kernel(
    const float *__restrict__ k, const float *__restrict__ v,
    const float *__restrict__ k_norm, const int *__restrict__ pairs,
    int slot_base, int pos_base, uint16_t *__restrict__ keys,
    uint16_t *__restrict__ values, int cap) {
  const int r = blockIdx.y;
  const int h = blockIdx.x; // 0..7
  const int t = threadIdx.x;
  const int slot = pairs ? pairs[2 * r] : slot_base;
  const int pos = pairs ? pairs[2 * r + 1] : pos_base + r;
  const size_t kv = ((size_t)r * kKVHeads + h) * 128;
  const float u0 = k[kv + t];
  const float u1 = k[kv + t + 64];
  __shared__ float red[64];
  red[t] = u0 * u0 + u1 * u1;
  __syncthreads();
  for (int i = 32; i; i /= 2) {
    if (t < i)
      red[t] += red[t + i];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] * (1.f / 128.f) + kRmsEps);
  const float a = u0 * inv * k_norm[t];
  const float c = u1 * inv * k_norm[t + 64];
  const float freq = powf(kRopeTheta, -(float)t / 64.f);
  float sn, cs;
  sincosf((float)pos * freq, &sn, &cs);
  const int cell = pos & (cap - 1);
  const size_t off = (((size_t)slot * cap + cell) * kKVHeads + h) * 128;
  keys[off + t] = f32_to_bf16(a * cs - c * sn);
  keys[off + t + 64] = f32_to_bf16(c * cs + a * sn);
  values[off + t] = f32_to_bf16(v[kv + t]);
  values[off + t + 64] = f32_to_bf16(v[kv + t + 64]);
}

// ---------------------------------------------------------------------------
// Split-K All-16-Rows BF16 Block Attention: shared-KV, GQA-4, SWA-2048.
// Every CTA handles ALL 16 block rows (16 warps = 512 threads, 1 warp/row,
// 4 GQA query heads/warp) over 1/kAttnSplits of the 2048-token BF16 context
// ring, so every context token is read ONCE across the whole GPU (16x less
// GDDR7 traffic than R=2 FP32!) while filling all 188 SMs (256 CTAs at B=4).
// ---------------------------------------------------------------------------

constexpr int kAttnSplits = 8;

__global__ void __launch_bounds__(512) attn_splitk_bf16_kernel(
    const float *__restrict__ q, const float *__restrict__ k_block,
    const float *__restrict__ v_block, const uint16_t *__restrict__ keys,
    const uint16_t *__restrict__ values, const int *__restrict__ positions,
    const int *__restrict__ slot_ids, float *__restrict__ p_acc,
    float *__restrict__ p_m, float *__restrict__ p_l, int cap) {
  __shared__ uint16_t s_k[16][128];
  __shared__ uint16_t s_v[16][128];

  const int kv_head = blockIdx.x; // 0..7
  const int split = blockIdx.y;   // 0..7
  const int b = blockIdx.z;       // 0..B-1
  const int tid = threadIdx.x;    // 0..511
  const int warp = tid >> 5;      // 0..15 == row_local (all 16 block rows!)
  const int lane = tid & 31;      // 0..31
  const int slot = slot_ids ? slot_ids[b] : b;
  const int p = positions[b];
  const int grow = b * kBlock + warp;
  const int lo_row = (p + warp - (kWindow - 1)) > 0 ? (p + warp - (kWindow - 1)) : 0;

  float qreg[4][4];
  float acc[4][4];
  float m[4];
  float l[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const int gh = kv_head * 4 + qi;
    const float *qp = q + ((size_t)grow * Q + gh * 128);
    qreg[qi][0] = qp[lane];
    qreg[qi][1] = qp[lane + 32];
    qreg[qi][2] = qp[lane + 64];
    qreg[qi][3] = qp[lane + 96];
    acc[qi][0] = acc[qi][1] = acc[qi][2] = acc[qi][3] = 0.f;
    m[qi] = -INFINITY;
    l[qi] = 0.f;
  }

  int lo_union = p - (kWindow - 1);
  if (lo_union < 0)
    lo_union = 0;
  const int k_end = p + kBlock;
  const int total_k = k_end - lo_union;
  const int per_split = (total_k + kAttnSplits - 1) / kAttnSplits;
  const int s_lo = lo_union + split * per_split;
  const int s_hi = (s_lo + per_split < k_end) ? (s_lo + per_split) : k_end;

  for (int kk = s_lo; kk < s_hi; kk += 16) {
    const int n_t = (s_hi - kk) < 16 ? (s_hi - kk) : 16;
    if (tid < n_t * 16) {
      const int u = tid >> 4;   // 0..15
      const int d8 = tid & 15;  // 0..15 (8 elements each -> 128)
      const int pos = kk + u;
      if (pos < p) {
        const int cell = pos & (cap - 1);
        const size_t off =
            (((size_t)slot * cap + cell) * kKVHeads + kv_head) * 128 +
            (size_t)(d8 << 3);
        reinterpret_cast<uint4 *>(s_k[u])[d8] =
            *reinterpret_cast<const uint4 *>(keys + off);
        reinterpret_cast<uint4 *>(s_v[u])[d8] =
            *reinterpret_cast<const uint4 *>(values + off);
      } else {
        const int br = pos - p;
        const size_t off =
            ((size_t)(b * kBlock + br) * D) + kv_head * 128 + (size_t)(d8 << 3);
        const float4 k0 = *reinterpret_cast<const float4 *>(k_block + off);
        const float4 k1 = *reinterpret_cast<const float4 *>(k_block + off + 4);
        const float4 v0 = *reinterpret_cast<const float4 *>(v_block + off);
        const float4 v1 = *reinterpret_cast<const float4 *>(v_block + off + 4);
        uint16_t *dk = s_k[u] + (d8 << 3);
        uint16_t *dv = s_v[u] + (d8 << 3);
        dk[0] = f32_to_bf16(k0.x); dk[1] = f32_to_bf16(k0.y);
        dk[2] = f32_to_bf16(k0.z); dk[3] = f32_to_bf16(k0.w);
        dk[4] = f32_to_bf16(k1.x); dk[5] = f32_to_bf16(k1.y);
        dk[6] = f32_to_bf16(k1.z); dk[7] = f32_to_bf16(k1.w);
        dv[0] = f32_to_bf16(v0.x); dv[1] = f32_to_bf16(v0.y);
        dv[2] = f32_to_bf16(v0.z); dv[3] = f32_to_bf16(v0.w);
        dv[4] = f32_to_bf16(v1.x); dv[5] = f32_to_bf16(v1.y);
        dv[6] = f32_to_bf16(v1.z); dv[7] = f32_to_bf16(v1.w);
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      if (u >= n_t)
        break;
      const int pos = kk + u;
      if (pos < lo_row)
        continue;
      const float k0 = bf16_to_f32(s_k[u][lane]);
      const float k1 = bf16_to_f32(s_k[u][lane + 32]);
      const float k2 = bf16_to_f32(s_k[u][lane + 64]);
      const float k3 = bf16_to_f32(s_k[u][lane + 96]);
      const float v0 = bf16_to_f32(s_v[u][lane]);
      const float v1 = bf16_to_f32(s_v[u][lane + 32]);
      const float v2 = bf16_to_f32(s_v[u][lane + 64]);
      const float v3 = bf16_to_f32(s_v[u][lane + 96]);
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) {
        float dot = 0.f;
        dot = fmaf(qreg[qi][0], k0, dot);
        dot = fmaf(qreg[qi][1], k1, dot);
        dot = fmaf(qreg[qi][2], k2, dot);
        dot = fmaf(qreg[qi][3], k3, dot);
        dot = warp_sum(dot) * kAttnScale;
        const float next = fmaxf(m[qi], dot);
        const float alpha = __expf(m[qi] - next);
        const float beta = __expf(dot - next);
        l[qi] = l[qi] * alpha + beta;
        acc[qi][0] = fmaf(acc[qi][0], alpha, beta * v0);
        acc[qi][1] = fmaf(acc[qi][1], alpha, beta * v1);
        acc[qi][2] = fmaf(acc[qi][2], alpha, beta * v2);
        acc[qi][3] = fmaf(acc[qi][3], alpha, beta * v3);
        m[qi] = next;
      }
    }
    __syncthreads();
  }

  // Write partial (acc, m, l) for this split:
  // index = ((((b * kKVHeads + kv_head) * kBlock + warp) * 4 + qi) * kAttnSplits + split)
  const size_t base_q = (((size_t)b * kKVHeads + kv_head) * kBlock + warp) * 4u;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    const size_t slot_idx = (base_q + qi) * kAttnSplits + split;
    float *ap = p_acc + slot_idx * 128u;
    ap[lane] = acc[qi][0];
    ap[lane + 32] = acc[qi][1];
    ap[lane + 64] = acc[qi][2];
    ap[lane + 96] = acc[qi][3];
    if (lane == 0) {
      p_m[slot_idx] = m[qi];
      p_l[slot_idx] = l[qi];
    }
  }
}

__global__ void __launch_bounds__(128) attn_splitk_merge_kernel(
    const float *__restrict__ p_acc, const float *__restrict__ p_m,
    const float *__restrict__ p_l, float *__restrict__ out) {
  const int kv_head = blockIdx.x;
  const int row_local = blockIdx.y;
  const int b = blockIdx.z;
  const int qh = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;

  const size_t q_idx =
      ((((size_t)b * kKVHeads + kv_head) * kBlock + row_local) * 4u + qh) *
      kAttnSplits;
  float ms[kAttnSplits];
  float ls[kAttnSplits];
  float m_max = -INFINITY;
#pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    ms[s] = p_m[q_idx + s];
    ls[s] = p_l[q_idx + s];
    if (ls[s] > 0.f && ms[s] > m_max)
      m_max = ms[s];
  }
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, l_tot = 0.f;
#pragma unroll
  for (int s = 0; s < kAttnSplits; ++s) {
    if (ls[s] > 0.f) {
      const float alpha = __expf(ms[s] - m_max);
      l_tot += ls[s] * alpha;
      const float *ap = p_acc + (q_idx + s) * 128u;
      a0 = fmaf(ap[lane], alpha, a0);
      a1 = fmaf(ap[lane + 32], alpha, a1);
      a2 = fmaf(ap[lane + 64], alpha, a2);
      a3 = fmaf(ap[lane + 96], alpha, a3);
    }
  }
  const float inv_l = l_tot > 0.f ? (1.f / l_tot) : 0.f;
  const int grow = b * kBlock + row_local;
  const int gh = kv_head * 4 + qh;
  float *op = out + ((size_t)grow * Q + gh * 128);
  op[lane] = a0 * inv_l;
  op[lane + 32] = a1 * inv_l;
  op[lane + 64] = a2 * inv_l;
  op[lane + 96] = a3 * inv_l;
}

// ---------------------------------------------------------------------------
// 2-stage parallel Top-16 candidate extraction + rank-256 bilinear reranking.
// Stage 1 (`extract_top16_chunks_kernel`): dim3(32, out_rows) CTAs scan the
// 202,048-element vocab ONCE across all SMs (32 * 6314 == 202048 exact; <= 25
// values/thread held in registers) and write each chunk's exact top-16 into
// scratch [out_rows][32][16]. Stage 2 (`merge_top16_rerank_kernel`): dim3(b)
// CTAs merge the 512 per-row candidates in registers/smem (zero global logits
// reads) and run the exact sequential rank-256 bilinear reranker.
// ---------------------------------------------------------------------------

constexpr int kTop16Chunks = 32;
constexpr int kTop16ChunkLen = V / kTop16Chunks; // 6314 exact
static_assert(kTop16Chunks * kTop16ChunkLen == V, "V must be divisible by 32");
constexpr int kTop16PerThread = (kTop16ChunkLen + 255) / 256; // 25

__device__ __forceinline__ void warp_argmax(float &val, int &idx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, val, off);
    const int oi = __shfl_down_sync(0xffffffffu, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256) extract_top16_chunks_kernel(
    const void *__restrict__ logits_ptr, float *__restrict__ top_vals,
    int *__restrict__ top_idx) {
  const int chunk = blockIdx.x;
  const int r = blockIdx.y;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int start = chunk * kTop16ChunkLen;
  const int end = start + kTop16ChunkLen;

  float lv[kTop16PerThread];
  int li[kTop16PerThread];
  int cnt = 0;
  if constexpr (IS_BF16) {
    const uint16_t *row =
        reinterpret_cast<const uint16_t *>(logits_ptr) + (size_t)r * V;
    for (int i = start + t; i < end; i += 256) {
      lv[cnt] = bf16_to_f32(__ldg(row + i));
      li[cnt] = i;
      ++cnt;
    }
  } else {
    const float *row =
        reinterpret_cast<const float *>(logits_ptr) + (size_t)r * V;
    for (int i = start + t; i < end; i += 256) {
      lv[cnt] = __ldg(row + i);
      li[cnt] = i;
      ++cnt;
    }
  }

  __shared__ float w_val[8];
  __shared__ int w_idx[8];
  __shared__ int win_idx_smem;

  const size_t out_base = ((size_t)r * kTop16Chunks + chunk) * kTopK;
  for (int c = 0; c < kTopK; ++c) {
    float a = -INFINITY;
    int ix = V;
    int best_j = -1;
    for (int j = 0; j < cnt; ++j) {
      if (lv[j] > a) {
        a = lv[j];
        ix = li[j];
        best_j = j;
      }
    }
    float rv = a;
    int ri = ix;
    warp_argmax(rv, ri);
    if (lane == 0) {
      w_val[warp] = rv;
      w_idx[warp] = ri;
    }
    __syncthreads();
    if (warp == 0) {
      float bv = (lane < 8) ? w_val[lane] : -INFINITY;
      int bi = (lane < 8) ? w_idx[lane] : V;
      warp_argmax(bv, bi);
      if (lane == 0) {
        top_vals[out_base + c] = bv;
        top_idx[out_base + c] = bi;
        win_idx_smem = bi;
      }
    }
    __syncthreads();
    if (best_j >= 0 && ix == win_idx_smem) {
      lv[best_j] = -INFINITY;
    }
  }
}

// Stage 2: fully parallel across all `out_rows` rows (one CTA per row) to
// merge the 512 chunk candidates into the exact global top-16 `(val, idx)`.
__global__ void __launch_bounds__(256) merge_top16_rows_kernel(
    const float *__restrict__ top_vals, const int *__restrict__ top_idx,
    float *__restrict__ final_vals, int *__restrict__ final_idx) {
  const int r = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  constexpr int kCandPerRow = kTop16Chunks * kTopK; // 512 == 2 * 256
  const size_t base = (size_t)r * kCandPerRow;
  float sv0 = top_vals[base + t];
  int si0 = top_idx[base + t];
  float sv1 = top_vals[base + t + 256];
  int si1 = top_idx[base + t + 256];

  __shared__ float w_val[8];
  __shared__ int w_idx[8];
  __shared__ int win_idx_smem;

  const size_t out_base = (size_t)r * kTopK;
  for (int c = 0; c < kTopK; ++c) {
    float a = sv0;
    int ix = si0;
    int pick = 0;
    if (sv1 > a || (sv1 == a && si1 < ix)) {
      a = sv1;
      ix = si1;
      pick = 1;
    }
    float rv = a;
    int ri = ix;
    warp_argmax(rv, ri);
    if (lane == 0) {
      w_val[warp] = rv;
      w_idx[warp] = ri;
    }
    __syncthreads();
    if (warp == 0) {
      float bv = (lane < 8) ? w_val[lane] : -INFINITY;
      int bi = (lane < 8) ? w_idx[lane] : V;
      warp_argmax(bv, bi);
      if (lane == 0) {
        final_vals[out_base + c] = bv;
        final_idx[out_base + c] = bi;
        win_idx_smem = bi;
      }
    }
    __syncthreads();
    if (ix == win_idx_smem) {
      if (pick == 0)
        sv0 = -INFINITY;
      else
        sv1 = -INFINITY;
    }
  }
}

// Stage 3: tiny sequential rank-256 bilinear rerank over only the 16 final
// candidates per row (loads pred[prev] * g once per row; warp-shuffle dot).
__global__ void __launch_bounds__(256) rerank_top16_kernel(
    const float *__restrict__ final_vals, const int *__restrict__ final_idx,
    const float *__restrict__ g, const uint16_t *__restrict__ pred,
    const uint16_t *__restrict__ succ, const int *__restrict__ anchors,
    int *__restrict__ ids, int k) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  __shared__ float w_sum[8];
  __shared__ float c_val[kTopK];
  __shared__ int c_idx[kTopK];
  __shared__ int prev_smem;
  if (t == 0)
    prev_smem = anchors[b];
  __syncthreads();

  for (int r = b * k; r < (b + 1) * k; ++r) {
    if (t < kTopK) {
      c_val[t] = final_vals[(size_t)r * kTopK + t];
      c_idx[t] = final_idx[(size_t)r * kTopK + t];
    }
    const int prev = prev_smem;
    const float pg =
        ((prev >= 0 && prev < V) ? bf16_to_f32(__ldg(pred + (size_t)prev * 256 + t))
                                 : 0.f) *
        g[(size_t)r * 256 + t];
    __syncthreads();

    float best = -INFINITY;
    int id = V;
    for (int c = 0; c < kTopK; ++c) {
      const int win = c_idx[c];
      if (win == V)
        break;
      const float sv = (win >= 0 && win < V)
                           ? bf16_to_f32(__ldg(succ + (size_t)win * 256 + t))
                           : 0.f;
      float s = pg * sv;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        s += __shfl_down_sync(0xffffffffu, s, off);
      if (lane == 0)
        w_sum[warp] = s;
      __syncthreads();
      if (warp == 0) {
        float tot = (lane < 8) ? w_sum[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
          tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) {
          const float score = c_val[c] + tot;
          if (score > best || (score == best && win < id)) {
            best = score;
            id = win;
          }
        }
      }
      __syncthreads();
    }
    if (t == 0) {
      prev_smem = id;
      ids[r] = id;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Commit gather (strided taps -> contiguous [n, 5H]) + ring clearing
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) gather_taps_kernel(
    const float *__restrict__ taps, int n, int token_stride, int tap_stride,
    float *__restrict__ dst) {
  const long long total = (long long)n * 5ll * H;
  for (long long idx = (long long)blockIdx.x * 256 + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * 256) {
    const int row = (int)(idx / (5ll * H));
    const int rem = (int)(idx - (long long)row * 5ll * H);
    const int tap = rem / H;
    const int i = rem - tap * H;
    dst[idx] = taps[(size_t)row * (size_t)token_stride +
                    (size_t)tap * (size_t)tap_stride + (size_t)i];
  }
}

__global__ void __launch_bounds__(256) gather_taps_indexed_kernel(
    const float *__restrict__ taps, const int *__restrict__ src_rows, int n,
    int token_stride, int tap_stride, float *__restrict__ dst) {
  const long long total = (long long)n * 5ll * H;
  for (long long idx = (long long)blockIdx.x * 256 + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * 256) {
    const int r = (int)(idx / (5ll * H));
    const int rem = (int)(idx - (long long)r * 5ll * H);
    const int tap = rem / H;
    const int i = rem - tap * H;
    const int src_row = src_rows[r];
    dst[idx] = taps[(size_t)src_row * (size_t)token_stride +
                    (size_t)tap * (size_t)tap_stride + (size_t)i];
  }
}

__global__ void __launch_bounds__(256) clear_ring_kernel(
    uint16_t *__restrict__ keys, uint16_t *__restrict__ values, int slot,
    int cap, int lo, int hi) {
  const int span = hi - lo;
  if (span <= 0)
    return;
  const int n_cells = span >= cap ? cap : span;
  const long long total = (long long)n_cells * D;
  for (long long idx = (long long)blockIdx.x * 256 + threadIdx.x; idx < total;
       idx += (long long)gridDim.x * 256) {
    const int c = (int)(idx / D);
    const int d = (int)(idx - (long long)c * D);
    const int cell = (span >= cap) ? c : ((lo + c) & (cap - 1));
    const size_t off = ((size_t)slot * cap + cell) * D + d;
    keys[off] = 0u;
    values[off] = 0u;
  }
}

// ---------------------------------------------------------------------------
// Host launch helpers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Native Blackwell cublasLt NVFP4 W4A4 routing
// ---------------------------------------------------------------------------

static inline size_t df2_align256(size_t x) {
  return (x + 255u) & ~(size_t)255u;
}

static inline int df2_round_up(int x, int m) { return ((x + m - 1) / m) * m; }

// Canonical activation scratch layout for one (rows, in_dim) quant + GEMM,
// starting at `t.scratch`. The persistent workspace reserves
// kScratchFloatsPerRow * 4 bytes per row, which always fits the largest
// DFlash-2 in_dim (fc: 5*H = 33280) for every rows >= 4 (and the 36-byte
// qwen4 fallback needs less).
struct LtLayout {
  uint8_t *codes;
  uint8_t *scales;
  float *gscale; // 2 floats: [0] = a_gscale, [1] = internal amax temp
  float *alpha;  // 4 device alpha slots (one per GEMM sharing a quant)
};

static size_t lt_scratch_end(int rows, int in_dim) {
  if (rows <= 0 || in_dim <= 0)
    return (size_t)-1;
  const size_t codes = (size_t)rows * (size_t)(in_dim / 2);
  const size_t scales = (size_t)df2_round_up(rows, 128) *
                        (size_t)df2_round_up(in_dim / 16, 4);
  const size_t so = df2_align256(codes);
  const size_t go = df2_align256(so + scales);
  const size_t ao = df2_align256(go + 8u);
  return df2_align256(ao + 16u);
}

static LtLayout lt_layout(uint8_t *base, int rows, int in_dim) {
  const size_t codes = (size_t)rows * (size_t)(in_dim / 2);
  const size_t scales = (size_t)df2_round_up(rows, 128) *
                        (size_t)df2_round_up(in_dim / 16, 4);
  const size_t so = df2_align256(codes);
  const size_t go = df2_align256(so + scales);
  const size_t ao = df2_align256(go + 8u);
  LtLayout l;
  l.codes = base;
  l.scales = base + so;
  l.gscale = reinterpret_cast<float *>(base + go);
  l.alpha = reinterpret_cast<float *>(base + ao);
  return l;
}

static inline bool lt_can_buf(const GdfDescriptor *d, int rows, int in_dim,
                              const GdfLtMatrix &w, size_t avail) {
  if (!d->lt || !d->lt_ctx || rows < 4 || !w.codes || !w.scales)
    return false;
  return lt_scratch_end(rows, in_dim) <= avail;
}

static inline bool lt_can(const GdfDescriptor *d, int rows, int in_dim,
                          const GdfLtMatrix &w) {
  const size_t avail = (size_t)rows * (size_t)kScratchFloatsPerRow * 4u;
  return lt_can_buf(d, rows, in_dim, w, avail);
}

// Quantize x_f32 [rows, in_dim] into an explicit 256-byte-aligned scratch base.
static int lt_quant_buf(uint8_t *base, const float *x, int rows, int in_dim,
                        cudaStream_t st, LtLayout *lay) {
  *lay = lt_layout(base, rows, in_dim);
  return barbatos_glimmer_lt_quant_f32(x, lay->codes, lay->scales,
                                       lay->gscale, rows, in_dim, st);
}

// Quantize x_f32 [rows, in_dim] into the shared workspace scratch.
static int lt_quant(Work &t, const float *x, int rows, int in_dim,
                    cudaStream_t st, LtLayout *lay) {
  return lt_quant_buf(reinterpret_cast<uint8_t *>(t.scratch), x, rows, in_dim,
                      st, lay);
}

// Pre-quantized cublasLt NVFP4 GEMM: y[rows, out_dim] = scale * W * x.
static int lt_gemm(const GdfDescriptor *d, const GdfLtMatrix &w,
                   float w_gscale, const LtLayout &lay, float *y, int rows,
                   int out_dim, int in_dim, int alpha_slot,
                   cudaStream_t st) {
  return barbatos_glimmer_lt_gemm_prequant_f32(
      reinterpret_cast<BarbatosGlimmerLtCtx *>(d->lt_ctx), w.codes, w.scales,
      w_gscale, lay.codes, lay.scales, lay.gscale, y,
      lay.alpha + (alpha_slot & 3), rows, out_dim, in_dim, st);
}

// Pre-quantized cublasLt NVFP4 GEMM: y[rows, out_dim] = scale * W * x (BF16 output).
static int lt_gemm_bf16(const GdfDescriptor *d, const GdfLtMatrix &w,
                        float w_gscale, const LtLayout &lay, void *y_bf16,
                        int rows, int out_dim, int in_dim, int alpha_slot,
                        cudaStream_t st) {
  return barbatos_glimmer_lt_gemm_prequant_bf16(
      reinterpret_cast<BarbatosGlimmerLtCtx *>(d->lt_ctx), w.codes, w.scales,
      w_gscale, lay.codes, lay.scales, lay.gscale, y_bf16,
      lay.alpha + (alpha_slot & 3), rows, out_dim, in_dim, st);
}

int gemm_dense(const GdfDescriptor *d, GdfMatrix w, const float *x, float *y,
               int rows, int out_dim, int in_dim, Work &t, cudaStream_t st) {
  if (!w.data)
    return 1;
  if (d->fast) {
    const int rc = barbatos_qwen4_nvfp4_dense_gemm_f32(
        w.data, w.scale, x, y, rows, out_dim, in_dim, t.scratch, st);
    return rc;
  }
  nvfp4_linear_kernel<<<dim3((out_dim + 7) / 8, rows), 256, 0, st>>>(
      w, x, y, rows, out_dim, in_dim);
  return (int)cudaGetLastError();
}

int gemm_any_bf16(const GdfDescriptor *d, GdfMatrix w, const GdfLtMatrix &wl,
                  const float *x, void *y_out, int rows, int out_dim,
                  int in_dim, Work &t, cudaStream_t st, bool *out_is_bf16) {
  if (!w.data)
    return 1;
  if (lt_can(d, rows, in_dim, wl)) {
    LtLayout lay;
    int rc = lt_quant(t, x, rows, in_dim, st, &lay);
    if (rc)
      return rc;
    *out_is_bf16 = true;
    return lt_gemm_bf16(d, wl, w.scale, lay, y_out, rows, out_dim, in_dim, 0,
                        st);
  }
  *out_is_bf16 = false;
  return gemm_dense(d, w, x, reinterpret_cast<float *>(y_out), rows, out_dim,
                    in_dim, t, st);
}

int gemm_pair_shared_bf16(const GdfDescriptor *d, GdfMatrix wa,
                          const GdfLtMatrix &wla, void *ya_bf16, GdfMatrix wb,
                          const GdfLtMatrix &wlb, void *yb_bf16,
                          const float *x, int rows, int out_dim, int in_dim,
                          Work &t, cudaStream_t st) {
  LtLayout lay;
  int rc = lt_quant(t, x, rows, in_dim, st, &lay);
  if (rc)
    return rc;
  rc = lt_gemm_bf16(d, wla, wa.scale, lay, ya_bf16, rows, out_dim, in_dim, 0,
                    st);
  if (rc)
    return rc;
  return lt_gemm_bf16(d, wlb, wb.scale, lay, yb_bf16, rows, out_dim, in_dim, 1,
                      st);
}

int gemm_any(const GdfDescriptor *d, GdfMatrix w, const GdfLtMatrix &wl,
             const float *x, float *y, int rows, int out_dim, int in_dim,
             Work &t, cudaStream_t st) {
  if (!w.data)
    return 1;
  if (lt_can(d, rows, in_dim, wl)) {
    LtLayout lay;
    int rc = lt_quant(t, x, rows, in_dim, st, &lay);
    if (rc)
      return rc;
    return lt_gemm(d, wl, w.scale, lay, y, rows, out_dim, in_dim, 0, st);
  }
  return gemm_dense(d, w, x, y, rows, out_dim, in_dim, t, st);
}

// Two projections sharing one input activation (k/v or gate/up): quantize
// once, then run both cublasLt GEMMs off the same NVFP4 activation.
int gemm_pair_shared(const GdfDescriptor *d, GdfMatrix wa,
                     const GdfLtMatrix &wla, float *ya, GdfMatrix wb,
                     const GdfLtMatrix &wlb, float *yb, const float *x,
                     int rows, int out_dim, int in_dim, Work &t,
                     cudaStream_t st) {
  if (lt_can(d, rows, in_dim, wla) && lt_can(d, rows, in_dim, wlb)) {
    LtLayout lay;
    int rc = lt_quant(t, x, rows, in_dim, st, &lay);
    if (rc)
      return rc;
    rc = lt_gemm(d, wla, wa.scale, lay, ya, rows, out_dim, in_dim, 0, st);
    if (rc)
      return rc;
    return lt_gemm(d, wlb, wb.scale, lay, yb, rows, out_dim, in_dim, 1, st);
  }
  int rc = gemm_any(d, wa, wla, x, ya, rows, out_dim, in_dim, t, st);
  if (rc)
    return rc;
  return gemm_any(d, wb, wlb, x, yb, rows, out_dim, in_dim, t, st);
}

// Three projections sharing one input activation (q/k/v).
int gemm_triple_shared(const GdfDescriptor *d, GdfMatrix wq,
                       const GdfLtMatrix &wlq, float *yq, int out_q,
                       GdfMatrix wk, const GdfLtMatrix &wlk, float *yk,
                       GdfMatrix wv, const GdfLtMatrix &wlv, float *yv,
                       const float *x, int rows, int in_dim, Work &t,
                       cudaStream_t st) {
  if (lt_can(d, rows, in_dim, wlq) && lt_can(d, rows, in_dim, wlk) &&
      lt_can(d, rows, in_dim, wlv)) {
    LtLayout lay;
    int rc = lt_quant(t, x, rows, in_dim, st, &lay);
    if (rc)
      return rc;
    rc = lt_gemm(d, wlq, wq.scale, lay, yq, rows, out_q, in_dim, 0, st);
    if (rc)
      return rc;
    rc = lt_gemm(d, wlk, wk.scale, lay, yk, rows, D, in_dim, 1, st);
    if (rc)
      return rc;
    return lt_gemm(d, wlv, wv.scale, lay, yv, rows, D, in_dim, 2, st);
  }
  int rc = gemm_any(d, wq, wlq, x, yq, rows, out_q, in_dim, t, st);
  if (rc)
    return rc;
  rc = gemm_any(d, wk, wlk, x, yk, rows, D, in_dim, t, st);
  if (rc)
    return rc;
  return gemm_any(d, wv, wlv, x, yv, rows, D, in_dim, t, st);
}

int commit_impl(const GdfDescriptor *d, int n, const float *taps,
                int token_stride, int tap_stride, const int *src_rows,
                const int *pairs, int slot, int pos0, cudaStream_t st) {
  Work t(d->workspace, n);
  const float *src = taps;
  if (src_rows != nullptr) {
    const long long total = (long long)n * 5ll * H;
    const int blocks = (int)((total + 255) / 256);
    gather_taps_indexed_kernel<<<blocks, 256, 0, st>>>(
        taps, src_rows, n, token_stride, tap_stride, t.logits);
    src = t.logits;
  } else if (token_stride != 5 * H || tap_stride != H) {
    const long long total = (long long)n * 5ll * H;
    const int blocks = (int)((total + 255) / 256);
    gather_taps_kernel<<<blocks, 256, 0, st>>>(taps, n, token_stride,
                                               tap_stride, t.logits);
    src = t.logits;
  }
  // Keep `fc` (5-layer concatenated residual taps, in_dim = 33280) on the
  // high-precision W4A16 dense kernel (`gemm_dense`): layers [1, 13, 25, 37, 49]
  // have wildly different activation scales, so quantizing all 5 under one
  // NVFP4 global amax crushes early-layer taps and hurts DFlash-2 acceptance.
  // Batching all B slots into one commit still reads `fc` once instead of B times.
  int rc = gemm_dense(d, d->fc, src, t.x, n, H, 5 * H, t, st);
  if (rc)
    return rc;
  norm_kernel<<<n, 256, 0, st>>>(t.x, d->hidden_norm, t.z, 0);
  for (int l = 0; l < kLayers; ++l) {
    const GdfLayer &L = d->layers[l];
    rc = gemm_pair_shared(d, L.k, L.k_lt, t.k, L.v, L.v_lt, t.v, t.z, n, D, H,
                          t, st);
    if (rc)
      return rc;
    commit_kv_kernel<<<dim3(kKVHeads, n), 64, 0, st>>>(
        t.k, t.v, L.kn, pairs, slot, pos0, L.keys, L.values, d->ring_cap);
  }
  return (int)cudaGetLastError();
}

} // namespace

extern "C" {

size_t barbatos_glimmer_df2_workspace_bytes(int batch) {
  if (batch < 1 || batch > 32)
    return 0;
  return (size_t)batch * (size_t)kBlock * (size_t)kStride * sizeof(float);
}

int barbatos_glimmer_df2_commit(const GdfDescriptor *d, int n,
                                const float *taps, const int *pairs,
                                void *stream) {
  return barbatos_glimmer_df2_commit_strided(d, n, taps, 5 * H, H, pairs,
                                             stream);
}

int barbatos_glimmer_df2_commit_strided(const GdfDescriptor *d, int n,
                                        const float *taps, int token_stride,
                                        int tap_stride, const int *pairs,
                                        void *stream) {
  if (!d || !taps || !pairs || !d->workspace || !d->fc.data ||
      !d->hidden_norm || n < 1 || n > 512 || token_stride < H ||
      tap_stride < H || d->ring_cap != kRingCap)
    return 1;
  return commit_impl(d, n, taps, token_stride, tap_stride, nullptr, pairs, 0, 0,
                     (cudaStream_t)stream);
}

int barbatos_glimmer_df2_commit_slot(const GdfDescriptor *d, int n,
                                     const float *taps, int token_stride,
                                     int tap_stride, int slot, int pos0,
                                     void *stream) {
  if (!d || !taps || !d->workspace || !d->fc.data || !d->hidden_norm ||
      n < 1 || n > 512 || slot < 0 || pos0 < 0 || token_stride < H ||
      tap_stride < H || d->ring_cap != kRingCap)
    return 1;
  return commit_impl(d, n, taps, token_stride, tap_stride, nullptr, nullptr,
                     slot, pos0, (cudaStream_t)stream);
}

int barbatos_glimmer_df2_commit_indexed(const GdfDescriptor *d, int n,
                                        const float *taps, int token_stride,
                                        int tap_stride, const int *src_rows,
                                        const int *pairs, void *stream) {
  if (!d || !taps || !src_rows || !pairs || !d->workspace || !d->fc.data ||
      !d->hidden_norm || n < 1 || n > 512 || token_stride < H ||
      tap_stride < H || d->ring_cap != kRingCap)
    return 1;
  return commit_impl(d, n, taps, token_stride, tap_stride, src_rows, pairs, 0,
                     0, (cudaStream_t)stream);
}

static int bf16_linear_any(const GdfDescriptor *d, const uint16_t *w_bf16,
                           const float *x_f32, float *y_f32, int rows,
                           int out_dim, int in_dim, Work &t, cudaStream_t st) {
  if (d->lt && d->lt_ctx) {
    return barbatos_glimmer_lt_bf16_gemm_f32(
        reinterpret_cast<BarbatosGlimmerLtCtx *>(d->lt_ctx), w_bf16, x_f32,
        reinterpret_cast<uint16_t *>(t.scratch), y_f32, rows, out_dim, in_dim,
        st);
  }
  bf16_linear_kernel<<<dim3((out_dim + 7) / 8, rows), 256, 0, st>>>(
      w_bf16, x_f32, y_f32, rows, out_dim, in_dim);
  return (int)cudaGetLastError();
}

int barbatos_glimmer_df2_forward(const GdfDescriptor *d, int b, int k,
                                 void *stream) {
  if (!d || !d->workspace || !d->anchors || !d->positions || !d->ids ||
      !d->embedding.data || !d->head.data || !d->hidden_norm || !d->norm ||
      !d->selector || !d->pred || !d->succ || b < 1 || b > 32 || k < 1 ||
      k > 15 || d->ring_cap != kRingCap)
    return 1;
  const auto st = (cudaStream_t)stream;
  const int rows = kBlock * b;
  const int out_rows = b * k;
  Work t(d->workspace, rows);

  embed_kernel<<<rows, 256, 0, st>>>(d->embedding, d->anchors, t.x);

  for (int l = 0; l < kLayers; ++l) {
    const GdfLayer &L = d->layers[l];
    for (int side = 0; side < 2; ++side) {
      norm_kernel<<<rows, 256, 0, st>>>(t.x, side ? L.post_norm : L.input_norm,
                                        t.z, 0);
      int rc = bf16_linear_any(d, L.projection[side], t.z, t.dyn, rows, 4 * G,
                               H, t, st);
      if (rc)
        return rc;
      conv_kernel<false><<<rows, 256, 0, st>>>(t.z, t.dyn, L.base[side], t.a,
                                               0, rows);
      bool z_is_bf16 = false;
      if (!side) {
        rc = gemm_triple_shared(d, L.q, L.q_lt, t.q, Q, L.k, L.k_lt, t.k, L.v,
                                L.v_lt, t.v, t.a, rows, H, t, st);
        if (rc)
          return rc;
        qk_norm_rope_kernel<<<dim3(32, rows), 64, 0, st>>>(t.q, L.qn,
                                                           d->positions, 32);
        qk_norm_rope_kernel<<<dim3(kKVHeads, rows), 64, 0, st>>>(
            t.k, L.kn, d->positions, kKVHeads);
        const int cap = d->ring_cap;
        const size_t n_q_splits =
            (size_t)b * kKVHeads * kBlock * 4u * kAttnSplits;
        float *p_acc = t.logits;
        float *p_m = p_acc + n_q_splits * 128u;
        float *p_l = p_m + n_q_splits;
        attn_splitk_bf16_kernel<<<dim3(kKVHeads, kAttnSplits, b), 512, 0, st>>>(
            t.q, t.k, t.v, L.keys, L.values, d->positions, d->slot_ids, p_acc,
            p_m, p_l, cap);
        attn_splitk_merge_kernel<<<dim3(kKVHeads, kBlock, b), 128, 0, st>>>(
            p_acc, p_m, p_l, t.att);
        rc = (int)cudaGetLastError();
        if (rc)
          return rc;
        rc = gemm_any_bf16(d, L.o, L.o_lt, t.att, t.z, rows, H, Q, t, st,
                           &z_is_bf16);
        if (rc)
          return rc;
      } else {
        if (lt_can(d, rows, H, L.gate_lt) && lt_can(d, rows, H, L.up_lt)) {
          // Both BF16 Gate [rows, I] and BF16 Up [rows, I] fit side-by-side inside
          // t.up (sized rows*I F32 == 2*rows*I BF16), halving MLP activation traffic.
          uint16_t *gate_bf16 = reinterpret_cast<uint16_t *>(t.up);
          uint16_t *up_bf16 = gate_bf16 + (size_t)rows * I;
          rc = gemm_pair_shared_bf16(d, L.gate, L.gate_lt, gate_bf16, L.up,
                                     L.up_lt, up_bf16, t.a, rows, I, H, t, st);
          if (rc)
            return rc;
          const int n_mlp = rows * I;
          silu_mul_bf16_to_f32_kernel<<<(n_mlp + 255) / 256, 256, 0, st>>>(
              gate_bf16, up_bf16, t.gate, n_mlp);
        } else {
          rc = gemm_pair_shared(d, L.gate, L.gate_lt, t.gate, L.up, L.up_lt,
                                t.up, t.a, rows, I, H, t, st);
          if (rc)
            return rc;
          silu_mul_kernel<<<rows * I / 256, 256, 0, st>>>(t.gate, t.up);
        }
        rc = gemm_any_bf16(d, L.down, L.down_lt, t.gate, t.z, rows, H, I, t,
                           st, &z_is_bf16);
        if (rc)
          return rc;
      }
      if (z_is_bf16) {
        conv_kernel<true><<<rows, 256, 0, st>>>(t.z, t.dyn, L.base[side], t.x,
                                                1, rows);
      } else {
        conv_kernel<false><<<rows, 256, 0, st>>>(t.z, t.dyn, L.base[side], t.x,
                                                 1, rows);
      }
    }
  }

  norm_kernel<<<out_rows, 256, 0, st>>>(t.x, d->norm, t.z, k);
  bool logits_bf16 = false;
  int rc = 0;
  const int head_rows = (b == 4 && out_rows >= 5 && out_rows < 64) ? 64 : out_rows;
  if (lt_can(d, head_rows, H, d->head_lt)) {
    if (head_rows > out_rows) {
      cudaError_t ce = cudaMemsetAsync(
          t.z + (size_t)out_rows * H, 0,
          (size_t)(head_rows - out_rows) * H * sizeof(float), st);
      if (ce != cudaSuccess)
        return (int)ce;
    }
    LtLayout lay;
    rc = lt_quant(t, t.z, head_rows, H, st, &lay);
    if (rc)
      return rc;
    rc = barbatos_glimmer_lt_gemm_prequant_bf16(
        reinterpret_cast<BarbatosGlimmerLtCtx *>(d->lt_ctx), d->head_lt.codes,
        d->head_lt.scales, d->head.scale, lay.codes, lay.scales, lay.gscale,
        t.logits, lay.alpha, head_rows, V, H, st);
    logits_bf16 = true;
  } else {
    rc = gemm_any(d, d->head, d->head_lt, t.z, t.logits, out_rows, V, H, t, st);
  }
  if (rc)
    return rc;
  rc = bf16_linear_any(d, d->selector, t.z, t.a, out_rows, kRank, H, t, st);
  if (rc)
    return rc;
  const size_t cand_stride = (size_t)out_rows * (size_t)(kTop16Chunks * kTopK);
  float *top_vals = t.gate;
  int *top_idx = reinterpret_cast<int *>(t.gate + cand_stride);
  float *final_vals = t.gate + 2u * cand_stride;
  int *final_idx = reinterpret_cast<int *>(
      final_vals + (size_t)out_rows * (size_t)kTopK);
  if (logits_bf16) {
    extract_top16_chunks_kernel<true><<<dim3(kTop16Chunks, out_rows), 256, 0, st>>>(
        t.logits, top_vals, top_idx);
  } else {
    extract_top16_chunks_kernel<false><<<dim3(kTop16Chunks, out_rows), 256, 0, st>>>(
        t.logits, top_vals, top_idx);
  }
  merge_top16_rows_kernel<<<out_rows, 256, 0, st>>>(top_vals, top_idx,
                                                    final_vals, final_idx);
  rerank_top16_kernel<<<b, 256, 0, st>>>(final_vals, final_idx, t.a, d->pred,
                                         d->succ, d->anchors, d->ids, k);
  return (int)cudaGetLastError();
}

int barbatos_glimmer_df2_clear_cells(const GdfDescriptor *d, int slot,
                                     int lo_pos, int hi_pos, void *stream) {
  if (!d || slot < 0 || !d->workspace || d->ring_cap != kRingCap ||
      hi_pos <= lo_pos)
    return 0;
  const auto st = (cudaStream_t)stream;
  for (int l = 0; l < kLayers; ++l) {
    const GdfLayer &L = d->layers[l];
    if (!L.keys || !L.values)
      continue;
    const long long span = (long long)hi_pos - (long long)lo_pos;
    const int n_cells =
        span >= d->ring_cap ? d->ring_cap : (int)(span > 0 ? span : 0);
    if (n_cells <= 0)
      continue;
    const long long total = (long long)n_cells * D;
    const int blocks = (int)((total + 255) / 256);
    clear_ring_kernel<<<blocks, 256, 0, st>>>(L.keys, L.values, slot,
                                              d->ring_cap, lo_pos, hi_pos);
  }
  return (int)cudaGetLastError();
}

} // extern "C"
