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
constexpr int kRingCap = 2048;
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
__global__ void __launch_bounds__(256) conv_kernel(
    const float *__restrict__ z, const float *__restrict__ dyn,
    const float *__restrict__ base, float *__restrict__ y, int post,
    int rows) {
  const int r = blockIdx.x;
  if (r >= rows)
    return;
  const float *dr = dyn + (size_t)r * 4 * G;
  const float *br = base + post * 2 * H;
  const float *zr = z + (size_t)r * H;
  const float *zp = (r % kBlock) ? (zr - H) : zr;
  float *yr = y + (size_t)r * H;
  const int dyn_off = post * 2 * G;
  for (int i = threadIdx.x; i < H; i += 256) {
    const int g = i >> 4;
    float acc = (br[i] + dr[dyn_off + g]) * zr[i];
    if (r % kBlock)
      acc = fmaf(br[H + i] + dr[dyn_off + G + g], zp[i], acc);
    if (post)
      yr[i] += acc;
    else
      yr[i] = acc;
  }
}

__global__ void __launch_bounds__(256) silu_mul_kernel(float *__restrict__ g,
                                                       const float *__restrict__ u) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  g[i] = (g[i] / (1.f + expf(-g[i]))) * u[i];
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

__global__ void __launch_bounds__(64) commit_kv_kernel(
    const float *__restrict__ k, const float *__restrict__ v,
    const float *__restrict__ k_norm, const int *__restrict__ pairs,
    int slot_base, int pos_base, float *__restrict__ keys,
    float *__restrict__ values, int cap) {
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
  keys[off + t] = a * cs - c * sn;
  keys[off + t + 64] = c * cs + a * sn;
  values[off + t] = v[kv + t];
  values[off + t + 64] = v[kv + t + 64];
}

// ---------------------------------------------------------------------------
// Block attention: shared-KV, GQA-4, non-causal sliding window=2048.
// One CTA covers one kv head and R block rows (R*4 queries), with 8 warps
// sharing each 16-key K/V tile in shared memory (`QPW = R/2` queries/warp).
// ---------------------------------------------------------------------------

template <int R>
__global__ void __launch_bounds__(256) attn_kernel(
    const float *__restrict__ q, const float *__restrict__ k_block,
    const float *__restrict__ v_block, const float *__restrict__ keys,
    const float *__restrict__ values, const int *__restrict__ positions,
    const int *__restrict__ slot_ids, float *__restrict__ out, int cap) {
  constexpr int QPW = R / 2;
  __shared__ float s_k[16][128];
  __shared__ float s_v[16][128];

  const int kv_head = blockIdx.x;
  const int row_group = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = slot_ids ? slot_ids[b] : b;
  const int p = positions[b];
  const int row0 = row_group * R;

  float qreg[QPW][4];
  float acc[QPW][4];
  float m[QPW];
  float l[QPW];
  int lo[QPW];
  int grow[QPW];
  int head[QPW];
#pragma unroll
  for (int qi = 0; qi < QPW; ++qi) {
    const int qlocal = warp * QPW + qi;
    const int row_local = qlocal >> 2;
    const int qh = qlocal & 3;
    const int tq = row0 + row_local;
    const int gh = kv_head * 4 + qh;
    grow[qi] = b * kBlock + tq;
    head[qi] = gh;
    const float *qp = q + ((size_t)grow[qi] * Q + gh * 128);
    qreg[qi][0] = qp[lane];
    qreg[qi][1] = qp[lane + 32];
    qreg[qi][2] = qp[lane + 64];
    qreg[qi][3] = qp[lane + 96];
    acc[qi][0] = acc[qi][1] = acc[qi][2] = acc[qi][3] = 0.f;
    m[qi] = -INFINITY;
    l[qi] = 0.f;
    int low = p + tq - (kWindow - 1);
    lo[qi] = low > 0 ? low : 0;
  }

  int lo_union = p + row0 - (kWindow - 1);
  if (lo_union < 0)
    lo_union = 0;
  const int k_end = p + kBlock;

  for (int kk = lo_union; kk < k_end; kk += 16) {
    const int n_t = (k_end - kk) < 16 ? (k_end - kk) : 16;
    for (int idx = tid; idx < n_t * 128; idx += 256) {
      const int u = idx >> 7;
      const int d = idx & 127;
      const int pos = kk + u;
      float kv, vv;
      if (pos < p) {
        const int cell = pos & (cap - 1);
        const size_t off =
            (((size_t)slot * cap + cell) * kKVHeads + kv_head) * 128 + d;
        kv = keys[off];
        vv = values[off];
      } else {
        const int br = pos - p;
        const size_t off =
            ((size_t)(b * kBlock + br) * D) + kv_head * 128 + d;
        kv = k_block[off];
        vv = v_block[off];
      }
      s_k[u][d] = kv;
      s_v[u][d] = vv;
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      if (u >= n_t)
        break;
      const int pos = kk + u;
#pragma unroll
      for (int qi = 0; qi < QPW; ++qi) {
        if (pos < lo[qi])
          continue;
        float dot = 0.f;
        dot = fmaf(qreg[qi][0], s_k[u][lane], dot);
        dot = fmaf(qreg[qi][1], s_k[u][lane + 32], dot);
        dot = fmaf(qreg[qi][2], s_k[u][lane + 64], dot);
        dot = fmaf(qreg[qi][3], s_k[u][lane + 96], dot);
        dot = warp_sum(dot) * kAttnScale;
        const float next = fmaxf(m[qi], dot);
        const float alpha = expf(m[qi] - next);
        const float beta = expf(dot - next);
        l[qi] = l[qi] * alpha + beta;
        acc[qi][0] = fmaf(acc[qi][0], alpha, beta * s_v[u][lane]);
        acc[qi][1] = fmaf(acc[qi][1], alpha, beta * s_v[u][lane + 32]);
        acc[qi][2] = fmaf(acc[qi][2], alpha, beta * s_v[u][lane + 64]);
        acc[qi][3] = fmaf(acc[qi][3], alpha, beta * s_v[u][lane + 96]);
        m[qi] = next;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int qi = 0; qi < QPW; ++qi) {
    const float inv_l = l[qi] > 0.f ? (1.f / l[qi]) : 0.f;
    float *op = out + ((size_t)grow[qi] * Q + head[qi] * 128);
    op[lane] = acc[qi][0] * inv_l;
    op[lane + 32] = acc[qi][1] * inv_l;
    op[lane + 64] = acc[qi][2] * inv_l;
    op[lane + 96] = acc[qi][3] * inv_l;
  }
}

// ---------------------------------------------------------------------------
// Top-16 candidate extraction + rank-256 bilinear reranking (selector)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) select_ids_kernel(
    float *__restrict__ logits, const float *__restrict__ g,
    const uint16_t *__restrict__ pred, const uint16_t *__restrict__ succ,
    const int *__restrict__ anchors, int *__restrict__ ids, int k) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  __shared__ float scores[256];
  __shared__ int indices[256];
  __shared__ int prev;
  if (t == 0)
    prev = anchors[b];
  __syncthreads();

  for (int r = b * k; r < (b + 1) * k; ++r) {
    float *row = logits + (size_t)r * V;
    float best = -INFINITY;
    int id = V;
    for (int c = 0; c < kTopK; ++c) {
      float a = -INFINITY;
      int ix = V;
      for (int i = t; i < V; i += 256) {
        if (row[i] > a) {
          a = row[i];
          ix = i;
        }
      }
      scores[t] = a;
      indices[t] = ix;
      __syncthreads();
      for (int i = 128; i; i /= 2) {
        if (t < i && (scores[t + i] > scores[t] ||
                      (scores[t + i] == scores[t] &&
                       indices[t + i] < indices[t]))) {
          scores[t] = scores[t + i];
          indices[t] = indices[t + i];
        }
        __syncthreads();
      }
      const float top = scores[0];
      ix = indices[0];
      if (ix == V)
        break;
      const float pv = (prev >= 0 && prev < V)
                           ? bf16_to_f32(pred[(size_t)prev * 256 + t])
                           : 0.f;
      const float sv = (ix >= 0 && ix < V)
                           ? bf16_to_f32(succ[(size_t)ix * 256 + t])
                           : 0.f;
      const float f = pv * g[(size_t)r * 256 + t] * sv;
      if (t == 0)
        row[ix] = -INFINITY;
      __syncthreads();
      scores[t] = f;
      __syncthreads();
      for (int i = 128; i; i /= 2) {
        if (t < i)
          scores[t] += scores[t + i];
        __syncthreads();
      }
      if (t == 0) {
        const float score = top + scores[0];
        if (score > best || (score == best && ix < id)) {
          best = score;
          id = ix;
        }
      }
      __syncthreads();
    }
    if (t == 0) {
      prev = id;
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

__global__ void __launch_bounds__(256) clear_ring_kernel(
    float *__restrict__ keys, float *__restrict__ values, int slot, int cap,
    int lo, int hi) {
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
    keys[off] = 0.f;
    values[off] = 0.f;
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

static inline bool lt_can(const GdfDescriptor *d, int rows, int in_dim,
                          const GdfLtMatrix &w) {
  if (!d->lt || !d->lt_ctx || rows < 4 || !w.codes || !w.scales)
    return false;
  const size_t avail = (size_t)rows * (size_t)kScratchFloatsPerRow * 4u;
  return lt_scratch_end(rows, in_dim) <= avail;
}

// Quantize x_f32 [rows, in_dim] into the shared workspace scratch.
static int lt_quant(Work &t, const float *x, int rows, int in_dim,
                    cudaStream_t st, LtLayout *lay) {
  *lay = lt_layout(reinterpret_cast<uint8_t *>(t.scratch), rows, in_dim);
  return barbatos_glimmer_lt_quant_f32(x, lay->codes, lay->scales,
                                       lay->gscale, rows, in_dim, st);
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
                int token_stride, int tap_stride, const int *pairs, int slot,
                int pos0, cudaStream_t st) {
  Work t(d->workspace, n);
  const float *src = taps;
  if (token_stride != 5 * H || tap_stride != H) {
    const long long total = (long long)n * 5ll * H;
    const int blocks = (int)((total + 255) / 256);
    gather_taps_kernel<<<blocks, 256, 0, st>>>(taps, n, token_stride,
                                               tap_stride, t.logits);
    src = t.logits;
  }
  int rc = gemm_any(d, d->fc, d->fc_lt, src, t.x, n, H, 5 * H, t, st);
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
  return commit_impl(d, n, taps, token_stride, tap_stride, pairs, 0, 0,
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
  return commit_impl(d, n, taps, token_stride, tap_stride, nullptr, slot, pos0,
                     (cudaStream_t)stream);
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
      bf16_linear_kernel<<<dim3((4 * G) / 8, rows), 256, 0, st>>>(
          L.projection[side], t.z, t.dyn, rows, 4 * G, H);
      conv_kernel<<<rows, 256, 0, st>>>(t.z, t.dyn, L.base[side], t.a, 0,
                                        rows);
      if (!side) {
        int rc = gemm_triple_shared(d, L.q, L.q_lt, t.q, Q, L.k, L.k_lt, t.k,
                                    L.v, L.v_lt, t.v, t.a, rows, H, t, st);
        if (rc)
          return rc;
        qk_norm_rope_kernel<<<dim3(32, rows), 64, 0, st>>>(t.q, L.qn,
                                                           d->positions, 32);
        qk_norm_rope_kernel<<<dim3(kKVHeads, rows), 64, 0, st>>>(
            t.k, L.kn, d->positions, kKVHeads);
        const int cap = d->ring_cap;
        if (b <= 2) {
          attn_kernel<2><<<dim3(kKVHeads, 8, b), 256, 0, st>>>(
              t.q, t.k, t.v, L.keys, L.values, d->positions, d->slot_ids,
              t.att, cap);
        } else if (b <= 8) {
          attn_kernel<4><<<dim3(kKVHeads, 4, b), 256, 0, st>>>(
              t.q, t.k, t.v, L.keys, L.values, d->positions, d->slot_ids,
              t.att, cap);
        } else {
          attn_kernel<8><<<dim3(kKVHeads, 2, b), 256, 0, st>>>(
              t.q, t.k, t.v, L.keys, L.values, d->positions, d->slot_ids,
              t.att, cap);
        }
        rc = (int)cudaGetLastError();
        if (rc)
          return rc;
        rc = gemm_any(d, L.o, L.o_lt, t.att, t.z, rows, H, Q, t, st);
        if (rc)
          return rc;
      } else {
        int rc = gemm_pair_shared(d, L.gate, L.gate_lt, t.gate, L.up, L.up_lt,
                                  t.up, t.a, rows, I, H, t, st);
        if (rc)
          return rc;
        silu_mul_kernel<<<rows * I / 256, 256, 0, st>>>(t.gate, t.up);
        rc = gemm_any(d, L.down, L.down_lt, t.gate, t.z, rows, H, I, t, st);
        if (rc)
          return rc;
      }
      conv_kernel<<<rows, 256, 0, st>>>(t.z, t.dyn, L.base[side], t.x, 1,
                                        rows);
    }
  }

  norm_kernel<<<out_rows, 256, 0, st>>>(t.x, d->norm, t.z, k);
  int rc = gemm_any(d, d->head, d->head_lt, t.z, t.logits, out_rows, V, H, t,
                    st);
  if (rc)
    return rc;
  bf16_linear_kernel<<<dim3(kRank / 8, out_rows), 256, 0, st>>>(
      d->selector, t.z, t.a, out_rows, kRank, H);
  select_ids_kernel<<<b, 256, 0, st>>>(t.logits, t.a, d->pred, d->succ,
                                       d->anchors, d->ids, k);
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
