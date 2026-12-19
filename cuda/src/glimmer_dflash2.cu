#include "barbatos_glimmer_dflash2.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
extern "C" int barbatos_qwen4_nvfp4_dense_gemm_f32(const void *, float,
                                                   const float *, float *, int,
                                                   int, int, void *, void *);
namespace {
constexpr int H = 6656, I = 19968, Q = 4096, D = 1024, V = 202048, G = 416;
__device__ float bf(unsigned short w) {
  return __uint_as_float(unsigned(w) << 16);
}
__device__ float weight(GdfMatrix w, int i) {
  const auto p = w.data + i / 64 * 36;
  int s = i / 16 % 4;
  int a = (p[4 + s * 8 + i % 8] >> (i & 8 ? 4 : 0)) & 15;
  constexpr float mag[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  __nv_fp8_e4m3 scale;
  scale.__x = p[s];
  return (a & 8 ? -1 : 1) * mag[a & 7] * float(scale) * w.scale;
}
__device__ float sum(float x) {
  for (int i = 16; i; i /= 2)
    x += __shfl_xor_sync(~0u, x, i);
  return x;
}
__global__ void linear(GdfMatrix w, const uint16_t *raw, const float *x,
                       float *y, int n, int m) {
  int j = blockIdx.x * 8 + threadIdx.x / 32, l = threadIdx.x % 32,
      r = blockIdx.y;
  if (j >= m)
    return;
  float a = 0;
  for (int i = l; i < n; i += 32) {
    float v = x[r * n + i];
    a = fmaf(raw ? bf(raw[j * n + i]) : weight(w, j * n + i),
             raw ? v : bf(__bfloat16_as_ushort(__float2bfloat16(v))), a);
  }
  a = sum(a);
  if (!l)
    y[r * m + j] = a;
}
__global__ void embed(GdfMatrix w, const int *ids, float *x) {
  int r = blockIdx.x, id = r % 16 ? 201818 : ids[r / 16];
  for (int i = threadIdx.x; i < H; i += 256)
    x[r * H + i] = weight(w, id * H + i);
}
__global__ void norm(const float *x, const float *w, float *y, int k = 0) {
  int r = blockIdx.x, t = threadIdx.x;
  x += (k ? r / k * 16 + r % k + 1 : r) * H;
  __shared__ float a[256];
  float v = 0;
  for (int i = t; i < H; i += 256)
    v = fmaf(x[i], x[i], v);
  a[t] = v;
  __syncthreads();
  for (int i = 128; i; i /= 2) {
    if (t < i)
      a[t] += a[t + i];
    __syncthreads();
  }
  float f = rsqrtf(a[0] / H + 1e-5f);
  for (int i = t; i < H; i += 256)
    y[r * H + i] = x[i] * f * w[i];
}
__global__ void conv(const float *z, const float *d, const float *base,
                     float *y, int post) {
  int r = blockIdx.x;
  d += (4 * r + 2 * post) * G;
  base += 2 * post * H;
  for (int i = threadIdx.x; i < H; i += 256) {
    int j = r * H + i, g = i / 16;
    float a = z[j] * (base[i] + d[g]);
    if (r % 16)
      a = fmaf(z[j - H], base[H + i] + d[G + g], a);
    y[j] = post ? y[j] + a : a;
  }
}
__global__ void rope(float *x, const float *w, const int *pos, const int *pairs,
                     float *cache, const float *v, float *vc) {
  int r = blockIdx.y, h = blockIdx.x, t = threadIdx.x;
  int p = pairs ? pairs[2 * r + 1] : pos[r / 16] + r % 16;
  int j = (r * gridDim.x + h) * 128;
  x += j;
  __shared__ float a[64];
  float u = x[t], b = x[t + 64];
  a[t] = u * u + b * b;
  __syncthreads();
  for (int i = 32; i; i /= 2) {
    if (t < i)
      a[t] += a[t + i];
    __syncthreads();
  }
  float f = rsqrtf(a[0] / 128 + 1e-5f);
  u *= f * w[t];
  b *= f * w[t + 64];
  double sn, cs;
  sincos(p * pow(500000., -t / 64.), &sn, &cs);
  if (pairs) {
    int off = (pairs[2 * r] * 2048 + p % 2048) * D + h * 128;
    x = cache + off;
    vc[off + t] = v[j + t];
    vc[off + t + 64] = v[j + t + 64];
  }
  x[t] = u * float(cs) - b * float(sn);
  x[t + 64] = b * float(cs) + u * float(sn);
}
// Independent warp per query. Online softmax includes every in-block key.
__global__ void attention(const float *q, const float *k, const float *v,
                          const float *ck, const float *cv, const int *pos,
                          float *out) {
  int r = blockIdx.y, b = r / 16, h = blockIdx.x, l = threadIdx.x, p = pos[b];
  int j = r * Q + h * 128 + l;
  float a[4] = {}, m = -INFINITY, z = 0;
  for (int i = max(0, p + r % 16 - 2047); i < p + 16; i++) {
    int off =
        (i < p ? b * 2048 + i % 2048 : b * 16 + i - p) * D + h / 4 * 128 + l;
    float dot = 0;
    for (int t = 0; t < 4; t++)
      dot = fmaf(q[j + t * 32], (i < p ? ck : k)[off + t * 32], dot);
    dot = sum(dot) * 0.08838834764831845f;
    float next = fmaxf(m, dot), alpha = expf(m - next), beta = expf(dot - next);
    z = z * alpha + beta;
    m = next;
    for (int t = 0; t < 4; t++)
      a[t] = a[t] * alpha + beta * (i < p ? cv : v)[off + t * 32];
  }
  for (int t = 0; t < 4; t++)
    out[j + t * 32] = a[t] / z;
}
__global__ void silu(float *g, const float *u) {
  int i = blockIdx.x * 256 + threadIdx.x;
  g[i] = g[i] / (1 + expf(-g[i])) * u[i];
}
// Exact top-16 from shared head, then autoregressive rank-256 rerank.
__global__ void select_ids(float *logits, const float *g, const uint16_t *pred,
                           const uint16_t *succ, const int *anchor, int *ids,
                           int k) {
  int b = blockIdx.x, t = threadIdx.x;
  __shared__ float scores[256];
  __shared__ int indices[256], prev;
  if (!t)
    prev = anchor[b];
  __syncthreads();
  for (int r = b * k; r < (b + 1) * k; r++) {
    float *row = logits + r * V;
    float best = -INFINITY;
    int id = V;
    for (int c = 0; c < 16; c++) {
      float a = -INFINITY;
      int ix = V;
      for (int i = t; i < V; i += 256)
        if (row[i] > a) {
          a = row[i];
          ix = i;
        }
      scores[t] = a;
      indices[t] = ix;
      __syncthreads();
      for (int i = 128; i; i /= 2) {
        if (t < i &&
            (scores[t + i] > scores[t] ||
             (scores[t + i] == scores[t] && indices[t + i] < indices[t]))) {
          scores[t] = scores[t + i];
          indices[t] = indices[t + i];
        }
        __syncthreads();
      }
      float top = scores[0];
      ix = indices[0];
      if (ix == V)
        return;
      float f =
          bf(pred[prev * 256 + t]) * g[r * 256 + t] * bf(succ[ix * 256 + t]);
      if (!t)
        row[ix] = -INFINITY;
      __syncthreads();
      scores[t] = f;
      __syncthreads();
      for (int i = 128; i; i /= 2) {
        if (t < i)
          scores[t] += scores[t + i];
        __syncthreads();
      }
      if (!t) {
        float score = top + scores[0];
        if (score > best || (score == best && ix < id)) {
          best = score;
          id = ix;
        }
      }
      __syncthreads();
    }
    if (!t) {
      prev = id;
      ids[r] = id;
    }
    __syncthreads();
  }
}

constexpr int stride = V + 12 * H + 16384;
struct Work {
  float *x, *z, *a, *dyn, *q, *k, *v, *att, *gate, *up, *logits, *scratch;
  Work(float *p, int n)
      : x(p), z(x + n * H), a(z + n * H), dyn(a + n * H), q(dyn + n * 4 * G),
        k(q + n * Q), v(k + n * D), att(v + n * D), gate(att + n * Q),
        up(gate + n * I), logits(up + n * I), scratch(logits + n * V) {}
};
int gemm(GdfMatrix w, const float *x, float *y, int rows, int m, int n, Work &t,
         int fast, cudaStream_t st) {
  if (!w.data)
    return 1;
  // Qwen's mixed-activation path cannot take fc or down's wide K.
  if (fast && n <= 8192)
    return barbatos_qwen4_nvfp4_dense_gemm_f32(w.data, w.scale, x, y, rows, m,
                                               n, t.scratch, st);
  linear<<<dim3(m / 8, rows), 256, 0, st>>>(w, nullptr, x, y, n, m);
  return cudaGetLastError();
}
} // namespace
#define PROJECT(W, X, Y, M, N)                                                 \
  do {                                                                         \
    int err = gemm(W, X, Y, rows, M, N, t, d->fast, st);                       \
    if (err)                                                                   \
      return err;                                                              \
  } while (0)
size_t barbatos_glimmer_df2_workspace_bytes(int b) {
  return b > 0 && b <= 32 ? size_t(b) * 16 * stride * sizeof(float) : 0;
}
int barbatos_glimmer_df2_commit(const GdfDescriptor *d, int rows,
                                const float *taps, const int *pairs,
                                void *stream) {
  if (!d || !taps || !pairs || !d->workspace || rows < 1 || rows > 512)
    return 1;
  auto st = (cudaStream_t)stream;
  Work t(d->workspace, rows);
  PROJECT(d->fc, taps, t.x, H, 5 * H);
  norm<<<rows, 256, 0, st>>>(t.x, d->hidden_norm, t.z);
  for (auto &l : d->layers) {
    PROJECT(l.k, t.z, t.k, D, H);
    PROJECT(l.v, t.z, t.v, D, H);
    rope<<<dim3(8, rows), 64, 0, st>>>(t.k, l.kn, nullptr, pairs, l.keys, t.v,
                                       l.values);
  }
  return cudaGetLastError();
}
int barbatos_glimmer_df2_forward(const GdfDescriptor *d, int b, int count,
                                 void *stream) {
  if (!d || !d->workspace || !d->anchors || !d->positions || !d->ids || b < 1 ||
      b > 32 || count < 1 || count > 15)
    return 1;
  auto st = (cudaStream_t)stream;
  int rows = 16 * b;
  Work t(d->workspace, rows);
  embed<<<rows, 256, 0, st>>>(d->embedding, d->anchors, t.x);
  for (auto &l : d->layers)
    for (int side = 0; side < 2; side++) {
      norm<<<rows, 256, 0, st>>>(t.x, side ? l.post_norm : l.input_norm, t.z);
      linear<<<dim3(G / 2, rows), 256, 0, st>>>({}, l.projection[side], t.z,
                                                t.dyn, H, 4 * G);
      conv<<<rows, 256, 0, st>>>(t.z, t.dyn, l.base[side], t.a, 0);
      if (!side) {
        PROJECT(l.q, t.a, t.q, Q, H);
        PROJECT(l.k, t.a, t.k, D, H);
        PROJECT(l.v, t.a, t.v, D, H);
        rope<<<dim3(32, rows), 64, 0, st>>>(t.q, l.qn, d->positions, nullptr,
                                            nullptr, nullptr, nullptr);
        rope<<<dim3(8, rows), 64, 0, st>>>(t.k, l.kn, d->positions, nullptr,
                                           nullptr, nullptr, nullptr);
        attention<<<dim3(32, rows), 32, 0, st>>>(t.q, t.k, t.v, l.keys,
                                                 l.values, d->positions, t.att);
        PROJECT(l.o, t.att, t.z, H, Q);
      } else {
        PROJECT(l.gate, t.a, t.gate, I, H);
        PROJECT(l.up, t.a, t.up, I, H);
        silu<<<rows * I / 256, 256, 0, st>>>(t.gate, t.up);
        PROJECT(l.down, t.gate, t.z, H, I);
      }
      conv<<<rows, 256, 0, st>>>(t.z, t.dyn, l.base[side], t.x, 1);
    }
  rows = b * count;
  norm<<<rows, 256, 0, st>>>(t.x, d->norm, t.z, count);
  PROJECT(d->head, t.z, t.logits, V, H);
  linear<<<dim3(32, rows), 256, 0, st>>>({}, d->selector, t.z, t.a, H, 256);
  select_ids<<<b, 256, 0, st>>>(t.logits, t.a, d->pred, d->succ, d->anchors,
                                d->ids, count);
  return cudaGetLastError();
}
