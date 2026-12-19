#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Host descriptors, device pointers. Matrices use CONTRACT section 1 packing.
typedef struct {
  const uint8_t *data;
  float scale;
} GdfMatrix;
typedef struct {
  GdfMatrix q, k, v, o, gate, up, down;
  const float *input_norm, *post_norm, *qn, *kn;
  // attention then MLP, flattened [pre/post, current/previous, H or H/16]
  const float *base[2];
  const uint16_t *projection[2]; // BF16 [1664,H]
  float *keys, *values; // each [B,2048,1024] ring, committed context only
} GdfLayer;
typedef struct {
  GdfMatrix fc, embedding, head;
  const float *hidden_norm, *norm;
  GdfLayer layers[5];
  const uint16_t *selector, *pred, *succ; // BF16 [256,H], [V,256] x2
  const int *anchors, *positions; // [B], next uncached absolute position
  int *ids;                       // [B,K] deterministic proposals
  float *workspace;               // 256-byte aligned, workspace_bytes(B) bytes
  int fast; // 0: W4A16; 1: opt-in activation quantization via Qwen GEMM
} GdfDescriptor;
size_t barbatos_glimmer_df2_workspace_bytes(int batch);
// Append N<=512 accepted target rows, N<=16*B, taps[N,5,H] in order
// 1,13,25,37,49. Device lane/position pairs [N,2] must be unique ring slots.
int barbatos_glimmer_df2_commit(const GdfDescriptor *, int n, const float *taps,
                                const int *pairs, void *stream);
int barbatos_glimmer_df2_forward(const GdfDescriptor *, int b, int k,
                                 void *stream);
#ifdef __cplusplus
}
#endif
