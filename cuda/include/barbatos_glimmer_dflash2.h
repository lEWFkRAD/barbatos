#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Muse Glimmer 1.5 30B NVFP4 paired DFlash-2 drafter (Meta checkpoint):
//   H=6656, I=19968, Q=4096 (32 heads), KV=1024 (8 heads x 128), V=202048,
//   5 layers, block_size=16, mask_token_id=201818, conv kernel=2/group=16,
//   selector rank=256/top_k=16, sliding window=2048.
//
// Host descriptors + device pointers. NVFP4 matrices use CONTRACT section 1
// packing (64 values / 36 byte blocks: 4 UE4M3 subblock scales then 32 byte
// nibble pairs). BF16 tensors are raw little-endian bf16 (uint16_t); F32
// tensors are pre-converted on upload.
//
// `GdfMatrix.data` points to row-major [out_dim][in_dim/64 * 36] bytes and
// `GdfMatrix.scale` is the per-matrix `weight_scale_2` global scale.
//
// `GdfLtMatrix` points to the same weight converted at load time into the
// native Blackwell cublasLt NVFP4 W4A4 layout (linear E2M1 codes
// [out_dim, in_dim/2] + 128x4 swizzled UE4M3 scales). When `GdfDescriptor.lt`
// is 1 (and `lt_ctx` is non-NULL), every GEMM with rows >= 4 runs through
// `barbatos_glimmer_lt_*` inside the captured CUDA Graph; otherwise the
// `GdfMatrix` 36-byte path (`qwen4_nvfp4_dense` / scalar) is used.

typedef struct {
  const uint8_t *data;
  float scale;
} GdfMatrix;

typedef struct {
  const uint8_t *codes;
  const uint8_t *scales;
} GdfLtMatrix;

typedef struct {
  GdfMatrix q, k, v, o, gate, up, down;
  GdfLtMatrix q_lt, k_lt, v_lt, o_lt, gate_lt, up_lt, down_lt;
  const float *input_norm, *post_norm; // F32 [H]
  const float *qn, *kn;                // F32 [128]
  // Per side (0=attention_conv, 1=mlp_conv): F32 [pre/post][current/previous][H]
  const float *base[2];
  // BF16 [1664, H] kernel_projection.weight (row-major out x in)
  const uint16_t *projection[2];
  // BF16 [max_slots][ring_cap][1024] context KV rings (committed taps only)
  uint16_t *keys, *values;
} GdfLayer;

typedef struct {
  GdfMatrix fc, embedding, head;
  // Native cublasLt NVFP4 copies (fc is drafter-private; head_lt is the shared
  // target `output.weight` conversion from GlimmerWeights::lt_output).
  GdfLtMatrix fc_lt, head_lt;
  void *lt_ctx; // `BarbatosGlimmerLtCtx*` (opaque)
  int lt;       // 1: cublasLt NVFP4 path for rows >= 4; 0: 36-byte fallback
  const float *hidden_norm, *norm; // F32 [H]
  GdfLayer layers[5];
  const uint16_t *selector, *pred, *succ; // BF16 [256,H], [V,256] x2
  const int *anchors, *positions;         // [B] anchor token id / anchor pos
  const int *slot_ids;                    // [B] nullable -> 0..B-1
  int *ids;                               // [B,15] deterministic proposals
  float *workspace;                       // 256-byte aligned, workspace_bytes(B)
  int fast;                               // 1: dense NVFP4 GEMM; 0: scalar
  int ring_cap;                           // 2048 (power of two)
} GdfDescriptor;

size_t barbatos_glimmer_df2_workspace_bytes(int batch);

// Commit n <= 512 rows of target hidden taps ([n][5][H] contiguous, tap order
// [1,13,25,37,49]) into the drafter context rings. pairs is [n][2] = {slot,
// absolute position} device array; ring cells must be unique.
int barbatos_glimmer_df2_commit(const GdfDescriptor *, int n, const float *taps,
                                const int *pairs, void *stream);

// Same as commit, but with explicit element strides between tokens
// (`token_stride`) and between the 5 taps (`tap_stride`). Used to consume
// GlimmerScratch::tap_out ([5][max_rows][H]) directly: token_stride=H,
// tap_stride=max_rows*H.
int barbatos_glimmer_df2_commit_strided(const GdfDescriptor *, int n,
                                        const float *taps, int token_stride,
                                        int tap_stride, const int *pairs,
                                        void *stream);

// Single-slot strided commit without a pairs upload: rows r=0..n-1 are
// committed to `slot` at absolute positions `pos0 + r`.
int barbatos_glimmer_df2_commit_slot(const GdfDescriptor *, int n,
                                     const float *taps, int token_stride,
                                     int tap_stride, int slot, int pos0,
                                     void *stream);

// Multi-slot indexed strided commit: gathers non-contiguous tap rows
// `src_rows[0..n]` from `taps` (element strides `token_stride` / `tap_stride`)
// and commits them in one batched fc + 5-layer K/V pass into `pairs[r] =
// {slot, pos}`.
int barbatos_glimmer_df2_commit_indexed(const GdfDescriptor *, int n,
                                        const float *taps, int token_stride,
                                        int tap_stride, const int *src_rows,
                                        const int *pairs, void *stream);

// Run the 5-layer block diffusion forward for b=1..32 lanes and k=1..15 draft
// tokens. `positions` are the anchor absolute positions (committed length).
int barbatos_glimmer_df2_forward(const GdfDescriptor *, int b, int k,
                                 void *stream);

// Zero ring cells for absolute positions [lo_pos, hi_pos) of one slot. Passing
// [0, ring_cap) clears the whole per-slot ring (reset_slot).
int barbatos_glimmer_df2_clear_cells(const GdfDescriptor *, int slot, int lo_pos,
                                     int hi_pos, void *stream);
#ifdef __cplusplus
}
#endif
