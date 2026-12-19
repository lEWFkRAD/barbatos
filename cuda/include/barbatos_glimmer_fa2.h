// barbatos_glimmer_fa2.h - Muse Glimmer 1.5 native Blackwell SM 12.0 Tensor Core
// FlashAttention-2 prefill C-ABI (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32).
//
// Geometry specialization: n_head / n_head_kv == 16 (Muse Glimmer 1.5: 32 Q heads
// sharing 2 KV heads, head_dim = 128). A single m16 MMA tile holds the 16 Q heads
// of ONE query token sharing ONE KV head, so every K/V tile staged in shared
// memory is reused 16x by the Tensor Core tile and further shared across the 8
// query tokens (8 warps) of the CTA. Optional split-K over the KV range keeps all
// SMs saturated on short prefill chunks at long context (CUDA-Graph safe: the
// split count is a pure function of the caller-provided max_splits and the
// host-known chunk geometry).
//
// KV cache layouts are identical to barbatos_glimmer_ops.h (CONTRACT.md):
//   idx = is_swa ? (pos % kv_cap) : pos
//   entry offset = (idx * n_head_kv + kv_head) * entry_bytes
//     kv_nvfp4 == 0 : entry_bytes = head_dim * 2   (BF16, uint16_t)
//     kv_nvfp4 != 0 : entry_bytes = 72             (head_dim must be 128)
//
// All GPU entry points return int32_t:
//   0   success
//   -1  invalid argument (nothing launched)
//   > 0 cudaError_t from the launch / underlying call

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BARBATOS_GLIMMER_FA2_OK 0
#define BARBATOS_GLIMMER_FA2_ERR_ARG (-1)

// Floats per (row, head, split) partial record in the split-K scratch buffer:
//   o[0..127], m at 128, l at 129, padded to 136 floats (544 B, 8-byte aligned).
#define BARBATOS_GLIMMER_FA2_PARTIAL_FLOATS 136

// Flat multi-row entry point. `q_f32` / `gate_f32` / `out_f32` are
// [rows, n_head, head_dim] FP32 row-major (q is already QK-normed, scaled and
// RoPE'd). `slot_ids` and `positions` are DEVICE int32 arrays of length `rows`;
// `k_ptrs` / `v_ptrs` are DEVICE arrays of device pointers indexed by slot id.
// Rows are grouped into maximal runs of one slot with consecutive positions and
// each run is dispatched to the Tensor Core slot kernel (the host reads the tiny
// slot/position metadata arrays, so this entry point is NOT CUDA-Graph capturable;
// use barbatos_glimmer_fa2_prefill_slot_gate_f32 for graph-safe zero-sync calls).
// Requires head_dim == 128, n_head % n_head_kv == 0, n_head / n_head_kv == 16.
int32_t barbatos_glimmer_fa2_prefill_gate_f32(
    const float* q_f32,          // [rows, n_head, head_dim]
    const float* gate_f32,       // [rows, n_head, head_dim]
    const int32_t* slot_ids,     // [rows] device
    const int32_t* positions,    // [rows] device
    const void* const* k_ptrs,   // [max_slots] device array of device ptrs
    const void* const* v_ptrs,   // [max_slots] device array of device ptrs
    float* out_f32,              // [rows, n_head, head_dim]
    int32_t rows,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

// Direct contiguous single-slot chunk entry point (preferred, zero host sync,
// CUDA-Graph capturable). q_f32 / gate_f32 / out_f32 point at the chunk's first
// row: [q_len, n_head, head_dim] FP32. The chunk covers positions
// pos_start .. pos_start + q_len - 1 of one slot. k_slot_ptr / v_slot_ptr are
// the DEVICE base pointers of that slot's K / V caches (same layout as above).
// Multi-slot prefill is handled by looping over the 1..N contiguous slot
// segments in the caller (offsetting q/gate/out by segment_start * n_head * head_dim).
// Requires head_dim == 128, n_head % n_head_kv == 0, n_head / n_head_kv == 16;
// when is_swa != 0: sliding_window >= 1 and kv_cap >= 1.
int32_t barbatos_glimmer_fa2_prefill_slot_gate_f32(
    const float* q_f32,          // [q_len, n_head, head_dim]
    const float* gate_f32,       // [q_len, n_head, head_dim]
    int32_t slot_id,             // informational (slot already selected by pointers)
    int32_t pos_start,           // position of q row 0
    const void* k_slot_ptr,      // device base ptr of slot K cache
    const void* v_slot_ptr,      // device base ptr of slot V cache
    float* out_f32,              // [q_len, n_head, head_dim]
    int32_t q_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* stream
);

// Split-K variant of the slot entry point: partitions each CTA's KV tile range
// into up to `max_splits` contiguous splits, writes FP32 partial (m, l, o[128])
// records into `partial_scratch`, and launches a merge kernel that combines the
// partials and applies the fused sigmoid gate. The actual split count is a pure
// function of (q_len, n_head_kv, max_splits, pos_start, is_swa, sliding_window)
// so the call is CUDA-Graph capturable. When the selected split count is 1 this
// falls back to the direct kernel and `partial_scratch` may be NULL.
// `partial_scratch` must be 16-byte aligned and sized with
// barbatos_glimmer_fa2_splitk_scratch_bytes(q_len, n_head, max_splits).
int32_t barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
    const float* q_f32,
    const float* gate_f32,
    int32_t slot_id,
    int32_t pos_start,
    const void* k_slot_ptr,
    const void* v_slot_ptr,
    float* out_f32,
    int32_t q_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* partial_scratch,
    int32_t max_splits,
    void* stream
);

// Prewarm dynamic shared-memory attributes on all FA2 verify kernels.
// MUST be called once outside CUDA Graph capture before capturing a graph that
// invokes barbatos_glimmer_fa2_verify_splitk_gate_f32. Idempotent.
int32_t barbatos_glimmer_fa2_prewarm(void);

// CUDA-Graph-capturable device-indirect Tensor Core FA2 split-K for uniform
// contiguous decode/speculative-verify batches: `rows = n_runs * run_len` where
// run `r` covers `run_len` consecutive positions starting at `positions[r*run_len]`
// of slot `slot_ids[r*run_len]`. Reads `slot_ids`, `positions`, `slot_k_ptrs`,
// `slot_v_ptrs` strictly on device so one captured graph handles arbitrary
// positions and slots on replay (e.g., B=1 decode with run_len=1, or DFlash-2
// verify with run_len=K+1). Split count is a pure function of
// (n_runs, run_len, n_head_kv, is_swa, sliding_window, max_splits).
int32_t barbatos_glimmer_fa2_verify_splitk_gate_f32(
    const float* q_f32,              // [n_runs * run_len, n_head, head_dim]
    const float* gate_f32,           // [n_runs * run_len, n_head, head_dim]
    const int32_t* slot_ids,         // [n_runs * run_len] device
    const int32_t* positions,        // [n_runs * run_len] device
    uint64_t const* slot_k_ptrs,     // [max_slots] device array of device ptrs
    uint64_t const* slot_v_ptrs,     // [max_slots] device array of device ptrs
    float* out_f32,                  // [n_runs * run_len, n_head, head_dim]
    int32_t n_runs,
    int32_t run_len,
    int32_t n_head,
    int32_t n_head_kv,
    int32_t head_dim,
    float attn_scale,
    int32_t is_swa,
    int32_t sliding_window,
    int32_t kv_cap,
    int32_t kv_nvfp4,
    void* partial_scratch,
    int32_t max_splits,
    void* stream
);

// Scratch bytes required by barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32:
//   q_len * n_head * max_splits * BARBATOS_GLIMMER_FA2_PARTIAL_FLOATS * 4
// rounded up to 256 bytes. Returns 0 for invalid geometry.
size_t barbatos_glimmer_fa2_splitk_scratch_bytes(
    int32_t q_len,
    int32_t n_head,
    int32_t max_splits
);

#ifdef __cplusplus
}
#endif
