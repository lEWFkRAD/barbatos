// barbatos_dsv41_moe.h - DeepSeek-V4.1-Flash-1214 native IQ MoE + PCIe 5.0 dual-stream expert tiering.
//
// Self-contained CUDA module (no Basalt header dependency) implementing:
//   1. sqrtsoftplus + noaux_tc bias top-6 router (n_expert=384, k=6, routed_scaling_factor=1.5)
//   2. native GGML IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / Q2_K / Q3_K fused Gate+Up+ClampedSwiGLU
//      (swiglu_limit=10.0) and Down MoE kernels at H=5120, I=2304, with independent per-tensor AND
//      per-expert quant type dispatch through the compact Dsv41ExpertDesc table
//   3. dual-stream PCIe 5.0 async expert staging helpers: stream A computes VRAM-resident routed hits
//      immediately while stream B DMA-stages RAM-resident misses into a bounded VRAM ring.
//
// Quant type ids match GGML (AtomicChat / llama.cpp):
//   16 = IQ2_XXS, 17 = IQ2_XS, 19 = IQ1_S, 22 = IQ2_S, 29 = IQ1_M, 10 = Q2_K, 11 = Q3_K.
//
// Geometry assumptions: n_embd and n_ff are multiples of 256 (5120 = 20 superblocks, 2304 = 9).
// Row-major tensor layouts: gate [n_ff, n_embd], up [n_ff, n_embd], down [n_embd, n_ff].

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BARBATOS_DSV41_N_EMBD 5120
#define BARBATOS_DSV41_N_FF 2304
#define BARBATOS_DSV41_N_EXPERT 384
#define BARBATOS_DSV41_TOP_K 6
#define BARBATOS_DSV41_ROUTED_SCALE 1.5f
#define BARBATOS_DSV41_SWIGLU_LIMIT 10.0f
#define BARBATOS_DSV41_DEFAULT_RING_BYTES (64ull * 1024ull * 1024ull)

typedef enum Dsv41QuantType {
    DSV41_QT_IQ2_XXS = 16,
    DSV41_QT_IQ2_XS = 17,
    DSV41_QT_IQ1_S = 19,
    DSV41_QT_IQ2_S = 22,
    DSV41_QT_IQ1_M = 29,
    DSV41_QT_Q2_K = 10,
    DSV41_QT_Q3_K = 11,
} Dsv41QuantType;

// Compact per-expert descriptor (one entry per routed expert, device array passed to kernels).
// tier: 0 = tensors are VRAM resident, ptr_* are device pointers.
//       1 = tensors live in pinned host RAM, ptr_* are pinned host pointers to copy from
//           (ptr_up == ptr_gate + gate_bytes and ptr_down == ptr_up + up_bytes for the contiguous
//           loader blob; the stager coalesces contiguous blobs into one cudaMemcpyAsync and
//           otherwise issues three copies).
// type_gate / type_up / type_down are independent per tensor, so a layer may mix IQ2_XXS and IQ1_S
// experts, or mix gate/up/down quant types within one expert.
typedef struct Dsv41ExpertDesc {
    uint64_t ptr_gate;
    uint64_t ptr_up;
    uint64_t ptr_down;
    int32_t type_gate;
    int32_t type_up;
    int32_t type_down;
    int32_t tier;
} Dsv41ExpertDesc;

// Opaque host-side staging context (ring buffer, LRU table, pinned control arrays, events).
typedef struct Dsv41StagingCtx Dsv41StagingCtx;

// Opaque shared Copy-Engine staging pool. One GPU buffer (e.g. 64 MiB) reused by all
// sequentially executed layers instead of one private ring per layer (reclaims ~1.8 GiB
// of VRAM across 40 layers). Ring slots are tagged with (layer_id, expert_id) so the pool
// is a true cross-layer LRU cache when cold misses are sparse; an expert that hit on
// layer 17 in one decode step still hits on layer 17 in the next step without a DMA.
typedef struct Dsv41SharedRing Dsv41SharedRing;

// Cumulative staging counters for one context. deduped_miss_pairs counts duplicate tier-1
// routed pairs avoided by cross-row batch deduplication: for a batch of `rows` tokens x `k`
// experts, all rows are scanned before any PCIe 5.0 DMA is issued, so an expert selected by
// several concurrent sessions is staged into one ring slot once and reused by every pair.
typedef struct Dsv41StagingStats {
    uint64_t hits;              // ring LRU hits (no DMA)
    uint64_t copies;            // unique expert DMA copies issued
    uint64_t evictions;         // ring slots evicted
    uint64_t waves;             // staging/compute waves issued
    uint64_t deduped_miss_pairs;// duplicate tier-1 pairs collapsed onto one staged copy
} Dsv41StagingStats;

// ---- Geometry / size helpers ----
// Block size in bytes of one 256-value superblock of a supported quant type; 0 if unsupported.
int32_t dsv41_quant_block_bytes(int32_t type);
// Bytes of a [rows, cols] tensor stored as `type` (cols must be a multiple of 256).
int32_t dsv41_expert_tensor_bytes(int32_t type, int32_t rows, int32_t cols, uint64_t* out_bytes);
// Total blob bytes of an expert (gate + up + down) from a descriptor.
int32_t dsv41_expert_blob_bytes(const Dsv41ExpertDesc* desc, int32_t n_embd, int32_t n_ff, uint64_t* out_bytes);
// Scratch byte sizes for a forward call with `rows` tokens and top-k `k`.
int32_t dsv41_scratch_bytes(int32_t rows, int32_t k, int32_t n_embd, int32_t n_ff,
                            uint64_t* out_xq_bytes, uint64_t* out_hq_bytes, uint64_t* out_h_bytes);

// ---- 1. Router ----
// logits[rows, n_expert] -> out_ids[rows, k], out_weights[rows, k].
// scoring_func = sqrtsoftplus: score = sqrt(softplus(x)); noaux_tc: selection uses
// score + bias (bias optional), while the k chosen weights are the unbiased scores normalized to
// sum 1 and then multiplied by routed_scale (1.5). Supports n_expert multiple of 32, <= 512, k <= 16.
int32_t dsv41_moe_route_sqrtsoftplus(
    const float* logits,
    const float* bias,          // [n_expert] or NULL
    int32_t* out_ids,           // [rows, k]
    float* out_weights,         // [rows, k]
    int32_t rows,
    int32_t n_expert,
    int32_t k,
    float routed_scale,
    void* stream
);

// ---- 2. Native IQ MoE forward (single stream) ----
// x_f32[rows, n_embd]; descs[n_expert] device array; expert_ids[rows*k]; expert_weights[rows*k].
// h_scratch: [rows*k, n_ff] float; xq_scratch: [rows, n_embd/32] block_q8_1;
// hq_scratch: [rows*k, n_ff/32] block_q8_1; out_f32: [rows, n_embd] (overwritten, zeroed internally).
// Quant type is resolved per expert and per tensor (gate, up, down independently) from descs.
int32_t dsv41_moe_forward(
    const float* x_f32,
    const Dsv41ExpertDesc* descs,
    const int32_t* expert_ids,
    const float* expert_weights,
    float* h_scratch,
    void* xq_scratch,
    void* hq_scratch,
    float* out_f32,
    int32_t rows,
    int32_t n_embd,
    int32_t n_ff,
    int32_t k,
    float swiglu_limit,
    void* stream
);

// ---- 3. Dual-stream PCIe 5.0 expert staging ----
// Create a staging context for one layer. descs_host must be the host mirror of the device
// descriptor array (used for tier flags, quant types and blob sizes). ring_bytes = 0 selects
// BARBATOS_DSV41_DEFAULT_RING_BYTES (64 MiB). The ring slot size is the largest expert blob in
// descs_host rounded up to 256 bytes; num_slots = ring_bytes / slot_bytes.
int32_t dsv41_staging_create(
    Dsv41StagingCtx** out_ctx,
    const Dsv41ExpertDesc* descs_host,
    int32_t n_expert,
    int32_t n_embd,
    int32_t n_ff,
    uint64_t ring_bytes
);
int32_t dsv41_staging_destroy(Dsv41StagingCtx* ctx);
// Create a shared staging ring (one cudaMalloc of `ring_bytes`; 0 selects the 64 MiB default).
int32_t dsv41_shared_ring_create(Dsv41SharedRing** out_ring, uint64_t ring_bytes);
int32_t dsv41_shared_ring_destroy(Dsv41SharedRing* ring);
uint64_t dsv41_shared_ring_bytes(const Dsv41SharedRing* ring);
uint64_t dsv41_shared_ring_slot_bytes(const Dsv41SharedRing* ring);
int32_t dsv41_shared_ring_num_slots(const Dsv41SharedRing* ring);
// Create a per-layer staging context that reuses a shared ring instead of allocating its own
// VRAM. The slot stride is fixed by the largest expert blob seen on the first attach (rounded
// up to 256 bytes); a later layer whose largest blob exceeds that stride is rejected.
// Slots are tagged (layer_id, expert_id) in the shared LRU directory. The shared ring must
// outlive every context attached to it.
int32_t dsv41_staging_create_shared(
    Dsv41StagingCtx** out_ctx,
    const Dsv41ExpertDesc* descs_host,
    int32_t n_expert,
    int32_t n_embd,
    int32_t n_ff,
    Dsv41SharedRing* shared_ring,
    uint32_t layer_id
);
// Alias for dsv41_staging_create_shared.
int32_t dsv41_staging_create_with_shared_ring(
    Dsv41StagingCtx** out_ctx,
    const Dsv41ExpertDesc* descs_host,
    int32_t n_expert,
    int32_t n_embd,
    int32_t n_ff,
    Dsv41SharedRing* shared_ring,
    uint32_t layer_id
);
uint64_t dsv41_staging_slot_bytes(const Dsv41StagingCtx* ctx);
int32_t dsv41_staging_num_slots(const Dsv41StagingCtx* ctx);
int32_t dsv41_staging_stats(
    const Dsv41StagingCtx* ctx,
    uint64_t* out_hits,       // ring LRU hits (no DMA)
    uint64_t* out_copies,     // unique expert DMA copies issued
    uint64_t* out_evictions,  // ring slots evicted
    uint64_t* out_waves
);
// Structured variant of dsv41_staging_stats, including deduped_miss_pairs.
int32_t dsv41_staging_stats_ex(
    const Dsv41StagingCtx* ctx,
    Dsv41StagingStats* out_stats
);
// Reset the LRU table (all slots empty) without freeing the ring.
int32_t dsv41_staging_reset_lru(Dsv41StagingCtx* ctx);

// Tiered forward (continuous-batch multi-session aware, rows = 1..64, k up to 16):
//   stream A: zero out, quantize x, then immediately computes VRAM-resident routed hits (tier 0).
//   stream B: cudaMemcpyAsync stages RAM-resident misses (tier 1) from pinned host pointers into
//             the bounded ring, then computes misses on the SMs; waves of <= num_slots experts
//             handle overflow and LRU evicts the least recently used slot.
//   Batch dedup: all rows*k routed pairs are collected on the host before any DMA is issued.
//             Unique tier-1 expert ids are staged exactly once across the whole batch, and every
//             pair that routes to that expert (e.g. four concurrent sessions all selecting RAM
//             expert #312) shares the one ring slot and one DMA copy. Duplicate tier-1 pairs
//             collapsed this way are reported as Dsv41StagingStats.deduped_miss_pairs.
// expert_ids_dev is a small device array D2H copied internally so the host can issue the
// per-expert DMAs; expert_weights_dev stays on device and is read directly by the down kernel.
// At the end stream A waits on an event recorded after the
// last stream B kernel, so out_f32 is complete for work queued on stream A after this call.
// Tier 1 host pointers must point to pinned host memory (cudaHostAlloc / loader pinned staging).
// descs_dev must match ctx's descs_host tier/type fields; the streaming kernels read descs_dev for
// resident hits and type metadata, and use per-expert ring overrides for misses.
// Host-side control buffers (routing ids, pair lists, override table, grouped expert arrays)
// are persistent cudaMallocHost pinned memory owned by ctx, so no pageable std::vector copy
// introduces a hidden host synchronization. Contiguous cold-expert blobs are coalesced into
// one cudaMemcpyAsync. Waves/resident sets with more than 6 routed pairs dispatch through the
// expert-grouped IQ kernels (gate/up/swiglu and down) with exact grid.y = n_unique, reading
// each expert's weights once per tile of up to 8 pairs; <= 6 pairs keeps the flat fast path.
int32_t dsv41_moe_forward_tiered(
    Dsv41StagingCtx* ctx,
    const float* x_f32,
    const Dsv41ExpertDesc* descs_dev,
    const int32_t* expert_ids_dev,
    const float* expert_weights_dev,
    float* h_scratch,
    void* xq_scratch,
    void* hq_scratch,
    float* out_f32,
    int32_t rows,
    int32_t k,
    int32_t n_embd,
    int32_t n_ff,
    float swiglu_limit,
    void* stream_a,
    void* stream_b
);

// ---- 4. UVA mapped-pinned host memory helpers ----
// Resolve the device-accessible alias of an existing pinned/mapped host allocation with
// cudaHostGetDevicePointer. Used to populate Tier-1 expert descriptor pointers with UVA
// device addresses so the grouped kernels read host RAM directly without a staging copy.
int32_t dsv41_host_get_device_ptr(void** out_dev_ptr, void* host_ptr);
// Allocate `bytes` of pinned, device-mapped host memory (cudaHostAllocMapped) and return both
// the host pointer (for DMA-free CPU access and cudaFreeHost) and its UVA device alias.
int32_t dsv41_malloc_mapped_pinned(void** out_host_ptr, void** out_dev_ptr, size_t bytes);
// Free a pinned host allocation produced by dsv41_malloc_mapped_pinned (or cudaHostAlloc).
void dsv41_free_pinned(void* host_ptr);

// ---- 5. Rung-1 zero-sync expert-grouped MoE ----
// Persistent device scratch shared by all 40 layers: expert-grouping arrays (unique ids,
// group offsets, sorted pairs, n_unique) plus an optional cold-expert-read counter.
// Allocated once per executor; tiny (~16 KiB + padding for max_pairs up to 2048).
typedef struct Dsv41GroupedWorkspace Dsv41GroupedWorkspace;

// Create the persistent grouped workspace. max_pairs must cover rows * k (e.g. 256 * 6 = 1536;
// <= 0 selects 2048). n_expert must be 1..384. The cold expert read counter starts at zero.
int32_t dsv41_grouped_ws_create(
    Dsv41GroupedWorkspace** out_ws,
    int32_t max_pairs,
    int32_t n_expert
);
int32_t dsv41_grouped_ws_destroy(Dsv41GroupedWorkspace* ws);
// Device pointer to the cumulative uint64 counter of unique Tier-1 experts touched. Telemetry
// can copy it out later; it is never read on the host by dsv41_moe_forward_grouped.
uint64_t* dsv41_grouped_ws_cold_reads_dev_ptr(const Dsv41GroupedWorkspace* ws);
// Asynchronously reset the cold expert read counter on `stream`.
int32_t dsv41_grouped_ws_reset_cold_reads(Dsv41GroupedWorkspace* ws, void* stream);

// Zero-host-sync, expert-grouped MoE forward (CUDA-graph compatible, single stream):
//   - dsv41_group_pairs_kernel buckets all rows*k routed pairs by expert on device (1 block,
//     384 shared-memory bins): unique_exp_ids[n_unique], group_offsets[n_unique+1],
//     sorted_pairs[rows*k], n_unique.
//   - Grouped gate+up+swiglu and down kernels assign one CTA to each (j_tile, unique_expert)
//     and process all pairs sharing that expert in tiles of G <= 8, reading and dequantizing
//     each IQ weight block once per tile (reused across all G token inputs in registers).
//     grid.y = n_expert for CUDA-graph safety in this UVA path (the staged path launches with
//     exact grid.y = n_unique because the host already knows the wave's unique expert count).
//   - Descriptor pointers may target Tier-0 VRAM or Tier-1 UVA-mapped pinned host RAM
//     (pointers from dsv41_host_get_device_ptr / dsv41_malloc_mapped_pinned); no staging ring,
//     no copies, no cudaStreamSynchronize, no host round-trips.
//   - out_f32 is zeroed internally; accumulation uses atomicAdd within this single stream.
// xq_scratch: [rows, n_embd/32] block_q8_1; hq_scratch: [rows*k, n_ff/32] block_q8_1;
// h_scratch: [rows*k, n_ff] float; out_f32: [rows, n_embd] float.
// tc_iq=1 only for pure prefill on matching sm_120a; otherwise pass 0.
int32_t dsv41_moe_forward_grouped(
    Dsv41GroupedWorkspace* ws,
    const float* x_f32,
    const Dsv41ExpertDesc* descs_dev,
    const int32_t* expert_ids_dev,
    const float* expert_weights_dev,
    float* h_scratch,
    void* xq_scratch,
    void* hq_scratch,
    float* out_f32,
    int32_t rows,
    int32_t k,
    int32_t n_embd,
    int32_t n_ff,
    float swiglu_limit,
    void* stream, int tc_iq
);

#ifdef __cplusplus
}
#endif
