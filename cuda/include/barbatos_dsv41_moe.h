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
//           loader blob; the stager issues three copies and does not require contiguity).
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

#ifdef __cplusplus
}
#endif
