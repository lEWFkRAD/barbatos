//! DeepSeek-V4.1-Flash-1214 multi-session runtime core modules.
//!
//! Four std-only modules designed for 8 to 16+ concurrent sessions on one
//! RTX PRO 6000 (95.59 GiB VRAM + 62 GiB DDR5 + PCIe 5.0 NVMe `/data`):
//!
//! - [`engram`]: IQ4_NL row dequantization (Basalt 0.6 parity), exact n-gram
//!   hash, prefix-safe per-slot `SlotEngramState`, and a batched B = 1..16
//!   async `O_DIRECT` (buffered fallback) prefetcher with dedicated per-layer
//!   worker threads.
//! - [`slots`]: continuous-batching slot pool with exact FP8 KV accounting,
//!   interactive/background aging, prefix-hash matching and CoW reuse tracking.
//! - [`tier_manager`]: Zipfian hot-expert placement planner, online hit counter
//!   with `expert-profile.bin` save/load, and multi-session batch miss
//!   coalescer with staging-wave planning.
//! - [`weights`]: dense weight upload/conversion (F32, BF16, Q8_0, Q5_K),
//!   routed-expert tier slabs, and the multi-session FP8 KV pool.
//! - [`scratch`]: preallocated device/pinned scratch for a flat `rows <= 256`
//!   multi-session batch.
//! - [`forward`]: the complete 40-layer batched forward pass.
//! - [`executor`]: continuous-batching executor over the slot pool, scratch,
//!   and dual CUDA streams.
//!
//! The first three modules (`engram`, `slots`, `tier_manager`) are std-only and
//! can be included standalone from a `rustc --edition 2021 --test` harness.
//! `weights`, `scratch`, `forward`, and `executor` use `barbatos-cuda-sys` and
//! `barbatos-loader` and are built as part of `barbatos-core`.

#![allow(
    dead_code,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::derivable_impls,
    clippy::identity_op,
    clippy::manual_contains,
    clippy::manual_div_ceil,
    clippy::manual_flatten,
    clippy::manual_is_multiple_of,
    clippy::manual_range_contains,
    clippy::manual_slice_size_calculation,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::redundant_pattern_matching,
    clippy::too_many_arguments,
    clippy::unnecessary_cast,
    clippy::unnecessary_map_or,
    clippy::useless_conversion
)]

pub mod dspark;
pub mod engram;
pub mod executor;
pub mod forward;
pub mod graphs;
pub mod nvfp4_dense;
pub mod scratch;
pub mod slots;
pub mod tier_manager;
pub mod weights;

#[allow(unused_imports)]
pub use dspark::{
    Dsv41DsparkGate, Dsv41DsparkGpu, Dsv41DsparkSidecar, Dsv41SpecVerifyPlan, VerifyCommit,
    DSPARK_AUTO_OFF_SESSIONS, DSPARK_RESERVE_BYTES, DSPARK_WARMUP_ROUNDS,
};
#[allow(unused_imports)]
pub use engram::{
    dequantize_engram_row_iq4_nl, dequantize_iq4_nl_block, dequantize_iq4_nl_row,
    engram_row_bytes, fp16_to_f32, EngramHashParams, EngramPrefetcher,
    EngramPrefetcherConfig, LayerOutput, PrefetchStatsSnapshot, PrefetchTicket,
    SessionStep, SlotEngramSnapshot, SlotEngramState,
};
#[allow(unused_imports)]
pub use slots::{
    default_max_slots_for_context, fp8_kv_bytes_per_session, BatchSelection, PoolStats,
    PrefixMatch, Priority, Slot, SlotPool, SlotPoolConfig, SlotState,
};
#[allow(unused_imports)]
pub use tier_manager::{
    coalesce_step_misses, expected_hit_rate, plan_expert_tier,
    plan_hybrid_hot_iq2xxs_cold_iq1s, ring_slots_for_quant, zipf_weights,
    ExpertHitCounter, ExpertPlacementPlan, ExpertProfile, ExpertQuant, HotExpertSet,
    RouteRequest, StepStagingPlan, StagingWave, TierBudget, TierManager, WaveRequest,
    ZipfParams,
};
#[allow(unused_imports)]
pub use weights::{
    dequantize_dense_to_f32, dequantize_q5_k, dequantize_q5_k_block, dequantize_q8_0,
    f32_to_bf16_bytes, f32_to_q8_0_soa, q5_k_scale_min_k4, widen_bf16_to_f32_bytes,
    Dsv41ExpertPackSummary, Dsv41ExpertSplitPlan, Dsv41KvBaseAddrs, Dsv41KvFormat, Dsv41KvLayout,
    Dsv41KvPoolConfig, Dsv41KvPoolGpu, Dsv41KvPointerTables, Dsv41KvSourceLayout,
    Dsv41LayerTensorNames, Dsv41LayerWeights, Dsv41StagingRing, Dsv41StagingSizing,
    Dsv41Weights, Dsv41WeightsConfig, Q5_K_BLOCK_BYTES, Q5_K_BLOCK_VALUES,
};
#[allow(unused_imports)]
pub use nvfp4_dense::{
    dequant_q8_1_36b_rows, dense_family_byte_savings, e2m1_round, e2m1_to_f32, fp4q_global,
    f32_to_nvfp4_blocks, nvfp4_dequant_matrix, nvfp4_dequant_row, quantize_q8_1_36b_rows,
    ue4m3_round, ue4m3_to_f32, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, NVFP4_DENSE_ENV,
    Q8_1_BLOCK_BYTES, Q8_1_BLOCK_ELEMS,
};
#[allow(unused_imports)]
pub use scratch::{
    check_rc, download_i32_async, fill_pinned_f32, fill_pinned_i32, q8_1_36_bytes, q8_1_bytes,
    read_pinned_i32,
    rope_steps_plain, rope_steps_yarn, upload_f32_async, upload_i32_async, Dsv41SampleParamsGpu,
    Dsv41Scratch, DSV41_CAND_BLOCKS, DSV41_CAND_BLOCK_SIZE, DSV41_ENGRAM_COLS,
    DSV41_ENGRAM_F32_BYTES, DSV41_ENGRAM_ROW_BYTES, DSV41_ENGRAM_ROW_VALUES, DSV41_HC_COEF,
    DSV41_HC_EPS, DSV41_HC_MULT, DSV41_IDX_DIM, DSV41_IDX_HEADS, DSV41_IDX_TOPK, DSV41_MAX_ROWS,
    DSV41_MAX_SLOTS, DSV41_Q8_1_BLOCK_BYTES, DSV41_ROPE_DIMS, DSV41_ROPE_STEPS,
    DSV41_WINDOW_SLOTS, DSV41_DEFAULT_PREFILL_CHUNK, DSV41_MIN_GROUPED_PAIRS,
    DSV41_SAMPLE_CHUNK_ROWS, PREFILL_CHUNK_ENV, parse_prefill_chunk, prefill_chunk_from_env,
    estimated_scratch_bytes,
};
#[allow(unused_imports)]
pub use forward::{
    engram_wait_schedule, forward_batch, forward_batch_with_graph_cache,
    forward_batch_with_prompt_skip, kv_source_index, layer_schedule, logits_row_offset,
    rotate_q_inplace, Dsv41LayerSchedule, Dsv41RopeKind, ForwardBatch, PrefillPromptSkipPolicy,
    PromptSkipStats,
};
#[allow(unused_imports)]
pub use graphs::{
    cuda_graphs_enabled_by_env, graph_key_for_batch, graph_key_for_batch_opts, graphs_allowed,
    parse_cuda_graphs_env, Dsv41GraphCache, Dsv41GraphEntry, Dsv41GraphKey, Dsv41StagedGraphSet,
    DSV41_COMPRESSED_CTX_THRESHOLD, DSV41_CUDA_GRAPHS_ENV, DSV41_GRAPH_MAX_CACHE_ENTRIES,
    DSV41_GRAPH_MAX_ROWS,
};
#[allow(unused_imports)]
pub use executor::{
    dspark_prefill_inject_range, dspark_should_mark_reset, engram_prefix_hash, plan_step_batch,
    profile_flush_due, record_prefix_snapshot, resolve_engram_prefix, sample_row_chunks,
    slot_needs_prefill, stop_reason_for, DSparkPrefillInject, Dsv41BatchRow, Dsv41Executor,
    Dsv41DsparkTelemetry, Dsv41ExecutorConfig, Dsv41PrefixResolution, Dsv41SamplingParams,
    Dsv41SlotOutput, Dsv41SlotRuntime, Dsv41SlotSegment, Dsv41StepBatch, Dsv41StepOutput,
    Dsv41StopReason,
};
