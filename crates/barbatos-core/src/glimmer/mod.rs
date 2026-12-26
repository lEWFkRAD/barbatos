//! Muse Glimmer 1.5 30B NVFP4 multi-session runtime core for Barbatos.
//!
//! Dense 52-layer Gemma2-derived decoder (`hidden = 6656`, `inter = 19968`,
//! `vocab = 202048`, `32 Q / 2 KV`, `head_dim = 128`) with a hybrid attention
//! pattern (39 sliding-window-2048 layers + 13 global NoPE layers), gated
//! attention output, sandwich RMSNorm with pre-shifted `1 + w` weights,
//! weightless QK-norm + NEOX RoPE with `q *= 3.87`, logits softcapping at 20.0,
//! and optional runtime rank-1/2 abliteration.
//!
//! Modules (all owned by the core-engine lane):
//!
//! * [`weights`]: [`GlimmerGeometry`] (parsed from `meta.geometry`) and
//!   [`GlimmerWeights`], which uploads every dense tensor of all 52 layers +
//!   token embedding + final norm + untied LM head directly to VRAM. Fuses
//!   `[q, k, v, attn_gate]` into one `qkvg_proj` `[8704, 6656]` NVFP4 matrix
//!   and `[ffn_gate, ffn_up]` into one `gate_up_proj` `[39936, 6656]` matrix
//!   whenever their `weight_scale_2` values match (which Meta's
//!   `qat_quantization_spec.json` guarantees), with a split fallback when they
//!   differ. Runtime ablation vectors load when `ablation_rank > 0` and
//!   `BARBATOS_GLIMMER_DISABLE_ABLATION` is unset.
//! * [`kv_pool`]: [`GlimmerKvPoolGpu`], the hybrid KV pool: per-slot SWA BF16
//!   rings of capacity `swa_cap >= sliding_window + max_batch_rows` (4096 by
//!   default) for the 39 SWA layers and per-slot `[max_ctx]` global caches
//!   (QAD unit-scale NVFP4 144 B/tok/side by default, BF16 via
//!   `BARBATOS_GLIMMER_KV_BF16=1`) for the 13 global layers, plus pre-built
//!   `[n_layers][max_slots]` device pointer tables for graph replay and
//!   prefix-copy support.
//! * [`scratch`]: [`GlimmerScratch`], the preallocated device/pinned buffers
//!   for a flat batch `rows <= 2048` and `max_slots` sample rows, the
//!   `estimated_vram_bytes` planner, and the lazy 5-layer DFlash-2 tap buffer.
//! * [`forward`]: the full 52-layer forward pass, fused-weight QKVG / gate-up
//!   execution, sample-row compaction (LM head cost only on rows that need
//!   logits), and CUDA graph capture/replay.
//! * [`graphs`]: [`GlimmerGraphKey`], [`GlimmerGraphFlags`],
//!   [`GlimmerGraphCache`] (bounded LRU) and the graph env gate.
//! * [`executor`]: [`GlimmerExecutor`], [`GlimmerSlotPool`],
//!   [`GlimmerSamplingParams`], [`GlimmerStopConfig`], continuous batching
//!   with chunked prefill, prefix-cache reuse, seeded sampling, and
//!   `<|eot|>` vs `<|eom|>` stop semantics.
//!
//! ## DFlash-2 tap hook (for the drafter lane)
//!
//! `forward::GLIMMER_TAP_LAYER_IDS = [1, 13, 25, 37, 49]`;
//! [`scratch::GlimmerScratch::tap_out`] is an optional `[5][max_rows][n_embd]`
//! f32 buffer allocated by `ensure_taps()`. When present, the forward pass
//! copies the post-layer residual stream of each tap layer into its slice after
//! the layer's FFN post-norm, in order. Enable with
//! `GlimmerExecutorConfig { capture_taps: true, .. }`.

#![allow(
    dead_code,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::derivable_impls,
    clippy::manual_div_ceil,
    clippy::manual_flatten,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::unnecessary_cast,
    clippy::useless_conversion
)]

pub mod dflash2;
pub mod executor;
pub mod forward;
pub mod graphs;
pub mod kv_pool;
pub mod scratch;
mod upload;
pub mod weights;

#[allow(unused_imports)]
pub use weights::{
    ablation_disabled_by_env, glimmer_geometry_from_pack, glimmer_meta_json,
    glimmer_mlp_input_scales_from_meta, glimmer_nvfp4_scales_from_meta, nvfp4_matrix_bytes,
    nvfp4_row_bytes, GlimmerAblation, GlimmerGeometry, GlimmerLayerWeights, GlimmerProjection,
    GlimmerWeights, GlimmerWeightsConfig, GATE_UP_PART_GATE, GATE_UP_PART_UP, GIB,
    GLIMMER_ABLATION_MAX_RANK, GLIMMER_DISABLE_ABLATION_ENV, GLIMMER_GATE_DIM,
    GLIMMER_GATE_UP_DIM, GLIMMER_HEAD_DIM, GLIMMER_KV_DIM, GLIMMER_N_EMBD, GLIMMER_N_FF,
    GLIMMER_N_GLOBAL, GLIMMER_N_HEAD, GLIMMER_N_HEAD_KV, GLIMMER_N_LAYERS, GLIMMER_N_SWA,
    GLIMMER_N_VOCAB, GLIMMER_NVFP4_BLOCK_BYTES, GLIMMER_NVFP4_BLOCK_ELEMS, GLIMMER_NVFP4_TYPE_ID,
    GLIMMER_Q_DIM, GLIMMER_QKVG_DIM, GLIMMER_SLIDING_WINDOW, QKVG_PART_GATE, QKVG_PART_K,
    QKVG_PART_Q, QKVG_PART_V,
};
#[allow(unused_imports)]
pub use kv_pool::{
    build_kv_pointer_tables, ring_ranges_for, ring_slot, swa_cap_for, validate_swa_ring_invariant,
    GlimmerKvBaseAddrs, GlimmerKvFormat, GlimmerKvLayout, GlimmerKvPointerTables,
    GlimmerKvPoolConfig, GlimmerKvPoolGpu, GLIMMER_KV_BF16_ENV, GLIMMER_KV_BF16_BYTES_PER_HEAD,
    GLIMMER_KV_NVFP4_BYTES_PER_HEAD, GLIMMER_SWA_MIN_CAP,
};
#[allow(unused_imports)]
pub use scratch::{
    check_rc, download_i32_async, estimated_vram_bytes, fill_pinned_i32, meta_i32_bytes,
    nvfp4_scratch_for, parse_prefill_chunk, prefill_chunk_from_env, q8_1_bytes, read_pinned_i32,
    scratch_sizes, upload_f32_async, upload_i32_async, GlimmerSampleParamsGpu, GlimmerScratch,
    GlimmerScratchSizes, GLIMMER_DEFAULT_PREFILL_CHUNK, GLIMMER_GRAPH_MAX_ROWS, GLIMMER_MAX_LORA_RANK,
    GLIMMER_MAX_ROWS, GLIMMER_MAX_SLOTS, GLIMMER_MAX_SLOTS_LIMIT, GLIMMER_PREFILL_CHUNK_ENV,
    GLIMMER_SAMPLE_CHUNK_ROWS, GLIMMER_SAMPLE_PARAMS_BYTES, GLIMMER_TAP_COUNT,
};
#[allow(unused_imports)]
pub use forward::{
    decode_batch_from_slices, forward_batch, forward_batch_with_graph_cache,
    forward_batch_with_graph_cache_overlay, forward_batch_with_graph_cache_vision_overlay,
    forward_batch_with_vision_overlay, graph_flags, logits_row_offset, tap_index_for_layer,
    ForwardBatch, GlimmerSampleMode, GLIMMER_TAP_LAYER_IDS,
};
#[allow(unused_imports)]
pub use graphs::{
    cuda_graphs_enabled_by_env, graph_key_for_batch, graph_key_for_batch_with_overlay,
    graphs_allowed, parse_cuda_graphs_env, sample_params_bytes, GlimmerGraphCache,
    GlimmerGraphFlags, GlimmerGraphKey, GLIMMER_CUDA_GRAPHS_ENV, GLIMMER_GRAPH_MAX_CACHE_ENTRIES,
};
#[allow(unused_imports)]
pub use executor::{
    common_prefix_len, commit_step, plan_prefix_admit_vision_df2_overlay, plan_step_batch,
    prefix_hash, prefix_hash_with_overlay, stop_reason_for, GlimmerBatchRow, GlimmerExecutor,
    GlimmerExecutorConfig, GlimmerPoolStats, GlimmerPrefixMatch, GlimmerSamplingParams,
    GlimmerSlotOutput, GlimmerSlotPool, GlimmerSlotRequest, GlimmerSlotRuntime, GlimmerSlotState,
    GlimmerStepBatch, GlimmerStepOutput, GlimmerStopConfig, GlimmerStopReason,
    GLIMMER_DEFAULT_MAX_NEW_TOKENS, GLIMMER_MIN_PREFIX_REUSE,
};
