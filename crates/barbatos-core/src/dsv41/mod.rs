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
//!
//! Nothing in this module tree depends on CUDA or on `crate::` items, so it can
//! be included standalone from a `rustc --edition 2021 --test` harness and
//! dropped into `barbatos-core` by adding `pub mod dsv41;` to `lib.rs`.

#![allow(dead_code)]

pub mod engram;
pub mod slots;
pub mod tier_manager;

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
