//! Looped Qwen4-35B-A3B (`arch = "qwen4_moe"`) native GPU executor and serving runtime.
//!
//! Organized into clean domain submodules:
//! - Executor: `sampling`, `slot`, `scratch`, `graphs`, `forward`, `speculative`
//! - Runtime: `loop_guard`, `runtime`, `scheduler`, `tir_runner`, `generate`

pub mod draft_controller;
pub mod forward;
pub mod generate;
pub mod grammar;
pub mod graphs;
pub(crate) mod graph_probe;
pub mod loop_guard;
pub mod lookup_index;
#[cfg(target_os = "linux")]
mod packed_execute;
pub(crate) mod packed_verify;
pub mod prefix_pool;
pub mod rejection;
pub mod runtime;
pub mod sampling;
pub mod scheduler;
pub mod scratch;
pub mod slot;
pub mod spec_trait;
pub mod speculative;
pub mod tir_runner;
mod verify_dispatch;
mod verify_fast;
pub(crate) mod nvfp4_dense;
pub mod vision;
pub mod vision_preprocess;
pub mod vision_splice;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{CudaGraphExec, CudaStream, DeviceBuf};

use crate::qwen4_dflash2::{Qwen4Dflash2Runtime, Qwen4Dflash2Weights};
use crate::qwen4_weights::Qwen4Weights;

pub use generate::{Qwen4TokenLogprob, Qwen4TopLogprob};
pub use grammar::{JsonGrammarState, ResponseFormatSpec, VocabGrammarIndex};
pub use graphs::Qwen4GraphConfigKey;
pub use lookup_index::PromptLookupIndex;
pub use prefix_pool::{PrefixCheckpoint, PrefixCheckpointPool};
pub use rejection::DraftTokenDist;
pub use sampling::Qwen4SamplingParams;
pub use verify_fast::SpecFlagsSnapshot;
pub use scratch::compute_ple_row_ids;
pub use slot::{
    KvQuant, Qwen4LoopConfig, Qwen4LoopFingerprint, Qwen4RecurrentSnap, Qwen4SlotStateGpu,
    Qwen4SpecSlotState, TopKLogitSummary,
};
pub use spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod, SpecTapRequest};
pub use speculative::Qwen4SpecStepResult;

use scratch::{Qwen4BatchSpecBuf, Qwen4Scratch, Qwen4SpecSnapBuf, Qwen4TreeSpecBuf};
use slot::ACTIVE_QWEN4_LOOP_FP;

pub const QWEN4_MAX_EXEC_ROWS: usize = 2048;
/// Max QSA compressed indexer blocks supported by `qwen4_qsa.cu` (`QSA_MAX_IDX_BLOCKS = 131072` -> 524,288 tokens).
pub const QWEN4_QSA_MAX_IDX_BLOCKS: usize = 131_072;
/// Max concurrent lanes supported by Qwen4 continuous batching (`1 <= B <= 24`).
pub const QWEN4_MAX_BATCH_DECODE: usize = 24;
/// Opt-in 64-lane continuous-batch decode width (`BARBATOS_QWEN4_BATCH64=1`, Linux only).
pub const QWEN4_MAX_BATCH_DECODE_64: usize = 64;
/// Opt-in 128-lane continuous-batch decode width (`BARBATOS_QWEN4_BATCH128=1`, Linux only).
pub const QWEN4_MAX_BATCH_DECODE_128: usize = 128;
/// Upper bound for stack-allocated batch decode arrays across scheduler & graph paths.
pub const QWEN4_MAX_BATCH_DECODE_CAP: usize = QWEN4_MAX_BATCH_DECODE_128;
/// Default maximum concurrent lane pool size (`BARBATOS_QWEN4_SLOTS64=1` / `BATCH64=1` -> 64,
/// `BARBATOS_QWEN4_SLOTS128=1` / `BATCH128=1` -> 128).
pub const QWEN4_MAX_SLOTS: usize = 32;
/// Default batched verifier width. Also defines the original packed scratch budget.
pub const QWEN4_BATCH_SPEC_MAX_B: usize = 6;
/// Wide mode alone keeps the qualified 12-lane / 24-row policy.
pub const QWEN4_BATCH_SPEC_MAX_B_WIDE: usize = 12;
/// Additional opt-in: 13..=16 only, one draft and one anchor per lane.
pub const QWEN4_BATCH_SPEC_MAX_B_EXTENDED: usize = 16;
/// Opt-in 24-lane batched verification (`BARBATOS_QWEN4_SPEC24=1`, requires `WIDE_SPEC_BATCH=1` + `SPEC16=1`):
/// B=17..=24 at K=2 (48 verify rows, routed to verified MOD-428 64-row CUDA kernels).
pub const QWEN4_BATCH_SPEC_MAX_B_SPEC24: usize = 24;
/// Maximum batched speculative verify block length (`1` anchor + up to `7` drafts when K8 is enabled).
pub const QWEN4_BATCH_SPEC_MAX_K: usize = 8;
/// Legacy batched speculative verify block length (`BARBATOS_QWEN4_BATCH_SPEC_K8=0`).
pub const QWEN4_BATCH_SPEC_MAX_K_LEGACY: usize = 4;
pub const QWEN4_BATCH_SPEC_MAX_ROWS: usize = 24;
const EXTENDED_VERIFY_ROWS: usize = 2 * QWEN4_BATCH_SPEC_MAX_B_EXTENDED;
const SPEC24_VERIFY_ROWS: usize = 2 * QWEN4_BATCH_SPEC_MAX_B_SPEC24;
// Recurrent snapshots store intermediate positions only, not the final state.
// Legacy: B=6, K=4 -> 18. K8 (24-row budget): B=3, K=8 -> 21. K8 (32-row budget): B=4, K=8 -> 28.
pub(super) const QWEN4_BATCH_SPEC_MAX_SNAPS_LEGACY: usize =
    QWEN4_BATCH_SPEC_MAX_B * (QWEN4_BATCH_SPEC_MAX_K_LEGACY - 1);
pub(super) const QWEN4_BATCH_SPEC_MAX_SNAPS_K8_24R: usize =
    3 * (QWEN4_BATCH_SPEC_MAX_K - 1);
pub(super) const QWEN4_BATCH_SPEC_MAX_SNAPS: usize =
    4 * (QWEN4_BATCH_SPEC_MAX_K - 1);
const _: () = assert!(QWEN4_BATCH_SPEC_MAX_B_WIDE * 2 <= QWEN4_BATCH_SPEC_MAX_ROWS);
const _: () = assert!(QWEN4_BATCH_SPEC_MAX_B_EXTENDED <= QWEN4_BATCH_SPEC_MAX_SNAPS_LEGACY);
const _: () = assert!(QWEN4_BATCH_SPEC_MAX_SNAPS == 28);
const _: () = assert!(QWEN4_BATCH_SPEC_MAX_B_EXTENDED <= QWEN4_MAX_BATCH_DECODE);
const _: () = assert!(QWEN4_BATCH_SPEC_MAX_B_SPEC24 <= QWEN4_MAX_BATCH_DECODE);
const _: () = assert!(SPEC24_VERIFY_ROWS <= QWEN4_MAX_BATCH_DECODE_64);

pub fn qwen4_batch_spec_max_b_for(wide: bool) -> usize {
    if wide { QWEN4_BATCH_SPEC_MAX_B_WIDE } else { QWEN4_BATCH_SPEC_MAX_B }
}

fn spec_lane_cap(wide: bool, extended: bool, spec24: bool) -> usize {
    if wide && extended && spec24 {
        QWEN4_BATCH_SPEC_MAX_B_SPEC24
    } else if wide && extended {
        QWEN4_BATCH_SPEC_MAX_B_EXTENDED
    } else {
        qwen4_batch_spec_max_b_for(wide)
    }
}

/// Latch flags together before allocating scratch. A numeric cap alone must never open
/// an unallocated shape, nor can SPEC16/SPEC24 enable lower opt-in tiers.
pub fn qwen4_batch_spec_max_b() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| spec_lane_cap(
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_WIDE_SPEC_BATCH").as_deref() == Ok("1"),
        std::env::var("BARBATOS_QWEN4_SPEC16").as_deref() == Ok("1"),
        std::env::var("BARBATOS_QWEN4_SPEC24").as_deref() == Ok("1"),
    ))
}

/// Opt-in fused piggyback prefill + DFlash2 speculative verify (`BARBATOS_QWEN4_MIXED_SPEC=1`,
/// Linux only). Default `false` keeps Case A piggyback on the existing `K=1` mixed path.
pub fn qwen4_mixed_spec_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_MIXED_SPEC").as_deref() == Ok("1")
    })
}

/// Runtime toggle for CUDA-Graphed Bucketed Piggyback (`M = P + B ∈ {128, 256}`, Linux CUDA only).
/// Default `true` on Linux CUDA (`BARBATOS_QWEN4_GRAPH_PIGGYBACK=0` or `false` to disable).
#[inline]
pub fn qwen4_graph_piggyback_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_GRAPH_PIGGYBACK")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
    })
}

/// Opt-out flag lifting `B=2..=6` batched speculation from `K=4` up to `K=5..=8`
/// (`BARBATOS_QWEN4_BATCH_SPEC_K8=0` to disable). Default ON on Linux CUDA.
#[inline]
pub fn qwen4_batch_spec_k8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_BATCH_SPEC_K8")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
    })
}

/// Whether 32-row verify kernels (`SinglePass32`) are available on Linux CUDA
/// (via `BARBATOS_QWEN4_VERIFY_*32=1` or `SPEC16`/`SPEC24`).
#[inline]
pub(crate) fn qwen4_verify32_available() -> bool {
    static AVAIL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAIL.get_or_init(|| {
        cfg!(target_os = "linux")
            && (verify_fast::Paths::configured().has_verify32()
                || qwen4_batch_spec_max_b() >= QWEN4_BATCH_SPEC_MAX_B_EXTENDED)
    })
}

#[inline]
pub(crate) fn batch_spec_max_k_for(k8: bool) -> usize {
    if k8 {
        QWEN4_BATCH_SPEC_MAX_K
    } else {
        QWEN4_BATCH_SPEC_MAX_K_LEGACY
    }
}

#[inline]
pub fn qwen4_batch_spec_max_k() -> usize {
    batch_spec_max_k_for(qwen4_batch_spec_k8_enabled())
}

pub(crate) fn verify_row_capacity_for(max_b: usize, k8: bool, verify32: bool) -> usize {
    if max_b > QWEN4_BATCH_SPEC_MAX_B_EXTENDED {
        SPEC24_VERIFY_ROWS
    } else if max_b > QWEN4_BATCH_SPEC_MAX_B_WIDE || (k8 && verify32) {
        EXTENDED_VERIFY_ROWS
    } else {
        QWEN4_BATCH_SPEC_MAX_ROWS
    }
}

pub(super) fn verify_row_capacity(max_b: usize) -> usize {
    verify_row_capacity_for(max_b, qwen4_batch_spec_k8_enabled(), qwen4_verify32_available())
}

pub(crate) fn verify_snap_capacity_for(max_b: usize, k8: bool, verify32: bool) -> usize {
    if k8 && verify32 {
        QWEN4_BATCH_SPEC_MAX_SNAPS
    } else if max_b > QWEN4_BATCH_SPEC_MAX_B_EXTENDED {
        QWEN4_BATCH_SPEC_MAX_B_SPEC24
    } else if k8 {
        QWEN4_BATCH_SPEC_MAX_SNAPS_K8_24R
    } else {
        QWEN4_BATCH_SPEC_MAX_SNAPS_LEGACY
    }
}

pub(super) fn verify_snap_capacity(max_b: usize) -> usize {
    verify_snap_capacity_for(max_b, qwen4_batch_spec_k8_enabled(), qwen4_verify32_available())
}

#[inline]
pub(crate) fn qwen4_max_batch_decode_for(on_linux: bool, batch64: bool, batch128: bool) -> usize {
    if on_linux && batch128 {
        QWEN4_MAX_BATCH_DECODE_128
    } else if on_linux && batch64 {
        QWEN4_MAX_BATCH_DECODE_64
    } else {
        QWEN4_MAX_BATCH_DECODE
    }
}

/// Opt-in wide continuous batch decode (`BARBATOS_QWEN4_BATCH64=1` -> 64,
/// `BARBATOS_QWEN4_BATCH128=1` -> 128, Linux CUDA only).
/// Default `24` preserves the exact allocated scratch sizes and kernel dispatch.
/// Latched once so scratch sizing, slot clamping, graph caches and kernel routing agree.
pub fn qwen4_max_batch_decode() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        qwen4_max_batch_decode_for(
            cfg!(target_os = "linux"),
            std::env::var("BARBATOS_QWEN4_BATCH64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_BATCH128").as_deref() == Ok("1"),
        )
    })
}

#[inline]
pub(crate) fn qwen4_max_slots_for(
    batch64: bool,
    slots64: bool,
    batch128: bool,
    slots128: bool,
) -> usize {
    if batch128 || slots128 {
        QWEN4_MAX_BATCH_DECODE_128
    } else if batch64 || slots64 {
        QWEN4_MAX_BATCH_DECODE_64
    } else {
        QWEN4_MAX_SLOTS
    }
}

/// Maximum concurrent lane pool size (`BARBATOS_QWEN4_BATCH128=1` or
/// `BARBATOS_QWEN4_SLOTS128=1` -> 128; `BARBATOS_QWEN4_BATCH64=1` or
/// `BARBATOS_QWEN4_SLOTS64=1` -> 64; else 32). Latched once before slot allocation.
pub fn qwen4_max_slots() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        qwen4_max_slots_for(
            std::env::var("BARBATOS_QWEN4_BATCH64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_SLOTS64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_BATCH128").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_SLOTS128").as_deref() == Ok("1"),
        )
    })
}

/// Opt-in FP16 GDN recurrent-state storage (`BARBATOS_QWEN4_GDN_STATE_FP16=1`, Linux only).
/// Default `false` preserves the exact FP32 state layout and kernel path (zero VRAM/behavior change).
/// Latched once so slot allocation, snapshot sizing and kernel dispatch always agree.
pub fn qwen4_gdn_state_fp16() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_GDN_STATE_FP16").as_deref() == Ok("1")
    })
}

/// Opt-in Blackwell NVFP4 dense weights (`BARBATOS_QWEN4_NVFP4_DENSE=1`, Linux only).
/// Default `false` keeps the exact Q8_0 SoA load path and VRAM footprint.
/// Latched once so weight loading and forward dispatch always agree.
pub fn qwen4_nvfp4_dense() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_NVFP4_DENSE").as_deref() == Ok("1")
    })
}

/// Opt-in NVFP4 LM head (`BARBATOS_QWEN4_NVFP4_LM_HEAD=1`, Linux only), independent
/// of `qwen4_nvfp4_dense()` so the LM head can be A/B tested on its own.
pub fn qwen4_nvfp4_dense_lm_head() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_NVFP4_LM_HEAD").as_deref() == Ok("1")
    })
}

/// DDTree + Twig hybrid tree speculative decoding bounds (B=1, T <= 24, branches <= 4, depth <= 8).
pub const QWEN4_TREE_SPEC_DEFAULT_NODES: usize = 16;
pub const QWEN4_TREE_SPEC_MIN_NODES: usize = 8;
pub const QWEN4_TREE_SPEC_MAX_NODES: usize = 24;
pub const QWEN4_TREE_SPEC_MAX_BRANCHES: usize = 4;

/// Execution policy for DDTree + Twig hybrid tree speculative decoding (`BARBATOS_QWEN4_TREE_SPEC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeSpecMode {
    /// Disabled (default): linear B=1 path untouched.
    Off,
    /// Enabled strictly for sampled (`temperature > 0`) B=1 traffic; greedy (`temperature <= 0`)
    /// stays on linear K=8.
    SampledOnly,
    /// Enabled for both greedy and sampled B=1 traffic.
    All,
}

#[inline]
pub(crate) fn parse_tree_spec_mode(on_linux: bool, raw: Option<&str>) -> TreeSpecMode {
    if !on_linux {
        return TreeSpecMode::Off;
    }
    match raw.map(str::trim) {
        Some(s) if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("all") => {
            TreeSpecMode::All
        }
        Some(s) if s.eq_ignore_ascii_case("sampled") || s.eq_ignore_ascii_case("temp") => {
            TreeSpecMode::SampledOnly
        }
        _ => TreeSpecMode::Off,
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn parse_tree_spec_enabled(on_linux: bool, raw: Option<&str>) -> bool {
    parse_tree_spec_mode(on_linux, raw) != TreeSpecMode::Off
}

#[inline]
pub(crate) fn parse_tree_spec_nodes(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(QWEN4_TREE_SPEC_DEFAULT_NODES)
        .clamp(QWEN4_TREE_SPEC_MIN_NODES, QWEN4_TREE_SPEC_MAX_NODES)
}

/// Opt-in DDTree + Twig hybrid tree speculative decoding policy for B=1
/// (`BARBATOS_QWEN4_TREE_SPEC=0|sampled|1`, Linux CUDA only).
pub fn qwen4_tree_spec_mode() -> TreeSpecMode {
    static MODE: std::sync::OnceLock<TreeSpecMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("BARBATOS_QWEN4_TREE_SPEC").ok();
        parse_tree_spec_mode(cfg!(target_os = "linux"), raw.as_deref())
    })
}

/// Returns true iff DDTree + Twig hybrid tree speculation is enabled in any mode (`sampled` or `1`).
pub fn qwen4_tree_spec_enabled() -> bool {
    qwen4_tree_spec_mode() != TreeSpecMode::Off
}

/// Returns true iff DDTree + Twig hybrid tree speculation should run for a B=1 step with `temperature`.
#[inline]
pub fn qwen4_tree_spec_active_for_sampling(temperature: f32) -> bool {
    match qwen4_tree_spec_mode() {
        TreeSpecMode::Off => false,
        TreeSpecMode::SampledOnly => temperature > 0.0,
        TreeSpecMode::All => true,
    }
}

/// Tree node budget for DDTree + Twig hybrid tree speculation (`BARBATOS_QWEN4_TREE_NODES`,
/// default `16`, clamped to `8..=24`, max `4` branches).
pub fn qwen4_tree_spec_nodes() -> usize {
    static NODES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NODES.get_or_init(|| {
        let raw = std::env::var("BARBATOS_QWEN4_TREE_NODES").ok();
        parse_tree_spec_nodes(raw.as_deref())
    })
}

/// Pure batched draft limit for `(b, max_b, k8, verify32)`:
/// - `B=2..=6` with `k8 && verify32`: `B=2 -> 7 (16r)`, `B=3 -> 7 (24r)`, `B=4 -> 7 (32r)`,
///   `B=5 -> 5 (30r)`, `B=6 -> 4 (30r)`.
/// - `B=2..=6` with `k8 && !verify32`: `B=2 -> 7 (16r)`, `B=3 -> 7 (24r)`, `B=4 -> 5 (24r)`,
///   `B=5 -> 3 (20r)`, `B=6 -> 3 (24r)`.
/// - `B=2..=6` with `!k8`: `3 (K=4)` across `B=2..=6`.
/// - `B=7..=24`: wide tiers extend width only (`B=7..=8 -> 2`, `B=9..=max_b -> 1`).
pub(crate) fn batch_draft_limit_for(
    b: usize,
    max_b: usize,
    k8: bool,
    verify32: bool,
) -> usize {
    if !(2..=max_b.min(QWEN4_BATCH_SPEC_MAX_B_SPEC24)).contains(&b) {
        return 0;
    }
    if k8 && b <= QWEN4_BATCH_SPEC_MAX_B {
        let row_budget = if verify32 {
            EXTENDED_VERIFY_ROWS
        } else {
            QWEN4_BATCH_SPEC_MAX_ROWS
        };
        let snap_budget = verify_snap_capacity_for(max_b, true, verify32);
        let draft_rows = (row_budget / b).saturating_sub(1);
        return draft_rows
            .min(QWEN4_BATCH_SPEC_MAX_K - 1)
            .min(snap_budget / b);
    }
    let row_cap = verify_row_capacity_for(b, false, false);
    let snap_cap = verify_snap_capacity_for(b, false, false);
    let draft_rows = (row_cap / b).saturating_sub(1);
    draft_rows
        .min(QWEN4_BATCH_SPEC_MAX_K_LEGACY - 1)
        .min(snap_cap / b)
}

/// Keep B=7..=24 wide-tier draft caps unchanged while lifting B=2..=6 to K=5..=8 when enabled.
pub(crate) fn batch_draft_limit(b: usize, max_b: usize) -> usize {
    batch_draft_limit_for(
        b,
        max_b,
        qwen4_batch_spec_k8_enabled(),
        qwen4_verify32_available(),
    )
}

static NEXT_QWEN4_EXEC_UID: AtomicU64 = AtomicU64::new(1);

/// Layout tag distinguishing which pointer-table format is currently resident in
/// `scratch.batch_{ple,gdn,qsa}_ptrs` on GPU so `Batch` (`k_steps = 1`) and `BatchSpec`
/// (`k_steps >= 2`) never alias each other's `batch_qsa_ptrs` layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BatchPtrsCacheKey {
    /// Invalidated or overwritten by an uncached path (`Mixed`, `PackedSpec`, or eager `!ple_preloaded`).
    None,
    /// `forward_batch_1tok_sampled` (`Batch` 1-tok graph): `batch_qsa_ptrs` has `n_full * B` entries.
    Batch {
        eff_passes: usize,
        slot_uids: Vec<u64>,
    },
    /// `speculative_batch_step_sampled` (`BatchSpec` verify graph): `batch_qsa_ptrs` has `n_full * B * k_steps` entries.
    BatchSpec {
        eff_passes: usize,
        k_steps: usize,
        slot_uids: Vec<u64>,
    },
}

impl BatchPtrsCacheKey {
    #[inline]
    pub(super) fn matches_batch(&self, eff_passes: usize, slot_uids: &[u64]) -> bool {
        matches!(
            self,
            Self::Batch {
                eff_passes: p,
                slot_uids: uids,
            } if *p == eff_passes && uids.as_slice() == slot_uids
        )
    }

    #[inline]
    pub(super) fn matches_batch_spec(
        &self,
        eff_passes: usize,
        k_steps: usize,
        slot_uids: &[u64],
    ) -> bool {
        matches!(
            self,
            Self::BatchSpec {
                eff_passes: p,
                k_steps: k,
                slot_uids: uids,
            } if *p == eff_passes && *k == k_steps && uids.as_slice() == slot_uids
        )
    }
}

pub struct Qwen4Executor {
    executor_uid: u64,
    graph_probe: graph_probe::Probe,
    pub weights: Arc<Qwen4Weights>,
    pub stream: CudaStream,
    scratch: Qwen4Scratch,
    max_exec_rows: usize,
    pub loop_cfg: Qwen4LoopConfig,
    /// Maximum loop passes (`1..=3`) supported by this executor & its allocated slots/spec buffers.
    pub max_passes: usize,
    /// Optional native Blackwell GPU Qwen4 DFlash2 Block-8 speculative drafter.
    pub dflash2: Option<Qwen4Dflash2Runtime>,
    /// Canonical directory from which `dflash2` was loaded (prevents duplicate VRAM reload).
    dflash2_dir: Option<std::path::PathBuf>,
    /// Selected speculative decoding method (see `SpecMethod`). Derived on
    /// drafter attach; an explicit startup selection overrides it via
    /// `set_spec_method`. All speculative entry points gate on this, so
    /// `SpecMethod::None` disables speculation even if a drafter is loaded.
    pub spec_method: SpecMethod,
    /// KV cache storage format for QSA layers (see `KvQuant`). Slots are
    /// allocated with this format; kernel launches must match the slot's
    /// own `kv_quant`. NVFP4 composes with DFlash2 speculation (the verify
    /// forward has NVFP4 branches in both its Single and BatchSpec arms).
    pub kv_quant: KvQuant,
    /// Lazily allocated FP8 shadow buffers for the NVFP4 prefill bridge
    /// (one layer's worth of KV at a time), sized to the largest slot
    /// max_ctx seen. Unused on the native NVFP4 decode paths.
    pub kv4_shadow_k: Option<DeviceBuf>,
    pub kv4_shadow_v: Option<DeviceBuf>,
    /// Lazily allocated per-step GDN/PLE snapshot + batched verify logits scratch.
    spec_snap: Option<Qwen4SpecSnapBuf>,
    /// Multi-lane Batched DFlash2 verify/commit scratch (~95.5 MiB).
    batch_spec: Option<Qwen4BatchSpecBuf>,
    /// Lazily allocated DDTree + Twig hybrid tree speculation scratch (0 B when TREE_SPEC=0).
    tree_spec: Option<Qwen4TreeSpecBuf>,
    /// Ownership & bounds tracking for `rollback_to_verify_step` safety.
    last_spec_slot_uid: Option<u64>,
    last_spec_verify_rows: usize,
    last_spec_was_batch: bool,
    /// Reusable host buffer for block-verify PLE gather (zero heap alloc per verify step).
    ple_verify_host: Vec<f32>,
    /// Cached Blackwell CUDA Graphs for continuous-batching `B=2..=128` 1-tok decode steps keyed by `(cfg_key, b_len)`!
    /// All per-slot GPU pointers (GDN, QSA, PLE) are passed via device pointer tables, so graphs are slot-UID-agnostic.
    /// Bounded with LRU eviction (`max_batch_graph_cache()`, configurable via `BARBATOS_QWEN4_MAX_BATCH_GRAPHS`).
    batch_graphs: graphs::LruGraphCache<(Qwen4GraphConfigKey, usize), CudaGraphExec>,
    /// Last staged batch pointer-table layout + slot UID sequence (skips redundant H2D copies in steady state).
    last_batch_ptrs_key: BatchPtrsCacheKey,
    /// Cached Blackwell CUDA Graphs for Batched DFlash2 verify (`B*K <= 48, K=2..=8`), slot-UID-agnostic,
    /// keyed by `(cfg_key, k_steps, b_len, accept_mode)` where `accept_mode` encodes
    /// `(on_device_accept, use_rejection, overlap_tap_commit)`.
    batch_spec_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, usize, usize, u8), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for packed nonuniform-lane verify (`BARBATOS_QWEN4_PACKED_VERIFY=1`),
    /// slot-UID-agnostic, keyed by `(cfg_key, b_len, total_rows, total_snaps)`.
    packed_spec_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, usize, usize, usize), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for bucketed mixed piggyback (`M = P + B ∈ {128, 256}`),
    /// 100% slot-UID-agnostic for both prefill and decode slots, keyed by
    /// `(cfg_key, p_len, b_len, qsa_regime)` (`0` = exact `pos+P<=2048`, `1` = sparse 1-wave).
    mixed_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, usize, usize, u8), CudaGraphExec>,
    /// Per-slot EMA draft acceptance rate feeding the packed lane selector.
    packed_slot_ema: std::collections::HashMap<u64, f32>,
    /// Executor-level graph capture/replay counters for `batch_graphs` & `batch_spec_graphs`.
    pub batch_graph_captures: u64,
    pub batch_graph_replays: u64,
    /// Runtime-tunable DFlash2 max batch size (`BARBATOS_DF2_MAX_BATCH`, default 6, wide 12, spec16 16, spec24 24).
    pub df2_max_batch: usize,
    /// Runtime-tunable DFlash2 single-lane draft confidence threshold (`BARBATOS_DF2_DRAFT_CONF`, default 0.20).
    pub df2_draft_conf: f32,
    /// Runtime-tunable DFlash2 batched confidence threshold (`BARBATOS_DF2_BATCH_CONF`, default 0.70).
    pub df2_batch_conf: f32,
    /// Online cost-model speculative draft controller (QEngine-style, MOD-299 Wave A).
    pub draft_controller: draft_controller::Qwen4DraftController,
    /// Metadata from the most recent batch speculative step (used by the draft controller).
    pub last_batch_eff_drafts: usize,
    pub last_batch_gpu_mask: [bool; QWEN4_BATCH_SPEC_MAX_B_SPEC24],
    /// Optional active `BARBRSI2` live surgical MoE expert overlay handle (zero-copy per-layer pointers).
    pub active_overlay: Option<Arc<barbatos_rsi::DynamicOverlayHandle>>,
}

impl Qwen4Executor {
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        Self::new_with_max_passes(weights, 3)
    }

    pub fn max_exec_rows(&self) -> usize {
        self.max_exec_rows
    }

    #[inline]
    pub(super) fn effective_passes(&self) -> usize {
        self.loop_cfg.passes.clamp(1, self.max_passes.max(1))
    }

    pub fn loop_fingerprint(&self) -> Qwen4LoopFingerprint {
        Qwen4LoopFingerprint::from_cfg(&self.loop_cfg, self.effective_passes(), 0)
    }

    pub fn set_active_overlay(&mut self, overlay: Option<Arc<barbatos_rsi::DynamicOverlayHandle>>) {
        self.active_overlay = overlay.filter(|ov| ov.uid() != 0);
    }

    pub(super) fn validate_tokens(&self, tokens: &[u32], allow_empty: bool) -> Result<()> {
        if !allow_empty && tokens.is_empty() {
            bail!("Qwen4Executor: empty token slice");
        }
        let n_vocab = self.weights.geometry.n_vocab;
        for (i, &t) in tokens.iter().enumerate() {
            if (t as usize) >= n_vocab {
                bail!("Qwen4Executor: token[{i}]={t} out of bounds (n_vocab={n_vocab})");
            }
        }
        Ok(())
    }

    pub(super) fn ple_layer_idx(&self) -> Result<Option<usize>> {
        match self.weights.geometry.ple {
            Some(ref ple_spec) => {
                if ple_spec.layer_idx >= self.weights.layers.len() {
                    bail!(
                        "Qwen4 PLE layer_idx={} >= layers.len()={}",
                        ple_spec.layer_idx,
                        self.weights.layers.len()
                    );
                }
                Ok(Some(ple_spec.layer_idx))
            }
            None => Ok(None),
        }
    }

    pub fn new_with_max_passes(weights: Arc<Qwen4Weights>, max_passes: usize) -> Result<Self> {
        let max_passes = max_passes.clamp(1, 3);
        let stream = CudaStream::new()?;
        let caps = barbatos_cuda_sys::backend_caps();
        let default_rows = caps.default_max_exec_rows.min(QWEN4_MAX_EXEC_ROWS);
        let spec_cap = qwen4_batch_spec_max_b();
        let min_rows = verify_row_capacity(spec_cap).max(qwen4_max_batch_decode());
        let max_exec_rows = std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_rows)
            .clamp(min_rows, QWEN4_MAX_EXEC_ROWS);
        let init_batch_lanes = std::env::var("BARBATOS_QWEN4_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(caps.default_qwen4_slots)
            .clamp(1, qwen4_max_batch_decode());
        let scratch = Qwen4Scratch::alloc(
            max_exec_rows,
            weights.geometry.n_vocab,
            max_passes,
            init_batch_lanes,
        )?;
        let mut loop_cfg = Qwen4LoopConfig::from_weights(&weights);
        if let Some(env_p) = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            loop_cfg.passes = env_p.clamp(1, max_passes);
        } else {
            loop_cfg.passes = loop_cfg.passes.clamp(1, max_passes);
        }
        let qsa_split_k = match std::env::var("BARBATOS_QSA_SPLIT_K") {
            Ok(raw) if !raw.trim().is_empty() => match parse_qsa_split_k_value(&raw) {
                Some(sk) => {
                    barbatos_cuda_sys::set_qsa_split_k(sk);
                    Some(sk)
                }
                None => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_QSA_SPLIT_K (expected auto, 0, 4, 8, 16, 32, or 64)"
                    );
                    None
                }
            },
            _ => None,
        };
        let moe_m_tile = match std::env::var("BARBATOS_MOE_M_TILE") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<i32>() {
                Ok(mt) if matches!(mt, 0 | 32 | 64 | 128) => {
                    barbatos_cuda_sys::set_moe_m_tile(mt);
                    Some(mt)
                }
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_MOE_M_TILE (expected 0, 32, 64, or 128)"
                    );
                    None
                }
            },
            _ => None,
        };
        let (df2_max_batch, df2_max_batch_from_env) = match std::env::var("BARBATOS_DF2_MAX_BATCH")
        {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<usize>() {
                Ok(v) if (1..=spec_cap).contains(&v) => (v, true),
                Ok(v) => {
                    let clamped = v.clamp(1, spec_cap);
                    tracing::warn!(
                        raw = %raw,
                        clamped,
                        spec_cap, "Clamped BARBATOS_DF2_MAX_BATCH to the active mode"
                    );
                    (clamped, true)
                }
                Err(_) => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_DF2_MAX_BATCH (using policy default)"
                    );
                    (qwen4_batch_spec_max_b(), false)
                }
            },
            // Explicit lower caps still win in each mode.
            _ => (spec_cap, false),
        };
        let (df2_draft_conf, df2_draft_conf_from_env) =
            match std::env::var("BARBATOS_DF2_DRAFT_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_DRAFT_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_DRAFT_CONF (using default 0.20)"
                        );
                        (0.20, false)
                    }
                },
                _ => (0.20, false),
            };
        let (df2_batch_conf, df2_batch_conf_from_env) =
            match std::env::var("BARBATOS_DF2_BATCH_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_BATCH_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_BATCH_CONF (using default 0.70)"
                        );
                        (0.70, false)
                    }
                },
                _ => (0.70, false),
            };
        tracing::info!(
            qsa_split_k = ?qsa_split_k,
            moe_m_tile = ?moe_m_tile,
            df2_max_batch,
            df2_max_batch_from_env,
            df2_draft_conf,
            df2_draft_conf_from_env,
            df2_batch_conf,
            df2_batch_conf_from_env,
            spec_flags = ?verify_fast::SpecFlagsSnapshot::current(),
            "Qwen4Executor runtime knobs initialized"
        );
        let mut exec = Self {
            executor_uid: NEXT_QWEN4_EXEC_UID.fetch_add(1, Ordering::Relaxed),
            graph_probe: graph_probe::Probe::from_env(),
            weights,
            stream,
            scratch,
            max_exec_rows,
            loop_cfg,
            max_passes,
            dflash2: None,
            dflash2_dir: None,
            spec_method: SpecMethod::None,
            kv_quant: KvQuant::Fp8,
            kv4_shadow_k: None,
            kv4_shadow_v: None,
            spec_snap: None,
            batch_spec: None,
            tree_spec: None,
            last_spec_slot_uid: None,
            last_spec_verify_rows: 0,
            last_spec_was_batch: false,
            ple_verify_host: Vec::new(),
            batch_graphs: graphs::LruGraphCache::new(),
            last_batch_ptrs_key: BatchPtrsCacheKey::None,
            batch_spec_graphs: std::collections::HashMap::new(),
            packed_spec_graphs: std::collections::HashMap::new(),
            mixed_graphs: std::collections::HashMap::new(),
            packed_slot_ema: std::collections::HashMap::new(),
            batch_graph_captures: 0,
            batch_graph_replays: 0,
            df2_max_batch,
            df2_draft_conf,
            df2_batch_conf,
            draft_controller: draft_controller::Qwen4DraftController::new(),
            last_batch_eff_drafts: 0,
            last_batch_gpu_mask: [false; QWEN4_BATCH_SPEC_MAX_B_SPEC24],
            active_overlay: None,
        };
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(exec.loop_fingerprint());
        // Enable Blackwell L2 cache persistence for hot activation scratch so cold MoE/LM-head
        // streaming reads do not evict reused activation / HC / Q8_1 staging buffers.
        let _ = barbatos_cuda_sys::set_l2_persist_limit(32 * 1024 * 1024);
        let q8_bytes = exec.scratch.q8_act.bytes().min(16 * 1024 * 1024);
        if q8_bytes > 0 {
            let _ = unsafe {
                exec.stream
                    .set_l2_persist(exec.scratch.q8_act.as_mut_ptr(), q8_bytes, 0.75)
            };
        }
        if let Ok(df_path) = std::env::var("BARBATOS_QWEN4_DFLASH2") {
            let trimmed = df_path.trim();
            if !trimmed.is_empty() {
                let _ = exec.attach_dflash2(std::path::Path::new(trimmed))?;
            }
        }
        Ok(exec)
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` onto GPU + allocate per-step verify snapshots.
    pub fn attach_dflash2(&mut self, dir: &std::path::Path) -> Result<u64> {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if self.dflash2_dir.as_ref() == Some(&canon) {
            if let Some(ref rt) = self.dflash2 {
                self.spec_method = SpecMethod::Dflash2;
                return Ok(rt.weights.total_vram_bytes);
            }
        }
        let df_w = Qwen4Dflash2Weights::load(dir, &self.weights, &self.stream)?;
        let vram = df_w.total_vram_bytes;
        let rt = Qwen4Dflash2Runtime::new_with_max_rows(df_w, self.max_exec_rows)?;
        if self.spec_snap.is_none() {
            self.spec_snap = Some(Qwen4SpecSnapBuf::alloc(&self.weights, self.max_passes)?);
        }
        // `batch_spec` (~95-150 MiB) is lazily allocated in `speculative_batch_step_sampled`
        // only when multi-slot batched speculative decoding (`B >= 2`) actually executes.
        self.dflash2 = Some(rt);
        self.dflash2_dir = Some(canon);
        // Derived selection: attaching a drafter selects DFlash2, matching
        // the legacy behavior. An explicit `--spec` selection applied
        // afterwards via `set_spec_method` wins over this.
        self.spec_method = SpecMethod::Dflash2;
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        self.packed_spec_graphs.clear();
        self.mixed_graphs.clear();
        Ok(vram)
    }

    /// Whether the currently selected `spec_method` has an attached drafter ready to speculate.
    #[inline]
    pub fn has_active_drafter(&self) -> bool {
        match self.spec_method {
            SpecMethod::Dflash2 => self.dflash2.is_some(),
            SpecMethod::None => false,
        }
    }

    /// Maximum draft tokens per speculative verify step for the currently active drafter (`0` if none).
    #[inline]
    pub fn active_max_drafts(&self) -> usize {
        match self.spec_method {
            SpecMethod::Dflash2 => self
                .dflash2
                .as_ref()
                .map(Qwen4Drafter::max_drafts)
                .unwrap_or(0),
            SpecMethod::None => 0,
        }
    }

    /// Apply an explicit speculative-method selection (from `--spec` or the
    /// hardware profile). Hard-fails rather than silently degrading:
    /// `Dflash2` requires an already-attached drafter.
    pub fn set_spec_method(&mut self, method: SpecMethod) -> Result<()> {
        match method {
            SpecMethod::Dflash2 => {
                if self.dflash2.is_none() {
                    bail!(
                        "--spec dflash2 requires an attached DFlash2 drafter \
                         (--qwen4-dflash2 <dir> or BARBATOS_QWEN4_DFLASH2)"
                    );
                }
                self.spec_method = SpecMethod::Dflash2;
            }
            SpecMethod::None => {
                self.spec_method = SpecMethod::None;
            }
        }
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        self.packed_spec_graphs.clear();
        self.mixed_graphs.clear();
        Ok(())
    }

    /// Apply an explicit KV storage format selection (from the hardware
    /// profile's `kv_quant`). NVFP4 composes with DFlash2 speculation: the
    /// verify forward routes its KV commit and attention through the NVFP4
    /// kernels in both the Single and BatchSpec arms of `run_qsa_layer`.
    pub fn set_kv_quant(&mut self, quant: KvQuant) -> Result<()> {
        self.kv_quant = quant;
        Ok(())
    }
}

pub(crate) fn parse_qsa_split_k_value(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("auto") || trimmed == "0" {
        return Some(0);
    }
    match trimmed.parse::<i32>() {
        Ok(sk) if matches!(sk, 4 | 8 | 16 | 32 | 64) => Some(sk),
        _ => None,
    }
}

#[cfg(test)]
mod batch64_tests {
    use super::*;

    #[test]
    fn parse_qsa_split_k_supports_auto_and_explicit_overrides() {
        assert_eq!(parse_qsa_split_k_value("auto"), Some(0));
        assert_eq!(parse_qsa_split_k_value(" AUTO "), Some(0));
        assert_eq!(parse_qsa_split_k_value("0"), Some(0));
        assert_eq!(parse_qsa_split_k_value("4"), Some(4));
        assert_eq!(parse_qsa_split_k_value("8"), Some(8));
        assert_eq!(parse_qsa_split_k_value("16"), Some(16));
        assert_eq!(parse_qsa_split_k_value("32"), Some(32));
        assert_eq!(parse_qsa_split_k_value("64"), Some(64));
        assert_eq!(parse_qsa_split_k_value(""), None);
        assert_eq!(parse_qsa_split_k_value("12"), None);
        assert_eq!(parse_qsa_split_k_value("128"), None);
        assert_eq!(parse_qsa_split_k_value("-1"), None);
        assert_eq!(parse_qsa_split_k_value("invalid"), None);
    }

    #[test]
    fn batch64_constants_and_latches_consistent() {
        assert_eq!(QWEN4_MAX_BATCH_DECODE, 24);
        assert_eq!(QWEN4_MAX_BATCH_DECODE_64, 64);
        assert_eq!(QWEN4_MAX_BATCH_DECODE_128, 128);
        assert_eq!(QWEN4_MAX_BATCH_DECODE_CAP, 128);
        assert_eq!(QWEN4_MAX_SLOTS, 32);
        let cap = qwen4_max_batch_decode();
        assert!(
            cap == QWEN4_MAX_BATCH_DECODE
                || cap == QWEN4_MAX_BATCH_DECODE_64
                || cap == QWEN4_MAX_BATCH_DECODE_128
        );
        let slots = qwen4_max_slots();
        assert!(
            slots == QWEN4_MAX_SLOTS
                || slots == QWEN4_MAX_BATCH_DECODE_64
                || slots == QWEN4_MAX_BATCH_DECODE_128
        );
        let expected_cap = qwen4_max_batch_decode_for(
            cfg!(target_os = "linux"),
            std::env::var("BARBATOS_QWEN4_BATCH64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_BATCH128").as_deref() == Ok("1"),
        );
        assert_eq!(cap, expected_cap);
        let expected_slots = qwen4_max_slots_for(
            std::env::var("BARBATOS_QWEN4_BATCH64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_SLOTS64").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_BATCH128").as_deref() == Ok("1"),
            std::env::var("BARBATOS_QWEN4_SLOTS128").as_deref() == Ok("1"),
        );
        assert_eq!(slots, expected_slots);
    }

    #[test]
    fn batch128_and_slots128_policy_matrix() {
        // Default OFF -> 24 decode, 32 slots.
        assert_eq!(qwen4_max_batch_decode_for(true, false, false), 24);
        assert_eq!(qwen4_max_slots_for(false, false, false, false), 32);

        // BATCH64 / SLOTS64 unchanged.
        assert_eq!(qwen4_max_batch_decode_for(true, true, false), 64);
        assert_eq!(qwen4_max_slots_for(true, false, false, false), 64);
        assert_eq!(qwen4_max_slots_for(false, true, false, false), 64);

        // BATCH128 lifts decode to 128 on Linux only; non-Linux stays 24.
        assert_eq!(qwen4_max_batch_decode_for(true, false, true), 128);
        assert_eq!(qwen4_max_batch_decode_for(true, true, true), 128);
        assert_eq!(qwen4_max_batch_decode_for(false, true, true), 24);
        assert_eq!(qwen4_max_batch_decode_for(false, false, true), 24);

        // SLOTS128 or BATCH128 lifts slot pool cap to 128.
        assert_eq!(qwen4_max_slots_for(false, false, true, false), 128);
        assert_eq!(qwen4_max_slots_for(false, false, false, true), 128);
        assert_eq!(qwen4_max_slots_for(true, true, false, true), 128);
    }

    #[test]
    fn batch_ptrs_cache_key_distinguishes_batch_batch_spec_and_none() {
        let none = BatchPtrsCacheKey::None;
        assert!(!none.matches_batch(1, &[10, 20]));
        assert!(!none.matches_batch_spec(1, 4, &[10, 20]));

        let batch = BatchPtrsCacheKey::Batch {
            eff_passes: 1,
            slot_uids: vec![10, 20],
        };
        assert!(batch.matches_batch(1, &[10, 20]));
        assert!(!batch.matches_batch(2, &[10, 20]));
        assert!(!batch.matches_batch(1, &[20, 10]));
        assert!(!batch.matches_batch(1, &[10, 20, 30]));
        assert!(!batch.matches_batch_spec(1, 1, &[10, 20]));
        assert!(!batch.matches_batch_spec(1, 4, &[10, 20]));

        let spec = BatchPtrsCacheKey::BatchSpec {
            eff_passes: 1,
            k_steps: 4,
            slot_uids: vec![10, 20],
        };
        assert!(spec.matches_batch_spec(1, 4, &[10, 20]));
        assert!(!spec.matches_batch_spec(1, 3, &[10, 20]));
        assert!(!spec.matches_batch_spec(2, 4, &[10, 20]));
        assert!(!spec.matches_batch_spec(1, 4, &[10, 21]));
        assert!(!spec.matches_batch(1, &[10, 20]));
    }

    #[test]
    fn tree_spec_env_parsers_default_off_and_clamp_nodes() {
        assert!(!parse_tree_spec_enabled(true, None));
        assert!(!parse_tree_spec_enabled(true, Some("0")));
        assert!(!parse_tree_spec_enabled(true, Some("false")));
        assert!(parse_tree_spec_enabled(true, Some("1")));
        assert!(parse_tree_spec_enabled(true, Some("true")));
        assert!(parse_tree_spec_enabled(true, Some("sampled")));
        assert!(!parse_tree_spec_enabled(false, Some("1")));
        assert!(!parse_tree_spec_enabled(false, Some("sampled")));

        assert_eq!(parse_tree_spec_mode(true, None), TreeSpecMode::Off);
        assert_eq!(parse_tree_spec_mode(true, Some("0")), TreeSpecMode::Off);
        assert_eq!(
            parse_tree_spec_mode(true, Some("sampled")),
            TreeSpecMode::SampledOnly
        );
        assert_eq!(
            parse_tree_spec_mode(true, Some("temp")),
            TreeSpecMode::SampledOnly
        );
        assert_eq!(parse_tree_spec_mode(true, Some("1")), TreeSpecMode::All);
        assert_eq!(parse_tree_spec_mode(true, Some("all")), TreeSpecMode::All);
        assert_eq!(
            parse_tree_spec_mode(false, Some("sampled")),
            TreeSpecMode::Off
        );

        assert_eq!(parse_tree_spec_nodes(None), 16);
        assert_eq!(parse_tree_spec_nodes(Some("")), 16);
        assert_eq!(parse_tree_spec_nodes(Some("bad")), 16);
        assert_eq!(parse_tree_spec_nodes(Some("4")), 8);
        assert_eq!(parse_tree_spec_nodes(Some("8")), 8);
        assert_eq!(parse_tree_spec_nodes(Some("16")), 16);
        assert_eq!(parse_tree_spec_nodes(Some("24")), 24);
        assert_eq!(parse_tree_spec_nodes(Some("64")), 24);
    }
}
