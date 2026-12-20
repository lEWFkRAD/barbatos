//! Centralized typed configuration for all `BARBATOS_QWEN4_*` runtime environment variables.
//!
//! Every `BARBATOS_QWEN4_*` toggle, numeric cap, and path override consumed under
//! `crates/barbatos-core/src/qwen4/` is parsed here with a single authoritative default and
//! clamping rule:
//! - Hot-path and process-latched settings read from [`global()`] (`OnceLock<Qwen4RuntimeConfig>`).
//! - Cold-path or dynamically-inspected settings can construct a fresh snapshot via
//!   [`Qwen4RuntimeConfig::from_env()`] or call the targeted `*_from_env()` helpers that reuse the
//!   exact same pure parsers without prematurely latching process-wide state.
//! - Unit tests can exercise every override, clamp, and platform gate deterministically through
//!   [`Qwen4RuntimeConfig::from_lookup()`] with zero process-env mutation.

use std::fmt::Write as _;
use std::sync::OnceLock;

use super::graphs::{
    max_batch_graph_cache_for, parse_max_batch_graphs_env,
    QWEN4_GRAPH_CAPTURE_MIN_FREE_MIB_DEFAULT, QWEN4_SNAP_ALLOC_MIN_FREE_MIB_DEFAULT,
};
use super::prefix_pool::{parse_prefix_pool_max, QWEN4_PREFIX_POOL_MIN_FREE_MIB_DEFAULT};
use super::{
    parse_tree_spec_mode, parse_tree_spec_nodes, qwen4_max_batch_decode_for, qwen4_max_slots_for,
    spec_lane_cap, TreeSpecMode, QWEN4_BATCH_SPEC_MAX_K, QWEN4_MAX_BATCH_DECODE_64,
    QWEN4_MAX_EXEC_ROWS,
};

/// Default DFlash2 prefill tail length (fills the full 2,048-token sliding window from token 1).
pub(crate) const QWEN4_DF2_PREFILL_TAIL_DEFAULT: usize = 2048;

/// Default max interactive batch width at which background lanes are deferred (`K=3..4` low-B
/// regime). Above 8 interactive lanes (`K=2` or non-spec), deferring background lanes wastes extra
/// forward passes without improving per-user interactive throughput.
pub(crate) const DEFAULT_BG_DEFER_MAX_B: usize = 8;

/// Default maximum TIR hops per Qwen4 turn (`BARBATOS_QWEN4_MAX_TIR_HOPS`).
pub(crate) const DEFAULT_MAX_TIR_HOPS: usize = 48;

/// Default coalesce spin wait in microseconds (`BARBATOS_QWEN4_COALESCE_SPIN_US`).
pub(crate) const DEFAULT_COALESCE_SPIN_US: u64 = 80;

/// Default stateless slot idle TTL in seconds for VMM reclamation (`BARBATOS_QWEN4_STATELESS_IDLE_SECS`).
pub(crate) const DEFAULT_STATELESS_IDLE_SECS: u64 = 300;

/// Default background piggyback stride (`BARBATOS_QWEN4_BG_PIGGYBACK_STRIDE`).
pub(crate) const DEFAULT_BG_PIGGYBACK_STRIDE: u32 = 3;

/// Default interactive piggyback stride (`BARBATOS_QWEN4_INT_PIGGYBACK_STRIDE`).
pub(crate) const DEFAULT_INT_PIGGYBACK_STRIDE: u32 = 1;

/// Default interactive piggyback chunk size (`BARBATOS_QWEN4_PIGGYBACK_CHUNK`).
pub(crate) const DEFAULT_INTERACTIVE_PIGGYBACK_CHUNK: usize = 512;

/// Default background piggyback chunk size (`BARBATOS_QWEN4_BG_PIGGYBACK_CHUNK`).
pub(crate) const DEFAULT_BG_PIGGYBACK_CHUNK: usize = 256;

// ---------------------------------------------------------------------------
// Pure env-value parsers (shared by Qwen4RuntimeConfig and dynamic helpers)
// ---------------------------------------------------------------------------

#[inline]
fn is_eq_one(raw: Option<&str>) -> bool {
    raw == Some("1")
}

/// Default-true toggle disabled by `"0"` or ASCII case-insensitive `"false"` (untrimmed,
/// matching legacy `std::env::var(k).map(|v| v != "0" && !v.eq_ignore_ascii_case("false")).unwrap_or(true)`).
#[inline]
fn parse_default_true_0_false(raw: Option<&str>) -> bool {
    raw.map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Default-true toggle disabled by `"0"`, `"false"`, or `"off"` (untrimmed).
#[inline]
pub(crate) fn parse_default_true_0_false_off(raw: Option<&str>) -> bool {
    raw.map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
        .unwrap_or(true)
}

/// Default-true toggle disabled by trimmed `"0"`, `"false"`, or `"off"`.
#[inline]
pub(crate) fn parse_default_true_trimmed_0_false_off(raw: Option<&str>) -> bool {
    raw.map(|v| {
        let s = v.trim();
        s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
    })
    .unwrap_or(true)
}

/// Default-false toggle enabled by trimmed `"1"`, `"true"`, or `"on"`.
#[inline]
pub(crate) fn parse_default_false_trimmed_1_true_on(raw: Option<&str>) -> bool {
    raw.map(|v| {
        let s = v.trim();
        s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
    })
    .unwrap_or(false)
}

/// Tri-state toggle that falls back to `auto_default` when unset or unrecognized.
#[inline]
fn parse_tristate_default(raw: Option<&str>, auto_default: bool) -> bool {
    match raw.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => {
            true
        }
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => {
            false
        }
        _ => auto_default,
    }
}

#[inline]
pub(crate) fn parse_gdn_fuse_conv(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "false" | "FALSE" | "False"))
}

#[inline]
pub(crate) fn parse_loop_adaptive_blend(raw: Option<&str>) -> bool {
    raw.map(|v| !v.eq_ignore_ascii_case("static"))
        .unwrap_or(true)
}

#[inline]
pub(crate) fn parse_lazy_ssm_base(on_macos: bool, raw: Option<&str>) -> bool {
    raw.map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(on_macos)
}

#[inline]
pub(crate) fn parse_df2_prefill_tail(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(64, 2048))
        .unwrap_or(QWEN4_DF2_PREFILL_TAIL_DEFAULT)
}

#[inline]
pub(crate) fn parse_piggyback_disabled(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

#[inline]
pub(crate) fn parse_piggyback_chunk(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(16, 1024))
        .unwrap_or(default)
}

#[inline]
pub(crate) fn parse_bg_bypass_limit(raw: Option<&str>) -> u32 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    match s.parse::<u32>() {
        Ok(v) => v,
        Err(_) => {
            tracing::warn!(
                raw = %s,
                "invalid BARBATOS_QWEN4_BG_BYPASS_LIMIT; keeping disabled (0)"
            );
            0
        }
    }
}

#[inline]
pub(crate) fn parse_bg_defer_max_b(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.min(QWEN4_MAX_BATCH_DECODE_64))
        .unwrap_or(DEFAULT_BG_DEFER_MAX_B)
}

#[inline]
fn parse_mib_bytes(raw: Option<&str>, default_mib: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default_mib)
        .saturating_mul(1024 * 1024)
}

/// Complete typed snapshot of `BARBATOS_QWEN4_*` runtime configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4RuntimeConfig {
    // --- Batching, slots, and model loop defaults ---
    /// `BARBATOS_QWEN4_BATCH64` (`== "1"`).
    pub batch64: bool,
    /// `BARBATOS_QWEN4_BATCH128` (`== "1"`).
    pub batch128: bool,
    /// `BARBATOS_QWEN4_SLOTS64` (`== "1"`).
    pub slots64: bool,
    /// `BARBATOS_QWEN4_SLOTS128` (`== "1"`).
    pub slots128: bool,
    /// Derived maximum continuous-batch decode width (24 / 64 / 128).
    pub max_batch_decode: usize,
    /// Derived maximum concurrent lane pool size (32 / 64 / 128).
    pub max_slots: usize,
    /// `BARBATOS_QWEN4_SLOTS`: explicit requested slot count override.
    pub slots_override: Option<usize>,
    /// `BARBATOS_QWEN4_PREFILL_CHUNK`: explicit prefill chunk row override.
    pub prefill_chunk: Option<usize>,
    /// `BARBATOS_QWEN4_DEFAULT_PASSES`: explicit default loop-pass count override.
    pub default_passes: Option<usize>,
    /// `BARBATOS_QWEN4_LOOP_BLEND`: adaptive blend enabled unless `"static"`.
    pub loop_adaptive_blend: bool,

    // --- Speculative decoding, tree spec, and DFlash2 ---
    /// `BARBATOS_QWEN4_DISABLE_SPEC` (present in env).
    pub disable_spec: bool,
    /// `BARBATOS_QWEN4_DISABLE_BATCH_SPEC` (present in env).
    pub disable_batch_spec: bool,
    /// `BARBATOS_QWEN4_DISABLE_LOOKUP` (present in env).
    pub disable_lookup: bool,
    /// `BARBATOS_QWEN4_WIDE_SPEC_BATCH` (`on_linux && == "1"`).
    pub wide_spec_batch: bool,
    /// `BARBATOS_QWEN4_SPEC16` (`== "1"`).
    pub spec16: bool,
    /// `BARBATOS_QWEN4_SPEC24` (`== "1"`).
    pub spec24: bool,
    /// Derived maximum concurrent batched speculative lanes (6 / 12 / 16 / 24).
    pub batch_spec_max_b: usize,
    /// `BARBATOS_QWEN4_BATCH_SPEC_K8` (`on_linux`, default `true`).
    pub batch_spec_k8: bool,
    /// `BARBATOS_QWEN4_MIXED_SPEC` (`on_linux && == "1"`).
    pub mixed_spec: bool,
    /// `BARBATOS_QWEN4_PACKED_VERIFY` (`on_linux && == "1"`).
    pub packed_verify: bool,
    /// `BARBATOS_QWEN4_SPEC_REJECTION` (default `true`).
    pub spec_rejection: bool,
    /// `BARBATOS_QWEN4_ON_DEVICE_ACCEPT` (default `true`).
    pub on_device_accept: bool,
    /// `BARBATOS_QWEN4_OVERLAP_TAP_COMMIT` (default `true`).
    pub overlap_tap_commit: bool,
    /// `BARBATOS_QWEN4_ZERO_SYNC_SPEC` (default `true`).
    pub zero_sync_spec: bool,
    /// `BARBATOS_QWEN4_CONF_TRIM` (`== "1"`).
    pub conf_trim: bool,
    /// `BARBATOS_QWEN4_LEARNED_DRAFT` (`== "1"`).
    pub learned_draft: bool,
    /// `BARBATOS_QWEN4_DRAFT_LRU` (`== "1"`).
    pub draft_lru: bool,
    /// `BARBATOS_QWEN4_BATCH_DRAFTS` (clamped to `0..=QWEN4_BATCH_SPEC_MAX_K - 1`).
    pub batch_drafts_override: Option<usize>,
    /// `BARBATOS_QWEN4_TREE_SPEC` (Linux-gated).
    pub tree_spec_mode: TreeSpecMode,
    /// `BARBATOS_QWEN4_TREE_NODES` (default `16`, clamped `8..=24`).
    pub tree_spec_nodes: usize,
    /// `BARBATOS_QWEN4_DF2_PREFILL_TAIL` (default `2048`, clamped `64..=2048`).
    pub df2_prefill_tail: usize,
    /// `BARBATOS_QWEN4_PIGGYBACK_DF2` (default `true`).
    pub piggyback_df2: bool,
    /// `BARBATOS_QWEN4_DFLASH2`: optional non-empty drafter directory path.
    pub dflash2_dir: Option<String>,

    // --- Verify fast-paths and kernel flags ---
    /// `BARBATOS_QWEN4_VERIFY_HC32` (`== "1"`).
    pub verify_hc32: bool,
    /// `BARBATOS_QWEN4_VERIFY_SHEXP32` (`== "1"`).
    pub verify_shexp32: bool,
    /// `BARBATOS_QWEN4_VERIFY_HEAD32` (`== "1"`).
    pub verify_head32: bool,
    /// `BARBATOS_QWEN4_VERIFY_GEMM32` (`== "1"`).
    pub verify_gemm32: bool,
    /// `BARBATOS_QWEN4_VERIFY_BF16_32` (`== "1"`).
    pub verify_bf16_32: bool,
    /// `BARBATOS_QWEN4_GDN_STATE_FP16` (`on_linux && == "1"`).
    pub gdn_state_fp16: bool,
    /// `BARBATOS_QWEN4_NVFP4_DENSE` (`on_linux && == "1"`).
    pub nvfp4_dense: bool,
    /// `BARBATOS_QWEN4_NVFP4_LM_HEAD` (`on_linux && == "1"`).
    pub nvfp4_lm_head: bool,
    /// `BARBATOS_QWEN4_PREFILL_FP4` (`on_linux && == "1"`): Blackwell `mxf4nvf4` MoE prefill TC.
    pub prefill_fp4: bool,
    /// `BARBATOS_QWEN4_MOE_FP4_DECODE` (`on_linux && == "1"`): Blackwell `mxf4nvf4` MoE decode TC.
    pub moe_fp4_decode: bool,
    /// `BARBATOS_QWEN4_GDN_FUSE_CONV` (default `true`).
    pub gdn_fuse_conv: bool,
    /// `BARBATOS_QWEN4_FUSED_MOE_ROUTER` combined with `BARBATOS_DISABLE_MOE_MMA` / `BARBATOS_MOE_MMA`.
    pub fused_moe_router: bool,
    /// `BARBATOS_QWEN4_FUSED_PEN_ARGMAX` (default `true`).
    pub fused_pen_argmax: bool,

    // --- CUDA graphs, profiling, and memory/KV/prefix pool ---
    /// `BARBATOS_QWEN4_PROFILE` (`== "1"`).
    pub profile: bool,
    /// `BARBATOS_QWEN4_BATCH_PROF` (`== "1"`).
    pub batch_prof: bool,
    /// `BARBATOS_QWEN4_GRAPH_PROBE` (`== "1"`).
    pub graph_probe: bool,
    /// `BARBATOS_QWEN4_PREWARM_GRAPHS` (`== "1"`).
    pub prewarm_graphs: bool,
    /// `BARBATOS_QWEN4_GRAPH_PIGGYBACK` (`on_linux`, default `true`).
    pub graph_piggyback: bool,
    /// Effective CUDA graph enablement from `BARBATOS_QWEN4_DISABLE_GRAPH` and `BARBATOS_QWEN4_PROFILE`.
    pub graphs_enabled: bool,
    /// Effective `forward_tokens_topk` graph-disable toggle (preserves exact empty-string & `supports_graphs` fallback).
    pub forward_graph_disabled: bool,
    /// `BARBATOS_QWEN4_MAX_BATCH_GRAPHS`: raw override if set.
    pub max_batch_graphs_override: Option<usize>,
    /// Derived bounded LRU batch graph cache capacity.
    pub max_batch_graph_cache: usize,
    /// `BARBATOS_QWEN4_GRAPH_MIN_FREE_MIB` converted to bytes.
    pub graph_capture_min_free_bytes: u64,
    /// `BARBATOS_QWEN4_SNAP_MIN_FREE_MIB` converted to bytes.
    pub snap_alloc_min_free_bytes: u64,
    /// `BARBATOS_QWEN4_PAGED_KV` (`== "1"`).
    pub paged_kv: bool,
    /// `BARBATOS_QWEN4_LAZY_SSM_BASE` (default `true` on macOS, `false` elsewhere).
    pub lazy_ssm_base: bool,
    /// `BARBATOS_QWEN4_STATELESS_IDLE_SECS` (default `300`, `0` disables).
    pub stateless_idle_secs: u64,
    /// `BARBATOS_QWEN4_VMM_MIN_FREE_MIB` converted to bytes (when explicitly set).
    pub vmm_min_free_bytes: Option<u64>,
    /// `BARBATOS_QWEN4_PREFIX_POOL_MAX` (default `32`, `0` disables).
    pub prefix_pool_max: usize,
    /// `BARBATOS_QWEN4_PREFIX_POOL_MIN_FREE_MIB` converted to bytes (default `4096 MiB`).
    pub prefix_pool_min_free_bytes: u64,

    // --- Scheduler, piggyback, and async overlap ---
    /// `BARBATOS_QWEN4_ASYNC_OVERLAP` (default `true`).
    pub async_overlap: bool,
    /// `BARBATOS_QWEN4_COALESCE_SPIN_US` (default `80`, clamped `0..=500`).
    pub coalesce_spin_us: u64,
    /// `BARBATOS_QWEN4_BG_BYPASS_LIMIT` (default `0`).
    pub bg_bypass_limit: u32,
    /// `BARBATOS_QWEN4_ISOLATE_ZERO_DRAFT` (`== "1"`).
    pub isolate_zero_draft: bool,
    /// `BARBATOS_QWEN4_BG_DEFER_MAX_B` (default `8`, clamped `0..=64`).
    pub bg_defer_max_b: usize,
    /// `BARBATOS_QWEN4_BG_PIGGYBACK_STRIDE` (default `3`, clamped `0..=32`).
    pub bg_piggyback_stride: u32,
    /// `BARBATOS_QWEN4_INT_PIGGYBACK_STRIDE` (default `1`, clamped `0..=16`).
    pub int_piggyback_stride: u32,
    /// `BARBATOS_QWEN4_DISABLE_PIGGYBACK` (default `false`).
    pub disable_piggyback: bool,
    /// `BARBATOS_QWEN4_PIGGYBACK_CHUNK` (default `512`, clamped `16..=1024`).
    pub interactive_piggyback_chunk: usize,
    /// `BARBATOS_QWEN4_BG_PIGGYBACK_CHUNK` (default `256`, clamped `16..=1024`).
    pub bg_piggyback_chunk: usize,

    // --- Generation, thinking, and TIR ---
    /// `BARBATOS_QWEN4_TIR` (default `true`).
    pub tir_enabled: bool,
    /// `BARBATOS_QWEN4_MAX_TIR_HOPS` (default `48`).
    pub max_tir_hops: usize,
    /// `BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS` (default `true`).
    pub dedup_tir_schemas: bool,
    /// `BARBATOS_QWEN4_FORK_THINK` (default `false`).
    pub fork_think: bool,
    /// `BARBATOS_QWEN4_DEFAULT_THINK_CAP` (default `0`).
    pub default_think_cap: usize,
}

impl Qwen4RuntimeConfig {
    /// Parse a full [`Qwen4RuntimeConfig`] from an arbitrary key-value lookup closure.
    ///
    /// This is completely pure (never reads or mutates process env) so tests can verify
    /// every default, override, clamping rule, and platform gate without ordering races.
    pub fn from_lookup<F>(on_linux: bool, on_macos: bool, supports_graphs: bool, lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let get = |k: &str| lookup(k);

        let batch64 = is_eq_one(get("BARBATOS_QWEN4_BATCH64").as_deref());
        let batch128 = is_eq_one(get("BARBATOS_QWEN4_BATCH128").as_deref());
        let slots64 = is_eq_one(get("BARBATOS_QWEN4_SLOTS64").as_deref());
        let slots128 = is_eq_one(get("BARBATOS_QWEN4_SLOTS128").as_deref());
        let max_batch_decode = qwen4_max_batch_decode_for(on_linux, batch64, batch128);
        let max_slots = qwen4_max_slots_for(batch64, slots64, batch128, slots128);
        let slots_override = get("BARBATOS_QWEN4_SLOTS").and_then(|s| s.parse::<usize>().ok());
        let prefill_chunk =
            get("BARBATOS_QWEN4_PREFILL_CHUNK").and_then(|s| s.parse::<usize>().ok());
        let default_passes =
            get("BARBATOS_QWEN4_DEFAULT_PASSES").and_then(|s| s.trim().parse::<usize>().ok());
        let loop_adaptive_blend =
            parse_loop_adaptive_blend(get("BARBATOS_QWEN4_LOOP_BLEND").as_deref());

        let disable_spec = get("BARBATOS_QWEN4_DISABLE_SPEC").is_some();
        let disable_batch_spec = get("BARBATOS_QWEN4_DISABLE_BATCH_SPEC").is_some();
        let disable_lookup = get("BARBATOS_QWEN4_DISABLE_LOOKUP").is_some();
        let wide_spec_batch =
            on_linux && is_eq_one(get("BARBATOS_QWEN4_WIDE_SPEC_BATCH").as_deref());
        let spec16 = is_eq_one(get("BARBATOS_QWEN4_SPEC16").as_deref());
        let spec24 = is_eq_one(get("BARBATOS_QWEN4_SPEC24").as_deref());
        let batch_spec_max_b = spec_lane_cap(wide_spec_batch, spec16, spec24);
        let batch_spec_k8 =
            on_linux && parse_default_true_0_false(get("BARBATOS_QWEN4_BATCH_SPEC_K8").as_deref());
        let mixed_spec = on_linux && is_eq_one(get("BARBATOS_QWEN4_MIXED_SPEC").as_deref());
        let packed_verify = on_linux && is_eq_one(get("BARBATOS_QWEN4_PACKED_VERIFY").as_deref());
        let spec_rejection =
            parse_default_true_trimmed_0_false_off(get("BARBATOS_QWEN4_SPEC_REJECTION").as_deref());
        let on_device_accept =
            parse_default_true_0_false(get("BARBATOS_QWEN4_ON_DEVICE_ACCEPT").as_deref());
        let overlap_tap_commit =
            parse_default_true_0_false(get("BARBATOS_QWEN4_OVERLAP_TAP_COMMIT").as_deref());
        let zero_sync_spec =
            parse_default_true_0_false(get("BARBATOS_QWEN4_ZERO_SYNC_SPEC").as_deref());
        let conf_trim = is_eq_one(get("BARBATOS_QWEN4_CONF_TRIM").as_deref());
        let learned_draft = is_eq_one(get("BARBATOS_QWEN4_LEARNED_DRAFT").as_deref());
        let draft_lru =
            parse_default_true_0_false_off(get("BARBATOS_QWEN4_DRAFT_LRU").as_deref());
        let batch_drafts_override = get("BARBATOS_QWEN4_BATCH_DRAFTS")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|d| d.min(QWEN4_BATCH_SPEC_MAX_K - 1));
        let tree_spec_mode =
            parse_tree_spec_mode(on_linux, get("BARBATOS_QWEN4_TREE_SPEC").as_deref());
        let tree_spec_nodes = parse_tree_spec_nodes(get("BARBATOS_QWEN4_TREE_NODES").as_deref());
        let df2_prefill_tail =
            parse_df2_prefill_tail(get("BARBATOS_QWEN4_DF2_PREFILL_TAIL").as_deref());
        let piggyback_df2 =
            parse_default_true_0_false(get("BARBATOS_QWEN4_PIGGYBACK_DF2").as_deref());
        let dflash2_dir = get("BARBATOS_QWEN4_DFLASH2").and_then(|p| {
            let trimmed = p.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });

        // Auto-enable 25..=32 single-pass verify fast paths on Linux whenever K=8 or SPEC16/24
        // can emit 25..=32 verify rows, avoiding the 24-row fallback cliff (still opt-out via =0).
        let auto_verify32 =
            on_linux && (batch_spec_k8 || batch_spec_max_b >= super::QWEN4_BATCH_SPEC_MAX_B_EXTENDED);
        let verify_hc32 = parse_tristate_default(
            get("BARBATOS_QWEN4_VERIFY_HC32").as_deref(),
            auto_verify32,
        );
        let verify_shexp32 = parse_tristate_default(
            get("BARBATOS_QWEN4_VERIFY_SHEXP32").as_deref(),
            auto_verify32,
        );
        let verify_head32 = parse_tristate_default(
            get("BARBATOS_QWEN4_VERIFY_HEAD32").as_deref(),
            auto_verify32,
        );
        let verify_gemm32 = parse_tristate_default(
            get("BARBATOS_QWEN4_VERIFY_GEMM32").as_deref(),
            auto_verify32,
        );
        let verify_bf16_32 = parse_tristate_default(
            get("BARBATOS_QWEN4_VERIFY_BF16_32").as_deref(),
            auto_verify32,
        );
        let gdn_state_fp16 = on_linux && is_eq_one(get("BARBATOS_QWEN4_GDN_STATE_FP16").as_deref());
        // Packed nonuniform verify GDN kernels only support FP32 recurrent state slabs; guard
        // against combining PACKED_VERIFY=1 with GDN_STATE_FP16=1 so state is never misread.
        let packed_verify = if packed_verify && gdn_state_fp16 {
            tracing::warn!(
                "BARBATOS_QWEN4_PACKED_VERIFY=1 is incompatible with BARBATOS_QWEN4_GDN_STATE_FP16=1; disabling packed_verify"
            );
            false
        } else {
            packed_verify
        };
        let nvfp4_dense = on_linux && is_eq_one(get("BARBATOS_QWEN4_NVFP4_DENSE").as_deref());
        let nvfp4_lm_head = on_linux && is_eq_one(get("BARBATOS_QWEN4_NVFP4_LM_HEAD").as_deref());
        let prefill_fp4 = on_linux && is_eq_one(get("BARBATOS_QWEN4_PREFILL_FP4").as_deref());
        let moe_fp4_decode = on_linux && is_eq_one(get("BARBATOS_QWEN4_MOE_FP4_DECODE").as_deref());
        let gdn_fuse_conv = parse_gdn_fuse_conv(get("BARBATOS_QWEN4_GDN_FUSE_CONV").as_deref());
        let fused_moe_router = {
            let router_on =
                parse_default_true_0_false(get("BARBATOS_QWEN4_FUSED_MOE_ROUTER").as_deref());
            let mma_on = match get("BARBATOS_DISABLE_MOE_MMA") {
                Some(v) => v.is_empty() || v == "0",
                None => true,
            };
            let mma_enabled = parse_default_true_0_false(get("BARBATOS_MOE_MMA").as_deref());
            router_on && mma_on && mma_enabled
        };
        let fused_pen_argmax =
            parse_default_true_0_false(get("BARBATOS_QWEN4_FUSED_PEN_ARGMAX").as_deref());

        let profile = is_eq_one(get("BARBATOS_QWEN4_PROFILE").as_deref());
        let batch_prof = is_eq_one(get("BARBATOS_QWEN4_BATCH_PROF").as_deref());
        let graph_probe = is_eq_one(get("BARBATOS_QWEN4_GRAPH_PROBE").as_deref());
        let prewarm_graphs = is_eq_one(get("BARBATOS_QWEN4_PREWARM_GRAPHS").as_deref());
        let graph_piggyback = on_linux
            && parse_default_true_0_false(get("BARBATOS_QWEN4_GRAPH_PIGGYBACK").as_deref());
        let raw_disable_graph = get("BARBATOS_QWEN4_DISABLE_GRAPH");
        let graphs_disabled = raw_disable_graph
            .as_deref()
            .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let graphs_enabled = !graphs_disabled && !profile;
        let forward_graph_disabled = match raw_disable_graph.as_deref() {
            Some(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
            None => !supports_graphs,
        };
        let max_batch_graphs_override =
            parse_max_batch_graphs_env(get("BARBATOS_QWEN4_MAX_BATCH_GRAPHS").as_deref());
        let max_batch_graph_cache =
            max_batch_graph_cache_for(max_batch_decode, max_batch_graphs_override);
        let default_graph_min_free_mib = if on_macos {
            0
        } else {
            QWEN4_GRAPH_CAPTURE_MIN_FREE_MIB_DEFAULT
        };
        let graph_capture_min_free_bytes = parse_mib_bytes(
            get("BARBATOS_QWEN4_GRAPH_MIN_FREE_MIB").as_deref(),
            default_graph_min_free_mib,
        );
        let snap_alloc_min_free_bytes = parse_mib_bytes(
            get("BARBATOS_QWEN4_SNAP_MIN_FREE_MIB").as_deref(),
            QWEN4_SNAP_ALLOC_MIN_FREE_MIB_DEFAULT,
        );
        let paged_kv = is_eq_one(get("BARBATOS_QWEN4_PAGED_KV").as_deref());
        let lazy_ssm_base =
            parse_lazy_ssm_base(on_macos, get("BARBATOS_QWEN4_LAZY_SSM_BASE").as_deref());
        let stateless_idle_secs = get("BARBATOS_QWEN4_STATELESS_IDLE_SECS")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_STATELESS_IDLE_SECS);
        let vmm_min_free_bytes = get("BARBATOS_QWEN4_VMM_MIN_FREE_MIB")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mib| mib.saturating_mul(1024 * 1024));
        let prefix_pool_max =
            parse_prefix_pool_max(get("BARBATOS_QWEN4_PREFIX_POOL_MAX").as_deref());
        let prefix_pool_min_free_bytes = parse_mib_bytes(
            get("BARBATOS_QWEN4_PREFIX_POOL_MIN_FREE_MIB").as_deref(),
            QWEN4_PREFIX_POOL_MIN_FREE_MIB_DEFAULT,
        );

        let async_overlap =
            parse_default_true_trimmed_0_false_off(get("BARBATOS_QWEN4_ASYNC_OVERLAP").as_deref());
        let coalesce_spin_us = get("BARBATOS_QWEN4_COALESCE_SPIN_US")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_COALESCE_SPIN_US)
            .min(500);
        let bg_bypass_limit =
            parse_bg_bypass_limit(get("BARBATOS_QWEN4_BG_BYPASS_LIMIT").as_deref());
        let isolate_zero_draft = is_eq_one(get("BARBATOS_QWEN4_ISOLATE_ZERO_DRAFT").as_deref());
        let bg_defer_max_b = parse_bg_defer_max_b(get("BARBATOS_QWEN4_BG_DEFER_MAX_B").as_deref());
        let bg_piggyback_stride = get("BARBATOS_QWEN4_BG_PIGGYBACK_STRIDE")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_BG_PIGGYBACK_STRIDE)
            .min(32);
        let int_piggyback_stride = get("BARBATOS_QWEN4_INT_PIGGYBACK_STRIDE")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_INT_PIGGYBACK_STRIDE)
            .min(16);
        let disable_piggyback =
            parse_piggyback_disabled(get("BARBATOS_QWEN4_DISABLE_PIGGYBACK").as_deref());
        let interactive_piggyback_chunk = parse_piggyback_chunk(
            get("BARBATOS_QWEN4_PIGGYBACK_CHUNK").as_deref(),
            DEFAULT_INTERACTIVE_PIGGYBACK_CHUNK,
        );
        let bg_piggyback_chunk = parse_piggyback_chunk(
            get("BARBATOS_QWEN4_BG_PIGGYBACK_CHUNK").as_deref(),
            DEFAULT_BG_PIGGYBACK_CHUNK,
        );

        let tir_enabled = parse_default_true_0_false_off(get("BARBATOS_QWEN4_TIR").as_deref());
        let max_tir_hops = get("BARBATOS_QWEN4_MAX_TIR_HOPS")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_TIR_HOPS);
        let dedup_tir_schemas = parse_default_true_trimmed_0_false_off(
            get("BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS").as_deref(),
        );
        let fork_think =
            parse_default_false_trimmed_1_true_on(get("BARBATOS_QWEN4_FORK_THINK").as_deref());
        let default_think_cap = get("BARBATOS_QWEN4_DEFAULT_THINK_CAP")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);

        Self {
            batch64,
            batch128,
            slots64,
            slots128,
            max_batch_decode,
            max_slots,
            slots_override,
            prefill_chunk,
            default_passes,
            loop_adaptive_blend,
            disable_spec,
            disable_batch_spec,
            disable_lookup,
            wide_spec_batch,
            spec16,
            spec24,
            batch_spec_max_b,
            batch_spec_k8,
            mixed_spec,
            packed_verify,
            spec_rejection,
            on_device_accept,
            overlap_tap_commit,
            zero_sync_spec,
            conf_trim,
            learned_draft,
            draft_lru,
            batch_drafts_override,
            tree_spec_mode,
            tree_spec_nodes,
            df2_prefill_tail,
            piggyback_df2,
            dflash2_dir,
            verify_hc32,
            verify_shexp32,
            verify_head32,
            verify_gemm32,
            verify_bf16_32,
            gdn_state_fp16,
            nvfp4_dense,
            nvfp4_lm_head,
            prefill_fp4,
            moe_fp4_decode,
            gdn_fuse_conv,
            fused_moe_router,
            fused_pen_argmax,
            profile,
            batch_prof,
            graph_probe,
            prewarm_graphs,
            graph_piggyback,
            graphs_enabled,
            forward_graph_disabled,
            max_batch_graphs_override,
            max_batch_graph_cache,
            graph_capture_min_free_bytes,
            snap_alloc_min_free_bytes,
            paged_kv,
            lazy_ssm_base,
            stateless_idle_secs,
            vmm_min_free_bytes,
            prefix_pool_max,
            prefix_pool_min_free_bytes,
            async_overlap,
            coalesce_spin_us,
            bg_bypass_limit,
            isolate_zero_draft,
            bg_defer_max_b,
            bg_piggyback_stride,
            int_piggyback_stride,
            disable_piggyback,
            interactive_piggyback_chunk,
            bg_piggyback_chunk,
            tir_enabled,
            max_tir_hops,
            dedup_tir_schemas,
            fork_think,
            default_think_cap,
        }
    }

    /// Parse a fresh [`Qwen4RuntimeConfig`] snapshot from the current process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(
            cfg!(target_os = "linux"),
            cfg!(target_os = "macos"),
            barbatos_cuda_sys::backend_caps().supports_graphs,
            |k| std::env::var(k).ok(),
        )
    }

    /// Process-wide latched [`Qwen4RuntimeConfig`] singleton.
    #[inline]
    pub fn global() -> &'static Self {
        static CONFIG: OnceLock<Qwen4RuntimeConfig> = OnceLock::new();
        CONFIG.get_or_init(Self::from_env)
    }

    /// Effective prefill chunk cap for `forward_tokens_topk` (`1..=QWEN4_MAX_EXEC_ROWS`).
    #[inline]
    pub fn forward_prefill_chunk_cap(&self) -> usize {
        self.prefill_chunk
            .filter(|&v| (1..=QWEN4_MAX_EXEC_ROWS).contains(&v))
            .unwrap_or(QWEN4_MAX_EXEC_ROWS)
    }

    /// Format a compact, grep-friendly diagnostic summary of active Qwen4 runtime settings.
    pub fn summary(&self) -> String {
        let mut s = String::with_capacity(256);
        let _ = write!(
            s,
            "qwen4_runtime_config: batch_cap={} max_slots={} slots_override={:?} prefill_chunk={:?} \
             default_passes={:?} loop_adaptive_blend={} | \
             spec(max_b={} k8={} mixed={} packed={} tree={:?}/{} reject={} on_dev={} overlap_tap={} zero_sync={} conf_trim={} learned={} lru={} batch_drafts={:?} disable_spec={} disable_batch={} disable_lookup={}) | \
             kernels(hc32={} shexp32={} head32={} gemm32={} bf16_32={} gdn_fp16={} nvfp4_dense={} nvfp4_head={} prefill_fp4={} moe_fp4={} gdn_fuse_conv={} fused_moe={} fused_pen={}) | \
             graphs(enabled={} piggy={} max_batch={} prewarm={} probe={} prof={} batch_prof={}) | \
             mem(paged_kv={} lazy_ssm={} idle_s={} prefix_max={} prefix_min_mib={}) | \
             sched(async={} spin_us={} bg_bypass={} iso_zero={} bg_defer={} piggy_disabled={} chunks={}/{} strides={}/{}) | \
             tir(enabled={} max_hops={} dedup={} fork_think={} think_cap={})",
            self.max_batch_decode,
            self.max_slots,
            self.slots_override,
            self.prefill_chunk,
            self.default_passes,
            self.loop_adaptive_blend,
            self.batch_spec_max_b,
            self.batch_spec_k8,
            self.mixed_spec,
            self.packed_verify,
            self.tree_spec_mode,
            self.tree_spec_nodes,
            self.spec_rejection,
            self.on_device_accept,
            self.overlap_tap_commit,
            self.zero_sync_spec,
            self.conf_trim,
            self.learned_draft,
            self.draft_lru,
            self.batch_drafts_override,
            self.disable_spec,
            self.disable_batch_spec,
            self.disable_lookup,
            self.verify_hc32,
            self.verify_shexp32,
            self.verify_head32,
            self.verify_gemm32,
            self.verify_bf16_32,
            self.gdn_state_fp16,
            self.nvfp4_dense,
            self.nvfp4_lm_head,
            self.prefill_fp4,
            self.moe_fp4_decode,
            self.gdn_fuse_conv,
            self.fused_moe_router,
            self.fused_pen_argmax,
            self.graphs_enabled,
            self.graph_piggyback,
            self.max_batch_graph_cache,
            self.prewarm_graphs,
            self.graph_probe,
            self.profile,
            self.batch_prof,
            self.paged_kv,
            self.lazy_ssm_base,
            self.stateless_idle_secs,
            self.prefix_pool_max,
            self.prefix_pool_min_free_bytes / (1024 * 1024),
            self.async_overlap,
            self.coalesce_spin_us,
            self.bg_bypass_limit,
            self.isolate_zero_draft,
            self.bg_defer_max_b,
            self.disable_piggyback,
            self.interactive_piggyback_chunk,
            self.bg_piggyback_chunk,
            self.int_piggyback_stride,
            self.bg_piggyback_stride,
            self.tir_enabled,
            self.max_tir_hops,
            self.dedup_tir_schemas,
            self.fork_think,
            self.default_think_cap,
        );
        s
    }

    /// Emit a structured `tracing::info!` diagnostic summary of this configuration.
    pub fn log_summary(&self) {
        tracing::info!(summary = %self.summary(), "Qwen4 runtime configuration active");
    }
}

/// Convenience accessor for the process-wide latched [`Qwen4RuntimeConfig`].
#[inline]
pub fn global() -> &'static Qwen4RuntimeConfig {
    Qwen4RuntimeConfig::global()
}

// ---------------------------------------------------------------------------
// Dynamic single-var readers (preserve live process-env reads on cold paths
// where callers historically did not latch into a OnceLock)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn slots_override_from_env() -> Option<usize> {
    std::env::var("BARBATOS_QWEN4_SLOTS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
}

#[inline]
pub(crate) fn prefill_chunk_from_env() -> Option<usize> {
    std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
}

#[inline]
pub(crate) fn default_passes_from_env() -> Option<usize> {
    std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
}

#[inline]
pub(crate) fn dflash2_dir_from_env() -> Option<String> {
    std::env::var("BARBATOS_QWEN4_DFLASH2").ok().and_then(|p| {
        let trimmed = p.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

#[inline]
pub(crate) fn loop_adaptive_blend_from_env() -> bool {
    parse_loop_adaptive_blend(std::env::var("BARBATOS_QWEN4_LOOP_BLEND").ok().as_deref())
}

#[inline]
pub(crate) fn paged_kv_from_env() -> bool {
    is_eq_one(std::env::var("BARBATOS_QWEN4_PAGED_KV").ok().as_deref())
}

#[inline]
pub(crate) fn lazy_ssm_base_from_env() -> bool {
    parse_lazy_ssm_base(
        cfg!(target_os = "macos"),
        std::env::var("BARBATOS_QWEN4_LAZY_SSM_BASE")
            .ok()
            .as_deref(),
    )
}

#[inline]
pub(crate) fn graph_probe_from_env() -> bool {
    is_eq_one(std::env::var("BARBATOS_QWEN4_GRAPH_PROBE").ok().as_deref())
}

#[inline]
pub(crate) fn prewarm_graphs_from_env() -> bool {
    is_eq_one(
        std::env::var("BARBATOS_QWEN4_PREWARM_GRAPHS")
            .ok()
            .as_deref(),
    )
}

#[inline]
pub(crate) fn prefix_pool_max_env() -> usize {
    parse_prefix_pool_max(
        std::env::var("BARBATOS_QWEN4_PREFIX_POOL_MAX")
            .ok()
            .as_deref(),
    )
}

#[inline]
pub(crate) fn tir_enabled_from_env() -> bool {
    parse_default_true_0_false_off(std::env::var("BARBATOS_QWEN4_TIR").ok().as_deref())
}

#[inline]
pub(crate) fn max_tir_hops_from_env() -> usize {
    std::env::var("BARBATOS_QWEN4_MAX_TIR_HOPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_TIR_HOPS)
}

#[inline]
pub(crate) fn dedup_tir_schemas_from_env() -> bool {
    parse_default_true_trimmed_0_false_off(
        std::env::var("BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS")
            .ok()
            .as_deref(),
    )
}

#[inline]
pub(crate) fn fork_think_from_env() -> bool {
    parse_default_false_trimmed_1_true_on(
        std::env::var("BARBATOS_QWEN4_FORK_THINK").ok().as_deref(),
    )
}

#[inline]
pub(crate) fn spec_allowed_from_env() -> bool {
    std::env::var("BARBATOS_QWEN4_DISABLE_SPEC").is_err()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn cfg_from(
        on_linux: bool,
        on_macos: bool,
        supports_graphs: bool,
        pairs: &[(&str, &str)],
    ) -> Qwen4RuntimeConfig {
        let map: HashMap<&str, String> = pairs.iter().map(|&(k, v)| (k, v.to_string())).collect();
        Qwen4RuntimeConfig::from_lookup(on_linux, on_macos, supports_graphs, |k| {
            map.get(k).cloned()
        })
    }

    #[test]
    fn defaults_on_linux_cuda_match_legacy_invariants() {
        let cfg = cfg_from(true, false, true, &[]);
        assert!(!cfg.batch64);
        assert!(!cfg.batch128);
        assert!(!cfg.slots64);
        assert!(!cfg.slots128);
        assert_eq!(cfg.max_batch_decode, 24);
        assert_eq!(cfg.max_slots, 32);
        assert_eq!(cfg.slots_override, None);
        assert_eq!(cfg.prefill_chunk, None);
        assert_eq!(cfg.default_passes, None);
        assert!(cfg.loop_adaptive_blend);

        assert!(!cfg.disable_spec);
        assert!(!cfg.disable_batch_spec);
        assert!(!cfg.disable_lookup);
        assert!(!cfg.wide_spec_batch);
        assert_eq!(cfg.batch_spec_max_b, 6);
        assert!(cfg.batch_spec_k8);
        assert!(!cfg.mixed_spec);
        assert!(!cfg.packed_verify);
        assert!(cfg.spec_rejection);
        assert!(cfg.on_device_accept);
        assert!(cfg.overlap_tap_commit);
        assert!(cfg.zero_sync_spec);
        assert!(!cfg.conf_trim);
        assert!(!cfg.learned_draft);
        assert!(cfg.draft_lru);
        assert_eq!(cfg.batch_drafts_override, None);
        assert_eq!(cfg.tree_spec_mode, TreeSpecMode::Off);
        assert_eq!(cfg.tree_spec_nodes, 16);
        assert_eq!(cfg.df2_prefill_tail, 2048);
        assert!(cfg.piggyback_df2);
        assert_eq!(cfg.dflash2_dir, None);

        // Linux default has batch_spec_k8=true, which auto-enables verify_*32 fast paths.
        assert!(cfg.verify_hc32);
        assert!(cfg.verify_shexp32);
        assert!(cfg.verify_head32);
        assert!(cfg.verify_gemm32);
        assert!(cfg.verify_bf16_32);
        assert!(!cfg.gdn_state_fp16);
        assert!(!cfg.nvfp4_dense);
        assert!(!cfg.nvfp4_lm_head);
        assert!(!cfg.prefill_fp4);
        assert!(!cfg.moe_fp4_decode);
        assert!(cfg.gdn_fuse_conv);
        assert!(cfg.fused_moe_router);
        assert!(cfg.fused_pen_argmax);

        assert!(!cfg.profile);
        assert!(!cfg.batch_prof);
        assert!(!cfg.graph_probe);
        assert!(!cfg.prewarm_graphs);
        assert!(cfg.graph_piggyback);
        assert!(cfg.graphs_enabled);
        assert!(!cfg.forward_graph_disabled);
        assert_eq!(cfg.max_batch_graph_cache, 24);
        assert_eq!(cfg.graph_capture_min_free_bytes, 384 * 1024 * 1024);
        assert_eq!(cfg.snap_alloc_min_free_bytes, 1024 * 1024 * 1024);
        assert!(!cfg.paged_kv);
        assert!(!cfg.lazy_ssm_base);
        assert_eq!(cfg.stateless_idle_secs, 300);
        assert_eq!(cfg.vmm_min_free_bytes, None);
        assert_eq!(cfg.prefix_pool_max, 32);
        assert_eq!(cfg.prefix_pool_min_free_bytes, 4096 * 1024 * 1024);

        assert!(cfg.async_overlap);
        assert_eq!(cfg.coalesce_spin_us, 80);
        assert_eq!(cfg.bg_bypass_limit, 0);
        assert!(!cfg.isolate_zero_draft);
        assert_eq!(cfg.bg_defer_max_b, 8);
        assert_eq!(cfg.bg_piggyback_stride, 3);
        assert_eq!(cfg.int_piggyback_stride, 1);
        assert!(!cfg.disable_piggyback);
        assert_eq!(cfg.interactive_piggyback_chunk, 512);
        assert_eq!(cfg.bg_piggyback_chunk, 256);

        assert!(cfg.tir_enabled);
        assert_eq!(cfg.max_tir_hops, 48);
        assert!(cfg.dedup_tir_schemas);
        assert!(!cfg.fork_think);
        assert_eq!(cfg.default_think_cap, 0);
    }

    #[test]
    fn defaults_on_macos_metal_respect_platform_gates() {
        let cfg = cfg_from(
            false,
            true,
            false,
            &[
                ("BARBATOS_QWEN4_BATCH128", "1"),
                ("BARBATOS_QWEN4_WIDE_SPEC_BATCH", "1"),
                ("BARBATOS_QWEN4_SPEC16", "1"),
                ("BARBATOS_QWEN4_SPEC24", "1"),
                ("BARBATOS_QWEN4_MIXED_SPEC", "1"),
                ("BARBATOS_QWEN4_PACKED_VERIFY", "1"),
                ("BARBATOS_QWEN4_GDN_STATE_FP16", "1"),
                ("BARBATOS_QWEN4_NVFP4_DENSE", "1"),
                ("BARBATOS_QWEN4_NVFP4_LM_HEAD", "1"),
                ("BARBATOS_QWEN4_PREFILL_FP4", "1"),
                ("BARBATOS_QWEN4_MOE_FP4_DECODE", "1"),
                ("BARBATOS_QWEN4_TREE_SPEC", "1"),
            ],
        );
        // Linux-only caps stay gated off on macOS.
        assert_eq!(cfg.max_batch_decode, 24);
        assert_eq!(cfg.batch_spec_max_b, 6);
        assert!(!cfg.batch_spec_k8);
        assert!(!cfg.mixed_spec);
        assert!(!cfg.packed_verify);
        assert!(!cfg.graph_piggyback);
        assert!(!cfg.gdn_state_fp16);
        assert!(!cfg.nvfp4_dense);
        assert!(!cfg.nvfp4_lm_head);
        assert_eq!(cfg.tree_spec_mode, TreeSpecMode::Off);
        // macOS defaults: lazy_ssm_base=true, graph min free=0, forward_graph_disabled=!supports_graphs.
        assert!(cfg.lazy_ssm_base);
        assert_eq!(cfg.graph_capture_min_free_bytes, 0);
        assert!(cfg.forward_graph_disabled);
        // Slots pool cap is not Linux-gated.
        assert_eq!(cfg.max_slots, 128);
    }

    #[test]
    fn overrides_and_clamping_rules_apply_cleanly() {
        let cfg = cfg_from(
            true,
            false,
            true,
            &[
                ("BARBATOS_QWEN4_BATCH128", "1"),
                ("BARBATOS_QWEN4_SLOTS", "48"),
                ("BARBATOS_QWEN4_PREFILL_CHUNK", "1024"),
                ("BARBATOS_QWEN4_DEFAULT_PASSES", " 2 "),
                ("BARBATOS_QWEN4_LOOP_BLEND", "STATIC"),
                ("BARBATOS_QWEN4_WIDE_SPEC_BATCH", "1"),
                ("BARBATOS_QWEN4_SPEC16", "1"),
                ("BARBATOS_QWEN4_SPEC24", "1"),
                ("BARBATOS_QWEN4_BATCH_SPEC_K8", "false"),
                ("BARBATOS_QWEN4_MIXED_SPEC", "1"),
                ("BARBATOS_QWEN4_PACKED_VERIFY", "1"),
                ("BARBATOS_QWEN4_SPEC_REJECTION", " off "),
                ("BARBATOS_QWEN4_ON_DEVICE_ACCEPT", "0"),
                ("BARBATOS_QWEN4_OVERLAP_TAP_COMMIT", "FALSE"),
                ("BARBATOS_QWEN4_ZERO_SYNC_SPEC", "0"),
                ("BARBATOS_QWEN4_CONF_TRIM", "1"),
                ("BARBATOS_QWEN4_LEARNED_DRAFT", "1"),
                ("BARBATOS_QWEN4_DRAFT_LRU", "1"),
                ("BARBATOS_QWEN4_BATCH_DRAFTS", "99"),
                ("BARBATOS_QWEN4_TREE_SPEC", "sampled"),
                ("BARBATOS_QWEN4_TREE_NODES", "999"),
                ("BARBATOS_QWEN4_DF2_PREFILL_TAIL", "16"),
                ("BARBATOS_QWEN4_PIGGYBACK_DF2", "0"),
                ("BARBATOS_QWEN4_DFLASH2", " /models/df2 "),
                ("BARBATOS_QWEN4_VERIFY_HC32", "1"),
                ("BARBATOS_QWEN4_VERIFY_SHEXP32", "1"),
                ("BARBATOS_QWEN4_VERIFY_HEAD32", "1"),
                ("BARBATOS_QWEN4_VERIFY_GEMM32", "1"),
                ("BARBATOS_QWEN4_VERIFY_BF16_32", "1"),
                ("BARBATOS_QWEN4_GDN_STATE_FP16", "1"),
                ("BARBATOS_QWEN4_NVFP4_DENSE", "1"),
                ("BARBATOS_QWEN4_NVFP4_LM_HEAD", "1"),
                ("BARBATOS_QWEN4_PREFILL_FP4", "1"),
                ("BARBATOS_QWEN4_MOE_FP4_DECODE", "1"),
                ("BARBATOS_QWEN4_GDN_FUSE_CONV", " False "),
                ("BARBATOS_QWEN4_FUSED_MOE_ROUTER", "0"),
                ("BARBATOS_QWEN4_FUSED_PEN_ARGMAX", "false"),
                ("BARBATOS_QWEN4_PROFILE", "1"),
                ("BARBATOS_QWEN4_BATCH_PROF", "1"),
                ("BARBATOS_QWEN4_GRAPH_PROBE", "1"),
                ("BARBATOS_QWEN4_PREWARM_GRAPHS", "1"),
                ("BARBATOS_QWEN4_GRAPH_PIGGYBACK", "0"),
                ("BARBATOS_QWEN4_MAX_BATCH_GRAPHS", "12"),
                ("BARBATOS_QWEN4_GRAPH_MIN_FREE_MIB", "512"),
                ("BARBATOS_QWEN4_SNAP_MIN_FREE_MIB", "2048"),
                ("BARBATOS_QWEN4_PAGED_KV", "1"),
                ("BARBATOS_QWEN4_LAZY_SSM_BASE", "true"),
                ("BARBATOS_QWEN4_STATELESS_IDLE_SECS", "0"),
                ("BARBATOS_QWEN4_VMM_MIN_FREE_MIB", "3072"),
                ("BARBATOS_QWEN4_PREFIX_POOL_MAX", "0"),
                ("BARBATOS_QWEN4_PREFIX_POOL_MIN_FREE_MIB", "1024"),
                ("BARBATOS_QWEN4_ASYNC_OVERLAP", "0"),
                ("BARBATOS_QWEN4_COALESCE_SPIN_US", "9999"),
                ("BARBATOS_QWEN4_BG_BYPASS_LIMIT", "5"),
                ("BARBATOS_QWEN4_ISOLATE_ZERO_DRAFT", "1"),
                ("BARBATOS_QWEN4_BG_DEFER_MAX_B", "999"),
                ("BARBATOS_QWEN4_BG_PIGGYBACK_STRIDE", "99"),
                ("BARBATOS_QWEN4_INT_PIGGYBACK_STRIDE", "99"),
                ("BARBATOS_QWEN4_DISABLE_PIGGYBACK", "1"),
                ("BARBATOS_QWEN4_PIGGYBACK_CHUNK", "8"),
                ("BARBATOS_QWEN4_BG_PIGGYBACK_CHUNK", "4096"),
                ("BARBATOS_QWEN4_TIR", "off"),
                ("BARBATOS_QWEN4_MAX_TIR_HOPS", "12"),
                ("BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS", "false"),
                ("BARBATOS_QWEN4_FORK_THINK", " on "),
                ("BARBATOS_QWEN4_DEFAULT_THINK_CAP", " 4096 "),
                ("BARBATOS_QWEN4_DISABLE_SPEC", ""),
                ("BARBATOS_QWEN4_DISABLE_BATCH_SPEC", "1"),
                ("BARBATOS_QWEN4_DISABLE_LOOKUP", "1"),
            ],
        );

        assert_eq!(cfg.max_batch_decode, 128);
        assert_eq!(cfg.max_slots, 128);
        assert_eq!(cfg.slots_override, Some(48));
        assert_eq!(cfg.prefill_chunk, Some(1024));
        assert_eq!(cfg.forward_prefill_chunk_cap(), 1024);
        assert_eq!(cfg.default_passes, Some(2));
        assert!(!cfg.loop_adaptive_blend);

        assert_eq!(cfg.batch_spec_max_b, 24);
        assert!(!cfg.batch_spec_k8);
        assert!(cfg.mixed_spec);
        // PACKED_VERIFY=1 is automatically disabled when GDN_STATE_FP16=1 is also set.
        assert!(!cfg.packed_verify);
        assert!(!cfg.spec_rejection);
        assert!(!cfg.on_device_accept);
        assert!(!cfg.overlap_tap_commit);
        assert!(!cfg.zero_sync_spec);
        assert!(cfg.conf_trim);
        assert!(cfg.learned_draft);
        assert!(cfg.draft_lru);
        assert_eq!(cfg.batch_drafts_override, Some(QWEN4_BATCH_SPEC_MAX_K - 1));
        assert_eq!(cfg.tree_spec_mode, TreeSpecMode::SampledOnly);
        assert_eq!(cfg.tree_spec_nodes, 24);
        assert_eq!(cfg.df2_prefill_tail, 64);
        assert!(!cfg.piggyback_df2);
        assert_eq!(cfg.dflash2_dir.as_deref(), Some("/models/df2"));

        assert!(cfg.verify_hc32);
        assert!(cfg.verify_shexp32);
        assert!(cfg.verify_head32);
        assert!(cfg.verify_gemm32);
        assert!(cfg.verify_bf16_32);
        assert!(cfg.gdn_state_fp16);
        assert!(cfg.nvfp4_dense);
        assert!(cfg.nvfp4_lm_head);
        assert!(cfg.prefill_fp4);
        assert!(cfg.moe_fp4_decode);
        assert!(!cfg.gdn_fuse_conv);
        assert!(!cfg.fused_moe_router);
        assert!(!cfg.fused_pen_argmax);

        assert!(cfg.profile);
        assert!(cfg.batch_prof);
        assert!(cfg.graph_probe);
        assert!(cfg.prewarm_graphs);
        assert!(!cfg.graph_piggyback);
        assert!(!cfg.graphs_enabled);
        assert_eq!(cfg.max_batch_graph_cache, 12);
        assert_eq!(cfg.graph_capture_min_free_bytes, 512 * 1024 * 1024);
        assert_eq!(cfg.snap_alloc_min_free_bytes, 2048 * 1024 * 1024);
        assert!(cfg.paged_kv);
        assert!(cfg.lazy_ssm_base);
        assert_eq!(cfg.stateless_idle_secs, 0);
        assert_eq!(cfg.vmm_min_free_bytes, Some(3072 * 1024 * 1024));
        assert_eq!(cfg.prefix_pool_max, 0);
        assert_eq!(cfg.prefix_pool_min_free_bytes, 1024 * 1024 * 1024);

        assert!(!cfg.async_overlap);
        assert_eq!(cfg.coalesce_spin_us, 500);
        assert_eq!(cfg.bg_bypass_limit, 5);
        assert!(cfg.isolate_zero_draft);
        assert_eq!(cfg.bg_defer_max_b, QWEN4_MAX_BATCH_DECODE_64);
        assert_eq!(cfg.bg_piggyback_stride, 32);
        assert_eq!(cfg.int_piggyback_stride, 16);
        assert!(cfg.disable_piggyback);
        assert_eq!(cfg.interactive_piggyback_chunk, 16);
        assert_eq!(cfg.bg_piggyback_chunk, 1024);

        assert!(!cfg.tir_enabled);
        assert_eq!(cfg.max_tir_hops, 12);
        assert!(!cfg.dedup_tir_schemas);
        assert!(cfg.fork_think);
        assert_eq!(cfg.default_think_cap, 4096);
        assert!(cfg.disable_spec);
        assert!(cfg.disable_batch_spec);
        assert!(cfg.disable_lookup);
    }

    #[test]
    fn fused_moe_router_and_disable_graph_edge_cases() {
        let mma_disabled = cfg_from(true, false, true, &[("BARBATOS_DISABLE_MOE_MMA", "1")]);
        assert!(!mma_disabled.fused_moe_router);

        let mma_off = cfg_from(true, false, true, &[("BARBATOS_MOE_MMA", "false")]);
        assert!(!mma_off.fused_moe_router);

        let empty_disable = cfg_from(true, false, true, &[("BARBATOS_QWEN4_DISABLE_GRAPH", "")]);
        // Exact legacy parity: `graphs.rs` ignores empty string, while `forward.rs` disables on `""`.
        assert!(empty_disable.graphs_enabled);
        assert!(empty_disable.forward_graph_disabled);

        let explicit_zero = cfg_from(true, false, false, &[("BARBATOS_QWEN4_DISABLE_GRAPH", "0")]);
        assert!(explicit_zero.graphs_enabled);
        assert!(!explicit_zero.forward_graph_disabled);

        let invalid_nums = cfg_from(
            true,
            false,
            true,
            &[
                ("BARBATOS_QWEN4_BG_BYPASS_LIMIT", "not-a-num"),
                ("BARBATOS_QWEN4_PREFILL_CHUNK", "0"),
                ("BARBATOS_QWEN4_DFLASH2", "   "),
            ],
        );
        assert_eq!(invalid_nums.bg_bypass_limit, 0);
        assert_eq!(
            invalid_nums.forward_prefill_chunk_cap(),
            QWEN4_MAX_EXEC_ROWS
        );
        assert_eq!(invalid_nums.dflash2_dir, None);
    }

    #[test]
    fn summary_contains_key_diagnostic_fields() {
        let cfg = cfg_from(true, false, true, &[("BARBATOS_QWEN4_PAGED_KV", "1")]);
        let summary = cfg.summary();
        assert!(summary.contains("qwen4_runtime_config:"));
        assert!(summary.contains("batch_cap=24"));
        assert!(summary.contains("max_slots=32"));
        assert!(summary.contains("paged_kv=true"));
        assert!(summary.contains("tir(enabled=true"));
    }

    #[test]
    fn verify32_auto_enable_and_opt_out_and_packed_fp16_guard() {
        // Explicit opt-out of K=8 without SPEC16 leaves verify32 off unless requested.
        let legacy = cfg_from(true, false, true, &[("BARBATOS_QWEN4_BATCH_SPEC_K8", "0")]);
        assert!(!legacy.verify_hc32);
        assert!(!legacy.verify_bf16_32);

        // SPEC16 without K=8 still auto-enables all 5 verify32 paths.
        let spec16 = cfg_from(
            true,
            false,
            true,
            &[
                ("BARBATOS_QWEN4_BATCH_SPEC_K8", "0"),
                ("BARBATOS_QWEN4_WIDE_SPEC_BATCH", "1"),
                ("BARBATOS_QWEN4_SPEC16", "1"),
                ("BARBATOS_QWEN4_VERIFY_BF16_32", "0"),
                ("BARBATOS_QWEN4_DRAFT_LRU", "0"),
            ],
        );
        assert!(spec16.verify_hc32);
        assert!(spec16.verify_shexp32);
        assert!(spec16.verify_head32);
        assert!(spec16.verify_gemm32);
        assert!(!spec16.verify_bf16_32);
        assert!(!spec16.draft_lru);

        // PACKED_VERIFY works alone, but is disabled when combined with GDN_STATE_FP16=1.
        let packed_only = cfg_from(true, false, true, &[("BARBATOS_QWEN4_PACKED_VERIFY", "1")]);
        assert!(packed_only.packed_verify);
        let conflict = cfg_from(
            true,
            false,
            true,
            &[
                ("BARBATOS_QWEN4_PACKED_VERIFY", "1"),
                ("BARBATOS_QWEN4_GDN_STATE_FP16", "1"),
            ],
        );
        assert!(conflict.gdn_state_fp16);
        assert!(!conflict.packed_verify);
    }
}
