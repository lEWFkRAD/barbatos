//! CUDA Graph decode capture + bounded LRU cache for Muse Glimmer 1.5 30B.
//!
//! A pure decode step (`rows = B` single-token rows, one per active session,
//! every row sampled in flat order) is captured as ONE monolithic
//! `CudaGraphExec` covering embedding + all 52 layers + final norm + LM head +
//! logits softcap + GPU sampling. Replaying it is a single `cudaGraphLaunch`
//! (~770 kernel nodes), which removes the whole CPU launch cost that otherwise
//! caps B=1 decode on Blackwell.
//!
//! Replay correctness relies on three fixed-address contracts owned by
//! [`super::scratch`] and [`super::kv_pool`]:
//!
//! * `tokens_dev`, `slot_ids_dev`, `positions_dev`, `sample_params_dev` and
//!   `sampled_ids_dev` live at fixed device addresses; the executor uploads new
//!   values into those exact buffers before every launch, so no graph-node
//!   parameter ever needs patching.
//! * The KV pointer tables (`slot_k_ptrs` / `slot_v_ptrs`) are pre-built at
//!   pool construction and never move.
//! * Everything the graph captures is a pure function of the key below, so
//!   `(rows, n_sample, kv_nvfp4, ablation, taps, fused_qkvg, fused_gate_up,
//!   sample_topkp, use_lt_mlp, use_lt_attn, use_splitk)` is a sufficient cache key.
//!
//! This module owns the key, eligibility gating, env parsing and the bounded
//! LRU cache; the capture orchestration lives in [`super::forward`].

use std::collections::HashMap;
use std::sync::OnceLock;

use barbatos_cuda_sys::CudaGraphExec;

use super::forward::ForwardBatch;
use super::scratch::{GLIMMER_GRAPH_MAX_ROWS, GLIMMER_SAMPLE_PARAMS_BYTES};

/// Env switch: default ON for pure decode; `0`/`false`/`off`/`no` forces eager.
pub const GLIMMER_CUDA_GRAPHS_ENV: &str = "BARBATOS_GLIMMER_CUDA_GRAPHS";
/// Maximum number of captured graphs kept resident (one per (rows, flags)).
pub const GLIMMER_GRAPH_MAX_CACHE_ENTRIES: usize = 128;

/// Parse `BARBATOS_GLIMMER_CUDA_GRAPHS`. Unset = enabled; only explicit
/// false-y spellings disable graphs.
pub fn parse_cuda_graphs_env(value: Option<&str>) -> bool {
    match value {
        None => true,
        Some(v) => {
            let t = v.trim();
            !(t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("off")
                || t.eq_ignore_ascii_case("no"))
        }
    }
}

/// True when `BARBATOS_GLIMMER_CUDA_GRAPHS` is unset or enabled (cached once).
#[inline]
pub fn cuda_graphs_enabled_by_env() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| {
        parse_cuda_graphs_env(std::env::var(GLIMMER_CUDA_GRAPHS_ENV).ok().as_deref())
    })
}

/// Combine the env gate with the eager-only gates (timing profile, capture
/// failure fallback).
#[inline]
pub fn graphs_allowed(env_enabled: bool, timing_profile_enabled: bool) -> bool {
    env_enabled && !timing_profile_enabled
}

/// Static execution flags that change the captured kernel sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct GlimmerGraphFlags {
    /// True when the KV pool stores global K/V as QAD NVFP4.
    pub kv_nvfp4: bool,
    /// True when the runtime ablation vectors are loaded.
    pub ablation: bool,
    /// True when the DFlash-2 5-layer hidden taps are copied.
    pub taps: bool,
    /// True when `qkvg_proj` is one fused NVFP4 matrix.
    pub fused_qkvg: bool,
    /// True when `gate_up_proj` is one fused NVFP4 matrix.
    pub fused_gate_up: bool,
    /// True when the tail samples with `barbatos_sample_topkp_f32` (otherwise
    /// `barbatos_glimmer_argmax_f32`).
    pub sample_topkp: bool,
    /// True when the MLP sublayer runs through the native Blackwell cublasLt
    /// NVFP4 W4A4 engine (fused GateUp -> SwiGLU quant -> Down).
    pub use_lt_mlp: bool,
    /// True when the attention sublayer runs through the native Blackwell
    /// cublasLt NVFP4 W4A4 engine (fused QKVG -> split_qkvg BF16, O_proj).
    pub use_lt_attn: bool,
    /// True when GQA decodes with the FlashDecoding Split-K kernel.
    pub use_splitk: bool,
    /// True when CUDA-graph-capturable device-indirect Tensor Core FA2 verify
    /// split-K is enabled for uniform contiguous decode/verify runs.
    pub use_fa2_verify: bool,
}

/// Cache key for a captured decode graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlimmerGraphKey {
    /// Total flat-batch rows (== number of decode sessions).
    pub rows: usize,
    /// Number of rows whose logits are computed (== `rows` for pure decode).
    pub n_sample: usize,
    pub flags: GlimmerGraphFlags,
    /// Number of transformer layers captured (`52`; part of the key so a
    /// partial-layer capture can never alias a full one).
    pub n_layers: usize,
    /// Uniform contiguous per-slot run length for device-indirect FA2 verify
    /// (`0` = disabled/scalar fallback, `1` = pure decode, `K+1` = speculative
    /// verify where every slot has `K+1` consecutive positions).
    pub fa2_run_len: usize,
    /// Dense LoRA overlay ID (`0` = base model; `!= 0` isolates graph keys and
    /// forces eager bypass in `graph_key_for_batch_with_overlay`).
    pub overlay_id: u64,
}

impl GlimmerGraphKey {
    #[inline]
    pub fn new(rows: usize, n_sample: usize, flags: GlimmerGraphFlags, n_layers: usize) -> Self {
        Self {
            rows,
            n_sample,
            flags,
            n_layers,
            fa2_run_len: 0,
            overlay_id: 0,
        }
    }

    #[inline]
    pub fn with_fa2_run_len(
        rows: usize,
        n_sample: usize,
        flags: GlimmerGraphFlags,
        n_layers: usize,
        fa2_run_len: usize,
    ) -> Self {
        Self {
            rows,
            n_sample,
            flags,
            n_layers,
            fa2_run_len,
            overlay_id: 0,
        }
    }

    #[inline]
    pub fn with_overlay(mut self, overlay_id: u64) -> Self {
        self.overlay_id = overlay_id;
        self
    }

    #[inline]
    pub fn with_fa2_run_len_and_overlay(
        rows: usize,
        n_sample: usize,
        flags: GlimmerGraphFlags,
        n_layers: usize,
        fa2_run_len: usize,
        overlay_id: u64,
    ) -> Self {
        Self {
            rows,
            n_sample,
            flags,
            n_layers,
            fa2_run_len,
            overlay_id,
        }
    }
}

/// Detect whether `(slot_ids, positions)` consists of `n_runs = rows / run_len`
/// uniform contiguous single-slot runs (each run has constant `slot_id >= 0`
/// and consecutive `positions[r*run_len + k] == positions[r*run_len] + k >= 0`).
///
/// Pure decode batches (`B` independent slots of length 1) return `Some(1)`;
/// DFlash-2 speculative verify batches (`B` slots of `K+1` consecutive tokens)
/// return `Some(K + 1)`; irregular mixed batches return `None`.
pub fn detect_uniform_fa2_run_len(slot_ids: &[i32], positions: &[i32]) -> Option<usize> {
    let rows = slot_ids.len();
    if rows == 0 || positions.len() != rows {
        return None;
    }
    if slot_ids[0] < 0 || positions[0] < 0 {
        return None;
    }
    let s0 = slot_ids[0];
    let p0 = positions[0];
    let mut r0 = 1usize;
    while r0 < rows && slot_ids[r0] == s0 && positions[r0] == p0 + r0 as i32 {
        r0 += 1;
    }
    if !rows.is_multiple_of(r0) {
        return None;
    }
    let n_runs = rows / r0;
    for run in 1..n_runs {
        let base = run * r0;
        let sr = slot_ids[base];
        let pr = positions[base];
        if sr < 0 || pr < 0 {
            return None;
        }
        for k in 1..r0 {
            if slot_ids[base + k] != sr || positions[base + k] != pr + k as i32 {
                return None;
            }
        }
    }
    Some(r0)
}

/// Byte size of the per-row sampling params the graph reads.
#[inline]
pub fn sample_params_bytes(n_sample: usize) -> usize {
    n_sample * GLIMMER_SAMPLE_PARAMS_BYTES
}

/// Build the cache key for `batch` if it is eligible for graph replay.
///
/// Eligibility (all required):
/// * `1 <= rows <= GLIMMER_GRAPH_MAX_ROWS` (512),
/// * every row is sampled in flat order (`sample_rows` is `None` or exactly
///   `0..rows`), so the captured LM head + sampling tail needs no host gather,
/// * `n_layers > 0` and all layers run.
///
/// Prefill chunks (`sample_rows.len() < rows`) and mixed batches are never
/// eligible because their tail row set is data-dependent.
pub fn graph_key_for_batch(
    batch: &ForwardBatch<'_>,
    flags: GlimmerGraphFlags,
    n_layers: usize,
) -> Option<GlimmerGraphKey> {
    graph_key_for_batch_with_overlay(batch, flags, n_layers, 0)
}

/// Overlay-aware variant of [`graph_key_for_batch`]: forces eager bypass
/// (`None`) whenever `overlay_id != 0` so base CUDA graphs never replay on
/// dense LoRA slots or vice versa.
pub fn graph_key_for_batch_with_overlay(
    batch: &ForwardBatch<'_>,
    flags: GlimmerGraphFlags,
    n_layers: usize,
    overlay_id: u64,
) -> Option<GlimmerGraphKey> {
    if overlay_id != 0 {
        return None;
    }
    let rows = batch.tokens.len();
    if rows == 0 || rows > GLIMMER_GRAPH_MAX_ROWS {
        return None;
    }
    if n_layers == 0 {
        return None;
    }
    if batch.slot_ids.len() != rows || batch.positions.len() != rows {
        return None;
    }
    match batch.sample_rows {
        None => {}
        Some(sr) if sr.len() != rows || sr.iter().enumerate().any(|(k, &r)| k != r) => {
            return None;
        }
        Some(_) => {}
    }
    let fa2_run_len = if flags.use_fa2_verify {
        detect_uniform_fa2_run_len(batch.slot_ids, batch.positions).unwrap_or(0)
    } else {
        0
    };
    Some(GlimmerGraphKey::with_fa2_run_len_and_overlay(
        rows,
        rows,
        flags,
        n_layers,
        fa2_run_len,
        overlay_id,
    ))
}

struct CacheSlot<V> {
    value: V,
    last_used: u64,
}

/// Bounded LRU cache of captured `CudaGraphExec`s keyed by [`GlimmerGraphKey`].
///
/// Generic over the payload so key and LRU behaviour are unit-testable
/// without a GPU.
pub struct GlimmerGraphCache<V = CudaGraphExec> {
    entries: HashMap<GlimmerGraphKey, CacheSlot<V>>,
    clock: u64,
    max_entries: usize,
    /// Graphs instantiated by this cache.
    pub captures: u64,
    /// Graph launches performed from this cache.
    pub replays: u64,
    /// Fallbacks to eager execution after a capture failure.
    pub fallbacks: u64,
    backoff: CaptureBackoff,
}

/// Pause between capture attempts after a failure. A capture can fail for a passing reason, such
/// as no free GPU memory, so it is tried again later: after 30 s, then twice as long each time up
/// to 10 minutes, until one works.
#[derive(Debug, Default)]
pub struct CaptureBackoff {
    failures: u32,
    retry_at: Option<std::time::Instant>,
}

impl CaptureBackoff {
    const FIRST_WAIT_SECS: u64 = 30;
    const MAX_WAIT_SECS: u64 = 600;

    pub fn paused(&self) -> bool {
        self.paused_at(std::time::Instant::now())
    }

    pub fn paused_at(&self, now: std::time::Instant) -> bool {
        self.retry_at.is_some_and(|t| now < t)
    }

    /// Returns `true` for the first failure in a row.
    pub fn fail(&mut self) -> bool {
        self.fail_at(std::time::Instant::now())
    }

    pub fn fail_at(&mut self, now: std::time::Instant) -> bool {
        let first = self.failures == 0;
        let wait = (Self::FIRST_WAIT_SECS << self.failures.min(8)).min(Self::MAX_WAIT_SECS);
        self.failures = self.failures.saturating_add(1);
        self.retry_at = Some(now + std::time::Duration::from_secs(wait));
        first
    }

    pub fn succeed(&mut self) {
        *self = Self::default();
    }
}

impl<V> GlimmerGraphCache<V> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
            max_entries,
            captures: 0,
            replays: 0,
            fallbacks: 0,
            backoff: CaptureBackoff::default(),
        }
    }

    /// Default cache with [`GLIMMER_GRAPH_MAX_CACHE_ENTRIES`] slots.
    pub fn with_default_capacity() -> Self {
        Self::new(GLIMMER_GRAPH_MAX_CACHE_ENTRIES)
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drop every cached graph (KV pool resize, weight re-fuse, device reset).
    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        n
    }

    /// Whether new captures are paused after a failure. Graphs already cached still replay.
    #[inline]
    pub fn capture_disabled(&self) -> bool {
        self.backoff.paused()
    }

    /// Pause capture after a failure and count the fallback. Returns `true` for the first
    /// failure in a row, so the caller logs one warning.
    pub fn disable_after_failure(&mut self) -> bool {
        self.fallbacks = self.fallbacks.saturating_add(1);
        self.backoff.fail()
    }

    /// Look up `key`, touching its LRU recency.
    pub fn get(&mut self, key: GlimmerGraphKey) -> Option<&mut V> {
        let clock = self.next_clock();
        match self.entries.get_mut(&key) {
            Some(slot) => {
                slot.last_used = clock;
                Some(&mut slot.value)
            }
            None => None,
        }
    }

    /// Insert `value` under `key`, evicting the least-recently-used entry when
    /// the cache is at capacity.
    pub fn insert(&mut self, key: GlimmerGraphKey, value: V) {
        if self.max_entries == 0 {
            return;
        }
        let clock = self.next_clock();
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            if let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, slot)| slot.last_used)
                .map(|(k, _)| *k)
            {
                self.entries.remove(&victim);
            }
        }
        self.entries.insert(
            key,
            CacheSlot {
                value,
                last_used: clock,
            },
        );
    }

    pub fn remove(&mut self, key: GlimmerGraphKey) -> bool {
        self.entries.remove(&key).is_some()
    }

    pub fn contains_key(&self, key: GlimmerGraphKey) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn record_captures(&mut self, count: u64) {
        self.backoff.succeed();
        self.captures = self.captures.saturating_add(count);
    }

    pub fn record_replays(&mut self, count: u64) {
        self.replays = self.replays.saturating_add(count);
    }

    #[inline]
    fn next_clock(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}

impl<V> Default for GlimmerGraphCache<V> {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn flags() -> GlimmerGraphFlags {
        GlimmerGraphFlags {
            kv_nvfp4: true,
            ablation: true,
            taps: false,
            fused_qkvg: true,
            fused_gate_up: true,
            sample_topkp: false,
            use_lt_mlp: false,
            use_lt_attn: false,
            use_splitk: false,
            use_fa2_verify: false,
        }
    }

    fn batch_of<'a>(
        slot: &'a [i32],
        pos: &'a [i32],
        tok: &'a [i32],
        sr: Option<&'a [usize]>,
    ) -> ForwardBatch<'a> {
        ForwardBatch {
            slot_ids: slot,
            positions: pos,
            tokens: tok,
            sample_rows: sr,
        }
    }

    #[test]
    fn env_parsing_defaults_on_and_honours_explicit_off() {
        assert!(parse_cuda_graphs_env(None));
        assert!(parse_cuda_graphs_env(Some("1")));
        assert!(parse_cuda_graphs_env(Some("true")));
        assert!(parse_cuda_graphs_env(Some("")));
        assert!(!parse_cuda_graphs_env(Some("0")));
        assert!(!parse_cuda_graphs_env(Some("false")));
        assert!(!parse_cuda_graphs_env(Some("OFF")));
        assert!(!parse_cuda_graphs_env(Some(" no ")));
        assert!(graphs_allowed(true, false));
        assert!(!graphs_allowed(true, true));
        assert!(!graphs_allowed(false, false));
        assert_eq!(GLIMMER_CUDA_GRAPHS_ENV, "BARBATOS_GLIMMER_CUDA_GRAPHS");
        assert_eq!(GLIMMER_GRAPH_MAX_ROWS, 640);
    }

    #[test]
    fn b640_decode_is_graph_eligible_and_641_is_rejected() {
        let rows = 640usize;
        let all: Vec<i32> = (0..rows as i32).collect();
        let b = batch_of(&all, &all, &all, None);
        let k = graph_key_for_batch(&b, flags(), 52).expect("B=640 decode graph eligible");
        assert_eq!(k.rows, 640);
        assert_eq!(k.n_sample, 640);
        // Sample-params tail is B * 32 B.
        assert_eq!(sample_params_bytes(640), 20_480);
        let rows_641 = 641usize;
        let over: Vec<i32> = (0..rows_641 as i32).collect();
        let b641 = batch_of(&over, &over, &over, None);
        assert_eq!(graph_key_for_batch(&b641, flags(), 52), None);
    }

    #[test]
    fn decode_batches_are_eligible_and_prefill_is_not() {
        let rows = 8usize;
        let slot: Vec<i32> = (0..rows as i32).collect();
        let pos: Vec<i32> = (0..rows as i32).map(|i| 100 + i).collect();
        let tok: Vec<i32> = (0..rows as i32).map(|i| 7 + i).collect();
        let all: Vec<usize> = (0..rows).collect();

        let b = batch_of(&slot, &pos, &tok, None);
        let k = graph_key_for_batch(&b, flags(), 52).unwrap();
        assert_eq!(k.rows, rows);
        assert_eq!(k.n_sample, rows);
        assert_eq!(k.n_layers, 52);
        assert_eq!(k.flags, flags());

        // Explicit identity sample_rows is equally eligible and same key.
        let b2 = batch_of(&slot, &pos, &tok, Some(&all));
        assert_eq!(graph_key_for_batch(&b2, flags(), 52), Some(k));

        // Prefill chunk: only the last row sampled -> not eligible.
        let tail_only = [rows - 1];
        let b3 = batch_of(&slot, &pos, &tok, Some(&tail_only));
        assert_eq!(graph_key_for_batch(&b3, flags(), 52), None);

        // Mixed subset (increasing but not identity) -> not eligible.
        let sub = [1usize, 3, 5];
        let b4 = batch_of(&slot, &pos, &tok, Some(&sub));
        assert_eq!(graph_key_for_batch(&b4, flags(), 52), None);

        // Reordered identity -> not eligible.
        let reord = [1usize, 0, 2, 3, 4, 5, 6, 7];
        let b5 = batch_of(&slot, &pos, &tok, Some(&reord));
        assert_eq!(graph_key_for_batch(&b5, flags(), 52), None);
    }

    #[test]
    fn graph_rows_are_bounded_at_the_decode_limit() {
        for rows in [1usize, 2, 32, 63, 64, 128, 256, 384, 512, 640] {
            let slot: Vec<i32> = (0..rows as i32).collect();
            let pos = slot.clone();
            let tok = slot.clone();
            let b = batch_of(&slot, &pos, &tok, None);
            let k = graph_key_for_batch(&b, flags(), 52).expect("eligible decode");
            assert_eq!(k.rows, rows);
        }
        let rows = 641usize;
        let slot: Vec<i32> = (0..rows as i32).collect();
        let b = batch_of(&slot, &slot, &slot, None);
        assert_eq!(graph_key_for_batch(&b, flags(), 52), None);
        // Empty batch / zero layers are never eligible.
        let b0 = batch_of(&[], &[], &[], None);
        assert_eq!(graph_key_for_batch(&b0, flags(), 52), None);
        let rows = 4usize;
        let slot: Vec<i32> = (0..rows as i32).collect();
        let b4 = batch_of(&slot, &slot, &slot, None);
        assert_eq!(graph_key_for_batch(&b4, flags(), 0), None);
        // Length mismatch is rejected.
        let short = [0i32, 1];
        let b_bad = batch_of(&short, &slot, &slot, None);
        assert_eq!(graph_key_for_batch(&b_bad, flags(), 52), None);
    }

    #[test]
    fn every_static_flag_namespaces_the_key() {
        let base = GlimmerGraphFlags::default();
        let k0 = GlimmerGraphKey::new(4, 4, base, 52);
        let variants = [
            GlimmerGraphFlags {
                kv_nvfp4: true,
                ..base
            },
            GlimmerGraphFlags {
                ablation: true,
                ..base
            },
            GlimmerGraphFlags { taps: true, ..base },
            GlimmerGraphFlags {
                fused_qkvg: true,
                ..base
            },
            GlimmerGraphFlags {
                fused_gate_up: true,
                ..base
            },
            GlimmerGraphFlags {
                sample_topkp: true,
                ..base
            },
            GlimmerGraphFlags {
                use_lt_mlp: true,
                ..base
            },
            GlimmerGraphFlags {
                use_lt_attn: true,
                ..base
            },
            GlimmerGraphFlags {
                use_splitk: true,
                ..base
            },
        ];
        for v in variants {
            assert_ne!(k0, GlimmerGraphKey::new(4, 4, v, 52));
        }
        assert_ne!(k0, GlimmerGraphKey::new(5, 5, base, 52));
        assert_ne!(k0, GlimmerGraphKey::new(4, 2, base, 52));
        assert_ne!(k0, GlimmerGraphKey::new(4, 4, base, 51));
        assert_eq!(sample_params_bytes(4), 128);
    }

    #[test]
    fn detect_uniform_fa2_run_len_handles_decode_verify_and_irregular() {
        assert_eq!(
            detect_uniform_fa2_run_len(&[0, 1, 2], &[10, 200, 90000]),
            Some(1)
        );
        let s13 = vec![2i32; 13];
        let p13: Vec<i32> = (90000..90013).collect();
        assert_eq!(detect_uniform_fa2_run_len(&s13, &p13), Some(13));
        assert_eq!(
            detect_uniform_fa2_run_len(
                &[0, 0, 0, 0, 5, 5, 5, 5],
                &[10, 11, 12, 13, 80, 81, 82, 83]
            ),
            Some(4)
        );
        assert_eq!(
            detect_uniform_fa2_run_len(&[0, 0, 0, 1, 1], &[10, 11, 12, 20, 21]),
            None
        );
        assert_eq!(
            detect_uniform_fa2_run_len(&[0, 0, 1, 1], &[10, 11, 20, 25]),
            None
        );
        assert_eq!(detect_uniform_fa2_run_len(&[-1], &[0]), None);
    }

    #[test]
    fn graph_key_separates_decode_from_speculative_verify_same_rows() {
        let mut f = flags();
        f.use_fa2_verify = true;
        let toks = vec![1i32; 13];
        let decode_slots: Vec<i32> = (0..13).collect();
        let decode_pos = vec![100i32; 13];
        let verify_slots = vec![0i32; 13];
        let verify_pos: Vec<i32> = (100..113).collect();
        let b_dec = ForwardBatch {
            tokens: &toks,
            slot_ids: &decode_slots,
            positions: &decode_pos,
            sample_rows: None,
        };
        let b_ver = ForwardBatch {
            tokens: &toks,
            slot_ids: &verify_slots,
            positions: &verify_pos,
            sample_rows: None,
        };
        let k_dec = graph_key_for_batch(&b_dec, f, 52).unwrap();
        let k_ver = graph_key_for_batch(&b_ver, f, 52).unwrap();
        assert_eq!(k_dec.fa2_run_len, 1);
        assert_eq!(k_ver.fa2_run_len, 13);
        assert_ne!(k_dec, k_ver);
    }

    #[test]
    fn lru_cache_evicts_least_recently_used_and_is_bounded() {
        let f = GlimmerGraphFlags::default();
        let k = |rows: usize| GlimmerGraphKey::new(rows, rows, f, 52);
        let mut cache: GlimmerGraphCache<u32> = GlimmerGraphCache::new(2);
        let (k1, k2, k4) = (k(1), k(2), k(4));
        cache.insert(k1, 10);
        cache.insert(k2, 20);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(k1).copied(), Some(10)); // k2 is now LRU
        cache.insert(k4, 40);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(k1));
        assert!(!cache.contains_key(k2));
        assert!(cache.contains_key(k4));
        assert_eq!(cache.get(k4).copied(), Some(40));
        assert_eq!(cache.get(k1).copied(), Some(10));
        // Re-inserting an existing key updates in place without evicting.
        cache.insert(k4, 41);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(k4).copied(), Some(41));
        // Default capacity + clear.
        let d: GlimmerGraphCache<u32> = GlimmerGraphCache::with_default_capacity();
        assert_eq!(d.max_entries(), GLIMMER_GRAPH_MAX_CACHE_ENTRIES);
        assert_eq!(cache.clear(), 2);
        assert!(cache.is_empty());
        assert!(cache.remove(k1) == false);
        // Zero-capacity cache never retains entries.
        let mut z: GlimmerGraphCache<u32> = GlimmerGraphCache::new(0);
        z.insert(k1, 1);
        assert!(z.is_empty());
    }

    #[test]
    fn a_failed_capture_is_tried_again_later() {
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let mut b = CaptureBackoff::default();
        assert!(!b.paused_at(t0));
        assert!(b.fail_at(t0));
        assert!(b.paused_at(t0 + Duration::from_secs(29)));
        assert!(!b.paused_at(t0 + Duration::from_secs(30)));
        // Failing again doubles the wait, and only the first failure in a row asks for a warning.
        let t1 = t0 + Duration::from_secs(30);
        assert!(!b.fail_at(t1));
        assert!(b.paused_at(t1 + Duration::from_secs(59)));
        assert!(!b.paused_at(t1 + Duration::from_secs(60)));
        for _ in 0..20 {
            b.fail_at(t1);
        }
        assert!(b.paused_at(t1 + Duration::from_secs(599)));
        assert!(!b.paused_at(t1 + Duration::from_secs(600)));
        b.succeed();
        assert!(!b.paused_at(t1));
        assert!(b.fail_at(t1));
    }

    /// On the GPU, what the engine does when a capture fails: the capture is dropped unfinished,
    /// the stream goes on working, capture pauses, and the next capture after the pause works.
    #[test]
    #[ignore = "requires a CUDA GPU"]
    fn a_capture_dropped_on_the_gpu_is_followed_by_one_that_works() -> anyhow::Result<()> {
        use barbatos_cuda_sys::{CudaStream, DeviceBuf, StreamCaptureGuard};
        use std::time::{Duration, Instant};
        let stream = CudaStream::new()?;
        let mut buf = DeviceBuf::alloc(4096)?;
        let read = |buf: &DeviceBuf| -> anyhow::Result<Vec<u8>> {
            let mut out = vec![1u8; 4096];
            buf.copy_to_host_async(&mut out, &stream)?;
            stream.sync()?;
            Ok(out)
        };
        let sevens = vec![7u8; 4096];
        let mut backoff = CaptureBackoff::default();
        let t0 = Instant::now();

        // A capture that fails part way, as when the body returns an error.
        {
            let _guard = StreamCaptureGuard::begin(&stream)?;
            buf.zero_async(&stream)?;
        }
        assert!(backoff.fail_at(t0));
        assert!(backoff.paused_at(t0 + Duration::from_secs(29)));

        // The stream is out of capture: work launched now really runs.
        buf.copy_from_host_async(&sevens, &stream)?;
        stream.sync()?;
        assert_eq!(read(&buf)?, sevens, "the dropped capture ran nothing");

        // After the pause the next capture works, and its graph replays.
        assert!(!backoff.paused_at(t0 + Duration::from_secs(30)));
        let guard = StreamCaptureGuard::begin(&stream)?;
        buf.zero_async(&stream)?;
        let exec = guard.finish()?;
        backoff.succeed();
        assert!(!backoff.paused_at(t0));
        assert_eq!(read(&buf)?, sevens, "capturing only records the work");
        exec.launch(&stream)?;
        assert_eq!(read(&buf)?, vec![0u8; 4096]);
        Ok(())
    }

    #[test]
    fn capture_failure_disables_once_and_counts_fallbacks() {
        let mut cache: GlimmerGraphCache<u32> = GlimmerGraphCache::new(4);
        assert!(!cache.capture_disabled());
        assert!(cache.disable_after_failure());
        assert!(!cache.disable_after_failure());
        assert!(cache.capture_disabled());
        assert_eq!(cache.fallbacks, 2);
        cache.record_captures(1);
        assert!(
            !cache.capture_disabled(),
            "a working capture ends the pause"
        );
        cache.record_replays(5);
        assert_eq!(cache.captures, 1);
        assert_eq!(cache.replays, 5);
    }

    #[test]
    fn graph_key_isolates_overlay_id_and_forces_eager_bypass_for_lora() {
        let f = flags();
        let k_base = GlimmerGraphKey::new(4, 4, f, 52).with_overlay(0);
        let k_ov1 = GlimmerGraphKey::new(4, 4, f, 52).with_overlay(1);
        let k_ov2 = GlimmerGraphKey::new(4, 4, f, 52).with_overlay(2);
        assert_ne!(k_base, k_ov1);
        assert_ne!(k_ov1, k_ov2);

        let toks = vec![1i32; 4];
        let slots = vec![0i32, 1, 2, 3];
        let pos = vec![10i32; 4];
        let b = batch_of(&slots, &pos, &toks, None);
        assert_eq!(graph_key_for_batch_with_overlay(&b, f, 52, 0), Some(k_base));
        assert_eq!(graph_key_for_batch_with_overlay(&b, f, 52, 1), None);
        assert_eq!(graph_key_for_batch_with_overlay(&b, f, 52, 42), None);
    }
}
