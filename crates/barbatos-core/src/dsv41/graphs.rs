//! Rung-5A CUDA Graph decode capture for DeepSeek-V4.1-Flash-1214.
//!
//! Pure decode batches (`rows in 1..=16`, one token per Engram session step,
//! all rows sampled, all 40 layers, no timing profiler) can be captured on the
//! compute stream and replayed with a single `cudaGraphLaunch` (grouped MoE
//! mode) or with per-layer `G_pre` / `G_post` segments around the eager Copy
//! Engine tiered MoE (staged mode).
//!
//! This module owns the graph cache key, eligibility gating, bounded LRU cache
//! and env parsing. The actual kernel capture orchestration lives in
//! [`super::forward`], which owns the layer kernel sequences.

use std::collections::HashMap;
use std::sync::OnceLock;

use barbatos_cuda_sys::CudaGraphExec;

use super::forward::ForwardBatch;

/// Env switch: default ON for pure decode; set to `0`/`false`/`off` to force
/// eager launch.
pub const DSV41_CUDA_GRAPHS_ENV: &str = "BARBATOS_DSV41_CUDA_GRAPHS";
/// Largest pure-decode row count eligible for graph replay.
pub const DSV41_GRAPH_MAX_ROWS: usize = 16;
/// Maximum number of `(rows, has_compressed_ctx)` keys kept in the graph cache.
pub const DSV41_GRAPH_MAX_CACHE_ENTRIES: usize = 16;
/// Compressed-context threshold used for the `has_compressed_ctx` graph key bit.
pub const DSV41_COMPRESSED_CTX_THRESHOLD: i32 = 128;

/// Parse `BARBATOS_DSV41_CUDA_GRAPHS`. Unset defaults to enabled; only explicit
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

/// True when `BARBATOS_DSV41_CUDA_GRAPHS` is unset or enabled (checked once).
#[inline]
pub fn cuda_graphs_enabled_by_env() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| parse_cuda_graphs_env(std::env::var(DSV41_CUDA_GRAPHS_ENV).ok().as_deref()))
}

/// Combine env gate and timing-profile gate. The timing profiler records and
/// synchronizes events, which cannot live inside a captured graph.
#[inline]
pub fn graphs_allowed(env_enabled: bool, timing_profile_enabled: bool) -> bool {
    env_enabled && !timing_profile_enabled
}

/// Cache key for a captured decode graph set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dsv41GraphKey {
    pub rows: usize,
    /// True when any row's absolute position is at or beyond the compressed
    /// context threshold (`max_pos >= 128`).
    pub has_compressed_ctx: bool,
    /// True when the DSpark hidden-state tap is active for this batch. Tap-on
    /// and tap-off executions have distinct captured kernels and must never
    /// share a graph entry.
    pub dspark_tap: bool,
    /// Tokens per Engram session step (`1` for plain decode, `k + 1` for a
    /// homogeneous DSpark verify batch).
    pub tokens_per_step: usize,
}

impl Dsv41GraphKey {
    #[inline]
    pub fn new(rows: usize, max_pos: i32) -> Self {
        Self {
            rows,
            has_compressed_ctx: max_pos >= DSV41_COMPRESSED_CTX_THRESHOLD,
            dspark_tap: false,
            tokens_per_step: 1,
        }
    }
}

/// Returns `Some(key)` only for a pure decode batch that is safe to capture:
/// `rows in 1..=16`, one row per Engram session step (no prefill/mixed),
/// `max_layer == n_layers` (never prompt-skip), and every row sampled in flat
/// order (`sample_rows` absent or exactly `0..rows`).
pub fn graph_key_for_batch(
    batch: &ForwardBatch<'_>,
    n_layers: usize,
    max_layer: usize,
) -> Option<Dsv41GraphKey> {
    graph_key_for_batch_opts(batch, n_layers, max_layer, false, false)
}

/// Extended key builder used by the forward path: `dspark_tap` namespaces the
/// captured graph by tap mode, and `allow_spec_verify` admits homogeneous
/// multi-token verify batches (DSpark `Rung-9 V2`, all rows sampled, same
/// token count per session step).
pub fn graph_key_for_batch_opts(
    batch: &ForwardBatch<'_>,
    n_layers: usize,
    max_layer: usize,
    dspark_tap: bool,
    allow_spec_verify: bool,
) -> Option<Dsv41GraphKey> {
    let rows = batch.tokens.len();
    if rows == 0 || rows > DSV41_GRAPH_MAX_ROWS {
        return None;
    }
    if batch.slot_ids.len() != rows || batch.positions.len() != rows {
        return None;
    }
    if max_layer != n_layers || n_layers == 0 {
        return None;
    }
    // All rows must be sampled in flat order so the captured LM-head tail is
    // shape-exact and needs no host-side gather.
    if let Some(sr) = batch.sample_rows {
        if sr.len() != rows || sr.iter().enumerate().any(|(k, &r)| k != r) {
            return None;
        }
    }
    let zero_tokens = batch.engram_steps.iter().any(|s| s.tokens.is_empty());
    if zero_tokens || batch.engram_steps.is_empty() {
        return None;
    }
    let tokens_per_step = batch.engram_steps[0].tokens.len();
    let pure_decode = batch.engram_steps.len() == rows && tokens_per_step == 1;
    let spec_verify = allow_spec_verify
        && tokens_per_step > 1
        && batch.engram_steps.len() * tokens_per_step == rows
        && batch.engram_steps.iter().all(|s| s.tokens.len() == tokens_per_step)
        && batch
            .sample_rows
            .map_or(false, |sr| sr.len() == rows && sr.iter().enumerate().all(|(k, &r)| k == r));
    if !pure_decode && !spec_verify {
        return None;
    }
    let max_pos = batch.positions.iter().copied().max().unwrap_or(-1);
    Some(Dsv41GraphKey {
        rows,
        has_compressed_ctx: max_pos >= DSV41_COMPRESSED_CTX_THRESHOLD,
        dspark_tap,
        tokens_per_step,
    })
}

/// Per-layer captured graph set for staged (Copy-Engine MoE) decode.
pub struct Dsv41StagedGraphSet {
    /// `G_pre[l]`: Engram gate, mHC, attention, compressor/indexer, router,
    /// shared expert (everything up to the routed MoE).
    pub pre: Vec<CudaGraphExec>,
    /// `G_post[l]`: `vec_add(moe_out, shexp_out)` + mHC post for FFN.
    pub post: Vec<CudaGraphExec>,
    /// `G_head`: final mHC collapse, output norm, Q8_1 and LM head.
    pub head: CudaGraphExec,
}

/// A captured graph entry: one monolithic graph in grouped mode, or the
/// per-layer split set in staged mode.
pub enum Dsv41GraphEntry {
    Monolithic(CudaGraphExec),
    Staged(Dsv41StagedGraphSet),
}

struct CacheSlot<V> {
    value: V,
    last_used: u64,
}

/// Bounded LRU cache of captured `CudaGraphExec` sets keyed by
/// `(rows, has_compressed_ctx)`. Generic over the payload so key and LRU
/// behavior can be unit-tested without a GPU.
pub struct Dsv41GraphCache<V = Dsv41GraphEntry> {
    entries: HashMap<Dsv41GraphKey, CacheSlot<V>>,
    clock: u64,
    max_entries: usize,
    /// Number of graphs instantiated by this cache.
    pub captures: u64,
    /// Number of graph launches performed by this cache.
    pub replays: u64,
    /// Number of times capture failed and the executor fell back to eager.
    pub fallbacks: u64,
    capture_disabled: bool,
}

impl<V> Dsv41GraphCache<V> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
            max_entries,
            captures: 0,
            replays: 0,
            fallbacks: 0,
            capture_disabled: false,
        }
    }

    /// Default cache with [`DSV41_GRAPH_MAX_CACHE_ENTRIES`] slots.
    pub fn with_default_capacity() -> Self {
        Self::new(DSV41_GRAPH_MAX_CACHE_ENTRIES)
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

    /// Drop every cached graph (e.g. on allocation epoch change / drain).
    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        n
    }

    /// True once a capture failure disabled further capture attempts.
    #[inline]
    pub fn capture_disabled(&self) -> bool {
        self.capture_disabled
    }

    /// Mark capture as failed and count the fallback. Returns `true` the first
    /// time only so callers can log a single warning.
    pub fn disable_after_failure(&mut self) -> bool {
        let first = !self.capture_disabled;
        self.capture_disabled = true;
        self.fallbacks = self.fallbacks.saturating_add(1);
        first
    }

    /// Look up `key`, touching its LRU recency. Returns `None` on miss.
    pub fn get(&mut self, key: Dsv41GraphKey) -> Option<&mut V> {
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
    pub fn insert(&mut self, key: Dsv41GraphKey, value: V) {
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

    /// Remove `key` if present.
    pub fn remove(&mut self, key: Dsv41GraphKey) -> bool {
        self.entries.remove(&key).is_some()
    }

    pub fn contains_key(&self, key: Dsv41GraphKey) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn record_captures(&mut self, count: u64) {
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

impl<V> Default for Dsv41GraphCache<V> {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::engram::SessionStep;

    fn decode_batch<'a>(
        slot_ids: &'a [i32],
        positions: &'a [i32],
        tokens: &'a [i32],
        steps: &'a [SessionStep],
        sample_rows: Option<&'a [usize]>,
    ) -> ForwardBatch<'a> {
        ForwardBatch {
            slot_ids,
            positions,
            tokens,
            engram_steps: steps,
            engram_keep: None,
            sample_rows,
        }
    }

    fn make_decode_rows(
        rows: usize,
        pos0: i32,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<SessionStep>) {
        let slot_ids: Vec<i32> = (0..rows).map(|i| i as i32).collect();
        let positions: Vec<i32> = (0..rows).map(|i| pos0 + i as i32).collect();
        let tokens: Vec<i32> = (0..rows).map(|i| 100 + i as i32).collect();
        let steps: Vec<SessionStep> = (0..rows)
            .map(|i| SessionStep {
                session_id: i,
                tokens: vec![100 + i as i32],
                pos0: pos0 as i64,
                prev: None,
            })
            .collect();
        (slot_ids, positions, tokens, steps)
    }

    #[test]
    fn graph_key_encodes_rows_and_compressed_ctx() {
        let k0 = Dsv41GraphKey::new(1, 0);
        assert_eq!(k0.rows, 1);
        assert!(!k0.has_compressed_ctx);
        assert!(!Dsv41GraphKey::new(8, 127).has_compressed_ctx);
        assert!(Dsv41GraphKey::new(8, 128).has_compressed_ctx);
        assert!(Dsv41GraphKey::new(16, 4096).has_compressed_ctx);
        assert_ne!(Dsv41GraphKey::new(1, 0), Dsv41GraphKey::new(1, 128));
        assert_ne!(Dsv41GraphKey::new(1, 0), Dsv41GraphKey::new(2, 0));
    }

    #[test]
    fn env_parsing_defaults_on_and_honors_explicit_off() {
        assert!(parse_cuda_graphs_env(None));
        assert!(parse_cuda_graphs_env(Some("1")));
        assert!(parse_cuda_graphs_env(Some("true")));
        assert!(parse_cuda_graphs_env(Some("")));
        assert!(!parse_cuda_graphs_env(Some("0")));
        assert!(!parse_cuda_graphs_env(Some("false")));
        assert!(!parse_cuda_graphs_env(Some("OFF")));
        assert!(!parse_cuda_graphs_env(Some(" no ")));
    }

    #[test]
    fn eligibility_gates_pure_decode_and_timing_profile() {
        let (slot_ids, positions, tokens, steps) = make_decode_rows(4, 12);
        let sample: Vec<usize> = (0..4).collect();
        let batch = decode_batch(
            &slot_ids,
            &positions,
            &tokens,
            &steps,
            Some(&sample),
        );
        let key = graph_key_for_batch(&batch, 40, 40).expect("pure decode eligible");
        assert_eq!(key.rows, 4);
        assert!(!key.has_compressed_ctx);

        // sample_rows == None also covers all rows in flat order.
        let all_none = decode_batch(&slot_ids, &positions, &tokens, &steps, None);
        assert_eq!(graph_key_for_batch(&all_none, 40, 40), Some(key));

        // Timing profile disables graphs regardless of env.
        assert!(graphs_allowed(true, false));
        assert!(!graphs_allowed(true, true));
        assert!(!graphs_allowed(false, false));

        // Prompt-skip (max_layer < n_layers) is never eligible.
        assert_eq!(graph_key_for_batch(&batch, 40, 21), None);

        // Missing/partial/reordered sample rows are not eligible.
        let partial = [0usize, 1, 2];
        let b_partial = decode_batch(
            &slot_ids,
            &positions,
            &tokens,
            &steps,
            Some(&partial),
        );
        assert_eq!(graph_key_for_batch(&b_partial, 40, 40), None);
        let reordered = [1usize, 0, 2, 3];
        let b_reord = decode_batch(
            &slot_ids,
            &positions,
            &tokens,
            &steps,
            Some(&reordered),
        );
        assert_eq!(graph_key_for_batch(&b_reord, 40, 40), None);

        // Compressed context threshold follows the absolute row positions.
        let (s2, p2, t2, st2) = make_decode_rows(2, 200);
        let b_far = decode_batch(&s2, &p2, &t2, &st2, None);
        let far = graph_key_for_batch(&b_far, 40, 40).unwrap();
        assert_eq!(far.rows, 2);
        assert!(far.has_compressed_ctx);
    }

    #[test]
    fn eligibility_rejects_prefill_mixed_and_wide_batches() {
        // Pure prefill (multi-token step) is not eligible.
        let step = SessionStep {
            session_id: 0,
            tokens: vec![1, 2, 3],
            pos0: 0,
            prev: None,
        };
        let b_prefill = decode_batch(
            &[0, 0, 0],
            &[0, 1, 2],
            &[1, 2, 3],
            std::slice::from_ref(&step),
            None,
        );
        assert_eq!(graph_key_for_batch(&b_prefill, 40, 40), None);

        // Mixed decode + prefill is not eligible.
        let steps = vec![
            SessionStep {
                session_id: 0,
                tokens: vec![1, 2],
                pos0: 0,
                prev: None,
            },
            SessionStep {
                session_id: 1,
                tokens: vec![9],
                pos0: 5,
                prev: None,
            },
        ];
        let b_mixed = decode_batch(&[0, 0, 1], &[0, 1, 5], &[1, 2, 9], &steps, None);
        assert_eq!(graph_key_for_batch(&b_mixed, 40, 40), None);

        // rows > 16 is not eligible (17 single-token decode sessions).
        let (s17, p17, t17, st17) = make_decode_rows(17, 0);
        let b_wide = decode_batch(&s17, &p17, &t17, &st17, None);
        assert_eq!(graph_key_for_batch(&b_wide, 40, 40), None);

        // 16 rows at the boundary is eligible.
        let (s16, p16, t16, st16) = make_decode_rows(16, 0);
        let b16 = decode_batch(&s16, &p16, &t16, &st16, None);
        let k16 = graph_key_for_batch(&b16, 40, 40).expect("16 rows eligible");
        assert_eq!(k16.rows, 16);
    }

    #[test]
    fn graph_key_namespaces_tap_and_verify_shape() {
        let (slot_ids, positions, tokens, steps) = make_decode_rows(4, 12);
        let sample: Vec<usize> = (0..4).collect();
        let b = decode_batch(&slot_ids, &positions, &tokens, &steps, Some(&sample));
        let tap_off = graph_key_for_batch_opts(&b, 40, 40, false, true).unwrap();
        let tap_on = graph_key_for_batch_opts(&b, 40, 40, true, true).unwrap();
        assert_eq!(tap_off.rows, tap_on.rows);
        assert!(!tap_off.dspark_tap && tap_on.dspark_tap);
        assert_ne!(tap_off, tap_on);

        // DSpark verify batch: B=1, k=3 -> 4 rows in one 4-token session step.
        let step = SessionStep {
            session_id: 0,
            tokens: vec![1, 2, 3, 4],
            pos0: 10,
            prev: None,
        };
        let srow = [0i32, 0, 0, 0];
        let sslot = [0i32, 0, 0, 0];
        let _ = sslot;
        let ppos = [10i32, 11, 12, 13];
        let ptok = [1i32, 2, 3, 4];
        let sample4 = [0usize, 1, 2, 3];
        let strobe = [step];
        let verify = decode_batch(&srow, &ppos, &ptok, &strobe, Some(&sample4));
        // Rejected when verify shape is not allowed (base behavior).
        assert_eq!(graph_key_for_batch(&verify, 40, 40), None);
        let key = graph_key_for_batch_opts(&verify, 40, 40, true, true)
            .expect("verify batch eligible under V2");
        assert_eq!(key.rows, 4);
        assert_eq!(key.tokens_per_step, 4);
        assert!(key.dspark_tap);
        // B=2, k=1 -> same 4 rows but two 2-token steps: distinct key.
        let steps2 = vec![
            SessionStep { session_id: 0, tokens: vec![1, 2], pos0: 10, prev: None },
            SessionStep { session_id: 1, tokens: vec![3, 4], pos0: 20, prev: None },
        ];
        let b2 = decode_batch(
            &[0i32, 0, 1, 1],
            &[10i32, 11, 20, 21],
            &[1i32, 2, 3, 4],
            &steps2,
            Some(&[0usize, 1, 2, 3]),
        );
        let key2 = graph_key_for_batch_opts(&b2, 40, 40, true, true).unwrap();
        assert_eq!(key2.tokens_per_step, 2);
        assert_ne!(key, key2);
    }

    #[test]
    fn lru_cache_evicts_least_recently_used_and_is_bounded() {
        let mut cache: Dsv41GraphCache<u32> = Dsv41GraphCache::new(2);
        let k = |rows: usize, far: bool| Dsv41GraphKey {
            rows,
            has_compressed_ctx: far,
            dspark_tap: false,
            tokens_per_step: 1,
        };
        let k1 = k(1, false);
        let k2 = k(2, false);
        let k4 = k(4, false);
        cache.insert(k1, 10);
        cache.insert(k2, 20);
        assert_eq!(cache.len(), 2);
        // Touch k1 so k2 becomes the least recently used.
        assert_eq!(cache.get(k1).copied(), Some(10));
        cache.insert(k4, 40);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(k1));
        assert!(!cache.contains_key(k2));
        assert!(cache.contains_key(k4));
        assert_eq!(cache.get(k4).copied(), Some(40));
        assert_eq!(cache.get(k1).copied(), Some(10));
        // All three keys cannot be resident at once.
        assert_eq!(cache.len(), 2);

        // Default capacity matches the spec bound.
        let d: Dsv41GraphCache<u32> = Dsv41GraphCache::with_default_capacity();
        assert_eq!(d.max_entries(), DSV41_GRAPH_MAX_CACHE_ENTRIES);
        assert_eq!(DSV41_GRAPH_MAX_CACHE_ENTRIES, 16);

        // Clear drains all entries.
        assert_eq!(cache.clear(), 2);
        assert!(cache.is_empty());

        // Zero-capacity cache never retains entries.
        let mut z: Dsv41GraphCache<u32> = Dsv41GraphCache::new(0);
        z.insert(k1, 1);
        assert!(z.is_empty());
    }

    #[test]
    fn capture_failure_disables_once_and_counts_fallback() {
        let mut cache: Dsv41GraphCache<u32> = Dsv41GraphCache::new(4);
        assert!(!cache.capture_disabled());
        assert!(cache.disable_after_failure());
        assert!(!cache.disable_after_failure());
        assert!(cache.capture_disabled());
        assert_eq!(cache.fallbacks, 2);
    }
}
