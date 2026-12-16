//! Blackwell CUDA Graph configuration keys, capture/replay cache, and batched 1-token graph decode.

use anyhow::{bail, Result};
use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::Qwen4TapMode;

use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::slot::{
    QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, TopKLogitSummary, ACTIVE_QWEN4_LOOP_FP,
};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::{Qwen4Executor, QWEN4_QSA_MAX_IDX_BLOCKS};

pub(super) const QWEN4_MAX_BATCH_GRAPH_CACHE: usize = 24;
/// Default bounded LRU cap for 128-lane continuous batch decode (`BARBATOS_QWEN4_BATCH128=1`).
/// Override in any mode via `BARBATOS_QWEN4_MAX_BATCH_GRAPHS`.
pub(super) const QWEN4_MAX_BATCH_GRAPH_CACHE_128: usize = 40;

#[inline]
pub(super) fn parse_max_batch_graphs_env(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
}

#[inline]
pub(super) fn max_batch_graph_cache_for(decode_cap: usize, env_override: Option<usize>) -> usize {
    if let Some(ov) = env_override {
        return ov;
    }
    if decode_cap == super::QWEN4_MAX_BATCH_DECODE_128 {
        QWEN4_MAX_BATCH_GRAPH_CACHE_128
    } else if decode_cap == super::QWEN4_MAX_BATCH_DECODE_64 {
        super::QWEN4_MAX_BATCH_DECODE_64
    } else {
        QWEN4_MAX_BATCH_GRAPH_CACHE
    }
}

/// Batch decode CUDA graph cache cap: default 24 (or 64 for `BATCH64=1`, 40 for `BATCH128=1`),
/// overrideable via `BARBATOS_QWEN4_MAX_BATCH_GRAPHS`.
#[inline]
pub(super) fn max_batch_graph_cache() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        max_batch_graph_cache_for(
            super::qwen4_max_batch_decode(),
            parse_max_batch_graphs_env(std::env::var("BARBATOS_QWEN4_MAX_BATCH_GRAPHS").ok().as_deref()),
        )
    })
}

/// Bounded LRU cache for slot-agnostic continuous-batching CUDA Graphs (`B = 2..=128`).
/// Lookups are O(1) hash hits that bump a monotonic tick; eviction selects the exact
/// least-recently-used key so hot steady-state widths stay resident while rare tail widths
/// age out cleanly without dummy-slot padding or unbounded CUDA Graph VRAM growth.
pub(super) struct LruGraphCache<K, V> {
    entries: std::collections::HashMap<K, (V, u64)>,
    tick: u64,
}

impl<K: Eq + std::hash::Hash + Copy, V> LruGraphCache<K, V> {
    pub(super) fn new() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            tick: 0,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.tick = 0;
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    /// Look up `key` and promote it to most-recently-used on hit.
    #[inline]
    pub(super) fn get_touch(&mut self, key: &K) -> Option<&V> {
        let now = self.tick.saturating_add(1);
        if let Some((val, last_used)) = self.entries.get_mut(key) {
            self.tick = now;
            *last_used = now;
            Some(val)
        } else {
            None
        }
    }

    /// Evict strictly least-recently-used entries until `len() < max_entries`
    /// (or empty if `max_entries == 0`). Returns the number of evicted entries.
    pub(super) fn evict_lru_for_insert(&mut self, key: &K, max_entries: usize) -> usize {
        if max_entries == 0 {
            let n = self.entries.len();
            self.entries.clear();
            return n;
        }
        if self.entries.contains_key(key) {
            return 0;
        }
        let mut evicted = 0usize;
        while self.entries.len() >= max_entries {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, (_, last_used))| *last_used)
                .map(|(k, _)| *k);
            match victim {
                Some(k) => {
                    self.entries.remove(&k);
                    evicted += 1;
                }
                None => break,
            }
        }
        evicted
    }

    /// Insert `key` as most-recently-used (caller should run `evict_lru_for_insert` first
    /// if bounding capacity, or call `insert_bounded`).
    #[inline]
    pub(super) fn insert_mru(&mut self, key: K, val: V, max_entries: usize) {
        if max_entries == 0 {
            return;
        }
        let now = self.next_tick();
        self.entries.insert(key, (val, now));
    }

    #[cfg(test)]
    pub(super) fn insert_bounded(&mut self, key: K, val: V, max_entries: usize) -> usize {
        let evicted = self.evict_lru_for_insert(&key, max_entries);
        self.insert_mru(key, val, max_entries);
        evicted
    }

    #[cfg(test)]
    pub(super) fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }
}
pub(super) const QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE: usize = 16;
/// Wide/Spec16 batched verify cache cap: 15 steady-state widths (`B = 2..=16`) plus multiple
/// `K` steps (`K = 2, 3, 4` for `B = 2..=6`) exceed 16 even during startup prewarm.
pub(super) const QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_WIDE: usize = 32;
/// SPEC24 batched verify cache cap: 23 steady-state widths (`B = 2..=24`) plus multi-`K`
/// entries for `B = 2..=8` need headroom above 32 so live `B = 17..=24` steps do not self-evict.
pub(super) const QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_SPEC24: usize = 40;

#[inline]
pub(super) fn max_batch_spec_graph_cache_for(max_b: usize) -> usize {
    if max_b > super::QWEN4_BATCH_SPEC_MAX_B_EXTENDED {
        QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_SPEC24
    } else if max_b > super::QWEN4_BATCH_SPEC_MAX_B {
        QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_WIDE
    } else {
        QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE
    }
}

/// Batched speculative verify CUDA graph cache cap: default 16, lifted to 32 when wide/spec16
/// mode is active, and 40 when SPEC24 is active.
#[inline]
pub(super) fn max_batch_spec_graph_cache() -> usize {
    max_batch_spec_graph_cache_for(super::qwen4_batch_spec_max_b())
}
pub(super) const QWEN4_MAX_SLOT_DECODE_GRAPH_CACHE: usize = 2;
pub(super) const QWEN4_MAX_SLOT_SAMPLED_GRAPH_CACHE: usize = 2;
/// Holds both steady-state single-lane verify buckets (`rows = 4` and `rows = 8`) plus 1
/// scratch entry for rare end-of-turn tail lengths without evicting either hot bucket.
pub(super) const QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE: usize = 3;
/// Bounded cache for slot-agnostic bucketed piggyback graphs (`M ∈ {128, 256}`, exact + sparse regimes).
pub(super) const QWEN4_MAX_MIXED_GRAPH_CACHE: usize = 16;

/// Minimum free GPU VRAM preserved before instantiating a new CUDA Graph (384 MiB default).
/// Override via `BARBATOS_QWEN4_GRAPH_MIN_FREE_MIB`.
pub(crate) const QWEN4_GRAPH_CAPTURE_MIN_FREE_MIB_DEFAULT: u64 = 384;

/// Minimum free GPU VRAM preserved before lazily allocating optional per-slot recurrent snapshots
/// (`prefix_snap` / `conv_snap`, ~63 MiB each) so 24 slots cannot exhaust VRAM headroom (1024 MiB default).
/// Override via `BARBATOS_QWEN4_SNAP_MIN_FREE_MIB`.
pub(crate) const QWEN4_SNAP_ALLOC_MIN_FREE_MIB_DEFAULT: u64 = 1024;

fn parse_mib_env(var: &str, default_mib: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default_mib)
        .saturating_mul(1024 * 1024)
}

#[inline]
pub(crate) fn graph_capture_min_free_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        // Metal graph replay lists live in host RAM (0 B GPU VRAM), whereas
        // CUDA `cudaGraphInstantiate` reserves GPU memory on tight VRAM budgets.
        let default_mib = if cfg!(target_os = "macos") {
            0
        } else {
            QWEN4_GRAPH_CAPTURE_MIN_FREE_MIB_DEFAULT
        };
        parse_mib_env("BARBATOS_QWEN4_GRAPH_MIN_FREE_MIB", default_mib)
    })
}

#[inline]
pub(crate) fn snap_alloc_min_free_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        parse_mib_env(
            "BARBATOS_QWEN4_SNAP_MIN_FREE_MIB",
            QWEN4_SNAP_ALLOC_MIN_FREE_MIB_DEFAULT,
        )
    })
}

#[inline]
pub(crate) fn vram_allows_alloc(free_bytes: u64, alloc_bytes: u64, min_reserve_bytes: u64) -> bool {
    free_bytes >= alloc_bytes.saturating_add(min_reserve_bytes)
}

#[inline]
pub(crate) fn cuda_free_vram_bytes() -> Option<u64> {
    barbatos_cuda_sys::mem_info(barbatos_cuda_sys::active_device_id())
        .ok()
        .map(|(free, _)| free)
}

#[inline]
pub(crate) fn has_free_vram_bytes(min_free_bytes: u64) -> bool {
    cuda_free_vram_bytes()
        .map(|free| vram_allows_alloc(free, 0, min_free_bytes))
        .unwrap_or(true)
}

/// `batch_logits` / batch scratch lanes must be grown before any batch graph
/// lookup or capture so a captured graph never references a reallocated buffer.
#[inline]
pub(super) fn needs_batch_lane_grow(b_len: usize, current_lanes: usize) -> bool {
    b_len > current_lanes
}

#[inline]
pub(crate) fn has_free_vram_for_alloc(alloc_bytes: u64, min_reserve_bytes: u64) -> bool {
    cuda_free_vram_bytes()
        .map(|free| vram_allows_alloc(free, alloc_bytes, min_reserve_bytes))
        .unwrap_or(true)
}

/// Evicts entries from a bounded CUDA graph cache until `map.len() < max_entries`,
/// preferring keys matching `prefer_evict` (e.g., rare tail step lengths) so hot steady-state
/// graphs remain resident.
pub(crate) fn evict_one_prefer_pred<K, V, F>(
    map: &mut std::collections::HashMap<K, V>,
    max_entries: usize,
    prefer_evict: F,
) -> usize
where
    K: Eq + std::hash::Hash + Copy,
    F: Fn(&K) -> bool,
{
    if max_entries == 0 {
        let n = map.len();
        map.clear();
        return n;
    }
    let mut evicted = 0usize;
    while map.len() >= max_entries {
        let victim = map
            .keys()
            .find(|k| prefer_evict(k))
            .copied()
            .or_else(|| map.keys().next().copied());
        match victim {
            Some(k) => {
                map.remove(&k);
                evicted += 1;
            }
            None => break,
        }
    }
    evicted
}

/// Consistent check for `BARBATOS_QWEN4_DISABLE_GRAPH` / `BARBATOS_QWEN4_PROFILE=1`
/// (treats `"0"` and `"false"` as graphs ENABLED across every Qwen4 graph cache).
#[inline]
pub(super) fn qwen4_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let disabled = std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH")
            .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let profiling = std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1");
        !disabled && !profiling
    })
}

/// Zero-allocation 1-token Qwen4 PLE 16-head n-gram row index computation matching
/// `scratch::compute_ple_row_ids(&[token], prev_ctx, eos_id, ple)` bit-for-bit.
#[inline]
pub(super) fn compute_ple_row_ids_1tok_params(
    token: u32,
    prev_ctx: &mut [u32; 2],
    eos_id: u32,
    multipliers: &[i64; 3],
    offsets: &[i64; 16],
    vocab_sizes: &[i64; 16],
    out: &mut [u64; 16],
) {
    let h0 = prev_ctx[0];
    let h1 = prev_ctx[1];
    *prev_ctx = [h1, token];

    let mut last_eos: isize = -1;
    if h0 == eos_id {
        last_eos = 0;
    }
    if h1 == eos_id {
        last_eos = 1;
    }
    let seg_start2 = (last_eos + 1) as usize;
    let pos_in_seg = 2usize.saturating_sub(seg_start2);

    let s0 = token as i64;
    let s1 = if pos_in_seg >= 1 { h1 } else { eos_id } as i64;
    let s2 = if pos_in_seg >= 2 { h0 } else { eos_id } as i64;

    let h2 = s0.wrapping_mul(multipliers[0]) ^ s1.wrapping_mul(multipliers[1]);
    let h3 = h2 ^ s2.wrapping_mul(multipliers[2]);

    for head in 0..8 {
        out[head] = (h2.rem_euclid(vocab_sizes[head]) + offsets[head]) as u64;
    }
    for head in 8..16 {
        out[head] = (h3.rem_euclid(vocab_sizes[head]) + offsets[head]) as u64;
    }
}

#[inline]
fn compute_ple_row_ids_1tok(
    token: u32,
    prev_ctx: &mut [u32; 2],
    eos_id: u32,
    ple: &crate::qwen4_weights::Qwen4PleLayerWeights,
    out: &mut [u64; 16],
) {
    compute_ple_row_ids_1tok_params(
        token,
        prev_ctx,
        eos_id,
        &ple.multipliers,
        &ple.offsets,
        &ple.vocab_sizes,
        out,
    );
}

/// Zero-allocation `(n_lin_visits, n_full_visits)` count matching
/// `barbatos_loader::Qwen4ModelGeometry::build_visits` without allocating the visit list.
#[inline]
pub(super) fn count_qwen4_visits(
    n_layers: usize,
    loop_start: usize,
    loop_end: usize,
    loop_passes: usize,
    full_pattern: &[bool],
) -> (usize, usize) {
    let ls = loop_start.min(n_layers);
    let le = loop_end.min(n_layers).max(ls);
    let passes = loop_passes.max(1);
    let mut lin = 0usize;
    let mut full = 0usize;
    for l in 0..n_layers {
        let mult = if l >= ls && l < le { passes } else { 1 };
        if full_pattern.get(l).copied().unwrap_or(false) {
            full += mult;
        } else {
            lin += mult;
        }
    }
    (lin, full)
}

/// Complete Blackwell CUDA Graph cache key for Qwen4 decode / verify / batch kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Qwen4GraphConfigKey {
    pub executor_uid: u64,
    pub loop_start: usize,
    pub loop_end: usize,
    pub eff_passes: usize,
    pub alpha_bits: u32,
    pub adaptive_blend: bool,
    pub dflash2_uid: u64,
    pub spec_method: SpecMethod,
    /// KV storage format the graph was captured against. A slot's format is
    /// fixed for the process lifetime, but keying on it keeps a future
    /// runtime format switch from replaying a graph against packed buffers
    /// of the other format.
    pub kv_quant: super::slot::KvQuant,
    pub do_df2: bool,
    pub tap_mode: u8,
    pub tap_first_pass: bool,
    /// Active `BARBRSI2` surgical expert overlay UID (`0` for base), isolating CUDA graphs per overlay.
    pub overlay_uid: u64,
}

impl Qwen4Executor {
    /// Clears executor-owned CUDA graph caches (`batch_graphs`, `batch_spec_graphs`,
    /// `packed_spec_graphs`, `mixed_graphs`, and DFlash2 draft/commit graphs) to reclaim CUDA driver memory
    /// under VRAM pressure.
    pub(super) fn evict_executor_graphs_for_vram(&mut self) -> usize {
        let mut evicted = self.batch_graphs.len()
            + self.batch_spec_graphs.len()
            + self.packed_spec_graphs.len()
            + self.mixed_graphs.len();
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        self.packed_spec_graphs.clear();
        self.mixed_graphs.clear();
        if let Some(ref mut df2) = self.dflash2 {
            evicted += df2.clear_cached_graphs();
        }
        evicted
    }

    pub(super) fn graph_config_key(&self, do_df2: bool) -> Qwen4GraphConfigKey {
        self.graph_config_key_with_overlay(do_df2, None)
    }

    pub(super) fn graph_config_key_with_overlay(
        &self,
        do_df2: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Qwen4GraphConfigKey {
        let eff_passes = self.effective_passes();
        let (dflash2_uid, tap_mode, tap_first_pass) = self
            .dflash2
            .as_ref()
            .map(|df| {
                let tm = match df.tap_mode {
                    Qwen4TapMode::NextAttnHc => 1u8,
                    Qwen4TapMode::OutputHc => 2u8,
                    Qwen4TapMode::HcMean => 3u8,
                };
                (df.dflash2_uid, tm, df.tap_first_pass)
            })
            .unwrap_or((0, 0, false));
        let effective_overlay = overlay.or(self.active_overlay.as_deref());
        Qwen4GraphConfigKey {
            executor_uid: self.executor_uid,
            loop_start: self.loop_cfg.loop_start,
            loop_end: self.loop_cfg.loop_end,
            eff_passes,
            alpha_bits: self.loop_cfg.alpha.to_bits(),
            adaptive_blend: self.loop_cfg.adaptive_blend,
            dflash2_uid,
            spec_method: self.spec_method,
            kv_quant: self.kv_quant,
            do_df2,
            tap_mode,
            tap_first_pass,
            overlay_uid: effective_overlay.map(|ov| ov.uid()).unwrap_or(0),
        }
    }

    /// Single-token Blackwell CUDA Graph decode + Top-K extraction (~900 kernels in 1 launch!).
    /// Stages `tok_id` (4 B), `d_pos` (4 B), and offloaded PLE row (8 KiB) async H2D, then
    /// replays the captured 48-visit Qwen4 CUDA Graph for this slot.
    pub fn forward_one_token_topk_graph(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        token_id: u32,
        k: usize,
    ) -> Result<TopKLogitSummary> {
        let k = k.clamp(1, 64);
        self.validate_tokens(&[token_id], false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let end = slot
            .pos
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
        if end > slot.max_ctx || end > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                slot.pos,
                slot.max_ctx
            );
        }
        if self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        // 1. Stage host-gathered PLE embedding (8 KiB) + token ID (4 B) + position (4 B) using zero-alloc stack buffers!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut row_ids = [0u64; 16];
            compute_ple_row_ids_1tok(
                token_id,
                &mut slot.ple_prev_tokens,
                slot.eos_token_id,
                ple_w,
                &mut row_ids,
            );
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
            } else {
                let mut ple_stack = [0.0f32; 16 * 128];
                let n_floats = row_ids.len() * 128;
                let ple_slice = &mut ple_stack[..n_floats];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                let ple_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
                };
                self.scratch
                    .ple_emb
                    .copy_from_host_async(ple_bytes, &self.stream)?;
            }
        }
        if self.weights.token_embd.is_none() {
            let mut x_stack = [0.0f32; 2048];
            let h = self.weights.geometry.n_embd;
            if h <= x_stack.len() {
                self.weights
                    .pack
                    .read_token_embd_rows_f32(&[token_id], &mut x_stack[..h])?;
                let x_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(x_stack.as_ptr() as *const u8, h * 4) };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            } else {
                let mut x_vec = vec![0.0f32; h];
                self.weights
                    .pack
                    .read_token_embd_rows_f32(&[token_id], &mut x_vec)?;
                let x_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, h * 4) };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            }
        }
        let tok_i32 = token_id as i32;
        let pos_i32 = slot.pos as i32;
        unsafe {
            *(self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32) = tok_i32;
            *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos_i32;
        }
        self.scratch
            .tok_ids
            .copy_from_host_async(&self.scratch.tok_ids_pinned.as_slice()[..4], &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;

        // 2. Capture once per full loop-config key per slot, then replay in 1 CUDA Graph launch!
        slot.ensure_kv_writable_range(slot.pos, slot.pos + 1, &self.stream)?;
        let eff_passes = self.effective_passes();
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        let gkey = (self.graph_config_key(false), slot.slot_uid, k);
        let shape = GraphShape::new(GraphBank::SlotTopK, 1, k, false);
        let mut ran_via_graph = false;
        if qwen4_graphs_enabled() {
            if let Some(graph) = slot.decode_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                self.graph_probe.hit(shape);
                slot.graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = graph_capture_min_free_bytes();
                let mut can_capture = has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted =
                        self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                    can_capture = has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            slot_uid = slot.slot_uid,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping topk decode CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self.forward_chunk_inner(
                        Qwen4SlotTarget::Single(slot),
                        &[token_id],
                        true,
                        true,
                        true,
                        Some(k),
                        false,
                        false,
                        None,
                        None,
                    );
                    measurement.recorded();
                    let graph = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match graph {
                        Ok(graph) => {
                            let before_insert = slot.decode_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut slot.decode_graphs,
                                QWEN4_MAX_SLOT_DECODE_GRAPH_CACHE,
                                |_| false,
                            );
                            graph.launch(&self.stream)?;
                            slot.decode_graphs.insert(gkey, graph);
                            self.graph_probe.filled(
                                shape, measurement,
                                before_insert.saturating_sub(slot.decode_graphs.len()),
                            );
                            slot.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted =
                                self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                            tracing::warn!(
                                slot_uid = slot.slot_uid,
                                evicted,
                                error = %e,
                                "topk decode CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &[token_id],
                true,
                true,
                true,
                Some(k),
                false,
                false,
                None,
                None,
            )?;
        }
        slot.pos += 1;

        // 3. Read back compact GPU Top-K summary (<520 bytes)
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        let mut drift4 = [0.0f32; 4];
        let has_drift = eff_passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0;
        unsafe {
            self.scratch.topk_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_probs.copy_to_host_async(
                std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_entropy.copy_to_host_async(
                std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            self.scratch.topk_margin.copy_to_host_async(
                std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            if has_drift {
                self.scratch.loop_drift.copy_to_host_async(
                    std::slice::from_raw_parts_mut(drift4.as_mut_ptr() as *mut u8, 16),
                    &self.stream,
                )?;
            }
        }
        self.stream.sync()?;
        let mean_drift = if has_drift {
            (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
        } else {
            0.0
        };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state: None,
        })
    }

    /// Single-token Blackwell CUDA Graph decode + penalties + GPU top-k/top-p/min-p sampling
    /// (+ optional overlay & DFlash2 tap capture!). Eliminates ~756 ungraphed CPU launches/token
    /// for default `temp > 0 / presence_penalty > 0` serving whenever `C=1` drops out of speculation.
    pub fn forward_one_token_sampled_graph(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        token_id: u32,
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<u32> {
        self.validate_tokens(&[token_id], false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let end = slot
            .pos
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
        if end > slot.max_ctx || end > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                slot.pos,
                slot.max_ctx
            );
        }
        if self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0 = slot.pos;

        // 1. Stage dynamic inputs via pinned host buffers async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut row_ids = [0u64; 16];
            compute_ple_row_ids_1tok(
                token_id,
                &mut slot.ple_prev_tokens,
                slot.eos_token_id,
                ple_w,
                &mut row_ids,
            );
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
            } else {
                let n_floats = row_ids.len() * 128;
                let n_bytes = n_floats * 4;
                let raw = &mut self.scratch.ple_host_pinned.as_mut_slice()[..n_bytes];
                let ple_slice: &mut [f32] = unsafe {
                    std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut f32, n_floats)
                };
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                self.scratch.ple_emb.copy_from_host_async(
                    &self.scratch.ple_host_pinned.as_slice()[..n_bytes],
                    &self.stream,
                )?;
            }
        }
        if self.weights.token_embd.is_none() {
            let h = self.weights.geometry.n_embd;
            let mut x_vec = vec![0.0f32; h];
            self.weights
                .pack
                .read_token_embd_rows_f32(&[token_id], &mut x_vec)?;
            let x_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, h * 4) };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }

        let sp_gpu = Self::make_sample_param_gpu(sampling, (pos0 + 1) as u64, false);
        let sp_bytes = std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            *(self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32) = token_id as i32;
            *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos0 as i32;
            *(self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu) = sp_gpu;
        }
        self.scratch
            .tok_ids
            .copy_from_host_async(&self.scratch.tok_ids_pinned.as_slice()[..4], &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        slot.ensure_kv_writable_range(slot.pos, slot.pos + 1, &self.stream)?;
        let do_df2 = self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some();
        let gkey = (
            self.graph_config_key_with_overlay(do_df2, overlay),
            slot.slot_uid,
        );
        let n_vocab = self.weights.geometry.n_vocab as i32;

        let shape = GraphShape::new(GraphBank::SlotSample, 1, 1, do_df2);
        let mut ran_via_graph = false;
        if qwen4_graphs_enabled() {
            if let Some(graph) = slot.sampled_decode_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                self.graph_probe.hit(shape);
                slot.graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = graph_capture_min_free_bytes();
                let mut can_capture = has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted =
                        self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                    can_capture = has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            slot_uid = slot.slot_uid,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping sampled decode CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    let st = self.stream.raw();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::Single(slot),
                            &[token_id],
                            true,
                            true,
                            true,
                            None,
                            false,
                            do_df2,
                            overlay,
                            None,
                        )
                        .and_then(|()| {
                            check(unsafe {
                                ffi::barbatos_apply_penalties_f32(
                                    self.scratch.logits.as_mut_ptr() as *mut f32,
                                    1,
                                    n_vocab,
                                    self.scratch.pen_descs_dev.as_ptr(),
                                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_sample_topkp_f32(
                                    self.scratch.logits.as_ptr() as *const f32,
                                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                                    1,
                                    n_vocab,
                                    self.scratch.sample_params_dev.as_ptr(),
                                    st,
                                )
                            })?;
                            Ok(())
                        });
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let before_insert = slot.sampled_decode_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut slot.sampled_decode_graphs,
                                QWEN4_MAX_SLOT_SAMPLED_GRAPH_CACHE,
                                |_| false,
                            );
                            exec.launch(&self.stream)?;
                            slot.sampled_decode_graphs.insert(gkey, exec);
                            self.graph_probe.filled(
                                shape, measurement,
                                before_insert.saturating_sub(slot.sampled_decode_graphs.len()),
                            );
                            slot.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted =
                                self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                            tracing::warn!(
                                slot_uid = slot.slot_uid,
                                evicted,
                                error = %e,
                                "sampled decode CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            let st = self.stream.raw();
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &[token_id],
                true,
                true,
                true,
                None,
                false,
                do_df2,
                overlay,
                None,
            )?;
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    self.scratch.logits.as_mut_ptr() as *mut f32,
                    1,
                    n_vocab,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                    1,
                    n_vocab,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
        }
        slot.pos += 1;

        // Read back sampled token ID via pinned buffer BEFORE launching DFlash2 tap commit
        // so `commit_taps` executes asynchronously while CPU returns the token!
        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let tok = unsafe { *(self.scratch.sample_out_pinned.as_ptr() as *const i32) }.max(0) as u32;

        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                df2.on_commit(&mut slot.spec, 0, 1, pos0, &backend)?;
            }
        }
        Ok(tok)
    }

    /// Forward arbitrary token sequence (prefill or single decode step) and return full last-token logits.

    /// True multi-slot continuous-batching step for `1 <= B <= 16` concurrent Qwen4 lanes!
    /// Captures the ENTIRE 72-visit + LM_HEAD + GPU `top_k/top_p/min_p` forward pass into ONE
    /// Blackwell CUDA Graph per `(passes, slot_tuple)` -> 1 `cudaGraphLaunch` replacing ~1,080 CPU launches!
    pub fn forward_batch_1tok_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
    ) -> Result<Vec<u32>> {
        self.forward_batch_1tok_sampled_with_overlay(slots, tokens, sampling, None)
    }

    /// Multi-slot continuous-batching step with an immutable per-call RSI overlay handle.
    pub fn forward_batch_1tok_sampled_with_overlay(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<u32>> {
        let mut out = vec![0u32; slots.len()];
        self.forward_batch_1tok_sampled_into(slots, tokens, sampling, overlay, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation hot continuous-batching 1-token decode step writing sampled token IDs
    /// directly into caller-provided `out_tokens` (stack array `[u32; QWEN4_MAX_BATCH_DECODE_CAP]`).
    pub(super) fn forward_batch_1tok_sampled_into(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        out_tokens: &mut [u32],
    ) -> Result<()> {
        let b_len = slots.len();
        if b_len == 0 {
            if !tokens.is_empty() || !sampling.is_empty() || !out_tokens.is_empty() {
                bail!(
                    "forward_batch_1tok_sampled invalid lengths: slots=0 tokens={} sampling={} out={}",
                    tokens.len(),
                    sampling.len(),
                    out_tokens.len()
                );
            }
            return Ok(());
        }
        let max_batch = super::qwen4_max_batch_decode();
        if b_len != tokens.len()
            || b_len != sampling.len()
            || b_len != out_tokens.len()
            || b_len > max_batch
            || b_len > super::QWEN4_MAX_BATCH_DECODE_CAP
        {
            bail!(
                "forward_batch_1tok_sampled invalid lengths: slots={b_len} tokens={} sampling={} out={} (max={max_batch})",
                tokens.len(),
                sampling.len(),
                out_tokens.len()
            );
        }
        self.validate_tokens(tokens, false)?;
        if b_len == 1 {
            out_tokens[0] = self.forward_tokens_sampled_with_overlay(
                slots[0],
                &[tokens[0]],
                sampling[0],
                overlay,
            )?;
            return Ok(());
        }
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let mut pos0s = [0i32; super::QWEN4_MAX_BATCH_DECODE_CAP];
        let mut cur_uids = [0u64; super::QWEN4_MAX_BATCH_DECODE_CAP];
        for (bi, s) in slots.iter().enumerate() {
            let end = s
                .pos
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow"))?;
            if end > s.max_ctx || end > max_supported_ctx {
                bail!(
                    "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                    s.pos,
                    s.max_ctx
                );
            }
            if self.last_spec_slot_uid == Some(s.slot_uid) {
                self.last_spec_slot_uid = None;
                self.last_spec_verify_rows = 0;
            }
            pos0s[bi] = s.pos as i32;
            cur_uids[bi] = s.slot_uid;
        }

        let t_batch_start = std::time::Instant::now();
        static BATCH_TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let batch_timing = *BATCH_TIMING
            .get_or_init(|| std::env::var("BARBATOS_BATCH_TIMING").as_deref() == Ok("1"));
        // Stage ALL dynamic per-step inputs async H2D BEFORE CUDA Graph launch using zero-alloc stack buffers!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = [0u64; super::QWEN4_MAX_BATCH_DECODE_CAP * 16];
            for (bi, s) in slots.iter_mut().enumerate() {
                let dst: &mut [u64; 16] = (&mut all_ids[bi * 16..(bi + 1) * 16])
                    .try_into()
                    .unwrap();
                compute_ple_row_ids_1tok(
                    tokens[bi],
                    &mut s.ple_prev_tokens,
                    s.eos_token_id,
                    ple_w,
                    dst,
                );
            }
            let ids_slice = &all_ids[..b_len * 16];
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(ids_slice)?;
            } else {
                let n_floats = ids_slice.len() * 128;
                let n_bytes = n_floats * 4;
                if n_bytes <= self.scratch.ple_host_pinned.bytes() {
                    let raw = &mut self.scratch.ple_host_pinned.as_mut_slice()[..n_bytes];
                    let ple_slice: &mut [f32] = unsafe {
                        std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut f32, n_floats)
                    };
                    self.weights.pack.read_ple_rows_q4_0(ids_slice, ple_slice)?;
                    let ple_bytes = &self.scratch.ple_host_pinned.as_slice()[..n_bytes];
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                } else {
                    if self.ple_verify_host.len() < n_floats {
                        self.ple_verify_host.resize(n_floats, 0.0f32);
                    }
                    let ple_slice = &mut self.ple_verify_host[..n_floats];
                    self.weights.pack.read_ple_rows_q4_0(ids_slice, ple_slice)?;
                    let ple_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_bytes)
                    };
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                }
            }
        }
        let t_after_ple = if batch_timing { Some(std::time::Instant::now()) } else { None };
        if self.weights.token_embd.is_none() {
            let h = self.weights.geometry.n_embd;
            let mut x_vec = vec![0.0f32; b_len * h];
            self.weights
                .pack
                .read_token_embd_rows_f32(tokens, &mut x_vec)?;
            let x_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4) };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }
        let eff_passes = self.effective_passes();
        let (n_lin_visits, n_full_visits) = count_qwen4_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        for (bi, s) in slots.iter().enumerate() {
            if n_lin_visits > s.gdn_conv.len()
                || n_lin_visits > s.gdn_ssm_len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm_len(),
                    s.qsa_k.len()
                );
            }
        }
        let ptrs_dirty = !self
            .last_batch_ptrs_key
            .matches_batch(eff_passes, &cur_uids[..b_len]);
        if ptrs_dirty {
            self.last_batch_ptrs_key = super::BatchPtrsCacheKey::None;
            let ple_ptrs_p = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64,
                    b_len,
                )
            };
            for (bi, s) in slots.iter().enumerate() {
                ple_ptrs_p[bi] = s.ple_conv_hist.as_ptr() as u64;
            }
            let ptrs_len = n_lin_visits * b_len * 2;
            let ptrs_bytes = ptrs_len
                .checked_mul(8)
                .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
            if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
                bail!(
                    "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                    self.scratch.batch_gdn_ptrs.bytes()
                );
            }
            let ptrs_p = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch.batch_gdn_ptrs_pinned.as_mut_ptr() as *mut u64,
                    ptrs_len,
                )
            };
            let mut p_idx = 0usize;
            for lin_idx in 0..n_lin_visits {
                for s in slots.iter() {
                    ptrs_p[p_idx] = s.gdn_conv[lin_idx].as_ptr() as u64;
                    p_idx += 1;
                }
            }
            for lin_idx in 0..n_lin_visits {
                for s in slots.iter() {
                    ptrs_p[p_idx] = s.gdn_ssm_visit_ptr(lin_idx) as u64;
                    p_idx += 1;
                }
            }
            let qsa_len = n_full_visits * b_len;
            let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
            if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
                bail!(
                    "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, B={b_len})",
                    self.scratch.batch_qsa_ptrs.bytes()
                );
            }
            let qsa_p = unsafe {
                std::slice::from_raw_parts_mut(
                    self.scratch.batch_qsa_ptrs_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                    qsa_len,
                )
            };
            let mut q_idx = 0usize;
            for f_idx in 0..n_full_visits {
                for s in slots.iter() {
                    qsa_p[q_idx] = QsaBatchSlotGpu {
                        k_cache: s.qsa_k[f_idx].as_ptr() as u64,
                        v_cache: s.qsa_v[f_idx].as_ptr() as u64,
                        idx_k_raw_cache: s.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                        idx_k_blk_cache: s.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                        max_ctx: s.max_ctx as i32,
                        pad: 0,
                        k_scl: s
                            .qsa_k_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                        v_scl: s
                            .qsa_v_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                    };
                    q_idx += 1;
                }
            }
            self.scratch.batch_ple_ptrs.copy_from_host_async(
                &self.scratch.batch_ple_ptrs_pinned.as_slice()[..b_len * 8],
                &self.stream,
            )?;
            self.scratch.batch_gdn_ptrs.copy_from_host_async(
                &self.scratch.batch_gdn_ptrs_pinned.as_slice()[..ptrs_bytes],
                &self.stream,
            )?;
            self.scratch.batch_qsa_ptrs.copy_from_host_async(
                &self.scratch.batch_qsa_ptrs_pinned.as_slice()[..qsa_bytes],
                &self.stream,
            )?;
            self.last_batch_ptrs_key = super::BatchPtrsCacheKey::Batch {
                eff_passes,
                slot_uids: cur_uids[..b_len].to_vec(),
            };
        }
        let sp_bytes = b_len * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let tok_p = std::slice::from_raw_parts_mut(
                self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                b_len,
            );
            let pos_p = std::slice::from_raw_parts_mut(
                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                b_len,
            );
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                b_len,
            );
            for bi in 0..b_len {
                tok_p[bi] = tokens[bi] as i32;
                pos_p[bi] = pos0s[bi];
                let salt = if sampling[bi].seed.is_some() {
                    (pos0s[bi] as u64).wrapping_add(1)
                } else {
                    (pos0s[bi] as u64) ^ ((bi as u64) << 32)
                };
                params_p[bi] = Self::make_sample_param_gpu(sampling[bi], salt, true);
            }
        }
        self.scratch.tok_ids.copy_from_host_async(
            &self.scratch.tok_ids_pinned.as_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.scratch.d_pos_batch.copy_from_host_async(
            &self.scratch.d_pos_pinned.as_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_batch_slots(slots, sampling, 1)?;
        let t_after_stage = if batch_timing { Some(std::time::Instant::now()) } else { None };

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
            s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
        }
        // Grow batch decode scratch and drop stale graphs BEFORE any graph lookup/capture.
        if needs_batch_lane_grow(b_len, self.scratch.batch_lanes) {
            self.scratch
                .ensure_batch_lanes(b_len, self.weights.geometry.n_vocab)?;
            self.batch_graphs.clear();
            self.batch_spec_graphs.clear();
            self.packed_spec_graphs.clear();
            self.mixed_graphs.clear();
        }
        // Layer 1 PLE, GDN, and QSA all read per-slot GPU pointers via device pointer tables staged
        // above, so the captured CUDA Graph depends only on `(cfg_key, b_len)` — zero cache thrash!
        let do_df2 = self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some()
            && b_len <= self.df2_max_batch;
        let graph_key = (
            self.graph_config_key_with_overlay(do_df2, overlay),
            b_len,
        );
        let use_graph = qwen4_graphs_enabled();

        let shape = GraphShape::new(GraphBank::Decode, b_len, 1, do_df2);
        let mut ran_via_graph = false;
        if use_graph {
            if let Some(graph) = self.batch_graphs.get_touch(&graph_key) {
                graph.launch(&self.stream)?;
                self.graph_probe.hit(shape);
                self.batch_graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = graph_capture_min_free_bytes();
                let mut can_capture = has_free_vram_bytes(min_free);
                if !can_capture {
                    let evicted = self.evict_executor_graphs_for_vram();
                    can_capture = has_free_vram_bytes(min_free);
                    if !can_capture {
                        tracing::warn!(
                            b_len,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping batch decode CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    let n_vocab = self.weights.geometry.n_vocab as i32;
                    let st = self.stream.raw();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::Batch(slots),
                            tokens,
                            true,
                            true,
                            true,
                            None,
                            false,
                            do_df2,
                            overlay,
                            None,
                        )
                        .and_then(|()| {
                            check(unsafe {
                                ffi::barbatos_apply_penalties_f32(
                                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                                    b_len as i32,
                                    n_vocab,
                                    self.scratch.pen_descs_dev.as_ptr(),
                                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_sample_topkp_f32(
                                    self.scratch.batch_logits.as_ptr() as *const f32,
                                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                                    b_len as i32,
                                    n_vocab,
                                    self.scratch.sample_params_dev.as_ptr(),
                                    st,
                                )
                            })?;
                            Ok(())
                        });
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let max_entries = max_batch_graph_cache();
                            let evicted = self
                                .batch_graphs
                                .evict_lru_for_insert(&graph_key, max_entries);
                            exec.launch(&self.stream)?;
                            self.batch_graphs.insert_mru(graph_key, exec, max_entries);
                            self.graph_probe.filled(shape, measurement, evicted);
                            self.batch_graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.evict_executor_graphs_for_vram();
                            tracing::warn!(
                                b_len,
                                evicted,
                                error = %e,
                                "batch decode CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            let t_stage_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
            self.forward_chunk_inner(
                Qwen4SlotTarget::Batch(slots),
                tokens,
                true,
                true,
                true,
                None,
                false,
                do_df2,
                overlay,
                None,
            )?;
            let t_samp0 = std::time::Instant::now();
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    self.stream.raw(),
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.batch_logits.as_ptr() as *const f32,
                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    self.stream.raw(),
                )
            })?;
            static BATCH_PROF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *BATCH_PROF_ON
                .get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            {
                self.stream.sync()?;
                let t_samp_ms = t_samp0.elapsed().as_secs_f64() * 1000.0;
                let t_all_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[qwen4-batch-prof] B={b_len} temp0={:.2} stage={t_stage_ms:.2}ms sample={t_samp_ms:.2}ms all={t_all_ms:.2}ms",
                    sampling[0].temperature
                );
            }
        }

        for s in slots.iter_mut() {
            s.pos += 1;
        }
        // Copy sampled token IDs to pinned host memory & sync BEFORE launching `df2.on_commit`
        // so `B * 13` tap-commit launches overlap with CPU token delivery & scheduler wakeup!
        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let raw_out_ids: &[i32] = unsafe {
            std::slice::from_raw_parts(self.scratch.sample_out_pinned.as_ptr() as *const i32, b_len)
        };
        for bi in 0..b_len {
            out_tokens[bi] = raw_out_ids[bi].max(0) as u32;
        }

        // Keep each lane's DFlash2 KV ring synced asynchronously in ONE batched 6-launch pass on `self.stream`,
        // or invalidate the ring at B > df2_max_batch so lanes never draft against a stale gap.
        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                let mut start_idxs = [0usize; super::QWEN4_MAX_BATCH_DECODE_CAP];
                let mut counts = [1usize; super::QWEN4_MAX_BATCH_DECODE_CAP];
                let mut pos0s_u = [0usize; super::QWEN4_MAX_BATCH_DECODE_CAP];
                for bi in 0..b_len {
                    start_idxs[bi] = bi;
                    counts[bi] = 1;
                    pos0s_u[bi] = pos0s[bi] as usize;
                }
                let mut spec_refs: [std::mem::MaybeUninit<&mut super::slot::Qwen4SpecSlotState>;
                    super::QWEN4_MAX_BATCH_DECODE_CAP] =
                    [const { std::mem::MaybeUninit::uninit() }; super::QWEN4_MAX_BATCH_DECODE_CAP];
                for (bi, s) in slots.iter_mut().enumerate() {
                    spec_refs[bi].write(&mut s.spec);
                }
                let spec_slice: &mut [&mut super::slot::Qwen4SpecSlotState] = unsafe {
                    std::slice::from_raw_parts_mut(spec_refs.as_mut_ptr() as *mut _, b_len)
                };
                df2.on_commit_batch(
                    spec_slice,
                    &start_idxs[..b_len],
                    &counts[..b_len],
                    &pos0s_u[..b_len],
                    &backend,
                )?;
            }
        } else if self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some() {
            for s in slots.iter_mut() {
                if let Some(ref mut df2_slot) = s.spec.dflash2 {
                    df2_slot.reset();
                }
            }
        }
        if let (Some(tp), Some(ts)) = (t_after_ple, t_after_stage) {
            static STEP_CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = STEP_CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b_len >= 8 && (n & 7) == 0 {
                let ple_ms = (tp - t_batch_start).as_secs_f64() * 1000.0;
                let h2d_ms = (ts - tp).as_secs_f64() * 1000.0;
                let gpu_ms = ts.elapsed().as_secs_f64() * 1000.0;
                let tot_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[qwen4-batch-timing] B={b_len} ple={ple_ms:.2}ms h2d={h2d_ms:.2}ms gpu={gpu_ms:.2}ms tot={tot_ms:.2}ms (slot_tps={:.1}, agg={:.1})",
                    1000.0 / tot_ms.max(1e-3),
                    (b_len as f64) * 1000.0 / tot_ms.max(1e-3),
                );
            }
        }
        Ok(())
    }

    /// Wave B2 (MOD-300): Pre-warm hot CUDA Graph banks at startup so early requests
    /// never pay cold capture latency spikes (100-400 ms) and toggling between greedy
    /// and sampled modes hits already-resident slot-agnostic graphs immediately.
    ///
    /// Respects `graph_capture_min_free_bytes()` before each capture and resets all
    /// touched dummy slots cleanly on return. Gated by `BARBATOS_QWEN4_PREWARM_GRAPHS=1`.
    pub fn prewarm_hot_cuda_graphs_refs(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
    ) -> usize {
        if !qwen4_graphs_enabled() || slots.len() < 2 {
            return 0;
        }
        let max_b = slots.len().min(self.df2_max_batch).min(super::qwen4_batch_spec_max_b());
        let t0 = std::time::Instant::now();
        let before = self.batch_graph_captures;
        let min_free = graph_capture_min_free_bytes();

        // Seed minimal 4-token dummy prefill on slots[0..max_b] so both 1-tok decode graphs
        // and DFlash2 batched verify graphs (if attached) have valid pos>=4 and tap rings.
        let seed_tokens = [1u32, 2, 3, 4];
        let want_taps = self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some();
        for s in slots.iter_mut().take(max_b) {
            let _ = s.reset(&self.stream);
            if self
                .forward_chunk_with_taps(s, &seed_tokens, false, want_taps)
                .is_err()
            {
                break;
            }
        }

        // 1. Pre-warm 1-tok slot-agnostic continuous-batching graphs for B = 2..=max_b
        //    (these serve BOTH greedy and sampled modes via dynamic `sample_params_dev`).
        for b in 2..=max_b {
            if !has_free_vram_bytes(min_free) {
                break;
            }
            let toks = vec![4u32; b];
            let samplings = vec![Qwen4SamplingParams::greedy(); b];
            let _ = self.forward_batch_1tok_sampled(&mut slots[..b], &toks, &samplings);
        }

        // 2. If DFlash2 is attached, pre-warm batched verify graphs for B = 2..=max_b
        //    Only capture K values that fit this width, largest first.
        if self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some() {
            let hist_dummy = [1u32, 2, 3, 4];
            for b in 2..=max_b {
                let limit = super::batch_draft_limit(b, max_b);
                if limit == 0 {
                    continue;
                }
                // Pre-warm the steady-state width for every B; for legacy K<=4 also warm smaller
                // widths, while for K8 keep startup graph count compact so the cache doesn't thrash.
                let widths: Vec<usize> = if limit > 3 {
                    vec![limit]
                } else {
                    (1..=limit).rev().collect()
                };
                for n_drafts in widths {
                    if !has_free_vram_bytes(min_free) {
                        break;
                    }
                    let toks = vec![4u32; b];
                    let samplings = vec![Qwen4SamplingParams::greedy(); b];
                    let histories: Vec<&[u32]> = vec![&hist_dummy; b];
                    let _ = self.speculative_batch_step_sampled(
                        &mut slots[..b],
                        &toks,
                        &histories,
                        &samplings,
                        n_drafts,
                    );
                }
            }
        }

        // Cleanly reset all touched dummy slots so zero prewarm state leaks into real sessions.
        for s in slots.iter_mut().take(max_b) {
            let _ = s.reset(&self.stream);
        }
        let _ = self.stream.sync();
        let captured = (self.batch_graph_captures - before) as usize;
        tracing::info!(
            captured,
            max_b,
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "Qwen4 pre-warmed hot CUDA graph banks"
        );
        captured
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn vram_allows_alloc_respects_reserve_and_saturation() {
        let mib = 1024 * 1024;
        assert!(vram_allows_alloc(1024 * mib, 0, 384 * mib));
        assert!(vram_allows_alloc(384 * mib, 0, 384 * mib));
        assert!(!vram_allows_alloc(384 * mib - 1, 0, 384 * mib));
        assert!(vram_allows_alloc(1100 * mib, 64 * mib, 1024 * mib));
        assert!(!vram_allows_alloc(1080 * mib, 64 * mib, 1024 * mib));
        assert!(!vram_allows_alloc(u64::MAX - 1, u64::MAX, 1));
    }

    #[test]
    fn needs_batch_lane_grow_only_when_batch_exceeds_capacity() {
        assert!(!needs_batch_lane_grow(0, 0));
        assert!(!needs_batch_lane_grow(1, 1));
        assert!(!needs_batch_lane_grow(6, 24));
        assert!(needs_batch_lane_grow(2, 1));
        assert!(needs_batch_lane_grow(13, 12));
    }

    #[test]
    fn max_batch_graph_cache_matches_batch_latch_and_env_override() {
        assert_eq!(max_batch_graph_cache_for(24, None), 24);
        assert_eq!(max_batch_graph_cache_for(64, None), 64);
        assert_eq!(max_batch_graph_cache_for(128, None), 40);
        assert_eq!(max_batch_graph_cache_for(128, Some(40)), 40);
        assert_eq!(max_batch_graph_cache_for(128, Some(64)), 64);
        assert_eq!(max_batch_graph_cache_for(64, Some(32)), 32);
        assert_eq!(max_batch_graph_cache_for(24, Some(0)), 0);
        assert_eq!(parse_max_batch_graphs_env(None), None);
        assert_eq!(parse_max_batch_graphs_env(Some("")), None);
        assert_eq!(parse_max_batch_graphs_env(Some(" 40 ")), Some(40));
        assert_eq!(parse_max_batch_graphs_env(Some("invalid")), None);
        let expected = max_batch_graph_cache_for(
            crate::qwen4::qwen4_max_batch_decode(),
            parse_max_batch_graphs_env(
                std::env::var("BARBATOS_QWEN4_MAX_BATCH_GRAPHS")
                    .ok()
                    .as_deref(),
            ),
        );
        assert_eq!(max_batch_graph_cache(), expected);
    }

    #[test]
    fn batch_graphs_lru_evicts_least_recently_used_and_bounds_b128() {
        let mut cache: LruGraphCache<usize, usize> = LruGraphCache::new();
        // Fill to cap=3: keys 10, 20, 30.
        assert_eq!(cache.insert_bounded(10, 100, 3), 0);
        assert_eq!(cache.insert_bounded(20, 200, 3), 0);
        assert_eq!(cache.insert_bounded(30, 300, 3), 0);
        assert_eq!(cache.len(), 3);

        // Touch key 10 so key 20 becomes strictly LRU.
        assert_eq!(cache.get_touch(&10), Some(&100));
        assert_eq!(cache.insert_bounded(40, 400, 3), 1);
        assert_eq!(cache.len(), 3);
        assert!(cache.contains_key(&10));
        assert!(!cache.contains_key(&20));
        assert!(cache.contains_key(&30));
        assert!(cache.contains_key(&40));

        // Re-inserting an existing key updates recency without spurious eviction.
        assert_eq!(cache.insert_bounded(30, 301, 3), 0);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.insert_bounded(50, 500, 3), 1);
        assert!(!cache.contains_key(&10));
        assert!(cache.contains_key(&30));
        assert!(cache.contains_key(&40));
        assert!(cache.contains_key(&50));

        // Sweep B = 2..=128 under default cap 40: stays strictly bounded at 40,
        // keeping the 40 most recently used widths (89..=128) plus any pinned hot widths.
        let mut cache128: LruGraphCache<usize, usize> = LruGraphCache::new();
        for b in 2..=128 {
            let _ = cache128.insert_bounded(b, b * 10, QWEN4_MAX_BATCH_GRAPH_CACHE_128);
            // Keep steady-state B=96 hot once inserted.
            if b >= 96 {
                assert_eq!(cache128.get_touch(&96), Some(&960));
            }
            assert!(cache128.len() <= QWEN4_MAX_BATCH_GRAPH_CACHE_128);
        }
        assert_eq!(cache128.len(), QWEN4_MAX_BATCH_GRAPH_CACHE_128);
        assert!(cache128.contains_key(&96));
        assert!(cache128.contains_key(&128));
        assert!(!cache128.contains_key(&2));

        // Cap 0 clears and disables caching cleanly.
        let evicted = cache128.insert_bounded(128, 1280, 0);
        assert_eq!(evicted, QWEN4_MAX_BATCH_GRAPH_CACHE_128);
        assert_eq!(cache128.len(), 0);
    }

    #[test]
    fn evict_one_prefer_pred_preserves_steady_state_entries() {
        let mut cache: HashMap<(u64, usize), u32> = HashMap::new();
        cache.insert((1, 8), 100);
        cache.insert((1, 3), 200);
        // Prefer evicting non-8 tail lengths before steady-state rows=8.
        let evicted = evict_one_prefer_pred(&mut cache, 2, |k| k.1 != 8);
        assert_eq!(evicted, 1);
        assert_eq!(cache.len(), 1);
        assert!(cache.contains_key(&(1, 8)));
        assert!(!cache.contains_key(&(1, 3)));

        // When all remaining entries are steady-state, still enforces the cap.
        cache.insert((2, 8), 300);
        let evicted2 = evict_one_prefer_pred(&mut cache, 2, |k| k.1 != 8);
        assert_eq!(evicted2, 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn slot_verify_cache_preserves_both_hot_buckets() {
        let mut cache: HashMap<(u64, usize), u32> = HashMap::new();
        cache.insert((1, 8), 100);
        cache.insert((1, 4), 200);
        cache.insert((1, 3), 300);
        let evicted = evict_one_prefer_pred(
            &mut cache,
            QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
            |k| k.1 != 8 && k.1 != 4,
        );
        assert_eq!(evicted, 1);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(&(1, 8)));
        assert!(cache.contains_key(&(1, 4)));
        assert!(!cache.contains_key(&(1, 3)));
    }

    #[test]
    fn max_batch_spec_graph_cache_lifts_for_wide_spec() {
        assert_eq!(max_batch_spec_graph_cache_for(6), QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE);
        assert_eq!(max_batch_spec_graph_cache_for(12), QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_WIDE);
        assert_eq!(max_batch_spec_graph_cache_for(16), QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_WIDE);
        assert_eq!(max_batch_spec_graph_cache_for(24), QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE_SPEC24);
        assert_eq!(
            max_batch_spec_graph_cache(),
            max_batch_spec_graph_cache_for(crate::qwen4::qwen4_batch_spec_max_b())
        );
    }

    #[test]
    fn zero_alloc_ple_1tok_matches_reference_across_eos_boundaries() {
        let multipliers = [1_000_003i64, 1_000_033i64, 1_000_037i64];
        let offsets: [i64; 16] = std::array::from_fn(|i| (i as i64) * 4096);
        let vocab_sizes: [i64; 16] = std::array::from_fn(|i| 4096 - (i as i64) * 17);
        let eos_id = 151_645u32;

        // Reference formula matching `scratch::compute_ple_row_ids` verbatim.
        let ref_1tok = |tok: u32, prev_ctx: &mut [u32; 2]| -> Vec<u64> {
            let hist = [prev_ctx[0], prev_ctx[1], tok];
            *prev_ctx = [prev_ctx[1], tok];
            let mut seg_start = [0usize; 3];
            let mut last_eos: isize = -1;
            for i in 0..3 {
                seg_start[i] = (last_eos + 1) as usize;
                if hist[i] == eos_id {
                    last_eos = i as isize;
                }
            }
            let pos_in_seg = 2usize.saturating_sub(seg_start[2]);
            let s0 = hist[2] as i64;
            let s1 = if pos_in_seg >= 1 { hist[1] } else { eos_id } as i64;
            let s2 = if pos_in_seg >= 2 { hist[0] } else { eos_id } as i64;
            let h2 = s0.wrapping_mul(multipliers[0]) ^ s1.wrapping_mul(multipliers[1]);
            let h3 = h2 ^ s2.wrapping_mul(multipliers[2]);
            let mut out = Vec::with_capacity(16);
            for head in 0..8 {
                out.push((h2.rem_euclid(vocab_sizes[head]) + offsets[head]) as u64);
            }
            for head in 8..16 {
                out.push((h3.rem_euclid(vocab_sizes[head]) + offsets[head]) as u64);
            }
            out
        };

        let seq = [
            eos_id, 42, 99, 12345, eos_id, eos_id, 7, 0, u32::MAX / 2, 151_644, eos_id, 88,
        ];
        let mut ctx_a = [eos_id, eos_id];
        let mut ctx_b = [eos_id, eos_id];
        for &tok in &seq {
            let expected = ref_1tok(tok, &mut ctx_a);
            let mut got = [0u64; 16];
            compute_ple_row_ids_1tok_params(
                tok,
                &mut ctx_b,
                eos_id,
                &multipliers,
                &offsets,
                &vocab_sizes,
                &mut got,
            );
            assert_eq!(ctx_a, ctx_b);
            assert_eq!(&got[..], expected.as_slice());
        }
    }

    #[test]
    fn zero_alloc_count_qwen4_visits_matches_build_visits() {
        let full_pattern: Vec<bool> = (0..40).map(|l| l % 4 == 3).collect();
        for &(ls, le, passes) in &[
            (0, 0, 1),
            (0, 40, 1),
            (8, 32, 1),
            (8, 32, 2),
            (8, 32, 3),
            (3, 39, 3),
            (40, 40, 2),
            (35, 10, 3),
        ] {
            let (_, exp_lin, exp_full) = barbatos_loader::Qwen4ModelGeometry::build_visits(
                40,
                ls,
                le,
                passes,
                &full_pattern,
            );
            let (got_lin, got_full) = count_qwen4_visits(40, ls, le, passes, &full_pattern);
            assert_eq!(
                (got_lin, got_full),
                (exp_lin, exp_full),
                "mismatch for ls={ls} le={le} passes={passes}"
            );
        }
    }
}
