//! Continuous-batching executor for DeepSeek-V4.1-Flash-1214.
//!
//! Wraps:
//! - [`SlotPool`] (`dsv41/slots.rs`) for continuous-batching slot admission,
//!   prefix-hash matching and CoW accounting,
//! - [`Dsv41Weights`] (`dsv41/weights.rs`, see the contract doc-comment at the
//!   top of `forward.rs`),
//! - [`Dsv41Scratch`] (`dsv41/scratch.rs`) for the flat `rows <= 256` batch,
//! - two CUDA streams (`stream_a` compute / resident experts, `stream_b`
//!   PCIe 5.0 cold-expert staging).
//!
//! ## Step semantics
//!
//! `SlotPool` counts a pending decode token in `slot.pos` and `slot.tokens`.
//! The executor therefore forwards `slot.tokens[slot.pos - 1]` at position
//! `slot.pos - 1` on a decode step and appends the freshly sampled token with
//! `SlotPool::push_token` after sampling. During chunked prefill, the executor
//! tracks the exact KV-written prefix in [`Dsv41SlotRuntime::chunk_pos`] and
//! calls `SlotPool::finish_prefill` only when the whole prompt is written.
//!
//! ## Engram prefix safety (#30944)
//!
//! Every admitted slot resolves its [`SlotEngramState`] from the authoritative
//! prompt vector and absolute position, never from KV-cache occupancy. Prefix
//! snapshots are keyed by an FNV-1a hash of `prompt[..prefix_len]`; on a hit
//! [`SlotEngramSnapshot::restore`] re-derives the state and checks the stored
//! prefix tail. A mismatch returns [`Dsv41PrefixResolution::ColdRestart`], the
//! executor zeroes the slot's compressor state and cold-prefills from position
//! 0 instead of feeding a stale n-gram history.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{ffi, CudaStream, DeviceBuf};

use super::dspark::{dspark_v2_enabled, Dsv41DsparkGate, Dsv41SpecVerifyPlan};
use super::engram::{PrefetchStatsSnapshot, SessionStep, SlotEngramSnapshot, SlotEngramState};
use super::forward::{
    forward_batch, forward_batch_with_graph_cache, ForwardBatch, PrefillPromptSkipPolicy,
};
use super::graphs::{Dsv41GraphCache, Dsv41GraphEntry};
use super::scratch::{
    check_rc, prefill_chunk_from_env, Dsv41SampleParamsGpu, Dsv41Scratch, DSV41_MAX_ROWS,
    DSV41_MAX_SLOTS, DSV41_SAMPLE_CHUNK_ROWS,
};
use super::slots::{BatchSelection, PoolStats, Priority, SlotPool, SlotState};
use super::tier_manager::RouteRequest;
use super::weights::Dsv41Weights;

/// Per-request sampling parameters.
#[derive(Clone, Copy, Debug)]
pub struct Dsv41SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    /// Non-zero seed makes sampling deterministic for a given row.
    pub seed: u64,
}

impl Dsv41SamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }

    pub fn to_gpu(&self, per_row: bool) -> Dsv41SampleParamsGpu {
        let inv_temp = if self.temperature > 0.0 && self.temperature.is_finite() {
            1.0 / self.temperature
        } else {
            0.0
        };
        Dsv41SampleParamsGpu {
            inv_temp,
            min_p: self.min_p.clamp(0.0, 1.0),
            top_p: self.top_p.clamp(0.0, 1.0),
            top_k: self.top_k.max(0),
            seed: self.seed,
            per_row: if per_row { 1 } else { 0 },
            pad: 0,
        }
    }
}

impl Default for Dsv41SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// Executor configuration.
#[derive(Clone, Debug)]
pub struct Dsv41ExecutorConfig {
    /// Concurrent sessions per step (`1..=64`, Engram prefetcher limit).
    pub max_batch_sessions: usize,
    /// Flat rows per step (`1..=256`, kernel limit).
    pub max_rows: usize,
    /// Maximum prefill tokens per session per step (default 128, env
    /// `BARBATOS_DSV41_PREFILL_CHUNK`, max 256).
    pub prefill_chunk_rows: usize,
    pub eos_token_ids: Vec<i32>,
    pub stop_token_ids: Vec<i32>,
    /// Where periodic `expert-profile.bin` flushes land.
    pub profile_path: Option<PathBuf>,
    /// Flush cadence in completed steps (`0` = never periodic; shutdown only).
    pub profile_flush_interval_steps: u64,
    /// Enable verified physical donor reuse, including same-slot continuations.
    pub allow_cross_slot_prefix_reuse: bool,
}

impl Default for Dsv41ExecutorConfig {
    fn default() -> Self {
        let chunk = prefill_chunk_from_env();
        Self {
            max_batch_sessions: DSV41_MAX_SLOTS,
            max_rows: chunk,
            prefill_chunk_rows: chunk,
            eos_token_ids: Vec::new(),
            stop_token_ids: Vec::new(),
            profile_path: None,
            profile_flush_interval_steps: 512,
            allow_cross_slot_prefix_reuse: true,
        }
    }
}

impl Dsv41ExecutorConfig {
    /// Rows the preallocated scratch must cover: prefill chunk size or the
    /// concurrent slot count, whichever is larger (default 128; 256 is opt-in
    /// via `BARBATOS_DSV41_PREFILL_CHUNK=256`).
    pub fn scratch_rows(&self, max_slots: usize) -> usize {
        self.prefill_chunk_rows.max(max_slots)
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_batch_sessions == 0 || self.max_batch_sessions > DSV41_MAX_SLOTS {
            bail!(
                "Dsv41ExecutorConfig: max_batch_sessions {} out of 1..={}",
                self.max_batch_sessions,
                DSV41_MAX_SLOTS
            );
        }
        if self.max_rows == 0 || self.max_rows > DSV41_MAX_ROWS {
            bail!(
                "Dsv41ExecutorConfig: max_rows {} out of 1..={}",
                self.max_rows,
                DSV41_MAX_ROWS
            );
        }
        if self.prefill_chunk_rows == 0 || self.prefill_chunk_rows > self.max_rows {
            bail!(
                "Dsv41ExecutorConfig: prefill_chunk_rows {} out of 1..={}",
                self.prefill_chunk_rows,
                self.max_rows
            );
        }
        Ok(())
    }
}

/// Split `n_sample` compact logit rows into `<= 32`-row slices matching
/// `barbatos_sample_topkp_f32`'s split-vocab limit (`kSplitMaxRows = 32` in
/// `cuda/src/device.cu`). Each returned pair is `(start, end)`.
pub fn sample_row_chunks(n_sample: usize) -> Vec<(usize, usize)> {
    let mut out =
        Vec::with_capacity((n_sample + DSV41_SAMPLE_CHUNK_ROWS - 1) / DSV41_SAMPLE_CHUNK_ROWS);
    let mut start = 0usize;
    while start < n_sample {
        let end = (start + DSV41_SAMPLE_CHUNK_ROWS).min(n_sample);
        out.push((start, end));
        start = end;
    }
    out
}

/// Per-slot runtime state (indexed by slot id).
#[derive(Clone, Debug)]
pub struct Dsv41SlotRuntime {
    pub slot_id: usize,
    pub engram_state: SlotEngramState,
    /// Number of prompt tokens whose KV has been written.
    pub chunk_pos: usize,
    pub prompt_len: usize,
    pub sampling: Dsv41SamplingParams,
    pub finished: bool,
    /// True when prefix verification failed and the slot was cold-restarted.
    pub cold_restart: bool,
}

impl Dsv41SlotRuntime {
    pub fn new(slot_id: usize) -> Self {
        Self {
            slot_id,
            engram_state: SlotEngramState::new(),
            chunk_pos: 0,
            prompt_len: 0,
            sampling: Dsv41SamplingParams::greedy(),
            finished: false,
            cold_restart: false,
        }
    }

    pub fn is_prefill(&self) -> bool {
        self.chunk_pos < self.prompt_len
    }
}

/// One row of a flat step batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41BatchRow {
    pub slot_id: usize,
    pub token: i32,
    pub position: i32,
}

/// One session's contiguous row segment within a step batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41SlotSegment {
    pub slot_id: usize,
    pub row_start: usize,
    pub row_count: usize,
    pub is_prefill: bool,
    /// First absolute position of the segment.
    pub pos0: i32,
    /// Absolute position of the last forwarded row + 1.
    pub next_pos: usize,
    /// Authoritative prompt length for this slot's session, used by the
    /// Basalt 0.7.2 Layer-20 prompt-skip policy.
    pub prompt_len: usize,
}

/// Planned flat batch for one executor step (pure, GPU-free planning).
#[derive(Clone, Debug)]
pub struct Dsv41StepBatch {
    pub tick: u64,
    pub rows: Vec<Dsv41BatchRow>,
    pub segments: Vec<Dsv41SlotSegment>,
    pub engram_steps: Vec<SessionStep>,
}

impl Dsv41StepBatch {
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn validate(&self, max_rows: usize, max_sessions: usize) -> Result<()> {
        if self.rows.len() > max_rows {
            bail!(
                "Dsv41StepBatch: {} rows exceed max_rows {}",
                self.rows.len(),
                max_rows
            );
        }
        if self.segments.len() > max_sessions {
            bail!(
                "Dsv41StepBatch: {} sessions exceed max_sessions {}",
                self.segments.len(),
                max_sessions
            );
        }
        let mut cursor = 0usize;
        if self.segments.len() != self.engram_steps.len() {
            bail!(
                "Dsv41StepBatch: {} segments != {} engram steps",
                self.segments.len(),
                self.engram_steps.len()
            );
        }
        for (i, (seg, step)) in self
            .segments
            .iter()
            .zip(self.engram_steps.iter())
            .enumerate()
        {
            if seg.row_start != cursor {
                bail!(
                    "Dsv41StepBatch: segment {i} row_start {} != cursor {}",
                    seg.row_start,
                    cursor
                );
            }
            if seg.row_count == 0 {
                bail!("Dsv41StepBatch: segment {i} has zero rows");
            }
            let end = seg.row_start + seg.row_count;
            if end > self.rows.len() {
                bail!("Dsv41StepBatch: segment {i} overruns rows");
            }
            if step.session_id != seg.slot_id || step.tokens.len() != seg.row_count {
                bail!("Dsv41StepBatch: segment {i} disagrees with Engram step");
            }
            if step.pos0 != seg.pos0 as i64 {
                bail!("Dsv41StepBatch: segment {i} pos0 disagrees with Engram step");
            }
            for j in 0..seg.row_count {
                let row = self.rows[seg.row_start + j];
                if row.slot_id != seg.slot_id {
                    bail!("Dsv41StepBatch: row {} slot mismatch", seg.row_start + j);
                }
                if row.position as i64 != step.pos0 + j as i64 {
                    bail!(
                        "Dsv41StepBatch: row {} position mismatch",
                        seg.row_start + j
                    );
                }
                if row.token != step.tokens[j] {
                    bail!("Dsv41StepBatch: row {} token mismatch", seg.row_start + j);
                }
            }
            if seg.next_pos != seg.pos0 as usize + seg.row_count {
                bail!("Dsv41StepBatch: segment {i} next_pos mismatch");
            }
            cursor = end;
        }
        if cursor != self.rows.len() {
            bail!(
                "Dsv41StepBatch: segments cover {} of {} rows",
                cursor,
                self.rows.len()
            );
        }
        Ok(())
    }
}

/// Plan one mixed chunked-prefill + multi-session decode step.
///
/// Decode rows are allocated first (one row per decoding session) so decode
/// latency is never starved by prefill; the remaining row budget is split
/// across prefill sessions in scheduling order, capped by
/// `prefill_chunk_rows` per session. Rows of each session are contiguous, in
/// scheduling order, matching the batched Engram prefetcher's
/// `(session, token, column)` layout.
pub fn plan_step_batch(
    pool: &mut SlotPool,
    runtimes: &mut [Dsv41SlotRuntime],
    cfg: &Dsv41ExecutorConfig,
) -> Result<Dsv41StepBatch, String> {
    cfg.validate().map_err(|e| format!("{e}"))?;
    let selection: BatchSelection = pool.schedule_step(cfg.max_batch_sessions);
    if selection.slots.is_empty() {
        return Ok(Dsv41StepBatch {
            tick: selection.tick,
            rows: Vec::new(),
            segments: Vec::new(),
            engram_steps: Vec::new(),
        });
    }

    // Allocation per selected slot: (is_prefill, n_rows).
    let mut alloc: Vec<Option<(bool, usize)>> = vec![None; selection.slots.len()];
    let mut decode_indices = Vec::new();
    let mut prefill_indices = Vec::new();

    for (i, &slot_id) in selection.slots.iter().enumerate() {
        let slot = pool
            .slot(slot_id)
            .ok_or_else(|| format!("plan_step_batch: slot {slot_id} out of range"))?;
        let rt = runtimes
            .get(slot_id)
            .ok_or_else(|| format!("plan_step_batch: runtime for slot {slot_id} missing"))?;
        if rt.finished {
            continue;
        }
        if rt.chunk_pos < rt.prompt_len {
            prefill_indices.push(i);
        } else {
            // Decode: forward the pending token `tokens[pos - 1]` at pos - 1.
            if slot.tokens.is_empty() || slot.pos == 0 {
                return Err(format!(
                    "plan_step_batch: slot {slot_id} has no pending decode token"
                ));
            }
            let token_index = slot.pos - 1;
            if token_index >= slot.tokens.len() {
                return Err(format!(
                    "plan_step_batch: slot {slot_id} pos {} exceeds tokens {}",
                    slot.pos,
                    slot.tokens.len()
                ));
            }
            if rt.engram_state.next_pos != token_index {
                return Err(format!(
                    "plan_step_batch: slot {slot_id} Engram state next_pos {} != decode position {}",
                    rt.engram_state.next_pos, token_index
                ));
            }
            decode_indices.push(i);
            alloc[i] = Some((false, 1));
        }
    }

    if decode_indices.len() > cfg.max_rows {
        return Err(format!(
            "plan_step_batch: {} decode sessions exceed max_rows {}",
            decode_indices.len(),
            cfg.max_rows
        ));
    }
    let mut remaining = cfg.max_rows - decode_indices.len();

    for &i in &prefill_indices {
        if remaining == 0 {
            break;
        }
        let slot_id = selection.slots[i];
        let slot = pool
            .slot(slot_id)
            .ok_or_else(|| format!("plan_step_batch: slot {slot_id} out of range"))?;
        let rt = &runtimes[slot_id];
        if rt.chunk_pos > rt.prompt_len {
            return Err(format!(
                "plan_step_batch: slot {slot_id} chunk_pos {} > prompt_len {}",
                rt.chunk_pos, rt.prompt_len
            ));
        }
        if rt.prompt_len > slot.tokens.len() {
            return Err(format!(
                "plan_step_batch: slot {slot_id} prompt_len {} > tokens {}",
                rt.prompt_len,
                slot.tokens.len()
            ));
        }
        if rt.engram_state.next_pos != rt.chunk_pos {
            return Err(format!(
                "plan_step_batch: slot {slot_id} Engram next_pos {} != chunk_pos {}",
                rt.engram_state.next_pos, rt.chunk_pos
            ));
        }
        let pending = rt.prompt_len - rt.chunk_pos;
        let n = pending.min(cfg.prefill_chunk_rows).min(remaining);
        if n == 0 {
            continue;
        }
        alloc[i] = Some((true, n));
        remaining -= n;
    }

    let mut rows = Vec::with_capacity(cfg.max_rows - remaining);
    let mut segments = Vec::new();
    let mut engram_steps = Vec::new();

    for (i, &slot_id) in selection.slots.iter().enumerate() {
        let Some((is_prefill, n)) = alloc[i] else {
            continue;
        };
        let slot = pool
            .slot(slot_id)
            .ok_or_else(|| format!("plan_step_batch: slot {slot_id} out of range"))?;
        let rt = &runtimes[slot_id];
        let row_start = rows.len();
        let mut seg_tokens = Vec::with_capacity(n);
        let pos0: usize;
        if is_prefill {
            pos0 = rt.chunk_pos;
            for j in 0..n {
                let token = slot.tokens[pos0 + j];
                rows.push(Dsv41BatchRow {
                    slot_id,
                    token,
                    position: (pos0 + j) as i32,
                });
                seg_tokens.push(token);
            }
        } else {
            let token_index = slot.pos - 1;
            pos0 = token_index;
            let token = slot.tokens[token_index];
            rows.push(Dsv41BatchRow {
                slot_id,
                token,
                position: token_index as i32,
            });
            seg_tokens.push(token);
        }
        let next_pos = pos0 + n;
        let step = SessionStep::from_state(slot_id, &rt.engram_state, &seg_tokens);
        engram_steps.push(step);
        segments.push(Dsv41SlotSegment {
            slot_id,
            row_start,
            row_count: n,
            is_prefill,
            pos0: pos0 as i32,
            next_pos,
            prompt_len: rt.prompt_len,
        });
    }

    let batch = Dsv41StepBatch {
        tick: selection.tick,
        rows,
        segments,
        engram_steps,
    };
    batch
        .validate(cfg.max_rows, cfg.max_batch_sessions)
        .map_err(|e| format!("{e}"))?;
    Ok(batch)
}

/// Build the Basalt 0.7.2 Layer-20 prompt-skip policy for a planned step.
///
/// The prompt ends are taken from each planned segment's authoritative
/// `prompt_len` and stay aligned with `plan.engram_steps` (both are in
/// scheduling order). Decode segments contribute their prompt length too,
/// but `max_layer_for_batch` refuses to skip whenever any segment is a
/// single-token decode step.
pub fn prompt_skip_policy_for_segments(segments: &[Dsv41SlotSegment]) -> PrefillPromptSkipPolicy {
    PrefillPromptSkipPolicy::new(segments.iter().map(|seg| seg.prompt_len as i64).collect())
}

/// Compute the compact LM-head sample rows for a planned step.
///
/// A segment produces a token when it is a decode segment (`!is_prefill`) or
/// when its last forwarded row reaches the end of its prompt
/// (`segment.next_pos >= segment.prompt_len`). Only that last row
/// (`row_start + row_count - 1`) needs logits; intermediate prefill chunks
/// produce nothing and need no LM-head work at all.
///
/// Segments are contiguous in flat row order, so the returned indices are
/// strictly increasing (as [`ForwardBatch::sample_rows`] requires).
/// The second return value maps each segment index to its compact logits row
/// (`None` when the segment produces no token).
pub fn compute_sample_rows(plan: &Dsv41StepBatch) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut rows = Vec::new();
    let mut per_seg = Vec::with_capacity(plan.segments.len());
    for seg in &plan.segments {
        let produces_token = !seg.is_prefill || seg.next_pos >= seg.prompt_len;
        if produces_token && seg.row_count > 0 {
            per_seg.push(Some(rows.len()));
            rows.push(seg.row_start + seg.row_count - 1);
        } else {
            per_seg.push(None);
        }
    }
    (rows, per_seg)
}

#[derive(Debug)]
struct LivePrefix {
    // Rewinding cannot resurrect overwritten rows, even across multiple forks.
    ring_floor: usize,
    ids: Vec<i32>,
    snapshot: SlotEngramSnapshot,
}

impl LivePrefix {
    fn verified(&self, prompt: &[i32]) -> Option<SlotEngramState> {
        let end = self.ids.len();
        if self.snapshot.prefix_len != end {
            return None;
        }
        self.snapshot.restore(&self.ids).ok()?;
        let mut p = self
            .ids
            .iter()
            .zip(prompt)
            .take(prompt.len().saturating_sub(1))
            .take_while(|(a, b)| a == b)
            .count();
        if p == end && p != 0 {
            return self.snapshot.restore(prompt).ok();
        }
        // A later ratio-2 partial cannot stand in for an earlier one.
        // Replay from a complete pair, only if all 128 history rows survive.
        p &= !1;
        if p == 0 || self.ring_floor.max(end.saturating_sub(136)) > p.saturating_sub(128) {
            return None;
        }
        let mut state = SlotEngramState::new();
        state.set_from_prefix(prompt, p).ok()?;
        Some(state)
    }
}

/// FNV-1a 64-bit hash of a token prefix (used to key Engram snapshots).
pub fn engram_prefix_hash(tokens: &[i32]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for &t in tokens {
        for b in (t as u32).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h ^= tokens.len() as u64;
    h = h.wrapping_mul(FNV_PRIME);
    h ^ (h >> 29)
}

/// Result of resolving a slot's Engram history at a reused prefix boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dsv41PrefixResolution {
    /// A stored snapshot verified against the prompt (tail + re-derived state).
    Snapshot(SlotEngramState),
    /// No snapshot: exact state derived from the authoritative prompt.
    Derived(SlotEngramState),
    /// A stored snapshot disagreed with the prompt: cold-prefill from 0.
    ColdRestart,
}

/// Resolve the Engram state for `prompt[..prefix_len]`.
///
/// This is the #30944 guard: history is always a function of the prompt
/// vector, never reconstructed from cache occupancy. A snapshot that fails
/// `restore` forces a cold restart rather than a silent wrong hash.
pub fn resolve_engram_prefix(
    snapshots: &HashMap<u64, SlotEngramSnapshot>,
    prompt: &[i32],
    prefix_len: usize,
) -> Dsv41PrefixResolution {
    if prefix_len == 0 {
        return Dsv41PrefixResolution::Derived(SlotEngramState::new());
    }
    if prefix_len > prompt.len() {
        return Dsv41PrefixResolution::ColdRestart;
    }
    let key = engram_prefix_hash(&prompt[..prefix_len]);
    if let Some(snap) = snapshots.get(&key) {
        if snap.prefix_len == prefix_len {
            return match snap.restore(prompt) {
                Ok(st) if st.next_pos == prefix_len => Dsv41PrefixResolution::Snapshot(st),
                _ => Dsv41PrefixResolution::ColdRestart,
            };
        }
    }
    let mut st = SlotEngramState::new();
    match st.set_from_prefix(prompt, prefix_len) {
        Ok(()) => Dsv41PrefixResolution::Derived(st),
        Err(_) => Dsv41PrefixResolution::ColdRestart,
    }
}

/// Capture and store a prefix snapshot for `prompt[..state.next_pos]`.
pub fn record_prefix_snapshot(
    snapshots: &mut HashMap<u64, SlotEngramSnapshot>,
    state: &SlotEngramState,
    prompt: &[i32],
) -> Option<u64> {
    let prefix_len = state.next_pos;
    if prefix_len == 0 || prefix_len > prompt.len() {
        return None;
    }
    let prefix = &prompt[..prefix_len];
    match SlotEngramSnapshot::capture(state, prefix) {
        Ok(snap) => {
            let key = engram_prefix_hash(prefix);
            snapshots.insert(key, snap);
            Some(key)
        }
        Err(_) => None,
    }
}

/// Why a slot stopped generating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41StopReason {
    Eos,
    StopToken,
    ContextFull,
}

/// Resolve the prefill start position for a newly admitted slot.
///
/// With cross-slot prefix reuse disabled (the default until per-slot GPU KV and
/// compressor-state copy exists), the slot always cold-prefills from position 0
/// with fresh Engram state and zeroed compressor state. The returned bool is
/// `true` when the caller must force a cold restart. With reuse enabled, a
/// full-prompt prefix hit recomputes its last chunk so logits are produced.
pub fn admit_prefix_start_pos(
    tokens_len: usize,
    slot_pos: usize,
    prefix_chunk_tokens: usize,
    allow_cross_slot_prefix_reuse: bool,
) -> (usize, bool) {
    if !allow_cross_slot_prefix_reuse {
        return (0, true);
    }
    let ct = prefix_chunk_tokens.max(1);
    let start = if slot_pos == tokens_len && slot_pos > 0 {
        slot_pos.saturating_sub(ct)
    } else {
        slot_pos
    };
    (start, false)
}

/// Validate batch row slot and position bounds before dispatching kernels.
pub fn validate_step_batch_bounds(
    rows: &[Dsv41BatchRow],
    max_slots: usize,
    max_ctx: usize,
) -> Result<(), String> {
    for (i, row) in rows.iter().enumerate() {
        if row.slot_id >= max_slots {
            return Err(format!(
                "batch row {i}: slot_id {} out of range (max_slots {max_slots})",
                row.slot_id
            ));
        }
        if row.position < 0 {
            return Err(format!(
                "batch row {i}: negative position {} for slot {}",
                row.position, row.slot_id
            ));
        }
        if row.position as usize >= max_ctx {
            return Err(format!(
                "batch row {i}: position {} >= max_ctx {max_ctx} for slot {}",
                row.position, row.slot_id
            ));
        }
    }
    Ok(())
}

/// Check whether `token` is a configured stop token.
pub fn stop_reason_for(token: i32, cfg: &Dsv41ExecutorConfig) -> Option<Dsv41StopReason> {
    if cfg.eos_token_ids.contains(&token) {
        Some(Dsv41StopReason::Eos)
    } else if cfg.stop_token_ids.contains(&token) {
        Some(Dsv41StopReason::StopToken)
    } else {
        None
    }
}

/// Per-slot result of one executor step.
#[derive(Clone, Debug)]
pub struct Dsv41SlotOutput {
    pub slot_id: usize,
    /// Token sampled at the end of the segment (only for a final prefill
    /// chunk or a decode step; `None` for an intermediate prefill chunk).
    pub sampled_token: Option<i32>,
    /// Tokens newly appended to the slot's token vector this step.
    pub generated_tokens: Vec<i32>,
    pub finished: bool,
    pub stop_reason: Option<Dsv41StopReason>,
}

/// Aggregate result of one executor step.
#[derive(Clone, Debug, Default)]
pub struct Dsv41StepOutput {
    pub tick: u64,
    pub rows: usize,
    pub segments: usize,
    pub slot_outputs: Vec<Dsv41SlotOutput>,
    /// Routed-expert occurrences satisfied by VRAM-resident hot experts.
    pub route_hot_hits: usize,
    /// Total routed-expert occurrences observed by the TierManager.
    pub route_total: usize,
    /// True when this step performed a periodic `expert-profile.bin` flush.
    pub profile_flushed: bool,
    /// True when the Layer-20 prompt-skip policy skipped trailing layers on
    /// this step's pure-prefill batch.
    pub prompt_skip_applied: bool,
}

/// Multi-session DeepSeek-V4.1-Flash executor.
pub struct Dsv41Executor {
    pub weights: Dsv41Weights,
    pub pool: SlotPool,
    pub scratch: Dsv41Scratch,
    pub stream_a: CudaStream,
    pub stream_b: CudaStream,
    pub config: Dsv41ExecutorConfig,
    pub runtimes: Vec<Dsv41SlotRuntime>,
    pub prefix_snapshots: HashMap<u64, SlotEngramSnapshot>,
    live_prefixes: HashMap<usize, LivePrefix>,
    pub steps_run: u64,
    pub profile_dirty: bool,
    pub last_profile_flush_step: u64,
    pub profile_flushes: u64,
    /// Count of executor steps where the Layer-20 prompt-skip fired.
    pub prompt_skip_steps: u64,
    /// Rung-5A CUDA Graph decode cache (pure decode `rows <= 16`).
    pub graphs: Dsv41GraphCache<Dsv41GraphEntry>,
    /// DSpark speculative decode policy / telemetry gate.
    pub dspark_gate: Dsv41DsparkGate,
    /// Snapshot journal for `#30944`-safe speculative rollback (rejected KV rows
    /// and compressor partial state).
    dspark_kv_journal: DeviceBuf,
    /// Per-slot flag: the drafter window must be reset before the next draft
    /// (set after any gated-off / auto-off pure-decode interval, Rung-9 V2).
    dspark_needs_reset: Vec<bool>,
    /// Count of drafter window resets performed after gated-off intervals.
    dspark_window_reset_count: u64,
    /// Count of prefill chunks that injected features into the drafter ring.
    dspark_prefill_inject_chunks: u64,
}

/// Full DSpark telemetry snapshot (server exports these with `dspark_*` keys).
#[derive(Clone, Debug, Default)]
pub struct Dsv41DsparkTelemetry {
    pub loaded: bool,
    pub v2: bool,
    pub mode: String,
    pub gate_enabled: bool,
    pub draft_rounds: u64,
    pub drafted_tokens: u64,
    pub accepted_prefix_tokens: u64,
    pub mean_accept: f64,
    pub mean_accepted_prefix: f64,
    pub mean_committed_tokens: f64,
    pub mean_accept_per_window: f64,
    pub pos_accept: [u64; 5],
    pub pos_attempt: [u64; 5],
    pub rounds_by_k: [u64; 5],
    pub rolling_accept0: f64,
    pub committed_per_round: f64,
    pub guard: bool,
    pub last_k: usize,
    pub last_batch: usize,
    pub auto_off: bool,
    pub auto_off_steps: u64,
    pub window_reset_count: u64,
    pub prefill_inject_chunks: u64,
    pub recent_committed_64: Vec<f64>,
    pub recent_accept_64: Vec<f64>,
    pub recent_committed_256: Vec<f64>,
    pub recent_accept_256: Vec<f64>,
}

/// One prefill -> drafter-ring feature injection span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DSparkPrefillInject {
    pub slot_id: usize,
    pub pos0: i64,
    pub row_offset: usize,
    pub rows: usize,
}

/// Compute the prefill feature injection span for one segment.
/// Base injects the whole final-prefill segment only; `v2` injects the
/// trailing `min(row_count, 128)` rows of every prefill segment so chunks
/// connect into a contiguous 128-token drafter window.
pub fn dspark_prefill_inject_range(
    seg: &Dsv41SlotSegment,
    v2: bool,
) -> Option<DSparkPrefillInject> {
    if !seg.is_prefill || seg.row_count == 0 {
        return None;
    }
    if !v2 && seg.next_pos < seg.prompt_len {
        return None;
    }
    let (skip, rows) = if v2 {
        let n = seg.row_count.min(128);
        (seg.row_count - n, n)
    } else {
        (0, seg.row_count)
    };
    Some(DSparkPrefillInject {
        slot_id: seg.slot_id,
        pos0: seg.pos0 as i64 + skip as i64,
        row_offset: seg.row_start + skip,
        rows,
    })
}

/// Whether this pure-decode step marks active slots for a drafter window
/// reset (gated-off / auto-off / guard-off interval, V2 only).
pub fn dspark_should_mark_reset(
    v2: bool,
    dspark_loaded: bool,
    pure_decode: bool,
    k_gate: usize,
) -> bool {
    v2 && dspark_loaded && pure_decode && k_gate == 0
}

/// One lane drafted for speculative verification.
struct DSparkSpecLane {
    slot_id: usize,
    anchor_pos: i64,
    anchor: i32,
    drafts: Vec<i32>,
    row_start: usize,
    k: usize,
    before: SlotEngramState,
    journal: Vec<JournalEntry>,
}

#[derive(Clone, Copy)]
struct JournalEntry {
    dst: u64,
    off: usize,
    bytes: usize,
    /// SWA physical row position (restored only if rejected); `None` = compressor state (always restored on rejection).
    pos: Option<i64>,
}

fn dspark_d2d(dst: u64, src: u64, bytes: usize, stream: &CudaStream) -> Result<()> {
    check_rc("barbatos_cuda_memcpy_d2d_async(dspark_journal)", unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            dst as *mut std::ffi::c_void,
            src as *const std::ffi::c_void,
            bytes,
            stream.raw(),
        )
    })
}

impl Dsv41Executor {
    pub fn new(weights: Dsv41Weights, pool: SlotPool, config: Dsv41ExecutorConfig) -> Result<Self> {
        config.validate()?;
        let max_slots = pool.max_slots().min(DSV41_MAX_SLOTS);
        if weights.kv_pool.max_slots < pool.max_slots() {
            bail!(
                "Dsv41Executor: kv_pool.max_slots {} < pool.max_slots {}",
                weights.kv_pool.max_slots,
                pool.max_slots()
            );
        }
        if weights.kv_pool.max_ctx < pool.config().context_len {
            bail!(
                "Dsv41Executor: kv_pool.max_ctx {} < pool.context_len {}",
                weights.kv_pool.max_ctx,
                pool.config().context_len
            );
        }
        let stream_a = CudaStream::new()?;
        let stream_b = CudaStream::new()?;
        let scratch_rows = config.scratch_rows(max_slots);
        if config.max_rows > scratch_rows {
            bail!(
                "Dsv41Executor: max_rows {} exceeds scratch rows {} (prefill_chunk_rows {} vs max_slots {})",
                config.max_rows,
                scratch_rows,
                config.prefill_chunk_rows,
                max_slots
            );
        }
        let scratch = Dsv41Scratch::alloc(
            &weights.geometry,
            &weights.kv_pool,
            scratch_rows,
            max_slots,
            &stream_a,
        )?;
        let runtimes = (0..max_slots).map(Dsv41SlotRuntime::new).collect();
        Ok(Self {
            weights,
            pool,
            scratch,
            stream_a,
            stream_b,
            config,
            runtimes,
            prefix_snapshots: HashMap::new(),
            live_prefixes: HashMap::new(),
            steps_run: 0,
            profile_dirty: false,
            last_profile_flush_step: 0,
            profile_flushes: 0,
            prompt_skip_steps: 0,
            graphs: Dsv41GraphCache::with_default_capacity(),
            dspark_gate: Dsv41DsparkGate::new(),
            dspark_kv_journal: DeviceBuf::alloc(2 * 1024 * 1024)?,
            dspark_needs_reset: vec![false; max_slots],
            dspark_window_reset_count: 0,
            dspark_prefill_inject_chunks: 0,
        })
    }

    /// Drop every cached decode graph (e.g. after a VRAM-pressure reallocation
    /// or stream drain). Returns the number of evicted entries.
    pub fn invalidate_cuda_graphs(&mut self) -> usize {
        self.graphs.clear()
    }

    /// True when the live Top-32 NVFP4 DSpark drafter is loaded.
    pub fn dspark_loaded(&self) -> bool {
        self.weights.dspark.is_some()
    }

    /// `(loaded, draft_rounds, mean_accept, auto_off_steps)` for telemetry.
    pub fn dspark_telemetry(&self) -> (bool, u64, f64, u64) {
        (
            self.weights.dspark.is_some(),
            self.dspark_gate.draft_rounds,
            self.dspark_gate.mean_accept,
            self.dspark_gate.auto_off_steps,
        )
    }

    /// Full DSpark telemetry snapshot including per-position/per-k tallies.
    pub fn dspark_telemetry_full(&self) -> Dsv41DsparkTelemetry {
        let loaded = self.weights.dspark.is_some();
        let g = &self.dspark_gate;
        let mode = if !loaded || g.off {
            "off"
        } else if g.auto_off {
            "auto_off"
        } else if g.guard {
            "guard"
        } else if g.measured_rounds < super::dspark::DSPARK_WARMUP_ROUNDS {
            "warmup"
        } else {
            "active"
        };
        Dsv41DsparkTelemetry {
            loaded,
            v2: dspark_v2_enabled(),
            mode: mode.to_string(),
            gate_enabled: loaded && !g.off,
            draft_rounds: g.draft_rounds,
            drafted_tokens: g.drafted_tokens,
            accepted_prefix_tokens: g.accepted_tokens,
            mean_accept: g.mean_accept,
            mean_accepted_prefix: g.mean_accepted_prefix(),
            mean_committed_tokens: g.mean_committed_tokens(),
            mean_accept_per_window: g.mean_accept_per_window(),
            pos_accept: g.pos_accept,
            pos_attempt: g.pos_attempt,
            rounds_by_k: g.rounds_by_k,
            rolling_accept0: g.rolling_accept0,
            committed_per_round: g.committed_per_round,
            guard: g.guard,
            last_k: g.last_k,
            last_batch: g.last_batch,
            auto_off: g.auto_off,
            auto_off_steps: g.auto_off_steps,
            window_reset_count: self.dspark_window_reset_count,
            prefill_inject_chunks: self.dspark_prefill_inject_chunks,
            recent_committed_64: g.recent_committed_64.iter().copied().collect(),
            recent_accept_64: g.recent_accept_64.iter().copied().collect(),
            recent_committed_256: g.recent_committed_256.iter().copied().collect(),
            recent_accept_256: g.recent_accept_256.iter().copied().collect(),
        }
    }

    /// Zero phase counters between benchmark rows (`POST /v1/dspark/reset`).
    pub fn dspark_reset_phase(&mut self) {
        self.dspark_gate.reset_phase();
        self.dspark_window_reset_count = 0;
        self.dspark_prefill_inject_chunks = 0;
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.pool.stats()
    }

    pub fn engram_stats(&self) -> PrefetchStatsSnapshot {
        match &self.weights.engram_prefetcher {
            Some(p) => p.stats(),
            None => PrefetchStatsSnapshot {
                rows_requested: 0,
                rows_read: 0,
                bytes_read: 0,
                physical_bytes_read: 0,
                direct_rows: 0,
                buffered_rows: 0,
                layer_jobs: 0,
                errors: 0,
            },
        }
    }

    /// Admit a session and restore its Engram state at the reused prefix
    /// boundary (or cold-restart when a snapshot disagrees with the prompt).
    pub fn admit(
        &mut self,
        tokens: &[i32],
        priority: Priority,
        sampling: Dsv41SamplingParams,
    ) -> Result<usize> {
        if tokens.is_empty() {
            bail!("Dsv41Executor::admit: empty prompt");
        }
        let slot_id = self
            .pool
            .admit(tokens, priority)
            .map_err(|e| anyhow::anyhow!("SlotPool::admit: {e}"))?;
        let slot_pos = self
            .pool
            .slot(slot_id)
            .ok_or_else(|| anyhow::anyhow!("slot {slot_id} missing after admit"))?
            .pos;
        // Pool hashes describe logical occupancy, not resident device bytes.
        let enabled = self.config.allow_cross_slot_prefix_reuse;
        let donor = self
            .live_prefixes
            .iter()
            .filter(|_| enabled)
            .filter_map(|(&src, live)| {
                Some((src, live.verified(tokens)?, live.ids.len(), live.ring_floor))
            })
            .max_by_key(|(src, st, _, _)| (st.next_pos, *src == slot_id));
        self.live_prefixes.remove(&slot_id);
        let mut state = SlotEngramState::new();
        let had_donor = donor.is_some();
        let mut ring_floor = 0;
        if let Some((src, candidate, end, floor)) = donor {
            let p = candidate.next_pos;
            let copied = src == slot_id
                || self
                    .weights
                    .kv_pool
                    .copy_prefix_from_slot(src, slot_id, p, &self.weights.geometry, &self.stream_a)
                    .is_ok();
            if src != slot_id {
                self.stream_a.sync()?;
            }
            if copied
                && !matches!(
                    resolve_engram_prefix(&self.prefix_snapshots, tokens, p),
                    Dsv41PrefixResolution::ColdRestart
                )
            {
                if p < end {
                    self.zero_slot_compressor_state(slot_id)?;
                }
                ring_floor = if src == slot_id {
                    floor.max(end.saturating_sub(136))
                } else {
                    p.saturating_sub(128)
                };
                state = candidate;
            }
        }
        let start_pos = state.next_pos;
        let cold_restart = start_pos == 0 && (!enabled || slot_pos != 0 || had_donor);
        if start_pos == 0 {
            self.zero_slot_compressor_state(slot_id)?;
        } else {
            let ids = tokens[..start_pos].to_vec();
            let snapshot = SlotEngramSnapshot::capture(&state, &ids)
                .map_err(|e| anyhow::anyhow!("donor snapshot: {e}"))?;
            self.live_prefixes.insert(
                slot_id,
                LivePrefix {
                    ids,
                    snapshot,
                    ring_floor,
                },
            );
        }
        let rt = self
            .runtimes
            .get_mut(slot_id)
            .ok_or_else(|| anyhow::anyhow!("runtime slot {slot_id} missing"))?;
        *rt = Dsv41SlotRuntime {
            slot_id,
            engram_state: state,
            chunk_pos: start_pos,
            prompt_len: tokens.len(),
            sampling,
            finished: false,
            cold_restart,
        };
        if let Some(d) = self.weights.dspark.as_mut() {
            d.reset_slot(slot_id);
        }
        Ok(slot_id)
    }

    /// Zero the compressor partial-group state (`state_kv` + `state_score`)
    /// for one slot across all 4 cache-owning layers.
    fn zero_slot_compressor_state(&mut self, slot_id: usize) -> Result<()> {
        let geom = &self.weights.geometry;
        let max_slots = self.weights.kv_pool.max_slots;
        let n_src = geom.kv_source_layer_ids.len();
        for kv_idx in 0..n_src {
            let layer = geom.kv_source_layer_ids[kv_idx];
            let ratio = geom.compress_ratio(layer).max(1) as usize;
            let bytes = ratio * geom.head_dim * 4;
            let tables: [&[u64]; 2] = [
                self.weights
                    .kv_pool
                    .state_kv_ptrs_host(kv_idx)
                    .unwrap_or(&[]),
                self.weights
                    .kv_pool
                    .state_score_ptrs_host(kv_idx)
                    .unwrap_or(&[]),
            ];
            for ptrs in tables {
                let ptr = ptrs.get(slot_id).copied().unwrap_or(0);
                if ptr != 0 {
                    check_rc("barbatos_cuda_memset_async(compressor_state)", unsafe {
                        ffi::barbatos_cuda_memset_async(
                            ptr as *mut std::ffi::c_void,
                            0,
                            bytes,
                            self.stream_a.raw(),
                        )
                    })?;
                    self.stream_a.sync()?;
                }
            }
        }
        let _ = max_slots;
        Ok(())
    }

    /// Run one continuous-batching step.
    pub fn step(&mut self) -> Result<Dsv41StepOutput> {
        let mut plan = plan_step_batch(&mut self.pool, &mut self.runtimes, &self.config)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if plan.is_empty() {
            return Ok(Dsv41StepOutput {
                tick: plan.tick,
                ..Default::default()
            });
        }
        validate_step_batch_bounds(
            &plan.rows,
            self.weights.kv_pool.max_slots,
            self.weights.kv_pool.max_ctx,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;

        // ---- DSpark gate + optional speculative draft expansion ----
        let dspark_loaded = self.weights.dspark.is_some();
        if dspark_loaded {
            let maxs = self.weights.kv_pool.max_slots;
            for s in 0..maxs {
                let active = self.pool.slot(s).map_or(false, |x| x.is_active());
                if !active {
                    if let Some(d) = self.weights.dspark.as_mut() {
                        d.reset_slot(s);
                    }
                    if let Some(flag) = self.dspark_needs_reset.get_mut(s) {
                        *flag = false;
                    }
                }
            }
        }
        let pure_decode = !plan.segments.is_empty() && plan.segments.iter().all(|s| !s.is_prefill);
        let any_prefill = plan
            .segments
            .iter()
            .any(|s| s.is_prefill && s.row_count > 0);
        let any_final_prefill = plan
            .segments
            .iter()
            .any(|s| s.is_prefill && s.next_pos >= s.prompt_len);
        let all_greedy = plan.segments.iter().all(|s| {
            let t = self.runtimes[s.slot_id].sampling;
            !(t.temperature > 0.0 && t.temperature.is_finite())
        });
        let mut draft_lanes: Vec<DSparkSpecLane> = Vec::new();
        if dspark_loaded {
            if pure_decode {
                let ctx = self.weights.kv_pool.max_ctx;
                let caps: Vec<usize> = plan
                    .segments
                    .iter()
                    .map(|s| ctx.saturating_sub(s.pos0 as usize + 1).min(5))
                    .collect();
                let k_gate =
                    self.dspark_gate
                        .n_drafts(&caps, true, all_greedy && plan.segments.len() <= 3);
                if dspark_should_mark_reset(dspark_v2_enabled(), dspark_loaded, pure_decode, k_gate)
                {
                    // Gated-off / auto-off / guard-off pure-decode interval:
                    // mark active slots so the next draft starts with a clean
                    // drafter window instead of a position gap.
                    let maxs = self.weights.kv_pool.max_slots;
                    for s in 0..maxs {
                        if self.pool.slot(s).map_or(false, |x| x.is_active()) {
                            if let Some(flag) = self.dspark_needs_reset.get_mut(s) {
                                *flag = true;
                            }
                        }
                    }
                }
                if k_gate > 0 {
                    let mut new_rows = Vec::new();
                    let mut new_segments = Vec::new();
                    let mut new_steps = Vec::new();
                    for seg in &plan.segments {
                        let anchor = plan.rows[seg.row_start].token;
                        let anchor_pos = seg.pos0 as i64;
                        let prev_token = if anchor_pos > 0 {
                            self.pool
                                .slot(seg.slot_id)
                                .and_then(|s| s.tokens.get((anchor_pos - 1) as usize).copied())
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        let needs_reset = self
                            .dspark_needs_reset
                            .get(seg.slot_id)
                            .copied()
                            .unwrap_or(false);
                        let drafts = {
                            let d = self.weights.dspark.as_mut().unwrap();
                            if needs_reset {
                                d.reset_slot(seg.slot_id);
                            }
                            d.draft_block(
                                seg.slot_id,
                                anchor_pos,
                                anchor,
                                prev_token,
                                k_gate,
                                &self.stream_a,
                            )?
                        };
                        if needs_reset {
                            if let Some(flag) = self.dspark_needs_reset.get_mut(seg.slot_id) {
                                *flag = false;
                            }
                            self.dspark_window_reset_count += 1;
                        }
                        let k = drafts.len();
                        if k == 0 {
                            bail!("DSpark: draft_block returned no drafts");
                        }
                        let row_start = new_rows.len();
                        let mut seg_tokens = Vec::with_capacity(k + 1);
                        seg_tokens.push(anchor);
                        seg_tokens.extend_from_slice(&drafts);
                        for (j, &tok) in seg_tokens.iter().enumerate() {
                            new_rows.push(Dsv41BatchRow {
                                slot_id: seg.slot_id,
                                token: tok,
                                position: seg.pos0 + j as i32,
                            });
                        }
                        let step = SessionStep::from_state(
                            seg.slot_id,
                            &self.runtimes[seg.slot_id].engram_state,
                            &seg_tokens,
                        );
                        new_steps.push(step);
                        new_segments.push(Dsv41SlotSegment {
                            slot_id: seg.slot_id,
                            row_start,
                            row_count: k + 1,
                            is_prefill: false,
                            pos0: seg.pos0,
                            next_pos: seg.pos0 as usize + k + 1,
                            prompt_len: seg.prompt_len,
                        });
                        draft_lanes.push(DSparkSpecLane {
                            slot_id: seg.slot_id,
                            anchor_pos,
                            anchor,
                            drafts,
                            row_start,
                            k,
                            before: self.runtimes[seg.slot_id].engram_state.clone(),
                            journal: Vec::new(),
                        });
                    }
                    plan = Dsv41StepBatch {
                        tick: plan.tick,
                        rows: new_rows,
                        segments: new_segments,
                        engram_steps: new_steps,
                    };
                    plan.validate(self.config.max_rows, self.config.max_batch_sessions)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    validate_step_batch_bounds(
                        &plan.rows,
                        self.weights.kv_pool.max_slots,
                        self.weights.kv_pool.max_ctx,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
            } else {
                let _ = self.dspark_gate.n_drafts(&[], true, false);
            }
        }
        let spec_mode = !draft_lanes.is_empty();
        self.scratch.dspark_tap_active = if dspark_v2_enabled() {
            // Rung-9 V2: only tap when a verify consumer or prefill window
            // injection needs it. Auto-off/guard-off decode steps stay
            // tap-off so CUDA graphs replay and no wasted tap copies run.
            dspark_loaded && (spec_mode || any_prefill)
        } else {
            dspark_loaded && (pure_decode || any_final_prefill)
        };
        let rows = plan.rows.len();
        let n_seg = plan.segments.len();
        let (sample_rows, seg_sample_idx) = if spec_mode {
            ((0..rows).collect::<Vec<_>>(), vec![None; n_seg])
        } else {
            compute_sample_rows(&plan)
        };
        let n_sample = sample_rows.len();
        let slot_ids: Vec<i32> = plan.rows.iter().map(|r| r.slot_id as i32).collect();
        let positions: Vec<i32> = plan.rows.iter().map(|r| r.position).collect();
        let tokens: Vec<i32> = plan.rows.iter().map(|r| r.token).collect();
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &plan.engram_steps,
            engram_keep: None,
            sample_rows: Some(&sample_rows),
        };
        let skip_policy = prompt_skip_policy_for_segments(&plan.segments);
        // Unpublish before any write, including a partially failed forward.
        let mut previous = HashMap::new();
        for seg in &plan.segments {
            if let Some(live) = self.live_prefixes.remove(&seg.slot_id) {
                previous.insert(seg.slot_id, (live.ids, live.ring_floor));
            }
        }

        // Snapshot rejected-overwriting KV rows / compressor state for rollback.
        if spec_mode {
            let journal = &mut self.dspark_kv_journal;
            let weights = &self.weights;
            let stream = &self.stream_a;
            let layout = &weights.kv_pool.layout;
            let win_bytes = layout.win_row_bytes;
            let ws = layout.window_slots;
            let mut cursor = 0usize;
            for lane in draft_lanes.iter_mut() {
                for layer in 0..layout.n_layers {
                    if let Some(ptrs) = weights.kv_pool.swa_ptrs_host(layer) {
                        let base = ptrs.get(lane.slot_id).copied().unwrap_or(0);
                        if base != 0 {
                            for j in 0..=lane.k {
                                let pos = lane.anchor_pos + j as i64;
                                let phys = (pos as usize) % ws;
                                let src = base + (phys * win_bytes) as u64;
                                if cursor + win_bytes > journal.bytes() {
                                    bail!("DSpark rollback journal full");
                                }
                                dspark_d2d(
                                    journal.device_addr() + cursor as u64,
                                    src,
                                    win_bytes,
                                    stream,
                                )?;
                                lane.journal.push(JournalEntry {
                                    dst: src,
                                    off: cursor,
                                    bytes: win_bytes,
                                    pos: Some(pos),
                                });
                                cursor += win_bytes;
                            }
                        }
                    }
                }
                for (si, cs) in layout.comp_sources.iter().enumerate() {
                    let bytes = cs.ratio * 512 * 4;
                    for table in [
                        weights.kv_pool.state_kv_ptrs_host(si),
                        weights.kv_pool.state_score_ptrs_host(si),
                    ] {
                        if let Some(tbl) = table {
                            let base = tbl.get(lane.slot_id).copied().unwrap_or(0);
                            if base != 0 {
                                if cursor + bytes > journal.bytes() {
                                    bail!("DSpark rollback journal full");
                                }
                                dspark_d2d(
                                    journal.device_addr() + cursor as u64,
                                    base,
                                    bytes,
                                    stream,
                                )?;
                                lane.journal.push(JournalEntry {
                                    dst: base,
                                    off: cursor,
                                    bytes,
                                    pos: None,
                                });
                                cursor += bytes;
                            }
                        }
                    }
                }
            }
        }

        let skip_stats = forward_batch_with_graph_cache(
            &self.weights,
            &mut self.scratch,
            &self.stream_a,
            &self.stream_b,
            &batch,
            &skip_policy,
            &mut self.graphs,
        )?;
        if skip_stats.skipped {
            self.prompt_skip_steps += 1;
        }

        // ---- Speculative verify (argmax, exact rollback, DSpark inject) ----
        let n_vocab = self.scratch.n_vocab;
        let mut spec_emitted: Option<Vec<Vec<i32>>> = None;
        let mut spec_accepted: Vec<usize> = Vec::new();
        if spec_mode {
            check_rc("barbatos_argmax_f32(dspark_verify)", unsafe {
                ffi::barbatos_argmax_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.dspark_pred_ids_dev.as_mut_ptr() as *mut i32,
                    rows as i32,
                    n_vocab as i32,
                    self.stream_a.raw(),
                )
            })?;
            check_rc("barbatos_cuda_memcpy_d2h_async(dspark_preds)", unsafe {
                ffi::barbatos_cuda_memcpy_d2h_async(
                    self.scratch.dspark_pred_ids_pinned.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.dspark_pred_ids_dev.as_ptr(),
                    rows * 4,
                    self.stream_a.raw(),
                )
            })?;
            self.stream_a.sync()?;
            let preds =
                super::scratch::read_pinned_i32(&self.scratch.dspark_pred_ids_pinned, rows)?;
            let eos = self.config.eos_token_ids.first().copied();
            let mut accepted_counts = Vec::with_capacity(draft_lanes.len());
            let mut emitted_all = Vec::with_capacity(draft_lanes.len());
            for lane in draft_lanes.iter() {
                let pred_lane = &preds[lane.row_start..lane.row_start + lane.k + 1];
                let verify_plan = Dsv41SpecVerifyPlan::new(&lane.before, lane.anchor, &lane.drafts)
                    .map_err(|e| anyhow::anyhow!(e))?;
                let commit = {
                    let st = &mut self.runtimes[lane.slot_id].engram_state;
                    verify_plan
                        .finish(st, lane.k + 1, eos, |i| pred_lane[i])
                        .map_err(|e| anyhow::anyhow!(e))?
                };
                let accepted = commit.accepted;
                accepted_counts.push(accepted);
                if accepted < lane.k {
                    // Restore rejected SWA rows and compressor partial state.
                    for e in &lane.journal {
                        let restore = e
                            .pos
                            .map_or(true, |p| p > lane.anchor_pos + accepted as i64);
                        if restore {
                            dspark_d2d(
                                e.dst,
                                self.dspark_kv_journal.device_addr() + e.off as u64,
                                e.bytes,
                                &self.stream_a,
                            )?;
                        }
                    }
                    // Replay retained inputs without emission to regenerate exact state.
                    let mut r_tokens = vec![lane.anchor];
                    r_tokens.extend_from_slice(&lane.drafts[..accepted]);
                    let n_rep = r_tokens.len();
                    let r_slots = vec![lane.slot_id as i32; n_rep];
                    let r_pos: Vec<i32> = (0..n_rep)
                        .map(|j| (lane.anchor_pos + j as i64) as i32)
                        .collect();
                    let r_steps = vec![SessionStep::from_state(
                        lane.slot_id,
                        &lane.before,
                        &r_tokens,
                    )];
                    let empty: [usize; 0] = [];
                    let rbatch = ForwardBatch {
                        slot_ids: &r_slots,
                        positions: &r_pos,
                        tokens: &r_tokens,
                        engram_steps: &r_steps,
                        engram_keep: None,
                        sample_rows: Some(&empty),
                    };
                    let tap_was = self.scratch.dspark_tap_active;
                    self.scratch.dspark_tap_active = false;
                    forward_batch(
                        &self.weights,
                        &mut self.scratch,
                        &self.stream_a,
                        &self.stream_b,
                        &rbatch,
                    )?;
                    self.scratch.dspark_tap_active = tap_was;
                }
                let inject_n = accepted + 1;
                let tap_ptr = self.scratch.dspark_tap_buf.as_ptr() as *const f32;
                if let Some(d) = self.weights.dspark.as_mut() {
                    d.inject_hidden_rows(
                        lane.slot_id,
                        lane.anchor_pos,
                        tap_ptr,
                        lane.row_start,
                        inject_n,
                        &self.stream_a,
                    )?;
                }
                emitted_all.push(commit.emitted);
            }
            self.dspark_gate
                .record(&accepted_counts)
                .map_err(|e| anyhow::anyhow!(e))?;
            spec_accepted = accepted_counts;
            spec_emitted = Some(emitted_all);
        } else if dspark_loaded
            && (if dspark_v2_enabled() {
                any_prefill
            } else {
                any_final_prefill
            })
        {
            // Commit prefill target-layer features so the first decode draft
            // has a populated window. Base injects only the final prefill
            // chunk; Rung-9 V2 injects the trailing <=128 rows of every
            // prefill segment to keep chunk boundaries contiguous.
            let tap_ptr = self.scratch.dspark_tap_buf.as_ptr() as *const f32;
            let v2_prefill = dspark_v2_enabled();
            for seg in &plan.segments {
                let Some(inject) = dspark_prefill_inject_range(seg, v2_prefill) else {
                    continue;
                };
                if let Some(d) = self.weights.dspark.as_mut() {
                    d.inject_hidden_rows(
                        inject.slot_id,
                        inject.pos0,
                        tap_ptr,
                        inject.row_offset,
                        inject.rows,
                        &self.stream_a,
                    )?;
                }
                self.dspark_prefill_inject_chunks += 1;
            }
        }

        // ---- Stage per-segment sampling params + launch top-k/top-p ----
        // Only segments that produce a token are sampled; their logits live
        // compactly at rows `0..n_sample` (see `compute_sample_rows`).
        let param_size = std::mem::size_of::<Dsv41SampleParamsGpu>();
        if !spec_mode && n_sample > 0 {
            let mut params_host = vec![0u8; n_sample * param_size];
            for (si, seg) in plan.segments.iter().enumerate() {
                let Some(sidx) = seg_sample_idx[si] else {
                    continue;
                };
                let p = self.runtimes[seg.slot_id].sampling.to_gpu(true);
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &p as *const Dsv41SampleParamsGpu as *const u8,
                        param_size,
                    )
                };
                params_host[sidx * param_size..(sidx + 1) * param_size].copy_from_slice(bytes);
            }
            {
                let pinned = self.scratch.sample_params_pinned.as_mut_slice();
                pinned[..params_host.len()].copy_from_slice(&params_host);
                let src = self.scratch.sample_params_pinned.as_ptr() as *const std::ffi::c_void;
                let dst = self.scratch.sample_params_dev.as_mut_ptr();
                check_rc("barbatos_cuda_memcpy_h2d_async(sample_params)", unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        dst,
                        src,
                        params_host.len(),
                        self.stream_a.raw(),
                    )
                })?;
            }
            // Dispatch compact sample rows in <= 32-row slices so the
            // split-vocab sampler never exceeds its kSplitMaxRows = 32 tables.
            let logits_base = self.scratch.logits.as_ptr() as *const f32;
            let out_base = self.scratch.sample_out_ids_dev.as_mut_ptr() as *mut i32;
            let params_base = self.scratch.sample_params_dev.as_ptr() as *const u8;
            for (start, end) in sample_row_chunks(n_sample) {
                let rows_in_slice = end - start;
                let logits_ptr = unsafe { logits_base.add(start * n_vocab) };
                let out_ptr = unsafe { out_base.add(start) };
                let params_ptr =
                    unsafe { params_base.add(start * param_size) as *const std::ffi::c_void };
                check_rc("barbatos_sample_topkp_f32", unsafe {
                    ffi::barbatos_sample_topkp_f32(
                        logits_ptr,
                        out_ptr,
                        rows_in_slice as i32,
                        n_vocab as i32,
                        params_ptr,
                        self.stream_a.raw(),
                    )
                })?;
            }
        }

        // ---- Async D2H of sampled ids + optional route ids, then one sync ----
        if !spec_mode && n_sample > 0 {
            let src = self.scratch.sample_out_ids_dev.as_ptr();
            let dst = self.scratch.sample_out_ids_pinned.as_mut_ptr() as *mut std::ffi::c_void;
            check_rc("barbatos_cuda_memcpy_d2h_async(sample_ids)", unsafe {
                ffi::barbatos_cuda_memcpy_d2h_async(dst, src, n_sample * 4, self.stream_a.raw())
            })?;
        }
        // Route-id readback feeds the online TierManager profile only. When no
        // profile path is configured, skip the full-capacity download and the
        // per-step host allocation entirely. When enabled, download only the
        // compact `layers_run * rows * top_k` prefix into the reused pinned
        // buffer (skipped prompt-skip layers are never read).
        let routes_enabled = !spec_mode && self.config.profile_path.is_some();
        let mut route_elems = 0usize;
        if routes_enabled {
            route_elems = skip_stats.max_layer * rows * self.scratch.top_k;
            check_rc("barbatos_cuda_memcpy_d2h_async(route_ids)", unsafe {
                ffi::barbatos_cuda_memcpy_d2h_async(
                    self.scratch.route_ids_pinned.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.route_ids_log.as_ptr(),
                    route_elems * 4,
                    self.stream_a.raw(),
                )
            })?;
        }
        if (!spec_mode && n_sample > 0) || routes_enabled {
            self.stream_a.sync()?;
        }
        let sampled = if !spec_mode && n_sample > 0 {
            super::scratch::read_pinned_i32(&self.scratch.sample_out_ids_pinned, n_sample)?
        } else {
            Vec::new()
        };

        // ---- TierManager online hit tracking ----
        let (route_hot_hits, route_total) = if routes_enabled && route_elems > 0 {
            let ids = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.route_ids_pinned.as_ptr() as *const i32,
                    route_elems,
                )
            };
            observe_routes(
                &mut self.weights,
                &self.scratch,
                ids,
                &plan,
                skip_stats.max_layer,
                rows,
            )
        } else {
            (0, 0)
        };
        if route_total > 0 {
            self.profile_dirty = true;
        }

        // ---- Commit per-segment state, snapshots, EOS/stop ----
        let mut slot_outputs = Vec::with_capacity(n_seg);
        let ct = self.pool.config().prefix_chunk_tokens.max(1);
        if let Some(ref emitted_all) = spec_emitted {
            for (si, seg) in plan.segments.iter().enumerate() {
                let slot_id = seg.slot_id;
                let emitted = &emitted_all[si];
                let mut generated = Vec::new();
                let mut finished = false;
                let mut stop_reason = None;
                for &tok in emitted {
                    let out = self.append_generated(slot_id, tok);
                    generated.extend(out.generated);
                    if out.finished {
                        finished = true;
                        stop_reason = out.stop_reason;
                        break;
                    }
                }
                if finished {
                    if let Some(d) = self.weights.dspark.as_mut() {
                        d.reset_slot(slot_id);
                    }
                }
                slot_outputs.push(Dsv41SlotOutput {
                    slot_id,
                    sampled_token: emitted.last().copied(),
                    generated_tokens: generated,
                    finished,
                    stop_reason,
                });
            }
        } else {
            for (si, seg) in plan.segments.iter().enumerate() {
                let slot_id = seg.slot_id;
                let next_token = seg_sample_idx[si].map(|k| sampled[k]);
                if seg.is_prefill {
                    let seg_tokens: Vec<i32> =
                        tokens[seg.row_start..seg.row_start + seg.row_count].to_vec();
                    let rt = &mut self.runtimes[slot_id];
                    rt.engram_state
                        .commit(&seg_tokens)
                        .map_err(|e| anyhow::anyhow!("engram commit prefill: {e}"))?;
                    rt.chunk_pos += seg.row_count;
                    let chunk_pos = rt.chunk_pos;
                    let prompt_len = rt.prompt_len;
                    // Snapshot at chunk boundaries and at prompt completion.
                    if chunk_pos % ct == 0 || chunk_pos == prompt_len {
                        let prompt = self
                            .pool
                            .slot(slot_id)
                            .map(|s| s.tokens.clone())
                            .unwrap_or_default();
                        if chunk_pos <= prompt.len() {
                            record_prefix_snapshot(
                                &mut self.prefix_snapshots,
                                &self.runtimes[slot_id].engram_state,
                                &prompt,
                            );
                        }
                    }
                    if chunk_pos < prompt_len {
                        slot_outputs.push(Dsv41SlotOutput {
                            slot_id,
                            sampled_token: None,
                            generated_tokens: Vec::new(),
                            finished: false,
                            stop_reason: None,
                        });
                        continue;
                    }
                    // Prompt complete: finalize prefill and append first sampled token.
                    let next_token =
                        next_token.expect("final prefill segment must produce a sampled token");
                    self.pool
                        .finish_prefill(slot_id)
                        .map_err(|e| anyhow::anyhow!("finish_prefill: {e}"))?;
                    let out = self.append_generated(slot_id, next_token);
                    slot_outputs.push(Dsv41SlotOutput {
                        slot_id,
                        sampled_token: Some(next_token),
                        generated_tokens: out.generated,
                        finished: out.finished,
                        stop_reason: out.stop_reason,
                    });
                } else {
                    // Decode: the forwarded token's KV is now written; commit it to
                    // the Engram history before appending the next sampled token.
                    let forwarded = tokens[seg.row_start];
                    {
                        let rt = &mut self.runtimes[slot_id];
                        rt.engram_state
                            .commit(&[forwarded])
                            .map_err(|e| anyhow::anyhow!("engram commit decode: {e}"))?;
                        let next_pos = rt.engram_state.next_pos;
                        if next_pos % ct == 0 {
                            let prompt = self
                                .pool
                                .slot(slot_id)
                                .map(|s| s.tokens.clone())
                                .unwrap_or_default();
                            if next_pos <= prompt.len() {
                                record_prefix_snapshot(
                                    &mut self.prefix_snapshots,
                                    &self.runtimes[slot_id].engram_state,
                                    &prompt,
                                );
                            }
                        }
                    }
                    let next_token =
                        next_token.expect("decode segment must produce a sampled token");
                    let out = self.append_generated(slot_id, next_token);
                    slot_outputs.push(Dsv41SlotOutput {
                        slot_id,
                        sampled_token: Some(next_token),
                        generated_tokens: out.generated,
                        finished: out.finished,
                        stop_reason: out.stop_reason,
                    });
                }
            }
        }

        // Release can clear pool tokens. Publish from the actual forwarded rows,
        // never the newly sampled (pending) token.
        if self.config.allow_cross_slot_prefix_reuse {
            if spec_emitted.is_some() {
                for (si, seg) in plan.segments.iter().enumerate() {
                    let id = seg.slot_id;
                    let n_acc = spec_accepted[si] + 1;
                    let state = &self.runtimes[id].engram_state;
                    let (mut ids, floor) = previous.remove(&id).unwrap_or_default();
                    if ids.len() + n_acc != state.next_pos {
                        continue;
                    }
                    ids.extend_from_slice(&tokens[seg.row_start..seg.row_start + n_acc]);
                    if let Ok(snapshot) = SlotEngramSnapshot::capture(state, &ids) {
                        let ring_floor = floor.max(ids.len().saturating_sub(136));
                        self.live_prefixes.insert(
                            id,
                            LivePrefix {
                                ids,
                                snapshot,
                                ring_floor,
                            },
                        );
                    }
                }
            } else {
                for seg in &plan.segments {
                    let id = seg.slot_id;
                    let state = &self.runtimes[id].engram_state;
                    let (mut ids, floor) = previous.remove(&id).unwrap_or_default();
                    if ids.len() + seg.row_count != state.next_pos {
                        continue;
                    }
                    ids.extend_from_slice(&tokens[seg.row_start..seg.row_start + seg.row_count]);
                    if let Ok(snapshot) = SlotEngramSnapshot::capture(state, &ids) {
                        let ring_floor = floor.max(ids.len().saturating_sub(136));
                        self.live_prefixes.insert(
                            id,
                            LivePrefix {
                                ids,
                                snapshot,
                                ring_floor,
                            },
                        );
                    }
                }
            }
        }
        self.steps_run += 1;
        let mut profile_flushed = false;
        let interval = self.config.profile_flush_interval_steps;
        if self.profile_dirty && interval > 0 && self.steps_run % interval == 0 {
            profile_flushed = self.flush_profile()?;
        }

        Ok(Dsv41StepOutput {
            tick: plan.tick,
            rows,
            segments: n_seg,
            slot_outputs,
            route_hot_hits,
            route_total,
            profile_flushed,
            prompt_skip_applied: skip_stats.skipped,
        })
    }

    /// Append a sampled token to the slot; handle stop tokens and context-full.
    fn append_generated(&mut self, slot_id: usize, token: i32) -> AppendOutcome {
        let stop = stop_reason_for(token, &self.config);
        let push_res = self.pool.push_token(slot_id, token);
        if let Err(e) = push_res {
            // Context full: release the slot and report it as finished.
            let _ = self.pool.release(slot_id);
            self.runtimes[slot_id].finished = true;
            let reason = if e.contains("context full") {
                Dsv41StopReason::ContextFull
            } else {
                Dsv41StopReason::StopToken
            };
            return AppendOutcome {
                generated: vec![token],
                finished: true,
                stop_reason: Some(reason),
            };
        }
        if let Some(reason) = stop {
            let _ = self.pool.release(slot_id);
            self.runtimes[slot_id].finished = true;
            return AppendOutcome {
                generated: vec![token],
                finished: true,
                stop_reason: Some(reason),
            };
        }
        AppendOutcome {
            generated: vec![token],
            finished: false,
            stop_reason: None,
        }
    }

    /// Persist the online expert profile (`expert-profile.bin`) if dirty.
    pub fn flush_profile(&mut self) -> Result<bool> {
        let Some(path) = self.config.profile_path.clone() else {
            return Ok(false);
        };
        self.weights
            .tier_manager
            .hits
            .save_bin(&path)
            .map_err(|e| anyhow::anyhow!("save {}: {e}", path.display()))?;
        self.profile_dirty = false;
        self.last_profile_flush_step = self.steps_run;
        self.profile_flushes += 1;
        Ok(true)
    }

    /// Flush the profile on shutdown (best effort).
    pub fn shutdown(&mut self) {
        if self.profile_dirty {
            let _ = self.flush_profile();
        }
    }

    /// Prefix-safe rollback of a slot to `to_pos` (generated tokens only).
    ///
    /// Rewinds the slot pool, re-derives the Engram state from the remaining
    /// authoritative tokens, and drops snapshots above the rollback point.
    pub fn rollback_slot(&mut self, slot_id: usize, to_pos: usize) -> Result<()> {
        let slot = self
            .pool
            .slot(slot_id)
            .ok_or_else(|| anyhow::anyhow!("rollback_slot: slot {slot_id} missing"))?;
        if to_pos > slot.pos {
            bail!("rollback_slot: to_pos {} > slot pos {}", to_pos, slot.pos);
        }
        self.live_prefixes.remove(&slot_id);
        self.pool
            .rewind(slot_id, to_pos)
            .map_err(|e| anyhow::anyhow!("SlotPool::rewind: {e}"))?;
        let prompt = self.pool.slot(slot_id).unwrap().tokens.clone();
        let rt = self
            .runtimes
            .get_mut(slot_id)
            .ok_or_else(|| anyhow::anyhow!("rollback_slot: runtime {slot_id} missing"))?;
        if to_pos > rt.engram_state.next_pos {
            bail!(
                "rollback_slot: to_pos {} > Engram next_pos {}",
                to_pos,
                rt.engram_state.next_pos
            );
        }
        rt.engram_state
            .rollback(to_pos, &prompt)
            .map_err(|e| anyhow::anyhow!("engram rollback: {e}"))?;
        rt.chunk_pos = to_pos.min(rt.prompt_len);
        rt.finished = false;
        self.prefix_snapshots.retain(|_, s| s.prefix_len <= to_pos);
        Ok(())
    }
}

struct AppendOutcome {
    generated: Vec<i32>,
    finished: bool,
    stop_reason: Option<Dsv41StopReason>,
}

/// Record routed expert hits in the online `TierManager` and count hot hits.
///
/// `ids` is the compact `[n_layers, rows, top_k]` i32 route log downloaded
/// from `scratch.route_ids_log` (row stride `rows`, not `max_rows`).
fn observe_routes(
    weights: &mut Dsv41Weights,
    scratch: &Dsv41Scratch,
    ids: &[i32],
    plan: &Dsv41StepBatch,
    n_layers: usize,
    rows: usize,
) -> (usize, usize) {
    let top_k = scratch.top_k;
    let n_expert = weights.geometry.n_expert;
    let mut requests = Vec::new();
    let mut hot_hits = 0usize;
    let mut total = 0usize;
    for layer in 0..n_layers {
        let base = layer * rows * top_k;
        for seg in &plan.segments {
            let mut experts = Vec::new();
            for r in 0..seg.row_count {
                let row = seg.row_start + r;
                let row_base = base + row * top_k;
                for k in 0..top_k {
                    if row_base + k >= ids.len() {
                        break;
                    }
                    let e = ids[row_base + k];
                    if e >= 0 && (e as usize) < n_expert {
                        experts.push(e as usize);
                    }
                }
            }
            if experts.is_empty() {
                continue;
            }
            total += experts.len();
            for &e in &experts {
                if weights.tier_manager.is_hot(layer, e) {
                    hot_hits += 1;
                }
            }
            requests.push(RouteRequest {
                session_id: seg.slot_id,
                layer,
                experts,
            });
        }
    }
    if !requests.is_empty() {
        let _ = weights.tier_manager.observe_routes(&requests);
    }
    (hot_hits, total)
}

impl Drop for Dsv41Executor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Pure helper: is a periodic profile flush due?
pub fn profile_flush_due(steps_run: u64, interval: u64, profile_dirty: bool) -> bool {
    profile_dirty && interval > 0 && steps_run % interval == 0
}

/// True when a slot is waiting on prefill work.
pub fn slot_needs_prefill(pool: &SlotPool, slot_id: usize, rt: &Dsv41SlotRuntime) -> bool {
    pool.slot(slot_id)
        .map(|s| s.state != SlotState::Free && rt.chunk_pos < s.tokens.len())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::slots::SlotPoolConfig;

    fn small_pool(max_slots: usize, chunk: usize) -> SlotPool {
        let mut cfg = SlotPoolConfig::for_context(4096).with_max_slots(max_slots);
        cfg.prefix_chunk_tokens = chunk;
        SlotPool::new(cfg).unwrap()
    }

    fn small_cfg(max_rows: usize, max_sessions: usize, chunk_rows: usize) -> Dsv41ExecutorConfig {
        Dsv41ExecutorConfig {
            max_batch_sessions: max_sessions,
            max_rows,
            prefill_chunk_rows: chunk_rows,
            ..Default::default()
        }
    }

    #[test]
    fn plan_mixed_prefill_and_multi_session_decode() {
        let mut pool = small_pool(4, 4);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..4).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(8, 4, 4);

        // Slot A: 10-token prompt, needs prefill.
        let a_tokens: Vec<i32> = (0..10).map(|i| 100 + i).collect();
        let a = pool.admit(&a_tokens, Priority::Interactive).unwrap();
        runtimes[a].prompt_len = a_tokens.len();
        runtimes[a].chunk_pos = 0;
        runtimes[a].engram_state = SlotEngramState::new();

        // Slot B: 4-token prompt already prefilled + one pending decode token.
        let b_prompt = vec![1, 2, 3, 4];
        let b = pool.admit(&b_prompt, Priority::Interactive).unwrap();
        pool.finish_prefill(b).unwrap();
        pool.push_token(b, 99).unwrap();
        runtimes[b].prompt_len = 4;
        runtimes[b].chunk_pos = 4;
        let mut bst = SlotEngramState::new();
        bst.set_from_prefix(&b_prompt, 4).unwrap();
        runtimes[b].engram_state = bst;

        // Slot C: 8-token prompt, needs prefill.
        let c_tokens: Vec<i32> = (0..8).map(|i| 200 + i).collect();
        let c = pool.admit(&c_tokens, Priority::Interactive).unwrap();
        runtimes[c].prompt_len = c_tokens.len();
        runtimes[c].chunk_pos = 0;
        runtimes[c].engram_state = SlotEngramState::new();

        let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        plan.validate(cfg.max_rows, cfg.max_batch_sessions).unwrap();
        // 1 decode row + 4 prefill rows for A + 3 prefill rows for C = 8.
        assert_eq!(plan.rows.len(), 8);
        assert_eq!(plan.segments.len(), 3);

        let seg_a = plan.segments.iter().find(|s| s.slot_id == a).unwrap();
        let seg_b = plan.segments.iter().find(|s| s.slot_id == b).unwrap();
        let seg_c = plan.segments.iter().find(|s| s.slot_id == c).unwrap();
        assert!(seg_a.is_prefill && seg_a.row_count == 4 && seg_a.pos0 == 0);
        assert!(!seg_b.is_prefill && seg_b.row_count == 1 && seg_b.pos0 == 4);
        assert!(seg_c.is_prefill && seg_c.row_count == 3 && seg_c.pos0 == 0);

        let brow = plan.rows[seg_b.row_start];
        assert_eq!(brow.token, 99);
        assert_eq!(brow.position, 4);

        for seg in &plan.segments {
            let step = plan
                .engram_steps
                .iter()
                .find(|s| s.session_id == seg.slot_id)
                .unwrap();
            assert_eq!(step.tokens.len(), seg.row_count);
            assert_eq!(step.pos0, seg.pos0 as i64);
        }
        assert_eq!(plan.engram_steps.len(), 3);

        // Smaller budget: decode still gets its row, prefill shares the rest.
        let cfg4 = small_cfg(4, 4, 4);
        let plan4 = plan_step_batch(&mut pool, &mut runtimes, &cfg4).unwrap();
        assert_eq!(plan4.rows.len(), 4);
        let seg_b4 = plan4.segments.iter().find(|s| s.slot_id == b).unwrap();
        assert_eq!(seg_b4.row_count, 1);
        assert!(plan4.segments.iter().all(|s| s.row_count <= 4));
    }

    #[test]
    fn plan_respects_prefill_chunk_and_session_order() {
        let mut pool = small_pool(2, 4);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..2).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(6, 2, 3);
        let p0: Vec<i32> = (0..20).collect();
        let p1: Vec<i32> = (100..112).collect();
        let s0 = pool.admit(&p0, Priority::Interactive).unwrap();
        let s1 = pool.admit(&p1, Priority::Interactive).unwrap();
        for (sid, len) in [(s0, p0.len()), (s1, p1.len())] {
            runtimes[sid].prompt_len = len;
            runtimes[sid].chunk_pos = 0;
        }
        let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        plan.validate(cfg.max_rows, cfg.max_batch_sessions).unwrap();
        assert_eq!(plan.rows.len(), 6);
        // Each session capped at prefill_chunk_rows = 3.
        assert_eq!(plan.segments.len(), 2);
        assert_eq!(plan.segments[0].row_count, 3);
        assert_eq!(plan.segments[1].row_count, 3);
        // Rows are contiguous per session and positions ascend.
        for seg in &plan.segments {
            for j in 0..seg.row_count {
                let row = plan.rows[seg.row_start + j];
                assert_eq!(row.slot_id, seg.slot_id);
                assert_eq!(row.position as usize, seg.pos0 as usize + j);
            }
        }
    }

    #[test]
    fn engram_prefetch_overlaps_layer_zero() {
        let geom = super::super::forward::test_geometry_1214();
        let sched = super::super::forward::layer_schedule(&geom);
        let waits = super::super::forward::engram_wait_schedule(&geom);
        // Issued once before layer 0, consumed at layers 1 and 14.
        assert_eq!(waits, vec![(1, 0), (14, 1)]);
        assert!(waits.iter().all(|(layer, _)| *layer > 0));
        // Layer 1 waits before its attention mix; layer 14 later in the stack.
        assert_eq!(sched[1].engram_slot, Some(0));
        assert_eq!(sched[14].engram_slot, Some(1));
        assert_eq!(sched[0].engram_slot, None);
        // Layer 14's rows are in flight during layers 0..13.
        assert!(waits[1].0 - waits[0].0 >= 13);
    }

    #[test]
    fn prefix_snapshot_verification_prevents_30944_corruption() {
        let prompt: Vec<i32> = (0..12).collect();
        let mut state = SlotEngramState::new();
        state.set_from_prefix(&prompt, 8).unwrap();
        let mut snaps = HashMap::new();
        let key = record_prefix_snapshot(&mut snaps, &state, &prompt).unwrap();
        assert_eq!(key, engram_prefix_hash(&prompt[..8]));

        // Same prefix, different suffix: verified snapshot is reused.
        let mut extended = prompt[..8].to_vec();
        extended.extend_from_slice(&[50, 51, 52]);
        match resolve_engram_prefix(&snaps, &extended, 8) {
            Dsv41PrefixResolution::Snapshot(st) => {
                assert_eq!(st.next_pos, 8);
                assert_eq!(st.last, [5, 6, 7]);
            }
            other => panic!("expected verified snapshot, got {other:?}"),
        }

        // Mutated token inside the reused prefix: the prefix hash changes so
        // the stale snapshot is never consulted, and a direct restore of the
        // old snapshot against the mutated prompt is refused.
        let mut mutated = extended.clone();
        mutated[6] = 999;
        match resolve_engram_prefix(&snaps, &mutated, 8) {
            Dsv41PrefixResolution::Derived(st) => {
                assert_eq!(st.next_pos, 8);
                assert_eq!(st.last, [5, 999, 7]);
            }
            other => panic!("expected fresh derivation, got {other:?}"),
        }
        assert!(snaps.get(&key).unwrap().restore(&mutated).is_err());

        // No snapshot: exact derivation from the authoritative prompt.
        match resolve_engram_prefix(&HashMap::new(), &prompt, 5) {
            Dsv41PrefixResolution::Derived(st) => {
                assert_eq!(st.next_pos, 5);
                assert_eq!(st.last, [2, 3, 4]);
            }
            other => panic!("expected derived state, got {other:?}"),
        }
        assert_eq!(
            resolve_engram_prefix(&snaps, &prompt, 13),
            Dsv41PrefixResolution::ColdRestart
        );
        assert_eq!(
            resolve_engram_prefix(&snaps, &prompt, 0),
            Dsv41PrefixResolution::Derived(SlotEngramState::new())
        );
    }

    #[test]
    fn prefix_safe_rollback_recomputes_exact_history() {
        let prompt: Vec<i32> = vec![1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 1, 3];
        let mut st = SlotEngramState::new();
        st.set_from_prefix(&prompt, 9).unwrap();
        let mut snaps = HashMap::new();
        record_prefix_snapshot(&mut snaps, &st, &prompt).unwrap();

        // Simulate speculative forward of 3 tokens then accepting only 1.
        let block = &prompt[9..12];
        st.rows_for_block(
            &super::super::engram::EngramHashParams {
                n_gram: 4,
                n_head: 1,
                pad_token_id: 0,
                token_map: (0..16).collect(),
                mult: vec![3, 5, 7, 11],
                primes: vec![101, 103, 107],
                offsets: vec![0, 1000, 2000],
                rows_per_layer: vec![5000],
                row_bytes: 144,
            },
            0,
            block,
        )
        .unwrap();
        st.commit(&block[..1]).unwrap();
        assert_eq!(st.next_pos, 10);

        // Rollback to 9: state must equal a fresh derivation from the prompt.
        st.rollback(9, &prompt).unwrap();
        let mut fresh = SlotEngramState::new();
        fresh.set_from_prefix(&prompt, 9).unwrap();
        assert_eq!(st, fresh);
        // Snapshot at 9 still verifies against the prompt.
        assert!(matches!(
            resolve_engram_prefix(&snaps, &prompt, 9),
            Dsv41PrefixResolution::Snapshot(_)
        ));
        // Rollback beyond next_pos is refused.
        assert!(st.rollback(20, &prompt).is_err());
        // Snapshots above the rollback point are dropped.
        snaps.retain(|_, s| s.prefix_len <= 9);
        assert!(snaps.values().all(|s| s.prefix_len <= 9));
    }

    #[test]
    fn stop_token_detection_and_profile_cadence() {
        let cfg = Dsv41ExecutorConfig {
            eos_token_ids: vec![2],
            stop_token_ids: vec![7],
            profile_flush_interval_steps: 4,
            ..Default::default()
        };
        assert_eq!(stop_reason_for(2, &cfg), Some(Dsv41StopReason::Eos));
        assert_eq!(stop_reason_for(7, &cfg), Some(Dsv41StopReason::StopToken));
        assert_eq!(stop_reason_for(3, &cfg), None);
        assert!(!profile_flush_due(4, 4, false));
        assert!(profile_flush_due(4, 4, true));
        assert!(!profile_flush_due(5, 4, true));
        assert!(!profile_flush_due(4, 0, true));
    }

    #[test]
    fn live_prefix_checks_history_ring_and_last_token() {
        let ids: Vec<i32> = (1..=137).collect();
        let mut state = SlotEngramState::new();
        state.set_from_prefix(&ids, ids.len()).unwrap();
        let snapshot = SlotEngramSnapshot::capture(&state, &ids).unwrap();
        let mut live = LivePrefix {
            ids,
            snapshot,
            ring_floor: 1,
        };
        let mut prompt = live.ids.clone();
        assert_eq!(live.verified(&prompt).unwrap().next_pos, 136);
        prompt.push(138);
        assert_eq!(live.verified(&prompt).unwrap(), state);
        prompt[131] = -1;
        let replay = live.verified(&prompt).unwrap();
        assert_eq!(replay.next_pos, 130);
        assert_eq!(replay.last, [128, 129, 130]);
        prompt[129] = -1;
        assert!(live.verified(&prompt).is_none());
        live.snapshot.state.last[0] ^= 1;
        assert!(live.verified(&live.ids).is_none());
    }

    #[test]
    fn cross_slot_prefix_reuse_enabled_by_default_with_opt_out() {
        let cfg = Dsv41ExecutorConfig::default();
        assert!(cfg.allow_cross_slot_prefix_reuse);

        // Opt-out: even a full prefix hit cold-prefills from position 0
        // and forces fresh compressor state.
        assert_eq!(admit_prefix_start_pos(1024, 512, 512, false), (0, true));
        assert_eq!(admit_prefix_start_pos(1024, 1024, 512, false), (0, true));
        assert_eq!(admit_prefix_start_pos(1024, 0, 512, false), (0, true));

        // Opt-in mode keeps the legacy snapshot/reuse verification path.
        assert_eq!(admit_prefix_start_pos(1024, 512, 512, true), (512, false));
        assert_eq!(admit_prefix_start_pos(1024, 1024, 512, true), (512, false));
        assert_eq!(admit_prefix_start_pos(1024, 0, 512, true), (0, false));
    }

    #[test]
    fn batch_bounds_validation_rejects_bad_slots_and_positions() {
        let ok = vec![
            Dsv41BatchRow {
                slot_id: 0,
                token: 1,
                position: 0,
            },
            Dsv41BatchRow {
                slot_id: 3,
                token: 2,
                position: 7,
            },
        ];
        assert!(validate_step_batch_bounds(&ok, 4, 128).is_ok());

        let bad_slot = vec![Dsv41BatchRow {
            slot_id: 4,
            token: 1,
            position: 0,
        }];
        let err = validate_step_batch_bounds(&bad_slot, 4, 128).unwrap_err();
        assert!(err.contains("slot_id 4 out of range"));

        let neg_pos = vec![Dsv41BatchRow {
            slot_id: 1,
            token: 1,
            position: -1,
        }];
        assert!(validate_step_batch_bounds(&neg_pos, 4, 128)
            .unwrap_err()
            .contains("negative position"));

        let past_ctx = vec![Dsv41BatchRow {
            slot_id: 1,
            token: 1,
            position: 128,
        }];
        assert!(validate_step_batch_bounds(&past_ctx, 4, 128)
            .unwrap_err()
            .contains(">= max_ctx"));
    }

    fn skip_max_layer_for_plan(plan: &Dsv41StepBatch) -> usize {
        let slot_ids: Vec<i32> = plan.rows.iter().map(|r| r.slot_id as i32).collect();
        let positions: Vec<i32> = plan.rows.iter().map(|r| r.position).collect();
        let tokens: Vec<i32> = plan.rows.iter().map(|r| r.token).collect();
        let batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            engram_steps: &plan.engram_steps,
            engram_keep: None,
            sample_rows: None,
        };
        let policy = prompt_skip_policy_for_segments(&plan.segments);
        super::super::forward::max_layer_for_batch(40, &batch, &policy)
    }

    fn single_prefill_plan(prompt_len: usize, chunk_pos: Option<usize>) -> Dsv41StepBatch {
        let mut pool = small_pool(1, 64);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..1).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(64, 1, 64);
        let tokens: Vec<i32> = (0..prompt_len as i32).collect();
        let sid = pool.admit(&tokens, Priority::Interactive).unwrap();
        let start = chunk_pos.unwrap_or(0);
        let mut state = SlotEngramState::new();
        state.set_from_prefix(&tokens, start).unwrap();
        runtimes[sid].prompt_len = prompt_len;
        runtimes[sid].chunk_pos = start;
        runtimes[sid].engram_state = state;
        plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap()
    }

    #[test]
    fn prompt_skip_fires_only_on_long_pure_prefill_chunks_before_prompt_end() {
        if super::super::forward::prompt_skip_disabled_by_env() {
            return;
        }
        // Rightmost forwarded token of the 64-row chunk is at position 63.
        // prompt_len 2732 -> 2732 - 1 - 63 = 2668 tokens remain (tail, all 40).
        let tail = single_prefill_plan(2732, None);
        assert_eq!(tail.rows.len(), 64);
        assert_eq!(skip_max_layer_for_plan(&tail), 40);

        // One token further from the end (2669 > 2668): layers 21..39 skip.
        let far = single_prefill_plan(2733, None);
        assert_eq!(far.rows.len(), 64);
        assert_eq!(skip_max_layer_for_plan(&far), 21);
        assert_eq!(far.segments[0].prompt_len, 2733);
        let policy = prompt_skip_policy_for_segments(&far.segments);
        assert_eq!(policy.prompt_ends, vec![2733]);
        assert!(policy.enabled);

        // Longer prompt, later chunk still > 2668 tokens from prompt end skips.
        let later_far = single_prefill_plan(4000, Some(1000));
        assert_eq!(skip_max_layer_for_plan(&later_far), 21);
        // Later chunk inside the 2668-token tail runs all 40 layers.
        let later_tail = single_prefill_plan(4000, Some(1335));
        assert_eq!(later_tail.rows.len(), 64);
        assert_eq!(skip_max_layer_for_plan(&later_tail), 40);
    }

    #[test]
    fn prompt_skip_disabled_on_prompt_tail_and_mixed_decode_step() {
        if super::super::forward::prompt_skip_disabled_by_env() {
            return;
        }
        // Prompt tail within 2668 tokens of the end always runs all 40 layers.
        let tail = single_prefill_plan(3000, Some(2950));
        assert_eq!(skip_max_layer_for_plan(&tail), 40);

        // Mixed decode + far-from-end prefill: decode row disables skip.
        let mut pool = small_pool(2, 64);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..2).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(64, 2, 64);

        let a_tokens: Vec<i32> = (0..2800).collect();
        let a_sid = pool.admit(&a_tokens, Priority::Interactive).unwrap();
        runtimes[a_sid].prompt_len = a_tokens.len();
        runtimes[a_sid].chunk_pos = 0;

        let b_prompt = vec![1, 2, 3, 4];
        let b_sid = pool.admit(&b_prompt, Priority::Interactive).unwrap();
        pool.finish_prefill(b_sid).unwrap();
        pool.push_token(b_sid, 99).unwrap();
        runtimes[b_sid].prompt_len = b_prompt.len();
        runtimes[b_sid].chunk_pos = b_prompt.len();
        let mut bstate = SlotEngramState::new();
        bstate.set_from_prefix(&b_prompt, b_prompt.len()).unwrap();
        runtimes[b_sid].engram_state = bstate;

        let mixed = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        assert!(mixed.segments.iter().any(|s| !s.is_prefill));
        let policy = prompt_skip_policy_for_segments(&mixed.segments);
        assert_eq!(policy.prompt_ends.len(), mixed.engram_steps.len());
        assert_eq!(skip_max_layer_for_plan(&mixed), 40);

        // Pure-prefill version of slot A alone would skip.
        let pure = single_prefill_plan(2800, None);
        assert_eq!(skip_max_layer_for_plan(&pure), 21);
    }

    #[test]
    fn sample_rows_empty_for_intermediate_prefill_chunk() {
        // 64-row chunk at position 0 of a 4000-token prompt does not reach the
        // prompt end: no segment produces a token, so step 4 is skipped.
        let plan = single_prefill_plan(4000, None);
        assert_eq!(plan.rows.len(), 64);
        assert!(plan.segments[0].is_prefill);
        assert_eq!(plan.segments[0].next_pos, 64);
        assert!(plan.segments[0].next_pos < plan.segments[0].prompt_len);
        let (sample_rows, per_seg) = compute_sample_rows(&plan);
        assert!(sample_rows.is_empty());
        assert_eq!(per_seg, vec![None]);
    }

    #[test]
    fn sample_rows_single_last_row_for_final_prefill_chunk() {
        // 24-row final prefill chunk: only row 23 needs logits.
        let plan = single_prefill_plan(24, None);
        assert_eq!(plan.rows.len(), 24);
        assert_eq!(plan.segments[0].next_pos, 24);
        assert_eq!(plan.segments[0].prompt_len, 24);
        let (sample_rows, per_seg) = compute_sample_rows(&plan);
        assert_eq!(sample_rows, vec![23]);
        assert_eq!(per_seg, vec![Some(0)]);
    }

    #[test]
    fn sample_rows_identity_for_pure_decode_batch_of_eight() {
        let mut pool = small_pool(8, 4);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..8).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(8, 8, 1);
        for i in 0..8usize {
            let prompt: Vec<i32> = (0..4).map(|j| (i as i32) * 10 + j).collect();
            let sid = pool.admit(&prompt, Priority::Interactive).unwrap();
            pool.finish_prefill(sid).unwrap();
            pool.push_token(sid, 99).unwrap();
            runtimes[sid].prompt_len = prompt.len();
            runtimes[sid].chunk_pos = prompt.len();
            let mut st = SlotEngramState::new();
            st.set_from_prefix(&prompt, prompt.len()).unwrap();
            runtimes[sid].engram_state = st;
        }
        let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        assert_eq!(plan.rows.len(), 8);
        assert_eq!(plan.segments.len(), 8);
        assert!(plan
            .segments
            .iter()
            .all(|s| !s.is_prefill && s.row_count == 1));
        let (sample_rows, per_seg) = compute_sample_rows(&plan);
        assert_eq!(sample_rows, (0..8).collect::<Vec<usize>>());
        assert_eq!(per_seg, (0..8).map(Some).collect::<Vec<_>>());
    }

    #[test]
    fn sample_rows_compacts_mixed_intermediate_and_final_prefill() {
        // Two prefill sessions: slot 0 finishes its 24-token prompt this step
        // (sampled), slot 1 is an intermediate chunk of a longer prompt (not
        // sampled). Decode ordering is first, then prefill in scheduling order.
        let mut pool = small_pool(2, 64);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..2).map(Dsv41SlotRuntime::new).collect();
        // 24 rows per segment fits both sessions in the 64-row batch budget.
        let cfg = small_cfg(64, 2, 24);
        let p0: Vec<i32> = (0..24).collect();
        let p1: Vec<i32> = (0..4000).collect();
        let s0 = pool.admit(&p0, Priority::Interactive).unwrap();
        let s1 = pool.admit(&p1, Priority::Interactive).unwrap();
        for (sid, len) in [(s0, p0.len()), (s1, p1.len())] {
            runtimes[sid].prompt_len = len;
            runtimes[sid].chunk_pos = 0;
        }
        let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        let seg_final = plan.segments.iter().find(|s| s.slot_id == s0).unwrap();
        let seg_inter = plan.segments.iter().find(|s| s.slot_id == s1).unwrap();
        assert_eq!(seg_final.row_count, 24);
        assert_eq!(seg_final.next_pos, 24);
        assert_eq!(seg_inter.row_count, 24);
        assert!(seg_inter.next_pos < seg_inter.prompt_len);
        let (sample_rows, per_seg) = compute_sample_rows(&plan);
        // Only the final prefill segment's last row is sampled.
        assert_eq!(
            sample_rows,
            vec![seg_final.row_start + seg_final.row_count - 1]
        );
        let idx_final = plan.segments.iter().position(|s| s.slot_id == s0).unwrap();
        let idx_inter = plan.segments.iter().position(|s| s.slot_id == s1).unwrap();
        assert_eq!(per_seg[idx_final], Some(0));
        assert_eq!(per_seg[idx_inter], None);
    }

    #[test]
    fn prefill_chunk_128_and_256_planning_validation_and_scratch_sizing() {
        use super::super::scratch::parse_prefill_chunk;
        assert_eq!(parse_prefill_chunk("128"), Some(128));
        assert_eq!(parse_prefill_chunk(" 256 "), Some(256));
        assert_eq!(parse_prefill_chunk("64"), Some(64));
        assert_eq!(parse_prefill_chunk("0"), None);
        assert_eq!(parse_prefill_chunk("257"), None);
        assert_eq!(parse_prefill_chunk("bogus"), None);

        for &chunk in &[128usize, 256] {
            let mut pool = small_pool(64, 512);
            let mut runtimes: Vec<Dsv41SlotRuntime> = (0..64).map(Dsv41SlotRuntime::new).collect();
            let cfg = small_cfg(chunk, 64, chunk);
            cfg.validate().unwrap();
            assert_eq!(cfg.scratch_rows(64), chunk);
            let prompt: Vec<i32> = (0..(chunk * 2) as i32).collect();
            let sid = pool.admit(&prompt, Priority::Interactive).unwrap();
            runtimes[sid].prompt_len = prompt.len();
            runtimes[sid].chunk_pos = 0;
            let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
            assert_eq!(plan.rows.len(), chunk);
            assert_eq!(plan.segments.len(), 1);
            assert_eq!(plan.segments[0].row_count, chunk);
            assert_eq!(plan.segments[0].next_pos, chunk);
            assert!(plan.segments[0].is_prefill);
            // Intermediate chunk of a 2x-chunk prompt produces no sample rows.
            let (sample_rows, _) = compute_sample_rows(&plan);
            assert!(sample_rows.is_empty());
        }

        // Scratch rows track prefill_chunk.max(max_slots).
        let cfg = small_cfg(128, 64, 128);
        assert_eq!(cfg.scratch_rows(64), 128);
        assert_eq!(cfg.scratch_rows(16), 128);
        let cfg = small_cfg(64, 64, 64);
        assert_eq!(cfg.scratch_rows(64), 64);

        // Bounds: 256 is the ceiling, 0 and >max_rows are rejected, 64
        // sessions is legal and 65 is rejected.
        assert!(small_cfg(256, 64, 256).validate().is_ok());
        assert!(small_cfg(257, 64, 256).validate().is_err());
        let mut bad = small_cfg(256, 64, 256);
        bad.prefill_chunk_rows = 0;
        assert!(bad.validate().is_err());
        bad.prefill_chunk_rows = 257;
        assert!(bad.validate().is_err());
        let mut bad_sessions = small_cfg(128, 64, 128);
        bad_sessions.max_batch_sessions = 65;
        assert!(bad_sessions.validate().is_err());
        bad_sessions.max_batch_sessions = 64;
        assert!(bad_sessions.validate().is_ok());
    }

    #[test]
    fn plan_64_concurrent_decode_sessions_with_chunk_128() {
        let mut pool = small_pool(64, 4);
        let mut runtimes: Vec<Dsv41SlotRuntime> = (0..64).map(Dsv41SlotRuntime::new).collect();
        let cfg = small_cfg(128, 64, 128);
        for i in 0..64usize {
            let prompt: Vec<i32> = (0..4).map(|j| (i as i32) * 10 + j).collect();
            let sid = pool.admit(&prompt, Priority::Interactive).unwrap();
            pool.finish_prefill(sid).unwrap();
            pool.push_token(sid, 99).unwrap();
            runtimes[sid].prompt_len = prompt.len();
            runtimes[sid].chunk_pos = prompt.len();
            let mut st = SlotEngramState::new();
            st.set_from_prefix(&prompt, prompt.len()).unwrap();
            runtimes[sid].engram_state = st;
        }
        let plan = plan_step_batch(&mut pool, &mut runtimes, &cfg).unwrap();
        assert_eq!(plan.rows.len(), 64);
        assert_eq!(plan.segments.len(), 64);
        plan.validate(cfg.max_rows, cfg.max_batch_sessions).unwrap();
        assert!(plan
            .segments
            .iter()
            .all(|s| !s.is_prefill && s.row_count == 1));
        let (sample_rows, per_seg) = compute_sample_rows(&plan);
        assert_eq!(sample_rows, (0..64).collect::<Vec<usize>>());
        assert_eq!(per_seg, (0..64).map(Some).collect::<Vec<_>>());
        // 64 sample rows dispatch as two <=32-row slices.
        assert_eq!(sample_row_chunks(64), vec![(0, 32), (32, 64)]);
    }

    #[test]
    fn dspark_prefill_chunks_connect_contiguous_window() {
        // Two prefill chunks of 96 and 64 rows (positions 0..96, 96..160).
        let c1 = Dsv41SlotSegment {
            slot_id: 0,
            row_start: 0,
            row_count: 96,
            is_prefill: true,
            pos0: 0,
            next_pos: 96,
            prompt_len: 160,
        };
        let c2 = Dsv41SlotSegment {
            slot_id: 0,
            row_start: 0,
            row_count: 64,
            is_prefill: true,
            pos0: 96,
            next_pos: 160,
            prompt_len: 160,
        };
        // Base: only the final chunk injects; earlier chunk features are lost.
        assert_eq!(dspark_prefill_inject_range(&c1, false), None);
        let base2 = dspark_prefill_inject_range(&c2, false).unwrap();
        assert_eq!((base2.pos0, base2.rows), (96, 64));
        // V2: every prefill chunk injects its trailing <=128 rows.
        let a = dspark_prefill_inject_range(&c1, true).unwrap();
        let b = dspark_prefill_inject_range(&c2, true).unwrap();
        assert_eq!((a.pos0, a.rows), (0, 96));
        assert_eq!((b.pos0, b.rows), (96, 64));
        assert_eq!(a.pos0 + a.rows as i64, b.pos0); // no gap across boundary
                                                    // Anchor at pos 160 sees the full 128-token window 32..160.
        let end = b.pos0 + b.rows as i64;
        assert_eq!(end, 160);
        let window_start = end - 128;
        assert_eq!((window_start, end), (32, 160));
        assert!(a.pos0 <= window_start && a.pos0 + a.rows as i64 >= window_start);
        // A >128-row chunk trims its leading rows.
        let big = Dsv41SlotSegment {
            slot_id: 0,
            row_start: 10,
            row_count: 200,
            is_prefill: true,
            pos0: 32,
            next_pos: 232,
            prompt_len: 232,
        };
        let inj = dspark_prefill_inject_range(&big, true).unwrap();
        assert_eq!(
            (inj.pos0, inj.row_offset, inj.rows),
            (32 + 72, 10 + 72, 128)
        );
    }

    #[test]
    fn dspark_window_reset_mark_transitions() {
        assert!(dspark_should_mark_reset(true, true, true, 0));
        // Drafting active, prefill, base mode, or unloaded never mark.
        assert!(!dspark_should_mark_reset(true, true, true, 1));
        assert!(!dspark_should_mark_reset(true, true, false, 0));
        assert!(!dspark_should_mark_reset(false, true, true, 0));
        assert!(!dspark_should_mark_reset(true, false, true, 0));
    }

    #[test]
    fn sample_row_chunks_never_exceed_32_rows() {
        assert!(sample_row_chunks(0).is_empty());
        assert_eq!(sample_row_chunks(1), vec![(0, 1)]);
        assert_eq!(sample_row_chunks(32), vec![(0, 32)]);
        assert_eq!(sample_row_chunks(33), vec![(0, 32), (32, 33)]);
        assert_eq!(sample_row_chunks(64), vec![(0, 32), (32, 64)]);
        assert_eq!(
            sample_row_chunks(256),
            (0..8).map(|i| (i * 32, (i + 1) * 32)).collect::<Vec<_>>()
        );
        for n in 0..=DSV41_MAX_ROWS {
            let chunks = sample_row_chunks(n);
            assert_eq!(chunks.len(), (n + 31) / 32);
            let mut cursor = 0usize;
            for (start, end) in chunks {
                assert_eq!(start, cursor);
                assert!(end > start && end - start <= DSV41_SAMPLE_CHUNK_ROWS);
                cursor = end;
            }
            assert_eq!(cursor, n);
        }
    }
}
