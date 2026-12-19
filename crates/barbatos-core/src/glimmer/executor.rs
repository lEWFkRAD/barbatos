//! Continuous-batching executor for Muse Glimmer 1.5 30B on Barbatos.
//!
//! Owns the weights, hybrid KV pool, scratch, CUDA graph cache and a
//! [`GlimmerSlotPool`] of up to 64+ concurrent sessions. Each
//! [`GlimmerExecutor::step`] plans one flat batch that mixes
//!
//! * **decode** rows (one token per slot currently generating), and
//! * **prefill** chunks (up to `prefill_chunk` tokens of a slot's prompt,
//!   chunked so a 100k-token prompt never stalls the decode batch),
//!
//! within the flat row budget (`max_rows`), runs the forward pass (captured
//! CUDA Graph for pure decode, eager for anything mixed/chunked), downloads
//! only `n_sample` token ids, and commits the state transitions.
//!
//! ## Stop semantics: `<|eot|>` ends a turn, `<|eom|>` does not
//!
//! Muse Glimmer's chat template uses two end markers:
//!
//! * `<|eot|>` (`eos_token_id = 200001`) terminates the assistant turn,
//! * `<|eom|>` (`eom_token_id = 200008`) ends a *sub-message* inside an
//!   assistant turn (e.g. the `<think>` block before the visible answer).
//!
//! So [`stop_reason_for`] stops ONLY on `eos` (plus any caller-supplied extra
//! stop tokens) and on `max_new_tokens` / context limit — never on `eom`. The
//! `eom` token is kept in the generated stream so the server can render the
//! message boundary.
//!
//! ## Deterministic seeded sampling
//!
//! `temperature == 0` rows run the GPU `barbatos_glimmer_argmax_f32` tail.
//! Any row with `temperature > 0` switches the whole tail to per-row
//! `barbatos_sample_topkp_f32` with `top_k = 1` for greedy rows, so an
//! all-greedy batch is bit-deterministic and a mixed batch is still exactly
//! greedy on its greedy rows. Each row carries its own 64-bit `seed`, so the
//! same prompt/params/seed always produces the same tokens.

#![allow(dead_code)]

use anyhow::{anyhow, bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream};
use barbatos_loader::BasaltContainer;

use super::forward::{
    forward_batch, forward_batch_with_graph_cache, ForwardBatch, GlimmerSampleMode,
};
use super::graphs::{cuda_graphs_enabled_by_env, GlimmerGraphCache};
use super::kv_pool::{GlimmerKvFormat, GlimmerKvLayout, GlimmerKvPoolConfig, GlimmerKvPoolGpu};
use super::scratch::{
    prefill_chunk_from_env, read_pinned_i32, GlimmerSampleParamsGpu, GlimmerScratch,
    GLIMMER_MAX_ROWS, GLIMMER_MAX_SLOTS, GLIMMER_MAX_SLOTS_LIMIT,
};
use super::weights::{GlimmerGeometry, GlimmerWeights, GlimmerWeightsConfig};

/// Length in bytes of one `barbatos_sample_topkp_f32` per-row params block.
const SAMPLE_PARAM_BYTES: usize = std::mem::size_of::<GlimmerSampleParamsGpu>();
/// Default per-session generation cap.
pub const GLIMMER_DEFAULT_MAX_NEW_TOKENS: usize = 1024;
/// Minimum shared prefix (tokens) worth copying KV for.
pub const GLIMMER_MIN_PREFIX_REUSE: usize = 16;

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

/// Per-row sampling parameters (OpenAI-style).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlimmerSamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    /// 64-bit per-row seed: identical params + seed => identical tokens.
    pub seed: u64,
}

impl GlimmerSamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        !(self.temperature > 0.0 && self.temperature.is_finite())
    }

    /// Build the 32-byte device params block. Greedy rows become `top_k = 1`
    /// with `inv_temp = 1.0`, which is exactly argmax for the sampling kernel.
    pub fn to_gpu(&self, per_row: bool) -> GlimmerSampleParamsGpu {
        let greedy = self.is_greedy();
        let inv_temp = if greedy {
            1.0
        } else {
            1.0 / self.temperature
        };
        GlimmerSampleParamsGpu {
            inv_temp,
            min_p: if greedy {
                0.0
            } else {
                self.min_p.clamp(0.0, 1.0)
            },
            top_p: if greedy {
                1.0
            } else {
                self.top_p.clamp(0.0, 1.0)
            },
            top_k: if greedy { 1 } else { self.top_k.max(0) },
            seed: self.seed,
            per_row: if per_row { 1 } else { 0 },
            pad: 0,
        }
    }

    /// Derive a deterministic per-step seed (`splitmix64` mix of the base seed
    /// and step index) for callers that want varied-but-reproducible sampling.
    pub fn seed_for_step(seed: u64, step: u64) -> u64 {
        let mut z = seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl Default for GlimmerSamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

// ---------------------------------------------------------------------------
// Stop handling
// ---------------------------------------------------------------------------

/// Why a slot stopped generating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlimmerStopReason {
    /// `<|eot|>` (`eos_token_id`, 200001) - ends the assistant turn.
    Eos,
    /// A caller-supplied extra stop token.
    StopToken,
    /// `max_new_tokens` reached.
    MaxTokens,
    /// The slot ran out of context (`pos == max_ctx`).
    ContextLimit,
    /// Released by the caller.
    Cancelled,
}

/// Stop-token policy resolved from the geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlimmerStopConfig {
    /// `<|eot|>` (200001): ENDS the turn.
    pub eos: i32,
    /// `<|eom|>` (200008): ends a sub-message; does NOT stop generation.
    pub eom: i32,
    /// Additional per-request stop tokens.
    pub extra_stops: Vec<i32>,
}

impl GlimmerStopConfig {
    pub fn from_geometry(geom: &GlimmerGeometry) -> Self {
        let mut extra_stops = Vec::new();
        // Real Meta tokenizer.json assigns 200008 = <|eot|> (turn end) and 200007 = <|eom|>
        // (sub-message end). Stop on both <|eos|> (200001) and <|eot|> (200008), never <|eom|>.
        const GLIMMER_EOT_TOKEN_ID: i32 = 200_008;
        if geom.eos_token_id != GLIMMER_EOT_TOKEN_ID && geom.eom_token_id != GLIMMER_EOT_TOKEN_ID {
            extra_stops.push(GLIMMER_EOT_TOKEN_ID);
        }
        Self {
            eos: geom.eos_token_id,
            eom: geom.eom_token_id,
            extra_stops,
        }
    }

    /// True when `token` ends the assistant turn (`<|eot|>` or an extra stop).
    #[inline]
    pub fn ends_turn(&self, token: i32) -> bool {
        token == self.eos || self.extra_stops.contains(&token)
    }

    /// True when `token` merely ends a sub-message (`<|eom|>`).
    #[inline]
    pub fn ends_submessage(&self, token: i32) -> bool {
        token == self.eom
    }
}

/// Decide whether generating `token` (the `generated_len`-th token) ends the
/// slot. **`eom` never stops.** `generated_len` is the count AFTER pushing
/// `token`.
pub fn stop_reason_for(
    token: i32,
    cfg: &GlimmerStopConfig,
    generated_len: usize,
    max_new_tokens: usize,
) -> Option<GlimmerStopReason> {
    if token == cfg.eos {
        return Some(GlimmerStopReason::Eos);
    }
    if cfg.extra_stops.contains(&token) {
        return Some(GlimmerStopReason::StopToken);
    }
    if generated_len >= max_new_tokens {
        return Some(GlimmerStopReason::MaxTokens);
    }
    None
}

// ---------------------------------------------------------------------------
// Prefix cache helpers
// ---------------------------------------------------------------------------

/// FNV-1a 64 hash over the token ids (used as a cheap slot prefix key).
pub fn prefix_hash(tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Longest common prefix length of two token slices.
pub fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// A slot whose KV cache can seed a new session's prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerPrefixMatch {
    pub slot: usize,
    pub matched_len: usize,
}

// ---------------------------------------------------------------------------
// Slot state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlimmerSlotState {
    /// No session; KV may hold a previous session's rows.
    Free,
    /// Prompt tokens still being fed in chunks.
    Prefill,
    /// Generating one token per step.
    Decode,
    /// Stopped; `generated` holds the output, KV is still valid for prefix reuse.
    Finished,
}

/// Per-slot conversational state.
#[derive(Clone, Debug)]
pub struct GlimmerSlotRuntime {
    pub slot_id: usize,
    pub state: GlimmerSlotState,
    /// Full prompt token ids.
    pub prompt: Vec<i32>,
    /// Index of the next prompt token to feed (`== pos` during prefill).
    pub prompt_cursor: usize,
    /// Tokens produced by the model so far (including stop / eom tokens).
    pub generated: Vec<i32>,
    /// Token to feed for the next decode step.
    pub next_token: i32,
    /// Absolute position of the next token to feed.
    pub pos: i32,
    pub max_new_tokens: usize,
    pub sampling: GlimmerSamplingParams,
    pub stop_reason: Option<GlimmerStopReason>,
    /// `prefix_hash(&prompt)`.
    pub prefix_hash: u64,
}

impl GlimmerSlotRuntime {
    pub fn new(slot_id: usize) -> Self {
        Self {
            slot_id,
            state: GlimmerSlotState::Free,
            prompt: Vec::new(),
            prompt_cursor: 0,
            generated: Vec::new(),
            next_token: 0,
            pos: 0,
            max_new_tokens: 0,
            sampling: GlimmerSamplingParams::greedy(),
            stop_reason: None,
            prefix_hash: 0,
        }
    }

    pub fn reset(&mut self) {
        self.state = GlimmerSlotState::Free;
        self.prompt.clear();
        self.prompt_cursor = 0;
        self.generated.clear();
        self.next_token = 0;
        self.pos = 0;
        self.max_new_tokens = 0;
        self.sampling = GlimmerSamplingParams::greedy();
        self.stop_reason = None;
        self.prefix_hash = 0;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        matches!(
            self.state,
            GlimmerSlotState::Prefill | GlimmerSlotState::Decode
        )
    }

    #[inline]
    pub fn needs_prefill(&self) -> bool {
        self.state == GlimmerSlotState::Prefill
    }

    /// Total logical sequence length (prompt + generated) currently in KV.
    pub fn kv_len(&self) -> usize {
        (self.pos.max(0) as usize).max(self.prompt_cursor)
    }

    /// Tokens this slot can offer for prefix reuse: the `kv_len()` positions
    /// currently valid in its KV cache (`prompt` then `generated`).
    pub fn kv_tokens(&self) -> Vec<i32> {
        let len = self.kv_len();
        let mut v = Vec::with_capacity(len.min(self.prompt.len() + self.generated.len()));
        v.extend_from_slice(&self.prompt[..self.prompt.len().min(len)]);
        if len > self.prompt.len() {
            let take = (len - self.prompt.len()).min(self.generated.len());
            v.extend_from_slice(&self.generated[..take]);
        }
        v
    }
}

// ---------------------------------------------------------------------------
// Step planning
// ---------------------------------------------------------------------------

/// One row of a planned forward step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerBatchRow {
    pub slot: usize,
    pub token: i32,
    pub pos: i32,
    /// True when this row's logits are needed (feeds the sampling tail).
    pub sample: bool,
}

/// A flat batch of rows for one forward step, grouped contiguously per slot.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlimmerStepBatch {
    pub rows: Vec<GlimmerBatchRow>,
}

impl GlimmerStepBatch {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Number of rows that need logits (`<= max_slots` by construction).
    pub fn n_sample(&self) -> usize {
        self.rows.iter().filter(|r| r.sample).count()
    }

    /// Strictly-increasing flat row indices that need logits.
    pub fn sample_rows(&self) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.sample)
            .map(|(i, _)| i)
            .collect()
    }

    pub fn slot_ids(&self) -> Vec<i32> {
        self.rows.iter().map(|r| r.slot as i32).collect()
    }

    pub fn positions(&self) -> Vec<i32> {
        self.rows.iter().map(|r| r.pos).collect()
    }

    pub fn tokens(&self) -> Vec<i32> {
        self.rows.iter().map(|r| r.token).collect()
    }

    /// Validate the batch against the flat-batch and context bounds.
    pub fn validate(&self, max_rows: usize, max_ctx: usize) -> Result<()> {
        if self.rows.len() > max_rows {
            bail!(
                "GlimmerStepBatch: {} rows exceed max_rows {max_rows}",
                self.rows.len()
            );
        }
        for (i, r) in self.rows.iter().enumerate() {
            if r.pos < 0 || r.pos as usize >= max_ctx {
                bail!(
                    "GlimmerStepBatch: row {i} pos {} out of 0..{max_ctx}",
                    r.pos
                );
            }
        }
        // Rows of one slot must be contiguous and positions strictly +1.
        let mut i = 0usize;
        while i < self.rows.len() {
            let slot = self.rows[i].slot;
            let mut j = i + 1;
            while j < self.rows.len() && self.rows[j].slot == slot {
                if self.rows[j].pos != self.rows[j - 1].pos + 1 {
                    bail!(
                        "GlimmerStepBatch: slot {slot} rows {j} pos {} != prev + 1",
                        self.rows[j].pos
                    );
                }
                j += 1;
            }
            // A slot may appear in only one contiguous segment.
            if self.rows[j..].iter().any(|r| r.slot == slot) {
                bail!("GlimmerStepBatch: slot {slot} appears in non-contiguous segments");
            }
            // Only the last row of a segment may be sampled.
            for (k, r) in self.rows[i..j].iter().enumerate() {
                if r.sample && i + k != j - 1 {
                    bail!(
                        "GlimmerStepBatch: slot {slot} sample row {} is not its last row",
                        i + k
                    );
                }
            }
            i = j;
        }
        Ok(())
    }
}

/// Plan one step: decode rows first (1 token each), then prefill chunks in
/// slot order, all within `max_rows` and `max_ctx`.
///
/// Pure: does not mutate any slot. The caller commits with [`commit_step`].
pub fn plan_step_batch(
    slots: &[GlimmerSlotRuntime],
    max_rows: usize,
    prefill_chunk: usize,
    max_ctx: usize,
) -> GlimmerStepBatch {
    let mut rows: Vec<GlimmerBatchRow> = Vec::new();
    if max_rows == 0 || max_ctx == 0 {
        return GlimmerStepBatch { rows };
    }

    // Phase A: one decode row per Decode slot.
    for s in slots {
        if s.state != GlimmerSlotState::Decode {
            continue;
        }
        if rows.len() >= max_rows {
            break;
        }
        let pos = s.pos;
        if pos < 0 || pos as usize >= max_ctx {
            continue;
        }
        rows.push(GlimmerBatchRow {
            slot: s.slot_id,
            token: s.next_token,
            pos,
            sample: true,
        });
    }

    // Phase B: chunked prefill for Prefill slots.
    let chunk_cap = prefill_chunk.max(1);
    for s in slots {
        if s.state != GlimmerSlotState::Prefill {
            continue;
        }
        if rows.len() >= max_rows {
            break;
        }
        let remaining_prompt = s.prompt.len().saturating_sub(s.prompt_cursor);
        if remaining_prompt == 0 {
            continue;
        }
        let pos = s.pos;
        if pos < 0 {
            continue;
        }
        let ctx_left = (max_ctx as i64 - pos as i64).max(0) as usize;
        if ctx_left == 0 {
            continue;
        }
        let budget = max_rows - rows.len();
        let chunk = remaining_prompt.min(chunk_cap).min(ctx_left).min(budget);
        if chunk == 0 {
            continue;
        }
        let is_final_chunk = s.prompt_cursor + chunk == s.prompt.len();
        for j in 0..chunk {
            let idx = s.prompt_cursor + j;
            let p = pos + j as i32;
            rows.push(GlimmerBatchRow {
                slot: s.slot_id,
                token: s.prompt[idx],
                pos: p,
                sample: is_final_chunk && j == chunk - 1,
            });
        }
    }
    GlimmerStepBatch { rows }
}

/// A token produced for one slot in a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlimmerSlotOutput {
    pub slot: usize,
    /// Newly sampled token id.
    pub token: i32,
    /// Absolute position the token was produced at.
    pub pos: i32,
    /// True when the slot stopped on this token.
    pub finished: bool,
    pub stop_reason: Option<GlimmerStopReason>,
}

/// Apply a planned batch's results to the slot states and return the sampled
/// outputs. `sampled` must hold exactly `batch.n_sample()` token ids in
/// `batch.sample_rows()` order.
pub fn commit_step(
    slots: &mut [GlimmerSlotRuntime],
    batch: &GlimmerStepBatch,
    sampled: &[i32],
    stop: &GlimmerStopConfig,
    max_ctx: usize,
) -> Result<Vec<GlimmerSlotOutput>> {
    let want = batch.n_sample();
    if sampled.len() != want {
        bail!(
            "commit_step: sampled len {} != batch sample rows {want}",
            sampled.len()
        );
    }
    let mut out = Vec::with_capacity(want);
    let mut si = 0usize;
    let mut i = 0usize;
    while i < batch.rows.len() {
        let slot_id = batch.rows[i].slot;
        if slot_id >= slots.len() {
            bail!("commit_step: slot {slot_id} out of range {}", slots.len());
        }
        let mut j = i + 1;
        while j < batch.rows.len() && batch.rows[j].slot == slot_id {
            j += 1;
        }
        let seg = &batch.rows[i..j];
        let seg_sample = seg.iter().position(|r| r.sample);
        let s = &mut slots[slot_id];
        match s.state {
            GlimmerSlotState::Decode => {
                if seg.len() != 1 || seg_sample != Some(0) {
                    bail!("commit_step: decode slot {slot_id} must have exactly 1 sampled row");
                }
                let tok = sampled[si];
                si += 1;
                let row = seg[0];
                s.pos = row.pos + 1;
                s.generated.push(tok);
                s.next_token = tok;
                let pos_now = s.pos;
                let gen_len = s.generated.len();
                if let Some(r) = stop_reason_for(tok, stop, gen_len, s.max_new_tokens) {
                    s.state = GlimmerSlotState::Finished;
                    s.stop_reason = Some(r);
                    out.push(GlimmerSlotOutput {
                        slot: slot_id,
                        token: tok,
                        pos: row.pos,
                        finished: true,
                        stop_reason: Some(r),
                    });
                } else if pos_now as usize >= max_ctx {
                    s.state = GlimmerSlotState::Finished;
                    s.stop_reason = Some(GlimmerStopReason::ContextLimit);
                    out.push(GlimmerSlotOutput {
                        slot: slot_id,
                        token: tok,
                        pos: row.pos,
                        finished: true,
                        stop_reason: Some(GlimmerStopReason::ContextLimit),
                    });
                } else {
                    s.state = GlimmerSlotState::Decode;
                    out.push(GlimmerSlotOutput {
                        slot: slot_id,
                        token: tok,
                        pos: row.pos,
                        finished: false,
                        stop_reason: None,
                    });
                }
            }
            GlimmerSlotState::Prefill => {
                let chunk = seg.len();
                let expect_start = s.prompt_cursor;
                if seg[0].pos != s.pos {
                    bail!(
                        "commit_step: prefill slot {slot_id} row pos {} != slot pos {}",
                        seg[0].pos,
                        s.pos
                    );
                }
                if expect_start + chunk > s.prompt.len() {
                    bail!("commit_step: prefill slot {slot_id} chunk overruns prompt");
                }
                s.prompt_cursor += chunk;
                s.pos += chunk as i32;
                let prompt_done = s.prompt_cursor == s.prompt.len();
                if let Some(k) = seg_sample {
                    let tok = sampled[si];
                    si += 1;
                    let row = seg[k];
                    s.generated.push(tok);
                    s.next_token = tok;
                    let gen_len = s.generated.len();
                    if let Some(r) = stop_reason_for(tok, stop, gen_len, s.max_new_tokens) {
                        s.state = GlimmerSlotState::Finished;
                        s.stop_reason = Some(r);
                        out.push(GlimmerSlotOutput {
                            slot: slot_id,
                            token: tok,
                            pos: row.pos,
                            finished: true,
                            stop_reason: Some(r),
                        });
                    } else if s.pos as usize >= max_ctx {
                        s.state = GlimmerSlotState::Finished;
                        s.stop_reason = Some(GlimmerStopReason::ContextLimit);
                        out.push(GlimmerSlotOutput {
                            slot: slot_id,
                            token: tok,
                            pos: row.pos,
                            finished: true,
                            stop_reason: Some(GlimmerStopReason::ContextLimit),
                        });
                    } else {
                        s.state = GlimmerSlotState::Decode;
                        out.push(GlimmerSlotOutput {
                            slot: slot_id,
                            token: tok,
                            pos: row.pos,
                            finished: false,
                            stop_reason: None,
                        });
                    }
                } else if prompt_done {
                    bail!(
                        "commit_step: prefill slot {slot_id} finished its prompt without a sample row"
                    );
                } else if s.pos as usize >= max_ctx {
                    // Clamped chunk ran out of context before the prompt ended.
                    s.state = GlimmerSlotState::Finished;
                    s.stop_reason = Some(GlimmerStopReason::ContextLimit);
                }
            }
            GlimmerSlotState::Free | GlimmerSlotState::Finished => {
                bail!(
                    "commit_step: slot {slot_id} is {:?} but was scheduled",
                    s.state
                );
            }
        }
        i = j;
    }
    if si != want {
        bail!("commit_step: consumed {si} sampled ids, expected {want}");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Slot pool
// ---------------------------------------------------------------------------

/// Stats snapshot of the slot pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GlimmerPoolStats {
    pub max_slots: usize,
    pub active: usize,
    pub prefill: usize,
    pub decode: usize,
    pub finished: usize,
    pub free: usize,
}

/// Pool of concurrent session slots.
pub struct GlimmerSlotPool {
    pub slots: Vec<GlimmerSlotRuntime>,
    pub max_slots: usize,
    pub max_ctx: usize,
}

impl GlimmerSlotPool {
    pub fn new(max_slots: usize, max_ctx: usize) -> Self {
        let slots = (0..max_slots).map(GlimmerSlotRuntime::new).collect();
        Self {
            slots,
            max_slots,
            max_ctx,
        }
    }

    /// Lowest free slot id, preferring reuse of a `Finished` slot's KV.
    pub fn free_slot(&self) -> Option<usize> {
        if let Some(s) = self
            .slots
            .iter()
            .find(|s| s.state == GlimmerSlotState::Free)
        {
            return Some(s.slot_id);
        }
        // Recycle a finished slot when the pool is full (its KV is already
        // dead for every live request unless a prefix reuse copied it).
        self.slots
            .iter()
            .find(|s| s.state == GlimmerSlotState::Finished)
            .map(|s| s.slot_id)
    }

    /// Admit a session at `slot` (0..max_slots), prefill starting at
    /// `start_pos` (0 unless a prefix was copied from another slot).
    pub fn admit_at(
        &mut self,
        slot: usize,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        start_pos: usize,
    ) -> Result<()> {
        if slot >= self.max_slots {
            bail!("GlimmerSlotPool: slot {slot} out of range {}", self.max_slots);
        }
        if prompt.is_empty() {
            bail!("GlimmerSlotPool: cannot admit an empty prompt");
        }
        if prompt.len() > self.max_ctx {
            bail!(
                "GlimmerSlotPool: prompt length {} exceeds max_ctx {}",
                prompt.len(),
                self.max_ctx
            );
        }
        if start_pos >= prompt.len() {
            bail!(
                "GlimmerSlotPool: start_pos {start_pos} >= prompt len {}",
                prompt.len()
            );
        }
        if max_new_tokens == 0 {
            bail!("GlimmerSlotPool: max_new_tokens must be > 0");
        }
        let s = &mut self.slots[slot];
        if matches!(s.state, GlimmerSlotState::Prefill | GlimmerSlotState::Decode) {
            bail!("GlimmerSlotPool: slot {slot} is already active");
        }
        s.reset();
        s.slot_id = slot;
        s.prompt = prompt.to_vec();
        s.prompt_cursor = start_pos;
        s.pos = start_pos as i32;
        s.state = GlimmerSlotState::Prefill;
        s.sampling = sampling;
        s.max_new_tokens = max_new_tokens;
        s.prefix_hash = prefix_hash(prompt);
        Ok(())
    }

    /// Admit a session in the first free slot.
    pub fn admit(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
    ) -> Result<usize> {
        let slot = self
            .free_slot()
            .ok_or_else(|| anyhow!("GlimmerSlotPool: no free slots (max_slots={})", self.max_slots))?;
        self.admit_at(slot, prompt, sampling, max_new_tokens, 0)?;
        Ok(slot)
    }

    /// Release a slot (KV is left intact so it can still serve prefix reuse
    /// until it is recycled).
    pub fn release(&mut self, slot: usize) {
        if slot < self.slots.len() {
            self.slots[slot].reset();
        }
    }

    /// Mark a slot `Finished` without changing its generated tokens.
    pub fn finish(&mut self, slot: usize, reason: GlimmerStopReason) {
        if let Some(s) = self.slots.get_mut(slot) {
            if s.is_active() {
                s.state = GlimmerSlotState::Finished;
                s.stop_reason = Some(reason);
            }
        }
    }

    /// Find the slot with the longest reusable prefix for `prompt`.
    ///
    /// Only slots that actually have valid KV for their sequence
    /// (`Decode` / `Finished`) are considered.
    pub fn find_prefix_match(
        &self,
        prompt: &[i32],
        exclude_slot: Option<usize>,
        min_len: usize,
    ) -> Option<GlimmerPrefixMatch> {
        let mut best: Option<GlimmerPrefixMatch> = None;
        for s in &self.slots {
            if Some(s.slot_id) == exclude_slot {
                continue;
            }
            if !matches!(
                s.state,
                GlimmerSlotState::Decode | GlimmerSlotState::Finished
            ) {
                continue;
            }
            if s.prefix_hash == 0 && s.prompt.is_empty() {
                continue;
            }
            let src = s.kv_tokens();
            let lcp = common_prefix_len(&src, prompt);
            // Never reuse the very last prompt token's position: the new slot
            // must feed >= 1 token to produce its first logits.
            let capped = lcp.min(prompt.len().saturating_sub(1));
            if capped >= min_len {
                if best.map_or(true, |b| capped > b.matched_len) {
                    best = Some(GlimmerPrefixMatch {
                        slot: s.slot_id,
                        matched_len: capped,
                    });
                }
            }
        }
        best
    }

    pub fn stats(&self) -> GlimmerPoolStats {
        let mut st = GlimmerPoolStats {
            max_slots: self.max_slots,
            ..Default::default()
        };
        for s in &self.slots {
            match s.state {
                GlimmerSlotState::Free => st.free += 1,
                GlimmerSlotState::Prefill => {
                    st.prefill += 1;
                    st.active += 1;
                }
                GlimmerSlotState::Decode => {
                    st.decode += 1;
                    st.active += 1;
                }
                GlimmerSlotState::Finished => st.finished += 1,
            }
        }
        st
    }

    /// Plan a step over the whole pool.
    pub fn plan(&self, max_rows: usize, prefill_chunk: usize) -> GlimmerStepBatch {
        plan_step_batch(&self.slots, max_rows, prefill_chunk, self.max_ctx)
    }
}

// ---------------------------------------------------------------------------
// Executor config
// ---------------------------------------------------------------------------

/// Executor configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerExecutorConfig {
    pub max_slots: usize,
    pub max_ctx: usize,
    /// Flat row budget; `0` = auto (`prefill_chunk.max(max_slots)`, capped at
    /// [`GLIMMER_MAX_ROWS`]).
    pub max_rows: usize,
    pub prefill_chunk: usize,
    pub kv_format: GlimmerKvFormat,
    pub ablation_enabled: bool,
    pub fuse_projections: bool,
    pub cuda_graphs: bool,
    /// Capture the 5 DFlash-2 hidden taps (allocates a 273 MiB buffer).
    pub capture_taps: bool,
    /// Reuse KV prefix from a finished/decode slot on admit.
    pub reuse_prefix: bool,
    pub max_new_tokens_default: usize,
}

impl Default for GlimmerExecutorConfig {
    fn default() -> Self {
        Self {
            max_slots: GLIMMER_MAX_SLOTS,
            max_ctx: 4096,
            max_rows: 0,
            prefill_chunk: prefill_chunk_from_env(),
            kv_format: GlimmerKvFormat::from_env(),
            ablation_enabled: !super::weights::ablation_disabled_by_env(),
            fuse_projections: true,
            cuda_graphs: cuda_graphs_enabled_by_env(),
            capture_taps: false,
            reuse_prefix: true,
            max_new_tokens_default: GLIMMER_DEFAULT_MAX_NEW_TOKENS,
        }
    }
}

impl GlimmerExecutorConfig {
    /// Effective flat-batch row budget.
    pub fn scratch_rows(&self) -> usize {
        let want = if self.max_rows == 0 {
            self.prefill_chunk.max(self.max_slots)
        } else {
            self.max_rows
        };
        want.min(GLIMMER_MAX_ROWS).max(1)
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_slots == 0 || self.max_slots > GLIMMER_MAX_SLOTS_LIMIT {
            bail!(
                "GlimmerExecutorConfig: max_slots {} out of 1..={GLIMMER_MAX_SLOTS_LIMIT}",
                self.max_slots
            );
        }
        if self.max_ctx == 0 {
            bail!("GlimmerExecutorConfig: max_ctx must be > 0");
        }
        if self.prefill_chunk == 0 || self.prefill_chunk > GLIMMER_MAX_ROWS {
            bail!(
                "GlimmerExecutorConfig: prefill_chunk {} out of 1..={GLIMMER_MAX_ROWS}",
                self.prefill_chunk
            );
        }
        if self.max_rows > GLIMMER_MAX_ROWS {
            bail!(
                "GlimmerExecutorConfig: max_rows {} exceeds {GLIMMER_MAX_ROWS}",
                self.max_rows
            );
        }
        let rows = self.scratch_rows();
        if rows < self.max_slots.min(GLIMMER_MAX_ROWS) {
            // A full pool of decode rows must fit in one batch.
            bail!(
                "GlimmerExecutorConfig: scratch_rows {rows} < max_slots {} (decode batch would not fit)",
                self.max_slots
            );
        }
        if self.prefill_chunk > rows {
            bail!(
                "GlimmerExecutorConfig: prefill_chunk {} exceeds scratch_rows {rows}",
                self.prefill_chunk
            );
        }
        if self.max_new_tokens_default == 0 {
            bail!("GlimmerExecutorConfig: max_new_tokens_default must be > 0");
        }
        Ok(())
    }
}

/// Output of one [`GlimmerExecutor::step`].
#[derive(Clone, Debug, Default)]
pub struct GlimmerStepOutput {
    /// Rows forwarded this step.
    pub rows: usize,
    /// Rows whose logits were computed / sampled.
    pub n_sample: usize,
    /// Sampled token per sample row.
    pub sampled_ids: Vec<i32>,
    /// Per-slot outputs for the sampled rows.
    pub outputs: Vec<GlimmerSlotOutput>,
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

/// Continuous-batching Muse Glimmer executor.
pub struct GlimmerExecutor {
    pub weights: GlimmerWeights,
    pub kv_pool: GlimmerKvPoolGpu,
    pub scratch: GlimmerScratch,
    pub graph_cache: GlimmerGraphCache,
    pub pool: GlimmerSlotPool,
    pub config: GlimmerExecutorConfig,
    pub stop: GlimmerStopConfig,
    pub stream: CudaStream,
    pub steps: u64,
}

impl GlimmerExecutor {
    /// Load weights, allocate the KV pool + scratch and size the slot pool.
    pub fn new(
        pack: &BasaltContainer,
        config: GlimmerExecutorConfig,
        stream: CudaStream,
    ) -> Result<Self> {
        config.validate()?;
        let geom = super::weights::glimmer_geometry_from_pack(pack)?;
        let wcfg = GlimmerWeightsConfig {
            ablation_enabled: config.ablation_enabled,
            fuse_projections: config.fuse_projections,
        };
        let weights = GlimmerWeights::load(pack, &wcfg, &stream)?;
        let max_rows = config.scratch_rows();
        let kv_cfg =
            GlimmerKvPoolConfig::new(config.max_slots, config.max_ctx, max_rows)
                .with_format(config.kv_format);
        let layout = GlimmerKvLayout::compute(&geom, &kv_cfg)?;
        let kv_pool = GlimmerKvPoolGpu::new(layout, &stream)?;
        let mut scratch = GlimmerScratch::alloc(
            &geom,
            kv_pool.max_slots,
            max_rows,
            config.max_slots,
            &stream,
        )?;
        if config.capture_taps {
            scratch.ensure_taps()?;
        }
        let stop = GlimmerStopConfig::from_geometry(&geom);
        let pool = GlimmerSlotPool::new(config.max_slots, config.max_ctx);
        Ok(Self {
            weights,
            kv_pool,
            scratch,
            graph_cache: GlimmerGraphCache::with_default_capacity(),
            pool,
            config,
            stop,
            stream,
            steps: 0,
        })
    }

    pub fn geometry(&self) -> &GlimmerGeometry {
        &self.weights.geometry
    }

    pub fn pool_stats(&self) -> GlimmerPoolStats {
        self.pool.stats()
    }

    /// Drop every captured graph (call after resizing pools or re-fusing).
    pub fn invalidate_cuda_graphs(&mut self) -> usize {
        self.graph_cache.clear()
    }

    /// Admit a session, optionally reusing a prefix KV copy from another slot.
    pub fn admit(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
    ) -> Result<usize> {
        let slot = self.pool.free_slot().ok_or_else(|| {
            anyhow!(
                "GlimmerExecutor: no free slots (max_slots={})",
                self.config.max_slots
            )
        })?;
        let mut start_pos = 0usize;
        if self.config.reuse_prefix && prompt.len() > GLIMMER_MIN_PREFIX_REUSE + 1 {
            if let Some(m) =
                self.pool
                    .find_prefix_match(prompt, Some(slot), GLIMMER_MIN_PREFIX_REUSE)
            {
                // Copy the matched KV rows (global rows + the SWA ring window)
                // from the donor slot into the new slot.
                self.kv_pool
                    .copy_prefix_from_slot(m.slot, slot, m.matched_len, &self.stream)?;
                self.stream.sync()?;
                start_pos = m.matched_len;
            }
        }
        self.pool
            .admit_at(slot, prompt, sampling, max_new_tokens, start_pos)?;
        Ok(slot)
    }

    /// Release a slot's session state.
    pub fn release(&mut self, slot: usize) {
        self.pool.release(slot);
    }

    /// Run one continuous-batching step.
    pub fn step(&mut self) -> Result<GlimmerStepOutput> {
        let max_rows = self.config.scratch_rows();
        let batch = self
            .pool
            .plan(max_rows, self.config.prefill_chunk);
        if batch.is_empty() {
            return Ok(GlimmerStepOutput::default());
        }
        let rows = batch.len();
        let sample_rows = batch.sample_rows();
        let n_sample = sample_rows.len();
        batch.validate(max_rows, self.config.max_ctx)?;
        self.scratch.validate_batch(rows, n_sample)?;

        let tokens = batch.tokens();
        let slot_ids = batch.slot_ids();
        let positions = batch.positions();

        // ---- Upload batch metadata into the fixed scratch addresses ----
        upload_i32_meta(
            &mut self.scratch.tokens_dev,
            &mut self.scratch.tokens_pinned,
            &tokens,
            &self.stream,
        )?;
        upload_i32_meta(
            &mut self.scratch.slot_ids_dev,
            &mut self.scratch.slot_ids_pinned,
            &slot_ids,
            &self.stream,
        )?;
        upload_i32_meta(
            &mut self.scratch.positions_dev,
            &mut self.scratch.positions_pinned,
            &positions,
            &self.stream,
        )?;

        // ---- Decide the sampling mode and stage per-row params ----
        let all_greedy = sample_rows.iter().all(|&r| {
            let slot = batch.rows[r].slot;
            self.pool.slots[slot].sampling.is_greedy()
        });
        let mode = if all_greedy {
            GlimmerSampleMode::Greedy
        } else {
            GlimmerSampleMode::TopKp
        };
        if mode == GlimmerSampleMode::TopKp {
            let mut raw = vec![0u8; n_sample * SAMPLE_PARAM_BYTES];
            for (k, &r) in sample_rows.iter().enumerate() {
                let slot = batch.rows[r].slot;
                let p = self.pool.slots[slot].sampling.to_gpu(true);
                let bytes = unsafe {
                    std::slice::from_raw_parts(&p as *const _ as *const u8, SAMPLE_PARAM_BYTES)
                };
                raw[k * SAMPLE_PARAM_BYTES..(k + 1) * SAMPLE_PARAM_BYTES]
                    .copy_from_slice(bytes);
            }
            let pinned = self.scratch.sample_params_pinned.as_mut_slice();
            pinned[..raw.len()].copy_from_slice(&raw);
            copy_pinned_h2d(
                &mut self.scratch.sample_params_dev,
                self.scratch.sample_params_pinned.as_ptr(),
                raw.len(),
                &self.stream,
            )?;
        }

        // ---- Forward (CUDA Graph replay when eligible, eager otherwise) ----
        let fwd_batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            sample_rows: if n_sample == 0 {
                Some(&[])
            } else if n_sample == rows && sample_rows.iter().enumerate().all(|(k, &r)| k == r) {
                None
            } else {
                Some(&sample_rows)
            },
        };
        if self.config.cuda_graphs {
            forward_batch_with_graph_cache(
                &self.weights,
                &self.kv_pool,
                &mut self.scratch,
                &fwd_batch,
                mode,
                &mut self.graph_cache,
                &self.stream,
            )?;
        } else {
            forward_batch(
                &self.weights,
                &self.kv_pool,
                &mut self.scratch,
                &fwd_batch,
                mode,
                &self.stream,
            )?;
        }

        // ---- Download sampled ids ----
        let sampled = if n_sample > 0 {
            {
                let pinned = &mut self.scratch.sampled_ids_pinned;
                let bytes = n_sample * 4;
                let dst = &mut pinned.as_mut_slice()[..bytes];
                let dev = &self.scratch.sampled_ids_dev;
                let off = 0usize;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2h_async(
                        dst.as_mut_ptr() as *mut std::ffi::c_void,
                        (dev.as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                        bytes,
                        self.stream.raw(),
                    )
                })?;
            }
            self.stream.sync()?;
            read_pinned_i32(&self.scratch.sampled_ids_pinned, n_sample)?
        } else {
            Vec::new()
        };

        // ---- Commit state transitions ----
        let outputs = commit_step(
            &mut self.pool.slots,
            &batch,
            &sampled,
            &self.stop,
            self.config.max_ctx,
        )?;
        self.steps += 1;
        Ok(GlimmerStepOutput {
            rows,
            n_sample,
            sampled_ids: sampled,
            outputs,
        })
    }

    /// Blocking convenience: admit one prompt and generate until it stops
    /// (returning the generated tokens with the terminating `<|eot|>` stripped).
    pub fn generate(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
    ) -> Result<Vec<i32>> {
        let slot = self.admit(prompt, sampling, max_new_tokens)?;
        loop {
            let out = self.step()?;
            if out.outputs.is_empty() {
                // Nothing runnable (e.g. no other active slots) -> keep going
                // only if our slot is still active.
                let st = self.pool.slots[slot].state;
                if !matches!(st, GlimmerSlotState::Prefill | GlimmerSlotState::Decode) {
                    break;
                }
            }
            if let Some(o) = out.outputs.iter().find(|o| o.slot == slot) {
                if o.finished {
                    break;
                }
            }
        }
        let mut gen = std::mem::take(&mut self.pool.slots[slot].generated);
        if gen.last().copied() == Some(self.stop.eos) {
            gen.pop();
        }
        self.pool.release(slot);
        Ok(gen)
    }

    /// Synchronize and drop graphs before process teardown.
    pub fn shutdown(&mut self) {
        let _ = self.stream.sync();
        self.graph_cache.clear();
    }
}

/// Stage `values` into the pinned mirror then async-copy it to `dev`.
fn upload_i32_meta(
    dev: &mut barbatos_cuda_sys::DeviceBuf,
    pinned: &mut barbatos_cuda_sys::PinnedBuf,
    values: &[i32],
    stream: &CudaStream,
) -> Result<()> {
    let bytes = values.len() * 4;
    if bytes > pinned.bytes() || bytes > dev.bytes() {
        bail!(
            "upload_i32_meta: {} values ({bytes} B) exceed pinned {} B / device {} B",
            values.len(),
            pinned.bytes(),
            dev.bytes()
        );
    }
    let dst = &mut pinned.as_mut_slice()[..bytes];
    for (i, v) in values.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    copy_pinned_h2d(dev, pinned.as_ptr(), bytes, stream)
}

/// Async H2D copy from a pinned host pointer into `dev`.
fn copy_pinned_h2d(
    dev: &mut barbatos_cuda_sys::DeviceBuf,
    src: *const u8,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if bytes > dev.bytes() {
        bail!(
            "copy_pinned_h2d: {bytes} B exceeds device buffer {} B",
            dev.bytes()
        );
    }
    check(unsafe {
        ffi::barbatos_cuda_memcpy_h2d_async(
            dev.as_mut_ptr(),
            src as *const std::ffi::c_void,
            bytes,
            stream.raw(),
        )
    })
    .map_err(Into::into)
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn stop_cfg() -> GlimmerStopConfig {
        GlimmerStopConfig {
            eos: 200_001,
            eom: 200_008,
            extra_stops: vec![],
        }
    }

    fn admitted(slot: usize, prompt: &[i32], max_new: usize) -> GlimmerSlotRuntime {
        let mut s = GlimmerSlotRuntime::new(slot);
        s.state = GlimmerSlotState::Prefill;
        s.prompt = prompt.to_vec();
        s.pos = 0;
        s.prompt_cursor = 0;
        s.max_new_tokens = max_new;
        s.sampling = GlimmerSamplingParams::greedy();
        s.prefix_hash = prefix_hash(prompt);
        s
    }

    fn decoding(slot: usize, prompt_len: usize, next: i32, max_new: usize) -> GlimmerSlotRuntime {
        let mut s = admitted(slot, &vec![7; prompt_len], max_new);
        s.state = GlimmerSlotState::Decode;
        s.prompt_cursor = prompt_len;
        s.pos = prompt_len as i32;
        s.next_token = next;
        s
    }

    #[test]
    fn eot_ends_the_turn_but_eom_does_not() {
        let cfg = stop_cfg();
        assert_eq!(stop_reason_for(200_001, &cfg, 1, 100), Some(GlimmerStopReason::Eos));
        // <|eom|> is a sub-message boundary, never a stop.
        assert_eq!(stop_reason_for(200_008, &cfg, 1, 100), None);
        assert!(cfg.ends_submessage(200_008));
        assert!(!cfg.ends_turn(200_008));
        assert!(cfg.ends_turn(200_001));
        // Ordinary tokens never stop.
        assert_eq!(stop_reason_for(42, &cfg, 5, 100), None);
        // Max tokens stops on the last allowed token.
        assert_eq!(stop_reason_for(42, &cfg, 9, 10), None);
        assert_eq!(stop_reason_for(42, &cfg, 10, 10), Some(GlimmerStopReason::MaxTokens));
        // eos wins over max tokens.
        assert_eq!(stop_reason_for(200_001, &cfg, 10, 10), Some(GlimmerStopReason::Eos));
        // Extra stop tokens stop.
        let mut c2 = cfg.clone();
        c2.extra_stops.push(999);
        assert_eq!(stop_reason_for(999, &c2, 1, 100), Some(GlimmerStopReason::StopToken));
    }

    #[test]
    fn sampling_params_convert_to_gpu_blocks() {
        let g = GlimmerSamplingParams::greedy();
        assert!(g.is_greedy());
        let p = g.to_gpu(true);
        assert_eq!(p.top_k, 1);
        assert_eq!(p.inv_temp, 1.0);
        assert_eq!(p.min_p, 0.0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.per_row, 1);
        assert_eq!(SAMPLE_PARAM_BYTES, 32);

        let t = GlimmerSamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 12345,
        };
        assert!(!t.is_greedy());
        let p = t.to_gpu(true);
        assert!((p.inv_temp - 1.0 / 0.7).abs() < 1e-6);
        assert_eq!(p.top_k, 40);
        assert!((p.top_p - 0.95).abs() < 1e-6);
        assert!((p.min_p - 0.05).abs() < 1e-6);
        assert_eq!(p.seed, 12345);
        assert_eq!(p.per_row, 1);
        // Out-of-range params are clamped.
        let weird = GlimmerSamplingParams {
            temperature: 0.5,
            top_k: -3,
            top_p: 7.0,
            min_p: -1.0,
            seed: 1,
        };
        let p = weird.to_gpu(false);
        assert_eq!(p.top_k, 0);
        assert_eq!(p.top_p, 1.0);
        assert_eq!(p.min_p, 0.0);
        assert_eq!(p.per_row, 0);
        // NaN / negative temperature counts as greedy.
        assert!(GlimmerSamplingParams {
            temperature: f32::NAN,
            ..t
        }
        .is_greedy());
        assert!(GlimmerSamplingParams {
            temperature: -1.0,
            ..t
        }
        .is_greedy());
    }

    #[test]
    fn seeded_sampling_is_deterministic_per_seed_and_step() {
        let a = GlimmerSamplingParams::seed_for_step(42, 0);
        let b = GlimmerSamplingParams::seed_for_step(42, 0);
        let c = GlimmerSamplingParams::seed_for_step(42, 1);
        let d = GlimmerSamplingParams::seed_for_step(43, 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        // Deterministic sampling reference: top-p truncation over softmax with
        // a splitmix64 stream keyed by the seed.
        fn splitmix(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn sample(logits: &[f32], temp: f32, seed: u64) -> usize {
            let probs = {
                let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|&l| ((l - max) / temp).exp()).collect();
                let sum: f32 = exps.iter().sum();
                exps.into_iter().map(|e| e / sum).collect::<Vec<f32>>()
            };
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&i, &j| probs[j].partial_cmp(&probs[i]).unwrap());
            let mut cum = 0.0f32;
            let mut u = (splitmix(&mut { seed }) as f64 / u64::MAX as f64) as f32;
            for &i in &idx {
                cum += probs[i];
                if u <= cum {
                    return i;
                }
                u -= probs[i] * 0.0;
            }
            *idx.last().unwrap()
        }
        let logits = [1.0f32, 3.0, 0.5, 2.0, -1.0];
        let s1 = sample(&logits, 0.8, 777);
        let s2 = sample(&logits, 0.8, 777);
        assert_eq!(s1, s2);
        // Same logits, different seeds sweep across the support.
        let mut seen = std::collections::HashSet::new();
        for seed in 0..64u64 {
            seen.insert(sample(&logits, 0.8, seed));
        }
        assert!(seen.len() > 1);
    }

    #[test]
    fn prefix_hash_and_common_prefix() {
        assert_eq!(prefix_hash(&[1, 2, 3]), prefix_hash(&[1, 2, 3]));
        assert_ne!(prefix_hash(&[1, 2, 3]), prefix_hash(&[1, 2, 4]));
        assert_ne!(prefix_hash(&[]), prefix_hash(&[0]));
        assert_eq!(prefix_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2, 9]), 2);
        assert_eq!(common_prefix_len(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix_len(&[], &[1]), 0);
        assert_eq!(common_prefix_len(&[5], &[6]), 0);
    }

    #[test]
    fn plan_step_batch_mixes_decode_and_chunked_prefill() {
        // Slot 0: decoding at pos 100. Slot 1: 90-token prompt, chunk 32.
        // Slot 2: free.
        let mut slots = vec![
            decoding(0, 100, 555, 64),
            admitted(1, &vec![3; 90], 64),
            GlimmerSlotRuntime::new(2),
        ];
        slots[1].pos = 0;
        let b = plan_step_batch(&slots, 2048, 32, 4096);
        b.validate(2048, 4096).unwrap();
        assert_eq!(b.len(), 1 + 32);
        // Decode row first.
        assert_eq!(b.rows[0].slot, 0);
        assert_eq!(b.rows[0].token, 555);
        assert_eq!(b.rows[0].pos, 100);
        assert!(b.rows[0].sample);
        // Prefill chunk 0..32, no sample yet.
        for j in 0..32 {
            let r = b.rows[1 + j];
            assert_eq!(r.slot, 1);
            assert_eq!(r.pos, j as i32);
            assert_eq!(r.token, 3);
            assert!(!r.sample, "chunk is not final");
        }
        assert_eq!(b.n_sample(), 1);
        assert_eq!(b.sample_rows(), vec![0]);

        // Commit with the decode token; prefill advances its cursor only.
        let mut slots2 = slots.clone();
        let out = commit_step(&mut slots2, &b, &[600], &stop_cfg(), 4096).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].slot, 0);
        assert_eq!(out[0].token, 600);
        assert!(!out[0].finished);
        assert_eq!(slots2[0].pos, 101);
        assert_eq!(slots2[0].next_token, 600);
        assert_eq!(slots2[0].generated, vec![600]);
        assert_eq!(slots2[1].state, GlimmerSlotState::Prefill);
        assert_eq!(slots2[1].prompt_cursor, 32);
        assert_eq!(slots2[1].pos, 32);
        assert_eq!(slots2[2].state, GlimmerSlotState::Free);
    }

    #[test]
    fn final_prefill_chunk_samples_and_enters_decode() {
        let mut slots = vec![admitted(0, &[1, 2, 3, 4, 5], 10)];
        let b = plan_step_batch(&slots, 2048, 8, 4096);
        assert_eq!(b.len(), 5);
        assert!(!b.rows[0].sample && !b.rows[3].sample);
        assert!(b.rows[4].sample);
        assert_eq!(b.n_sample(), 1);
        assert_eq!(b.sample_rows(), vec![4]);
        let out = commit_step(&mut slots, &b, &[77], &stop_cfg(), 4096).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].slot, 0);
        assert_eq!(out[0].token, 77);
        assert!(!out[0].finished);
        assert_eq!(slots[0].state, GlimmerSlotState::Decode);
        assert_eq!(slots[0].pos, 5);
        assert_eq!(slots[0].next_token, 77);
        assert_eq!(slots[0].generated, vec![77]);
    }

    #[test]
    fn chunked_prefill_respects_the_row_budget() {
        let slots = vec![admitted(0, &vec![9; 500], 10)];
        let b = plan_step_batch(&slots, 100, 512, 4096);
        assert_eq!(b.len(), 100);
        // Not the final chunk -> no sample row.
        assert_eq!(b.n_sample(), 0);
        assert!(b.sample_rows().is_empty());
        // Budget exactly covering the prompt -> sample on the last row.
        let slots = vec![admitted(0, &vec![9; 64], 10)];
        let b = plan_step_batch(&slots, 64, 512, 4096);
        assert_eq!(b.len(), 64);
        assert!(b.rows[63].sample);
        assert_eq!(b.n_sample(), 1);
        // Two prefill slots share the budget in slot order.
        let slots = vec![admitted(0, &vec![1; 40], 10), admitted(1, &vec![2; 40], 10)];
        let b = plan_step_batch(&slots, 60, 512, 4096);
        assert_eq!(b.len(), 60);
        assert_eq!(b.rows[0].slot, 0);
        assert_eq!(b.rows[39].slot, 0);
        // Slot 0's 40 rows are its whole prompt -> final chunk -> sampled.
        assert!(b.rows[39].sample);
        // Slot 1 gets the remaining 20 rows as a non-final chunk -> no sample.
        assert_eq!(b.rows[40].slot, 1);
        assert_eq!(b.rows[40].pos, 0);
        assert_eq!(b.rows[59].slot, 1);
        assert_eq!(b.rows[59].pos, 19);
        assert!(!b.rows[59].sample);
        assert_eq!(b.n_sample(), 1);
    }

    #[test]
    fn planner_clamps_to_context_limit_and_skips_exhausted_slots() {
        // 10-token prompt, ctx 8: chunk clamps to 8 rows, no sample row.
        let mut s = admitted(0, &vec![1; 10], 10);
        s.prompt_cursor = 0;
        let b = plan_step_batch(&[s.clone()], 2048, 512, 8);
        assert_eq!(b.len(), 8);
        assert_eq!(b.n_sample(), 0);
        // Commit -> slot finishes with ContextLimit once pos hits max_ctx.
        let mut slots = vec![s];
        let out = commit_step(&mut slots, &b, &[], &stop_cfg(), 8).unwrap();
        assert!(out.is_empty());
        assert_eq!(slots[0].state, GlimmerSlotState::Finished);
        assert_eq!(slots[0].stop_reason, Some(GlimmerStopReason::ContextLimit));
        // A decode slot at pos == max_ctx is never scheduled.
        let mut d = decoding(0, 10, 5, 10);
        d.pos = 8;
        let b = plan_step_batch(&std::slice::from_ref(&d), 2048, 64, 8);
        assert!(b.is_empty());
    }

    #[test]
    fn decode_hitting_max_tokens_or_eos_finishes() {
        // max_new_tokens = 2
        let mut slots = vec![decoding(0, 5, 11, 2)];
        let b = plan_step_batch(&slots, 64, 64, 4096);
        let out = commit_step(&mut slots, &b, &[12], &stop_cfg(), 4096).unwrap();
        assert!(!out[0].finished);
        assert_eq!(slots[0].generated.len(), 1);
        let b = plan_step_batch(&slots, 64, 64, 4096);
        assert_eq!(b.rows[0].token, 12);
        let out = commit_step(&mut slots, &b, &[13], &stop_cfg(), 4096).unwrap();
        assert!(out[0].finished);
        assert_eq!(out[0].stop_reason, Some(GlimmerStopReason::MaxTokens));
        assert_eq!(slots[0].state, GlimmerSlotState::Finished);
        // No more rows are planned for a finished slot.
        assert!(plan_step_batch(&slots, 64, 64, 4096).is_empty());

        // eos finishes immediately, eom does not.
        let mut slots = vec![decoding(0, 5, 11, 100)];
        let b = plan_step_batch(&slots, 64, 64, 4096);
        let out = commit_step(&mut slots, &b, &[200_008], &stop_cfg(), 4096).unwrap();
        assert!(!out[0].finished, "<|eom|> must not end the turn");
        assert_eq!(slots[0].state, GlimmerSlotState::Decode);
        assert_eq!(slots[0].next_token, 200_008);
        let b = plan_step_batch(&slots, 64, 64, 4096);
        let out = commit_step(&mut slots, &b, &[200_001], &stop_cfg(), 4096).unwrap();
        assert!(out[0].finished);
        assert_eq!(out[0].stop_reason, Some(GlimmerStopReason::Eos));
        assert_eq!(slots[0].state, GlimmerSlotState::Finished);
    }

    #[test]
    fn commit_step_rejects_malformed_batches_and_counts() {
        let mut slots = vec![decoding(0, 4, 1, 10), admitted(1, &[1, 2, 3], 10)];
        let b = plan_step_batch(&slots, 64, 64, 4096);
        let want = b.n_sample();
        assert!(commit_step(&mut slots, &b, &vec![0; want], &stop_cfg(), 4096).is_ok());
        let mut slots = vec![decoding(0, 4, 1, 10), admitted(1, &[1, 2, 3], 10)];
        assert!(commit_step(&mut slots, &b, &[], &stop_cfg(), 4096).is_err());
        assert!(commit_step(&mut slots, &b, &vec![0; want + 1], &stop_cfg(), 4096).is_err());
        // Scheduling a free slot is rejected by commit_step (validate only
        // checks structure, not slot state).
        let mut bad = GlimmerStepBatch {
            rows: vec![GlimmerBatchRow {
                slot: 7,
                token: 1,
                pos: 0,
                sample: true,
            }],
        };
        if let Some(r) = bad.rows.first_mut() {
            r.slot = 2;
        }
        let mut slots3 = vec![decoding(0, 4, 1, 10), admitted(1, &[1, 2, 3], 10)];
        slots3.push(GlimmerSlotRuntime::new(2));
        assert!(commit_step(&mut slots3, &bad, &[0], &stop_cfg(), 4096).is_err());
        // An out-of-range slot id is rejected.
        let oob = GlimmerStepBatch {
            rows: vec![GlimmerBatchRow {
                slot: 9,
                token: 1,
                pos: 0,
                sample: true,
            }],
        };
        assert!(commit_step(&mut slots3, &oob, &[0], &stop_cfg(), 4096).is_err());
    }

    #[test]
    fn batch_validation_rules() {
        // sample on a non-final row of a segment is rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow { slot: 0, token: 1, pos: 0, sample: true },
                GlimmerBatchRow { slot: 0, token: 2, pos: 1, sample: false },
            ],
        };
        assert!(bad.validate(64, 4096).is_err());
        // non-contiguous slot segments rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow { slot: 0, token: 1, pos: 0, sample: true },
                GlimmerBatchRow { slot: 1, token: 1, pos: 0, sample: true },
                GlimmerBatchRow { slot: 0, token: 1, pos: 1, sample: true },
            ],
        };
        assert!(bad.validate(64, 4096).is_err());
        // position gap rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow { slot: 0, token: 1, pos: 0, sample: false },
                GlimmerBatchRow { slot: 0, token: 1, pos: 2, sample: true },
            ],
        };
        assert!(bad.validate(64, 4096).is_err());
        // pos >= max_ctx rejected
        let bad = GlimmerStepBatch {
            rows: vec![GlimmerBatchRow { slot: 0, token: 1, pos: 4096, sample: true }],
        };
        assert!(bad.validate(64, 4096).is_err());
        // rows > max_rows rejected
        let bad = GlimmerStepBatch {
            rows: (0..3)
                .map(|i| GlimmerBatchRow { slot: i, token: 1, pos: 0, sample: true })
                .collect(),
        };
        assert!(bad.validate(2, 4096).is_err());
    }

    #[test]
    fn slot_pool_admit_release_and_stats() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        assert_eq!(pool.stats().free, 4);
        let s0 = pool.admit(&[1, 2, 3], GlimmerSamplingParams::greedy(), 16).unwrap();
        assert_eq!(s0, 0);
        let s1 = pool.admit(&[4, 5], GlimmerSamplingParams::greedy(), 16).unwrap();
        assert_eq!(s1, 1);
        let st = pool.stats();
        assert_eq!(st.active, 2);
        assert_eq!(st.prefill, 2);
        assert_eq!(st.free, 2);
        // Admitting onto an active slot is refused.
        assert!(pool
            .admit_at(0, &[1], GlimmerSamplingParams::greedy(), 4, 0)
            .is_err());
        // Empty / too-long prompts are refused.
        assert!(pool.admit(&[], GlimmerSamplingParams::greedy(), 4).is_err());
        assert!(pool
            .admit(&vec![1; 4097], GlimmerSamplingParams::greedy(), 4)
            .is_err());
        assert!(pool.admit(&[1], GlimmerSamplingParams::greedy(), 0).is_err());
        // Release frees the slot.
        pool.release(0);
        assert_eq!(pool.stats().free, 3);
        assert_eq!(
            pool.admit(&[9], GlimmerSamplingParams::greedy(), 4).unwrap(),
            0
        );
        // Fill the pool, then recycling picks a Finished slot.
        pool.release(0);
        pool.release(1);
        for i in 0..4 {
            let _ = pool.admit(&[i as i32 + 1], GlimmerSamplingParams::greedy(), 4).unwrap();
        }
        assert_eq!(pool.free_slot(), None);
        pool.finish(2, GlimmerStopReason::Eos);
        assert_eq!(pool.free_slot(), Some(2));
        assert_eq!(pool.stats().finished, 1);
    }

    #[test]
    fn prefix_match_picks_the_longest_donor_and_never_swallows_the_last_token() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        let shared: Vec<i32> = (0..40).collect();
        // Slot 0: finished with a 40+5-token sequence starting with `shared`.
        let s0 = pool.admit(&shared, GlimmerSamplingParams::greedy(), 16).unwrap();
        pool.slots[s0].state = GlimmerSlotState::Finished;
        pool.slots[s0].prompt_cursor = shared.len();
        pool.slots[s0].pos = shared.len() as i32;
        pool.slots[s0].generated = vec![100, 101, 102];
        // Slot 1: decoding a different prefix of length 30.
        let other: Vec<i32> = (0..30).collect();
        let s1 = pool.admit(&other, GlimmerSamplingParams::greedy(), 16).unwrap();
        pool.slots[s1].state = GlimmerSlotState::Decode;
        pool.slots[s1].prompt_cursor = 30;
        pool.slots[s1].pos = 30;

        // A prompt sharing 35 tokens with slot 0, plus 2 new tokens.
        let mut prompt = shared.clone();
        prompt.push(7);
        prompt.push(8);
        let m = pool.find_prefix_match(&prompt, None, 16).unwrap();
        assert_eq!(m.slot, 0);
        assert_eq!(m.matched_len, 40, "lcp 40 capped at prompt.len()-1=41");
        // Excluding the donor falls back to slot 1 (lcp 30).
        let m2 = pool.find_prefix_match(&prompt, Some(0), 16).unwrap();
        assert_eq!(m2.slot, 1);
        assert_eq!(m2.matched_len, 30);
        // No match when the only candidate is the excluded slot.
        assert_eq!(pool.find_prefix_match(&prompt, Some(0), 0).map(|m| m.slot), Some(1));
        // A prompt equal to slot 0's whole prompt: slot 0 wins (lcp 40) but the
        // reuse is capped at prompt.len() - 1 so >= 1 token is always fed.
        let m3 = pool.find_prefix_match(&shared, None, 16).unwrap();
        assert_eq!(m3.slot, 0);
        assert_eq!(m3.matched_len, 39, "must feed >= 1 prompt token");
        // Free/prefill slots never donate.
        let mut pool2 = GlimmerSlotPool::new(2, 4096);
        let _ = pool2.admit(&shared, GlimmerSamplingParams::greedy(), 16).unwrap();
        assert_eq!(pool2.find_prefix_match(&shared, None, 0), None);
    }

    #[test]
    fn executor_config_defaults_and_validation() {
        let cfg = GlimmerExecutorConfig::default();
        assert_eq!(cfg.max_slots, 64);
        assert_eq!(cfg.prefill_chunk, 512);
        assert_eq!(cfg.scratch_rows(), 512);
        assert_eq!(cfg.kv_format, GlimmerKvFormat::Nvfp4);
        cfg.validate().unwrap();

        // auto max_rows = max(prefill_chunk, max_slots)
        let c = GlimmerExecutorConfig {
            prefill_chunk: 4096,
            max_rows: 0,
            max_slots: 64,
            ..cfg.clone()
        };
        assert_eq!(c.scratch_rows(), 2048);
        assert!(c.validate().is_err(), "prefill_chunk 4096 > scratch_rows 2048");
        let c = GlimmerExecutorConfig {
            max_rows: 128,
            max_slots: 256 - 1,
            ..cfg.clone()
        };
        assert!(c.validate().is_err());
        // scratch_rows must fit the whole pool of decode rows.
        let c = GlimmerExecutorConfig {
            max_rows: 32,
            max_slots: 64,
            prefill_chunk: 32,
            ..cfg.clone()
        };
        assert!(c.validate().is_err(), "scratch_rows 32 < max_slots 64");
        // scratch_rows == max_slots is the exact boundary and is allowed.
        let c = GlimmerExecutorConfig {
            max_rows: 64,
            max_slots: 64,
            prefill_chunk: 64,
            ..cfg.clone()
        };
        assert!(c.validate().is_ok());
        // invalid pieces
        assert!(GlimmerExecutorConfig { max_slots: 0, ..cfg.clone() }.validate().is_err());
        assert!(GlimmerExecutorConfig { max_ctx: 0, ..cfg.clone() }.validate().is_err());
        assert!(GlimmerExecutorConfig { prefill_chunk: 0, ..cfg.clone() }.validate().is_err());
        assert!(GlimmerExecutorConfig { prefill_chunk: 4096, ..cfg.clone() }.validate().is_err());
        assert!(GlimmerExecutorConfig { max_rows: 4096, ..cfg.clone() }.validate().is_err());
        assert!(GlimmerExecutorConfig { max_new_tokens_default: 0, ..cfg }.validate().is_err());
    }

    #[test]
    fn full_decode_loop_over_multiple_slots_is_consistent() {
        // Simulate 3 slots: one prefill (4 tokens), two decoding; run until the
        // prefill slot reaches Decode and all three produce tokens together.
        let mut slots = vec![
            admitted(0, &[10, 11, 12, 13], 3),
            decoding(1, 6, 20, 2),
            decoding(2, 6, 30, 1),
        ];
        let cfg = stop_cfg();
        // Step 1: slots 1,2 decode (2 rows) first, then slot 0 prefill (4 rows).
        let b = plan_step_batch(&slots, 64, 64, 4096);
        assert_eq!(b.len(), 6);
        assert_eq!(b.n_sample(), 3);
        assert_eq!(b.rows[0].slot, 1);
        assert_eq!(b.rows[1].slot, 2);
        assert_eq!(b.rows[2].slot, 0);
        assert_eq!(b.sample_rows(), vec![0, 1, 5]);
        let sampled = vec![200, 300, 100];
        let out = commit_step(&mut slots, &b, &sampled, &cfg, 4096).unwrap();
        assert_eq!(out.len(), 3);
        let s0 = out.iter().find(|o| o.slot == 0).unwrap();
        assert_eq!(s0.token, 100);
        assert!(!s0.finished);
        assert_eq!(slots[0].state, GlimmerSlotState::Decode);
        assert_eq!(slots[0].pos, 4);
        // Slot 2 has max_new_tokens = 1 -> finished with MaxTokens.
        let s2 = out.iter().find(|o| o.slot == 2).unwrap();
        assert!(s2.finished);
        assert_eq!(s2.stop_reason, Some(GlimmerStopReason::MaxTokens));
        // Step 2: only slots 0 and 1 decode.
        let b = plan_step_batch(&slots, 64, 64, 4096);
        assert_eq!(b.len(), 2);
        assert_eq!(b.n_sample(), 2);
        let out = commit_step(&mut slots, &b, &[101, 201], &cfg, 4096).unwrap();
        let o0 = out.iter().find(|o| o.slot == 0).unwrap();
        let o1 = out.iter().find(|o| o.slot == 1).unwrap();
        assert!(!o0.finished);
        assert!(o1.finished);
        assert_eq!(o1.stop_reason, Some(GlimmerStopReason::MaxTokens));
        assert_eq!(slots[0].generated, vec![100, 101]);
        assert_eq!(slots[1].generated, vec![200, 201]);
        assert_eq!(slots[1].state, GlimmerSlotState::Finished);
        assert_eq!(slots[1].stop_reason, Some(GlimmerStopReason::MaxTokens));
        // Step 3: slot 0 alone, hits max_new_tokens=3.
        let b = plan_step_batch(&slots, 64, 64, 4096);
        assert_eq!(b.len(), 1);
        let out = commit_step(&mut slots, &b, &[102], &cfg, 4096).unwrap();
        assert!(out[0].finished);
        assert_eq!(out[0].stop_reason, Some(GlimmerStopReason::MaxTokens));
        assert!(plan_step_batch(&slots, 64, 64, 4096).is_empty());
    }
}
