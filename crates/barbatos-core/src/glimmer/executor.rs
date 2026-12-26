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

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream};
use barbatos_loader::glimmer_tokenizer::GLIMMER_IMAGE_TOKEN_ID;
use barbatos_loader::BasaltContainer;
use barbatos_rsi::{DenseOverlayHandle, DenseOverlayRegistry};

use super::dflash2::{
    adaptive_draft_k, df2_ring_intact, ring_slots_for, verify_drafts_greedy, GlimmerDflash2Runtime,
    DF2_MAX_BATCH, DF2_MAX_DRAFT_K, DF2_PACK_PATH, DF2_RING_SLOTS_LIMIT,
};
pub use super::forward::GlimmerHiddenProbeSummary;
use super::forward::{
    forward_batch, forward_batch_with_graph_cache, forward_batch_with_graph_cache_vision_overlay,
    forward_batch_with_vision_overlay, probe_last_token_hidden_and_logits_from_pos, ForwardBatch,
    GlimmerSampleMode, GlimmerVisionEmbeddings, VisionSpliceRow,
};
use super::graphs::{cuda_graphs_enabled_by_env, GlimmerGraphCache};
use super::kv_pool::{
    paged_kv_from_env, GlimmerKvFormat, GlimmerKvLayout, GlimmerKvPoolConfig, GlimmerKvPoolGpu,
};
use super::scratch::{
    prefill_chunk_from_env, read_pinned_i32, GlimmerSampleParamsGpu, GlimmerScratch,
    GLIMMER_MAX_ROWS, GLIMMER_MAX_SLOTS, GLIMMER_PENALTY_CAP,
};
use super::weights::{GlimmerGeometry, GlimmerWeights, GlimmerWeightsConfig};
use crate::qwen4::loop_guard::{
    RepetitionLoopGuard, QWEN4_LOOP_MAX_PERIOD, QWEN4_LOOP_MIN_SPAN, QWEN4_LOOP_SINGLE_TOK_CAP,
    QWEN4_LOOP_WINDOW,
};

/// Length in bytes of one `barbatos_sample_topkp_f32` per-row params block.
const SAMPLE_PARAM_BYTES: usize = std::mem::size_of::<GlimmerSampleParamsGpu>();
/// Default per-session generation cap.
pub const GLIMMER_DEFAULT_MAX_NEW_TOKENS: usize = 1024;
/// Minimum shared prefix (tokens) worth copying KV for.
pub const GLIMMER_MIN_PREFIX_REUSE: usize = 16;
/// Minimum *extra* prefix tokens an unsynced DFlash-2 donor must save before a
/// ring-backed slot will sacrifice DFlash-2 speculation (`~330+ tok/s` -> `~82 tok/s`)
/// to reuse its KV. Short template-header matches (`30..2047` tokens) take only
/// milliseconds to prefill fresh and keep the drafter ring synced, preventing a
/// single post-burst unsynced slot from poisoning all subsequent turns.
pub const GLIMMER_DF2_UNSYNCED_REUSE_MIN: usize = 2048;

/// Hard upper bound on executor slots (matches `glimmer_server::GLIMMER_MAX_SLOTS`).
pub const GLIMMER_EXECUTOR_MAX_SLOTS: usize = 640;
/// Minimum LM-head / logits sample-row capacity when a DFlash-2 drafter is
/// loaded (covers `B=16 * (k=4 + 1) = 80` and `B=8 * (k=6 + 1) = 56` verify
/// batches even on a small 32-slot server).
pub const GLIMMER_DFLASH2_MIN_SAMPLE_ROWS: usize = 128;
/// Env var selecting the DFlash-2 sidecar pack (`off`/empty disables).
pub const GLIMMER_DFLASH2_ENV: &str = "BARBATOS_GLIMMER_DFLASH2";
/// Env override for the maximum speculative draft length (`1..=15`).
pub const GLIMMER_DFLASH2_K_ENV: &str = "BARBATOS_GLIMMER_DFLASH2_K";
/// Env override for the maximum speculative decode batch (`1..=32`).
pub const GLIMMER_DFLASH2_MAX_B_ENV: &str = "BARBATOS_GLIMMER_DFLASH2_MAX_B";
/// Optional override for the number of DFlash-2 context rings to allocate
/// (decoupled from the speculative verify batch cap `BARBATOS_GLIMMER_DFLASH2_MAX_B`).
/// Allows keeping warm prefix-cached slots in-ring across multi-tenant sessions.
pub const GLIMMER_DFLASH2_RING_SLOTS_ENV: &str = "BARBATOS_GLIMMER_DFLASH2_RING_SLOTS";
/// Default maximum speculative draft length.
pub const GLIMMER_DFLASH2_DEFAULT_K: usize = 8;
/// Default maximum speculative batch size.
pub const GLIMMER_DFLASH2_DEFAULT_MAX_B: usize = 16;

/// Resolve `BARBATOS_GLIMMER_DFLASH2` to an optional sidecar pack path.
pub fn dflash2_path_from_env() -> Option<PathBuf> {
    let raw = std::env::var(GLIMMER_DFLASH2_ENV).ok()?;
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "off" | "no" | "none" => None,
        "1" | "true" | "on" | "yes" | "auto" => Some(PathBuf::from(DF2_PACK_PATH)),
        _ => Some(PathBuf::from(trimmed)),
    }
}

fn env_usize_clamped(name: &str, default: usize, lo: usize, hi: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(lo, hi))
        .unwrap_or(default)
}

pub fn dflash2_max_k_from_env() -> usize {
    env_usize_clamped(
        GLIMMER_DFLASH2_K_ENV,
        GLIMMER_DFLASH2_DEFAULT_K,
        1,
        DF2_MAX_DRAFT_K,
    )
}

pub fn dflash2_max_b_from_env() -> usize {
    env_usize_clamped(
        GLIMMER_DFLASH2_MAX_B_ENV,
        GLIMMER_DFLASH2_DEFAULT_MAX_B,
        1,
        DF2_MAX_BATCH,
    )
}

/// Resolve the number of DFlash-2 context rings to allocate for `max_slots`
/// and speculative batch cap `dflash2_max_b`, honoring an optional
/// `BARBATOS_GLIMMER_DFLASH2_RING_SLOTS` override.
pub fn resolve_dflash2_ring_slots(
    max_slots: usize,
    dflash2_max_b: usize,
    override_slots: Option<usize>,
) -> usize {
    let default = ring_slots_for(max_slots, dflash2_max_b);
    let Some(req) = override_slots else {
        return default;
    };
    let hi = max_slots.clamp(1, DF2_RING_SLOTS_LIMIT);
    let lo = default.min(hi);
    req.clamp(lo, hi)
}

pub fn dflash2_ring_slots_from_env(max_slots: usize, dflash2_max_b: usize) -> usize {
    let ov = std::env::var(GLIMMER_DFLASH2_RING_SLOTS_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    resolve_dflash2_ring_slots(max_slots, dflash2_max_b, ov)
}

/// Compute a safe fallback `start_pos` for recovering a DFlash-2 context ring
/// when reusing target KV from a donor whose drafter ring wrapped or was
/// out-of-ring. Re-prefilling the final `df2_window` tokens populates the
/// drafter SWA ring so the turn still speculates instead of poisoning the batch.
/// `donor_ring_start` is the donor's [`GlimmerSlotRuntime::ring_start`].
pub fn df2_tail_recovery_start(
    prompt_len: usize,
    matched_len: usize,
    donor_ring_start: usize,
    df2_window: usize,
    target_sliding_window: usize,
) -> Option<usize> {
    if prompt_len == 0 || df2_window == 0 {
        return None;
    }
    let new_start = prompt_len.saturating_sub(df2_window).min(matched_len);
    if new_start == 0 {
        return Some(0);
    }
    if donor_ring_start > new_start.saturating_sub(target_sliding_window) {
        return None;
    }
    Some(new_start)
}

/// Decide whether a normal `step_normal` batch should commit DFlash-2 taps to
/// the drafter ring. Requires base-model execution (`overlay_id == 0`) so
/// LoRA-active steps never populate or commit stale taps onto ring slots.
///
/// The number of running chats does not matter. A chat that misses one commit
/// cannot draft again before its turn ends, and it stops drafting for every
/// chat beside it, so steps above the speculative batch cap commit as well.
#[inline]
pub fn should_commit_dflash2_taps_for_batch(
    has_df2: bool,
    any_ring_slot: bool,
    overlay_id: u64,
) -> bool {
    has_df2 && any_ring_slot && overlay_id == 0
}

/// What one slot's rows in a normal step add to its drafter ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TapCommit {
    slot: usize,
    /// Position of the slot's first row, where its ring continues.
    pos: usize,
    /// Leading rows that later rows of the same prompt overwrite. They only count.
    skip: usize,
    /// Rows to write after those.
    rows: usize,
    /// Index of the slot's first row in the batch.
    row0: usize,
}

/// Work out the ring commits of a normal step and mark the slots that cannot follow it.
/// `committed` holds the length of each drafter ring, so slots past its end have none.
fn plan_tap_commits(
    batch: &GlimmerStepBatch,
    slots: &[GlimmerSlotRuntime],
    committed: &[usize],
    ring_cap: usize,
    synced: &mut [bool],
) -> Vec<TapCommit> {
    let mut commits = Vec::new();
    let mut row0 = 0usize;
    for seg in batch.rows.chunk_by(|a, b| a.slot == b.slot) {
        let (slot, pos, n) = (seg[0].slot, seg[0].pos as usize, seg.len());
        let first_row = row0;
        row0 += n;
        if !synced[slot] {
            continue;
        }
        let Some(&committed) = committed.get(slot) else {
            // Slots without a ring run normal target decode. Speculation must never pick them.
            synced[slot] = false;
            continue;
        };
        if committed < pos {
            // Drafter lost this slot's context (e.g. failed commit); skip rather than
            // poison the target step.
            tracing::warn!(
                slot,
                committed,
                pos_start = pos,
                "glimmer dflash2 tap commit skipped: committed length behind slot position"
            );
            synced[slot] = false;
            continue;
        }
        let s = &slots[slot];
        let live_from = if s.state == GlimmerSlotState::Decode {
            0
        } else {
            s.prompt.len().saturating_sub(ring_cap)
        };
        let skip = live_from.saturating_sub(pos).min(n);
        commits.push(TapCommit {
            slot,
            pos,
            skip,
            rows: n - skip,
            row0: first_row,
        });
    }
    commits
}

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
    /// OpenAI presence penalty subtracted once from softcapped logits of
    /// non-special tokens that have already appeared in this turn (`[-2, 2]`).
    pub presence_penalty: f32,
    /// OpenAI frequency penalty subtracted proportionally to prior occurrence
    /// count in this turn (`[-2, 2]`).
    pub frequency_penalty: f32,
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
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6 || self.frequency_penalty.abs() > 1e-6
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        !(self.temperature > 0.0 && self.temperature.is_finite()) && !self.has_penalties()
    }

    /// Build the 32-byte device params block using the base seed.
    pub fn to_gpu(&self, per_row: bool) -> GlimmerSampleParamsGpu {
        self.to_gpu_with_seed(per_row, self.seed)
    }

    /// Build the 32-byte device params block with an explicit per-step seed.
    /// Greedy rows become `top_k = 1` with `inv_temp = 1.0`, which is exact
    /// argmax after sparse presence/frequency penalties are applied.
    pub fn to_gpu_with_seed(&self, per_row: bool, step_seed: u64) -> GlimmerSampleParamsGpu {
        let greedy = !(self.temperature > 0.0 && self.temperature.is_finite());
        let inv_temp = if greedy { 1.0 } else { 1.0 / self.temperature };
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
            seed: step_seed,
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
    /// Detected a degenerate single-token or periodic n-gram repetition loop.
    LoopGuard,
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

/// FNV-1a 64 hash over `overlay_id` + token ids (used as an overlay-isolated slot prefix key).
pub fn prefix_hash_with_overlay(overlay_id: u64, tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if overlay_id != 0 {
        for b in overlay_id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xFFu64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// FNV-1a 64 hash over the token ids for base (`overlay_id = 0`).
pub fn prefix_hash(tokens: &[i32]) -> u64 {
    prefix_hash_with_overlay(0, tokens)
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

/// Build the `prompt_pos -> emb_idx` map for a vision prompt.
///
/// Every prompt position holding `GLIMMER_IMAGE_TOKEN_ID` (`<|patch|>`,
/// 200092) is assigned the next vision row in token-stream order. The number
/// of such positions must equal `n_image_rows` **exactly**; any mismatch is a
/// hard error (matching `qwen4::vision_splice`'s contract).
pub fn build_vision_row_map(prompt: &[i32], n_image_rows: usize) -> Result<Vec<u32>> {
    let mut map = vec![u32::MAX; prompt.len()];
    let mut idx = 0usize;
    for (pos, &tok) in prompt.iter().enumerate() {
        if tok == GLIMMER_IMAGE_TOKEN_ID as i32 {
            if idx >= n_image_rows {
                bail!(
                    "vision splice: prompt has more than {n_image_rows} image token positions (extra at pos {pos})"
                );
            }
            map[pos] = idx as u32;
            idx += 1;
        }
    }
    if idx != n_image_rows {
        bail!(
            "vision splice: {n_image_rows} vision rows supplied for {idx} image token positions (counts must match exactly)"
        );
    }
    Ok(map)
}

/// Validate a prompt/embeddings pair without touching GPU state.
/// `None` embeddings with any image token in the prompt is a hard error
/// (a stray placeholder would otherwise be embedded as a text token).
pub fn validate_vision_prompt(
    prompt: &[i32],
    vision: Option<&GlimmerVisionEmbeddings>,
) -> Result<Vec<u32>> {
    match vision {
        Some(v) => build_vision_row_map(prompt, v.row_count()),
        None => {
            let n = prompt
                .iter()
                .filter(|&&t| t == GLIMMER_IMAGE_TOKEN_ID as i32)
                .count();
            if n > 0 {
                bail!(
                    "vision splice: prompt contains {n} image token positions but no vision embeddings were supplied"
                );
            }
            Ok(Vec::new())
        }
    }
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

mod checkpoint;
mod paging;
pub use checkpoint::prompt_checkpoint_counts;
pub use paging::GLIMMER_KV_MIN_FREE_ENV;
#[cfg(test)]
mod drafter_tests;
#[cfg(test)]
mod reuse_tests;

/// Request submitted to [`GlimmerExecutor::admit_request`], tagged with `overlay_id`.
#[derive(Clone, Debug)]
pub struct GlimmerSlotRequest {
    pub prompt: Vec<i32>,
    pub sampling: GlimmerSamplingParams,
    pub max_new_tokens: usize,
    pub vision: Option<GlimmerVisionEmbeddings>,
    pub overlay_id: u64,
}

impl GlimmerSlotRequest {
    pub fn new(prompt: Vec<i32>, sampling: GlimmerSamplingParams, max_new_tokens: usize) -> Self {
        Self {
            prompt,
            sampling,
            max_new_tokens,
            vision: None,
            overlay_id: 0,
        }
    }

    pub fn with_overlay_id(mut self, overlay_id: u64) -> Self {
        self.overlay_id = overlay_id;
        self
    }

    pub fn with_vision(mut self, vision: Option<GlimmerVisionEmbeddings>) -> Self {
        self.vision = vision;
        self
    }
}

/// Per-slot conversational state.
#[derive(Clone, Debug)]
pub struct GlimmerSlotRuntime {
    pub slot_id: usize,
    pub state: GlimmerSlotState,
    /// Active dense LoRA overlay ID (`0` = base model).
    pub overlay_id: u64,
    /// Refcounted handle to the active overlay's GPU allocations (`None` when base).
    pub overlay_handle: Option<Arc<DenseOverlayHandle>>,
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
    /// `prefix_hash_with_overlay(overlay_id, &prompt)`.
    pub prefix_hash: u64,
    /// Optional vision-tower rows for this prompt's `<|patch|>` positions.
    pub vision_embeddings: Option<GlimmerVisionEmbeddings>,
    /// Precomputed `prompt_pos -> emb_idx` map (`u32::MAX` = text position).
    pub vision_row_map: Vec<u32>,
    /// Token-repetition and cyclic loop detector (same bounds as Qwen4).
    pub loop_guard: RepetitionLoopGuard,
    /// Monotonic recency counter for true-LRU recycling of `Finished` slots.
    pub last_used_seq: u64,
    /// First position whose sliding-window KV the slot held when this turn began. Older rows
    /// in its ring may belong to another text. See [`GlimmerSlotPool::window_from`].
    pub window_from: usize,
    checkpoint: Option<usize>,
}

fn new_glimmer_loop_guard() -> RepetitionLoopGuard {
    RepetitionLoopGuard::new(
        QWEN4_LOOP_WINDOW,
        QWEN4_LOOP_MIN_SPAN,
        QWEN4_LOOP_MAX_PERIOD,
        QWEN4_LOOP_SINGLE_TOK_CAP,
    )
}

impl GlimmerSlotRuntime {
    pub fn new(slot_id: usize) -> Self {
        Self {
            slot_id,
            state: GlimmerSlotState::Free,
            overlay_id: 0,
            overlay_handle: None,
            prompt: Vec::new(),
            prompt_cursor: 0,
            generated: Vec::new(),
            next_token: 0,
            pos: 0,
            max_new_tokens: 0,
            sampling: GlimmerSamplingParams::greedy(),
            stop_reason: None,
            prefix_hash: 0,
            vision_embeddings: None,
            vision_row_map: Vec::new(),
            loop_guard: new_glimmer_loop_guard(),
            last_used_seq: 0,
            window_from: 0,
            checkpoint: None,
        }
    }

    pub fn reset(&mut self) {
        self.state = GlimmerSlotState::Free;
        self.overlay_id = 0;
        self.overlay_handle = None;
        self.checkpoint = None;
        self.prompt.clear();
        self.prompt_cursor = 0;
        self.generated.clear();
        self.next_token = 0;
        self.pos = 0;
        self.max_new_tokens = 0;
        self.sampling = GlimmerSamplingParams::greedy();
        self.stop_reason = None;
        self.prefix_hash = 0;
        self.vision_embeddings = None;
        self.vision_row_map.clear();
        self.loop_guard = new_glimmer_loop_guard();
        self.last_used_seq = 0;
        self.window_from = 0;
    }

    /// Vision embedding row index for prompt position `pos`, if any.
    #[inline]
    pub fn vision_row_for_prompt_pos(&self, pos: usize) -> Option<usize> {
        self.vision_row_map
            .get(pos)
            .copied()
            .filter(|&i| i != u32::MAX)
            .map(|i| i as usize)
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

    /// First position whose sliding-window KV is still in this slot's ring.
    pub fn ring_start(&self, swa_cap: usize) -> usize {
        // Rejected draft tokens leave rows behind past `pos`.
        let written = self.pos.max(0) as usize + DF2_MAX_DRAFT_K;
        self.window_from.max(written.saturating_sub(swa_cap))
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
    /// Single-overlay homogeneity tag (`0` = base model). Every slot in `rows`
    /// shares this `overlay_id`.
    pub overlay_id: u64,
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

/// The prompt that has waited longest gets at least one in this many of a step's prefill rows,
/// if it needs them.
const OLDEST_PROMPT_SHARE: usize = 4;

/// Plan one step: decode rows first (1 token each), then prefill chunks, all within
/// `max_rows` and `max_ctx`.
///
/// The prompt with the least left to read goes first, so a short new chat does not wait for a
/// long prompt that is being read. Of the prompts in the step, the one admitted first keeps a
/// fixed share of the rows ([`OLDEST_PROMPT_SHARE`]). Newer prompts can slow it down but never
/// stop it, and later arrivals never become older, so every prompt gets its turn at that share.
///
/// Pure: does not mutate any slot. The caller commits with [`commit_step`].
///
/// This wrapper applies no per-slot SWA chunk cap (backward compatible for
/// legacy callers/tests). The executor uses
/// [`plan_step_batch_with_max_chunk`] so every slot's consecutive prefill
/// rows never exceed `swa_cap - sliding_window`.
pub fn plan_step_batch(
    slots: &[GlimmerSlotRuntime],
    max_rows: usize,
    prefill_chunk: usize,
    max_ctx: usize,
) -> GlimmerStepBatch {
    plan_step_batch_with_max_chunk(slots, max_rows, prefill_chunk, max_ctx, usize::MAX)
}

/// Plan one step with an explicit per-slot consecutive-row cap
/// (`max_chunk_per_slot`), enforcing the SWA ring invariant
/// `chunk <= swa_cap - sliding_window` AND single-`overlay_id` batch
/// homogeneity across all scheduled rows.
pub fn plan_step_batch_with_max_chunk(
    slots: &[GlimmerSlotRuntime],
    max_rows: usize,
    prefill_chunk: usize,
    max_ctx: usize,
    max_chunk_per_slot: usize,
) -> GlimmerStepBatch {
    let mut rows: Vec<GlimmerBatchRow> = Vec::new();
    if max_rows == 0 || max_ctx == 0 {
        return GlimmerStepBatch {
            rows,
            overlay_id: 0,
        };
    }

    // Pick a single `overlay_id` for this step (first runnable Decode slot, else
    // first runnable Prefill slot) so LoRA overlays never mix in one forward batch.
    let mut batch_overlay_id: Option<u64> = None;
    for s in slots {
        if s.state == GlimmerSlotState::Decode && s.pos >= 0 && (s.pos as usize) < max_ctx {
            batch_overlay_id = Some(s.overlay_id);
            break;
        }
    }
    if batch_overlay_id.is_none() {
        for s in slots {
            if s.state == GlimmerSlotState::Prefill
                && s.prompt.len() > s.prompt_cursor
                && s.pos >= 0
                && (s.pos as usize) < max_ctx
            {
                batch_overlay_id = Some(s.overlay_id);
                break;
            }
        }
    }
    let Some(target_overlay_id) = batch_overlay_id else {
        return GlimmerStepBatch {
            rows,
            overlay_id: 0,
        };
    };

    // Phase A: one decode row per Decode slot matching `target_overlay_id`.
    for s in slots {
        if s.state != GlimmerSlotState::Decode || s.overlay_id != target_overlay_id {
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

    // Phase B: chunked prefill for Prefill slots matching `target_overlay_id`.
    let chunk_cap = prefill_chunk.max(1).min(max_chunk_per_slot.max(1));
    let unread = |s: &GlimmerSlotRuntime| s.prompt.len().saturating_sub(s.prompt_cursor);
    let mut reading: Vec<&GlimmerSlotRuntime> = slots
        .iter()
        .filter(|s| {
            s.state == GlimmerSlotState::Prefill
                && s.overlay_id == target_overlay_id
                && unread(s) > 0
                && s.pos >= 0
                && (s.pos as usize) < max_ctx
        })
        .collect();
    reading.sort_by_key(|s| (unread(s), s.last_used_seq));
    // An active slot keeps the sequence number of its admission, so the lowest is the oldest.
    let oldest = reading.iter().copied().min_by_key(|s| s.last_used_seq);
    let share = (max_rows - rows.len()).div_ceil(OLDEST_PROMPT_SHARE);
    let mut reserved = oldest.map_or(0, |s| unread(s).min(chunk_cap).min(share));
    for s in reading {
        if oldest.is_some_and(|o| o.slot_id == s.slot_id) {
            reserved = 0;
        }
        let pos = s.pos;
        let ctx_left = max_ctx - pos as usize;
        let budget = max_rows.saturating_sub(rows.len() + reserved);
        let chunk = unread(s).min(chunk_cap).min(ctx_left).min(budget);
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
    GlimmerStepBatch {
        rows,
        overlay_id: target_overlay_id,
    }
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
                let loop_hit = tok >= 0 && s.loop_guard.push_and_check(tok as u32).is_some();
                let pos_now = s.pos;
                let gen_len = s.generated.len();
                let reason =
                    stop_reason_for(tok, stop, gen_len, s.max_new_tokens).or(if loop_hit {
                        Some(GlimmerStopReason::LoopGuard)
                    } else if pos_now as usize >= max_ctx {
                        Some(GlimmerStopReason::ContextLimit)
                    } else {
                        None
                    });
                if let Some(r) = reason {
                    s.state = GlimmerSlotState::Finished;
                    s.stop_reason = Some(r);
                    out.push(GlimmerSlotOutput {
                        slot: slot_id,
                        token: tok,
                        pos: row.pos,
                        finished: true,
                        stop_reason: Some(r),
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
                    if tok >= 0 {
                        let _ = s.loop_guard.push_and_check(tok as u32);
                    }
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
// DFlash-2 speculative step planning

#[derive(Debug, Default)]
struct Interleave {
    steps: usize, // zero selects the original planner
    chunk: usize,
    used: usize,
    decode: usize,
    prefill: usize,
}

impl Interleave {
    fn from_env() -> Self {
        let number = |key: &str, fallback: usize| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(fallback)
        };
        if number("BARBATOS_GLIMMER_INTERLEAVE_PREFILL", 0) != 1 {
            return Self::default();
        }
        Self {
            steps: number("BARBATOS_GLIMMER_INTERLEAVE_STEPS", 2).clamp(1, 16),
            chunk: number("BARBATOS_GLIMMER_INTERLEAVE_CHUNK", 512).max(1),
            ..Self::default()
        }
    }

    // Separate round robins: a normal turn carries every decoder and exactly
    // one prompt. Reserve its row even at scratch_rows == max_slots.
    fn normal(
        &mut self,
        slots: &[GlimmerSlotRuntime],
        rows: usize,
        chunk: usize,
        ctx: usize,
        headroom: usize,
    ) -> Option<GlimmerStepBatch> {
        self.used = 0;
        if self.steps == 0 || !slots.iter().any(|s| s.state == GlimmerSlotState::Decode) {
            return None;
        }
        let id = (0..slots.len())
            .map(|i| (self.prefill + i) % slots.len())
            .find(|&i| slots[i].state == GlimmerSlotState::Prefill)?;
        self.prefill = (id + 1) % slots.len();
        let mut batch = GlimmerStepBatch::default();
        for s in slots.iter().filter(|s| s.state == GlimmerSlotState::Decode) {
            batch
                .rows
                .extend(plan_step_batch(std::slice::from_ref(s), 1, 1, ctx).rows);
        }
        let budget = rows.saturating_sub(batch.len()).min(chunk).min(self.chunk);
        batch.rows.extend(
            plan_step_batch_with_max_chunk(&slots[id..=id], budget, chunk, ctx, headroom).rows,
        );
        Some(batch)
    }

    fn speculate(
        &mut self,
        slots: &[GlimmerSlotRuntime],
        lens: &[usize],
        ctx: usize,
        rows: usize,
        b: usize,
        k: usize,
        rate: f64,
        rings: usize,
    ) -> Option<Dflash2SpecPlan> {
        if self.used >= self.steps || !slots.iter().any(|s| s.state == GlimmerSlotState::Prefill) {
            return None;
        }
        let selected: Vec<_> = (0..slots.len())
            .map(|i| &slots[(self.decode + i) % slots.len()])
            .filter(|s| {
                s.state == GlimmerSlotState::Decode
                    && s.slot_id < rings
                    && s.pos > 0
                    && lens.get(s.slot_id) == Some(&(s.pos as usize))
                    && s.max_new_tokens.saturating_sub(s.generated.len()) >= 2
                    && s.pos as usize + 2 < ctx
            })
            .take(b.min(DF2_MAX_BATCH).min(rows / 2))
            .collect();
        let n = selected.len();
        let last = selected.last()?.slot_id;
        let mut draft_k = adaptive_draft_k(n, rate)
            .min(k)
            .min(DF2_MAX_DRAFT_K)
            .min(rows / n - 1);
        for s in &selected {
            draft_k = draft_k
                .min(s.max_new_tokens - s.generated.len() - 1)
                .min(ctx - s.pos as usize - 2);
        }
        if draft_k == 0 {
            return None;
        }
        self.used += 1;
        self.decode = (last + 1) % slots.len();
        Some(Dflash2SpecPlan {
            slots: selected.iter().map(|s| s.slot_id).collect(),
            positions: selected.iter().map(|s| s.pos).collect(),
            anchor_tokens: selected.iter().map(|s| s.next_token).collect(),
            draft_k,
            rows: n * (draft_k + 1),
        })
    }
}

// ---------------------------------------------------------------------------

/// A validated speculative decode plan over `slots` (all `Decode`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2SpecPlan {
    pub slots: Vec<usize>,
    pub draft_k: usize,
    /// Total verification rows `slots.len() * (draft_k + 1)`.
    pub rows: usize,
    pub anchor_tokens: Vec<i32>,
    pub positions: Vec<i32>,
}

/// Pure eligibility + plan builder for the DFlash-2 speculative fast path.
///
/// Returns `Some(plan)` only when *every* active slot is decoding greedily at
/// `pos >= 1`, its committed drafter length equals `pos`, it has at least two
/// tokens of budget left, the whole verify batch fits `max_rows` (and every
/// verify row is sampled, so callers should pass `min(scratch.max_rows,
/// scratch.max_slots)`), and `adaptive_draft_k` yields `k >= 1`.
///
/// `committed_lens` is indexed by slot id (`df2.committed_len(slot)`).
///
/// `ring_slots` is the number of DFlash-2 context rings. Slots with
/// `slot_id >= ring_slots` always run normal non-speculative target decode, so
/// if any active decode slot is outside the ring the whole step falls back to
/// [`GlimmerExecutor::step_normal`] (clean skip, zero drafter work).
///
/// `draft_k` is clamped to `floor(max_rows / n) - 1` before the zero check, so
/// tight row budgets shorten the draft instead of disabling speculation.
#[allow(clippy::too_many_arguments)]
pub fn can_speculate_batch(
    dflash2_loaded: bool,
    slots: &[GlimmerSlotRuntime],
    committed_lens: &[usize],
    max_ctx: usize,
    max_rows: usize,
    max_b: usize,
    max_k: usize,
    accept_rate: f64,
    ring_slots: usize,
) -> Option<Dflash2SpecPlan> {
    if !dflash2_loaded
        || slots.is_empty()
        || max_ctx == 0
        || max_rows == 0
        || max_b == 0
        || max_k == 0
        || ring_slots == 0
    {
        return None;
    }
    let max_b = max_b.min(DF2_MAX_BATCH);
    let max_k = max_k.min(DF2_MAX_DRAFT_K);

    let mut decode: Vec<&GlimmerSlotRuntime> = Vec::new();
    for s in slots {
        match s.state {
            GlimmerSlotState::Prefill => return None,
            GlimmerSlotState::Decode => {
                // Slots beyond the drafter's context rings or running a dense
                // LoRA overlay (`overlay_id != 0`) run normal target decode.
                if s.slot_id >= ring_slots || s.overlay_id != 0 {
                    return None;
                }
                decode.push(s);
            }
            GlimmerSlotState::Free | GlimmerSlotState::Finished => {}
        }
    }
    let n = decode.len();
    if n == 0 || n > max_b {
        return None;
    }

    let mut min_remaining = usize::MAX;
    for s in &decode {
        // Both greedy and sampled (temperature > 0 / top_p / top_k / penalties)
        // slots are eligible: sampled verification uses exact lossless independent-sample
        // coupling (draw y_j ~ p_target_j on GPU; accept d_j iff y_j == d_j, else emit y_j).
        if s.pos < 1 {
            return None;
        }
        let pos = s.pos as usize;
        let committed = committed_lens.get(s.slot_id).copied()?;
        if committed != pos {
            return None;
        }
        let remaining = s.max_new_tokens.saturating_sub(s.generated.len());
        if remaining < 2 {
            return None;
        }
        min_remaining = min_remaining.min(remaining);
    }

    let row_cap_k = (max_rows / n).saturating_sub(1);
    let draft_k = adaptive_draft_k(n, accept_rate)
        .min(max_k)
        .min(min_remaining - 1)
        .min(row_cap_k);
    if draft_k == 0 {
        return None;
    }
    // Every verify row must terminate inside max_ctx.
    for s in &decode {
        let end = s.pos as i64 + draft_k as i64 + 1;
        if end >= max_ctx as i64 {
            return None;
        }
    }
    let rows = n * (draft_k + 1);
    debug_assert!(rows <= max_rows);

    Some(Dflash2SpecPlan {
        slots: decode.iter().map(|s| s.slot_id).collect(),
        draft_k,
        rows,
        anchor_tokens: decode.iter().map(|s| s.next_token).collect(),
        positions: decode.iter().map(|s| s.pos).collect(),
    })
}

/// Result of applying one slot's greedy verification within a speculative batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dflash2SpecVerdict {
    /// Tokens actually emitted (truncated at the first stop token).
    pub emitted: Vec<i32>,
    /// Number of proposed drafts that matched the target argmax.
    pub n_accepted: usize,
    /// Number of valid tap/KV rows `0..n_commit` produced by this slot.
    pub n_commit: usize,
    /// New slot position (`pos_i + n_commit`); equals the drafter's committed length.
    pub new_pos: i32,
    pub finished: bool,
    pub stop_reason: Option<GlimmerStopReason>,
}

/// Apply a slot's greedy speculative verification, truncating at the first
/// stop token (`<|eot|>` / extra stop / `max_new_tokens` / context limit).
///
/// Position invariant: with `n_accepted` accepted drafts, rows
/// `0..=n_accepted` (i.e. `n_accepted + 1` rows, starting with the anchor row)
/// wrote valid target KV/taps at positions `pos_i..=pos_i + n_accepted`, and
/// the emitted bonus/correction token becomes the next step's `next_token`
/// fed at `new_pos = pos_i + n_accepted + 1`. On an early stop at emitted
/// index `m`, only rows `0..=m` are committed and `new_pos = pos_i + m + 1`.
pub fn apply_speculative_verdict(
    slot: &mut GlimmerSlotRuntime,
    pos_i: i32,
    draft_tokens: &[i32],
    verify_argmax: &[i32],
    stop: &GlimmerStopConfig,
    max_ctx: usize,
) -> Result<Dflash2SpecVerdict> {
    let (emitted, n_accepted) = verify_drafts_greedy(draft_tokens, verify_argmax);
    if emitted.is_empty() {
        bail!(
            "glimmer dflash2 speculative verify: malformed drafts/argmax for slot {}",
            slot.slot_id
        );
    }
    let mut kept = 0usize;
    let mut stop_reason: Option<GlimmerStopReason> = None;
    for (m, &tok) in emitted.iter().enumerate() {
        slot.generated.push(tok);
        slot.next_token = tok;
        let loop_hit = tok >= 0 && slot.loop_guard.push_and_check(tok as u32).is_some();
        let next_pos = pos_i + m as i32 + 1;
        let gen_len = slot.generated.len();
        let mut reason = stop_reason_for(tok, stop, gen_len, slot.max_new_tokens);
        if reason.is_none() && loop_hit {
            reason = Some(GlimmerStopReason::LoopGuard);
        }
        if reason.is_none() && next_pos >= 0 && next_pos as usize >= max_ctx {
            reason = Some(GlimmerStopReason::ContextLimit);
        }
        kept = m + 1;
        if let Some(r) = reason {
            stop_reason = Some(r);
            break;
        }
    }
    let emitted = emitted[..kept].to_vec();
    let new_pos = pos_i + kept as i32;
    slot.pos = new_pos;
    if let Some(r) = stop_reason {
        slot.state = GlimmerSlotState::Finished;
        slot.stop_reason = Some(r);
    } else {
        slot.state = GlimmerSlotState::Decode;
        slot.stop_reason = None;
    }
    Ok(Dflash2SpecVerdict {
        emitted,
        n_accepted,
        n_commit: kept,
        new_pos,
        finished: stop_reason.is_some(),
        stop_reason,
    })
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
    pub use_seq: u64,
}

impl GlimmerSlotPool {
    pub fn new(max_slots: usize, max_ctx: usize) -> Self {
        let slots = (0..max_slots).map(GlimmerSlotRuntime::new).collect();
        Self {
            slots,
            max_slots,
            max_ctx,
            use_seq: 0,
        }
    }

    /// Mark `slot` as most-recently-used for LRU recycling of `Finished` slots.
    pub fn touch(&mut self, slot: usize) {
        self.use_seq = self.use_seq.wrapping_add(1);
        if let Some(s) = self.slots.get_mut(slot) {
            s.last_used_seq = self.use_seq;
        }
    }

    /// Lowest `Free` slot id, or the least-recently-used `Finished` slot when
    /// no free slots remain (tie-breaking by lowest slot id).
    pub fn free_slot(&self) -> Option<usize> {
        if let Some(s) = self
            .slots
            .iter()
            .find(|s| s.state == GlimmerSlotState::Free)
        {
            return Some(s.slot_id);
        }
        // Recycle the least-recently-used finished slot when the pool is full.
        self.slots
            .iter()
            .filter(|s| s.state == GlimmerSlotState::Finished)
            .min_by_key(|s| (s.last_used_seq, s.slot_id))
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
        self.admit_at_with_vision(slot, prompt, sampling, max_new_tokens, start_pos, None)
    }

    /// Admit a session with optional vision embeddings. Vision prompts must
    /// start at position 0 (prefix KV reuse is disabled for them because
    /// different images share identical 200092 token ids).
    pub fn admit_at_with_vision(
        &mut self,
        slot: usize,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        start_pos: usize,
        vision: Option<GlimmerVisionEmbeddings>,
    ) -> Result<()> {
        self.admit_at_with_vision_and_overlay(
            slot,
            prompt,
            sampling,
            max_new_tokens,
            start_pos,
            vision,
            0,
            None,
        )
    }

    /// Admit a session with optional vision embeddings and an explicit dense LoRA `overlay_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_at_with_vision_and_overlay(
        &mut self,
        slot: usize,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        start_pos: usize,
        vision: Option<GlimmerVisionEmbeddings>,
        overlay_id: u64,
        overlay_handle: Option<Arc<DenseOverlayHandle>>,
    ) -> Result<()> {
        if slot >= self.max_slots {
            bail!(
                "GlimmerSlotPool: slot {slot} out of range {}",
                self.max_slots
            );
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
        if overlay_id != 0 {
            if let Some(ref h) = overlay_handle {
                if h.id() != overlay_id {
                    bail!(
                        "GlimmerSlotPool: overlay handle id {} != requested overlay_id {overlay_id}",
                        h.id()
                    );
                }
            }
        }
        // Vision prompts may reuse a prefix when `find_prefix_match_bounded_vision`
        // verified that every `<|patch|>` token in `0..start_pos` has a bit-identical
        // vision embedding hash in the donor slot.
        let vision_row_map = validate_vision_prompt(prompt, vision.as_ref())?;
        let s = &mut self.slots[slot];
        if matches!(
            s.state,
            GlimmerSlotState::Prefill | GlimmerSlotState::Decode
        ) {
            bail!("GlimmerSlotPool: slot {slot} is already active");
        }
        s.reset();
        s.slot_id = slot;
        s.overlay_id = overlay_id;
        s.overlay_handle = overlay_handle;
        s.prompt = prompt.to_vec();
        s.prompt_cursor = start_pos;
        s.pos = start_pos as i32;
        s.state = GlimmerSlotState::Prefill;
        s.sampling = sampling;
        s.max_new_tokens = max_new_tokens;
        s.prefix_hash = prefix_hash_with_overlay(overlay_id, prompt);
        s.vision_embeddings = vision;
        s.vision_row_map = vision_row_map;
        self.touch(slot);
        Ok(())
    }

    /// Admit a session in the first free slot.
    pub fn admit(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
    ) -> Result<usize> {
        let slot = self.free_slot().ok_or_else(|| {
            anyhow!(
                "GlimmerSlotPool: no free slots (max_slots={})",
                self.max_slots
            )
        })?;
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
        let mut finished_now = false;
        if let Some(s) = self.slots.get_mut(slot) {
            if s.is_active() {
                s.state = GlimmerSlotState::Finished;
                s.stop_reason = Some(reason);
                finished_now = true;
            }
        }
        if finished_now {
            self.touch(slot);
        }
    }

    /// Find the slot with the longest reusable prefix for `prompt`.
    ///
    /// Only slots that actually have valid KV for their sequence
    /// (`Decode` / `Finished`) are considered. Donor tokens are the donor's
    /// valid KV contents: `prompt` followed by the `generated` tokens already
    /// committed to KV (`kv_tokens()`), so multi-turn conversations reuse the
    /// whole assistant turn, not just the first prompt.
    pub fn find_prefix_match(
        &self,
        prompt: &[i32],
        exclude_slot: Option<usize>,
        min_len: usize,
    ) -> Option<GlimmerPrefixMatch> {
        self.find_prefix_match_bounded(prompt, exclude_slot, min_len, 0, usize::MAX)
    }

    /// True when a turn should wait a moment instead of starting now: another slot is still
    /// reading a prompt that starts with the same tokens, and once that slot has read them
    /// this turn can copy them instead of computing them again.
    ///
    /// The shared part must be `min_gain` tokens longer than what a finished slot offers
    /// right now. Only a slot whose ring will still hold the window before the shared part
    /// counts, so the wait ends in a prefix that [`find_prefix_match_bounded`] accepts. A slot
    /// stops counting the moment it leaves `Prefill`, so no turn waits on a prompt that
    /// nobody is reading. Slots with images or a LoRA overlay are left out.
    pub fn should_wait_for_shared_prefill(
        &self,
        prompt: &[i32],
        min_gain: usize,
        sliding_window: usize,
        swa_cap: usize,
    ) -> bool {
        // The last prompt token is always computed, as in `find_prefix_match`.
        let limit = prompt.len().saturating_sub(1);
        let mut best = 0usize;
        for s in &self.slots {
            if s.state != GlimmerSlotState::Prefill
                || s.overlay_id != 0
                || s.vision_embeddings.is_some()
            {
                continue;
            }
            let shared = common_prefix_len(&s.prompt, prompt).min(limit);
            if shared < min_gain.max(1) || shared <= best {
                continue;
            }
            // `ring_start` as it will be once the slot has read its whole prompt.
            let written = s.prompt.len() + DF2_MAX_DRAFT_K;
            let ring_start = s.window_from.max(written.saturating_sub(swa_cap));
            if swa_cap > 0 && ring_start > shared.saturating_sub(sliding_window) {
                continue;
            }
            best = shared;
        }
        if best == 0 {
            return false;
        }
        let now = self
            .find_prefix_match_bounded(
                prompt,
                None,
                GLIMMER_MIN_PREFIX_REUSE,
                sliding_window,
                swa_cap,
            )
            .map_or(0, |m| m.matched_len);
        best >= now.saturating_add(min_gain)
    }

    /// Like [`find_prefix_match`], but also rejects a donor whose sliding-window
    /// ring no longer holds, or never held, the end of the matched prefix.
    ///
    /// The target's SWA attention at `matched_len` needs positions
    /// `[matched_len - sliding_window, matched_len)`, so reuse is safe iff
    /// `donor.ring_start(swa_cap) <= matched_len - sliding_window`.
    pub fn find_prefix_match_bounded(
        &self,
        prompt: &[i32],
        exclude_slot: Option<usize>,
        min_len: usize,
        sliding_window: usize,
        swa_cap: usize,
    ) -> Option<GlimmerPrefixMatch> {
        self.find_prefix_match_bounded_vision(
            prompt,
            None,
            exclude_slot,
            min_len,
            sliding_window,
            swa_cap,
        )
    }

    /// Hash-verified prefix match supporting both text-only and multimodal
    /// (vision) prompts: `<|patch|>` (200092) tokens only match when both
    /// donor and target have bit-identical per-row vision embedding hashes.
    pub fn find_prefix_match_bounded_vision(
        &self,
        prompt: &[i32],
        dst_vision: Option<&GlimmerVisionEmbeddings>,
        exclude_slot: Option<usize>,
        min_len: usize,
        sliding_window: usize,
        swa_cap: usize,
    ) -> Option<GlimmerPrefixMatch> {
        self.find_prefix_match_bounded_vision_df2(
            prompt,
            dst_vision,
            exclude_slot,
            min_len,
            sliding_window,
            swa_cap,
            None,
        )
    }

    /// DFlash-2-aware hash-verified prefix match.
    ///
    /// When `df2_state` is `Some((slot_committed, ring_cap, df2_window))`,
    /// prefers donors whose drafter ring is intact at `matched_len`, and only
    /// falls back to an unsynced donor if it saves at least
    /// [`GLIMMER_DF2_UNSYNCED_REUSE_MIN`] additional prefill tokens over the
    /// best synced donor (preventing `< 2K` template-header stubs from
    /// disabling DFlash-2 and cascading unsynced state across turns).
    #[allow(clippy::too_many_arguments)]
    pub fn find_prefix_match_bounded_vision_df2(
        &self,
        prompt: &[i32],
        dst_vision: Option<&GlimmerVisionEmbeddings>,
        exclude_slot: Option<usize>,
        min_len: usize,
        sliding_window: usize,
        swa_cap: usize,
        df2_state: Option<(&[usize], usize, usize)>,
    ) -> Option<GlimmerPrefixMatch> {
        self.find_prefix_match_bounded_vision_df2_overlay(
            prompt,
            dst_vision,
            exclude_slot,
            min_len,
            sliding_window,
            swa_cap,
            df2_state,
            0,
        )
    }

    /// Overlay-isolated, DFlash-2-aware hash-verified prefix match.
    ///
    /// Strictly gates candidate donors on `donor.overlay_id == req_overlay_id` so
    /// base (`0`) and LoRA (`!= 0`) KV prefixes never cross-pollinate.
    #[allow(clippy::too_many_arguments)]
    pub fn find_prefix_match_bounded_vision_df2_overlay(
        &self,
        prompt: &[i32],
        dst_vision: Option<&GlimmerVisionEmbeddings>,
        exclude_slot: Option<usize>,
        min_len: usize,
        sliding_window: usize,
        swa_cap: usize,
        df2_state: Option<(&[usize], usize, usize)>,
        req_overlay_id: u64,
    ) -> Option<GlimmerPrefixMatch> {
        const IMG_TOK: i32 = GLIMMER_IMAGE_TOKEN_ID as i32;
        let mut best_any: Option<GlimmerPrefixMatch> = None;
        let mut best_synced: Option<GlimmerPrefixMatch> = None;
        for s in &self.slots {
            if Some(s.slot_id) == exclude_slot {
                continue;
            }
            if s.overlay_id != req_overlay_id {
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
            let src_vis = s.vision_embeddings.as_ref();
            let max_cmp = src.len().min(prompt.len());
            let mut lcp = 0usize;
            if src_vis.is_none() && dst_vision.is_none() {
                lcp = common_prefix_len(&src, prompt);
            } else {
                let mut img_row = 0usize;
                while lcp < max_cmp && src[lcp] == prompt[lcp] {
                    if src[lcp] == IMG_TOK {
                        let sh = src_vis.and_then(|v| v.row_hash(img_row));
                        let dh = dst_vision.and_then(|v| v.row_hash(img_row));
                        if sh.is_none() || sh != dh {
                            break;
                        }
                        img_row += 1;
                    }
                    lcp += 1;
                }
            }
            // Never reuse the very last prompt token's position: the new slot
            // must feed >= 1 token to produce its first logits.
            let mut capped = lcp.min(prompt.len().saturating_sub(1));
            if capped < min_len {
                continue;
            }
            // Donor SWA ring guard: the target's live window must be intact in
            // the donor's ring.
            if swa_cap > 0 && s.ring_start(swa_cap) > capped.saturating_sub(sliding_window) {
                let Some(p) = s.checkpoint.filter(|&p| p >= min_len && p <= capped) else {
                    continue;
                };
                capped = p;
            }
            let cand = GlimmerPrefixMatch {
                slot: s.slot_id,
                matched_len: capped,
            };
            if best_any.is_none_or(|b| capped > b.matched_len) {
                best_any = Some(cand);
            }
            if checkpoint::needs_restore(s, capped, sliding_window, swa_cap) {
                continue; // A target snapshot never certifies drafter state.
            }
            if let Some((committed, ring_cap, df2_win)) = df2_state {
                if s.slot_id < committed.len()
                    && df2_ring_intact(committed[s.slot_id], capped, ring_cap, df2_win)
                    && best_synced.is_none_or(|b| capped > b.matched_len)
                {
                    best_synced = Some(cand);
                }
            }
        }
        if df2_state.is_none() {
            return best_any;
        }
        match (best_synced, best_any) {
            (Some(bs), Some(ba)) => {
                if ba.matched_len
                    >= bs
                        .matched_len
                        .saturating_add(GLIMMER_DF2_UNSYNCED_REUSE_MIN)
                {
                    Some(ba)
                } else {
                    Some(bs)
                }
            }
            (None, Some(ba)) => {
                if ba.matched_len >= GLIMMER_DF2_UNSYNCED_REUSE_MIN {
                    Some(ba)
                } else {
                    None
                }
            }
            (Some(bs), None) => Some(bs),
            (None, None) => None,
        }
    }

    /// The `window_from` of a turn in `slot` that continues the first `start_pos` tokens of
    /// `donor`. Copying to another slot and restoring a checkpoint both bring one window
    /// along. Without either, the slot keeps what its ring still holds.
    pub fn window_from(
        &self,
        donor: usize,
        slot: usize,
        start_pos: usize,
        sliding_window: usize,
        swa_cap: usize,
    ) -> usize {
        let one_window = start_pos.saturating_sub(sliding_window);
        if donor == slot {
            one_window.min(self.slots[slot].ring_start(swa_cap))
        } else {
            one_window
        }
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

    /// Plan a step with a per-slot consecutive-row cap (SWA ring safety).
    pub fn plan_with_max_chunk(
        &self,
        max_rows: usize,
        prefill_chunk: usize,
        max_chunk_per_slot: usize,
    ) -> GlimmerStepBatch {
        plan_step_batch_with_max_chunk(
            &self.slots,
            max_rows,
            prefill_chunk,
            self.max_ctx,
            max_chunk_per_slot,
        )
    }
}

// ---------------------------------------------------------------------------
// Admit prefix-reuse planning (zero-copy self-reuse)
// ---------------------------------------------------------------------------

/// Decision of which slot admits a new session and how much KV is reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerPrefixDecision {
    pub slot: usize,
    pub donor: Option<GlimmerPrefixMatch>,
    pub start_pos: usize,
}

impl GlimmerPrefixDecision {
    /// True when the donor IS the admitted slot: target KV is reused in place
    /// (zero bytes copied), and a DFlash-2 ring can be reused the same way.
    #[inline]
    pub fn zero_copy(&self) -> bool {
        self.donor.is_some_and(|d| d.slot == self.slot)
    }
}

/// Pure admit planner: choose the target slot and the best reusable prefix.
///
/// * With a loaded drafter, low concurrency prefers slots inside
///   `0..ring_slots` so requests stay speculatable.
/// * When the longest-prefix donor is a `Finished` slot that is also a valid
///   target (no drafter, or inside its rings), the donor slot itself is
///   admitted -> zero-copy self-reuse of its KV (and drafter ring).
/// * Active (`Decode`) donors are copied into a free slot instead.
/// * Vision prompts never reuse a prefix and vision slots never donate.
#[allow(clippy::too_many_arguments)]
pub fn plan_prefix_admit(
    pool: &GlimmerSlotPool,
    prompt: &[i32],
    has_vision: bool,
    reuse_prefix: bool,
    dflash2_ring_slots: Option<usize>,
    sliding_window: usize,
    swa_cap: usize,
    min_prefix: usize,
) -> Result<GlimmerPrefixDecision> {
    plan_prefix_admit_vision(
        pool,
        prompt,
        None,
        !has_vision && reuse_prefix,
        dflash2_ring_slots,
        sliding_window,
        swa_cap,
        min_prefix,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_prefix_admit_vision(
    pool: &GlimmerSlotPool,
    prompt: &[i32],
    dst_vision: Option<&GlimmerVisionEmbeddings>,
    reuse_prefix: bool,
    dflash2_ring_slots: Option<usize>,
    sliding_window: usize,
    swa_cap: usize,
    min_prefix: usize,
) -> Result<GlimmerPrefixDecision> {
    plan_prefix_admit_vision_df2(
        pool,
        prompt,
        dst_vision,
        reuse_prefix,
        dflash2_ring_slots,
        None,
        sliding_window,
        swa_cap,
        min_prefix,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_prefix_admit_vision_df2(
    pool: &GlimmerSlotPool,
    prompt: &[i32],
    dst_vision: Option<&GlimmerVisionEmbeddings>,
    reuse_prefix: bool,
    dflash2_ring_slots: Option<usize>,
    df2_state: Option<(&[usize], usize, usize)>,
    sliding_window: usize,
    swa_cap: usize,
    min_prefix: usize,
) -> Result<GlimmerPrefixDecision> {
    plan_prefix_admit_vision_df2_overlay(
        pool,
        prompt,
        dst_vision,
        reuse_prefix,
        dflash2_ring_slots,
        df2_state,
        sliding_window,
        swa_cap,
        min_prefix,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_prefix_admit_vision_df2_overlay(
    pool: &GlimmerSlotPool,
    prompt: &[i32],
    dst_vision: Option<&GlimmerVisionEmbeddings>,
    reuse_prefix: bool,
    dflash2_ring_slots: Option<usize>,
    df2_state: Option<(&[usize], usize, usize)>,
    sliding_window: usize,
    swa_cap: usize,
    min_prefix: usize,
    req_overlay_id: u64,
) -> Result<GlimmerPrefixDecision> {
    if prompt.is_empty() {
        bail!("GlimmerSlotPool: cannot admit an empty prompt");
    }
    let dflash2_loaded = dflash2_ring_slots.is_some();
    let ring_slots = dflash2_ring_slots.unwrap_or(0).min(pool.slots.len());
    // Only apply DFlash-2 donor hygiene when this turn can land in a ring-backed
    // slot; overflow turns (`active >= ring_slots`) run non-speculatively anyway.
    let target_wants_df2 =
        req_overlay_id == 0 && ring_slots > 0 && pool.stats().active < ring_slots;
    let effective_df2 = if target_wants_df2 { df2_state } else { None };
    let donor = if reuse_prefix && prompt.len() > min_prefix + 1 {
        pool.find_prefix_match_bounded_vision_df2_overlay(
            prompt,
            dst_vision,
            None,
            min_prefix,
            sliding_window,
            swa_cap,
            effective_df2,
            req_overlay_id,
        )
    } else {
        None
    };
    if let Some(m) = donor {
        let donor_finished = pool
            .slots
            .get(m.slot)
            .map(|s| s.state == GlimmerSlotState::Finished)
            .unwrap_or(false);
        if donor_finished && (!dflash2_loaded || m.slot < ring_slots) {
            return Ok(GlimmerPrefixDecision {
                slot: m.slot,
                donor: Some(m),
                start_pos: m.matched_len,
            });
        }
    }
    let slot = if ring_slots > 0 && pool.stats().active < ring_slots {
        pool.slots[..ring_slots]
            .iter()
            .find(|s| s.state == GlimmerSlotState::Free)
            .or_else(|| {
                pool.slots[..ring_slots]
                    .iter()
                    .filter(|s| s.state == GlimmerSlotState::Finished)
                    .min_by_key(|s| (s.last_used_seq, s.slot_id))
            })
            .map(|s| s.slot_id)
            .or_else(|| pool.free_slot())
    } else {
        pool.free_slot()
    }
    .ok_or_else(|| {
        anyhow!(
            "GlimmerExecutor: no free slots (max_slots={})",
            pool.max_slots
        )
    })?;
    Ok(GlimmerPrefixDecision {
        slot,
        donor,
        start_pos: donor.map_or(0, |d| d.matched_len),
    })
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
    /// Optional DFlash-2 sidecar pack; `None` falls back to
    /// `BARBATOS_GLIMMER_DFLASH2` at [`GlimmerExecutor::new`].
    pub dflash2_path: Option<PathBuf>,
    /// Maximum speculative draft length (`1..=15`, default 8).
    pub dflash2_max_k: usize,
    /// Map global KV memory as chats grow (`BARBATOS_GLIMMER_PAGED_KV`).
    pub paged_kv: bool,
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
            dflash2_path: None,
            dflash2_max_k: dflash2_max_k_from_env(),
            paged_kv: paged_kv_from_env(),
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
        want.clamp(1, GLIMMER_MAX_ROWS)
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_slots == 0 || self.max_slots > GLIMMER_EXECUTOR_MAX_SLOTS {
            bail!(
                "GlimmerExecutorConfig: max_slots {} out of 1..={GLIMMER_EXECUTOR_MAX_SLOTS}",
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
    /// Slots whose turn ended before this step, because no GPU memory was left for more tokens.
    pub starved: Vec<usize>,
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
    /// Optional DFlash-2 speculative drafter (`None` = plain decode).
    pub dflash2: Option<GlimmerDflash2Runtime>,
    /// Hard cap on speculative decode batch size (`1..=32`).
    pub dflash2_max_b: usize,
    /// Total draft tokens proposed by speculative steps.
    pub dflash2_proposed: u64,
    /// Total draft tokens accepted by greedy verification.
    pub dflash2_accepted: u64,
    /// Number of speculative decode steps executed.
    pub dflash2_steps: u64,
    interleave: Interleave,
    pub interleaved_spec_steps: u64,
    pub interleaved_prefill_steps: u64,
    /// Per-slot flag: true when the drafter context ring exactly matches the
    /// slot's `pos`. Slots without a ring, LoRA turns and rings that lost their
    /// place clear this flag; `can_speculate_batch` then drafts for nobody
    /// until that turn ends.
    pub slot_df2_synced: Vec<bool>,
    /// Live `BARBRSI3` dense LoRA overlay registry (`overlay_id = 0` is base).
    pub overlay_registry: Arc<DenseOverlayRegistry>,
    checkpoints: checkpoint::Store,
    /// Bytes that starting another chat must leave free (`BARBATOS_GLIMMER_KV_MIN_FREE_MIB`).
    kv_min_free: u64,
    /// Finished chats whose cache was given up to free GPU memory.
    kv_reclaimed_chats: u64,
}

impl GlimmerExecutor {
    /// Load weights, allocate the KV pool + scratch and size the slot pool.
    ///
    /// When `config.dflash2_path` is `None`, `BARBATOS_GLIMMER_DFLASH2` is
    /// consulted. Binding a DFlash-2 sidecar forces `capture_taps = true`,
    /// allocates the tap buffer, disables KV prefix reuse on admit, and loads
    /// the 81-tensor drafter pack bound to the target embedding / LM head.
    pub fn new(
        pack: &BasaltContainer,
        config: GlimmerExecutorConfig,
        stream: CudaStream,
    ) -> Result<Self> {
        Self::new_with_overlay_registry(pack, config, stream, Arc::new(DenseOverlayRegistry::new()))
    }

    pub fn new_with_overlay_registry(
        pack: &BasaltContainer,
        mut config: GlimmerExecutorConfig,
        stream: CudaStream,
        overlay_registry: Arc<DenseOverlayRegistry>,
    ) -> Result<Self> {
        let resolved_dflash2_path = config.dflash2_path.clone().or_else(dflash2_path_from_env);
        config.dflash2_path = resolved_dflash2_path.clone();
        config.dflash2_max_k = config.dflash2_max_k.clamp(1, DF2_MAX_DRAFT_K);
        let dflash2_max_b = dflash2_max_b_from_env();
        if resolved_dflash2_path.is_some() {
            config.capture_taps = true;
        }
        config.validate()?;
        let geom = super::weights::glimmer_geometry_from_pack(pack)?;
        let wcfg = GlimmerWeightsConfig {
            ablation_enabled: config.ablation_enabled,
            fuse_projections: config.fuse_projections,
        };
        let weights = GlimmerWeights::load(pack, &wcfg, &stream)?;
        let max_rows = config.scratch_rows();
        let kv_cfg = GlimmerKvPoolConfig::new(config.max_slots, config.max_ctx, max_rows)
            .with_format(config.kv_format);
        let layout = GlimmerKvLayout::compute(&geom, &kv_cfg)?;
        let kv_pool = if config.paged_kv {
            GlimmerKvPoolGpu::new_paged(layout, &stream)?
        } else {
            GlimmerKvPoolGpu::new(layout, &stream)?
        };
        // Verification rows are all sampled, so a DFlash-2 server needs logits
        // for up to 128 sample rows even when it has only 32 sessions.
        let max_sample_rows = if resolved_dflash2_path.is_some() {
            config.max_slots.max(GLIMMER_DFLASH2_MIN_SAMPLE_ROWS)
        } else {
            config.max_slots
        };
        let mut scratch = GlimmerScratch::alloc(
            &geom,
            kv_pool.max_slots,
            max_rows,
            config.max_slots,
            max_sample_rows,
            &stream,
        )?;
        if config.capture_taps {
            scratch.ensure_taps()?;
        }
        let dflash2 = match resolved_dflash2_path.as_ref() {
            Some(path) => {
                let ring_slots = dflash2_ring_slots_from_env(config.max_slots, dflash2_max_b);
                Some(
                    GlimmerDflash2Runtime::load(path, &weights, ring_slots, &stream).with_context(
                        || format!("loading glimmer dflash2 pack {}", path.display()),
                    )?,
                )
            }
            None => None,
        };
        let stop = GlimmerStopConfig::from_geometry(&geom);
        let pool = GlimmerSlotPool::new(config.max_slots, config.max_ctx);
        let slot_df2_synced = vec![true; config.max_slots];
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
            dflash2,
            dflash2_max_b,
            dflash2_proposed: 0,
            dflash2_accepted: 0,
            dflash2_steps: 0,
            interleave: Interleave::from_env(),
            interleaved_spec_steps: 0,
            interleaved_prefill_steps: 0,
            slot_df2_synced,
            overlay_registry,
            checkpoints: checkpoint::Store::new(),
            kv_min_free: paging::min_free_from_env(),
            kv_reclaimed_chats: 0,
        })
    }

    pub fn overlay_registry(&self) -> &Arc<DenseOverlayRegistry> {
        &self.overlay_registry
    }

    pub fn geometry(&self) -> &GlimmerGeometry {
        &self.weights.geometry
    }

    pub fn pool_stats(&self) -> GlimmerPoolStats {
        self.pool.stats()
    }

    /// True when a DFlash-2 drafter sidecar is loaded and speculative decode is available.
    #[inline]
    pub fn dflash2_loaded(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Overall greedy acceptance rate (`accepted / proposed`), 0.0 before any drafts.
    #[inline]
    pub fn dflash2_accept_rate(&self) -> f64 {
        if self.dflash2_proposed == 0 {
            0.0
        } else {
            self.dflash2_accepted as f64 / self.dflash2_proposed as f64
        }
    }

    /// Telemetry triple `(steps, accepted_drafts, proposed_drafts)`.
    #[inline]
    pub fn dflash2_stats(&self) -> (u64, u64, u64) {
        (
            self.dflash2_steps,
            self.dflash2_accepted,
            self.dflash2_proposed,
        )
    }

    /// Rolling acceptance rate fed to [`adaptive_draft_k`]: optimistic `1.0`
    /// before any proposals, clamped to `0.25..=1.0` so backoff never disables
    /// speculation permanently.
    fn dflash2_rolling_accept_rate(&self) -> f64 {
        if self.dflash2_proposed == 0 {
            1.0
        } else {
            (self.dflash2_accepted as f64 / self.dflash2_proposed as f64).clamp(0.25, 1.0)
        }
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
        self.admit_with_vision(prompt, sampling, max_new_tokens, None)
    }

    /// Admit a session with optional vision embeddings for the prompt's
    /// `<|patch|>` (200092) positions.
    ///
    /// Vision rows are validated exactly against the token stream on admit
    /// (hard error on any mismatch), and prefix KV reuse is disabled for the
    /// slot because different images share identical 200092 token ids.
    pub fn admit_with_vision(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        vision: Option<GlimmerVisionEmbeddings>,
    ) -> Result<usize> {
        self.admit_with_vision_and_overlay(prompt, sampling, max_new_tokens, vision, 0)
    }

    pub fn admit_request(&mut self, req: GlimmerSlotRequest) -> Result<usize> {
        self.admit_with_vision_and_overlay(
            &req.prompt,
            req.sampling,
            req.max_new_tokens,
            req.vision,
            req.overlay_id,
        )
    }

    pub fn submit_continuation(
        &mut self,
        donor_slot: usize,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        vision: Option<GlimmerVisionEmbeddings>,
        req_overlay_id: u64,
    ) -> Result<usize> {
        if let Some(donor) = self.pool.slots.get(donor_slot) {
            if donor.overlay_id != req_overlay_id {
                bail!(
                    "submit_continuation: donor slot {donor_slot} overlay_id {} != request overlay_id {req_overlay_id}",
                    donor.overlay_id
                );
            }
        }
        self.admit_with_vision_and_overlay(prompt, sampling, max_new_tokens, vision, req_overlay_id)
    }

    /// Whether a text-only turn on the base model should wait for a slot that is still
    /// reading the start of the same prompt. See
    /// [`GlimmerSlotPool::should_wait_for_shared_prefill`].
    pub fn should_wait_for_shared_prefill(&self, prompt: &[i32], min_gain: usize) -> bool {
        self.config.reuse_prefix
            && self.pool.should_wait_for_shared_prefill(
                prompt,
                min_gain,
                self.weights.geometry.sliding_window,
                self.kv_pool.swa_cap,
            )
    }

    pub fn admit_with_vision_and_overlay(
        &mut self,
        prompt: &[i32],
        sampling: GlimmerSamplingParams,
        max_new_tokens: usize,
        vision: Option<GlimmerVisionEmbeddings>,
        overlay_id: u64,
    ) -> Result<usize> {
        let overlay_handle = if overlay_id == 0 {
            None
        } else {
            let h = self
                .overlay_registry
                .get_by_id(overlay_id)
                .ok_or_else(|| anyhow!("unknown dense LoRA overlay_id {overlay_id}"))?;
            let g = &self.weights.geometry;
            h.validate_against_dims(
                g.n_layers,
                g.n_embd,
                g.q_dim(),
                g.kv_dim(),
                g.n_ff,
                super::scratch::GLIMMER_MAX_LORA_RANK,
            )?;
            Some(h)
        };
        let has_vision = vision.is_some();
        if let Some(v) = vision.as_ref() {
            let n_embd = self.weights.geometry.n_embd;
            if v.hidden() != n_embd {
                bail!(
                    "glimmer vision: vision row width {} != LM embedding width {n_embd}",
                    v.hidden()
                );
            }
        }
        // Validate the prompt/embeddings pairing before touching any slot/KV.
        validate_vision_prompt(prompt, vision.as_ref())?;
        if prompt.len() > self.config.max_ctx {
            bail!(
                "glimmer admit: prompt length {} exceeds max_ctx {}",
                prompt.len(),
                self.config.max_ctx
            );
        }
        let dflash2_ring_slots = self.dflash2.as_ref().map(|d| d.ring_slots());
        let _ = has_vision;
        let decision = loop {
            let df2_state = self
                .dflash2
                .as_ref()
                .map(|d| (d.slot_committed_slice(), d.ring_cap(), d.sliding_window()));
            let plan = plan_prefix_admit_vision_df2_overlay(
                &self.pool,
                prompt,
                vision.as_ref(),
                self.config.reuse_prefix,
                dflash2_ring_slots,
                df2_state,
                self.weights.geometry.sliding_window,
                self.kv_pool.swa_cap,
                GLIMMER_MIN_PREFIX_REUSE,
                overlay_id,
            )?;
            let donor = plan.donor.map_or(plan.slot, |m| m.slot);
            if self.reserve_prompt(plan.slot, prompt.len(), donor)? {
                break plan;
            }
            // The last idle chat may be the one to copy from. Then read the prompt again instead.
            if donor == plan.slot || self.pool.slots[donor].is_active() {
                bail!(
                    "not enough free GPU memory for a prompt of {} tokens",
                    prompt.len()
                );
            }
            self.drop_idle_chat(donor)?;
        };
        let slot = decision.slot;
        let mut start_pos = decision.start_pos;
        let in_ring = dflash2_ring_slots.is_some_and(|rs| slot < rs);

        // Reuse target KV: zero-copy when the donor IS the target slot
        // (Finished self-reuse), otherwise D2D-copy the matched prefix. A
        // loaded DFlash-2 drafter does NOT veto prefix reuse: its SWA ring is
        // synced alongside (zero-copy for self-reuse) when intact, and the slot
        // is simply kept out of speculation when the ring wrapped.
        let mut df2_synced = self.dflash2.is_none() && overlay_id == 0;
        let mut window_from = 0;
        if let Some(m) = decision.donor {
            let (window, swa_cap) = (self.kv_pool.layout.sliding_window, self.kv_pool.swa_cap);
            let donor_ring_start = self.pool.slots[m.slot].ring_start(swa_cap);
            let restore =
                checkpoint::needs_restore(&self.pool.slots[m.slot], start_pos, window, swa_cap);
            if restore {
                if overlay_id == 0 {
                    if let Some(df2) = self.dflash2.as_mut().filter(|_| in_ring) {
                        if checkpoint::drafter_recovers(
                            prompt.len(),
                            start_pos,
                            df2.sliding_window(),
                        ) {
                            df2.clear_slot_ring(slot, &self.stream)?;
                            df2.advance_committed_only(slot, 0, start_pos)?;
                            df2_synced = true;
                        } else {
                            df2.reset_slot(slot)?;
                        }
                    }
                }
            } else if let Some(df2) = self.dflash2.as_mut() {
                if in_ring && overlay_id == 0 {
                    if m.slot < df2.ring_slots() {
                        df2_synced =
                            df2.copy_slot_ring_from(m.slot, slot, m.matched_len, &self.stream)?;
                    }
                    if !df2_synced {
                        // Read the drafter's window again if the target still holds the
                        // rows before it. If not, keep the reused prefix and draft from an
                        // empty ring that fills as the turn goes on. Without a usable ring
                        // the turn would not draft, and neither would any chat beside it.
                        start_pos = df2_tail_recovery_start(
                            prompt.len(),
                            m.matched_len,
                            donor_ring_start,
                            df2.sliding_window(),
                            window,
                        )
                        .unwrap_or(start_pos);
                        df2.clear_slot_ring(slot, &self.stream)?;
                        df2.advance_committed_only(slot, 0, start_pos)?;
                        df2_synced = true;
                    }
                }
            }
            window_from = self
                .pool
                .window_from(m.slot, slot, start_pos, window, swa_cap);
            if restore {
                self.checkpoints
                    .restore(&self.kv_pool, m.slot, slot, start_pos, &self.stream)?;
            } else if !decision.zero_copy() && start_pos > 0 {
                // Bring every row the donor ring holds for the prefix, not only the newest
                // window, so this slot can serve later turns that share less of the prompt.
                // (Copies once went wrong here for another reason: the layout sized SWA rows
                // as BF16 while the kernels wrote NVFP4, so a one-window copy took the wrong
                // bytes. Copying from row 0 hid that. See `swa_tok_bytes`.)
                window_from = window_from.min(donor_ring_start);
                self.kv_pool.copy_prefix_from_slot_from(
                    m.slot,
                    slot,
                    start_pos,
                    window_from,
                    &self.stream,
                )?;
                self.stream.sync()?;
            }
        } else if let Some(df2) = self.dflash2.as_mut() {
            if in_ring && overlay_id == 0 {
                df2.clear_slot_ring(slot, &self.stream)?;
                df2_synced = true;
            }
        }

        self.pool.admit_at_with_vision_and_overlay(
            slot,
            prompt,
            sampling,
            max_new_tokens,
            start_pos,
            vision,
            overlay_id,
            overlay_handle,
        )?;
        self.pool.slots[slot].window_from = window_from;
        if slot < self.slot_df2_synced.len() {
            self.slot_df2_synced[slot] = df2_synced;
        }
        // A longer chat may have used this slot before. The turn has started, so a failure here
        // must not end it.
        if let Err(e) = self.kv_pool.trim_slot(slot, prompt.len(), &self.stream) {
            tracing::warn!(slot, error = %e, "could not give back unused KV pages");
        }
        Ok(slot)
    }

    /// Release a slot's session state.
    pub fn release(&mut self, slot: usize) {
        self.pool.release(slot);
        if let Some(df2) = self.dflash2.as_mut() {
            if slot < df2.ring_slots() {
                let _ = df2.reset_slot(slot);
            }
        }
        if slot < self.slot_df2_synced.len() {
            self.slot_df2_synced[slot] = true;
        }
    }

    /// End a turn between two steps because nobody needs the rest of it. Its KV stays
    /// reusable, like the KV of a turn that finished on its own.
    pub fn cancel(&mut self, slot: usize) {
        let mid_prefill = self.pool.slots.get(slot).is_some_and(|s| s.needs_prefill());
        self.pool.finish(slot, GlimmerStopReason::Cancelled);
        // The drafter sees only the end of a long prompt, but its committed length counts all
        // of it. Reset it, so that the next turn here rebuilds the drafter's window.
        if let Some(df2) = self.dflash2.as_mut().filter(|_| mid_prefill) {
            if slot < df2.ring_slots() {
                let _ = df2.reset_slot(slot);
            }
        }
    }

    /// Run one continuous-batching step.
    ///
    /// With a DFlash-2 drafter loaded and every active slot decoding greedily
    /// at a committed position, runs one batched speculative verify step
    /// (draft `k`, verify `n * (k + 1)` rows in one forward pass). Otherwise
    /// runs the regular continuous-batching step and commits any captured taps
    /// so the drafter ring stays exactly at each slot's `pos`.
    pub fn step(&mut self) -> Result<GlimmerStepOutput> {
        let starved = self.grow_running_chats()?;
        let out = self.step_mapped()?;
        Ok(GlimmerStepOutput { starved, ..out })
    }

    /// [`step`](Self::step), once every running chat has memory for it.
    fn step_mapped(&mut self) -> Result<GlimmerStepOutput> {
        if self.dflash2.is_some() {
            let committed_lens: Vec<usize> = (0..self.config.max_slots)
                .map(|s| {
                    if s < self.slot_df2_synced.len() && !self.slot_df2_synced[s] {
                        // The drafter ring does not follow this slot's position,
                        // so never speculate it.
                        usize::MAX
                    } else {
                        self.dflash2
                            .as_ref()
                            .map(|d| d.committed_len(s))
                            .unwrap_or(0)
                    }
                })
                .collect();
            // Every verify row is sampled, so both the flat-row and sample-row
            // capacities bound the verification batch.
            let max_rows_budget = self
                .scratch
                .max_rows
                .min(self.scratch.sizes.max_sample_rows);
            let rate = self.dflash2_rolling_accept_rate();
            let ring_slots = self.dflash2.as_ref().map(|d| d.ring_slots()).unwrap_or(0);
            if let Some(plan) = self.interleave.speculate(
                &self.pool.slots,
                &committed_lens,
                self.config.max_ctx,
                max_rows_budget,
                self.dflash2_max_b,
                self.config.dflash2_max_k,
                rate,
                ring_slots,
            ) {
                let out = self.step_speculative(&plan)?;
                self.interleaved_spec_steps += 1;
                return Ok(out);
            }
            if let Some(plan) = can_speculate_batch(
                true,
                &self.pool.slots,
                &committed_lens,
                self.config.max_ctx,
                max_rows_budget,
                self.dflash2_max_b,
                self.config.dflash2_max_k,
                rate,
                ring_slots,
            ) {
                return self.step_speculative(&plan);
            }
        }
        self.step_normal()
    }

    /// Regular (non-speculative) continuous-batching step.
    fn step_normal(&mut self) -> Result<GlimmerStepOutput> {
        let max_rows = self.config.scratch_rows();
        // Clamp every slot's prefill chunk to `swa_cap - sliding_window` so
        // the compact SWA ring invariant is unbreakable for any env swa_cap.
        let max_chunk_per_slot = self
            .kv_pool
            .swa_cap
            .saturating_sub(self.weights.geometry.sliding_window)
            .max(1);
        let mixed = self.interleave.normal(
            &self.pool.slots,
            max_rows,
            self.config.prefill_chunk,
            self.config.max_ctx,
            max_chunk_per_slot,
        );
        let interleaved = mixed.is_some()
            && self
                .pool
                .slots
                .iter()
                .any(|s| s.state == GlimmerSlotState::Decode);
        let batch = mixed.unwrap_or_else(|| {
            self.pool
                .plan_with_max_chunk(max_rows, self.config.prefill_chunk, max_chunk_per_slot)
        });
        if batch.is_empty() {
            return Ok(GlimmerStepOutput::default());
        }
        let rows = batch.len();
        let sample_rows = batch.sample_rows();
        let n_sample = sample_rows.len();
        batch.validate(max_rows, self.config.max_ctx)?;
        self.check_mapped(batch.rows.iter().map(|r| (r.slot, r.pos)))?;
        self.scratch.validate_batch(rows, n_sample)?;

        // DFlash-2 tap policy: every base-model step with a ring-backed slot
        // captures and commits taps, also above the speculative cap, so that
        // drafting resumes on the first step at or below it. Above the cap one
        // commit covers all slots, because a commit per slot would read the
        // drafter weights once per chat.
        let one_commit = batch_slot_counts(&batch).0 > self.dflash2_max_b;
        let has_df2_taps = self.dflash2.is_some() && self.scratch.tap_out.is_some();
        let ring_slots = self.dflash2.as_ref().map(|d| d.ring_slots()).unwrap_or(0);
        // Slots >= ring_slots run normal target decode; if the batch has no
        // ring-backed slot at all, skip the tap copy entirely.
        let ring_cap = self.dflash2.as_ref().map(|d| d.ring_cap()).unwrap_or(0);
        let any_ring_slot = batch.rows.iter().any(|r| r.slot < ring_slots);
        // Only capture GPU tap copies when at least one ring-backed row lies within
        // the live final `ring_cap` window of its prompt (or is already decoding).
        let any_live_tap_row = batch.rows.iter().any(|r| {
            if r.slot >= ring_slots {
                return false;
            }
            if r.slot < self.slot_df2_synced.len() && !self.slot_df2_synced[r.slot] {
                return false;
            }
            let s = &self.pool.slots[r.slot];
            let live_from = s.prompt.len().saturating_sub(ring_cap);
            s.state == GlimmerSlotState::Decode || (r.pos.max(0) as usize) >= live_from
        });
        let commit_taps =
            should_commit_dflash2_taps_for_batch(has_df2_taps, any_ring_slot, batch.overlay_id);
        let suppress_taps = has_df2_taps && (!commit_taps || !any_live_tap_row);

        if one_commit && commit_taps {
            // The shared commit refills pinned host rows that the previous step's commit
            // may still have to read.
            self.stream.sync()?;
        }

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
            const SPECIAL_TOKEN_START: i32 = 200_000;
            const PENALTY_LOOKBACK: usize = 1024;
            let mut raw = vec![0u8; n_sample * SAMPLE_PARAM_BYTES];
            let mut pen_counts = vec![0i32; n_sample];
            let mut pen_ids = vec![0i32; n_sample * GLIMMER_PENALTY_CAP];
            let mut pen_vals = vec![0.0f32; n_sample * GLIMMER_PENALTY_CAP];
            let mut any_penalty = false;
            for (k, &r) in sample_rows.iter().enumerate() {
                let slot = batch.rows[r].slot;
                let s = &self.pool.slots[slot];
                let step_idx = (s.pos.max(0) as u64)
                    .wrapping_add((s.generated.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let step_seed = GlimmerSamplingParams::seed_for_step(s.sampling.seed, step_idx);
                let p = s.sampling.to_gpu_with_seed(true, step_seed);
                let bytes = unsafe {
                    std::slice::from_raw_parts(&p as *const _ as *const u8, SAMPLE_PARAM_BYTES)
                };
                raw[k * SAMPLE_PARAM_BYTES..(k + 1) * SAMPLE_PARAM_BYTES].copy_from_slice(bytes);

                if s.sampling.has_penalties() && !s.generated.is_empty() {
                    let pp = s.sampling.presence_penalty;
                    let fp = s.sampling.frequency_penalty;
                    let start = s.generated.len().saturating_sub(PENALTY_LOOKBACK);
                    let mut counts_map: std::collections::HashMap<i32, u32> =
                        std::collections::HashMap::with_capacity(
                            (s.generated.len() - start).min(GLIMMER_PENALTY_CAP),
                        );
                    // Scan newest-first so if > GLIMMER_PENALTY_CAP distinct tokens exist,
                    // the most recent tokens always stay penalized.
                    for &tok in s.generated[start..].iter().rev() {
                        if tok < 0 || tok >= SPECIAL_TOKEN_START {
                            continue;
                        }
                        if let Some(c) = counts_map.get_mut(&tok) {
                            *c = c.saturating_add(1);
                        } else if counts_map.len() < GLIMMER_PENALTY_CAP {
                            counts_map.insert(tok, 1);
                        }
                    }
                    let base = k * GLIMMER_PENALTY_CAP;
                    let mut n_pen = 0usize;
                    for (tok, cnt) in counts_map {
                        let pen = pp + fp * (cnt as f32);
                        if pen.abs() > 1e-6 && n_pen < GLIMMER_PENALTY_CAP {
                            pen_ids[base + n_pen] = tok;
                            pen_vals[base + n_pen] = pen;
                            n_pen += 1;
                        }
                    }
                    pen_counts[k] = n_pen as i32;
                    if n_pen > 0 {
                        any_penalty = true;
                    }
                }
            }
            let pinned = self.scratch.sample_params_pinned.as_mut_slice();
            pinned[..raw.len()].copy_from_slice(&raw);
            copy_pinned_h2d(
                &mut self.scratch.sample_params_dev,
                self.scratch.sample_params_pinned.as_ptr(),
                raw.len(),
                &self.stream,
            )?;
            // Upload per-row penalty counts (and sparse tables when non-empty).
            let cnt_bytes = n_sample * std::mem::size_of::<i32>();
            let cnt_src =
                unsafe { std::slice::from_raw_parts(pen_counts.as_ptr() as *const u8, cnt_bytes) };
            self.scratch.penalty_counts_pinned.as_mut_slice()[..cnt_bytes].copy_from_slice(cnt_src);
            copy_pinned_h2d(
                &mut self.scratch.penalty_counts_dev,
                self.scratch.penalty_counts_pinned.as_ptr(),
                cnt_bytes,
                &self.stream,
            )?;
            if any_penalty {
                let tbl_bytes = n_sample * GLIMMER_PENALTY_CAP * std::mem::size_of::<i32>();
                let ids_src =
                    unsafe { std::slice::from_raw_parts(pen_ids.as_ptr() as *const u8, tbl_bytes) };
                self.scratch.penalty_ids_pinned.as_mut_slice()[..tbl_bytes]
                    .copy_from_slice(ids_src);
                copy_pinned_h2d(
                    &mut self.scratch.penalty_ids_dev,
                    self.scratch.penalty_ids_pinned.as_ptr(),
                    tbl_bytes,
                    &self.stream,
                )?;
                let vals_src = unsafe {
                    std::slice::from_raw_parts(pen_vals.as_ptr() as *const u8, tbl_bytes)
                };
                self.scratch.penalty_vals_pinned.as_mut_slice()[..tbl_bytes]
                    .copy_from_slice(vals_src);
                copy_pinned_h2d(
                    &mut self.scratch.penalty_vals_dev,
                    self.scratch.penalty_vals_pinned.as_ptr(),
                    tbl_bytes,
                    &self.stream,
                )?;
            }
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
        // ---- Prefill vision rows (prefill only; decode never has any) ----
        let mut vision_refs: Vec<(usize, usize, usize)> = Vec::new();
        for (i, r) in batch.rows.iter().enumerate() {
            let slot = &self.pool.slots[r.slot];
            if slot.state == GlimmerSlotState::Prefill {
                if let Some(emb_idx) = slot.vision_row_for_prompt_pos(r.pos as usize) {
                    vision_refs.push((i, r.slot, emb_idx));
                }
            }
        }
        let vision_rows: Vec<VisionSpliceRow<'_>> = vision_refs
            .iter()
            .map(|&(batch_row, slot, emb_idx)| VisionSpliceRow {
                batch_row,
                embedding: self.pool.slots[slot]
                    .vision_embeddings
                    .as_ref()
                    .expect("vision_row_map requires vision_embeddings")
                    .row(emb_idx),
            })
            .collect();
        let has_vision_rows = !vision_rows.is_empty();

        // Resolve the homogeneous batch's dense LoRA overlay handle (if any).
        let batch_overlay_handle: Option<Arc<DenseOverlayHandle>> = if batch.overlay_id == 0 {
            None
        } else {
            let from_slot = batch
                .rows
                .first()
                .and_then(|r| self.pool.slots.get(r.slot))
                .and_then(|s| s.overlay_handle.as_ref())
                .map(Arc::clone);
            match from_slot.or_else(|| self.overlay_registry.get_by_id(batch.overlay_id)) {
                Some(h) => Some(h),
                None => bail!(
                    "glimmer executor: missing dense LoRA handle for overlay_id {}",
                    batch.overlay_id
                ),
            }
        };
        let batch_overlay = batch_overlay_handle.as_deref();

        // Temporarily hide `tap_out` for suppressed steps: forward.rs's only
        // tap switch is `scratch.tap_out.is_some()`, so this is exactly
        // `capture_taps = false` without touching forward.rs.
        let stashed_taps = if suppress_taps || batch.overlay_id != 0 {
            self.scratch.tap_out.take()
        } else {
            None
        };
        let fwd_result = if has_vision_rows {
            // Vision rows only appear during prefill; bypass CUDA graph
            // capture/replay and run the eager splice path.
            forward_batch_with_vision_overlay(
                &self.weights,
                &self.kv_pool,
                &mut self.scratch,
                &fwd_batch,
                &vision_rows,
                mode,
                batch_overlay,
                &self.stream,
            )
        } else if self.config.cuda_graphs {
            forward_batch_with_graph_cache_vision_overlay(
                &self.weights,
                &self.kv_pool,
                &mut self.scratch,
                &fwd_batch,
                &vision_rows,
                mode,
                &mut self.graph_cache,
                batch_overlay,
                &self.stream,
            )
        } else {
            forward_batch_with_vision_overlay(
                &self.weights,
                &self.kv_pool,
                &mut self.scratch,
                &fwd_batch,
                &vision_rows,
                mode,
                batch_overlay,
                &self.stream,
            )
        };
        if let Some(taps) = stashed_taps {
            self.scratch.tap_out = Some(taps);
        }
        fwd_result?;

        // ---- Commit DFlash-2 taps (ring-backed slots only) ----
        if has_df2_taps {
            if commit_taps {
                self.commit_dflash2_taps_for_batch(&batch, one_commit)?;
            } else {
                for r in &batch.rows {
                    if r.slot < self.slot_df2_synced.len() {
                        self.slot_df2_synced[r.slot] = false;
                    }
                }
            }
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

        if self.checkpoints.enabled() {
            let tail = self.dflash2.as_ref().map_or(0, |d| d.sliding_window());
            for row in batch.rows.iter().filter(|r| r.sample) {
                let state = &mut self.pool.slots[row.slot];
                if state.state == GlimmerSlotState::Prefill {
                    self.checkpoints
                        .save(&self.kv_pool, state, tail, &self.stream)?;
                }
            }
        }

        // ---- Commit state transitions ----
        let outputs = commit_step(
            &mut self.pool.slots,
            &batch,
            &sampled,
            &self.stop,
            self.config.max_ctx,
        )?;
        if interleaved {
            self.interleaved_prefill_steps += 1;
        }
        for o in &outputs {
            if o.finished {
                self.pool.touch(o.slot);
            }
        }
        self.steps += 1;
        Ok(GlimmerStepOutput {
            rows,
            n_sample,
            sampled_ids: sampled,
            outputs,
            starved: Vec::new(),
        })
    }

    /// Commit the captured `scratch.tap_out` rows for every slot segment of a
    /// normal forward batch into the drafter's context ring.
    ///
    /// Segment rows are contiguous in the flat batch with absolute positions
    /// `row0.pos + j`, so `commit_taps_tap_major(slot, pos_start, n, tap_out,
    /// scratch.max_rows, row0)` advances `df2.slot_committed_len(slot)` by `n`
    /// to exactly `slot_rt.pos` after [`commit_step`]. `one_commit` sends all segments in one
    /// pass over the drafter weights instead of one pass each.
    fn commit_dflash2_taps_for_batch(
        &mut self,
        batch: &GlimmerStepBatch,
        one_commit: bool,
    ) -> Result<()> {
        let (Some(df2), Some(tap_out)) = (self.dflash2.as_mut(), self.scratch.tap_out.as_ref())
        else {
            return Ok(());
        };
        let tap_stride = self.scratch.max_rows;
        let commits = plan_tap_commits(
            batch,
            &self.pool.slots,
            df2.slot_committed_slice(),
            df2.ring_cap(),
            &mut self.slot_df2_synced,
        );
        let mut segments = Vec::with_capacity(commits.len());
        for c in &commits {
            // Drop stale extra rows from an abandoned speculative step.
            df2.rollback_slot(c.slot, c.pos)?;
            df2.advance_committed_only(c.slot, c.pos, c.skip)?;
            if c.rows > 0 {
                segments.push((c.slot, c.pos + c.skip, c.rows, c.row0 + c.skip));
            }
        }
        if one_commit {
            return df2.commit_taps_tap_major_batch(&segments, tap_out, tap_stride, &self.stream);
        }
        for (slot, pos, rows, row0) in segments {
            df2.commit_taps_tap_major(slot, pos, rows, tap_out, tap_stride, row0, &self.stream)?;
        }
        Ok(())
    }

    /// Batched speculative verify step for a validated [`Dflash2SpecPlan`].
    fn step_speculative(&mut self, plan: &Dflash2SpecPlan) -> Result<GlimmerStepOutput> {
        if plan.slots.is_empty()
            || plan.draft_k == 0
            || plan.draft_k > DF2_MAX_DRAFT_K
            || plan.rows != plan.slots.len() * (plan.draft_k + 1)
        {
            bail!("glimmer dflash2 step_speculative: malformed plan");
        }
        let ring_slots = self.dflash2.as_ref().map(|d| d.ring_slots()).unwrap_or(0);
        if plan.slots.iter().any(|&s| s >= ring_slots) {
            bail!(
                "glimmer dflash2 step_speculative: plan slot outside drafter rings (ring_slots={ring_slots})"
            );
        }
        let k = plan.draft_k;
        let row_stride = k + 1;
        let n_slots = plan.slots.len();
        let total_rows = plan.rows;
        let last_rows = plan.slots.iter().zip(&plan.positions);
        self.check_mapped(last_rows.map(|(&slot, &pos)| (slot, pos + k as i32)))?;

        // 1. Draft `k` tokens per slot from the DFlash-2 block forward.
        let proposals = {
            let df2 = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow!("glimmer dflash2 step_speculative: drafter not loaded"))?;
            let proposals = df2.propose_batch(
                &plan.slots,
                &plan.anchor_tokens,
                &plan.positions,
                k,
                &self.weights,
                &self.stream,
            )?;
            if proposals.len() != n_slots || proposals.iter().any(|p| p.len() != k) {
                bail!(
                    "glimmer dflash2 propose_batch: malformed proposals ({} lanes, expected {n_slots} x {k})",
                    proposals.len()
                );
            }
            proposals
        };

        // 2. Build the flat verification batch: per slot row 0 is the anchor,
        //    rows 1..=k are the proposed drafts at consecutive positions.
        let mut slot_ids = Vec::with_capacity(total_rows);
        let mut positions = Vec::with_capacity(total_rows);
        let mut tokens = Vec::with_capacity(total_rows);
        for (i, &slot) in plan.slots.iter().enumerate() {
            let pos = plan.positions[i];
            slot_ids.push(slot as i32);
            positions.push(pos);
            tokens.push(plan.anchor_tokens[i]);
            for (j, &tok) in proposals[i].iter().enumerate() {
                slot_ids.push(slot as i32);
                positions.push(pos + 1 + j as i32);
                tokens.push(tok);
            }
        }
        self.scratch.validate_batch(total_rows, total_rows)?;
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

        // 3. Stage per-row sampling params + exact penalties when any slot is sampled
        //    (temperature > 0 or presence/frequency penalties active). For verify row j > 0
        //    of slot i, the exact prefix history is `slot.generated ++ proposals[i][..j]`.
        let all_greedy = plan.slots.iter().all(|&slot| {
            let s = &self.pool.slots[slot];
            s.sampling.is_greedy() || (s.sampling.top_k == 1 && !s.sampling.has_penalties())
        });
        let mode = if all_greedy {
            GlimmerSampleMode::Greedy
        } else {
            const SPECIAL_TOKEN_START: i32 = 200_000;
            const PENALTY_LOOKBACK: usize = 1024;
            let mut raw = vec![0u8; total_rows * SAMPLE_PARAM_BYTES];
            let mut pen_counts = vec![0i32; total_rows];
            let mut pen_ids = vec![0i32; total_rows * GLIMMER_PENALTY_CAP];
            let mut pen_vals = vec![0.0f32; total_rows * GLIMMER_PENALTY_CAP];
            let mut any_penalty = false;
            for (i, &slot) in plan.slots.iter().enumerate() {
                let s = &self.pool.slots[slot];
                let pos_i = plan.positions[i].max(0) as u64;
                let base_gen_len = s.generated.len();
                let has_pen = s.sampling.has_penalties();
                let pp = s.sampling.presence_penalty;
                let fp = s.sampling.frequency_penalty;
                for j in 0..row_stride {
                    let r = i * row_stride + j;
                    let step_idx = pos_i.wrapping_add(j as u64).wrapping_add(
                        ((base_gen_len + j) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    let step_seed = GlimmerSamplingParams::seed_for_step(s.sampling.seed, step_idx);
                    let p = s.sampling.to_gpu_with_seed(true, step_seed);
                    let bytes = unsafe {
                        std::slice::from_raw_parts(&p as *const _ as *const u8, SAMPLE_PARAM_BYTES)
                    };
                    raw[r * SAMPLE_PARAM_BYTES..(r + 1) * SAMPLE_PARAM_BYTES]
                        .copy_from_slice(bytes);

                    if has_pen && (base_gen_len + j) > 0 {
                        let total_hist = base_gen_len + j;
                        let mut counts_map: std::collections::HashMap<i32, u32> =
                            std::collections::HashMap::with_capacity(
                                total_hist.min(PENALTY_LOOKBACK).min(GLIMMER_PENALTY_CAP),
                            );
                        // Scan newest-first: proposals[i][..j] reversed, then s.generated reversed.
                        let mut seen = 0usize;
                        for &tok in proposals[i][..j].iter().rev() {
                            if seen >= PENALTY_LOOKBACK {
                                break;
                            }
                            seen += 1;
                            if tok < 0 || tok >= SPECIAL_TOKEN_START {
                                continue;
                            }
                            if let Some(c) = counts_map.get_mut(&tok) {
                                *c = c.saturating_add(1);
                            } else if counts_map.len() < GLIMMER_PENALTY_CAP {
                                counts_map.insert(tok, 1);
                            }
                        }
                        if seen < PENALTY_LOOKBACK {
                            let rem = PENALTY_LOOKBACK - seen;
                            let start = base_gen_len.saturating_sub(rem);
                            for &tok in s.generated[start..].iter().rev() {
                                if tok < 0 || tok >= SPECIAL_TOKEN_START {
                                    continue;
                                }
                                if let Some(c) = counts_map.get_mut(&tok) {
                                    *c = c.saturating_add(1);
                                } else if counts_map.len() < GLIMMER_PENALTY_CAP {
                                    counts_map.insert(tok, 1);
                                }
                            }
                        }
                        let base = r * GLIMMER_PENALTY_CAP;
                        let mut n_pen = 0usize;
                        for (tok, cnt) in counts_map {
                            let pen = pp + fp * (cnt as f32);
                            if pen.abs() > 1e-6 && n_pen < GLIMMER_PENALTY_CAP {
                                pen_ids[base + n_pen] = tok;
                                pen_vals[base + n_pen] = pen;
                                n_pen += 1;
                            }
                        }
                        pen_counts[r] = n_pen as i32;
                        if n_pen > 0 {
                            any_penalty = true;
                        }
                    }
                }
            }
            let pinned = self.scratch.sample_params_pinned.as_mut_slice();
            pinned[..raw.len()].copy_from_slice(&raw);
            copy_pinned_h2d(
                &mut self.scratch.sample_params_dev,
                self.scratch.sample_params_pinned.as_ptr(),
                raw.len(),
                &self.stream,
            )?;
            let cnt_bytes = total_rows * std::mem::size_of::<i32>();
            let cnt_src =
                unsafe { std::slice::from_raw_parts(pen_counts.as_ptr() as *const u8, cnt_bytes) };
            self.scratch.penalty_counts_pinned.as_mut_slice()[..cnt_bytes].copy_from_slice(cnt_src);
            copy_pinned_h2d(
                &mut self.scratch.penalty_counts_dev,
                self.scratch.penalty_counts_pinned.as_ptr(),
                cnt_bytes,
                &self.stream,
            )?;
            if any_penalty {
                let tbl_bytes = total_rows * GLIMMER_PENALTY_CAP * std::mem::size_of::<i32>();
                let ids_src =
                    unsafe { std::slice::from_raw_parts(pen_ids.as_ptr() as *const u8, tbl_bytes) };
                self.scratch.penalty_ids_pinned.as_mut_slice()[..tbl_bytes]
                    .copy_from_slice(ids_src);
                copy_pinned_h2d(
                    &mut self.scratch.penalty_ids_dev,
                    self.scratch.penalty_ids_pinned.as_ptr(),
                    tbl_bytes,
                    &self.stream,
                )?;
                let vals_src = unsafe {
                    std::slice::from_raw_parts(pen_vals.as_ptr() as *const u8, tbl_bytes)
                };
                self.scratch.penalty_vals_pinned.as_mut_slice()[..tbl_bytes]
                    .copy_from_slice(vals_src);
                copy_pinned_h2d(
                    &mut self.scratch.penalty_vals_dev,
                    self.scratch.penalty_vals_pinned.as_ptr(),
                    tbl_bytes,
                    &self.stream,
                )?;
            }
            GlimmerSampleMode::TopKp
        };

        // 4. One target forward pass over all verify rows (all rows sampled via CUDA Graph).
        let fwd_batch = ForwardBatch {
            slot_ids: &slot_ids,
            positions: &positions,
            tokens: &tokens,
            sample_rows: None,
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

        // 4. Download every verify row's greedy argmax.
        let verify_argmax = {
            let bytes = total_rows * 4;
            {
                let pinned = &mut self.scratch.sampled_ids_pinned;
                let dst = &mut pinned.as_mut_slice()[..bytes];
                let dev = &self.scratch.sampled_ids_dev;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2h_async(
                        dst.as_mut_ptr() as *mut std::ffi::c_void,
                        dev.as_ptr() as *const std::ffi::c_void,
                        bytes,
                        self.stream.raw(),
                    )
                })?;
            }
            self.stream.sync()?;
            read_pinned_i32(&self.scratch.sampled_ids_pinned, total_rows)?
        };

        // 5. Verify each slot, applying stop truncation and computing exactly
        //    how many tap/KV rows stay valid.
        let mut outputs: Vec<GlimmerSlotOutput> = Vec::new();
        let mut commits: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(n_slots);
        let mut accepted_total = 0u64;
        let max_ctx = self.config.max_ctx;
        for (i, &slot) in plan.slots.iter().enumerate() {
            let base = i * row_stride;
            let window = &verify_argmax[base..base + row_stride];
            let pos_i = plan.positions[i];
            let verdict = {
                let s = self.pool.slots.get_mut(slot).ok_or_else(|| {
                    anyhow!("glimmer dflash2 speculative: slot {slot} out of range")
                })?;
                if s.state != GlimmerSlotState::Decode || s.pos != pos_i {
                    bail!(
                        "glimmer dflash2 speculative: slot {slot} state/pos changed (state={:?}, pos={}, expected {pos_i})",
                        s.state,
                        s.pos
                    );
                }
                apply_speculative_verdict(s, pos_i, &proposals[i], window, &self.stop, max_ctx)?
            };
            accepted_total += verdict.n_accepted as u64;
            for (m, &tok) in verdict.emitted.iter().enumerate() {
                let is_last = m + 1 == verdict.emitted.len();
                let finished = is_last && verdict.finished;
                outputs.push(GlimmerSlotOutput {
                    slot,
                    token: tok,
                    pos: pos_i + m as i32,
                    finished,
                    stop_reason: if finished { verdict.stop_reason } else { None },
                });
            }
            commits.push((slot, pos_i as usize, verdict.n_commit, base));
        }

        // 6. Commit the valid tap rows `0..n_commit` across all slots in ONE
        //    batched DFlash-2 fc + 5-layer K/V pass so the drafter weights are
        //    read once per step instead of B times.
        let tap_stride = self.scratch.max_rows;
        if let Some(tap_out) = self.scratch.tap_out.as_ref() {
            let df2 = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow!("glimmer dflash2 speculative: drafter not loaded"))?;
            let mut batch_segments: Vec<(usize, usize, usize, usize)> =
                Vec::with_capacity(commits.len());
            for (slot, pos_start, n_commit, row0) in commits {
                if n_commit == 0 || slot >= df2.ring_slots() {
                    continue;
                }
                let committed = df2.committed_len(slot);
                if committed != pos_start {
                    if committed > pos_start {
                        df2.rollback_slot(slot, pos_start)?;
                    } else {
                        tracing::warn!(
                            slot,
                            committed,
                            pos_start,
                            "glimmer dflash2 speculative tap commit skipped: committed length behind slot position"
                        );
                        continue;
                    }
                }
                batch_segments.push((slot, pos_start, n_commit, row0));
            }
            if !batch_segments.is_empty() {
                df2.commit_taps_tap_major_batch(
                    &batch_segments,
                    tap_out,
                    tap_stride,
                    &self.stream,
                )?;
            }
        }

        for o in &outputs {
            if o.finished {
                self.pool.touch(o.slot);
            }
        }

        // 7. Telemetry + step counter.
        self.dflash2_proposed += (n_slots * k) as u64;
        self.dflash2_accepted += accepted_total;
        self.dflash2_steps += 1;
        self.steps += 1;
        Ok(GlimmerStepOutput {
            rows: total_rows,
            n_sample: total_rows,
            sampled_ids: verify_argmax,
            outputs,
            starved: Vec::new(),
        })
    }

    /// Diagnostic JEPA-style probe: run one forward pass over `tokens` on a
    /// temporary free slot and return the last-token hidden state (6656 f32,
    /// post `output_norm`) and top-k next-token distribution. The temporary
    /// slot is released immediately and no active chat slot's KV is touched.
    pub fn probe_hidden_tokens(
        &mut self,
        tokens: &[i32],
        top_k: usize,
    ) -> Result<GlimmerHiddenProbeSummary> {
        if tokens.is_empty() {
            bail!("glimmer probe: empty token list");
        }
        if tokens.len() > self.config.max_ctx {
            bail!(
                "glimmer probe: prompt length {} exceeds max_ctx {}",
                tokens.len(),
                self.config.max_ctx
            );
        }
        // Pick a currently-FREE slot so every active chat slot's KV stays intact.
        let slot = self
            .pool
            .slots
            .iter()
            .find(|s| s.state == GlimmerSlotState::Free)
            .map(|s| s.slot_id)
            .ok_or_else(|| anyhow!("glimmer probe: no free slot available"))?;
        let donor = if self.config.reuse_prefix && tokens.len() > GLIMMER_MIN_PREFIX_REUSE + 1 {
            self.pool.find_prefix_match_bounded(
                tokens,
                Some(slot),
                GLIMMER_MIN_PREFIX_REUSE,
                self.weights.geometry.sliding_window,
                self.kv_pool.swa_cap,
            )
        } else {
            None
        };
        if !self.reserve_prompt(slot, tokens.len(), donor.map_or(slot, |m| m.slot))? {
            bail!(
                "glimmer probe: not enough free GPU memory for {} tokens",
                tokens.len()
            );
        }
        let start_pos = if let Some(m) = donor {
            {
                self.kv_pool
                    .copy_prefix_from_slot(m.slot, slot, m.matched_len, &self.stream)?;
                if checkpoint::needs_restore(
                    &self.pool.slots[m.slot],
                    m.matched_len,
                    self.kv_pool.layout.sliding_window,
                    self.kv_pool.swa_cap,
                ) {
                    self.checkpoints.restore(
                        &self.kv_pool,
                        m.slot,
                        slot,
                        m.matched_len,
                        &self.stream,
                    )?;
                }
                m.matched_len
            }
        } else {
            0
        };
        let probe_res = probe_last_token_hidden_and_logits_from_pos(
            &self.weights,
            &self.kv_pool,
            &mut self.scratch,
            slot,
            tokens,
            start_pos,
            &self.stream,
        );
        // Release the temporary slot immediately (it remains reusable).
        self.pool.release(slot);
        let (hidden, logits) = probe_res?;
        Ok(summarize_hidden_probe(hidden, &logits, top_k))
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

/// Exact FP32 softmax top-k summary over `logits` for a hidden probe.
///
/// Returns probabilities (descending, ties broken by token id), Shannon
/// entropy in nats (`-sum p ln p`), and top1-top2 probability margin.
pub fn summarize_hidden_probe(
    hidden_state: Vec<f32>,
    logits: &[f32],
    top_k: usize,
) -> GlimmerHiddenProbeSummary {
    let n = logits.len();
    if n == 0 {
        return GlimmerHiddenProbeSummary {
            hidden_state,
            ..Default::default()
        };
    }
    let k = top_k.clamp(1, 64).min(n);
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max {
            max = v;
        }
    }
    let mut probs = vec![0.0f32; n];
    if max.is_finite() {
        let mut sum = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            let e = if v.is_finite() {
                ((v - max) as f64).exp()
            } else {
                0.0
            };
            probs[i] = e as f32;
            sum += e;
        }
        if sum > 0.0 {
            for p in probs.iter_mut() {
                *p = (*p as f64 / sum) as f32;
            }
        } else {
            let u = 1.0f32 / n as f32;
            for p in probs.iter_mut() {
                *p = u;
            }
        }
    } else {
        let u = 1.0f32 / n as f32;
        for p in probs.iter_mut() {
            *p = u;
        }
    }
    let mut entropy = 0.0f64;
    for &p in &probs {
        if p > 0.0 {
            let pd = p as f64;
            entropy -= pd * pd.ln();
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let token_ids: Vec<i32> = order.iter().take(k).map(|&i| i as i32).collect();
    let top_probs: Vec<f32> = order.iter().take(k).map(|&i| probs[i]).collect();
    let margin = if top_probs.len() >= 2 {
        top_probs[0] - top_probs[1]
    } else {
        top_probs.first().copied().unwrap_or(0.0)
    };
    GlimmerHiddenProbeSummary {
        hidden_state,
        token_ids,
        probs: top_probs,
        entropy: entropy as f32,
        margin,
    }
}

/// Count `(distinct_slots, slots_with_multiple_rows)` in a step batch.
fn batch_slot_counts(batch: &GlimmerStepBatch) -> (usize, usize) {
    let mut n_slots = 0usize;
    let mut n_prefill_slots = 0usize;
    let mut i = 0usize;
    while i < batch.rows.len() {
        let slot = batch.rows[i].slot;
        let mut j = i + 1;
        while j < batch.rows.len() && batch.rows[j].slot == slot {
            j += 1;
        }
        n_slots += 1;
        if j - i > 1 {
            n_prefill_slots += 1;
        }
        i = j;
    }
    (n_slots, n_prefill_slots)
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
    fn hidden_probe_summary_softmax_topk_entropy_and_margin() {
        // One-hot-ish logits: token 2 wins, token 0 second.
        let logits = vec![0.0f32, -10.0, 5.0, -10.0];
        let s = summarize_hidden_probe(vec![1.0, 2.0, 3.0], &logits, 2);
        assert_eq!(s.hidden_state, vec![1.0, 2.0, 3.0]);
        assert_eq!(s.token_ids.len(), 2);
        assert_eq!(s.token_ids[0], 2);
        assert_eq!(s.probs.len(), 2);
        assert!(s.probs[0] > s.probs[1]);
        assert!((s.probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(s.margin > 0.9);
        assert!(s.entropy > 0.0);
        // Uniform distribution: entropy == ln(n), margin == 0.
        let u = summarize_hidden_probe(vec![], &[0.0, 0.0, 0.0, 0.0], 4);
        assert!((u.entropy - (4.0f32).ln()).abs() < 1e-5);
        assert!(u.margin.abs() < 1e-6);
        assert_eq!(u.token_ids, vec![0, 1, 2, 3]);
        // k clamps to vocab length and 1..=64.
        let one = summarize_hidden_probe(vec![], &logits, 0);
        assert_eq!(one.token_ids.len(), 1);
        let broad: Vec<f32> = (0..200).map(|i| i as f32 * 0.01).collect();
        let s64 = summarize_hidden_probe(vec![], &broad, 999);
        assert_eq!(s64.token_ids.len(), 64);
        // Non-finite logits never produce NaN probabilities.
        let nan = summarize_hidden_probe(vec![], &[f32::NAN, f32::INFINITY, 1.0], 2);
        assert!(nan.probs.iter().all(|p| p.is_finite()));
        assert!(nan.entropy.is_finite());
    }

    #[test]
    fn eot_ends_the_turn_but_eom_does_not() {
        let cfg = stop_cfg();
        assert_eq!(
            stop_reason_for(200_001, &cfg, 1, 100),
            Some(GlimmerStopReason::Eos)
        );
        // <|eom|> is a sub-message boundary, never a stop.
        assert_eq!(stop_reason_for(200_008, &cfg, 1, 100), None);
        assert!(cfg.ends_submessage(200_008));
        assert!(!cfg.ends_turn(200_008));
        assert!(cfg.ends_turn(200_001));
        // Ordinary tokens never stop.
        assert_eq!(stop_reason_for(42, &cfg, 5, 100), None);
        // Max tokens stops on the last allowed token.
        assert_eq!(stop_reason_for(42, &cfg, 9, 10), None);
        assert_eq!(
            stop_reason_for(42, &cfg, 10, 10),
            Some(GlimmerStopReason::MaxTokens)
        );
        // eos wins over max tokens.
        assert_eq!(
            stop_reason_for(200_001, &cfg, 10, 10),
            Some(GlimmerStopReason::Eos)
        );
        // Extra stop tokens stop.
        let mut c2 = cfg.clone();
        c2.extra_stops.push(999);
        assert_eq!(
            stop_reason_for(999, &c2, 1, 100),
            Some(GlimmerStopReason::StopToken)
        );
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
            ..GlimmerSamplingParams::greedy()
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
            ..GlimmerSamplingParams::greedy()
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

    /// Prompts in admission order. The first one was admitted first.
    fn reading(prompts: &[usize], max_new: usize) -> Vec<GlimmerSlotRuntime> {
        let slot = |(i, &len): (usize, &usize)| {
            let mut s = admitted(i, &vec![7; len], max_new);
            s.last_used_seq = i as u64 + 1;
            s
        };
        prompts.iter().enumerate().map(slot).collect()
    }

    /// Plan and commit one step. Returns the planned rows of every slot.
    fn read_step(slots: &mut [GlimmerSlotRuntime], max_rows: usize) -> Vec<usize> {
        let b = plan_step_batch_with_max_chunk(slots, max_rows, 1024, 262_144, 4096);
        b.validate(max_rows, 262_144).unwrap();
        commit_step(slots, &b, &vec![5; b.n_sample()], &stop_cfg(), 262_144).unwrap();
        (0..slots.len())
            .map(|i| b.rows.iter().filter(|r| r.slot == i).count())
            .collect()
    }

    #[test]
    fn a_short_prompt_is_read_in_the_next_step_beside_long_ones() {
        for long in [8_192, 50_000] {
            for n_long in [1, 3, 31] {
                let mut slots = reading(&vec![long; n_long], 4);
                read_step(&mut slots, 1024);
                let mut short = admitted(n_long, &[9; 30], 4);
                short.last_used_seq = 99;
                slots.push(short);
                let rows = read_step(&mut slots, 1024);
                assert_eq!(slots[n_long].generated.len(), 1, "{n_long} x {long}");
                assert_eq!(rows.iter().sum::<usize>(), 1024, "no row stays unused");
            }
        }
    }

    #[test]
    fn a_stream_of_short_prompts_cannot_starve_a_long_one() {
        const LEN: usize = 10_000;
        // Slot 0 is oldest. Slot 1 waits behind it, and must get the share once slot 0 is done.
        // Two more slots get a new prompt that could fill the step alone, every time one is read.
        for rows in [1024usize, 32, 1] {
            let (len, share) = (LEN * rows / 1024 + 1, rows.div_ceil(OLDEST_PROMPT_SHARE));
            let mut slots = reading(&[len, len, 0, 0], 1);
            let mut seq = 10;
            let mut done = [0usize; 2];
            for step in 1..=3 * len.div_ceil(share) {
                for i in 2..4 {
                    if slots[i].state != GlimmerSlotState::Prefill || slots[i].prompt.is_empty() {
                        seq += 1;
                        slots[i] = admitted(i, &vec![9; rows], 1);
                        slots[i].last_used_seq = seq;
                    }
                }
                read_step(&mut slots, rows);
                for i in 0..2 {
                    if done[i] == 0 && slots[i].state == GlimmerSlotState::Finished {
                        done[i] = step;
                    }
                }
            }
            let turn = len.div_ceil(share);
            assert!((1..=turn).contains(&done[0]), "{rows}: {done:?}");
            assert!((1..=2 * turn).contains(&done[1]), "{rows}: {done:?}");
        }
    }

    #[test]
    fn the_oldest_share_moves_on_when_its_turn_is_cancelled() {
        let mut slots = reading(&[9_000, 8_000, 900, 900], 4);
        assert_eq!(read_step(&mut slots, 1024), [256, 0, 768, 0]);
        slots[0].state = GlimmerSlotState::Finished;
        assert_eq!(read_step(&mut slots, 1024), [0, 256, 132, 636]);
    }

    #[test]
    fn prompts_of_one_length_are_read_one_after_the_other() {
        let mut slots = reading(&[2_048, 2_048], 4);
        // The slot number does not decide, the time of admission does.
        slots[0].last_used_seq = 9;
        assert_eq!(read_step(&mut slots, 1024), [0, 1024]);
        assert_eq!(read_step(&mut slots, 1024), [0, 1024]);
        // One prompt alone keeps the whole step.
        assert_eq!(read_step(&mut slots[..1], 1024), [1024]);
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
            overlay_id: 0,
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
            overlay_id: 0,
        };
        assert!(commit_step(&mut slots3, &oob, &[0], &stop_cfg(), 4096).is_err());
    }

    #[test]
    fn batch_validation_rules() {
        // sample on a non-final row of a segment is rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow {
                    slot: 0,
                    token: 1,
                    pos: 0,
                    sample: true,
                },
                GlimmerBatchRow {
                    slot: 0,
                    token: 2,
                    pos: 1,
                    sample: false,
                },
            ],
            overlay_id: 0,
        };
        assert!(bad.validate(64, 4096).is_err());
        // non-contiguous slot segments rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow {
                    slot: 0,
                    token: 1,
                    pos: 0,
                    sample: true,
                },
                GlimmerBatchRow {
                    slot: 1,
                    token: 1,
                    pos: 0,
                    sample: true,
                },
                GlimmerBatchRow {
                    slot: 0,
                    token: 1,
                    pos: 1,
                    sample: true,
                },
            ],
            overlay_id: 0,
        };
        assert!(bad.validate(64, 4096).is_err());
        // position gap rejected
        let bad = GlimmerStepBatch {
            rows: vec![
                GlimmerBatchRow {
                    slot: 0,
                    token: 1,
                    pos: 0,
                    sample: false,
                },
                GlimmerBatchRow {
                    slot: 0,
                    token: 1,
                    pos: 2,
                    sample: true,
                },
            ],
            overlay_id: 0,
        };
        assert!(bad.validate(64, 4096).is_err());
        // pos >= max_ctx rejected
        let bad = GlimmerStepBatch {
            rows: vec![GlimmerBatchRow {
                slot: 0,
                token: 1,
                pos: 4096,
                sample: true,
            }],
            overlay_id: 0,
        };
        assert!(bad.validate(64, 4096).is_err());
        // rows > max_rows rejected
        let bad = GlimmerStepBatch {
            rows: (0..3)
                .map(|i| GlimmerBatchRow {
                    slot: i,
                    token: 1,
                    pos: 0,
                    sample: true,
                })
                .collect(),
            overlay_id: 0,
        };
        assert!(bad.validate(2, 4096).is_err());
    }

    #[test]
    fn slot_pool_admit_release_and_stats() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        assert_eq!(pool.stats().free, 4);
        let s0 = pool
            .admit(&[1, 2, 3], GlimmerSamplingParams::greedy(), 16)
            .unwrap();
        assert_eq!(s0, 0);
        let s1 = pool
            .admit(&[4, 5], GlimmerSamplingParams::greedy(), 16)
            .unwrap();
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
        assert!(pool
            .admit(&[1], GlimmerSamplingParams::greedy(), 0)
            .is_err());
        // Release frees the slot.
        pool.release(0);
        assert_eq!(pool.stats().free, 3);
        assert_eq!(
            pool.admit(&[9], GlimmerSamplingParams::greedy(), 4)
                .unwrap(),
            0
        );
        // Fill the pool, then recycling picks a Finished slot.
        pool.release(0);
        pool.release(1);
        for i in 0..4 {
            let _ = pool
                .admit(&[i as i32 + 1], GlimmerSamplingParams::greedy(), 4)
                .unwrap();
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
        let s0 = pool
            .admit(&shared, GlimmerSamplingParams::greedy(), 16)
            .unwrap();
        pool.slots[s0].state = GlimmerSlotState::Finished;
        pool.slots[s0].prompt_cursor = shared.len();
        pool.slots[s0].pos = shared.len() as i32;
        pool.slots[s0].generated = vec![100, 101, 102];
        // Slot 1: decoding a different prefix of length 30.
        let other: Vec<i32> = (0..30).collect();
        let s1 = pool
            .admit(&other, GlimmerSamplingParams::greedy(), 16)
            .unwrap();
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
        assert_eq!(
            pool.find_prefix_match(&prompt, Some(0), 0).map(|m| m.slot),
            Some(1)
        );
        // A prompt equal to slot 0's whole prompt: slot 0 wins (lcp 40) but the
        // reuse is capped at prompt.len() - 1 so >= 1 token is always fed.
        let m3 = pool.find_prefix_match(&shared, None, 16).unwrap();
        assert_eq!(m3.slot, 0);
        assert_eq!(m3.matched_len, 39, "must feed >= 1 prompt token");
        // Free/prefill slots never donate.
        let mut pool2 = GlimmerSlotPool::new(2, 4096);
        let _ = pool2
            .admit(&shared, GlimmerSamplingParams::greedy(), 16)
            .unwrap();
        assert_eq!(pool2.find_prefix_match(&shared, None, 0), None);
    }

    #[test]
    fn executor_config_defaults_and_validation() {
        let cfg = GlimmerExecutorConfig::default();
        assert_eq!(cfg.max_slots, 640);
        assert_eq!(cfg.prefill_chunk, 512);
        assert_eq!(cfg.scratch_rows(), 640);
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
        assert!(
            c.validate().is_err(),
            "prefill_chunk 4096 > scratch_rows 2048"
        );
        let c = GlimmerExecutorConfig {
            max_rows: 128,
            max_slots: 640 - 1,
            prefill_chunk: 128,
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
        // B=640 default scratch layout: 2048 rows >= 640 decode rows.
        let c640 = GlimmerExecutorConfig {
            max_slots: 640,
            max_rows: 0,
            prefill_chunk: 512,
            ..cfg.clone()
        };
        assert_eq!(c640.scratch_rows(), 640);
        c640.validate().unwrap();
        // invalid pieces
        assert!(GlimmerExecutorConfig {
            max_slots: 0,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(GlimmerExecutorConfig {
            max_ctx: 0,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(GlimmerExecutorConfig {
            prefill_chunk: 0,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(GlimmerExecutorConfig {
            prefill_chunk: 4096,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(GlimmerExecutorConfig {
            max_rows: 4096,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(GlimmerExecutorConfig {
            max_new_tokens_default: 0,
            ..cfg
        }
        .validate()
        .is_err());
    }

    #[test]
    fn dflash2_config_defaults_and_slot_ceiling() {
        let cfg = GlimmerExecutorConfig::default();
        assert_eq!(cfg.dflash2_path, None);
        // Environment is expected to be unset in the offline test lane.
        if std::env::var(GLIMMER_DFLASH2_K_ENV).is_err() {
            assert_eq!(cfg.dflash2_max_k, GLIMMER_DFLASH2_DEFAULT_K);
            assert_eq!(cfg.dflash2_max_k, 8);
        }
        assert_eq!(GLIMMER_EXECUTOR_MAX_SLOTS, 640);
        assert_eq!(GLIMMER_DFLASH2_MIN_SAMPLE_ROWS, 128);
        let big = GlimmerExecutorConfig {
            max_slots: 640,
            max_rows: 640,
            prefill_chunk: 640,
            ..cfg.clone()
        };
        big.validate().unwrap();
        assert!(GlimmerExecutorConfig {
            max_slots: 641,
            max_rows: 640,
            prefill_chunk: 640,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        // Unified B=256 server + DFlash-2 max_b=16 allocates only 16 rings.
        assert_eq!(ring_slots_for(256, 16), 16);
        assert_eq!(ring_slots_for(640, 16), 16);
        assert_eq!(ring_slots_for(640, 32), 32);
        // DFlash-2 logits sample-row budget covers B=16 * (4+1) = 80.
        assert!(GLIMMER_DFLASH2_MIN_SAMPLE_ROWS >= 80);
        // Slot pool admits the lowest free slot id first (0,1,2,...), so
        // active low-concurrency sessions always live inside the ring.
        let mut pool = GlimmerSlotPool::new(64, 4096);
        for expected in 0..20usize {
            let id = pool
                .admit(&[1, 2, 3], GlimmerSamplingParams::greedy(), 8)
                .unwrap();
            assert_eq!(id, expected, "lowest free slot id");
        }
        for id in 0..20usize {
            pool.release(id);
        }
        assert_eq!(
            pool.admit(&[1, 2, 3], GlimmerSamplingParams::greedy(), 8)
                .unwrap(),
            0
        );
    }

    #[test]
    fn planner_clamps_prefill_chunk_to_compact_swa_ring_headroom() {
        use super::super::kv_pool::{swa_cap_compact, validate_swa_ring_invariant};
        let window = 2048usize;
        let swa_cap = swa_cap_compact(window, 512);
        assert_eq!(swa_cap, 2560);
        let headroom = swa_cap - window;
        assert_eq!(headroom, 512);
        // Two slots with long prompts, requested chunk 2048 > headroom 512.
        let slots = vec![
            admitted(0, &vec![5; 2048], 10),
            admitted(1, &vec![6; 2048], 10),
        ];
        let b = plan_step_batch_with_max_chunk(&slots, 2048, 2048, 4096, headroom);
        b.validate(2048, 4096).unwrap();
        assert_eq!(
            b.len(),
            2 * headroom,
            "each slot clamped to swa_cap - window"
        );
        assert_eq!(b.rows[0].slot, 0);
        assert_eq!(b.rows[headroom - 1].slot, 0);
        assert_eq!(b.rows[headroom].slot, 1);
        assert_eq!(b.rows[2 * headroom - 1].slot, 1);
        assert_eq!(b.n_sample(), 0, "neither chunk finishes its prompt");
        let (n_slots, n_prefill) = batch_slot_counts(&b);
        assert_eq!((n_slots, n_prefill), (2, 2));
        // Prove the invariant for every per-slot segment length.
        validate_swa_ring_invariant(swa_cap, window, headroom).unwrap();
        let mut i = 0usize;
        while i < b.rows.len() {
            let slot = b.rows[i].slot;
            let mut j = i + 1;
            while j < b.rows.len() && b.rows[j].slot == slot {
                j += 1;
            }
            validate_swa_ring_invariant(swa_cap, window, j - i).unwrap();
            i = j;
        }
        // A single slot with the full 2048-row budget is still clamped to 512.
        let one = plan_step_batch_with_max_chunk(&slots[..1], 2048, 2048, 4096, headroom);
        assert_eq!(one.len(), headroom);
        // Decode row + clamped prefill chunk in the same step.
        let mixed = vec![decoding(0, 10, 99, 10), admitted(1, &vec![7; 2048], 10)];
        let bm = plan_step_batch_with_max_chunk(&mixed, 2048, 2048, 4096, headroom);
        assert_eq!(bm.len(), 1 + headroom);
        assert_eq!(bm.rows[0].slot, 0);
        assert_eq!(bm.rows[1].slot, 1);
    }

    fn spec_slots(n: usize, pos: i32, max_new: usize) -> Vec<GlimmerSlotRuntime> {
        (0..n)
            .map(|s| decoding(s, pos as usize, 500 + s as i32, max_new))
            .collect()
    }

    #[test]
    fn interleave_long_prompt_and_transition() {
        let mut slots = spec_slots(3, 10, 1000);
        slots.push(admitted(3, &vec![7; 100000], 20));
        let mut policy = Interleave {
            steps: 2,
            chunk: 512,
            ..Default::default()
        };
        for round in 0..196 {
            let lens: Vec<_> = slots.iter().map(|s| s.pos as usize).collect();
            for turn in 0..3 {
                let plan = policy.speculate(&slots, &lens, 262144, 128, 8, 15, 0.9, 20);
                assert_eq!(plan.map(|p| p.slots), (turn < 2).then_some(vec![0, 1, 2]));
            }
            let batch = policy.normal(&slots, 1024, 1024, 262144, 4096).unwrap();
            assert!((4..=515).contains(&batch.len()));
            commit_step(
                &mut slots,
                &batch,
                &vec![1000 + round; batch.n_sample()],
                &stop_cfg(),
                262144,
            )
            .unwrap();
        }
        assert_eq!(slots[3].state, GlimmerSlotState::Decode);
        assert_eq!(slots[3].pos, 100000);
        assert_eq!(slots[3].next_token, 1195);
    }

    #[test]
    fn interleave_fair_mixed_width_and_off() {
        let mut slots = spec_slots(21, 10, 100);
        slots[1].max_new_tokens = 1;
        let mut lens = vec![10; 21];
        lens[2] = usize::MAX;
        lens[3] = 9;
        for i in 21..24 {
            slots.push(admitted(i, &[7; 200], 10));
        }
        let mut policy = Interleave::default();
        assert!(policy
            .speculate(&slots, &lens, 4096, 128, 8, 15, 0.9, 20)
            .is_none());
        assert_eq!(
            policy
                .normal(&slots, 24, 64, 4096, 8)
                .unwrap_or_else(|| plan_step_batch_with_max_chunk(&slots, 24, 64, 4096, 8)),
            plan_step_batch(&slots, 24, 64, 4096)
        );
        policy.steps = 1;
        policy.chunk = 32;
        let mut seen = [false; 21];
        for i in 21..24 {
            let plan = policy
                .speculate(&slots, &lens, 4096, 128, 8, 15, 0.9, 20)
                .unwrap();
            assert_eq!(plan.slots.len(), 8);
            for id in plan.slots {
                seen[id] = true;
            }
            let batch = policy.normal(&slots, 24, 64, 4096, 8).unwrap();
            assert_eq!(batch.len(), 24);
            assert!(batch.rows[21..].iter().all(|r| r.slot == i));
            for id in 0..21 {
                assert_eq!(batch.rows[id].slot, id);
            }
        }
        for id in 0..21 {
            assert_eq!(seen[id], !matches!(id, 1..=3 | 20));
        }
    }

    #[test]
    fn can_speculate_batch_policy_and_bounds() {
        let slots = spec_slots(1, 10, 100);
        let committed = vec![10usize; 1];
        let plan = can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 8, 0.9, 16).unwrap();
        assert_eq!(plan.slots, vec![0]);
        assert_eq!(plan.draft_k, 8, "min(adaptive 15, max_k 8)");
        assert_eq!(plan.rows, 9);
        assert_eq!(plan.anchor_tokens, vec![500]);
        assert_eq!(plan.positions, vec![10]);

        // max_k caps adaptive (B=1 high rate adaptive cap is 15).
        let p15 =
            can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 100, 0.9, 16).unwrap();
        assert_eq!(p15.draft_k, 15);
        assert_eq!(p15.rows, 16);

        // Batched adaptive K (B=16 cap 4; B=4 stays in 12..=15 to fill the free
        // M=64 cuBLASLt verify tile, capped by max_k; B=8 halves 6 -> 3 at rate 0.5).
        let b16 = spec_slots(16, 10, 100);
        let c16 = vec![10usize; 16];
        let p = can_speculate_batch(true, &b16, &c16, 4096, 512, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 4);
        assert_eq!(p.rows, 16 * 5);
        let b4 = spec_slots(4, 10, 100);
        let c4 = vec![10usize; 4];
        let p = can_speculate_batch(true, &b4, &c4, 4096, 512, 16, 8, 0.5, 16).unwrap();
        assert_eq!(p.draft_k, 8, "B=4 low-rate adaptive 12 capped by max_k 8");
        let p15 = can_speculate_batch(true, &b4, &c4, 4096, 512, 16, 15, 0.5, 16).unwrap();
        assert_eq!(p15.draft_k, 12);
        assert_eq!(p15.rows, 4 * 13);
        let b8 = spec_slots(8, 10, 100);
        let c8 = vec![10usize; 8];
        let p8 = can_speculate_batch(true, &b8, &c8, 4096, 512, 16, 12, 0.5, 16).unwrap();
        assert_eq!(p8.draft_k, 3);

        // min_remaining_budget - 1 caps k.
        let tight = spec_slots(1, 10, 3);
        let p = can_speculate_batch(true, &tight, &[10], 4096, 64, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 2);

        // Rejections.
        assert!(can_speculate_batch(false, &slots, &committed, 4096, 64, 16, 8, 0.9, 16).is_none());
        assert!(can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 8, 0.1, 16).is_none());
        assert!(can_speculate_batch(true, &slots, &committed, 4096, 64, 0, 8, 0.9, 16).is_none());
        assert!(can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 0, 0.9, 16).is_none());
        assert!(can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 8, 0.9, 0).is_none());
        // Prefill present blocks speculation for the whole batch.
        let mut mixed = spec_slots(1, 10, 100);
        mixed.push(admitted(1, &[1, 2, 3], 100));
        assert!(can_speculate_batch(true, &mixed, &[10, 0], 4096, 64, 16, 8, 0.9, 16).is_none());
        // Committed length must equal pos.
        assert!(can_speculate_batch(true, &slots, &[9], 4096, 64, 16, 8, 0.9, 16).is_none());
        // pos >= 1.
        let at_zero = spec_slots(1, 0, 100);
        assert!(can_speculate_batch(true, &at_zero, &[0], 4096, 64, 16, 8, 0.9, 16).is_none());
        // remaining budget >= 2 both at max_new and via generated.len().
        assert!(
            can_speculate_batch(true, &spec_slots(1, 10, 1), &[10], 4096, 64, 16, 8, 0.9, 16)
                .is_none()
        );
        let mut used = spec_slots(1, 10, 5);
        used[0].generated = vec![1, 2, 3, 4];
        assert!(can_speculate_batch(true, &used, &[10], 4096, 64, 16, 8, 0.9, 16).is_none());
        // Non-greedy rejected; top_k == 1 counts as greedy.
        let mut sampled = spec_slots(1, 10, 100);
        sampled[0].sampling = GlimmerSamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            seed: 1,
            ..GlimmerSamplingParams::greedy()
        };
        // Sampled slots (temperature > 0) are eligible via exact independent-sample verification.
        assert!(can_speculate_batch(true, &sampled, &[10], 4096, 64, 16, 8, 0.9, 16).is_some());
        sampled[0].sampling.top_k = 1;
        assert!(can_speculate_batch(true, &sampled, &[10], 4096, 64, 16, 8, 0.9, 16).is_some());
        // Context bound: pos + k + 1 < max_ctx (strict).
        assert!(
            can_speculate_batch(true, &slots, &committed, 10 + 8 + 1, 64, 16, 8, 0.9, 16).is_none()
        );
        assert!(
            can_speculate_batch(true, &slots, &committed, 10 + 8 + 2, 64, 16, 8, 0.9, 16).is_some()
        );
        // Row budget clamps draft_k to floor(max_rows / n) - 1 instead of
        // rejecting: B=4 @ rate 0.5 wants k=5 (24 rows).
        let b4c = vec![10usize; 4];
        let p = can_speculate_batch(true, &b4, &b4c, 4096, 23, 16, 8, 0.5, 16).unwrap();
        assert_eq!(p.draft_k, 4, "floor(23/4)-1 = 4");
        assert_eq!(p.rows, 4 * 5);
        let p = can_speculate_batch(true, &b4, &b4c, 4096, 24, 16, 8, 0.5, 16).unwrap();
        assert_eq!(p.draft_k, 5);
        assert_eq!(p.rows, 24);
        // No room for even one draft row -> None.
        assert!(can_speculate_batch(true, &b4, &b4c, 4096, 7, 16, 8, 0.5, 16).is_none());
        assert!(can_speculate_batch(true, &b4, &b4c, 4096, 8, 16, 8, 0.5, 16).is_some());
        // Batch cap.
        let b2 = spec_slots(2, 10, 100);
        assert!(can_speculate_batch(true, &b2, &[10, 10], 4096, 64, 1, 8, 0.9, 16).is_none());
    }

    #[test]
    fn can_speculate_batch_clamps_tight_b_max_slots_32() {
        // Regression: a 32-slot DFlash-2 server with B=4 used to disable
        // speculation entirely (`4*(8+1) = 36 > 32`). Now draft_k clamps.
        let b4 = spec_slots(4, 10, 100);
        let c4 = vec![10usize; 4];
        let p = can_speculate_batch(true, &b4, &c4, 4096, 32, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 7, "floor(32/4)-1 = 7");
        assert_eq!(p.rows, 32);

        // With the 128-row DFlash-2 logits budget, B=4/8/16 run full adaptive K.
        let b4 = spec_slots(4, 10, 100);
        let p = can_speculate_batch(true, &b4, &vec![10; 4], 4096, 128, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 8, "max_k=8 caps adaptive B=4 k=10");
        let b8 = spec_slots(8, 10, 100);
        let p = can_speculate_batch(true, &b8, &vec![10; 8], 4096, 128, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 6);
        assert_eq!(p.rows, 8 * 7);
        let b16 = spec_slots(16, 10, 100);
        let p = can_speculate_batch(true, &b16, &vec![10; 16], 4096, 128, 16, 8, 0.9, 16).unwrap();
        assert_eq!(p.draft_k, 4);
        assert_eq!(p.rows, 16 * 5);
    }

    #[test]
    fn can_speculate_batch_skips_slots_outside_drafter_rings() {
        // Ring of 2: decoding slots 0,1 speculate; idle high slots are ignored.
        let mut slots = spec_slots(2, 10, 100);
        slots.push(GlimmerSlotRuntime::new(2));
        let committed = vec![10usize; 3];
        let p = can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 8, 0.9, 2).unwrap();
        assert_eq!(p.slots, vec![0, 1]);

        // A decoding slot with id >= ring_slots forces normal non-speculative
        // target decode for the step (clean skip, no drafter call).
        let mut slots = spec_slots(3, 10, 100);
        slots[0].slot_id = 0;
        slots[1].slot_id = 1;
        slots[2].slot_id = 2;
        let committed = vec![10usize; 3];
        assert!(can_speculate_batch(true, &slots, &committed, 4096, 64, 16, 8, 0.9, 2).is_none());
        // Ring cap smaller than batch cap is also rejected above ring_slots.
        let rings = ring_slots_for(256, 16);
        assert_eq!(rings, 16);
        let b16 = spec_slots(16, 10, 100);
        assert!(
            can_speculate_batch(true, &b16, &vec![10; 16], 4096, 128, 16, 8, 0.9, rings).is_some()
        );
        let b17 = spec_slots(17, 10, 100);
        assert!(
            can_speculate_batch(true, &b17, &vec![10; 17], 4096, 128, 16, 8, 0.9, rings).is_none()
        );
    }

    #[test]
    fn speculative_verdict_preserves_kv_and_tap_position_invariant() {
        let k = 8usize;
        for &accepted in &[0usize, 1, k / 2, k] {
            let mut s = decoding(0, 10, 77, 100);
            let draft: Vec<i32> = (0..k).map(|j| 1000 + j as i32).collect();
            let mut verify = vec![99i32; k + 1];
            for j in 0..accepted {
                verify[j] = draft[j];
            }
            if accepted < k {
                verify[accepted] = draft[accepted] + 50; // mismatch correction
            } else {
                verify[k] = 4242; // bonus token
            }
            let committed_before = 10usize;
            let pos_before = s.pos;
            let v =
                apply_speculative_verdict(&mut s, pos_before, &draft, &verify, &stop_cfg(), 4096)
                    .unwrap();
            assert_eq!(v.n_accepted, accepted);
            assert_eq!(v.emitted.len(), accepted + 1);
            // Valid KV/tap rows are rows 0..=accepted (anchor + accepted drafts).
            assert_eq!(v.n_commit, accepted + 1);
            assert_eq!(v.new_pos, pos_before + accepted as i32 + 1);
            assert_eq!(s.pos, v.new_pos);
            assert_eq!(s.state, GlimmerSlotState::Decode);
            assert!(!v.finished && v.stop_reason.is_none());
            assert_eq!(s.next_token, *v.emitted.last().unwrap());
            assert_eq!(s.generated, v.emitted);
            let mut expected = draft[..accepted].to_vec();
            expected.push(verify[accepted]);
            assert_eq!(v.emitted, expected);
            let committed_after = committed_before + v.n_commit;
            assert_eq!(
                committed_after, s.pos as usize,
                "drafter committed == slot pos"
            );
            // Every committed tap row maps to positions pos_i .. new_pos.
            assert_eq!(v.new_pos as usize - pos_before as usize, v.n_commit);
        }
    }

    #[test]
    fn speculative_verdict_truncates_on_early_stop_token() {
        let stop = stop_cfg();
        let k = 8usize;
        // EOS inside the accepted draft prefix (index 2 of 5 accepted drafts).
        let mut draft: Vec<i32> = (0..k).map(|j| 1000 + j as i32).collect();
        draft[2] = stop.eos;
        let mut verify = vec![7i32; k + 1];
        for j in 0..5 {
            verify[j] = draft[j];
        }
        verify[5] = 8888;
        let mut s = decoding(0, 10, 77, 100);
        let v = apply_speculative_verdict(&mut s, 10, &draft, &verify, &stop, 4096).unwrap();
        assert_eq!(v.n_accepted, 5, "draft verification still matched 5");
        assert_eq!(v.emitted, vec![draft[0], draft[1], stop.eos]);
        assert_eq!(v.n_commit, 3, "only rows 0..=2 are valid");
        assert_eq!(v.new_pos, 13);
        assert_eq!(s.pos, 13);
        assert!(v.finished);
        assert_eq!(v.stop_reason, Some(GlimmerStopReason::Eos));
        assert_eq!(s.state, GlimmerSlotState::Finished);
        assert_eq!(s.generated, v.emitted);
        assert_eq!(s.next_token, stop.eos);
        assert_eq!(10 + v.n_commit, s.pos as usize);

        // EOS on the bonus token (all k drafts accepted): all k+1 rows valid.
        let draft2: Vec<i32> = (0..k).map(|j| 2000 + j as i32).collect();
        let mut verify2 = vec![7i32; k + 1];
        verify2[..k].copy_from_slice(&draft2);
        verify2[k] = stop.eos;
        let mut s2 = decoding(0, 10, 77, 100);
        let v2 = apply_speculative_verdict(&mut s2, 10, &draft2, &verify2, &stop, 4096).unwrap();
        assert_eq!(v2.n_accepted, k);
        assert_eq!(v2.emitted.len(), k + 1);
        assert_eq!(v2.n_commit, k + 1);
        assert_eq!(v2.new_pos, 10 + k as i32 + 1);
        assert_eq!(s2.pos, v2.new_pos);
        assert!(v2.finished);
        assert_eq!(v2.stop_reason, Some(GlimmerStopReason::Eos));
        assert_eq!(10 + v2.n_commit, s2.pos as usize);

        // max_new_tokens truncation in the middle of emitted tokens.
        let draft3: Vec<i32> = (0..k).map(|j| 3000 + j as i32).collect();
        let mut verify3 = vec![7i32; k + 1];
        verify3[..k].copy_from_slice(&draft3);
        verify3[k] = 9000;
        let mut s3 = decoding(0, 10, 77, 5);
        s3.generated = vec![11, 12]; // remaining budget = 3
        let v3 = apply_speculative_verdict(&mut s3, 10, &draft3, &verify3, &stop, 4096).unwrap();
        assert_eq!(v3.emitted.len(), 3);
        assert_eq!(v3.n_commit, 3);
        assert_eq!(v3.new_pos, 13);
        assert_eq!(s3.pos, 13);
        assert!(v3.finished);
        assert_eq!(v3.stop_reason, Some(GlimmerStopReason::MaxTokens));
        assert_eq!(s3.generated.len(), 5);
        assert_eq!(10 + v3.n_commit, s3.pos as usize);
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

    #[test]
    fn vision_row_map_spans_multi_chunk_prefill_exactly() {
        let img = GLIMMER_IMAGE_TOKEN_ID as i32;
        let img_positions = [3usize, 4, 2047, 2048, 2099];
        let mut prompt = vec![7i32; 2100];
        for &p in &img_positions {
            prompt[p] = img;
        }
        let map = build_vision_row_map(&prompt, img_positions.len()).unwrap();
        for (k, &p) in img_positions.iter().enumerate() {
            assert_eq!(map[p], k as u32, "pos {p}");
        }
        assert!(map
            .iter()
            .enumerate()
            .all(|(p, &m)| { m == u32::MAX || img_positions.contains(&p) }));

        // Multi-chunk prefill with prefill_chunk = 2048: the first chunk sees
        // image rows 0..3 at their exact batch rows, the second chunk rows 3..5.
        let mut slots = vec![admitted(0, &prompt, 4)];
        slots[0].vision_row_map = map;
        let b1 = plan_step_batch(&slots, 2048, 2048, 4096);
        assert_eq!(b1.len(), 2048);
        let chunk1: Vec<(usize, usize)> = b1
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                slots[r.slot]
                    .vision_row_for_prompt_pos(r.pos as usize)
                    .map(|e| (i, e))
            })
            .collect();
        assert_eq!(chunk1, vec![(3, 0), (4, 1), (2047, 2)]);
        let cfg = stop_cfg();
        // Intermediate chunk: no sampled row.
        commit_step(&mut slots, &b1, &[], &cfg, 4096).unwrap();
        assert_eq!(slots[0].prompt_cursor, 2048);
        let b2 = plan_step_batch(&slots, 2048, 2048, 4096);
        assert_eq!(b2.len(), 52);
        assert_eq!(b2.n_sample(), 1);
        let chunk2: Vec<(usize, usize)> = b2
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                slots[r.slot]
                    .vision_row_for_prompt_pos(r.pos as usize)
                    .map(|e| (i, e))
            })
            .collect();
        // Positions 2048 and 2099 map to emb rows 3 and 4 (relative to chunk
        // start 2048 they are at batch rows 0 and 51).
        assert_eq!(chunk2, vec![(0, 3), (51, 4)]);
    }

    #[test]
    fn vision_count_mismatches_and_stray_image_tokens_are_hard_errors() {
        let img = GLIMMER_IMAGE_TOKEN_ID as i32;
        let prompt = [1i32, img, 2, img, 3]; // 2 image positions
        assert!(build_vision_row_map(&prompt, 2).is_ok());
        assert!(build_vision_row_map(&prompt, 1).is_err());
        assert!(build_vision_row_map(&prompt, 3).is_err());
        // Vision rows with no image tokens.
        let emb = GlimmerVisionEmbeddings::new(vec![0.0f32; 4], 4).unwrap();
        assert!(validate_vision_prompt(&[1, 2, 3], Some(&emb)).is_err());
        // Stray image token without vision embeddings.
        assert!(validate_vision_prompt(&prompt, None).is_err());
        // Text-only prompt + no vision is a no-op.
        assert_eq!(validate_vision_prompt(&[1, 2, 3], None).unwrap().len(), 0);
    }

    #[test]
    fn unsynced_short_donor_does_not_poison_dflash2_and_long_unsynced_still_reuses() {
        let mut pool = GlimmerSlotPool::new(12, 16384);
        // Slot 0: Finished at pos=150, but drafter ring is unsynced (committed=0, e.g. post-burst).
        let short_p: Vec<i32> = (1..=150).collect();
        pool.admit_at(0, &short_p, GlimmerSamplingParams::greedy(), 16, 0)
            .unwrap();
        pool.slots[0].pos = 150;
        pool.slots[0].state = GlimmerSlotState::Finished;

        // Fresh prompt sharing a 30-token template header: must NOT copy from unsynced slot 0
        // (30 < GLIMMER_DF2_UNSYNCED_REUSE_MIN), so DFlash-2 stays synced and heals the pool.
        let mut fresh_p: Vec<i32> = (1..=30).collect();
        fresh_p.extend(500..600);
        let committed = vec![0usize; 8];
        let d1 = plan_prefix_admit_vision_df2(
            &pool,
            &fresh_p,
            None,
            true,
            Some(8),
            Some((&committed, 4096, 2048)),
            2048,
            6144,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(
            d1.donor, None,
            "short unsynced stub must not poison DFlash-2"
        );
        assert_eq!(d1.start_pos, 0);

        // Slot 1: synced at 100 tokens; Slot 9 (outside ring): unsynced at 150 tokens.
        // Synced donor must win because extra_saved (50) < 2048.
        let p100: Vec<i32> = (1..=100).collect();
        pool.admit_at(1, &p100, GlimmerSamplingParams::greedy(), 16, 0)
            .unwrap();
        pool.slots[1].pos = 100;
        pool.slots[1].state = GlimmerSlotState::Finished;
        pool.admit_at(9, &short_p, GlimmerSamplingParams::greedy(), 16, 0)
            .unwrap();
        pool.slots[9].pos = 150;
        pool.slots[9].state = GlimmerSlotState::Finished;
        let mut committed2 = vec![0usize; 8];
        committed2[1] = 100;
        let mut q180: Vec<i32> = (1..=150).collect();
        q180.extend(900..930);
        let d2 = plan_prefix_admit_vision_df2(
            &pool,
            &q180,
            None,
            true,
            Some(8),
            Some((&committed2, 4096, 2048)),
            2048,
            6144,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d2.donor.map(|m| (m.slot, m.matched_len)), Some((1, 100)));

        // Long warm conversation (3000 tokens >= 2048) on an unsynced donor still reuses KV
        // cleanly (preserving MOD-735 instant TTFT on long contexts).
        let long_p: Vec<i32> = (1000..4000).collect();
        pool.admit_at(2, &long_p, GlimmerSamplingParams::greedy(), 16, 0)
            .unwrap();
        pool.slots[2].pos = 3000;
        pool.slots[2].state = GlimmerSlotState::Finished;
        let mut long_q = long_p.clone();
        long_q.extend(9000..9050);
        let d3 = plan_prefix_admit_vision_df2(
            &pool,
            &long_q,
            None,
            true,
            Some(8),
            Some((&committed2, 4096, 2048)),
            2048,
            6144,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d3.donor.map(|m| (m.slot, m.matched_len)), Some((2, 3000)));
    }

    #[test]
    fn stalled_active_donor_with_uncommitted_ring_yields_no_donor() {
        // MOD-746: a round stalls mid-stream; the gateway retries it while
        // the donor slot is still Decode (not Finished) and its drafter ring
        // never committed (committed=0). A 30-token prefix match against
        // such a donor must not be reported — admission takes a fresh slot
        // instead of failing in copy_slot_ring_from.
        let mut pool = GlimmerSlotPool::new(12, 16384);
        let p: Vec<i32> = (1..=200).collect();
        pool.admit_at(4, &p, GlimmerSamplingParams::greedy(), 16, 0)
            .unwrap();
        pool.slots[4].pos = 200;
        pool.slots[4].state = GlimmerSlotState::Decode;

        let mut retry: Vec<i32> = (1..=30).collect();
        retry.extend(500..600);
        let committed = vec![0usize; 8];
        let d = plan_prefix_admit_vision_df2(
            &pool,
            &retry,
            None,
            true,
            Some(8),
            Some((&committed, 4096, 2048)),
            2048,
            6144,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(
            d.donor, None,
            "uncommitted active donor must not be matched"
        );
        assert_eq!(d.start_pos, 0);
    }

    #[test]
    fn vision_admit_disables_prefix_reuse_and_vision_donors_are_skipped() {
        let img = GLIMMER_IMAGE_TOKEN_ID as i32;
        let mut prompt = vec![5i32; 64];
        prompt[10] = img;
        let emb = GlimmerVisionEmbeddings::new(vec![0.25f32; 4], 4).unwrap();
        let mut pool = GlimmerSlotPool::new(4, 4096);
        pool.admit_at_with_vision(0, &prompt, GlimmerSamplingParams::greedy(), 8, 0, Some(emb))
            .unwrap();
        assert_eq!(pool.slots[0].vision_row_map[10], 0);
        assert!(pool.slots[0].vision_row_for_prompt_pos(10).is_some());
        assert!(pool.slots[0].vision_row_for_prompt_pos(11).is_none());
        // Vision prompts with identical embeddings CAN reuse the full prefix (including image KV),
        // while different image embeddings stop matching at the differing `<|patch|>` position.
        pool.slots[0].state = GlimmerSlotState::Finished;
        pool.slots[0].pos = prompt.len() as i32;
        pool.slots[0].prompt_cursor = prompt.len();
        let emb_same = GlimmerVisionEmbeddings::new(vec![0.25f32; 4], 4).unwrap();
        let emb_diff = GlimmerVisionEmbeddings::new(vec![0.5f32; 4], 4).unwrap();
        let m_same = pool
            .find_prefix_match_bounded_vision(&prompt, Some(&emb_same), Some(2), 16, 2048, 4096)
            .expect("identical image embeddings must match");
        assert_eq!(m_same.slot, 0);
        assert_eq!(m_same.matched_len, prompt.len() - 1);
        // Different image embedding stops at pos 10 (< min_len 16) -> no reuse past mismatched image.
        assert!(pool
            .find_prefix_match_bounded_vision(&prompt, Some(&emb_diff), Some(2), 16, 2048, 4096)
            .is_none());
        // Text-only caller without vision embeddings also stops at pos 10 (< min_len 16).
        assert!(pool.find_prefix_match(&prompt, Some(2), 16).is_none());
        // Reset clears the vision state.
        pool.release(0);
        assert!(pool.slots[0].vision_embeddings.is_none());
        assert!(pool.slots[0].vision_row_map.is_empty());
    }

    /// Mark `slot` Finished with `prompt` + `generated` as its valid KV.
    /// A finished turn with `G` generated tokens has KV for `G - 1` of them
    /// (the last sampled token is never fed), so `pos = prompt + G - 1`.
    fn finish_with_turn(
        pool: &mut GlimmerSlotPool,
        slot: usize,
        prompt: &[i32],
        generated: &[i32],
    ) {
        let s = &mut pool.slots[slot];
        s.prompt = prompt.to_vec();
        s.generated = generated.to_vec();
        s.prompt_cursor = prompt.len();
        s.pos = (prompt.len() + generated.len().saturating_sub(1)) as i32;
        s.next_token = generated.last().copied().unwrap_or(0);
        s.prefix_hash = prefix_hash(prompt);
        s.state = GlimmerSlotState::Finished;
        s.stop_reason = Some(GlimmerStopReason::Eos);
    }

    #[test]
    fn zero_copy_self_reuse_matches_prompt_plus_generated_in_place() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        let turn1_prompt: Vec<i32> = (0..64).collect();
        let generated = [200, 201, 202];
        // Slot 0 finished after generating `generated`; KV holds prompt+[200,201].
        finish_with_turn(&mut pool, 0, &turn1_prompt, &generated);
        let turn1_kv_len = 66usize;
        assert_eq!(pool.slots[0].pos, turn1_kv_len as i32);
        assert_eq!(
            pool.slots[0].kv_tokens(),
            [&turn1_prompt[..], &[200, 201]].concat()
        );

        let mut turn2_prompt = turn1_prompt.clone();
        turn2_prompt.extend_from_slice(&generated);
        turn2_prompt.extend_from_slice(&[900, 901, 902, 903, 904]);
        assert_eq!(turn2_prompt.len(), 72);

        // The donor match includes the assistant turn (prompt + generated),
        // not just Turn 1's prompt (64 tokens).
        let m = pool.find_prefix_match(&turn2_prompt, None, 16).unwrap();
        assert_eq!(m.slot, 0);
        assert_eq!(m.matched_len, turn1_kv_len);

        // With DFlash-2 loaded (slot 0 is inside the 2 rings): self-reuse.
        let d = plan_prefix_admit(
            &pool,
            &turn2_prompt,
            false,
            true,
            Some(2),
            2048,
            4096,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d.slot, 0, "Finished in-ring donor is admitted in place");
        assert_eq!(
            d.donor,
            Some(GlimmerPrefixMatch {
                slot: 0,
                matched_len: turn1_kv_len
            })
        );
        assert_eq!(d.start_pos, turn1_kv_len);
        assert!(d.zero_copy(), "no KV bytes copied");

        // Without DFlash-2: same zero-copy self-reuse.
        let d_plain = plan_prefix_admit(
            &pool,
            &turn2_prompt,
            false,
            true,
            None,
            2048,
            4096,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d_plain.slot, 0);
        assert!(d_plain.zero_copy());
        assert_eq!(d_plain.start_pos, turn1_kv_len);

        // Reuse disabled (config off) admits a fresh slot at position 0.
        let d_off = plan_prefix_admit(
            &pool,
            &turn2_prompt,
            false,
            false,
            Some(2),
            2048,
            4096,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(
            d_off.slot, 1,
            "ring-preference picks the next Free ring slot"
        );
        assert_eq!(d_off.donor, None);
        assert_eq!(d_off.start_pos, 0);
        assert!(!d_off.zero_copy());
    }

    #[test]
    fn concurrent_sessions_copy_prefix_from_active_donor_into_free_slot() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        let shared: Vec<i32> = (0..120).collect();
        let s0 = pool
            .admit(&shared, GlimmerSamplingParams::greedy(), 16)
            .unwrap();
        pool.slots[s0].state = GlimmerSlotState::Decode;
        pool.slots[s0].prompt_cursor = shared.len();
        pool.slots[s0].pos = shared.len() as i32;

        let mut prompt = shared.clone();
        prompt.extend_from_slice(&[900; 10]);
        let d = plan_prefix_admit(
            &pool,
            &prompt,
            false,
            true,
            Some(2),
            2048,
            4096,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        // Active donor cannot be reused in place; copy into a free ring slot.
        assert_eq!(d.slot, 1);
        assert_eq!(
            d.donor,
            Some(GlimmerPrefixMatch {
                slot: 0,
                matched_len: 120
            })
        );
        assert_eq!(d.start_pos, 120);
        assert!(!d.zero_copy());

        // Donor outside the drafter rings cannot self-reuse; copies into ring slot.
        let mut pool2 = GlimmerSlotPool::new(4, 4096);
        let s1 = 1usize;
        finish_with_turn(&mut pool2, s1, &shared, &[]);
        let mut prompt2 = shared.clone();
        prompt2.extend_from_slice(&[7; 4]);
        let d2 = plan_prefix_admit(
            &pool2,
            &prompt2,
            false,
            true,
            Some(1),
            2048,
            4096,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(
            d2.slot, 0,
            "outside-ring Finished donor is copied into ring slot 0"
        );
        assert_eq!(d2.donor.map(|m| m.slot), Some(s1));
        assert_eq!(d2.start_pos, 120);
        assert!(!d2.zero_copy());
    }

    #[test]
    fn swa_wrapped_donor_and_vision_prompts_disable_prefix_reuse() {
        let mut pool = GlimmerSlotPool::new(4, 4096);
        let prompt: Vec<i32> = (0..100).collect();
        let _ = pool
            .admit(&prompt, GlimmerSamplingParams::greedy(), 16)
            .unwrap();
        // Donor advanced far past the shared prefix -> ring clobbered it.
        pool.slots[0].state = GlimmerSlotState::Finished;
        pool.slots[0].prompt_cursor = 100;
        pool.slots[0].pos = 5000;
        pool.slots[0].generated = vec![5; 4900];
        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&[9, 9, 9]);
        // Default (unbounded) matcher still finds the token prefix ...
        assert_eq!(
            pool.find_prefix_match(&prompt2, None, 16)
                .unwrap()
                .matched_len,
            100
        );
        // ... but the SWA ring guard rejects a donor that wrapped away the
        // target window (5000 - 2560 = 2440 > 100 - 2048 = 0).
        assert!(pool
            .find_prefix_match_bounded(&prompt2, None, 16, 2048, 2560)
            .is_none());
        // With enough ring capacity the donor is intact again.
        assert_eq!(
            pool.find_prefix_match_bounded(&prompt2, None, 16, 2048, 8192)
                .unwrap()
                .matched_len,
            100
        );
        let d_wrapped = plan_prefix_admit(
            &pool,
            &prompt2,
            false,
            true,
            Some(2),
            2048,
            2560,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d_wrapped.donor, None, "wrapped donor rejected");
        assert_eq!(d_wrapped.start_pos, 0);

        // Vision prompts never reuse a prefix even with an otherwise perfect donor.
        let d_vis = plan_prefix_admit(
            &pool,
            &prompt2,
            true,
            true,
            Some(2),
            2048,
            8192,
            GLIMMER_MIN_PREFIX_REUSE,
        )
        .unwrap();
        assert_eq!(d_vis.donor, None);
        assert_eq!(d_vis.start_pos, 0);
    }
    #[test]
    fn lru_eviction_preserves_hot_slot0_and_evicts_oldest_finished() {
        let mut pool = GlimmerSlotPool::new(4, 1024);
        let p0: Vec<i32> = (10..50).collect();
        let p1: Vec<i32> = (100..140).collect();
        let p2: Vec<i32> = (200..240).collect();
        let p3: Vec<i32> = (300..340).collect();
        for (i, pr) in [&p0, &p1, &p2, &p3].iter().enumerate() {
            pool.admit_at(i, pr, GlimmerSamplingParams::greedy(), 16, 0)
                .unwrap();
            pool.finish(i, GlimmerStopReason::StopToken);
        }
        // Refresh slot 0 so slot 1 becomes the least-recently-used finished slot.
        pool.touch(0);
        assert_eq!(pool.free_slot(), Some(1));

        // plan_prefix_admit_vision_df2 with 3 ring slots must also evict LRU (slot 1),
        // never clobbering freshly touched slot 0.
        let p_new: Vec<i32> = (900..940).collect();
        let dec =
            plan_prefix_admit_vision_df2(&pool, &p_new, None, true, Some(3), None, 4096, 6144, 16)
                .unwrap();
        assert_eq!(dec.slot, 1);
    }

    #[test]
    fn resolve_dflash2_ring_slots_respects_override_and_bounds() {
        assert_eq!(resolve_dflash2_ring_slots(32, 8, None), 8);
        assert_eq!(resolve_dflash2_ring_slots(32, 8, Some(20)), 20);
        assert_eq!(resolve_dflash2_ring_slots(32, 8, Some(64)), 32);
        assert_eq!(resolve_dflash2_ring_slots(32, 8, Some(2)), 8);
    }

    #[test]
    fn df2_tail_recovery_start_bounds_and_swa_guard() {
        // Out-of-ring donor with small slack: backing up to prompt_len - 2048 fits SWA cap.
        assert_eq!(
            df2_tail_recovery_start(50_000, 49_500, 49_600 - 6144, 2048, 4096),
            Some(47_952)
        );
        // New tail already >= 2048 tokens: zero extra prefill required.
        assert_eq!(
            df2_tail_recovery_start(50_000, 47_000, 47_500 - 6144, 2048, 4096),
            Some(47_000)
        );
        // Donor ran far past matched_len: backing up violates target SWA ring -> None.
        assert_eq!(
            df2_tail_recovery_start(50_000, 49_500, 50_500 - 6144, 2048, 4096),
            None
        );
        // Short prompt <= df2_window -> restart from 0 cleanly.
        assert_eq!(df2_tail_recovery_start(1000, 900, 0, 2048, 4096), Some(0));
    }

    #[test]
    fn overlay_id_prefix_isolation_and_batch_homogeneity() {
        let prompt: Vec<i32> = (100..140).collect();

        // 1. prefix_hash_with_overlay isolates identical token streams per overlay_id.
        assert_eq!(prefix_hash_with_overlay(0, &prompt), prefix_hash(&prompt));
        assert_ne!(
            prefix_hash_with_overlay(0, &prompt),
            prefix_hash_with_overlay(1, &prompt)
        );
        assert_ne!(
            prefix_hash_with_overlay(1, &prompt),
            prefix_hash_with_overlay(2, &prompt)
        );

        // 2. Prefix match & admit gate strictly on `donor.overlay_id == req_overlay_id`.
        let mut pool = GlimmerSlotPool::new(4, 256);
        pool.admit_at_with_vision_and_overlay(
            0,
            &prompt,
            GlimmerSamplingParams::greedy(),
            16,
            0,
            None,
            1,
            None,
        )
        .unwrap();
        pool.slots[0].prompt_cursor = prompt.len();
        pool.slots[0].pos = prompt.len() as i32;
        pool.slots[0].state = GlimmerSlotState::Finished;

        // Request with overlay_id = 0 or 2 MUST NOT match donor at overlay_id = 1.
        assert!(pool
            .find_prefix_match_bounded_vision_df2_overlay(
                &prompt,
                None,
                None,
                16,
                0,
                usize::MAX,
                None,
                0
            )
            .is_none());
        assert!(pool
            .find_prefix_match_bounded_vision_df2_overlay(
                &prompt,
                None,
                None,
                16,
                0,
                usize::MAX,
                None,
                2
            )
            .is_none());
        let d0 = plan_prefix_admit_vision_df2_overlay(
            &pool,
            &prompt,
            None,
            true,
            None,
            None,
            0,
            usize::MAX,
            16,
            0,
        )
        .unwrap();
        assert_eq!(d0.donor, None);
        assert_eq!(d0.start_pos, 0);

        // Request with matching overlay_id = 1 DOES reuse slot 0 zero-copy.
        let d1 = plan_prefix_admit_vision_df2_overlay(
            &pool,
            &prompt,
            None,
            true,
            None,
            None,
            0,
            usize::MAX,
            16,
            1,
        )
        .unwrap();
        assert!(d1.zero_copy());
        assert_eq!(d1.slot, 0);
        assert_eq!(d1.start_pos, prompt.len() - 1);

        // 3. plan_step_batch_with_max_chunk enforces single-overlay_id batch homogeneity.
        let mut slots = vec![
            decoding(0, 10, 42, 8),
            decoding(1, 10, 43, 8),
            admitted(2, &[1, 2, 3, 4], 8),
            admitted(3, &[5, 6, 7, 8], 8),
        ];
        slots[0].overlay_id = 1;
        slots[1].overlay_id = 2;
        slots[2].overlay_id = 1;
        slots[3].overlay_id = 2;

        let batch = plan_step_batch_with_max_chunk(&slots, 64, 32, 256, 32);
        assert_eq!(batch.overlay_id, 1);
        let scheduled_slots: Vec<usize> = batch.rows.iter().map(|r| r.slot).collect();
        assert!(scheduled_slots.contains(&0));
        assert!(scheduled_slots.contains(&2));
        assert!(!scheduled_slots.contains(&1));
        assert!(!scheduled_slots.contains(&3));
        for r in &batch.rows {
            assert_eq!(slots[r.slot].overlay_id, batch.overlay_id);
        }
    }

    #[test]
    fn dflash2_commit_taps_requires_base_overlay_id() {
        // A step that touches a ring slot commits taps only when overlay_id == 0.
        assert!(should_commit_dflash2_taps_for_batch(true, true, 0));

        // Any LoRA overlay step must NOT commit stale taps onto ring slots.
        assert!(!should_commit_dflash2_taps_for_batch(true, true, 1));
        assert!(!should_commit_dflash2_taps_for_batch(true, true, 42));

        // Without a drafter or a ring slot there is nothing to commit.
        assert!(!should_commit_dflash2_taps_for_batch(false, true, 0));
        assert!(!should_commit_dflash2_taps_for_batch(true, false, 0));
    }
}
