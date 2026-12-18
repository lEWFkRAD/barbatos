//! Qwen4 chat generation entrypoints, turn slot preparation, yielding prefill, decode loop, and `eval_topk_sync`.

#[derive(Debug)]
pub struct ContextOverflow {
    pub pos: usize,
    pub requested: usize,
    pub max_ctx: usize,
}
impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "context length exceeded: position {}, requested {}, max_ctx {}",
            self.pos, self.requested, self.max_ctx
        )
    }
}
impl std::error::Error for ContextOverflow {}
fn require_room(pos: usize, requested: usize, max_ctx: usize) -> Result<()> {
    if pos > max_ctx || requested > max_ctx - pos {
        return Err(ContextOverflow {
            pos,
            requested,
            max_ctx,
        }
        .into());
    }
    Ok(())
}
// Wire adapter contract: explicit -1 without an override uses Some(usize::MAX).
fn hop_budget(explicit: Option<usize>, ceiling: Option<usize>, default: usize) -> Option<usize> {
    match explicit {
        Some(usize::MAX) => ceiling,
        Some(n) => Some(n),
        None => (ceiling.is_some() && default > 0).then(|| default.max(128)),
    }
}
#[test]
fn physical_limits() {
    assert!(require_room(7, 1, 8).is_ok());
    for (p, n) in [(8, 1), (9, 0), (7, usize::MAX)] {
        assert!(require_room(p, n, 8).unwrap_err().is::<ContextOverflow>());
    }
    assert_eq!(hop_budget(None, Some(16000), 6144), Some(6144));
    assert_eq!(hop_budget(Some(usize::MAX), Some(16000), 6144), Some(16000));
}

use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_loader::{ChatMessage, ChatTemplateOptions};

use crate::dual_motor::MotorId;

use super::loop_guard::{
    decode_utf8_incremental, Qwen4GuardAction, Qwen4LoopGuard, Qwen4StopAction,
};
use super::runtime::Qwen4PeerRuntime;
use super::scheduler::{qwen4_async_overlap_enabled, Qwen4BatchReply};
use super::tir_runner::{
    parse_qwen4_tool_call, qwen4_fork_think_enabled, qwen4_tier0_tool_schemas,
    qwen4_tier1_kernel_tool_schemas, qwen4_tool_batch_prompt_suffix, Qwen4TirOptions,
};
use super::vision_preprocess::Qwen4ImagePreprocessor;
use super::vision_splice::{validate_vision_splice, Qwen4VisionEmbeddings, VisionChunkCursor};
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu, TopKLogitSummary};

/// Single alternative token entry inside OpenAI-compatible `logprobs.content[i].top_logprobs`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen4TopLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}

/// OpenAI-compatible per-token logprob entry (`choices[0].logprobs.content[i]`),
/// enriched with Barbatos full-vocab Shannon entropy and top-2 probability margin.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Qwen4TokenLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<Qwen4TopLogprob>,
    pub entropy: f32,
    pub margin: f32,
}

fn prob_to_logprob(prob: f32) -> f64 {
    let p = if prob.is_finite() {
        (prob as f64).clamp(1e-30, 1.0)
    } else {
        1e-30
    };
    p.ln()
}

pub(crate) fn build_qwen4_token_logprob<F>(
    token_bytes_fn: F,
    chosen_id: u32,
    summary: &TopKLogitSummary,
    top_logprobs_limit: usize,
) -> Qwen4TokenLogprob
where
    F: Fn(u32) -> Vec<u8>,
{
    let chosen_bytes = token_bytes_fn(chosen_id);
    let chosen_token = String::from_utf8_lossy(&chosen_bytes).into_owned();
    let mut chosen_prob: Option<f32> = None;
    let mut sum_topk: f64 = 0.0;
    let mut min_topk: f64 = 1.0;
    let mut top_logprobs = Vec::with_capacity(top_logprobs_limit.min(summary.token_ids.len()));

    for (idx, (&tid, &prob)) in summary
        .token_ids
        .iter()
        .zip(summary.probs.iter())
        .enumerate()
    {
        if tid == chosen_id && chosen_prob.is_none() {
            chosen_prob = Some(prob);
        }
        if prob.is_finite() && prob >= 0.0 {
            let pf = prob as f64;
            sum_topk += pf;
            if pf < min_topk {
                min_topk = pf;
            }
        }
        if idx < top_logprobs_limit {
            let b = token_bytes_fn(tid);
            let t = String::from_utf8_lossy(&b).into_owned();
            top_logprobs.push(Qwen4TopLogprob {
                token: t,
                logprob: prob_to_logprob(prob),
                bytes: b,
            });
        }
    }

    let chosen_logprob = match chosen_prob {
        Some(p) => prob_to_logprob(p),
        None => {
            let tail_mass = (1.0 - sum_topk).clamp(1e-30, min_topk.max(1e-30));
            tail_mass.ln()
        }
    };

    Qwen4TokenLogprob {
        token: chosen_token,
        logprob: chosen_logprob,
        bytes: chosen_bytes,
        top_logprobs,
        entropy: if summary.entropy.is_finite() {
            summary.entropy
        } else {
            0.0
        },
        margin: if summary.margin.is_finite() {
            summary.margin
        } else {
            0.0
        },
    }
}

const QWEN4_MAX_TOOL_CALL_BUF_BYTES: usize = 65_536;

/// Whether to skip injecting redundant native TIR tool schemas (`fs_inspect`, `kb_recall`,
/// `ctx_grep`/`ctx_lines`/`ctx_info`) when `intercept_enabled` is active and the outer harness
/// already exposes the transparently intercepted equivalents (`read_file`/`search_files`,
/// `hindsight_recall`). Defaults to `true` (`BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS=0` disables).
pub(crate) fn qwen4_dedup_tir_schemas_enabled() -> bool {
    std::env::var("BARBATOS_QWEN4_DEDUP_TIR_SCHEMAS")
        .map(|v| {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false") && !t.eq_ignore_ascii_case("off")
        })
        .unwrap_or(true)
}

/// Returns `true` when `tir_tool_name` is redundant in `<tools>` because `intercept_enabled`
/// already transparently intercepts equivalent outer harness tools in-GPU.
/// Note: `TirSessionFsm` still accepts direct calls to these native TIR tools if emitted.
pub(crate) fn is_redundant_tir_tool_schema(
    tir_tool_name: &str,
    intercept_enabled: bool,
    client_tool_names: &std::collections::HashSet<String>,
    dedup_enabled: bool,
) -> bool {
    if !dedup_enabled || !intercept_enabled {
        return false;
    }
    let has_outer_fs =
        client_tool_names.contains("read_file") && client_tool_names.contains("search_files");
    match tir_tool_name {
        "fs_inspect" | "ctx_grep" | "ctx_lines" | "ctx_info" => has_outer_fs,
        "kb_recall" => client_tool_names.contains("hindsight_recall"),
        _ => false,
    }
}

struct TurnGuard<'a>(&'a std::sync::atomic::AtomicUsize);
impl Drop for TurnGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Decrements `decoding_turns` on turn exit AND notifies `batch_cv` under a brief `batch_q`
/// lock so the batch driver never stalls up to `wait_cap` waiting for a finished lane.
struct DecodeTurnGuard<'a>(&'a Qwen4PeerRuntime);
impl Drop for DecodeTurnGuard<'_> {
    fn drop(&mut self) {
        self.0
            .decoding_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        let _g = self.0.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        self.0.batch_cv.notify_all();
    }
}

struct DecodePauseGuard<'a>(&'a Qwen4PeerRuntime);

impl<'a> DecodePauseGuard<'a> {
    fn pause(rt: &'a Qwen4PeerRuntime) -> Self {
        rt.decoding_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        rt.prefilling_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        {
            let _g = rt.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            rt.batch_cv.notify_all();
        }
        Self(rt)
    }
}

impl Drop for DecodePauseGuard<'_> {
    fn drop(&mut self) {
        self.0
            .prefilling_turns
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        self.0
            .decoding_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _g = self.0.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        self.0.batch_cv.notify_all();
    }
}

/// Reusable zero-allocation (after warmup) delta staging buffer allowing a decode worker to
/// enqueue step `N+1` onto the GPU batch driver BEFORE invoking potentially allocating/blocking
/// `on_delta` SSE callbacks (SGLang-style async overlap).
struct DeltaBatchBuf {
    buf: String,
    spans: Vec<(usize, usize, bool)>,
}

impl DeltaBatchBuf {
    fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: String::with_capacity(bytes),
            spans: Vec::with_capacity(8),
        }
    }

    #[inline]
    fn push(&mut self, text: &str, is_reasoning: bool) {
        if text.is_empty() {
            return;
        }
        let start = self.buf.len();
        self.buf.push_str(text);
        let end = self.buf.len();
        if let Some(last) = self.spans.last_mut() {
            if last.2 == is_reasoning && last.1 == start {
                last.1 = end;
                return;
            }
        }
        self.spans.push((start, end, is_reasoning));
    }

    #[inline]
    fn flush<F: FnMut(&str, bool)>(&mut self, on_delta: &mut F) {
        if self.spans.is_empty() {
            return;
        }
        for &(start, end, is_reasoning) in &self.spans {
            on_delta(&self.buf[start..end], is_reasoning);
        }
        self.spans.clear();
        self.buf.clear();
    }
}

#[inline]
fn flush_pending_tool_calls<G: FnMut(String, serde_json::Value)>(
    pending: &mut Vec<(String, serde_json::Value)>,
    on_tool_call: &mut G,
) {
    if pending.is_empty() {
        return;
    }
    for (name, args) in pending.drain(..) {
        on_tool_call(name, args);
    }
}

struct PreparedTurn<'a> {
    parent_slot_idx: usize,
    slot: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
    prompt_ids: Vec<u32>,
    /// Post-merger vision embeddings for this turn's images, spliced
    /// into the prefill at the `image_pad` positions (Phase 6). `None`
    /// for text-only turns, whose prefill path is unchanged.
    vision: Option<Qwen4VisionEmbeddings>,
    thinking_disabled: bool,
    parse_tool_calls: bool,
    any_tir_enabled: bool,
    has_outer_tools: bool,
    client_tool_names: std::collections::HashSet<String>,
    max_tir_hops: usize,
    tier0: Arc<barbatos_tir::tier0::Tier0Engine>,
    tir_fsm: barbatos_tir::TirSessionFsm,
    worker_client: Option<Arc<barbatos_tir::TirWorkerClient>>,
    overlay_handle: Arc<barbatos_rsi::DynamicOverlayHandle>,
    use_overlay: bool,
    reasoning_budget_tokens: Option<usize>,
    stop_sequences: Vec<String>,
    is_background: bool,
    logprobs: bool,
    top_logprobs: usize,
    response_format: Option<super::ResponseFormatSpec>,
}

enum PrefillOutcome {
    Cancelled {
        active_passes: usize,
        cached_prompt_tokens: usize,
        loop_mode: String,
    },
    Ready {
        next_tok: u32,
        first_topk: Option<TopKLogitSummary>,
        active_passes: usize,
        cached_prompt_tokens: usize,
        loop_mode: String,
    },
}

impl Qwen4PeerRuntime {
    /// Whether a mid-block rollback to the verify step would currently be
    /// accepted by the executor for `slot` with `keep_len` kept tokens.
    /// Tree-spec and batched-spec blocks commit through their own graph
    /// paths and record no single-lane verify step, so a rollback against
    /// one of their blocks is always rejected by
    /// `rollback_to_verify_step` — callers must check this first and take
    /// their no-rollback path instead of aborting the whole generation.
    fn mid_spec_rollback_available(&self, slot: &Qwen4SlotStateGpu, keep_len: usize) -> bool {
        self.exec.lock().rollback_available(slot, keep_len)
    }

    /// Returns `(generated_text, tokens_generated, tok_per_sec, loop_passes_used)`.
    pub fn generate_chat_sync(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
    ) -> Result<(String, usize, f64, usize)> {
        let mut full = String::new();
        let (ntok, tps, passes, _prompt_toks, _tir_hops, _loop_mode) = self
            .generate_chat_streaming_sync(
                messages,
                max_tokens,
                reasoning_effort,
                passes_override,
                |delta, is_reasoning| {
                    if !is_reasoning {
                        full.push_str(delta);
                    }
                },
            )?;
        Ok((full, ntok, tps, passes))
    }

    /// Streaming generation on Motor B (Looped Qwen4-35B-A3B) with live `<think>...</think>` splitting
    /// AND native in-loop Tier-0 TIR (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`) over Qwen4's
    /// native `<tool_call><function=...>...</function></tool_call>` XML protocol (and JSON fallback).
    /// Calls `on_delta(text, is_reasoning)` as each token decodes.
    /// Returns `(tokens_generated, tok_per_sec, loop_passes_used, prompt_tokens, tir_hops, loop_mode)`.
    pub fn generate_chat_streaming_sync<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        on_delta: F,
    ) -> Result<(usize, f64, usize, usize, usize, String)>
    where
        F: FnMut(&str, bool),
    {
        let (ntok, tps, passes, prompt_len, _cached_toks, tir_hops, loop_mode, _has_tc) = self
            .generate_chat_with_tools_sync(
                messages,
                &[],
                max_tokens,
                reasoning_effort,
                passes_override,
                on_delta,
                |_name, _args| {},
            )?;
        Ok((ntok, tps, passes, prompt_len, tir_hops, loop_mode))
    }

    /// Streaming chat generation with OpenAI `tools` support + native TIR (greedy default).
    /// Returns `(tokens_generated, decode_tok_per_sec, loop_passes_used, prompt_tokens, cached_prompt_tokens, tir_hops, loop_mode, has_tool_calls)`.
    pub fn generate_chat_with_tools_sync<F, G>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        on_delta: F,
        on_tool_call: G,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
    {
        let (ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc, _truncated) = self
            .generate_chat_with_tools_inner(
                messages,
                tools,
                max_tokens,
                reasoning_effort,
                passes_override,
                Qwen4SamplingParams::greedy(),
                Qwen4TirOptions::default(),
                None,
                on_delta,
                on_tool_call,
                |_| {},
                || false,
            )?;
        Ok((
            ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc,
        ))
    }

    /// Streaming chat generation with OpenAI `tools`, native TIR, AND full GPU sampling (`temp/top_k/top_p/min_p`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_sampled_sync<F, G>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        on_delta: F,
        on_tool_call: G,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
    {
        let (ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc, _truncated) = self
            .generate_chat_with_tools_inner(
                messages,
                tools,
                max_tokens,
                reasoning_effort,
                passes_override,
                sampling,
                Qwen4TirOptions::default(),
                None,
                on_delta,
                on_tool_call,
                |_| {},
                || false,
            )?;
        Ok((
            ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc,
        ))
    }

    /// Streaming chat generation with OpenAI `tools`, native Tier-0 TIR, GPU sampling,
    /// AND cooperative client-disconnect cancellation (`is_cancelled`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_sampled_cancellable_sync<F, G, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        on_delta: F,
        on_tool_call: G,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        C: Fn() -> bool,
    {
        let (ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc, _truncated) = self
            .generate_chat_with_tools_inner(
                messages,
                tools,
                max_tokens,
                reasoning_effort,
                passes_override,
                sampling,
                Qwen4TirOptions::default(),
                None,
                on_delta,
                on_tool_call,
                |_| {},
                is_cancelled,
            )?;
        Ok((
            ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc,
        ))
    }

    /// Streaming chat generation with full Tier-0 + Tier-1 TIR (`TirSessionFsm` + `TirWorkerClient`),
    /// OpenAI `tools`, GPU sampling, and cooperative client-disconnect cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_tir_sampled_cancellable_sync<F, G, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        tir_opts: Qwen4TirOptions,
        on_delta: F,
        on_tool_call: G,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        C: Fn() -> bool,
    {
        let (ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc, _truncated) = self
            .generate_chat_with_tools_inner(
                messages,
                tools,
                max_tokens,
                reasoning_effort,
                passes_override,
                sampling,
                tir_opts,
                None,
                on_delta,
                on_tool_call,
                |_| {},
                is_cancelled,
            )?;
        Ok((
            ntok, tps, passes, prompt_len, cached, tir_hops, loop_mode, has_tc,
        ))
    }

    /// Streaming chat generation with full TIR, GPU sampling, OpenAI-compatible per-token logprobs,
    /// and cooperative client-disconnect cancellation.
    /// Final bool is `truncated` (true when loop-guard stop or an unclosed tool call aborted generation).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_tir_sampled_logprobs_cancellable_sync<F, G, L, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        tir_opts: Qwen4TirOptions,
        on_delta: F,
        on_tool_call: G,
        on_logprob: L,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        L: FnMut(Qwen4TokenLogprob),
        C: Fn() -> bool,
    {
        self.generate_chat_with_tools_inner(
            messages,
            tools,
            max_tokens,
            reasoning_effort,
            passes_override,
            sampling,
            tir_opts,
            None,
            on_delta,
            on_tool_call,
            on_logprob,
            is_cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_segment_yielding<C>(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        passes_override: Option<usize>,
        capture_tail_df2: bool,
        overlay: Option<&Arc<barbatos_rsi::DynamicOverlayHandle>>,
        is_background: bool,
        mut vision_cursor: Option<&mut VisionChunkCursor>,
        is_cancelled: &C,
    ) -> Result<bool>
    where
        C: Fn() -> bool,
    {
        require_room(slot.pos, tokens.len(), slot.max_ctx)?;
        let df2_tail = qwen4_df2_prefill_tail();
        let df2_start = if capture_tail_df2 {
            tokens.len().saturating_sub(df2_tail)
        } else {
            usize::MAX
        };
        let piggyback_enabled = !qwen4_piggyback_disabled();
        let (interactive_piggyback_chunk, bg_piggyback_chunk) = qwen4_piggyback_chunks();
        let exec_max_rows = self.exec.lock().max_exec_rows();
        let max_b = self
            .num_chat_lanes()
            .clamp(1, crate::qwen4::qwen4_max_batch_decode());
        let max_piggy_rows = exec_max_rows.saturating_sub(max_b).max(16);
        let mut off = 0usize;
        while off < tokens.len() {
            if is_cancelled() {
                return Ok(true);
            }
            let interactive_busy = is_background
                && self
                    .interactive_turns
                    .load(std::sync::atomic::Ordering::Acquire)
                    > 0;
            let dec_now = self
                .decoding_turns
                .load(std::sync::atomic::Ordering::Relaxed);
            let busy = interactive_busy
                || self.active_turns.load(std::sync::atomic::Ordering::Relaxed) > 1;
            let can_piggyback =
                piggyback_enabled && dec_now > 0 && vision_cursor.is_none() && overlay.is_none();
            let want_df2_tail = capture_tail_df2 && dec_now < self.df2_max_batch;
            let remaining = tokens.len() - off;
            let can_piggy_this_chunk = can_piggyback && (!want_df2_tail || off < df2_start);
            let mut take = if can_piggy_this_chunk {
                let target_p = if is_background {
                    bg_piggyback_chunk
                } else {
                    interactive_piggyback_chunk
                };
                let piggy_rem = if want_df2_tail {
                    (df2_start - off).min(remaining)
                } else {
                    remaining
                };
                aligned_piggyback_take(piggy_rem, target_p, max_piggy_rows, dec_now)
            } else {
                let chunk_cap = if interactive_busy || busy {
                    256.min(exec_max_rows)
                } else {
                    exec_max_rows
                };
                remaining.min(chunk_cap)
            };
            take = clip_take_before_df2_tail(off, take, df2_start, can_piggyback, want_df2_tail);
            // Skip throwaway DFlash2 tail taps when concurrency already exceeds `df2_max_batch`
            // (since B > df2_max_batch disables DFlash2 anyway), allowing 100% piggybacking.
            let need_df2 = (off + take > df2_start) && (dec_now < self.df2_max_batch);
            if can_piggyback && !need_df2 {
                self.submit_prefill_chunk(
                    slot,
                    &tokens[off..off + take],
                    passes_override,
                    is_background,
                )?;
                off += take;
                continue;
            }
            {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                let res = match vision_cursor.as_deref_mut() {
                    Some(cursor) => match cursor.take_for(&tokens[off..off + take]) {
                        Ok(sub) => exec.forward_chunk_with_vision(
                            slot,
                            &tokens[off..off + take],
                            false,
                            sub.as_ref(),
                        ),
                        Err(e) => Err(e),
                    },
                    None => exec.forward_chunk_with_taps_and_overlay(
                        slot,
                        &tokens[off..off + take],
                        false,
                        need_df2,
                        overlay.map(|o| o.as_ref()),
                    ),
                };
                exec.loop_cfg.passes = orig_passes;
                res?;
                if busy && off + take < tokens.len() {
                    exec.stream.sync()?;
                }
            }
            off += take;
            if busy && off < tokens.len() {
                if interactive_busy {
                    std::thread::sleep(std::time::Duration::from_millis(8));
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Ok(false)
    }

    /// Encode an injection-safe Qwen4 TIR tool-response continuation:
    /// fixed ChatML framing uses `allow_special = true`, while untrusted `tool_out` uses `allow_special = false`.

    #[allow(clippy::too_many_arguments)]
    fn generate_chat_with_tools_inner<F, G, L, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        tir_opts: Qwen4TirOptions,
        forced_slot: Option<usize>,
        on_delta: F,
        on_tool_call: G,
        on_logprob: L,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        L: FnMut(Qwen4TokenLogprob),
        C: Fn() -> bool,
    {
        let is_background = tir_opts.priority == crate::TurnPriority::Background;
        // Background turns yield briefly when interactive turns are active so
        // desktop/phone chats keep first claim on GPU prefill & decode slots.
        if is_background {
            for _ in 0..10 {
                if is_cancelled()
                    || self
                        .interactive_turns
                        .load(std::sync::atomic::Ordering::Acquire)
                        == 0
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            if is_cancelled() {
                return Ok((0, 0.0, 1, 0, 0, 0, "cancelled".to_string(), false, false));
            }
        }

        self.active_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _turn_guard = TurnGuard(&self.active_turns);
        let _interactive_guard = if !is_background {
            self.interactive_turns
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            Some(TurnGuard(&self.interactive_turns))
        } else {
            None
        };

        let mut prepared = match self.prepare_turn_slot(
            messages,
            tools,
            reasoning_effort,
            passes_override,
            tir_opts,
            forced_slot,
            is_background,
            &is_cancelled,
        )? {
            Ok(p) => p,
            Err(prompt_len) => {
                return Ok((
                    0,
                    0.0,
                    1,
                    prompt_len,
                    0,
                    0,
                    "cancelled".to_string(),
                    false,
                    false,
                ));
            }
        };

        let prompt_len = prepared.prompt_ids.len();
        let overlay_opt = prepared.use_overlay.then_some(&prepared.overlay_handle);
        let prefill_topk_k = prepared
            .logprobs
            .then_some(prepared.top_logprobs.clamp(1, 64));
        let prefill_grammar = prepared
            .thinking_disabled
            .then(|| {
                prepared
                    .response_format
                    .as_ref()
                    .and_then(super::JsonGrammarState::from_spec)
            })
            .flatten();
        let t_prefill = std::time::Instant::now();
        let (next_tok, first_topk, active_passes, cached_prompt_tokens, loop_mode) = match self
            .prefill_turn(
                &mut prepared.slot,
                &prepared.prompt_ids,
                passes_override,
                sampling,
                overlay_opt,
                prepared.use_overlay,
                prepared.is_background,
                prefill_topk_k,
                prepared.vision.as_ref(),
                prefill_grammar.as_ref(),
                &is_cancelled,
            )? {
            PrefillOutcome::Cancelled {
                active_passes,
                cached_prompt_tokens,
                loop_mode,
            } => {
                return Ok((
                    0,
                    0.0,
                    active_passes,
                    prompt_len,
                    cached_prompt_tokens,
                    0,
                    loop_mode,
                    false,
                    false,
                ));
            }
            PrefillOutcome::Ready {
                next_tok,
                first_topk,
                active_passes,
                cached_prompt_tokens,
                loop_mode,
            } => (
                next_tok,
                first_topk,
                active_passes,
                cached_prompt_tokens,
                loop_mode,
            ),
        };
        {
            use std::sync::atomic::Ordering::Relaxed;
            let eval_toks = prompt_len.saturating_sub(cached_prompt_tokens);
            self.total_prompt_tokens
                .fetch_add(prompt_len as u64, Relaxed);
            self.total_cached_prompt_tokens
                .fetch_add(cached_prompt_tokens as u64, Relaxed);
            self.total_prefill_eval_tokens
                .fetch_add(eval_toks as u64, Relaxed);
            if eval_toks >= 32 {
                let dt = t_prefill.elapsed().as_secs_f64().max(1e-4);
                let ptps_x10 = ((eval_toks as f64 / dt) * 10.0).round() as u64;
                if ptps_x10 > 0 {
                    self.last_prefill_tps_x10.store(ptps_x10, Relaxed);
                }
            }
            if let Some(hint) = self.slot_pos_hints.get(prepared.parent_slot_idx) {
                hint.store(prepared.slot.pos, Relaxed);
            }
        }

        self.run_decode_loop(
            prepared,
            next_tok,
            first_topk,
            active_passes,
            cached_prompt_tokens,
            loop_mode,
            max_tokens,
            passes_override,
            sampling,
            on_delta,
            on_tool_call,
            on_logprob,
            &is_cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_turn_slot<C: Fn() -> bool>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        reasoning_effort: &str,
        passes_override: Option<usize>,
        tir_opts: Qwen4TirOptions,
        forced_slot: Option<usize>,
        is_background: bool,
        is_cancelled: &C,
    ) -> Result<std::result::Result<PreparedTurn<'_>, usize>> {
        let overlay_handle = self
            .rsi_overlays
            .resolve_overlay(tir_opts.overlay_tag.as_deref())?;
        let use_overlay = overlay_handle.uid() != 0;
        let env_tir_enabled = std::env::var("BARBATOS_QWEN4_TIR")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
            .unwrap_or(true);
        let calc_enabled = env_tir_enabled && tir_opts.calc_enabled;
        let max_tir_hops: usize = std::env::var("BARBATOS_QWEN4_MAX_TIR_HOPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48);

        let client_tool_names: std::collections::HashSet<String> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .collect();

        let kernel_enabled = tir_opts.tier1_authorized && tir_opts.mode.kernel_enabled();
        let intercept_enabled = tir_opts.tier1_authorized && tir_opts.mode.intercept_enabled();
        let any_tir_enabled = calc_enabled || kernel_enabled || intercept_enabled;
        let worker_client = self.worker_client.lock().clone();

        // Build prompt messages with Qwen4's native `<tools>...</tools>` specification injected.
        // Restrict detection strictly to `role == "system"` so user text mentioning `<tool_call>`
        // cannot disable system tool injection.
        let caller_has_tools_in_prompt = messages.iter().any(|m| {
            m.role == "system"
                && m.content
                    .as_deref()
                    .map(|c| c.contains("<tools>") || c.contains("<tool_call>"))
                    .unwrap_or(false)
        });
        let mut eff_msgs = messages.to_vec();
        let tools_block_opt: Option<String> = if !caller_has_tools_in_prompt {
            let mut tool_lines: Vec<String> = Vec::new();
            for t in tools {
                if let Ok(line) = serde_json::to_string(t) {
                    tool_lines.push(line);
                }
            }
            let dedup_tir_schemas = qwen4_dedup_tir_schemas_enabled();
            // Inject Tier-0 specs when Tier-0 is active and either no outer tools were passed
            // OR kernel TIR mode is active (so `both`/`kernel`/`kernel_merge` expose native TIR tools alongside outer tools).
            if calc_enabled && (tools.is_empty() || kernel_enabled) {
                for (name, schema) in qwen4_tier0_tool_schemas() {
                    if is_redundant_tir_tool_schema(
                        name,
                        intercept_enabled,
                        &client_tool_names,
                        dedup_tir_schemas,
                    ) {
                        continue;
                    }
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            // Inject Tier-1 kernel syscall specs when caller is Tier-1 authorized with kernel TIR enabled!
            let fork_think_enabled = qwen4_fork_think_enabled();
            if kernel_enabled {
                for (name, is_mutating, schema) in qwen4_tier1_kernel_tool_schemas() {
                    if *name == "fork_think" && !fork_think_enabled {
                        continue;
                    }
                    if tir_opts.readonly_only && *is_mutating {
                        continue;
                    }
                    if is_redundant_tir_tool_schema(
                        name,
                        intercept_enabled,
                        &client_tool_names,
                        dedup_tir_schemas,
                    ) {
                        continue;
                    }
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            if !tool_lines.is_empty() {
                let mut blk = String::from(
                    "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                );
                for line in tool_lines {
                    blk.push_str(&line);
                    blk.push('\n');
                }
                let max_batch = barbatos_tir::default_max_batch_size();
                blk.push_str(&qwen4_tool_batch_prompt_suffix(max_batch));
                Some(blk)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(tools_block) = tools_block_opt {
            if let Some(sys) = eff_msgs.iter_mut().find(|m| m.role == "system") {
                let c = sys.content.get_or_insert_with(String::new);
                if !c.contains("<tools>") {
                    if !c.is_empty() && !c.ends_with('\n') {
                        c.push('\n');
                    }
                    c.push_str(&tools_block);
                }
            } else {
                eff_msgs.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: Some(format!("You are Barbatos Qwen4-35B-A3B.\n{tools_block}")),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        images: Vec::new(),
                    },
                );
            }
        }
        let parse_tool_calls = !tools.is_empty() || caller_has_tools_in_prompt || any_tir_enabled;

        // Build Tier-0 prompt context + full TirSessionFsm (Tier-0 + Tier-1 kernel + read-only outer tool interception!)
        let prompt_ctx: String = messages
            .iter()
            .filter_map(|m| {
                m.content.as_ref().map(|c| {
                    if m.images.is_empty() {
                        c.clone()
                    } else {
                        // Tier-0 context matching is text-level: vision
                        // sentinels are meaningless there, so present
                        // the legacy placeholder text instead.
                        let mut s = c.clone();
                        for (idx, img) in m.images.iter().enumerate() {
                            s = s.replace(
                                &barbatos_loader::vision_image_sentinel(idx),
                                &img.placeholder,
                            );
                        }
                        s
                    }
                })
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let tier0 = Arc::new(barbatos_tir::tier0::Tier0Engine::new(prompt_ctx));
        let tir_fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: tir_opts.mode,
            tier1_authorized: tir_opts.tier1_authorized,
            cwd: tir_opts.cwd.clone(),
            client_tool_names: client_tool_names.clone(),
            calc_enabled,
            kv_rollback_enabled: false,
            kv_fold_enabled: false,
            fork_enabled: qwen4_fork_think_enabled(),
            call_depth: tir_opts.call_depth,
            max_tir_calls: max_tir_hops,
            readonly_only: tir_opts.readonly_only,
            ..barbatos_tir::TirSessionConfig::default()
        });

        let thinking_disabled = barbatos_loader::is_qwen4_thinking_disabled(reasoning_effort);
        let opts = ChatTemplateOptions {
            reasoning_effort: reasoning_effort.to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        // Phase 6 (optimized): check content-hash LRU cache first and preprocess
        // any cache-miss images ONCE on CPU BEFORE acquiring `self.exec.lock()`.
        // Cache hits skip both CPU JPEG/PNG decode and GPU ViT forward completely.
        enum VisionWorkItem {
            Cached(Arc<Vec<f32>>),
            Encode {
                cache_key: ([u8; 32], i64),
                token_count: usize,
                pimg: super::vision_preprocess::PreprocessedImage,
            },
        }
        let mut vision_work: Vec<VisionWorkItem> = Vec::new();
        let mut needs_gpu_vision = false;
        if eff_msgs.iter().any(|m| !m.images.is_empty()) {
            if use_overlay {
                bail!("vision turns do not support RSI overlays in Phase 6");
            }
            let vcfg = self.vision_cfg.ok_or_else(|| {
                anyhow::anyhow!("request carries images but the loaded pack has no vision tower")
            })?;
            let mut pre = Qwen4ImagePreprocessor::from_vision_config(&vcfg);
            if let Ok(raw_max) = std::env::var("BARBATOS_VISION_MAX_PIXELS") {
                if let Ok(v) = raw_max.trim().parse::<i64>() {
                    if v > 0 {
                        pre.max_pixels = v;
                    }
                }
            }
            use sha2::{Digest, Sha256};
            for msg in eff_msgs.iter_mut() {
                for img in msg.images.iter_mut() {
                    let digest: [u8; 32] = Sha256::digest(&img.data).into();
                    let cache_key = (digest, pre.max_pixels);
                    let hit = self.vision_cache.lock().get(cache_key);
                    if let Some((tok_cnt, cached_emb)) = hit {
                        img.token_count = tok_cnt;
                        vision_work.push(VisionWorkItem::Cached(cached_emb));
                    } else {
                        let pimg = pre.preprocess_image_bytes(&img.data)?;
                        let tok_cnt = pimg.num_image_tokens(vcfg.spatial_merge);
                        img.token_count = tok_cnt;
                        needs_gpu_vision = true;
                        vision_work.push(VisionWorkItem::Encode {
                            cache_key,
                            token_count: tok_cnt,
                            pimg,
                        });
                    }
                }
            }
        }
        // Use injection-safe token renderer (encodes user/tool text with `allow_special = false`).
        let mut prompt_ids = self.tokenizer.render_chat_tokens(&eff_msgs, &opts)?;
        // Qwen4 is natively trained to open `<think>\n` at assistant turns; append an empty closed
        // `<think>\n\n</think>\n\n` block when thinking is disabled so it emits content directly!
        if thinking_disabled {
            prompt_ids.extend(self.tokenizer.encode("<think>\n\n</think>\n\n", true));
        }
        let prompt_len = prompt_ids.len();
        require_room(prompt_len, 1, self.max_ctx)?;
        // Phase 6: run the vision tower ONLY for cache-miss images (never doing
        // CPU image decoding while holding `self.exec.lock()`) and validate the
        // splice contract against the rendered stream before prefill.
        let vision_embeddings = if vision_work.is_empty() {
            None
        } else {
            let n_embd = self.n_embd;
            let mut rows: Vec<f32> = Vec::new();
            if needs_gpu_vision {
                let exec = self.exec.lock();
                let tower = exec
                    .weights
                    .vision
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("vision tower missing at forward time"))?;
                for item in vision_work {
                    match item {
                        VisionWorkItem::Cached(emb) => rows.extend_from_slice(&emb),
                        VisionWorkItem::Encode {
                            cache_key,
                            token_count,
                            pimg,
                        } => {
                            let emb = tower.forward_host(
                                &pimg.patches,
                                pimg.grid_w,
                                pimg.grid_h,
                                &exec.stream,
                            )?;
                            rows.extend_from_slice(&emb);
                            self.vision_cache
                                .lock()
                                .insert(cache_key, token_count, Arc::new(emb));
                        }
                    }
                }
            } else {
                for item in vision_work {
                    if let VisionWorkItem::Cached(emb) = item {
                        rows.extend_from_slice(&emb);
                    }
                }
            }
            let emb = Qwen4VisionEmbeddings::new(rows, n_embd)?;
            validate_vision_splice(&prompt_ids, self.image_token_id, n_embd, Some(&emb))?;
            Some(emb)
        };

        if is_cancelled() {
            return Ok(Err(prompt_len));
        }

        let target_passes = passes_override
            .map(|p| p.clamp(1, self.max_passes))
            .unwrap_or_else(|| self.default_loop_passes());
        let pick_prefix_ids: &[u32] = if use_overlay {
            &[]
        } else if vision_embeddings.is_some() {
            let lim = self.vision_text_prefix_limit(&prompt_ids);
            &prompt_ids[..lim]
        } else {
            &prompt_ids
        };
        let (parent_slot_idx, mut slot) = self.pick_and_lock_slot(
            pick_prefix_ids,
            target_passes,
            forced_slot,
            is_background,
            tir_opts.session_id.as_deref(),
        );
        slot.is_background = is_background;
        slot.session_id = tir_opts.session_id.clone();
        slot.last_used_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Ok(Ok(PreparedTurn {
            parent_slot_idx,
            slot,
            prompt_ids,
            vision: vision_embeddings,
            thinking_disabled,
            parse_tool_calls,
            any_tir_enabled,
            has_outer_tools: !tools.is_empty(),
            client_tool_names,
            max_tir_hops,
            tier0,
            tir_fsm,
            worker_client,
            overlay_handle,
            use_overlay,
            reasoning_budget_tokens: tir_opts
                .reasoning_budget_tokens
                .or_else(|| matches!(reasoning_effort, "max" | "-1").then_some(usize::MAX)),
            stop_sequences: tir_opts.stop_sequences,
            is_background,
            logprobs: tir_opts.logprobs,
            top_logprobs: tir_opts.top_logprobs.min(64),
            response_format: tir_opts.response_format,
        }))
    }

    /// Exclusive end index of the text-only prefix strictly before the first
    /// `<|vision_start|>` or `<|image_pad|>` token. Safe upper bound for
    /// restoring/saving KV prefix snapshots on vision turns without ever
    /// caching or leaking image-dependent KV states.
    fn vision_text_prefix_limit(&self, prompt_ids: &[u32]) -> usize {
        let vs_id = self.tokenizer.special_token_id("<|vision_start|>");
        let img_id = self.image_token_id;
        prompt_ids
            .iter()
            .position(|&id| vs_id == Some(id) || img_id == Some(id))
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_turn<C: Fn() -> bool>(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        prompt_ids: &[u32],
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        overlay_opt: Option<&Arc<barbatos_rsi::DynamicOverlayHandle>>,
        use_overlay: bool,
        is_background: bool,
        top_logprobs_k: Option<usize>,
        vision: Option<&Qwen4VisionEmbeddings>,
        prefill_grammar: Option<&super::JsonGrammarState>,
        is_cancelled: &C,
    ) -> Result<PrefillOutcome> {
        self.prefilling_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let prefill_guard = TurnGuard(&self.prefilling_turns);
        // Vision turns safely share text-only prefix KV snapshots (e.g. the
        // 13K-token system prompt) strictly BEFORE the first `<|vision_start|>`
        // or `<|image_pad|>` token. No image token ever enters a snapshot, so
        // cross-image KV leakage is impossible and VisionChunkCursor still
        // starts at row 0 for every image in `prompt_ids[text_prefix_limit..]`.
        let text_prefix_limit = if vision.is_some() {
            self.vision_text_prefix_limit(prompt_ids)
        } else {
            prompt_ids.len()
        };
        let mut vision_cursor = match vision {
            Some(v) => Some(VisionChunkCursor::new(v, self.image_token_id)),
            None => None,
        };
        // Rolling 4-token-aligned conversation checkpoint anchored at the last `<|im_end|>`
        // (strictly BEFORE the ephemeral `<|im_start|>assistant\n<think>\n` suffix that gets
        // replaced once the assistant reply is added on the next turn) -> guaranteed hit every turn!
        let im_end = self.tokenizer.im_end_id;
        let conv_pos = if prompt_ids.len() >= 68 {
            let anchor = prompt_ids
                .iter()
                .rposition(|&id| id == im_end)
                .map(|i| i + 1)
                .unwrap_or_else(|| prompt_ids.len().saturating_sub(8));
            ((anchor.min(prompt_ids.len() - 1)) / 4) * 4
        } else {
            0
        };
        let (restored, active_passes, loop_mode) = {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            let active_passes = exec.loop_cfg.passes;
            let loop_mode = if active_passes > 1 {
                format!("qwen4-loop-exit-t{active_passes}")
            } else {
                "qwen4-base-t1".to_string()
            };
            let r = if use_overlay || text_prefix_limit == 0 {
                None
            } else {
                slot.try_restore_prefix_snap(
                    &prompt_ids[..text_prefix_limit],
                    active_passes,
                    &exec.stream,
                )?
            };
            if r.is_none() {
                slot.reset(&exec.stream)?;
            }
            exec.loop_cfg.passes = orig_passes;
            (r, active_passes, loop_mode)
        };
        let cached_prompt_tokens = restored.unwrap_or(0);
        let tail_start = if let Some(snap_pos) = restored {
            if conv_pos > snap_pos && conv_pos < prompt_ids.len() {
                if self.prefill_segment_yielding(
                    slot,
                    &prompt_ids[snap_pos..conv_pos],
                    passes_override,
                    true,
                    overlay_opt,
                    is_background,
                    vision_cursor.as_mut(),
                    &is_cancelled,
                )? {
                    return Ok(PrefillOutcome::Cancelled {
                        active_passes,
                        cached_prompt_tokens,
                        loop_mode,
                    });
                }
                if !use_overlay && conv_pos <= text_prefix_limit {
                    let exec = self.exec.lock();
                    slot.save_conv_snap(&prompt_ids[..conv_pos], active_passes, &exec.stream)?;
                    self.publish_slot_prefix_checkpoint(
                        slot,
                        &prompt_ids[..conv_pos],
                        active_passes,
                        true,
                        &exec.stream,
                    );
                }
                conv_pos
            } else {
                snap_pos
            }
        } else {
            // 1) System-prompt anchor at 4-token-aligned end of message 0 (for new-chat reuse)
            let sys_pos = if prompt_ids.len() >= 128 {
                prompt_ids
                    .iter()
                    .position(|&id| id == im_end)
                    .map(|i| ((i + 1) / 4) * 4)
                    .filter(|&p| p >= 64 && p + 4 < prompt_ids.len())
            } else {
                None
            };
            let mut cur = 0usize;
            if let Some(sp) = sys_pos {
                let is_near_end = conv_pos <= sp || (conv_pos - sp) < 512;
                if self.prefill_segment_yielding(
                    slot,
                    &prompt_ids[cur..sp],
                    passes_override,
                    is_near_end,
                    overlay_opt,
                    is_background,
                    vision_cursor.as_mut(),
                    &is_cancelled,
                )? {
                    return Ok(PrefillOutcome::Cancelled {
                        active_passes,
                        cached_prompt_tokens,
                        loop_mode,
                    });
                }
                if !use_overlay && sp <= text_prefix_limit {
                    let exec = self.exec.lock();
                    slot.save_prefix_snap(&prompt_ids[..sp], active_passes, &exec.stream)?;
                    self.publish_slot_prefix_checkpoint(
                        slot,
                        &prompt_ids[..sp],
                        active_passes,
                        false,
                        &exec.stream,
                    );
                }
                cur = sp;
            }
            // 2) Full-conversation prefix checkpoint right before the tail tokens
            if conv_pos > cur && conv_pos < prompt_ids.len() {
                if self.prefill_segment_yielding(
                    slot,
                    &prompt_ids[cur..conv_pos],
                    passes_override,
                    true,
                    overlay_opt,
                    is_background,
                    vision_cursor.as_mut(),
                    &is_cancelled,
                )? {
                    return Ok(PrefillOutcome::Cancelled {
                        active_passes,
                        cached_prompt_tokens,
                        loop_mode,
                    });
                }
                if !use_overlay && conv_pos <= text_prefix_limit {
                    let exec = self.exec.lock();
                    slot.save_conv_snap(&prompt_ids[..conv_pos], active_passes, &exec.stream)?;
                    self.publish_slot_prefix_checkpoint(
                        slot,
                        &prompt_ids[..conv_pos],
                        active_passes,
                        true,
                        &exec.stream,
                    );
                }
                cur = conv_pos;
            }
            cur
        };
        if is_cancelled() {
            return Ok(PrefillOutcome::Cancelled {
                active_passes,
                cached_prompt_tokens,
                loop_mode,
            });
        }
        require_room(slot.pos, prompt_ids.len() - tail_start, slot.max_ctx)?;
        slot.reset_gen_penalty_window();
        let tail_vision = match vision_cursor.as_mut() {
            Some(cursor) if tail_start < prompt_ids.len() => {
                cursor.take_for(&prompt_ids[tail_start..])?
            }
            _ => None,
        };
        let (next_tok, first_topk) = if let Some(gram) = prefill_grammar {
            let vocab = self.vocab_grammar_index();
            let logits = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                let res = exec.forward_tokens_logits(slot, &prompt_ids[tail_start..]);
                if res.is_ok() && !use_overlay && text_prefix_limit > 0 {
                    slot.prefix_tokens = prompt_ids[..text_prefix_limit].to_vec();
                    slot.prefix_passes = active_passes;
                }
                exec.loop_cfg.passes = orig_passes;
                res?
            };
            // Sample on CPU strictly AFTER releasing `self.exec.lock()` so other GPU lanes never stall.
            let tok =
                gram.sample_valid_token(&logits, &vocab, sampling, (slot.pos as u64) ^ 0x517c_c1b7);
            (tok, None)
        } else {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            let ov_ref = overlay_opt.map(|o| o.as_ref());
            let first_tok_res: Result<(u32, Option<TopKLogitSummary>)> = if vision.is_some() {
                exec.forward_tokens_sampled_with_vision_and_topk(
                    slot,
                    &prompt_ids[tail_start..],
                    sampling,
                    tail_vision.as_ref(),
                    top_logprobs_k,
                )
            } else if sampling.temperature > 0.0 || sampling.has_penalties() || ov_ref.is_some() {
                exec.forward_tokens_sampled_with_overlay_and_topk(
                    slot,
                    &prompt_ids[tail_start..],
                    sampling,
                    ov_ref,
                    top_logprobs_k,
                )
            } else {
                let k = top_logprobs_k.map(|v| v.clamp(1, 64)).unwrap_or(8);
                exec.forward_tokens_topk(slot, &prompt_ids[tail_start..], k, false)
                    .map(|summary| {
                        let tok = summary
                            .token_ids
                            .first()
                            .copied()
                            .unwrap_or(self.tokenizer.eos_token_id);
                        (tok, top_logprobs_k.map(|_| summary))
                    })
            };
            let (first_tok, first_topk) = first_tok_res?;
            if !use_overlay && text_prefix_limit > 0 {
                slot.prefix_tokens = prompt_ids[..text_prefix_limit].to_vec();
                slot.prefix_passes = active_passes;
            }
            exec.loop_cfg.passes = orig_passes;
            (first_tok, first_topk)
        };
        if let Some(cursor) = vision_cursor {
            cursor.finish()?;
        }
        drop(prefill_guard);
        Ok(PrefillOutcome::Ready {
            next_tok,
            first_topk,
            active_passes,
            cached_prompt_tokens,
            loop_mode,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_loop<F, G, L, C>(
        &self,
        mut prepared: PreparedTurn<'_>,
        mut next: u32,
        mut next_topk: Option<TopKLogitSummary>,
        active_passes: usize,
        cached_prompt_tokens: usize,
        loop_mode: String,
        max_tokens: usize,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        mut on_delta: F,
        mut on_tool_call: G,
        mut on_logprob: L,
        is_cancelled: &C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        L: FnMut(Qwen4TokenLogprob),
        C: Fn() -> bool,
    {
        let parent_slot_idx = prepared.parent_slot_idx;
        let slot = &mut *prepared.slot;
        let prompt_ids = &prepared.prompt_ids;
        let prompt_len = prompt_ids.len();
        require_room(slot.pos, 1, slot.max_ctx)?;
        let max_tokens = max_tokens.min(slot.max_ctx - slot.pos);
        let thinking_disabled = prepared.thinking_disabled;
        let parse_tool_calls = prepared.parse_tool_calls;
        let any_tir_enabled = prepared.any_tir_enabled;
        let has_outer_tools = prepared.has_outer_tools;
        let client_tool_names = &prepared.client_tool_names;
        let max_tir_hops = prepared.max_tir_hops;
        let tier0 = &prepared.tier0;
        let tir_fsm = &mut prepared.tir_fsm;
        let worker_client = &prepared.worker_client;
        let use_overlay = prepared.use_overlay;
        let overlay_opt = use_overlay.then_some(&prepared.overlay_handle);
        let is_background = prepared.is_background;
        let want_logprobs = prepared.logprobs;
        let top_logprobs_limit = prepared.top_logprobs.min(64);
        let logprobs_fetch_k = want_logprobs.then_some(top_logprobs_limit.clamp(1, 64));
        let mut grammar_state = prepared
            .response_format
            .as_ref()
            .and_then(super::JsonGrammarState::from_spec);
        let grammar_vocab = grammar_state.as_ref().map(|_| self.vocab_grammar_index());
        self.decoding_turns
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _decode_guard = DecodeTurnGuard(self);
        self.batch_cv.notify_all();
        let async_overlap = qwen4_async_overlap_enabled();
        let track_penalties = sampling.has_penalties();
        let mut pending_deltas = DeltaBatchBuf::with_capacity(128);
        let mut pending_outer_tcs: Vec<(String, serde_json::Value)> = Vec::new();
        let t_dec = std::time::Instant::now();
        struct StreamParseState {
            out_ids: Vec<u32>,
            history_ids: Vec<u32>,
            in_think: bool,
            in_tool_call: bool,
            in_tool_batch: bool,
            awaiting_batch_cont: bool,
            pending_tir_batch: Vec<barbatos_tir::TirDispatchDecision>,
            tool_call_buf: String,
            tir_hops: usize,
            utf8_buf: Vec<u8>,
            tag_buf: String,
            step_toks: usize,
            emitted_outer_tool_calls: bool,
            has_visible_content: bool,
            hit_loop_stop: bool,
            had_truncated_tool_call: bool,
            stop_tail: String,
            hit_stop_seq: bool,
        }
        const QWEN4_LOOKUP_HISTORY_CAP: usize = 262_144;
        let max_batch_size = tir_fsm.max_batch_size();
        let h_start = prompt_ids.len().saturating_sub(QWEN4_LOOKUP_HISTORY_CAP);
        let mut history_init =
            Vec::with_capacity((prompt_ids.len() - h_start).saturating_add(max_tokens));
        history_init.extend_from_slice(&prompt_ids[h_start..]);
        slot.prompt_lookup_index.sync_history(&history_init);
        let stop_sequences = prepared.stop_sequences;
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut ps = StreamParseState {
            out_ids: Vec::with_capacity(max_tokens),
            history_ids: history_init,
            in_think: !thinking_disabled,
            in_tool_call: false,
            in_tool_batch: false,
            awaiting_batch_cont: false,
            pending_tir_batch: Vec::new(),
            tool_call_buf: String::new(),
            tir_hops: 0,
            utf8_buf: Vec::with_capacity(64),
            tag_buf: String::with_capacity(64),
            step_toks: 0,
            emitted_outer_tool_calls: false,
            has_visible_content: false,
            hit_loop_stop: false,
            had_truncated_tool_call: false,
            stop_tail: String::new(),
            hit_stop_seq: false,
        };
        // Always reserve answer tokens at the tail of `max_tokens` so `thinking_level=max`
        // (`reasoning_budget_tokens: None`) and multi-hop TIR turns cleanly close `</think>`
        // before hitting `finish_reason=length` with zero visible content (preventing empty retries).
        // Optional `BARBATOS_QWEN4_DEFAULT_THINK_CAP` sets the per-hop cap for unbounded callers
        // (`reasoning_budget_tokens: None`) while keeping the full turn ceiling (`max_tokens - reserve`)
        // for multi-hop TIR synthesis so post-TIR hops don't trip a 1-token cumulative-cap spiral.
        static DEFAULT_THINK_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let default_think_cap = *DEFAULT_THINK_CAP.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DEFAULT_THINK_CAP")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0)
        });
        let hard_think_ceiling = effective_think_ceiling(max_tokens, Some(1), 0);
        let effective_per_hop_budget = hop_budget(
            prepared.reasoning_budget_tokens,
            hard_think_ceiling,
            default_think_cap,
        );

        let mut loop_guard = Qwen4LoopGuard::new_with_ceiling(
            effective_per_hop_budget,
            hard_think_ceiling,
            !thinking_disabled,
        );
        let is_qwen4_stop_tok = |tok: u32| -> bool {
            tok == self.tokenizer.eos_token_id
                || tok == self.tokenizer.im_end_id
                || tok == self.tokenizer.bos_token_id
        };
        let build_think_close_ids = |last_tok: u32| -> Vec<u32> {
            let mut ids = Vec::with_capacity(6);
            ids.push(last_tok);
            ids.extend(self.tokenizer.encode("\n</think>\n\n", true));
            ids
        };
        let mut no_empty_stop_ids = [0u32; 4];
        let mut no_empty_stop_n = 0usize;
        for tid in [
            Some(self.tokenizer.eos_token_id),
            Some(self.tokenizer.im_end_id),
            Some(self.tokenizer.bos_token_id),
            self.tokenizer.think_start_id,
        ]
        .into_iter()
        .flatten()
        {
            if !no_empty_stop_ids[..no_empty_stop_n].contains(&tid) && no_empty_stop_n < 4 {
                no_empty_stop_ids[no_empty_stop_n] = tid;
                no_empty_stop_n += 1;
            }
        }
        let no_empty_stop_sampling =
            sampling.with_banned_tokens(&no_empty_stop_ids[..no_empty_stop_n]);
        let spec_allowed = std::env::var("BARBATOS_QWEN4_DISABLE_SPEC").is_err();

        let telemetry_slot_idx = prepared.parent_slot_idx;
        let telemetry_slot_base_pos = slot.pos;
        let emit_and_parse = |ps: &mut StreamParseState,
                              tok: u32,
                              tir_fsm: &barbatos_tir::TirSessionFsm,
                              delta_buf: &mut DeltaBatchBuf,
                              outer_tcs: &mut Vec<(String, serde_json::Value)>|
         -> Option<Vec<barbatos_tir::TirDispatchDecision>> {
            ps.out_ids.push(tok);
            ps.history_ids.push(tok);
            ps.step_toks += 1;
            {
                use std::sync::atomic::Ordering::Relaxed;
                let n = ps.out_ids.len();
                // Batch-flush shared `total_generated_tokens` every 8 tokens (+ remainder on exit)
                // to cut 64-thread atomic cache-line contention by 8x.
                if (n & 7) == 0 {
                    self.total_generated_tokens.fetch_add(8, Relaxed);
                    if let Some(hint) = self.slot_pos_hints.get(telemetry_slot_idx) {
                        hint.store(
                            telemetry_slot_base_pos.saturating_add(n).min(self.max_ctx),
                            Relaxed,
                        );
                    }
                    let dt = t_dec.elapsed().as_secs_f64();
                    if dt >= 0.05 {
                        let tps_x10 = ((n as f64 / dt) * 10.0).round() as u64;
                        if tps_x10 > 0 {
                            self.last_decode_tps_x10.store(tps_x10, Relaxed);
                        }
                    }
                }
            }

            // O(1) amortized incremental UTF-8 decode + `<think>` / `</think>` + `<tool_batch>` + `<tool_call>` parser
            ps.utf8_buf
                .extend_from_slice(self.tokenizer.token_bytes(tok));
            let mut ready_batch: Option<Vec<barbatos_tir::TirDispatchDecision>> = None;
            if decode_utf8_incremental(&mut ps.utf8_buf, &mut ps.tag_buf) {
                loop {
                    if ps.in_tool_call {
                        if let Some(idx) = ps.tag_buf.find("</tool_call>") {
                            ps.tool_call_buf.push_str(&ps.tag_buf[..idx]);
                            ps.tag_buf.drain(..idx + "</tool_call>".len());
                            ps.in_tool_call = false;
                            let raw_tc = std::mem::take(&mut ps.tool_call_buf);
                            if let Some((tname, targs)) = parse_qwen4_tool_call(&raw_tc) {
                                // Never intercept after an outer tool call has already been streamed in this turn.
                                let budget_left = max_tir_hops
                                    .saturating_sub(ps.tir_hops + ps.pending_tir_batch.len());
                                let is_client_tool = client_tool_names.contains(&tname);
                                let is_internal_tir_only = !is_client_tool
                                    && (barbatos_tir::TIER0_TOOL_NAMES.contains(&tname.as_str())
                                        || barbatos_tir::TIER1_KERNEL_NAMES
                                            .contains(&tname.as_str()));
                                if !ps.emitted_outer_tool_calls
                                    && any_tir_enabled
                                    && (budget_left > 0 || is_internal_tir_only)
                                {
                                    let tc = barbatos_tir::ToolCall {
                                        name: tname.clone(),
                                        arguments: targs.clone(),
                                        raw_payload: raw_tc.clone(),
                                    };
                                    let decisions = if budget_left == 0 {
                                        vec![barbatos_tir::TirDispatchDecision::RefusedTier1 {
                                            tool_name: tname.clone(),
                                            reason: format!(
                                                "per-round native TIR hop cap reached ({}/{max_tir_hops}); use declared outer tools or finish your current pass so the harness can continue with a fresh TIR budget",
                                                ps.tir_hops
                                            ),
                                        }]
                                    } else {
                                        let many = tir_fsm.decide_many(&tc);
                                        if many.len() <= budget_left {
                                            many
                                        } else {
                                            vec![tir_fsm.decide(&tc)]
                                        }
                                    };
                                    let is_passthrough = decisions.len() == 1
                                        && matches!(
                                            decisions[0],
                                            barbatos_tir::TirDispatchDecision::PassThroughToOuter { .. }
                                        );
                                    if is_passthrough {
                                        // If we already queued TIR calls in a batch before hitting an outer call,
                                        // append an explicit deferral response for the outer slot and flush the
                                        // TIR batch so we never mix outer + TIR in one step and never silently drop
                                        // the outer tool call.
                                        if !ps.pending_tir_batch.is_empty() {
                                            ps.pending_tir_batch.push(
                                                barbatos_tir::TirDispatchDecision::RefusedTier1 {
                                                    tool_name: tname.clone(),
                                                    reason: "outer tool call deferred: cannot be batched in the same step as internal TIR calls; re-emit in the next step after reviewing these results".to_string(),
                                                },
                                            );
                                            ready_batch =
                                                Some(std::mem::take(&mut ps.pending_tir_batch));
                                            ps.in_tool_batch = false;
                                            ps.awaiting_batch_cont = false;
                                            ps.tag_buf.clear();
                                            break;
                                        }
                                    } else {
                                        let expanded_chain = decisions.len() > 1;
                                        let all_eligible = decisions
                                            .iter()
                                            .all(barbatos_tir::is_decision_parallel_eligible);
                                        ps.pending_tir_batch.extend(decisions);
                                        let hit_cap = ps.pending_tir_batch.len() >= max_batch_size
                                            || ps.tir_hops + ps.pending_tir_batch.len()
                                                >= max_tir_hops;
                                        if hit_cap
                                            || (!ps.in_tool_batch
                                                && (expanded_chain
                                                    || !all_eligible
                                                    || max_batch_size <= 1))
                                        {
                                            ready_batch =
                                                Some(std::mem::take(&mut ps.pending_tir_batch));
                                            ps.in_tool_batch = false;
                                            ps.awaiting_batch_cont = false;
                                            ps.tag_buf.clear();
                                            break;
                                        }
                                        if !ps.in_tool_batch {
                                            ps.awaiting_batch_cont = true;
                                        }
                                        continue;
                                    }
                                }
                                if !is_internal_tir_only
                                    && (is_client_tool
                                        || (has_outer_tools && client_tool_names.is_empty()))
                                {
                                    outer_tcs.push((tname, targs));
                                    ps.emitted_outer_tool_calls = true;
                                    continue;
                                }
                            }
                            let fallback_tc = format!("<tool_call>{raw_tc}</tool_call>");
                            ps.has_visible_content = true;
                            delta_buf.push(&fallback_tc, false);
                            continue;
                        }
                        let needle = "</tool_call>";
                        let mut hold = 0usize;
                        let max_p = (needle.len() - 1).min(ps.tag_buf.len());
                        for k in (1..=max_p).rev() {
                            if ps.tag_buf.is_char_boundary(ps.tag_buf.len() - k)
                                && ps.tag_buf.ends_with(&needle[..k])
                            {
                                hold = k;
                                break;
                            }
                        }
                        let take_len = ps.tag_buf.len() - hold;
                        if take_len > 0 {
                            ps.tool_call_buf.push_str(&ps.tag_buf[..take_len]);
                            ps.tag_buf.drain(..take_len);
                        }
                        if ps.tool_call_buf.len() > QWEN4_MAX_TOOL_CALL_BUF_BYTES {
                            let mut flushed = String::from("<tool_call>");
                            flushed.push_str(&ps.tool_call_buf);
                            ps.tool_call_buf.clear();
                            ps.in_tool_call = false;
                            if !ps.in_think && !flushed.trim().is_empty() {
                                ps.has_visible_content = true;
                            }
                            delta_buf.push(&flushed, ps.in_think);
                        }
                        break;
                    }

                    if ps.awaiting_batch_cont {
                        let trim_start = ps
                            .tag_buf
                            .find(|c: char| !c.is_ascii_whitespace())
                            .unwrap_or(ps.tag_buf.len());
                        if trim_start > 0 {
                            ps.tag_buf.drain(..trim_start);
                        }
                        if ps.tag_buf.is_empty() {
                            break;
                        }
                        if ps.tag_buf.starts_with("<tool_call>") {
                            ps.tag_buf.drain(.."<tool_call>".len());
                            ps.awaiting_batch_cont = false;
                            ps.in_tool_call = true;
                            ps.tool_call_buf.clear();
                            continue;
                        }
                        if "<tool_call>".starts_with(ps.tag_buf.as_str()) {
                            break;
                        }
                        // Non-tool continuation after `</tool_call>`: flush the pending TIR batch immediately.
                        ps.awaiting_batch_cont = false;
                        if !ps.pending_tir_batch.is_empty() {
                            ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                            ps.tag_buf.clear();
                            break;
                        }
                        continue;
                    }

                    if ps.in_tool_batch {
                        let p_tc = ps.tag_buf.find("<tool_call>");
                        let p_end = ps.tag_buf.find("</tool_batch>");
                        match (p_tc, p_end) {
                            (Some(ic), Some(ie)) if ic < ie => {
                                ps.tag_buf.drain(..ic + "<tool_call>".len());
                                ps.in_tool_call = true;
                                ps.tool_call_buf.clear();
                                continue;
                            }
                            (Some(ic), None) => {
                                ps.tag_buf.drain(..ic + "<tool_call>".len());
                                ps.in_tool_call = true;
                                ps.tool_call_buf.clear();
                                continue;
                            }
                            (_, Some(ie)) => {
                                ps.tag_buf.drain(..ie + "</tool_batch>".len());
                                ps.in_tool_batch = false;
                                if !ps.pending_tir_batch.is_empty() {
                                    ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                                    ps.tag_buf.clear();
                                    break;
                                }
                                continue;
                            }
                            (None, None) => {
                                // Guard against malformed/unclosed `<tool_batch>` carrying prose instead of tool calls.
                                let non_ws = ps
                                    .tag_buf
                                    .bytes()
                                    .filter(|b| !b.is_ascii_whitespace())
                                    .count();
                                if non_ws > 256 {
                                    ps.in_tool_batch = false;
                                    if !ps.pending_tir_batch.is_empty() {
                                        ready_batch =
                                            Some(std::mem::take(&mut ps.pending_tir_batch));
                                        ps.tag_buf.clear();
                                        break;
                                    }
                                    continue;
                                }
                                break;
                            }
                        }
                    }

                    // Fast path (99.5% of prose/code tokens): all tag needles (`</think>`,
                    // `<think>`, `<tool_call>`, `<tool_batch>`) begin with `'<'`. When `tag_buf`
                    // contains no `'<'`, no tag can match and no partial prefix can be held back!
                    if !ps.tag_buf.as_bytes().contains(&b'<') {
                        if !ps.tag_buf.is_empty() {
                            let piece = ps.tag_buf.as_str();
                            if !ps.in_think && !piece.trim().is_empty() {
                                ps.has_visible_content = true;
                            }
                            delta_buf.push(piece, ps.in_think);
                            if !stop_sequences.is_empty() && !ps.in_think {
                                ps.stop_tail.push_str(piece);
                                let keep = max_stop_len.saturating_add(128);
                                if ps.stop_tail.len() > keep * 2 {
                                    let mut cut = ps.stop_tail.len() - keep;
                                    while cut < ps.stop_tail.len()
                                        && !ps.stop_tail.is_char_boundary(cut)
                                    {
                                        cut += 1;
                                    }
                                    ps.stop_tail.drain(..cut);
                                }
                                if stop_sequences
                                    .iter()
                                    .any(|s| !s.is_empty() && ps.stop_tail.contains(s.as_str()))
                                {
                                    ps.hit_stop_seq = true;
                                }
                            }
                            ps.tag_buf.clear();
                        }
                        break;
                    }

                    let think_needle = if ps.in_think { "</think>" } else { "<think>" };
                    let tc_needle = "<tool_call>";
                    let tb_needle = "<tool_batch>";
                    let p_think = ps.tag_buf.find(think_needle);
                    let p_tc = if parse_tool_calls {
                        ps.tag_buf.find(tc_needle)
                    } else {
                        None
                    };
                    let p_tb = if parse_tool_calls {
                        ps.tag_buf.find(tb_needle)
                    } else {
                        None
                    };
                    let earliest = [
                        p_think.map(|p| (p, 0u8)),
                        p_tc.map(|p| (p, 1u8)),
                        p_tb.map(|p| (p, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(p, _)| p);

                    match earliest {
                        Some((ic, 1)) => {
                            if ic > 0 {
                                let before = &ps.tag_buf[..ic];
                                if !ps.in_think && !before.trim().is_empty() {
                                    ps.has_visible_content = true;
                                }
                                delta_buf.push(before, ps.in_think);
                            }
                            ps.tag_buf.drain(..ic + tc_needle.len());
                            ps.in_tool_call = true;
                            ps.tool_call_buf.clear();
                            continue;
                        }
                        Some((ib, 2)) => {
                            if ib > 0 {
                                let before = &ps.tag_buf[..ib];
                                if !ps.in_think && !before.trim().is_empty() {
                                    ps.has_visible_content = true;
                                }
                                delta_buf.push(before, ps.in_think);
                            }
                            ps.tag_buf.drain(..ib + tb_needle.len());
                            ps.in_tool_batch = true;
                            continue;
                        }
                        Some((idx, 0)) => {
                            let before = &ps.tag_buf[..idx];
                            if !before.is_empty() {
                                if !ps.in_think && !before.trim().is_empty() {
                                    ps.has_visible_content = true;
                                }
                                delta_buf.push(before, ps.in_think);
                            }
                            ps.in_think = !ps.in_think;
                            let mut rest_start = idx + think_needle.len();
                            if !ps.in_think {
                                while ps.tag_buf[rest_start..].starts_with('\n') {
                                    rest_start += 1;
                                }
                            } else if ps.tag_buf[rest_start..].starts_with('\n') {
                                rest_start += 1;
                            }
                            ps.tag_buf.drain(..rest_start);
                            continue;
                        }
                        _ => {
                            let mut hold = 0usize;
                            for needle in [think_needle, tc_needle, tb_needle] {
                                let max_p = (needle.len() - 1).min(ps.tag_buf.len());
                                for k in (1..=max_p).rev() {
                                    if ps.tag_buf.is_char_boundary(ps.tag_buf.len() - k)
                                        && ps.tag_buf.ends_with(&needle[..k])
                                    {
                                        hold = hold.max(k);
                                        break;
                                    }
                                }
                            }
                            let emit_len = ps.tag_buf.len() - hold;
                            if emit_len > 0 {
                                let piece = &ps.tag_buf[..emit_len];
                                if !ps.in_think && !piece.trim().is_empty() {
                                    ps.has_visible_content = true;
                                }
                                delta_buf.push(piece, ps.in_think);
                                if !stop_sequences.is_empty() && !ps.in_think {
                                    ps.stop_tail.push_str(piece);
                                    let keep = max_stop_len.saturating_add(128);
                                    if ps.stop_tail.len() > keep * 2 {
                                        let mut cut = ps.stop_tail.len() - keep;
                                        while cut < ps.stop_tail.len()
                                            && !ps.stop_tail.is_char_boundary(cut)
                                        {
                                            cut += 1;
                                        }
                                        ps.stop_tail.drain(..cut);
                                    }
                                    if stop_sequences
                                        .iter()
                                        .any(|s| !s.is_empty() && ps.stop_tail.contains(s.as_str()))
                                    {
                                        ps.hit_stop_seq = true;
                                    }
                                }
                                ps.tag_buf.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
            }
            ready_batch
        };

        'gen_loop: while ps.step_toks < max_tokens {
            if is_cancelled() {
                break;
            }
            if slot.pos >= slot.max_ctx {
                ps.hit_loop_stop = true;
                break;
            }
            if is_qwen4_stop_tok(next) {
                if !ps.pending_tir_batch.is_empty() {
                    let tir_batch = std::mem::take(&mut ps.pending_tir_batch);
                    ps.in_tool_batch = false;
                    ps.awaiting_batch_cont = false;
                    ps.tag_buf.clear();
                    let _pause = DecodePauseGuard::pause(self);
                    let boundary_tok = self.tokenizer.im_end_id;
                    let (marker, tool_out, call_cnt, _) = self.execute_qwen4_tir_step(
                        tir_batch,
                        slot,
                        parent_slot_idx,
                        boundary_tok,
                        true,
                        None,
                        passes_override,
                        active_passes,
                        sampling,
                        tier0,
                        worker_client.as_ref(),
                        tir_fsm,
                        &is_cancelled,
                    )?;
                    ps.tir_hops += call_cnt;
                    on_delta(&marker, true);
                    let post_tir_think_disabled =
                        thinking_disabled || loop_guard.is_cumulative_budget_exhausted();
                    let delta_ids = self.encode_tir_continuation_ids(
                        boundary_tok,
                        true,
                        &tool_out,
                        post_tir_think_disabled,
                    );
                    let injection_pos = slot.pos;
                    if is_cancelled() {
                        break 'gen_loop;
                    }
                    require_room(injection_pos, delta_ids.len(), slot.max_ctx)?;
                    ps.history_ids.extend_from_slice(&delta_ids);
                    next = self.prefill_tir_delta_and_sample(
                        slot,
                        &delta_ids,
                        passes_override,
                        sampling,
                        None,
                        overlay_opt,
                        is_background,
                    )?;
                    ps.in_think = !post_tir_think_disabled;
                    ps.utf8_buf.clear();
                    loop_guard.reset_for_tir_hop();
                    continue;
                }
                let can_recover_stop = grammar_state.is_none()
                    && max_tokens.saturating_sub(ps.step_toks) >= 8
                    && slot.max_ctx.saturating_sub(slot.pos) >= 8
                    && !is_cancelled();
                match loop_guard.on_stop_token(
                    ps.in_think,
                    ps.in_tool_call || ps.in_tool_batch,
                    ps.tir_hops > 0,
                    can_recover_stop,
                ) {
                    Qwen4StopAction::AllowStop => break,
                    Qwen4StopAction::ForceCloseThink { reason } => {
                        tracing::warn!(
                            reason,
                            step_toks = ps.step_toks,
                            tir_hops = ps.tir_hops,
                            "qwen4 loop guard rescuing premature EOS inside <think>"
                        );
                        if !ps.utf8_buf.is_empty() {
                            ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
                            ps.utf8_buf.clear();
                        }
                        if !ps.tag_buf.is_empty() {
                            on_delta(&ps.tag_buf, true);
                            ps.tag_buf.clear();
                        }
                        let rescue_ids = self.tokenizer.encode("\n</think>\n\n", true);
                        if rescue_ids.is_empty() {
                            break;
                        }
                        let _pause = DecodePauseGuard::pause(self);
                        let injection_pos = slot.pos;
                        if is_cancelled() {
                            break 'gen_loop;
                        }
                        let charge = rescue_ids.len();
                        if rescue_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                            || charge >= max_tokens.saturating_sub(ps.step_toks)
                        {
                            ps.hit_loop_stop = true;
                            break 'gen_loop;
                        }
                        ps.step_toks += charge;
                        ps.history_ids.extend_from_slice(&rescue_ids);
                        next = self.prefill_tir_delta_and_sample(
                            slot,
                            &rescue_ids,
                            passes_override,
                            no_empty_stop_sampling,
                            None,
                            overlay_opt,
                            is_background,
                        )?;
                        ps.in_think = false;
                        continue;
                    }
                    Qwen4StopAction::ForceOpenAnswer { reason } => {
                        tracing::warn!(
                            reason,
                            step_toks = ps.step_toks,
                            tir_hops = ps.tir_hops,
                            "qwen4 loop guard rescuing empty EOS after </think>"
                        );
                        if !ps.utf8_buf.is_empty() {
                            ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
                            ps.utf8_buf.clear();
                        }
                        if !ps.tag_buf.is_empty() {
                            on_delta(&ps.tag_buf, false);
                            ps.tag_buf.clear();
                        }
                        let rescue_ids = self.tokenizer.encode("\n", true);
                        if rescue_ids.is_empty() {
                            break;
                        }
                        let _pause = DecodePauseGuard::pause(self);
                        let injection_pos = slot.pos;
                        if is_cancelled() {
                            break 'gen_loop;
                        }
                        let charge = rescue_ids.len();
                        if rescue_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                            || charge >= max_tokens.saturating_sub(ps.step_toks)
                        {
                            ps.hit_loop_stop = true;
                            break 'gen_loop;
                        }
                        ps.step_toks += charge;
                        ps.history_ids.extend_from_slice(&rescue_ids);
                        next = self.prefill_tir_delta_and_sample(
                            slot,
                            &rescue_ids,
                            passes_override,
                            no_empty_stop_sampling,
                            None,
                            overlay_opt,
                            is_background,
                        )?;
                        continue;
                    }
                }
            }
            if track_penalties {
                slot.record_gen_token(next);
            }
            let was_content_tok = !ps.in_think
                && !ps.in_tool_call
                && !ps.in_tool_batch
                && Some(next) != self.tokenizer.think_start_id
                && Some(next) != self.tokenizer.think_end_id;
            let pending_tir = emit_and_parse(
                &mut ps,
                next,
                &*tir_fsm,
                &mut pending_deltas,
                &mut pending_outer_tcs,
            );
            if !async_overlap || want_logprobs {
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
            }
            if ps.has_visible_content {
                loop_guard.note_content("x");
            }
            if ps.emitted_outer_tool_calls {
                loop_guard.note_tool_call();
            }
            if want_logprobs {
                if let Some(summary) = next_topk.take() {
                    if was_content_tok && !ps.in_think && !ps.in_tool_call && !ps.in_tool_batch {
                        let lp = build_qwen4_token_logprob(
                            |tid| self.tokenizer.token_bytes(tid).to_vec(),
                            next,
                            &summary,
                            top_logprobs_limit,
                        );
                        on_logprob(lp);
                    }
                }
            }
            if ps.step_toks >= max_tokens || is_cancelled() || ps.hit_stop_seq {
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                break;
            }

            // If a Tier-0 or Tier-1 TIR call/batch triggered, pause decode participation (so sibling C=2..12
            // lanes don't stall on tool I/O), execute eligible read-only calls concurrently, emit Modesty-
            // compatible batch/hop telemetry, and inject the continuation directly onto the hot slot!
            if let Some(tir_batch) = pending_tir {
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                let _pause = DecodePauseGuard::pause(self);
                let (marker, tool_out, call_cnt, _) = self.execute_qwen4_tir_step(
                    tir_batch,
                    slot,
                    parent_slot_idx,
                    next,
                    false,
                    None,
                    passes_override,
                    active_passes,
                    sampling,
                    tier0,
                    worker_client.as_ref(),
                    tir_fsm,
                    &is_cancelled,
                )?;
                ps.tir_hops += call_cnt;
                on_delta(&marker, true);
                let post_tir_think_disabled =
                    thinking_disabled || loop_guard.is_cumulative_budget_exhausted();
                let delta_ids = self.encode_tir_continuation_ids(
                    next,
                    false,
                    &tool_out,
                    post_tir_think_disabled,
                );
                let injection_pos = slot.pos;
                if is_cancelled() {
                    break 'gen_loop;
                }
                require_room(injection_pos, delta_ids.len(), slot.max_ctx)?;
                ps.history_ids.extend_from_slice(&delta_ids[1..]);
                next = self.prefill_tir_delta_and_sample(
                    slot,
                    &delta_ids,
                    passes_override,
                    sampling,
                    None,
                    overlay_opt,
                    is_background,
                )?;
                ps.in_think = !post_tir_think_disabled;
                ps.utf8_buf.clear();
                loop_guard.reset_for_tir_hop();
                continue;
            }

            match loop_guard.on_token_with_tool_state(
                next,
                ps.in_think,
                ps.in_tool_call || ps.in_tool_batch,
                true,
            ) {
                Qwen4GuardAction::None => {}
                Qwen4GuardAction::ForceCloseThink { reason, detail } => {
                    pending_deltas.flush(&mut on_delta);
                    flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                    tracing::warn!(
                        reason,
                        detail,
                        step_toks = ps.step_toks,
                        "qwen4 loop guard forcing </think> wrap-up"
                    );
                    if ps.in_tool_call || ps.in_tool_batch {
                        let mut aborted = String::from("<tool_call>");
                        aborted.push_str(&ps.tool_call_buf);
                        aborted.push_str(&ps.tag_buf);
                        on_delta(&aborted, true);
                        ps.in_tool_call = false;
                        ps.in_tool_batch = false;
                        ps.awaiting_batch_cont = false;
                        ps.tool_call_buf.clear();
                        ps.pending_tir_batch.clear();
                    }
                    let _pause = DecodePauseGuard::pause(self);
                    let close_ids = build_think_close_ids(next);
                    let injection_pos = slot.pos;
                    if is_cancelled() {
                        break 'gen_loop;
                    }
                    let charge = close_ids.len() - 1;
                    if close_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                        || charge >= max_tokens.saturating_sub(ps.step_toks)
                    {
                        ps.hit_loop_stop = true;
                        break 'gen_loop;
                    }
                    ps.step_toks += charge;
                    ps.history_ids.extend_from_slice(&close_ids[1..]);
                    next = self.prefill_tir_delta_and_sample(
                        slot,
                        &close_ids,
                        passes_override,
                        no_empty_stop_sampling,
                        None,
                        overlay_opt,
                        is_background,
                    )?;
                    ps.in_think = false;
                    ps.tag_buf.clear();
                    ps.utf8_buf.clear();
                    continue;
                }
                Qwen4GuardAction::StopLoop { reason, detail } => {
                    pending_deltas.flush(&mut on_delta);
                    flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                    tracing::warn!(
                        reason,
                        detail,
                        step_toks = ps.step_toks,
                        "qwen4 loop guard stopping degenerate repetition"
                    );
                    ps.hit_loop_stop = true;
                    break;
                }
            }

            // Advance grammar state for emitted visible tokens (outside `<think>`).
            if let (Some(ref mut gram), Some(ref vocab)) = (&mut grammar_state, &grammar_vocab) {
                if !ps.in_think {
                    gram.advance_token(next, vocab);
                }
            }
            // Batched DFlash2 for eligible multi-lane steps (B*K <= 32 with SPEC16).
            // Single-lane (`C=1`): full DFlash2 Block-8 + Prompt-Lookup for BOTH greedy AND temp>0!
            let remaining = max_tokens
                .saturating_sub(ps.step_toks)
                .min(slot.max_ctx.saturating_sub(slot.pos))
                .min(loop_guard.draft_room(ps.in_think));
            let grammar_active = grammar_state.is_some() && !ps.in_think;
            let use_c_batch = !use_overlay
                && !want_logprobs
                && !grammar_active
                && (self
                    .decoding_turns
                    .load(std::sync::atomic::Ordering::Relaxed)
                    >= 2
                    || self
                        .prefilling_turns
                        .load(std::sync::atomic::Ordering::Relaxed)
                        > 0);
            let mut allow_mid_tir_rollback = true;
            let lookup_hist = &ps.history_ids[..ps.history_ids.len().saturating_sub(1)];
            let spec_res = if use_c_batch {
                allow_mid_tir_rollback = false;
                // Keep multi-lane batched speculation active whenever `</tool_call>` cannot trigger
                // an in-loop TIR interception:
                // - When TIR is disabled or an outer tool call already streamed, TIR can never fire,
                //   so full single-lane K=8 (clamped by `adaptive_batch_draft_cap` for B>=2)
                //   stays enabled even inside large `write_file`/`edit_file` payloads.
                // - Inside `<tool_call>` while TIR is active, once `<function=NAME>` closes we check
                //   whether `NAME` is a TIR/intercept candidate; pure outer tools (`write_file`,
                //   `edit_file`, `web_fetch`, `mcp_plugin`, etc.) keep full DFlash2 speculation
                //   instead of dropping `max_d` to 0 and poisoning sibling lanes!
                // - Outside `<tool_call>` while TIR is active, cap `max_d` to 4 (K=5, commits <= 5
                //   tokens; clamped to 3/K=4 for B>=2) so a minimal `<tool_call><function=x></function></tool_call>`
                //   (>= 6 tokens) can never open and close inside one non-rollbackable verify block.
                let tir_could_fire = any_tir_enabled && !ps.emitted_outer_tool_calls;
                let in_tir_risk_tool = ps.in_tool_call
                    && tool_call_may_intercept_tir(
                        &ps.tool_call_buf,
                        any_tir_enabled,
                        ps.emitted_outer_tool_calls,
                        !ps.pending_tir_batch.is_empty(),
                    );
                let tag_tir_risk = tir_could_fire && ps.tag_buf.contains('<');
                let max_d = if !spec_allowed
                    || remaining < 2
                    || in_tir_risk_tool
                    || ps.in_tool_batch
                    || ps.awaiting_batch_cont
                    || !ps.pending_tir_batch.is_empty()
                    || tag_tir_risk
                {
                    0
                } else if !tir_could_fire || ps.in_tool_call {
                    // Either TIR cannot fire in this turn, or we are inside a confirmed pure-outer
                    // `<tool_call>` (closing it flips `emitted_outer_tool_calls = true`).
                    (remaining - 1).min(crate::QDF2_MAX_DRAFTS)
                } else {
                    (remaining - 1).min(4)
                };
                // SGLang-style async overlap: enqueue step N+1 onto the GPU batch driver FIRST,
                // then deliver step N's SSE deltas / outer tool calls CONCURRENTLY while the GPU
                // executes step N+1, and finally park on the per-request `ReplySlot`!
                let handle = self.enqueue_batch_step_async(
                    slot,
                    next,
                    lookup_hist,
                    max_d,
                    sampling,
                    Some(active_passes),
                    is_background,
                );
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                match handle.wait()? {
                    Qwen4BatchReply::SingleTok(tok) => {
                        next = tok;
                        None
                    }
                    Qwen4BatchReply::Spec(sr) => Some(sr),
                }
            } else if grammar_active {
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                let gram = grammar_state.as_ref().unwrap();
                let vocab = grammar_vocab.as_ref().unwrap();
                let logits = {
                    let mut exec = self.exec.lock();
                    let orig_passes = exec.loop_cfg.passes;
                    if let Some(p) = passes_override {
                        exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                    }
                    let res = exec.forward_tokens_logits(slot, &[next]);
                    if res.is_ok() {
                        self.maybe_sample_neural_pulse_single(slot, &exec.stream);
                    }
                    exec.loop_cfg.passes = orig_passes;
                    res?
                };
                // Sample on CPU strictly AFTER releasing `self.exec.lock()` so concurrent GPU lanes never stall.
                next = gram.sample_valid_token(
                    &logits,
                    vocab,
                    sampling,
                    (slot.pos as u64) ^ ((ps.step_toks as u64) << 16),
                );
                next_topk = None;
                None
            } else {
                pending_deltas.flush(&mut on_delta);
                flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                let ov_ref = overlay_opt.map(|o| o.as_ref());
                // Single-lane (`C=1`): active drafter (DFlash2 Block-8) + Prompt-Lookup
                // works for BOTH greedy AND temp>0 via exact Draft + Target-Sample Matching!
                let step_res = if spec_allowed
                    && !want_logprobs
                    && exec.has_active_drafter()
                    && remaining >= 2
                {
                    let max_d = (remaining - 1)
                        .min(exec.active_max_drafts())
                        .min(crate::QDF2_MAX_DRAFTS);
                    if allow_mid_tir_rollback {
                        exec.ensure_spec_ssm_base()?;
                    }
                    exec.speculative_step_sampled_with_overlay(
                        slot,
                        next,
                        max_d,
                        sampling,
                        lookup_hist,
                        ov_ref,
                    )
                    .map(Some)
                } else {
                    exec.forward_tokens_sampled_with_overlay_and_topk(
                        slot,
                        &[next],
                        sampling,
                        ov_ref,
                        logprobs_fetch_k,
                    )
                    .map(|(tok, topk)| {
                        next = tok;
                        next_topk = topk;
                        None
                    })
                };
                if step_res.is_ok() {
                    self.maybe_sample_neural_pulse_single(slot, &exec.stream);
                }
                exec.loop_cfg.passes = orig_passes;
                step_res?
            };

            if let Some(res) = spec_res {
                let m = res.tokens.len();
                // Emit verified prefix tokens `0..m-1` (already committed into `slot`) with exact EOS & mid-block TIR rollback!
                for ti in 0..m.saturating_sub(1) {
                    let tok = res.tokens[ti];
                    if is_qwen4_stop_tok(tok) {
                        if !ps.pending_tir_batch.is_empty() {
                            let tir_batch = std::mem::take(&mut ps.pending_tir_batch);
                            ps.in_tool_batch = false;
                            ps.awaiting_batch_cont = false;
                            ps.tag_buf.clear();
                            let _pause = DecodePauseGuard::pause(self);
                            let boundary_tok = self.tokenizer.im_end_id;
                            let keep_len = ti + 1;
                            let rollback = if allow_mid_tir_rollback
                                && keep_len < res.n_committed
                                && self.mid_spec_rollback_available(slot, keep_len)
                            {
                                Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                            } else {
                                None
                            };
                            let (marker, tool_out, call_cnt, rb_consumed) = self
                                .execute_qwen4_tir_step(
                                    tir_batch,
                                    slot,
                                    parent_slot_idx,
                                    boundary_tok,
                                    true,
                                    rollback,
                                    passes_override,
                                    active_passes,
                                    sampling,
                                    tier0,
                                    worker_client.as_ref(),
                                    tir_fsm,
                                    &is_cancelled,
                                )?;
                            ps.tir_hops += call_cnt;
                            on_delta(&marker, true);
                            let post_tir_think_disabled =
                                thinking_disabled || loop_guard.is_cumulative_budget_exhausted();
                            let delta_ids = self.encode_tir_continuation_ids(
                                boundary_tok,
                                true,
                                &tool_out,
                                post_tir_think_disabled,
                            );
                            let injection_pos = (if rb_consumed { None } else { rollback })
                                .map_or(slot.pos, |(base, _, kept)| {
                                    base.saturating_add(kept.len())
                                });
                            if is_cancelled() {
                                break 'gen_loop;
                            }
                            require_room(injection_pos, delta_ids.len(), slot.max_ctx)?;
                            ps.history_ids.extend_from_slice(&delta_ids);
                            next = self.prefill_tir_delta_and_sample(
                                slot,
                                &delta_ids,
                                passes_override,
                                sampling,
                                if rb_consumed { None } else { rollback },
                                overlay_opt,
                                is_background,
                            )?;
                            ps.in_think = !post_tir_think_disabled;
                            ps.utf8_buf.clear();
                            loop_guard.reset_for_tir_hop();
                            continue 'gen_loop;
                        }
                        let can_recover_stop = allow_mid_tir_rollback
                            && grammar_state.is_none()
                            && max_tokens.saturating_sub(ps.step_toks) >= 8
                            && slot.max_ctx.saturating_sub(slot.pos) >= 8
                            && !is_cancelled();
                        match loop_guard.on_stop_token(
                            ps.in_think,
                            ps.in_tool_call || ps.in_tool_batch,
                            ps.tir_hops > 0,
                            can_recover_stop,
                        ) {
                            Qwen4StopAction::AllowStop => break 'gen_loop,
                            Qwen4StopAction::ForceCloseThink { reason } => {
                                tracing::warn!(
                                    reason,
                                    step_toks = ps.step_toks,
                                    tir_hops = ps.tir_hops,
                                    "qwen4 loop guard rescuing premature EOS inside <think> (mid-spec)"
                                );
                                if !ps.utf8_buf.is_empty() {
                                    ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
                                    ps.utf8_buf.clear();
                                }
                                if !ps.tag_buf.is_empty() {
                                    on_delta(&ps.tag_buf, true);
                                    ps.tag_buf.clear();
                                }
                                let rescue_ids = self.tokenizer.encode("\n</think>\n\n", true);
                                if rescue_ids.is_empty() {
                                    break 'gen_loop;
                                }
                                let _pause = DecodePauseGuard::pause(self);
                                let keep_len = ti + 1;
                                if keep_len < res.n_committed
                                    && !self.mid_spec_rollback_available(slot, keep_len)
                                {
                                    // This block (tree/batched spec) cannot be
                                    // rolled back; the rescue is optional, so
                                    // take the plain stop instead of aborting
                                    // the generation on a rejected rollback.
                                    break 'gen_loop;
                                }
                                let rollback = if keep_len < res.n_committed {
                                    Some((
                                        res.pos0,
                                        res.prev_ple_ctx,
                                        &res.verified_block[..keep_len],
                                    ))
                                } else {
                                    None
                                };
                                let injection_pos = (rollback)
                                    .map_or(slot.pos, |(base, _, kept)| {
                                        base.saturating_add(kept.len())
                                    });
                                if is_cancelled() {
                                    break 'gen_loop;
                                }
                                let charge = rescue_ids.len();
                                if rescue_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                                    || charge >= max_tokens.saturating_sub(ps.step_toks)
                                {
                                    ps.hit_loop_stop = true;
                                    break 'gen_loop;
                                }
                                ps.step_toks += charge;
                                ps.history_ids.extend_from_slice(&rescue_ids);
                                next = self.prefill_tir_delta_and_sample(
                                    slot,
                                    &rescue_ids,
                                    passes_override,
                                    no_empty_stop_sampling,
                                    rollback,
                                    overlay_opt,
                                    is_background,
                                )?;
                                ps.in_think = false;
                                continue 'gen_loop;
                            }
                            Qwen4StopAction::ForceOpenAnswer { reason } => {
                                tracing::warn!(
                                    reason,
                                    step_toks = ps.step_toks,
                                    tir_hops = ps.tir_hops,
                                    "qwen4 loop guard rescuing empty EOS after </think> (mid-spec)"
                                );
                                if !ps.utf8_buf.is_empty() {
                                    ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
                                    ps.utf8_buf.clear();
                                }
                                if !ps.tag_buf.is_empty() {
                                    on_delta(&ps.tag_buf, false);
                                    ps.tag_buf.clear();
                                }
                                let rescue_ids = self.tokenizer.encode("\n", true);
                                if rescue_ids.is_empty() {
                                    break 'gen_loop;
                                }
                                let _pause = DecodePauseGuard::pause(self);
                                let keep_len = ti + 1;
                                if keep_len < res.n_committed
                                    && !self.mid_spec_rollback_available(slot, keep_len)
                                {
                                    // See the premature-EOS rescue above:
                                    // no rollback is possible for this block,
                                    // so take the plain stop.
                                    break 'gen_loop;
                                }
                                let rollback = if keep_len < res.n_committed {
                                    Some((
                                        res.pos0,
                                        res.prev_ple_ctx,
                                        &res.verified_block[..keep_len],
                                    ))
                                } else {
                                    None
                                };
                                let injection_pos = (rollback)
                                    .map_or(slot.pos, |(base, _, kept)| {
                                        base.saturating_add(kept.len())
                                    });
                                if is_cancelled() {
                                    break 'gen_loop;
                                }
                                let charge = rescue_ids.len();
                                if rescue_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                                    || charge >= max_tokens.saturating_sub(ps.step_toks)
                                {
                                    ps.hit_loop_stop = true;
                                    break 'gen_loop;
                                }
                                ps.step_toks += charge;
                                ps.history_ids.extend_from_slice(&rescue_ids);
                                next = self.prefill_tir_delta_and_sample(
                                    slot,
                                    &rescue_ids,
                                    passes_override,
                                    no_empty_stop_sampling,
                                    rollback,
                                    overlay_opt,
                                    is_background,
                                )?;
                                continue 'gen_loop;
                            }
                        }
                    }
                    if track_penalties {
                        slot.record_gen_token(tok);
                    }
                    let mid_tir = emit_and_parse(
                        &mut ps,
                        tok,
                        &*tir_fsm,
                        &mut pending_deltas,
                        &mut pending_outer_tcs,
                    );
                    pending_deltas.flush(&mut on_delta);
                    flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
                    if ps.has_visible_content {
                        loop_guard.note_content("x");
                    }
                    if ps.emitted_outer_tool_calls {
                        loop_guard.note_tool_call();
                    }
                    if ps.step_toks >= max_tokens || is_cancelled() || ps.hit_stop_seq {
                        break 'gen_loop;
                    }
                    if let Some(tir_batch) = mid_tir {
                        let _pause = DecodePauseGuard::pause(self);
                        let keep_len = ti + 1;
                        let rollback = if allow_mid_tir_rollback
                            && keep_len < res.n_committed
                            && self.mid_spec_rollback_available(slot, keep_len)
                        {
                            Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                        } else {
                            None
                        };
                        let (marker, tool_out, call_cnt, rb_consumed) = self
                            .execute_qwen4_tir_step(
                                tir_batch,
                                slot,
                                parent_slot_idx,
                                tok,
                                false,
                                rollback,
                                passes_override,
                                active_passes,
                                sampling,
                                tier0,
                                worker_client.as_ref(),
                                tir_fsm,
                                &is_cancelled,
                            )?;
                        ps.tir_hops += call_cnt;
                        on_delta(&marker, true);
                        let post_tir_think_disabled =
                            thinking_disabled || loop_guard.is_cumulative_budget_exhausted();
                        let delta_ids = self.encode_tir_continuation_ids(
                            tok,
                            false,
                            &tool_out,
                            post_tir_think_disabled,
                        );
                        let injection_pos = (if rb_consumed { None } else { rollback })
                            .map_or(slot.pos, |(base, _, kept)| base.saturating_add(kept.len()));
                        if is_cancelled() {
                            break 'gen_loop;
                        }
                        require_room(injection_pos, delta_ids.len(), slot.max_ctx)?;
                        ps.history_ids.extend_from_slice(&delta_ids[1..]);
                        next = self.prefill_tir_delta_and_sample(
                            slot,
                            &delta_ids,
                            passes_override,
                            sampling,
                            if rb_consumed { None } else { rollback },
                            overlay_opt,
                            is_background,
                        )?;
                        ps.in_think = !post_tir_think_disabled;
                        ps.utf8_buf.clear();
                        loop_guard.reset_for_tir_hop();
                        continue 'gen_loop;
                    }
                    match loop_guard.on_token_with_tool_state(
                        tok,
                        ps.in_think,
                        ps.in_tool_call || ps.in_tool_batch,
                        allow_mid_tir_rollback
                            && (ti + 1 >= res.n_committed
                                || self.mid_spec_rollback_available(slot, ti + 1)),
                    ) {
                        Qwen4GuardAction::None => {}
                        Qwen4GuardAction::ForceCloseThink { reason, detail } => {
                            tracing::warn!(
                                reason,
                                detail,
                                step_toks = ps.step_toks,
                                "qwen4 loop guard forcing </think> wrap-up (mid-spec)"
                            );
                            if ti + 1 < res.n_committed
                                && !self.mid_spec_rollback_available(slot, ti + 1)
                            {
                                // This block (tree/batched spec) cannot be
                                // rolled back to the guard point, and feeding
                                // the close ids without a rollback would
                                // desync slot state from the emitted history.
                                // Defer instead: stop consuming this block
                                // here; the single-token guard at the top of
                                // the loop re-fires on the block's last token
                                // and applies the wrap-up with no rollback.
                                tracing::warn!(
                                    step_toks = ps.step_toks,
                                    "qwen4 loop guard deferring </think> wrap-up to spec block boundary (mid-block rollback unavailable)"
                                );
                                continue;
                            }
                            if ps.in_tool_call || ps.in_tool_batch {
                                let mut aborted = String::from("<tool_call>");
                                aborted.push_str(&ps.tool_call_buf);
                                aborted.push_str(&ps.tag_buf);
                                on_delta(&aborted, true);
                                ps.in_tool_call = false;
                                ps.in_tool_batch = false;
                                ps.awaiting_batch_cont = false;
                                ps.tool_call_buf.clear();
                                ps.pending_tir_batch.clear();
                            }
                            let _pause = DecodePauseGuard::pause(self);
                            let close_ids = build_think_close_ids(tok);

                            let keep_len = ti + 1;
                            let rollback = if keep_len < res.n_committed {
                                Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                            } else {
                                None
                            };
                            let injection_pos = (if keep_len < res.n_committed {
                                Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                            } else {
                                None
                            })
                            .map_or(slot.pos, |(base, _, kept)| base.saturating_add(kept.len()));
                            if is_cancelled() {
                                break 'gen_loop;
                            }
                            let charge = close_ids.len() - 1;
                            if close_ids.len() >= slot.max_ctx.saturating_sub(injection_pos)
                                || charge >= max_tokens.saturating_sub(ps.step_toks)
                            {
                                ps.hit_loop_stop = true;
                                break 'gen_loop;
                            }
                            ps.step_toks += charge;
                            ps.history_ids.extend_from_slice(&close_ids[1..]);
                            next = self.prefill_tir_delta_and_sample(
                                slot,
                                &close_ids,
                                passes_override,
                                no_empty_stop_sampling,
                                rollback,
                                overlay_opt,
                                is_background,
                            )?;
                            ps.in_think = false;
                            ps.tag_buf.clear();
                            ps.utf8_buf.clear();
                            continue 'gen_loop;
                        }
                        Qwen4GuardAction::StopLoop { reason, detail } => {
                            tracing::warn!(
                                reason,
                                detail,
                                step_toks = ps.step_toks,
                                "qwen4 loop guard stopping degenerate repetition (mid-spec)"
                            );
                            ps.hit_loop_stop = true;
                            break 'gen_loop;
                        }
                    }
                }
                next = res.tokens[m - 1];
            }
        }
        pending_deltas.flush(&mut on_delta);
        flush_pending_tool_calls(&mut pending_outer_tcs, &mut on_tool_call);
        {
            let rem = (ps.out_ids.len() & 7) as u64;
            if rem > 0 {
                self.total_generated_tokens
                    .fetch_add(rem, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if !ps.utf8_buf.is_empty() {
            ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
            ps.utf8_buf.clear();
        }
        if !is_cancelled() {
            if ps.in_tool_call {
                let mut raw_body = std::mem::take(&mut ps.tool_call_buf);
                raw_body.push_str(&ps.tag_buf);
                ps.tag_buf.clear();
                // If EOS arrived right after `</function>` (only missing the closing `</tool_call>`),
                // recover the complete outer tool call instead of discarding it.
                let looks_closed =
                    raw_body.contains("</function>") || raw_body.trim_end().ends_with('}');
                if !ps.hit_loop_stop && looks_closed {
                    if let Some((tname, targs)) = parse_qwen4_tool_call(&raw_body) {
                        let is_client_tool = client_tool_names.contains(&tname);
                        let is_internal_tir_only = !is_client_tool
                            && (barbatos_tir::TIER0_TOOL_NAMES.contains(&tname.as_str())
                                || barbatos_tir::TIER1_KERNEL_NAMES.contains(&tname.as_str()));
                        if !is_internal_tir_only
                            && (is_client_tool || (has_outer_tools && client_tool_names.is_empty()))
                        {
                            on_tool_call(tname, targs);
                            ps.emitted_outer_tool_calls = true;
                            ps.in_tool_call = false;
                        }
                    }
                }
                if ps.in_tool_call {
                    // Unclosed `<tool_call>` hit max_tokens/EOS/StopLoop: route truncated markup to
                    // reasoning instead of leaking broken `<tool_call><function=...` XML into content,
                    // and flag truncation so the server reports `finish_reason="length"`.
                    ps.had_truncated_tool_call = true;
                    let mut unclosed = String::from("<tool_call>");
                    unclosed.push_str(&raw_body);
                    on_delta(&unclosed, true);
                }
            } else if !ps.tag_buf.is_empty() {
                on_delta(&ps.tag_buf, ps.in_think);
            }
        }
        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
        let final_tps = ps.out_ids.len() as f64 / elapsed;
        let stateless_vision =
            prepared.vision.is_some() && slot.session_id.is_none() && slot.vmm_paged;
        if stateless_vision {
            // One-shot vision turns embed unique image patch KV that will never get a prefix hit.
            // Release VMM pages non-blockingly if the executor is free; otherwise mark `last_used_unix = 0`
            // so the next stateless TTL sweep reclaims the slot immediately without stalling this reply.
            if let Some(exec) = self.exec.try_lock() {
                let _ = slot.reset(&exec.stream);
            }
            slot.last_used_unix = 0;
        } else {
            slot.last_used_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(slot.last_used_unix);
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            self.total_completed_turns.fetch_add(1, Relaxed);
            if let Some(hint) = self.slot_pos_hints.get(telemetry_slot_idx) {
                hint.store(slot.pos, Relaxed);
            }
            if ps.out_ids.len() >= 4 && final_tps.is_finite() && final_tps > 0.0 {
                self.last_decode_tps_x10
                    .store((final_tps * 10.0).round() as u64, Relaxed);
            }
        }
        Ok((
            ps.out_ids.len(),
            final_tps,
            active_passes,
            prompt_len,
            cached_prompt_tokens,
            ps.tir_hops,
            loop_mode,
            ps.emitted_outer_tool_calls,
            ps.hit_loop_stop || ps.had_truncated_tool_call,
        ))
    }

    /// Evaluate next-token GPU Top-K ($K \le 64$) + entropy + optional hidden state on Motor B
    /// for EVOI Byte-Trie KL-Barycenter fusion! Acquires the bipartite callee permit and uses
    /// dedicated tail slot `slots[slots.len() - 1]` (or slot `0` when `slots.len() == 1`).
    pub fn eval_topk_sync(
        &self,
        tokens: &[u32],
        reset_first: bool,
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        if self.slots.is_empty() {
            bail!("Qwen4PeerRuntime has no allocated slots");
        }
        let _callee_guard = self
            .coordinator
            .acquire_callee_blocking(MotorId::Inkling, 0)?;
        let bary_idx = self.slots.len() - 1;
        let mut slot = self.slots[bary_idx].lock();
        let mut exec = self.exec.lock();
        if reset_first {
            slot.reset(&exec.stream)?;
        }
        require_room(slot.pos, tokens.len(), slot.max_ctx)?;
        exec.forward_tokens_topk(&mut slot, tokens, k, capture_hidden)
    }

    /// Diagnostic probe for decision-head experiments: run one forward pass over
    /// `tokens` on a fresh temporary slot (warm chat lanes are never touched, no
    /// KV is kept) and return the top-k next-token distribution plus the final
    /// pre-lm_head hidden state at the last token. Exposed by `POST /v1/hidden`.
    pub fn probe_hidden_tokens(&self, tokens: &[u32], k: usize) -> Result<TopKLogitSummary> {
        if tokens.is_empty() {
            bail!("probe_hidden_tokens: empty token list");
        }
        let k = k.clamp(1, 64);
        require_room(0, tokens.len(), self.max_ctx)?;
        let mut exec = self.exec.lock();
        let alloc_passes = self
            .default_passes
            .load(std::sync::atomic::Ordering::Relaxed)
            .clamp(1, self.max_passes.max(1));
        let max_ctx = (tokens.len() + 64).max(512);
        let mut slot = Qwen4SlotStateGpu::alloc_for_passes_kv(
            &exec.weights,
            max_ctx,
            alloc_passes,
            &exec.stream,
            exec.kv_quant,
        )?;
        exec.forward_tokens_topk(&mut slot, tokens, k, true)
    }

    /// Service a deadlock-free depth-1 `motor_consult` or `motor_delegate` call from Motor A!
    pub async fn handle_peer_call(
        self: &Arc<Self>,
        query: &str,
        budget_tokens: usize,
        is_delegate: bool,
    ) -> Result<String> {
        self.handle_peer_call_with_depth(query, budget_tokens, is_delegate, 0)
            .await
    }

    /// Service a depth-checked `motor_consult` or `motor_delegate` call from Motor A.
    /// Rejects any nested call (`caller_depth >= 1`) to guarantee bipartite depth-1 DAG acyclicity.
    pub async fn handle_peer_call_with_depth(
        self: &Arc<Self>,
        query: &str,
        budget_tokens: usize,
        is_delegate: bool,
        caller_depth: u8,
    ) -> Result<String> {
        if caller_depth >= 1 {
            bail!(
                "inter-motor peer call rejected: caller_depth={caller_depth} violates bipartite depth-1 DAG"
            );
        }
        if self.slots.is_empty() {
            bail!("Qwen4PeerRuntime has no allocated slots");
        }
        let _guard = self
            .coordinator
            .pause_for_peer_call(MotorId::Inkling, caller_depth)
            .await?;
        let peer = Arc::clone(self);
        let q = query.to_string();
        let passes = None; // Use active executor loop depth (T=3 when v4 adapter attached, else T=2)
        let effort = if is_delegate { "high" } else { "none" };
        let res = tokio::task::spawn_blocking(move || {
            let msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some("You are Qwen4-35B-A3B acting as a precision peer co-reasoner inside Barbatos Twin-Reactor. Be concise, mathematically exact, and verify your arithmetic.".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(q),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
            ];
            // Route inter-motor `motor_consult`/`motor_delegate` onto the dedicated tail slot
            // (`slots[n - 1]`, or slot `0` when `n == 1`) so peer calls NEVER evict warm Qwen4 chat lanes!
            let peer_slot = Some(peer.slots.len().saturating_sub(1));
            let mut full = String::new();
            peer.generate_chat_with_tools_inner(
                &msgs,
                &[],
                budget_tokens,
                effort,
                passes,
                Qwen4SamplingParams::greedy(),
                Qwen4TirOptions {
                    call_depth: caller_depth.saturating_add(1),
                    ..Qwen4TirOptions::default()
                },
                peer_slot,
                |delta, is_reasoning| {
                    if !is_reasoning {
                        full.push_str(delta);
                    }
                },
                |_name, _args| {},
                |_| {},
                || false,
            )?;
            Ok::<String, anyhow::Error>(full)
        })
        .await??;
        Ok(res)
    }
}

/// Compute the hard `<think>` token ceiling for a turn: reserves answer tokens from `max_tokens`,
/// and when the caller left `reasoning_budget_tokens` unset (`None`), applies optional server-side
/// `default_think_cap` (`BARBATOS_QWEN4_DEFAULT_THINK_CAP`) so runaway unbounded thinking wraps up
/// cleanly instead of burning 14K+ tokens.
#[inline]
pub(super) fn effective_think_ceiling(
    max_tokens: usize,
    explicit_budget: Option<usize>,
    default_think_cap: usize,
) -> Option<usize> {
    let answer_reserve = (max_tokens / 4).min(2048);
    let base = (max_tokens > 256).then(|| max_tokens.saturating_sub(answer_reserve).max(128));
    if explicit_budget.is_none() && default_think_cap > 0 {
        base.map(|c| c.min(default_think_cap.max(128)))
    } else {
        base
    }
}

#[cfg(test)]
mod logprob_tests {
    use super::*;

    #[test]
    fn builds_exact_openai_token_logprob_from_topk_summary() {
        let summary = TopKLogitSummary {
            token_ids: vec![33, 32, 34],
            probs: vec![0.80, 0.15, 0.04],
            entropy: 0.62,
            margin: 0.65,
            loop_drift: 0.0,
            hidden_state: None,
        };
        let bytes_for = |tid: u32| match tid {
            32 => b"A".to_vec(),
            33 => b"B".to_vec(),
            34 => b"C".to_vec(),
            _ => b"?".to_vec(),
        };
        let lp = build_qwen4_token_logprob(bytes_for, 33, &summary, 2);
        assert_eq!(lp.token, "B");
        assert_eq!(lp.bytes, vec![b'B']);
        assert!((lp.logprob - (0.80f64).ln()).abs() < 1e-6);
        assert_eq!(lp.top_logprobs.len(), 2);
        assert_eq!(lp.top_logprobs[0].token, "B");
        assert_eq!(lp.top_logprobs[1].token, "A");
        assert!((lp.top_logprobs[1].logprob - (0.15f64).ln()).abs() < 1e-6);
        assert!((lp.entropy - 0.62).abs() < 1e-6);
        assert!((lp.margin - 0.65).abs() < 1e-6);
    }

    #[test]
    fn tail_sample_outside_topk_stays_finite_and_bounded() {
        let summary = TopKLogitSummary {
            token_ids: vec![1, 2],
            probs: vec![0.70, 0.25],
            entropy: 0.8,
            margin: 0.45,
            loop_drift: 0.0,
            hidden_state: None,
        };
        let lp = build_qwen4_token_logprob(|_| b"D".to_vec(), 99, &summary, 0);
        assert!(lp.logprob.is_finite());
        assert!(lp.logprob <= (0.05f64 + 1e-6).ln());
        assert!(lp.top_logprobs.is_empty());
    }

    #[test]
    fn effective_think_ceiling_caps_unbounded_only_when_configured() {
        use super::effective_think_ceiling;

        // Default (cap=0) matches legacy `max_tokens - min(max_tokens/4, 2048)`.
        assert_eq!(effective_think_ceiling(16384, None, 0), Some(14336));
        assert_eq!(effective_think_ceiling(256, None, 6144), None);

        // Configured default cap applies to unbounded callers (`None`), never overrides explicit budget.
        assert_eq!(effective_think_ceiling(16384, None, 6144), Some(6144));
        assert_eq!(effective_think_ceiling(4096, None, 6144), Some(3072));
        assert_eq!(
            effective_think_ceiling(16384, Some(12288), 6144),
            Some(14336)
        );
        assert_eq!(effective_think_ceiling(16384, None, 32), Some(128));
    }
}

#[cfg(test)]
mod qwen4_tir_dedup_tests {
    use super::is_redundant_tir_tool_schema;
    use std::collections::HashSet;

    #[test]
    fn redundant_tir_tool_schema_deduplication_works() {
        let mut client = HashSet::new();
        client.insert("read_file".to_string());
        client.insert("search_files".to_string());
        client.insert("hindsight_recall".to_string());

        assert!(is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "kb_recall",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_grep", true, &client, true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_lines",
            true,
            &client,
            true
        ));
        assert!(is_redundant_tir_tool_schema(
            "ctx_info", true, &client, true
        ));

        // Unique TIR capabilities are NEVER deduplicated.
        assert!(!is_redundant_tir_tool_schema(
            "python_calc",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sys_probe",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sandbox_patch",
            true,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "sandbox_test",
            true,
            &client,
            true
        ));

        // When intercept is off or dedup is disabled, keep all TIR schemas.
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            false,
            &client,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &client,
            false
        ));

        // TIR-only callers with no outer tools keep every TIR schema.
        let empty = HashSet::new();
        assert!(!is_redundant_tir_tool_schema(
            "fs_inspect",
            true,
            &empty,
            true
        ));
        assert!(!is_redundant_tir_tool_schema(
            "kb_recall",
            true,
            &empty,
            true
        ));
    }

    #[test]
    fn tool_call_may_intercept_tir_preserves_dflash2_for_outer_tools() {
        use super::tool_call_may_intercept_tir;

        // TIR disabled or outer tool already emitted -> never blocks speculation.
        assert!(!tool_call_may_intercept_tir("", false, false, false));
        assert!(!tool_call_may_intercept_tir(
            "<function=read_file>",
            true,
            true,
            false
        ));

        // Before `<function=...>` header closes, stay conservative.
        assert!(tool_call_may_intercept_tir(
            "\n<function=write_fi",
            true,
            false,
            false
        ));

        // Confirmed pure outer tools stay in full DFlash2 speculation!
        assert!(!tool_call_may_intercept_tir(
            "\n<function=write_file>\n<parameter=path>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=edit_file>\n<parameter=path>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=web_fetch>\n<parameter=url>",
            true,
            false,
            false
        ));
        assert!(!tool_call_may_intercept_tir(
            "\n<function=mcp_plugin>\n<parameter=plugin>",
            true,
            false,
            false
        ));

        // TIR Tier-0, Tier-1, and transparent-intercept candidates still guard rollback safety.
        assert!(tool_call_may_intercept_tir(
            "\n<function=python_calc>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=sys_probe>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=read_file>\n",
            true,
            false,
            false
        ));
        assert!(tool_call_may_intercept_tir(
            "\n<function=terminal>\n",
            true,
            false,
            false
        ));

        // Pending TIR batch always stays conservative because closing an outer call flushes it.
        assert!(tool_call_may_intercept_tir(
            "\n<function=write_file>\n",
            true,
            false,
            true
        ));
    }
}

#[cfg(test)]
mod piggyback_tile_tests {
    use super::*;

    #[test]
    fn piggyback_env_parsers_handle_defaults_clamps_and_false_values() {
        assert_eq!(parse_df2_prefill_tail(None), 2048);
        assert_eq!(parse_df2_prefill_tail(Some("512")), 512);
        assert_eq!(parse_df2_prefill_tail(Some(" 1024 ")), 1024);
        assert_eq!(parse_df2_prefill_tail(Some("16")), 64);
        assert_eq!(parse_df2_prefill_tail(Some("4096")), 2048);
        assert_eq!(parse_df2_prefill_tail(Some("bogus")), 2048);

        assert!(!parse_piggyback_disabled(None));
        assert!(!parse_piggyback_disabled(Some("")));
        assert!(!parse_piggyback_disabled(Some("   ")));
        assert!(!parse_piggyback_disabled(Some("0")));
        assert!(!parse_piggyback_disabled(Some(" 0 ")));
        assert!(!parse_piggyback_disabled(Some("false")));
        assert!(!parse_piggyback_disabled(Some("FALSE")));
        assert!(parse_piggyback_disabled(Some("1")));
        assert!(parse_piggyback_disabled(Some("true")));

        assert_eq!(parse_piggyback_chunk(None, 512), 512);
        assert_eq!(parse_piggyback_chunk(Some("256"), 512), 256);
        assert_eq!(parse_piggyback_chunk(Some("4"), 512), 16);
        assert_eq!(parse_piggyback_chunk(Some("4096"), 512), 1024);
        assert_eq!(parse_piggyback_chunk(Some("bad"), 256), 256);
    }

    #[test]
    fn aligned_piggyback_take_fits_tile_buckets_without_tail_wave() {
        // Target 256 with dec_now in 1..=24 keeps M = take + dec_now == 256 when remaining > 256.
        for dec in 1..=24usize {
            let take = aligned_piggyback_take(1000, 256, 1000, dec);
            assert_eq!(take + dec, 256, "dec={dec}");
        }
        // Target 512 and 128 buckets align identically.
        assert_eq!(aligned_piggyback_take(2000, 512, 1000, 12), 500);
        assert_eq!(aligned_piggyback_take(2000, 128, 1000, 24), 104);
        // dec_now > QWEN4_MAX_BATCH_DECODE clamps to mixed piggyback's 24-lane decode cap.
        assert_eq!(aligned_piggyback_take(2000, 256, 1000, 48), 232);
        // Floor of 64 (or cap when target_chunk < 64) prevents tiny chunks.
        assert_eq!(aligned_piggyback_take(2000, 72, 1000, 24), 64);
        assert_eq!(aligned_piggyback_take(2000, 32, 1000, 8), 32);
        // When remaining <= cap, take all remaining in one pass instead of splitting.
        assert_eq!(aligned_piggyback_take(256, 256, 1000, 8), 256);
        assert_eq!(aligned_piggyback_take(200, 256, 1000, 8), 200);
        assert_eq!(aligned_piggyback_take(0, 256, 1000, 8), 0);
        // Respects max_piggy_rows ceiling.
        assert_eq!(aligned_piggyback_take(1000, 512, 300, 8), 300);
    }

    #[test]
    fn clip_take_before_df2_tail_keeps_pre_tail_tokens_on_piggyback_path() {
        // Crossing df2_start while piggybacking clips take to df2_start - off.
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, true, true), 444);
        // Already ending at or before df2_start: unchanged.
        assert_eq!(clip_take_before_df2_tail(0, 508, 952, true, true), 508);
        assert_eq!(clip_take_before_df2_tail(508, 444, 952, true, true), 444);
        // Already at or past df2_start: unchanged.
        assert_eq!(clip_take_before_df2_tail(952, 256, 952, true, true), 256);
        assert_eq!(clip_take_before_df2_tail(1000, 256, 952, true, true), 256);
        // Not needing DF2 tail (e.g. dec_now >= df2_max_batch) or cannot piggyback: unchanged.
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, true, false), 508);
        assert_eq!(clip_take_before_df2_tail(508, 508, 952, false, true), 508);
    }
}

/// Default DFlash2 prefill tail length (fills the full 2,048-token sliding window from token 1).
pub(super) const QWEN4_DF2_PREFILL_TAIL_DEFAULT: usize = 2048;

#[inline]
pub(super) fn parse_df2_prefill_tail(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(64, 2048))
        .unwrap_or(QWEN4_DF2_PREFILL_TAIL_DEFAULT)
}

pub(super) fn qwen4_df2_prefill_tail() -> usize {
    static DF2_PREFILL_TAIL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DF2_PREFILL_TAIL.get_or_init(|| {
        parse_df2_prefill_tail(
            std::env::var("BARBATOS_QWEN4_DF2_PREFILL_TAIL")
                .ok()
                .as_deref(),
        )
    })
}

#[inline]
pub(super) fn parse_piggyback_disabled(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

pub(super) fn qwen4_piggyback_disabled() -> bool {
    static PIGGYBACK_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PIGGYBACK_DISABLED.get_or_init(|| {
        parse_piggyback_disabled(
            std::env::var("BARBATOS_QWEN4_DISABLE_PIGGYBACK")
                .ok()
                .as_deref(),
        )
    })
}

#[inline]
pub(super) fn parse_piggyback_chunk(raw: Option<&str>, default: usize) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(16, 1024))
        .unwrap_or(default)
}

pub(super) fn qwen4_piggyback_chunks() -> (usize, usize) {
    static PIGGYBACK_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let interactive = *PIGGYBACK_CHUNK.get_or_init(|| {
        parse_piggyback_chunk(
            std::env::var("BARBATOS_QWEN4_PIGGYBACK_CHUNK")
                .ok()
                .as_deref(),
            512,
        )
    });
    static BG_PIGGYBACK_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let bg = *BG_PIGGYBACK_CHUNK.get_or_init(|| {
        parse_piggyback_chunk(
            std::env::var("BARBATOS_QWEN4_BG_PIGGYBACK_CHUNK")
                .ok()
                .as_deref(),
            256,
        )
    });
    (interactive, bg)
}

/// Compute a tile-aligned piggyback prefill chunk size so `take + eff_dec` fits inside the
/// target GEMM M-tile bucket (`128`, `256`, or `512`) and avoids a +50% CTA tail wave.
///
/// When `remaining` already fits within a single chunk (`<= target_chunk.min(max_piggy_rows)`),
/// returns `remaining` directly so we never split into a tiny extra pass.
#[inline]
pub(super) fn aligned_piggyback_take(
    remaining: usize,
    target_chunk: usize,
    max_piggy_rows: usize,
    dec_now: usize,
) -> usize {
    if remaining == 0 {
        return 0;
    }
    let cap = target_chunk.min(max_piggy_rows).max(1);
    if remaining <= cap {
        return remaining;
    }
    let eff_dec = dec_now.min(crate::qwen4::QWEN4_MAX_BATCH_DECODE);
    let min_chunk = 64.min(cap);
    let aligned = target_chunk
        .saturating_sub(eff_dec)
        .min(max_piggy_rows)
        .max(min_chunk);
    remaining.min(aligned)
}

/// Clip a piggybackable chunk that would cross `df2_start` back to `df2_start - off` so
/// pre-tail tokens stay on the shared piggyback path instead of pushing up to ~1,023 tokens
/// onto exclusive `exec.lock()`.
#[inline]
pub(super) fn clip_take_before_df2_tail(
    off: usize,
    take: usize,
    df2_start: usize,
    can_piggyback: bool,
    want_df2_tail: bool,
) -> usize {
    if can_piggyback && want_df2_tail && off < df2_start && off.saturating_add(take) > df2_start {
        df2_start - off
    } else {
        take
    }
}

/// Returns `true` only when an in-progress `<tool_call>` block could trigger in-loop TIR
/// interception (or flush a pending TIR batch) when `</tool_call>` closes.
/// Pure outer tools (`write_file`, `edit_file`, `web_fetch`, `mcp_plugin`, `loop_track`, etc.)
/// never trigger TIR interception and therefore keep full batched DFlash2 speculation active
/// instead of dropping `max_d` to 0 and poisoning sibling concurrent lanes.
pub(crate) fn tool_call_may_intercept_tir(
    tool_call_buf: &str,
    any_tir_enabled: bool,
    emitted_outer_tool_calls: bool,
    has_pending_tir_batch: bool,
) -> bool {
    if !any_tir_enabled || emitted_outer_tool_calls {
        return false;
    }
    if has_pending_tir_batch {
        return true;
    }
    let Some(fn_start) = tool_call_buf.find("<function=") else {
        return true;
    };
    let after = &tool_call_buf[fn_start + "<function=".len()..];
    let Some(fn_end) = after.find('>') else {
        return true;
    };
    let name = after[..fn_end].trim();
    if name.is_empty() {
        return true;
    }
    barbatos_tir::TIER0_TOOL_NAMES.contains(&name)
        || barbatos_tir::TIER1_KERNEL_NAMES.contains(&name)
        || barbatos_tir::INTERCEPT_CANDIDATE_TOOLS.contains(&name)
}

#[cfg(test)]
mod async_overlap_tests {
    use super::*;

    #[test]
    fn delta_batch_buf_coalesces_adjacent_same_mode_and_preserves_order() {
        let mut buf = DeltaBatchBuf::with_capacity(64);
        buf.push("Hel", true);
        buf.push("lo", true);
        buf.push(" ", true);
        buf.push("world", false);
        buf.push("!", false);
        buf.push("", false);
        buf.push("again", true);

        let mut seen: Vec<(String, bool)> = Vec::new();
        buf.flush(&mut |s, r| seen.push((s.to_string(), r)));
        assert_eq!(
            seen,
            vec![
                ("Hello ".to_string(), true),
                ("world!".to_string(), false),
                ("again".to_string(), true),
            ]
        );
        // Second flush is a no-op and buffers are reused cleanly.
        seen.clear();
        buf.flush(&mut |s, r| seen.push((s.to_string(), r)));
        assert!(seen.is_empty());
    }

    #[test]
    fn no_lt_fast_path_condition_is_exact_for_all_tag_prefixes() {
        let needles = ["</think>", "<think>", "<tool_call>", "<tool_batch>"];
        for needle in needles {
            for k in 1..=needle.len() {
                assert!(
                    needle[..k].as_bytes().contains(&b'<'),
                    "every non-empty prefix of {needle} must contain '<'"
                );
            }
        }
    }
}
