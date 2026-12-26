//! Qwen4 chat generation entrypoints, turn slot preparation, yielding prefill, decode loop, and `eval_topk_sync`.

mod decode;
mod helpers;
mod logprobs;
mod peer;
mod prefill;
mod prepare;
#[cfg(test)]
mod tests;

use anyhow::Result;
use barbatos_loader::ChatMessage;

use super::runtime::Qwen4PeerRuntime;
use super::tir_runner::Qwen4TirOptions;
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu};

use helpers::TurnGuard;
use prefill::PrefillOutcome;

pub use logprobs::{Qwen4TokenLogprob, Qwen4TopLogprob};

pub(super) use helpers::{
    aligned_piggyback_take, clip_take_before_df2_tail, qwen4_df2_prefill_tail,
    qwen4_piggyback_chunks, qwen4_piggyback_disabled,
};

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

pub(super) fn require_room(pos: usize, requested: usize, max_ctx: usize) -> Result<()> {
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
pub(super) fn hop_budget(
    explicit: Option<usize>,
    ceiling: Option<usize>,
    default: usize,
) -> Option<usize> {
    match explicit {
        Some(usize::MAX) => ceiling,
        Some(n) => Some(n),
        None => (ceiling.is_some() && default > 0).then(|| default.max(128)),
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

impl Qwen4PeerRuntime {
    /// Whether a mid-block rollback to the verify step would currently be
    /// accepted by the executor for `slot` with `keep_len` kept tokens.
    /// Tree-spec and batched-spec blocks commit through their own graph
    /// paths and record no single-lane verify step, so a rollback against
    /// one of their blocks is always rejected by
    /// `rollback_to_verify_step` — callers must check this first and take
    /// their no-rollback path instead of aborting the whole generation.
    pub(super) fn mid_spec_rollback_available(
        &self,
        slot: &Qwen4SlotStateGpu,
        keep_len: usize,
    ) -> bool {
        self.exec.lock().rollback_available(slot, keep_len)
    }

    /// Atomically verify and execute mid-spec verify rollback under ONE `exec.lock()` acquisition.
    /// Eliminates the TOCTOU window where another lane could overwrite `last_spec_slot_uid`
    /// between checking availability and running a TIR tool / continuation prefill.
    pub(super) fn try_apply_mid_spec_rollback_now(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
        passes_override: Option<usize>,
    ) -> Result<bool> {
        let mut exec = self.exec.lock();
        if !exec.rollback_available(slot, keep_block.len()) {
            return Ok(false);
        }
        let orig_passes = exec.loop_cfg.passes;
        if let Some(p) = passes_override {
            exec.loop_cfg.passes = p.clamp(1, self.max_passes);
        }
        let res = exec.rollback_to_verify_step(slot, pos0, prev_ple_ctx, keep_block);
        exec.loop_cfg.passes = orig_passes;
        res?;
        Ok(true)
    }

    /// Reclaim VMM pages and refresh `slot_pos_hints` on any turn exit (`Ok`, `Cancelled`, or `Err`)
    /// for stateless vision turns or cancelled cold prefills that never populated `prefix_tokens`.
    pub(super) fn cleanup_turn_slot_on_exit(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        slot_idx: usize,
        stateless_vision: bool,
        cancelled_or_errored: bool,
    ) {
        let orphaned_cold_prefill =
            cancelled_or_errored && slot.vmm_paged && slot.pos > 0 && slot.prefix_tokens.is_empty();
        if stateless_vision || orphaned_cold_prefill {
            slot.stateless_vision = stateless_vision;
            if let Some(exec) = self.exec.try_lock() {
                let _ = slot.reset_for_reclaim(&exec.stream);
            } else {
                slot.last_used_unix = 0;
            }
        } else {
            slot.stateless_vision = false;
            slot.last_used_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(slot.last_used_unix);
        }
        if let Some(hint) = self.slot_pos_hints.get(slot_idx) {
            hint.store(slot.pos, std::sync::atomic::Ordering::Relaxed);
        }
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
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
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

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn generate_chat_with_tools_inner<F, G, L, C>(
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
        let stateless_vision = prepared.vision.is_some()
            && prepared.slot.session_id.is_none()
            && prepared.slot.vmm_paged;
        prepared.slot.stateless_vision = stateless_vision;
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
        let prefill_res = self.prefill_turn(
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
        );
        let (next_tok, first_topk, active_passes, cached_prompt_tokens, loop_mode) =
            match prefill_res {
                Err(e) => {
                    self.cleanup_turn_slot_on_exit(
                        &mut prepared.slot,
                        prepared.parent_slot_idx,
                        stateless_vision,
                        true,
                    );
                    return Err(e);
                }
                Ok(PrefillOutcome::Cancelled {
                    active_passes,
                    cached_prompt_tokens,
                    loop_mode,
                }) => {
                    self.cleanup_turn_slot_on_exit(
                        &mut prepared.slot,
                        prepared.parent_slot_idx,
                        stateless_vision,
                        true,
                    );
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
                Ok(PrefillOutcome::Ready {
                    next_tok,
                    first_topk,
                    active_passes,
                    cached_prompt_tokens,
                    loop_mode,
                }) => (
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

        let decode_res = self.run_decode_loop(
            &mut prepared,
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
        );
        self.cleanup_turn_slot_on_exit(
            &mut prepared.slot,
            prepared.parent_slot_idx,
            stateless_vision,
            decode_res.is_err() || is_cancelled(),
        );
        decode_res
    }
}
