//! Streaming Qwen4 decode loop with `<think>` / `<tool_call>` / `<tool_batch>` parsing,
//! in-loop TIR dispatch, loop-guard rescues, grammar masking, and batched/single-lane speculation.

use anyhow::Result;

use super::super::loop_guard::{
    decode_utf8_incremental, Qwen4GuardAction, Qwen4LoopGuard, Qwen4StopAction,
};
use super::super::runtime::Qwen4PeerRuntime;
use super::super::scheduler::{qwen4_async_overlap_enabled, Qwen4BatchReply};
use super::super::tir_runner::parse_qwen4_tool_call;
use super::super::{Qwen4SamplingParams, TopKLogitSummary};
use super::helpers::{
    flush_pending_tool_calls, tool_call_may_intercept_tir, DecodePauseGuard, DecodeTurnGuard,
    DeltaBatchBuf, QWEN4_MAX_TOOL_CALL_BUF_BYTES,
};
use super::logprobs::{build_qwen4_token_logprob, Qwen4TokenLogprob};
use super::prepare::PreparedTurn;
use super::{effective_think_ceiling, hop_budget, require_room};

/// Emit visible content while holding back any suffix that could be a prefix of a stop sequence.
/// Returns `true` if a stop sequence matched (emitting ONLY the text strictly before the match
/// and discarding the stop sequence plus any same-token suffix).
pub(crate) fn push_content_with_stop_filter(
    piece: &str,
    stop_pending: &mut String,
    stop_sequences: &[String],
    delta_buf: &mut DeltaBatchBuf,
) -> bool {
    if piece.is_empty() {
        return false;
    }
    if stop_sequences.is_empty() {
        delta_buf.push(piece, false);
        return false;
    }
    stop_pending.push_str(piece);
    // Find earliest occurrence of any non-empty stop sequence.
    let earliest_match = stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| stop_pending.find(s.as_str()))
        .min();
    if let Some(idx) = earliest_match {
        if idx > 0 {
            delta_buf.push(&stop_pending[..idx], false);
        }
        stop_pending.clear();
        return true;
    }
    // Hold back the longest suffix that is a strict prefix of any stop sequence.
    let mut hold = 0usize;
    for s in stop_sequences {
        if s.len() <= 1 {
            continue;
        }
        let max_p = (s.len() - 1).min(stop_pending.len());
        for k in (1..=max_p).rev() {
            if stop_pending.is_char_boundary(stop_pending.len() - k)
                && stop_pending.ends_with(&s[..k])
            {
                hold = hold.max(k);
                break;
            }
        }
    }
    let emit_len = stop_pending.len() - hold;
    if emit_len > 0 {
        delta_buf.push(&stop_pending[..emit_len], false);
        stop_pending.drain(..emit_len);
    }
    false
}

fn apply_cpu_sampling_penalties(
    logits: &mut [f32],
    counts: &std::collections::HashMap<u32, u16>,
    sampling: Qwen4SamplingParams,
) {
    let has_rep = (sampling.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = sampling.presence_penalty.abs() > 1e-6;
    let has_freq = sampling.frequency_penalty.abs() > 1e-6;
    if has_rep || has_pres || has_freq {
        for (&tok_id, &cnt) in counts {
            if cnt == 0 {
                continue;
            }
            if let Some(l) = logits.get_mut(tok_id as usize) {
                if has_rep {
                    if *l > 0.0 {
                        *l /= sampling.repetition_penalty;
                    } else {
                        *l *= sampling.repetition_penalty;
                    }
                }
                if has_pres {
                    *l -= sampling.presence_penalty;
                }
                if has_freq {
                    *l -= sampling.frequency_penalty * (cnt as f32);
                }
            }
        }
    }
    for &tok_id in
        &sampling.banned_tokens[..(sampling.banned_len as usize).min(sampling.banned_tokens.len())]
    {
        if let Some(l) = logits.get_mut(tok_id as usize) {
            *l = f32::NEG_INFINITY;
        }
    }
}

impl Qwen4PeerRuntime {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn run_decode_loop<F, G, L, C>(
        &self,
        prepared: &mut PreparedTurn<'_>,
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
            .and_then(super::super::JsonGrammarState::from_spec);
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
        let stop_sequences = &prepared.stop_sequences;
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
        let default_think_cap = super::super::runtime_config::global().default_think_cap;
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
        let spec_allowed = super::super::runtime_config::spec_allowed_from_env();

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
                            if ps.in_think {
                                delta_buf.push(piece, true);
                            } else if push_content_with_stop_filter(
                                piece,
                                &mut ps.stop_tail,
                                stop_sequences,
                                delta_buf,
                            ) {
                                ps.hit_stop_seq = true;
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
                                if ps.in_think {
                                    delta_buf.push(piece, true);
                                } else if push_content_with_stop_filter(
                                    piece,
                                    &mut ps.stop_tail,
                                    stop_sequences,
                                    delta_buf,
                                ) {
                                    ps.hit_stop_seq = true;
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
                let mut logits = {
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
                if track_penalties {
                    apply_cpu_sampling_penalties(&mut logits, &slot.gen_penalty_counts, sampling);
                }
                let gram_seed = sampling
                    .seed
                    .unwrap_or(0)
                    .wrapping_add((slot.pos as u64) ^ ((ps.step_toks as u64) << 16));
                next = gram.sample_valid_token(&logits, vocab, sampling, gram_seed);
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
                            let need_mid_rb = keep_len < res.n_committed;
                            let rolled_back = if allow_mid_tir_rollback && need_mid_rb {
                                self.try_apply_mid_spec_rollback_now(
                                    slot,
                                    res.pos0,
                                    res.prev_ple_ctx,
                                    &res.verified_block[..keep_len],
                                    passes_override,
                                )?
                            } else {
                                false
                            };
                            let (marker, tool_out, call_cnt, _rb_consumed) = self
                                .execute_qwen4_tir_step(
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
                            // If mid-block rollback was unavailable (e.g. tree/batched spec),
                            // `slot` already committed `boundary_tok`; skip duplicating delta_ids[0].
                            let feed_ids: &[u32] = if need_mid_rb
                                && !rolled_back
                                && delta_ids.len() > 1
                            {
                                tracing::warn!(
                                    keep_len,
                                    n_committed = res.n_committed,
                                    "mid-spec TIR rollback unavailable on stop boundary; skipping duplicate boundary token"
                                );
                                &delta_ids[1..]
                            } else {
                                &delta_ids
                            };
                            if is_cancelled() {
                                break 'gen_loop;
                            }
                            require_room(slot.pos, feed_ids.len(), slot.max_ctx)?;
                            ps.history_ids.extend_from_slice(feed_ids);
                            next = self.prefill_tir_delta_and_sample(
                                slot,
                                feed_ids,
                                passes_override,
                                sampling,
                                None,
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
                                    && !self.try_apply_mid_spec_rollback_now(
                                        slot,
                                        res.pos0,
                                        res.prev_ple_ctx,
                                        &res.verified_block[..keep_len],
                                        passes_override,
                                    )?
                                {
                                    // This block (tree/batched spec) cannot be
                                    // rolled back; the rescue is optional, so
                                    // take the plain stop instead of aborting
                                    // the generation on a rejected rollback.
                                    break 'gen_loop;
                                }
                                if is_cancelled() {
                                    break 'gen_loop;
                                }
                                let charge = rescue_ids.len();
                                if rescue_ids.len() >= slot.max_ctx.saturating_sub(slot.pos)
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
                                    && !self.try_apply_mid_spec_rollback_now(
                                        slot,
                                        res.pos0,
                                        res.prev_ple_ctx,
                                        &res.verified_block[..keep_len],
                                        passes_override,
                                    )?
                                {
                                    // See the premature-EOS rescue above:
                                    // no rollback is possible for this block,
                                    // so take the plain stop.
                                    break 'gen_loop;
                                }
                                if is_cancelled() {
                                    break 'gen_loop;
                                }
                                let charge = rescue_ids.len();
                                if rescue_ids.len() >= slot.max_ctx.saturating_sub(slot.pos)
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
                        let need_mid_rb = keep_len < res.n_committed;
                        let rolled_back = if allow_mid_tir_rollback && need_mid_rb {
                            self.try_apply_mid_spec_rollback_now(
                                slot,
                                res.pos0,
                                res.prev_ple_ctx,
                                &res.verified_block[..keep_len],
                                passes_override,
                            )?
                        } else {
                            false
                        };
                        let (marker, tool_out, call_cnt, _rb_consumed) = self
                            .execute_qwen4_tir_step(
                                tir_batch,
                                slot,
                                parent_slot_idx,
                                tok,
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
                            tok,
                            false,
                            &tool_out,
                            post_tir_think_disabled,
                        );
                        let feed_ids: &[u32] = if need_mid_rb && !rolled_back && delta_ids.len() > 1
                        {
                            tracing::warn!(
                                keep_len,
                                n_committed = res.n_committed,
                                "mid-spec TIR rollback unavailable on XML/bare boundary; skipping duplicate boundary token"
                            );
                            &delta_ids[1..]
                        } else {
                            &delta_ids
                        };
                        if is_cancelled() {
                            break 'gen_loop;
                        }
                        require_room(slot.pos, feed_ids.len(), slot.max_ctx)?;
                        ps.history_ids.extend_from_slice(&delta_ids[1..]);
                        next = self.prefill_tir_delta_and_sample(
                            slot,
                            feed_ids,
                            passes_override,
                            sampling,
                            None,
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
                            let _pause = DecodePauseGuard::pause(self);
                            let keep_len = ti + 1;
                            if keep_len < res.n_committed
                                && !self.try_apply_mid_spec_rollback_now(
                                    slot,
                                    res.pos0,
                                    res.prev_ple_ctx,
                                    &res.verified_block[..keep_len],
                                    passes_override,
                                )?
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
                            let close_ids = build_think_close_ids(tok);
                            if is_cancelled() {
                                break 'gen_loop;
                            }
                            let charge = close_ids.len() - 1;
                            if close_ids.len() >= slot.max_ctx.saturating_sub(slot.pos)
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
                if ps.in_think || stop_sequences.is_empty() {
                    on_delta(&ps.tag_buf, ps.in_think);
                } else {
                    let mut tail_buf = DeltaBatchBuf::with_capacity(64);
                    if !push_content_with_stop_filter(
                        &ps.tag_buf,
                        &mut ps.stop_tail,
                        stop_sequences,
                        &mut tail_buf,
                    ) && !ps.stop_tail.is_empty()
                    {
                        tail_buf.push(&ps.stop_tail, false);
                        ps.stop_tail.clear();
                    }
                    tail_buf.flush(&mut on_delta);
                }
            } else if !ps.hit_stop_seq && !ps.stop_tail.is_empty() {
                on_delta(&ps.stop_tail, false);
                ps.stop_tail.clear();
            }
        }
        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
        let final_tps = ps.out_ids.len() as f64 / elapsed;
        {
            use std::sync::atomic::Ordering::Relaxed;
            self.total_completed_turns.fetch_add(1, Relaxed);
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
}
