//! Yielding/piggybacked prefill and KV prefix checkpointing for Qwen4 turns.

use std::sync::Arc;

use anyhow::Result;

use super::super::runtime::Qwen4PeerRuntime;
use super::super::vision_splice::{Qwen4VisionEmbeddings, VisionChunkCursor};
use super::super::{Qwen4SamplingParams, Qwen4SlotStateGpu, TopKLogitSummary};
use super::helpers::{
    aligned_piggyback_take, clip_take_before_df2_tail, qwen4_df2_prefill_tail,
    qwen4_piggyback_chunks, qwen4_piggyback_disabled, TurnGuard,
};
use super::require_room;

pub(super) enum PrefillOutcome {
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_turn<C: Fn() -> bool>(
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
        prefill_grammar: Option<&super::super::JsonGrammarState>,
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
        let mut vision_cursor = vision.map(|v| VisionChunkCursor::new(v, self.image_token_id));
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
}
