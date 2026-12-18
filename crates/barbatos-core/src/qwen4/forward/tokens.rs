//! High-level token-stream and vision-spliced forward entrypoints (`forward_tokens_*`).

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi};

use crate::qwen4_dflash2::QDF2_RING_CAP;

use super::super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::super::slot::{Qwen4SlotStateGpu, Qwen4SlotTarget, TopKLogitSummary};
use super::super::spec_trait::SpecMethod;
use super::super::vision_splice::{
    validate_vision_splice, Qwen4VisionEmbeddings, VisionChunkCursor,
};
use super::super::Qwen4Executor;
use super::ForwardChunkOpts;

impl Qwen4Executor {
    /// Execute one chunk with optional vision-tower embeddings spliced
    /// into the prefill at `<|image_pad|>` positions (Phase 4; see the
    /// `vision_splice` module docs for the exact-match contract).
    /// DFlash2 tap capture is disabled for vision chunks: the drafter's
    /// taps are a text-path mechanism and vision prefill does not feed
    /// them.
    pub fn forward_chunk_with_vision(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<()> {
        self.validate_tokens(tokens, true)?;
        if !tokens.is_empty() && self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        self.forward_chunk_inner(
            Qwen4SlotTarget::Single(slot),
            tokens,
            ForwardChunkOpts {
                compute_last_logits,
                vision,
                ..Default::default()
            },
        )
    }

    /// `forward_tokens_logits` with optional vision embeddings. The
    /// whole stream is validated up front (vision row count must match
    /// the image_pad count exactly), then chunked like the text path,
    /// with each chunk handed exactly its own vision rows in order.
    pub fn forward_tokens_logits_with_vision(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<Vec<f32>> {
        self.validate_tokens(tokens, false)?;
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        validate_vision_splice(tokens, image_token_id, self.weights.geometry.n_embd, vision)?;
        let mut vision_off = 0usize;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let chunk = &tokens[off..off + take];
            let chunk_vision = match (vision, image_token_id) {
                (Some(v), Some(id)) => {
                    let n_here = chunk.iter().filter(|&&t| t == id).count();
                    if n_here == 0 {
                        None
                    } else {
                        let h = v.hidden();
                        let sub = Qwen4VisionEmbeddings::new(
                            v.as_slice()[vision_off * h..(vision_off + n_here) * h].to_vec(),
                            h,
                        )?;
                        vision_off += n_here;
                        Some(sub)
                    }
                }
                _ => None,
            };
            let is_last = off + take == tokens.len();
            self.forward_chunk_with_vision(slot, chunk, is_last, chunk_vision.as_ref())?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4) };
        self.scratch
            .logits
            .copy_to_host_async(bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(host)
    }

    pub fn forward_tokens_logits(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        self.validate_tokens(tokens, false)?;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4) };
        self.scratch
            .logits
            .copy_to_host_async(bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(host)
    }

    /// Forward token sequence and extract GPU Top-K ($K \le 64$) + Shannon entropy + top-2 margin
    /// in `<2 µs` (zero full-vocab D2H transfer!), plus optional final hidden state `[2048]`.
    pub fn forward_tokens_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        self.validate_tokens(tokens, false)?;
        let k = k.clamp(1, 64);
        let rt_cfg = super::super::runtime_config::global();
        let disable_graph = rt_cfg.forward_graph_disabled;
        if tokens.len() == 1
            && !capture_hidden
            && self.spec_method != SpecMethod::Dflash2
            && !disable_graph
        {
            return self.forward_one_token_topk_graph(slot, tokens[0], k);
        }
        let chunk_cap = rt_cfg.forward_prefill_chunk_cap().min(self.max_exec_rows);
        let mut off = 0usize;
        let mut last_rows = 1usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_cap);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            last_rows = take;
            off += take;
        }
        let st = self.stream.raw();
        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                k as i32,
                st,
            )
        })?;
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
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
        }
        let hidden_state = if capture_hidden {
            let h_dim = self.weights.geometry.n_embd;
            let mut h = vec![0.0f32; h_dim];
            unsafe {
                let src = (self.scratch.branch_in.as_ptr() as *const f32)
                    .add((last_rows - 1) * h_dim)
                    as *const std::ffi::c_void;
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    h.as_mut_ptr() as *mut std::ffi::c_void,
                    src,
                    h_dim * 4,
                    st,
                ))?;
            }
            Some(h)
        } else {
            None
        };
        let eff_passes = self.effective_passes();
        let mean_drift =
            if eff_passes > 1 && self.loop_cfg.adaptive_blend && self.loop_cfg.alpha < 1.0 {
                let mut drift4 = [0.0f32; 4];
                let off = (last_rows - 1) * 4;
                unsafe {
                    let src = (self.scratch.loop_drift.as_ptr() as *const f32).add(off)
                        as *const std::ffi::c_void;
                    check(ffi::barbatos_cuda_memcpy_d2h_async(
                        drift4.as_mut_ptr() as *mut std::ffi::c_void,
                        src,
                        16,
                        st,
                    ))?;
                }
                self.stream.sync()?;
                (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
            } else {
                self.stream.sync()?;
                0.0
            };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state,
        })
    }

    /// Forward `tokens` on a single slot and sample the next token on GPU using exact
    /// `temperature + min_p + top_k + top_p` (`barbatos_sample_topkp_f32`).
    pub fn forward_tokens_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
    ) -> Result<u32> {
        self.forward_tokens_sampled_with_overlay(slot, tokens, sampling, None)
    }

    /// Forward `tokens` on a single slot with an immutable per-call RSI overlay handle and sample next token on GPU.
    pub fn forward_tokens_sampled_with_overlay(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<u32> {
        let (tok, _) = self
            .forward_tokens_sampled_with_overlay_and_topk(slot, tokens, sampling, overlay, None)?;
        Ok(tok)
    }

    /// Forward `tokens` on a single slot, sample the next token on GPU, and optionally extract
    /// exact full-vocab GPU Top-K (`K <= 64`) softmax probabilities + Shannon entropy + top-2 margin
    /// from the same hot `scratch.logits` buffer (`<2 us` extra GPU work).
    pub fn forward_tokens_sampled_with_overlay_and_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
        top_k_logprobs: Option<usize>,
    ) -> Result<(u32, Option<TopKLogitSummary>)> {
        self.validate_tokens(tokens, false)?;
        let clamped_k = top_k_logprobs.map(|k| k.clamp(1, 64));
        if tokens.len() == 1 && clamped_k.is_none() {
            let tok = self.forward_one_token_sampled_graph(slot, tokens[0], sampling, overlay)?;
            return Ok((tok, None));
        }
        if sampling.temperature <= 0.0
            && !sampling.has_logit_modifiers()
            && tokens.len() == 1
            && self.spec_method != SpecMethod::Dflash2
            && overlay.is_none()
            && self.active_overlay.is_none()
        {
            let k = clamped_k.unwrap_or(1);
            let summary = self.forward_tokens_topk(slot, tokens, k, false)?;
            let tok = summary
                .token_ids
                .first()
                .copied()
                .unwrap_or(slot.eos_token_id);
            return Ok((tok, clamped_k.map(|_| summary)));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps_and_overlay(
                slot,
                &tokens[off..off + take],
                is_last,
                capture_taps,
                overlay,
            )?;
            off += take;
        }
        let p = Self::make_sample_param_gpu(sampling, slot.pos as u64, false);
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    &p as *const SampleTopKpParamsGpu as *const u8,
                    std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;
        self.apply_penalties_and_sample_single_logits(
            self.weights.geometry.n_vocab as i32,
            self.stream.raw(),
        )?;
        let mut out_id = [0i32; 1];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_id.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let summary_opt = if let Some(k) = clamped_k {
            check(unsafe {
                ffi::barbatos_topk_logits_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                    self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                    self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                    self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                    1,
                    self.weights.geometry.n_vocab as i32,
                    k as i32,
                    self.stream.raw(),
                )
            })?;
            let mut ids_i32 = vec![0i32; k];
            let mut probs = vec![0.0f32; k];
            let mut ent = [0.0f32; 1];
            let mut mar = [0.0f32; 1];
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
            }
            self.stream.sync()?;
            Some(TopKLogitSummary {
                token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
                probs,
                entropy: ent[0],
                margin: mar[0],
                loop_drift: 0.0,
                hidden_state: None,
            })
        } else {
            self.stream.sync()?;
            None
        };
        Ok((out_id[0].max(0) as u32, summary_opt))
    }

    /// Run the GPU top-k kernel over the CURRENT `scratch.logits` last
    /// row and copy the summary to host. Tail helper for the vision
    /// sampled entry below; the text paths keep their own inlined
    /// versions. `hidden_state` / `loop_drift` are not produced here.
    fn topk_summary_from_logits(&mut self, k: usize) -> Result<TopKLogitSummary> {
        let k = k.clamp(1, 64);
        let st = self.stream.raw();
        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                k as i32,
                st,
            )
        })?;
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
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
        }
        self.stream.sync()?;
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: 0.0,
            hidden_state: None,
        })
    }

    /// Vision counterpart of `forward_tokens_sampled_with_overlay_and_topk`
    /// (Phase 6): chunks `tokens` through `forward_chunk_with_vision`
    /// (per-chunk vision sub-bundles via `VisionChunkCursor`), then
    /// produces the first generated token from the final logits — GPU
    /// top-k when greedy (temperature <= 0 and no logit modifiers), the
    /// exact penalty + top-k/p sampler otherwise. RSI overlays and
    /// DFlash2 tap capture are not combined with vision prefill in
    /// Phase 6 (taps are a text-path mechanism; see
    /// `forward_chunk_with_vision`).
    pub fn forward_tokens_sampled_with_vision_and_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
        vision: Option<&Qwen4VisionEmbeddings>,
        top_k_logprobs: Option<usize>,
    ) -> Result<(u32, Option<TopKLogitSummary>)> {
        self.validate_tokens(tokens, false)?;
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        validate_vision_splice(tokens, image_token_id, self.weights.geometry.n_embd, vision)?;
        let clamped_k = top_k_logprobs.map(|k| k.clamp(1, 64));
        let mut cursor = vision.map(|v| VisionChunkCursor::new(v, image_token_id));
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.max_exec_rows);
            let is_last = off + take == tokens.len();
            let chunk = &tokens[off..off + take];
            let sub = match cursor.as_mut() {
                Some(c) => c.take_for(chunk)?,
                None => None,
            };
            self.forward_chunk_with_vision(slot, chunk, is_last, sub.as_ref())?;
            off += take;
        }
        if let Some(c) = cursor {
            c.finish()?;
        }

        if sampling.temperature <= 0.0 && !sampling.has_logit_modifiers() {
            let k = clamped_k.unwrap_or(8);
            let summary = self.topk_summary_from_logits(k)?;
            let tok = summary
                .token_ids
                .first()
                .copied()
                .unwrap_or(slot.eos_token_id);
            return Ok((tok, clamped_k.map(|_| summary)));
        }

        let p = Self::make_sample_param_gpu(sampling, slot.pos as u64, false);
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    &p as *const SampleTopKpParamsGpu as *const u8,
                    std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;
        self.apply_penalties_and_sample_single_logits(
            self.weights.geometry.n_vocab as i32,
            self.stream.raw(),
        )?;
        let mut out_id = [0i32; 1];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_id.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let summary_opt = if let Some(k) = clamped_k {
            Some(self.topk_summary_from_logits(k)?)
        } else {
            self.stream.sync()?;
            None
        };
        Ok((out_id[0].max(0) as u32, summary_opt))
    }
}
