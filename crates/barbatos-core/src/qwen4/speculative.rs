//! Speculative decoding verification, commit/rollback, prompt-lookup fallback, and batched DFlash2 verify.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::{QDF2_BLOCK, QDF2_MAX_DRAFTS};

use super::graphs::QWEN4_MAX_BATCH_GRAPH_CACHE;
use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::scratch::compute_ple_row_ids;
use super::slot::{Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::{Qwen4Executor, QWEN4_BATCH_SPEC_MAX_B, QWEN4_BATCH_SPEC_MAX_K, QWEN4_QSA_MAX_IDX_BLOCKS};

/// Result of one speculative block-8 draft+verify step on Qwen4Executor.
#[derive(Debug, Clone)]
pub struct Qwen4SpecStepResult {
    /// Newly generated verified tokens (`1 <= tokens.len() <= 1 + n_drafts`).
    /// `tokens[..tokens.len()-1]` are already committed in `slot`, while `tokens.last()`
    /// is the next anchor token (not yet fed into `slot`).
    pub tokens: Vec<u32>,
    /// Start position of the verified block (`pos0`, where `anchor` was placed).
    pub pos0: usize,
    /// `ple_prev_tokens` right before the block was forwarded (for exact mid-block TIR rollback).
    pub prev_ple_ctx: [u32; 2],
    /// Exact input block `[anchor, draft_0, ..., draft_{k-1}]` that was verified.
    pub verified_block: Vec<u32>,
    /// Number of input tokens committed into `slot` (`== tokens.len()`).
    pub n_committed: usize,
}

impl Qwen4Executor {
    fn commit_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
        rollback_conv_ple: bool,
        from_base: bool,
    ) -> Result<()> {
        let keep_len = keep_block.len();
        if keep_len == 0 || keep_len > QDF2_BLOCK {
            bail!("invalid commit/rollback keep_len={keep_len} (must be in 1..={QDF2_BLOCK})");
        }
        if from_base {
            if self.last_spec_was_batch {
                bail!("rollback_to_verify_step rejected: last speculative step was BatchSpec");
            }
            if self.last_spec_slot_uid != Some(slot.slot_uid) {
                bail!(
                    "rollback_to_verify_step rejected: slot_uid={} != last_spec_slot_uid={:?}",
                    slot.slot_uid,
                    self.last_spec_slot_uid
                );
            }
            if keep_len >= self.last_spec_verify_rows {
                bail!(
                    "rollback_to_verify_step invalid keep_len={keep_len} >= last_spec_verify_rows={}",
                    self.last_spec_verify_rows
                );
            }
        }
        if rollback_conv_ple && keep_len >= QDF2_BLOCK {
            bail!(
                "commit_verify_step rollback_conv_ple requires keep_len={keep_len} < QDF2_BLOCK ({QDF2_BLOCK})"
            );
        }
        let eff_passes = self.effective_passes();
        let Some(ref mut snap) = self.spec_snap else {
            bail!("commit_verify_step called without allocated spec_snap");
        };
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let (_, n_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &g.full_pattern,
        );
        let n_lin_active = n_lin.min(snap.n_lin_alloc);
        let save_base_ptr = snap.gdn_ssm_base.as_mut_ptr() as *mut f32;
        // 1. Single GPU launch replays 0..keep_len across ALL 54 linear visits in parallel!
        check(unsafe {
            ffi::barbatos_qwen4_gdn_commit_all_f32(
                slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                save_base_ptr,
                snap.gdn_log_all.as_ptr() as *const f32,
                n_lin_active as i32,
                QDF2_BLOCK as i32,
                keep_len as i32,
                from_base as i32,
                g.ssm_key_heads as i32,
                g.ssm_val_heads as i32,
                st,
            )
        })?;
        // 2. Roll back GDN conv1d (1 GPU launch replacing 54 D2D memcpys!) & PLE conv1d when keep_len < rows
        if rollback_conv_ple {
            let snap_idx = keep_len - 1;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_commit_all_f32(
                    slot.gdn_conv_ptrs.as_ptr() as *const u64,
                    snap.gdn_conv_snaps_all.as_ptr() as *const f32,
                    n_lin_active as i32,
                    QDF2_MAX_DRAFTS as i32,
                    snap_idx as i32,
                    snap.conv_step_elems as i32,
                    st,
                )
            })?;
            let ple_step_bytes = g.hc_count * g.n_embd * 9 * 4;
            let ple_src = unsafe {
                (snap.ple_conv_snaps.as_ptr() as *const u8).add(snap_idx * ple_step_bytes)
                    as *const std::ffi::c_void
            };
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    slot.ple_conv_hist.as_mut_ptr(),
                    ple_src,
                    ple_step_bytes,
                    st,
                )
            })?;
            slot.pos = pos0 + keep_len;
            slot.ple_prev_tokens = if keep_len >= 2 {
                [keep_block[keep_len - 2], keep_block[keep_len - 1]]
            } else {
                [prev_ple_ctx[1], keep_block[0]]
            };
            match self.spec_method {
                SpecMethod::Dflash2 => {
                    if let Some(ref mut df2) = self.dflash2 {
                        df2.on_rollback(&mut slot.spec, pos0 + keep_len);
                    } else if let Some(ref mut df2_slot) = slot.spec.dflash2 {
                        df2_slot.truncate_hi(pos0 + keep_len);
                    }
                }
                SpecMethod::Mtp => {
                    if let Some(ref mut mtp) = self.mtp {
                        mtp.on_rollback(&mut slot.spec, pos0 + keep_len);
                    }
                    if from_base {
                        if let Some(ref mut mtp_slot) = slot.spec.mtp {
                            mtp_slot.has_hidden = false;
                        }
                        slot.spec.mtp_hidden_pos = None;
                    }
                }
                SpecMethod::None => {}
            }
        }
        Ok(())
    }

    /// Roll back `slot` recurrent states (GDN SSM from `gdn_ssm_base`, GDN conv1d, PLE conv1d, `ple_prev_tokens`, `pos`,
    /// and DFlash2 KV ring `hi`) to the exact post-step state after `keep_block` (`1 <= keep_block.len() < rows`)
    /// from the immediately preceding speculative verification pass (e.g. mid-block TIR tool call)!
    pub fn rollback_to_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
    ) -> Result<()> {
        self.commit_verify_step(slot, pos0, prev_ple_ctx, keep_block, true, true)
    }

    /// Execute ONE exact greedy DFlash2 Block-8 speculative step (draft up to `max_drafts <= 7`
    /// tokens in ~0.5 ms, verify `[anchor, drafts...]` in ONE batched forward pass with per-step
    /// GDN/PLE snapshots, roll back to exact `n_committed`, and commit verified taps!).
    /// Prompt-Lookup n-gram suffix matcher (inspired by qwengine): scans recent prompt+output history
    /// for the latest matching 6-token or 4-token suffix ending at `anchor_token`, proposing up to
    /// `n_drafts` continuation tokens in <3us on CPU (skips entire 5-layer GPU draft pass!).
    fn prompt_lookup_draft(
        history: &[u32],
        anchor_token: u32,
        n_drafts: usize,
    ) -> Option<Vec<u32>> {
        if history.len() < 8 || n_drafts == 0 {
            return None;
        }
        // Build recent suffix ending with anchor_token (check 6-gram first, then 4-gram)
        let tail_len = history.len();
        let search_start = tail_len.saturating_sub(8192);
        for gram in [6usize, 4usize] {
            if tail_len < gram {
                continue;
            }
            // Suffix is [history[tail_len - (gram-1) .. tail_len], anchor_token]
            let pre_len = gram - 1;
            let pre = &history[tail_len - pre_len..tail_len];
            // Search backwards from most recent occurrence (excluding overlapping end)
            let max_i = tail_len.saturating_sub(gram + 1);
            if max_i <= search_start {
                continue;
            }
            for i in (search_start..=max_i).rev() {
                if history[i + pre_len] == anchor_token && &history[i..i + pre_len] == pre {
                    let cont_start = i + gram;
                    let avail = tail_len.saturating_sub(cont_start).min(n_drafts);
                    let min_avail = n_drafts.min(3).max(1);
                    if avail >= min_avail {
                        return Some(history[cont_start..cont_start + avail].to_vec());
                    }
                }
            }
        }
        None
    }

    /// Produces 100% bit-identical greedy tokens to non-speculative decoding.
    pub fn speculative_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Qwen4SpecStepResult> {
        self.speculative_step_sampled(
            slot,
            anchor_token,
            max_drafts,
            Qwen4SamplingParams::greedy(),
            &[],
        )
    }

    /// Full speculative decode step supporting BOTH exact greedy (`temp <= 0`) AND exact
    /// target-distribution sampled decoding (`temp > 0, top_k, top_p, min_p`) via Greedy-Draft +
    /// Independent Target-Sample Matching (0 extra CUDA Graphs!), plus Prompt-Lookup auto speculation!
    pub fn speculative_step_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        history: &[u32],
    ) -> Result<Qwen4SpecStepResult> {
        self.speculative_step_sampled_with_overlay(
            slot,
            anchor_token,
            max_drafts,
            sampling,
            history,
            None,
        )
    }

    /// Speculative decode step with an immutable per-call RSI overlay handle.
    pub fn speculative_step_sampled_with_overlay(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        history: &[u32],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Qwen4SpecStepResult> {
        self.validate_tokens(&[anchor_token], false)?;
        let pos0 = slot.pos;
        let prev_ple_ctx = slot.ple_prev_tokens;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let eff_max_ctx = slot.max_ctx.min(max_supported_ctx);
        let (can_spec, drafter_max_k) = match self.spec_method {
            SpecMethod::Dflash2 => {
                let ready = self.spec_snap.is_some()
                    && max_drafts > 0
                    && pos0.checked_add(2).map_or(false, |end| end <= eff_max_ctx)
                    && self
                        .dflash2
                        .as_ref()
                        .map(|df| df.can_draft(&slot.spec, pos0))
                        .unwrap_or(false);
                let cap = self
                    .dflash2
                    .as_ref()
                    .map(Qwen4Drafter::max_drafts)
                    .unwrap_or(0);
                (ready, cap)
            }
            SpecMethod::Mtp => {
                let ready = self.spec_snap.is_some()
                    && max_drafts > 0
                    && pos0.checked_add(2).map_or(false, |end| end <= eff_max_ctx)
                    && self
                        .mtp
                        .as_ref()
                        .map(|m| m.can_draft(&slot.spec, pos0))
                        .unwrap_or(false);
                let cap = self
                    .mtp
                    .as_ref()
                    .map(Qwen4Drafter::max_drafts)
                    .unwrap_or(0);
                (ready, cap)
            }
            SpecMethod::None => (false, 0),
        };

        if !can_spec {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
            self.last_spec_was_batch = false;
            let next_tok = self.forward_tokens_sampled_with_overlay(
                slot,
                &[anchor_token],
                sampling,
                overlay,
            )?;
            return Ok(Qwen4SpecStepResult {
                tokens: vec![next_tok],
                pos0,
                prev_ple_ctx,
                verified_block: vec![anchor_token],
                n_committed: 1,
            });
        }

        let n_drafts = max_drafts
            .clamp(1, drafter_max_k.clamp(1, QDF2_MAX_DRAFTS))
            .min(eff_max_ctx.saturating_sub(pos0 + 1));

        // 1. Prompt-Lookup fast path (<3us CPU, skips entire GPU draft pass on repeating/copy/RAG/code spans!)
        //    Fallback: active `Qwen4Drafter` (CUDA-Graphed DFlash2 or chained NextN/MTP head).
        static DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup =
            !*DISABLE_LOOKUP.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        let (draft_ids, used_gpu_drafter): (Vec<u32>, bool) = if allow_lookup {
            if let Some(lkp) = Self::prompt_lookup_draft(history, anchor_token, n_drafts) {
                (lkp, false)
            } else {
                let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
                let ids = match self.spec_method {
                    SpecMethod::Dflash2 => self
                        .dflash2
                        .as_mut()
                        .unwrap()
                        .draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?
                        .0,
                    SpecMethod::Mtp => self
                        .mtp
                        .as_mut()
                        .unwrap()
                        .draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?
                        .0,
                    SpecMethod::None => unreachable!("can_spec is false for SpecMethod::None"),
                };
                (ids, true)
            }
        } else {
            let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
            let ids = match self.spec_method {
                SpecMethod::Dflash2 => self
                    .dflash2
                    .as_mut()
                    .unwrap()
                    .draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?
                    .0,
                SpecMethod::Mtp => self
                    .mtp
                    .as_mut()
                    .unwrap()
                    .draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?
                    .0,
                SpecMethod::None => unreachable!("can_spec is false for SpecMethod::None"),
            };
            (ids, true)
        };
        let n_drafts = draft_ids.len();

        let mut block = Vec::with_capacity(1 + n_drafts);
        block.push(anchor_token);
        block.extend_from_slice(&draft_ids);
        let rows = block.len();
        self.validate_tokens(&block, false)?;
        let end = pos0
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("speculative_step_sampled pos overflow"))?;
        if end > eff_max_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow in speculative verify: pos={pos0} + rows={rows} > max_ctx={eff_max_ctx}"
            );
        }

        // Stage per-row sampling params BEFORE verify graph launch (inv_temp==0 -> exact greedy;
        // inv_temp>0 -> independent 64-bit Gumbel/top_k/top_p/min_p target draw per row!).
        let mut params_h = [SampleTopKpParamsGpu {
            inv_temp: 0.0,
            min_p: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            per_row: 1,
            pad: 0,
        }; QDF2_BLOCK];
        for i in 0..rows {
            params_h[i] = Self::make_sample_param_gpu(
                sampling,
                ((pos0 + i) as u64) ^ ((i as u64) << 40),
                true,
            );
        }
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    rows * std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, rows)?;

        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = false;

        // 2. Batched target verification pass with per-step GDN/PLE snapshots + 5-layer tap capture!
        //    Capture the ENTIRE 72-visit verify pass into a Blackwell CUDA Graph per `(loop_cfg, rows)`!
        static USE_VERIFY_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_verify_graph = *USE_VERIFY_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_err()
                && std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() != Ok("1")
        });
        if use_verify_graph {
            // Stage host-gathered PLE embeddings (<= 64 KiB) + token IDs (<= 32 B) + d_pos (4 B) async H2D
            let ple_idx = self.ple_layer_idx()?;
            if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
                let row_ids = compute_ple_row_ids(
                    &block,
                    &mut slot.ple_prev_tokens,
                    slot.eos_token_id,
                    ple_w,
                );
                let n_floats = row_ids.len() * 128;
                if self.ple_verify_host.len() < n_floats {
                    self.ple_verify_host.resize(n_floats, 0.0f32);
                }
                let ple_slice = &mut self.ple_verify_host[..n_floats];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                let ple_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
                };
                self.scratch
                    .ple_emb
                    .copy_from_host_async(ple_bytes, &self.stream)?;
            }
            if self.weights.token_embd.is_none() {
                let h = self.weights.geometry.n_embd;
                let mut x_vec = vec![0.0f32; rows * h];
                self.weights
                    .pack
                    .read_token_embd_rows_f32(&block[..rows], &mut x_vec)?;
                let x_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4)
                };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            }
            let mut tok_i32 = [0i32; QDF2_BLOCK];
            for (i, &t) in block.iter().enumerate() {
                tok_i32[i] = t as i32;
            }
            let tok_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, rows * 4) };
            let pos_i32 = pos0 as i32;
            self.scratch
                .tok_ids
                .copy_from_host_async(tok_bytes, &self.stream)?;
            self.scratch
                .d_pos
                .copy_from_host_async(&pos_i32.to_le_bytes(), &self.stream)?;

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            slot.last_loop_fp = cur_fp;
            let capture_df2_taps = self.spec_method == SpecMethod::Dflash2;
            let gkey = (
                self.graph_config_key_with_overlay(capture_df2_taps, overlay),
                slot.slot_uid,
                rows,
            );
            if let Some(graph) = slot.verify_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                slot.graph_replays += 1;
            } else {
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self.forward_chunk_inner(
                    Qwen4SlotTarget::Single(slot),
                    &block,
                    false,
                    true,
                    true,
                    None,
                    true,
                    capture_df2_taps,
                    overlay,
                    None,
                );
                let graph = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let graph = graph?;
                graph.launch(&self.stream)?;
                slot.verify_graphs.insert(gkey, graph);
                slot.graph_captures += 1;
            }
            slot.pos += rows;
        } else {
            let capture_df2_taps = self.spec_method == SpecMethod::Dflash2;
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &block,
                false,
                false,
                false,
                None,
                true,
                capture_df2_taps,
                overlay,
                None,
            )?;
        }

        // 3. Read back `rows` argmax token IDs (<= 32 bytes!)
        let mut target_i32 = [0i32; QDF2_BLOCK];
        unsafe {
            self.spec_snap
                .as_ref()
                .unwrap()
                .verify_argmax
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(target_i32.as_mut_ptr() as *mut u8, rows * 4),
                    &self.stream,
                )?;
        }
        self.stream.sync()?;
        let mut target_next = [0u32; QDF2_BLOCK];
        for i in 0..rows {
            target_next[i] = target_i32[i].max(0) as u32;
        }

        // 4. Exact greedy prefix acceptance
        let mut accepted = Vec::with_capacity(rows);
        accepted.push(target_next[0]);
        let mut n_committed = 1usize;
        for i in 0..n_drafts {
            if draft_ids[i] == target_next[i] {
                n_committed += 1;
                accepted.push(target_next[i + 1]);
            } else {
                break;
            }
        }

        // 5. Single-launch GPU commit/replay of GDN SSM (0..n_committed) + conv/PLE rollback if any draft rejected
        self.commit_verify_step(
            slot,
            pos0,
            prev_ple_ctx,
            &block[..n_committed],
            n_committed < rows,
            false,
        )?;
        self.last_spec_slot_uid = Some(slot.slot_uid);
        self.last_spec_verify_rows = rows;
        self.last_spec_was_batch = false;

        // 6. Commit the `n_committed` verified target state into the active drafter
        match self.spec_method {
            SpecMethod::Dflash2 => {
                let backend = Qwen4DraftBackend::stream_only(&self.stream);
                let df2 = self.dflash2.as_mut().unwrap();
                df2.on_commit(&mut slot.spec, 0, n_committed, pos0, &backend)?;
                df2.on_rollback(&mut slot.spec, pos0 + n_committed);
                df2.total_steps += 1;
                df2.total_accepted_tokens += n_committed as u64;
            }
            SpecMethod::Mtp => {
                // Copy the EXACT last accepted row's 4-stream hidden (`h_cur[n_committed - 1]`)
                // into `slot.spec.mtp.hidden` so the next draft starts from the verified target state.
                if let Some(ref mut m) = slot.spec.mtp {
                    let hc_dim = self.weights.geometry.hc_count * self.weights.geometry.n_embd;
                    let src = unsafe {
                        (self.scratch.h_cur.as_ptr() as *const f32)
                            .add((n_committed - 1) * hc_dim)
                    };
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            m.hidden.as_mut_ptr(),
                            src as *const std::ffi::c_void,
                            hc_dim * 4,
                            self.stream.raw(),
                        )
                    })?;
                }
                let backend = Qwen4DraftBackend::stream_only(&self.stream);
                let mtp = self.mtp.as_mut().unwrap();
                if used_gpu_drafter {
                    mtp.on_rollback(&mut slot.spec, pos0 + n_committed);
                }
                mtp.on_commit(&mut slot.spec, 0, n_committed, pos0, &backend)?;
                mtp.total_steps += 1;
                mtp.total_accepted_tokens += n_committed as u64;
            }
            SpecMethod::None => {}
        }

        Ok(Qwen4SpecStepResult {
            tokens: accepted,
            pos0,
            prev_ple_ctx,
            verified_block: block,
            n_committed,
        })
    }

    pub fn speculative_batch_step_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        anchors: &[u32],
        histories: &[&[u32]],
        samplings: &[Qwen4SamplingParams],
        n_drafts: usize,
    ) -> Result<Vec<Qwen4SpecStepResult>> {
        self.speculative_batch_step_sampled_with_overlay(
            slots, anchors, histories, samplings, n_drafts, None,
        )
    }

    /// Multi-lane batched speculative decode step with an immutable per-call RSI overlay handle.
    pub fn speculative_batch_step_sampled_with_overlay(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        anchors: &[u32],
        histories: &[&[u32]],
        samplings: &[Qwen4SamplingParams],
        n_drafts: usize,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<Qwen4SpecStepResult>> {
        let b_len = slots.len();
        if anchors.len() != b_len || histories.len() != b_len || samplings.len() != b_len {
            bail!(
                "speculative_batch_step_sampled length mismatch: slots={b_len} anchors={} histories={} samplings={}",
                anchors.len(),
                histories.len(),
                samplings.len()
            );
        }
        if b_len == 0 {
            return Ok(Vec::new());
        }
        self.validate_tokens(anchors, false)?;
        let pos0s: Vec<usize> = slots.iter().map(|s| s.pos).collect();
        let prev_ple_ctxs: Vec<[u32; 2]> = slots.iter().map(|s| s.ple_prev_tokens).collect();
        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = true;

        let n_drafts = n_drafts.clamp(1, QWEN4_BATCH_SPEC_MAX_K - 1);
        let k_steps = 1 + n_drafts;
        if b_len < 2
            || b_len > QWEN4_BATCH_SPEC_MAX_B
            || self.spec_method != SpecMethod::Dflash2
            || self.dflash2.is_none()
            || self.batch_spec.is_none()
        {
            let toks = self.forward_batch_1tok_sampled_with_overlay(
                slots, anchors, samplings, overlay,
            )?;
            let mut out = Vec::with_capacity(b_len);
            for bi in 0..b_len {
                out.push(Qwen4SpecStepResult {
                    tokens: vec![toks[bi]],
                    pos0: pos0s[bi],
                    prev_ple_ctx: prev_ple_ctxs[bi],
                    verified_block: vec![anchors[bi]],
                    n_committed: 1,
                });
            }
            return Ok(out);
        }

        // Check every lane is DFlash2-ready and has context headroom for k_steps
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let df2_ref = self.dflash2.as_ref().unwrap();
        let all_ready = slots.iter().all(|s| {
            s.pos
                .checked_add(k_steps)
                .map_or(false, |end| end <= s.max_ctx && end <= max_supported_ctx)
                && df2_ref.can_draft(&s.spec, s.pos)
        });
        if !all_ready {
            let toks = self.forward_batch_1tok_sampled_with_overlay(
                slots, anchors, samplings, overlay,
            )?;
            let mut out = Vec::with_capacity(b_len);
            for bi in 0..b_len {
                out.push(Qwen4SpecStepResult {
                    tokens: vec![toks[bi]],
                    pos0: pos0s[bi],
                    prev_ple_ctx: prev_ple_ctxs[bi],
                    verified_block: vec![anchors[bi]],
                    n_committed: 1,
                });
            }
            return Ok(out);
        }

        let pos0s_i32: Vec<i32> = pos0s.iter().map(|&p| p as i32).collect();

        // 1. Draft exactly `n_drafts` tokens per lane (Prompt-Lookup fast path -> CUDA-Graphed DFlash2!)
        let t_s0 = std::time::Instant::now();
        static BATCH_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_b = *BATCH_PROF
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_BATCH_PROF").as_deref() == Ok("1"));
        static DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup =
            !*DISABLE_LOOKUP.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        let mut drafts_per_lane: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut flat_tokens: Vec<u32> = Vec::with_capacity(b_len * k_steps);
        for bi in 0..b_len {
            let d_ids: Vec<u32> = if allow_lookup {
                if let Some(lkp) = Self::prompt_lookup_draft(histories[bi], anchors[bi], n_drafts) {
                    if lkp.len() == n_drafts {
                        lkp
                    } else {
                        let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
                        let df2 = self.dflash2.as_mut().unwrap();
                        df2.draft_single(
                            &mut slots[bi].spec,
                            anchors[bi],
                            pos0s[bi],
                            n_drafts,
                            &backend,
                        )?
                        .0
                    }
                } else {
                    let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
                    let df2 = self.dflash2.as_mut().unwrap();
                    df2.draft_single(
                        &mut slots[bi].spec,
                        anchors[bi],
                        pos0s[bi],
                        n_drafts,
                        &backend,
                    )?
                    .0
                }
            } else {
                let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
                let df2 = self.dflash2.as_mut().unwrap();
                df2.draft_single(
                    &mut slots[bi].spec,
                    anchors[bi],
                    pos0s[bi],
                    n_drafts,
                    &backend,
                )?
                .0
            };
            flat_tokens.push(anchors[bi]);
            flat_tokens.extend_from_slice(&d_ids);
            drafts_per_lane.push(d_ids);
        }
        self.validate_tokens(&flat_tokens, false)?;
        let t_draft_ms = t_s0.elapsed().as_secs_f64() * 1000.0;
        let t_s1 = std::time::Instant::now();
        let total_rows = b_len * k_steps;

        // 2. Stage ALL dynamic per-step inputs async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = Vec::with_capacity(total_rows * 16);
            for (bi, s) in slots.iter_mut().enumerate() {
                let r_ids = compute_ple_row_ids(
                    &flat_tokens[bi * k_steps..(bi + 1) * k_steps],
                    &mut s.ple_prev_tokens,
                    s.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&r_ids);
            }
            let n_floats = all_ids.len() * 128;
            if self.ple_verify_host.len() < n_floats {
                self.ple_verify_host.resize(n_floats, 0.0f32);
            }
            let ple_slice = &mut self.ple_verify_host[..n_floats];
            self.weights.pack.read_ple_rows_q4_0(&all_ids, ple_slice)?;
            let ple_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
            };
            self.scratch
                .ple_emb
                .copy_from_host_async(ple_bytes, &self.stream)?;
        }
        if self.weights.token_embd.is_none() {
            let h = self.weights.geometry.n_embd;
            let mut x_vec = vec![0.0f32; total_rows * h];
            self.weights
                .pack
                .read_token_embd_rows_f32(&flat_tokens, &mut x_vec)?;
            let x_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4) };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }

        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, n_full_visits) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        for (bi, s) in slots.iter().enumerate() {
            if n_lin_visits > s.gdn_conv.len()
                || n_lin_visits > s.gdn_ssm.len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[batch-spec {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm.len(),
                    s.qsa_k.len()
                );
            }
        }
        let mut ptrs_h = Vec::with_capacity(n_lin_visits * b_len * 2);
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_conv[lin_idx].as_ptr() as u64);
            }
        }
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_ssm[lin_idx].as_ptr() as u64);
            }
        }
        let ptrs_bytes = ptrs_h
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
        if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
            bail!(
                "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                self.scratch.batch_gdn_ptrs.bytes()
            );
        }
        let tok_i32: Vec<i32> = flat_tokens.iter().map(|&t| t as i32).collect();
        let mut params_h = Vec::with_capacity(total_rows);
        for bi in 0..b_len {
            for r in 0..k_steps {
                params_h.push(Self::make_sample_param_gpu(
                    samplings[bi],
                    ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44),
                    true,
                ));
            }
        }
        unsafe {
            self.scratch.tok_ids.copy_from_host_async(
                std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, total_rows * 4),
                &self.stream,
            )?;
            self.scratch.d_pos_batch.copy_from_host_async(
                std::slice::from_raw_parts(pos0s_i32.as_ptr() as *const u8, b_len * 4),
                &self.stream,
            )?;
            self.scratch.batch_gdn_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_bytes),
                &self.stream,
            )?;
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    total_rows * std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_batch_slots(slots, samplings, k_steps)?;

        // 3. Launch (or capture once) the ENTIRE 40-layer Batched Speculative Verify pass into ONE CUDA Graph!
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        let graph_key = (
            self.graph_config_key_with_overlay(true, overlay),
            k_steps,
            slots.iter().map(|s| s.slot_uid).collect::<Vec<u64>>(),
        );
        static DISABLE_BATCH_SPEC_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = !*DISABLE_BATCH_SPEC_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_ok()
                || std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1")
        });
        if use_graph {
            if !self.batch_spec_graphs.contains_key(&graph_key) {
                self.stream.sync()?;
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self.forward_chunk_inner(
                    Qwen4SlotTarget::BatchSpec { slots, k_steps },
                    &flat_tokens,
                    false,
                    true,
                    true,
                    None,
                    true,
                    true,
                    overlay,
                    None,
                );
                let exec = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let exec = exec?;
                if self.batch_spec_graphs.len() >= QWEN4_MAX_BATCH_GRAPH_CACHE {
                    self.batch_spec_graphs.clear();
                }
                self.batch_spec_graphs.insert(graph_key.clone(), exec);
            }
            self.batch_spec_graphs
                .get(&graph_key)
                .unwrap()
                .launch(&self.stream)?;
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::BatchSpec { slots, k_steps },
                &flat_tokens,
                false,
                true,
                true,
                None,
                true,
                true,
                overlay,
                None,
            )?;
        }

        // 4. Read back `B * K` sampled target token IDs (<= 96 bytes!)
        let mut target_i32 = vec![0i32; total_rows];
        unsafe {
            self.batch_spec
                .as_ref()
                .unwrap()
                .verify_argmax
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        target_i32.as_mut_ptr() as *mut u8,
                        total_rows * 4,
                    ),
                    &self.stream,
                )?;
        }
        self.stream.sync()?;
        let t_verify_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
        let t_s2 = std::time::Instant::now();
        let mut keep_lens_h = Vec::with_capacity(b_len);
        let mut results = Vec::with_capacity(b_len);
        let mut any_rollback = false;
        for bi in 0..b_len {
            let base = bi * k_steps;
            let t0 = target_i32[base].max(0) as u32;
            let mut accepted = Vec::with_capacity(k_steps);
            accepted.push(t0);
            let mut keep_len = 1usize;
            for i in 0..n_drafts {
                let tgt = target_i32[base + i].max(0) as u32;
                if drafts_per_lane[bi][i] == tgt {
                    keep_len += 1;
                    accepted.push(target_i32[base + i + 1].max(0) as u32);
                } else {
                    break;
                }
            }
            if keep_len < k_steps {
                any_rollback = true;
            }
            keep_lens_h.push(keep_len as i32);
            results.push(Qwen4SpecStepResult {
                tokens: accepted,
                pos0: pos0s[bi],
                prev_ple_ctx: prev_ple_ctxs[bi],
                verified_block: flat_tokens[base..base + k_steps].to_vec(),
                n_committed: keep_len,
            });
        }

        // 6. Commit/rollback ALL `B` lanes x ALL `n_lin` GDN visits in 2 single GPU launches!
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        {
            let bsnap = self.batch_spec.as_mut().unwrap();
            let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
            unsafe {
                bsnap.keep_lens_dev.copy_from_host_async(
                    std::slice::from_raw_parts(keep_lens_h.as_ptr() as *const u8, b_len * 4),
                    &self.stream,
                )?;
            }
            let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
            let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
                    ssm_ptrs_all,
                    bsnap.gdn_log_all.as_ptr() as *const f32,
                    bsnap.keep_lens_dev.as_ptr() as *const i32,
                    n_lin_active as i32,
                    b_len as i32,
                    k_steps as i32,
                    g.ssm_key_heads as i32,
                    g.ssm_val_heads as i32,
                    st,
                )
            })?;
            if any_rollback {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
                        conv_ptrs_all,
                        bsnap.gdn_conv_snaps_all.as_ptr() as *const f32,
                        bsnap.keep_lens_dev.as_ptr() as *const i32,
                        n_lin_active as i32,
                        b_len as i32,
                        k_steps as i32,
                        bsnap.conv_step_elems as i32,
                        st,
                    )
                })?;
            }
            let ple_step_bytes = g.hc_count * g.n_embd * 9 * 4;
            let ple_lane_bytes = (QWEN4_BATCH_SPEC_MAX_K - 1) * ple_step_bytes;
            for (bi, s) in slots.iter_mut().enumerate() {
                let keep_len = keep_lens_h[bi] as usize;
                s.pos = pos0s[bi] + keep_len;
                if keep_len < k_steps {
                    let snap_idx = keep_len - 1;
                    let ple_src = unsafe {
                        (bsnap.ple_conv_snaps.as_ptr() as *const u8)
                            .add(bi * ple_lane_bytes + snap_idx * ple_step_bytes)
                            as *const std::ffi::c_void
                    };
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            s.ple_conv_hist.as_mut_ptr(),
                            ple_src,
                            ple_step_bytes,
                            st,
                        )
                    })?;
                    let blk = &results[bi].verified_block;
                    s.ple_prev_tokens = if keep_len >= 2 {
                        [blk[keep_len - 2], blk[keep_len - 1]]
                    } else {
                        [prev_ple_ctxs[bi][1], blk[0]]
                    };
                }
            }
        }

        // 7. Commit each lane's `keep_len` verified target taps into its DFlash2 5-layer KV ring!
        {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            let df2 = self.dflash2.as_mut().unwrap();
            for (bi, s) in slots.iter_mut().enumerate() {
                let keep_len = keep_lens_h[bi] as usize;
                df2.on_commit(&mut s.spec, bi * k_steps, keep_len, pos0s[bi], &backend)?;
                df2.on_rollback(&mut s.spec, pos0s[bi] + keep_len);
                df2.total_steps += 1;
                df2.total_accepted_tokens += keep_len as u64;
            }
        }
        if prof_b {
            self.stream.sync()?;
            let t_commit_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let tot_acc: i32 = keep_lens_h.iter().sum();
            eprintln!(
                "[qwen4-bspec] B={b_len} K={k_steps} acc={tot_acc}/{total_rows} | draft={t_draft_ms:.2}ms verify={t_verify_ms:.2}ms commit+taps={t_commit_ms:.2}ms tot={:.2}ms",
                t_draft_ms + t_verify_ms + t_commit_ms
            );
        }

        Ok(results)
    }
}
