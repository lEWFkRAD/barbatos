//! Speculative decoding verification, commit/rollback, prompt-lookup fallback, and batched DFlash2 verify.

use anyhow::{bail, Result};
use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::{QDF2_BLOCK, QDF2_MAX_DRAFTS};

use super::graphs::{
    cuda_free_vram_bytes, evict_one_prefer_pred, graph_capture_min_free_bytes, has_free_vram_bytes,
    qwen4_graphs_enabled, QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE, QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
};
use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::scratch::compute_ple_row_ids;
use super::slot::{QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::{
    Qwen4Executor, QWEN4_BATCH_SPEC_MAX_B_EXTENDED, QWEN4_BATCH_SPEC_MAX_K, QWEN4_QSA_MAX_IDX_BLOCKS,
};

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
        if from_base && snap.gdn_ssm_base.is_none() {
            bail!("commit_verify_step(from_base=true) called without gdn_ssm_base snapshot");
        }
        let save_base_ptr = snap
            .gdn_ssm_base
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32);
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
                SpecMethod::None => {}
            }
        }
        Ok(())
    }

    pub(super) fn ensure_spec_ssm_base(&mut self) -> Result<()> {
        if let Some(ref mut snap) = self.spec_snap {
            snap.ensure_ssm_base()?;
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
        let conf_thresh = self.df2_draft_conf;
        let draft_ids: Vec<u32> = if allow_lookup {
            if let Some(lkp) = Self::prompt_lookup_draft(history, anchor_token, n_drafts) {
                lkp
            } else {
                let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
                match self.spec_method {
                    SpecMethod::Dflash2 => {
                        let df2 = self.dflash2.as_mut().unwrap();
                        let (mut ids, confs) =
                            df2.draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?;
                        if conf_thresh > 0.0 && ids.len() > 1 {
                            let mut keep = 1usize;
                            while keep < ids.len() && confs[keep] >= conf_thresh {
                                keep += 1;
                            }
                            ids.truncate(keep);
                        }
                        ids
                    }
                    SpecMethod::None => unreachable!("can_spec is false for SpecMethod::None"),
                }
            }
        } else {
            let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
            match self.spec_method {
                SpecMethod::Dflash2 => {
                    let df2 = self.dflash2.as_mut().unwrap();
                    let (mut ids, confs) =
                        df2.draft_single(&mut slot.spec, anchor_token, pos0, n_drafts, &backend)?;
                    if conf_thresh > 0.0 && ids.len() > 1 {
                        let mut keep = 1usize;
                        while keep < ids.len() && confs[keep] >= conf_thresh {
                            keep += 1;
                        }
                        ids.truncate(keep);
                    }
                    ids
                }
                SpecMethod::None => unreachable!("can_spec is false for SpecMethod::None"),
            }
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
        let sp_bytes = rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                rows,
            );
            for i in 0..rows {
                params_p[i] = Self::make_sample_param_gpu(
                    sampling,
                    ((pos0 + i) as u64) ^ ((i as u64) << 40),
                    true,
                );
            }
        }
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_single_slot(slot, sampling, rows)?;

        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = false;

        // 2. Batched target verification pass with per-step GDN/PLE snapshots + 5-layer tap capture!
        //    Capture the ENTIRE 72-visit verify pass into a Blackwell CUDA Graph per `(loop_cfg, rows)`!
        let use_verify_graph =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        if use_verify_graph {
            // Stage host-gathered PLE embeddings (<= 64 KiB) + token IDs (<= 32 B) + d_pos (4 B) async H2D via pinned memory
            let ple_idx = self.ple_layer_idx()?;
            if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
                let row_ids = compute_ple_row_ids(
                    &block,
                    &mut slot.ple_prev_tokens,
                    slot.eos_token_id,
                    ple_w,
                );
                if self.weights.ple_table_gpu.is_some() {
                    self.stage_ple_row_ids(&row_ids)?;
                } else {
                    let n_floats = row_ids.len() * 128;
                    let n_bytes = n_floats * 4;
                    if n_bytes <= self.scratch.ple_host_pinned.bytes() {
                        let raw = &mut self.scratch.ple_host_pinned.as_mut_slice()[..n_bytes];
                        let ple_slice: &mut [f32] = unsafe {
                            std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut f32, n_floats)
                        };
                        self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                        self.scratch.ple_emb.copy_from_host_async(
                            &self.scratch.ple_host_pinned.as_slice()[..n_bytes],
                            &self.stream,
                        )?;
                    } else {
                        if self.ple_verify_host.len() < n_floats {
                            self.ple_verify_host.resize(n_floats, 0.0f32);
                        }
                        let ple_slice = &mut self.ple_verify_host[..n_floats];
                        self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                        let ple_bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_bytes)
                        };
                        self.scratch
                            .ple_emb
                            .copy_from_host_async(ple_bytes, &self.stream)?;
                    }
                }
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
            unsafe {
                let tok_p = std::slice::from_raw_parts_mut(
                    self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                    rows,
                );
                for (i, &t) in block.iter().enumerate() {
                    tok_p[i] = t as i32;
                }
                *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos0 as i32;
            }
            self.scratch.tok_ids.copy_from_host_async(
                &self.scratch.tok_ids_pinned.as_slice()[..rows * 4],
                &self.stream,
            )?;
            self.scratch.d_pos.copy_from_host_async(
                &self.scratch.d_pos_pinned.as_slice()[..4],
                &self.stream,
            )?;

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            slot.last_loop_fp = cur_fp;
            slot.ensure_kv_writable_range(slot.pos, slot.pos + rows, &self.stream)?;
            let capture_df2_taps = self.spec_method == SpecMethod::Dflash2;
            let gkey = (
                self.graph_config_key_with_overlay(capture_df2_taps, overlay),
                slot.slot_uid,
                rows,
            );
            let shape = GraphShape::new(GraphBank::SlotVerify, 1, rows, capture_df2_taps);
            let mut ran_via_graph = false;
            if let Some(graph) = slot.verify_graphs.get(&gkey) {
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
                            rows,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping speculative verify CUDA graph capture due to low free VRAM; running eager"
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
                    measurement.recorded();
                    let graph = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match graph {
                        Ok(graph) => {
                            let before_insert = slot.verify_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut slot.verify_graphs,
                                QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
                                |k| k.2 != QDF2_BLOCK,
                            );
                            graph.launch(&self.stream)?;
                            slot.verify_graphs.insert(gkey, graph);
                            self.graph_probe.filled(
                                shape, measurement,
                                before_insert.saturating_sub(slot.verify_graphs.len()),
                            );
                            slot.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted =
                                self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                            tracing::warn!(
                                slot_uid = slot.slot_uid,
                                rows,
                                evicted,
                                error = %e,
                                "speculative verify CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
            if !ran_via_graph {
                self.forward_chunk_inner(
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
                )?;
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

        // 3. Read back `rows` argmax token IDs via pinned buffer (<= 32 bytes!)
        self.spec_snap
            .as_ref()
            .unwrap()
            .verify_argmax
            .copy_to_host_async(
                &mut self.scratch.sample_out_pinned.as_mut_slice()[..rows * 4],
                &self.stream,
            )?;
        self.stream.sync()?;
        let target_i32 = unsafe {
            std::slice::from_raw_parts(self.scratch.sample_out_pinned.as_ptr() as *const i32, rows)
        };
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

        // Readiness/context fallback must not reuse the previous batch's attribution.
        self.last_batch_eff_drafts = 0;
        self.last_batch_gpu_mask.fill(false);
        let mut n_drafts = super::runtime::Qwen4PeerRuntime::adaptive_batch_draft_cap(
            b_len, self.df2_max_batch, Some(n_drafts),
        );
        let mut k_steps = 1 + n_drafts;
        if b_len < 2 || n_drafts == 0
            || self.spec_method != SpecMethod::Dflash2
            || self.dflash2.is_none()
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
        if self.batch_spec.is_none() {
            self.batch_spec = Some(super::scratch::Qwen4BatchSpecBuf::alloc(
                &self.weights,
                self.max_passes,
            )?);
        }
        if b_len > self.scratch.batch_lanes {
            self.scratch
                .ensure_batch_lanes(b_len, self.weights.geometry.n_vocab)?;
            self.batch_graphs.clear();
            self.batch_spec_graphs.clear();
            self.packed_spec_graphs.clear();
        }

        // Opt-in packed nonuniform-lane verification (13..=16 lanes, at most 24 rows).
        // Must run BEFORE the rectangular `all_ready` gate so one lane without context
        // headroom cannot force plain 1-token decode for the whole batch.
        #[cfg(target_os = "linux")]
        if super::packed_verify::packed_verify_enabled()
            && super::qwen4_batch_spec_max_b() == QWEN4_BATCH_SPEC_MAX_B_EXTENDED
            && (13..=QWEN4_BATCH_SPEC_MAX_B_EXTENDED).contains(&b_len)
        {
            return self.speculative_packed_batch_step_sampled(
                slots, anchors, histories, samplings, overlay,
            );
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
        static CONF_TRIM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let conf_trim = *CONF_TRIM
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_CONF_TRIM").as_deref() == Ok("1"));
        let need_shadow = prof_b || conf_trim;
        static DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup =
            !*DISABLE_LOOKUP.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        // 1. Check prompt-lookup first; batch ALL remaining lanes into ONE DFlash2 `draft_batch` graph launch + 1 sync!
        let mut shadow = [None; QWEN4_BATCH_SPEC_MAX_B_EXTENDED];
        let mut drafts_opt: Vec<Option<Vec<u32>>> = vec![None; b_len];
        let mut gpu_indices: Vec<usize> = Vec::with_capacity(b_len);
        for bi in 0..b_len {
            if allow_lookup {
                if let Some(lkp) = Self::prompt_lookup_draft(histories[bi], anchors[bi], n_drafts) {
                    if lkp.len() == n_drafts {
                        drafts_opt[bi] = Some(lkp);
                        continue;
                    }
                }
            }
            gpu_indices.push(bi);
            self.last_batch_gpu_mask[bi] = true;
        }
        if !gpu_indices.is_empty() {
            let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
            let df2 = self.dflash2.as_mut().unwrap();
            if gpu_indices.len() == 1 {
                let bi = gpu_indices[0];
                let (d_ids, scores) = df2
                    .draft_single(&mut slots[bi].spec, anchors[bi], pos0s[bi], n_drafts, &backend)?;
                if need_shadow {
                    shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                }
                drafts_opt[bi] = Some(d_ids);
            } else {
                let gpu_anchors: Vec<u32> = gpu_indices.iter().map(|&bi| anchors[bi]).collect();
                let gpu_pos0s: Vec<usize> = gpu_indices.iter().map(|&bi| pos0s[bi]).collect();
                let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                    Vec::with_capacity(gpu_indices.len());
                for (bi, s) in slots.iter_mut().enumerate() {
                    if drafts_opt[bi].is_none() {
                        spec_refs.push(&mut s.spec);
                    }
                }
                let batch_drafts =
                    df2.draft_batch(&mut spec_refs, &gpu_anchors, &gpu_pos0s, n_drafts, &backend)?;
                if batch_drafts.len() != gpu_indices.len() {
                    bail!("DFlash2 returned {} lanes for {} inputs", batch_drafts.len(), gpu_indices.len());
                }
                for (&bi, (d_ids, scores)) in gpu_indices.iter().zip(batch_drafts.into_iter()) {
                    if need_shadow {
                        shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                    }
                    drafts_opt[bi] = Some(d_ids);
                }
            }
        }
        // Wave A2: Confidence-gated common-width batch trimming (opt-in via BARBATOS_QWEN4_CONF_TRIM=1).
        // Only trims when ALL lanes are GPU-scored with valid probabilities and agree on a smaller
        // common width `max_i(keep_i) < n_drafts`. Exact verification is preserved for every token.
        if conf_trim {
            let eff_drafts =
                common_width_trimmed_drafts(&shadow, b_len, gpu_indices.len(), n_drafts);
            if eff_drafts < n_drafts {
                for slot_d in drafts_opt.iter_mut().flatten() {
                    slot_d.truncate(eff_drafts);
                }
                n_drafts = eff_drafts;
                k_steps = 1 + n_drafts;
            }
        }
        self.last_batch_eff_drafts = n_drafts;
        let mut drafts_per_lane: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut flat_tokens: Vec<u32> = Vec::with_capacity(b_len * k_steps);
        for bi in 0..b_len {
            let d_ids = drafts_opt[bi].take().ok_or_else(|| anyhow::anyhow!("missing draft for lane {bi}"))?;
            if d_ids.len() != n_drafts {
                bail!("DFlash2 lane {bi}: expected {n_drafts} proposals, got {}", d_ids.len());
            }
            flat_tokens.push(anchors[bi]);
            flat_tokens.extend_from_slice(&d_ids);
            drafts_per_lane.push(d_ids);
        }
        self.validate_tokens(&flat_tokens, false)?;
        let t_draft_ms = t_s0.elapsed().as_secs_f64() * 1000.0;
        let t_s1 = std::time::Instant::now();
        let total_rows = b_len * k_steps;
        // Check the actual storage before forming raw per-row staging slices.
        if total_rows > self.max_exec_rows
            || total_rows > super::verify_row_capacity(super::qwen4_batch_spec_max_b())
            || !self.scratch.supports_verify_rows(total_rows)
        {
            bail!("Insufficient verification scratch for B={b_len} K={k_steps}");
        }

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
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&all_ids)?;
            } else {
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
        for (bi, s) in slots.iter_mut().enumerate() {
            s.ensure_kv_writable_range(s.pos, s.pos + k_steps, &self.stream)?;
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
        // Stage slot-agnostic PLE, GDN, and QSA pointer tables + per-row positions via pinned memory!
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
                ptrs_p[p_idx] = s.gdn_ssm[lin_idx].as_ptr() as u64;
                p_idx += 1;
            }
        }
        let qsa_len = n_full_visits * total_rows;
        let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
        if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
            bail!(
                "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, total_rows={total_rows})",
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
                let entry = QsaBatchSlotGpu {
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
                for _ in 0..k_steps {
                    qsa_p[q_idx] = entry;
                    q_idx += 1;
                }
            }
        }
        let sp_bytes = total_rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let tok_p = std::slice::from_raw_parts_mut(
                self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            let pos_p = std::slice::from_raw_parts_mut(
                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                total_rows,
            );
            for bi in 0..b_len {
                for r in 0..k_steps {
                    let row = bi * k_steps + r;
                    tok_p[row] = flat_tokens[row] as i32;
                    pos_p[row] = pos0s_i32[bi] + r as i32;
                    params_p[row] = Self::make_sample_param_gpu(
                        samplings[bi],
                        ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44),
                        true,
                    );
                }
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
        self.scratch.tok_ids.copy_from_host_async(
            &self.scratch.tok_ids_pinned.as_slice()[..total_rows * 4],
            &self.stream,
        )?;
        self.scratch.d_pos_batch.copy_from_host_async(
            &self.scratch.d_pos_pinned.as_slice()[..total_rows * 4],
            &self.stream,
        )?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.last_batch_ptrs_key.1.clear();
        self.stage_penalties_for_batch_slots(slots, samplings, k_steps)?;

        // 3. Launch (or capture once) the ENTIRE 40-layer Batched Speculative Verify pass into ONE
        //    slot-UID-agnostic CUDA Graph keyed solely by `(cfg_key, k_steps, b_len)`!
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        let graph_key = (
            self.graph_config_key_with_overlay(true, overlay),
            k_steps,
            b_len,
        );
        let use_graph =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        let shape = GraphShape::new(GraphBank::Verify, b_len, k_steps, true);
        let mut ran_via_graph = false;
        if use_graph {
            if let Some(graph) = self.batch_spec_graphs.get(&graph_key) {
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
                            k_steps,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping batch spec verify CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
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
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let before_insert = self.batch_spec_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut self.batch_spec_graphs,
                                QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE,
                                // K=3 or K=2 is a steady-state graph at wide B, not a tail.
                                |k| k.1 != 1 + super::batch_draft_limit(k.2, super::qwen4_batch_spec_max_b()),
                            );
                            exec.launch(&self.stream)?;
                            self.batch_spec_graphs.insert(graph_key, exec);
                            self.graph_probe.filled(
                                shape, measurement,
                                before_insert.saturating_sub(self.batch_spec_graphs.len()),
                            );
                            self.batch_graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.evict_executor_graphs_for_vram();
                            tracing::warn!(
                                b_len,
                                k_steps,
                                evicted,
                                error = %e,
                                "batch spec verify CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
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

        // 4. Speculative acceptance + GDN/PLE commit/rollback.
        // Wave B1 (MOD-300): when BARBATOS_QWEN4_ON_DEVICE_ACCEPT=1, compute keep_lens
        // directly on GPU from staged tok_ids & verify_argmax, enqueue GDN SSM + GDN conv +
        // PLE conv commits on the SAME stream with ZERO mid-step CPU stall / H2D round-trip,
        // then perform ONE stream.sync() to read back both verify_argmax and keep_lens!
        static ON_DEVICE_ACCEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on_device_accept = *ON_DEVICE_ACCEPT
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_ON_DEVICE_ACCEPT").as_deref() == Ok("1"));

        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let ple_step_bytes = ple_step_elems * 4;
        let ple_lane_bytes = (QWEN4_BATCH_SPEC_MAX_K - 1) * ple_step_bytes;

        let (t_verify_ms, t_s2, keep_lens_h, results) = if on_device_accept {
            {
                let bsnap = self.batch_spec.as_mut().unwrap();
                let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
                let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
                let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
                check(unsafe {
                    ffi::barbatos_qwen4_spec_accept_batch_i32(
                        self.scratch.tok_ids.as_ptr() as *const i32,
                        bsnap.verify_argmax.as_ptr() as *const i32,
                        bsnap.keep_lens_dev.as_mut_ptr() as *mut i32,
                        b_len as i32,
                        k_steps as i32,
                        st,
                    )
                })?;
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
                check(unsafe {
                    ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
                        self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                        bsnap.ple_conv_snaps.as_ptr() as *const f32,
                        bsnap.keep_lens_dev.as_ptr() as *const i32,
                        b_len as i32,
                        k_steps as i32,
                        (QWEN4_BATCH_SPEC_MAX_K - 1) as i32,
                        ple_step_elems as i32,
                        st,
                    )
                })?;
                bsnap.verify_argmax.copy_to_host_async(
                    &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                    &self.stream,
                )?;
                bsnap.keep_lens_dev.copy_to_host_async(
                    &mut bsnap.keep_lens_pinned.as_mut_slice()[..b_len * 4],
                    &self.stream,
                )?;
            }
            // Single sync covers verify + on-device accept + GDN/PLE commits!
            self.stream.sync()?;
            let t_verify_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
            let t_s2 = std::time::Instant::now();
            let target_i32: Vec<i32> = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.sample_out_pinned.as_ptr() as *const i32,
                    total_rows,
                )
            }
            .to_vec();
            let keep_lens_h: Vec<i32> = {
                let bsnap = self.batch_spec.as_ref().unwrap();
                unsafe {
                    std::slice::from_raw_parts(bsnap.keep_lens_pinned.as_ptr() as *const i32, b_len)
                }
                .to_vec()
            };
            let mut results = Vec::with_capacity(b_len);
            for (bi, s) in slots.iter_mut().enumerate() {
                let base = bi * k_steps;
                let keep_len = (keep_lens_h[bi] as usize).clamp(1, k_steps);
                let mut accepted = Vec::with_capacity(keep_len);
                for i in 0..keep_len {
                    accepted.push(target_i32[base + i].max(0) as u32);
                }
                let verified_block = flat_tokens[base..base + k_steps].to_vec();
                s.pos = pos0s[bi] + keep_len;
                if keep_len < k_steps {
                    s.ple_prev_tokens = if keep_len >= 2 {
                        [verified_block[keep_len - 2], verified_block[keep_len - 1]]
                    } else {
                        [prev_ple_ctxs[bi][1], verified_block[0]]
                    };
                }
                results.push(Qwen4SpecStepResult {
                    tokens: accepted,
                    pos0: pos0s[bi],
                    prev_ple_ctx: prev_ple_ctxs[bi],
                    verified_block,
                    n_committed: keep_len,
                });
            }
            (t_verify_ms, t_s2, keep_lens_h, results)
        } else {
            // Legacy host-side acceptance path (default for A/B).
            self.batch_spec
                .as_ref()
                .unwrap()
                .verify_argmax
                .copy_to_host_async(
                    &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                    &self.stream,
                )?;
            self.stream.sync()?;
            let target_i32: Vec<i32> = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.sample_out_pinned.as_ptr() as *const i32,
                    total_rows,
                )
            }
            .to_vec();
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
            {
                let bsnap = self.batch_spec.as_mut().unwrap();
                let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
                unsafe {
                    let kl_p = std::slice::from_raw_parts_mut(
                        bsnap.keep_lens_pinned.as_mut_ptr() as *mut i32,
                        b_len,
                    );
                    kl_p.copy_from_slice(&keep_lens_h);
                }
                bsnap.keep_lens_dev.copy_from_host_async(
                    &bsnap.keep_lens_pinned.as_slice()[..b_len * 4],
                    &self.stream,
                )?;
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
            (t_verify_ms, t_s2, keep_lens_h, results)
        };

        // 7. Commit ALL lanes' `keep_len` verified target taps into their DFlash2 5-layer KV rings
        //    in ONE batched 6-launch pass (reads fc & 5x wk/wv ONCE instead of B×!).
        {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            let df2 = self.dflash2.as_mut().unwrap();
            let start_idxs: Vec<usize> = (0..b_len).map(|bi| bi * k_steps).collect();
            let counts: Vec<usize> = keep_lens_h.iter().map(|&k| k as usize).collect();
            let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                slots.iter_mut().map(|s| &mut s.spec).collect();
            df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s, &backend)?;
            for (bi, spec) in spec_refs.iter_mut().enumerate() {
                let keep_len = counts[bi];
                df2.on_rollback(spec, pos0s[bi] + keep_len);
                df2.total_steps += 1;
                df2.total_accepted_tokens += keep_len as u64;
            }
        }
        if prof_b {
            self.stream.sync()?;
            let t_commit_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let tot_acc: i32 = keep_lens_h.iter().sum();
            // Paired counts for valid scored lanes only. Lookup has no confidence.
            let summary =
                ShadowBatchSummary::from_batch(b_len, &gpu_indices, &shadow, &keep_lens_h);
            if summary.all_gpu_invalid {
                tracing::warn!(
                    b_len,
                    n_drafts,
                    invalid = summary.invalid,
                    df2_batch_conf = self.df2_batch_conf,
                    "qwen4 batch shadow confidence: all GPU lanes produced invalid/out-of-range scores (expected len==n_drafts in 0.0..=1.0)"
                );
            }
            eprintln!(
                "[qwen4-shadow] B={b_len} drafts={n_drafts} lookup={} invalid={} scored={} proposed={} accepted={} omitted_accepted={} retention={:.1}%{}",
                summary.lookup,
                summary.invalid,
                summary.scored,
                summary.proposed,
                summary.accepted,
                summary.omitted_accepted,
                summary.retention_pct(),
                if summary.all_gpu_invalid {
                    " WARNING=all_gpu_scores_invalid"
                } else {
                    ""
                }
            );
            eprintln!(
                "[qwen4-bspec] B={b_len} K={k_steps} acc={tot_acc}/{total_rows} | draft={t_draft_ms:.2}ms verify={t_verify_ms:.2}ms commit+taps={t_commit_ms:.2}ms tot={:.2}ms",
                t_draft_ms + t_verify_ms + t_commit_ms
            );
        }

        Ok(results)
    }

    /// Packed nonuniform-lane speculative verify (13..=16 lanes, at most 24 rows,
    /// one draft maximum per selected lane). Opt-in via `BARBATOS_QWEN4_PACKED_VERIFY=1`.
    #[cfg(target_os = "linux")]
    fn speculative_packed_batch_step_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        anchors: &[u32],
        histories: &[&[u32]],
        samplings: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<Qwen4SpecStepResult>> {
        use super::packed_verify::layout::pack_layout;
        use super::packed_verify::select_packed_draft_lanes;
        use super::packed_verify::staging::{
            packed_lane_descs, packed_row_start_len, BarbatosPackedLaneDesc,
        };

        let b_len = slots.len();
        let pos0s: Vec<usize> = slots.iter().map(|s| s.pos).collect();
        let prev_ple_ctxs: Vec<[u32; 2]> = slots.iter().map(|s| s.ple_prev_tokens).collect();
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let df2_ref = self.dflash2.as_ref().unwrap();

        // Per-lane eligibility: can this lane verify at least one draft without
        // overflowing its context, and is the DFlash2 tap ring ready?
        let mut eligible = vec![false; b_len];
        for (bi, s) in slots.iter().enumerate() {
            eligible[bi] = s
                .pos
                .checked_add(2)
                .map_or(false, |end| end <= s.max_ctx && end <= max_supported_ctx)
                && df2_ref.can_draft(&s.spec, s.pos);
        }

        // Prompt-lookup check (request one draft) on eligible lanes only.
        static PACKED_DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup = !*PACKED_DISABLE_LOOKUP
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        let mut lookup_hit = vec![false; b_len];
        let mut lookup_token: Vec<Option<u32>> = vec![None; b_len];
        if allow_lookup {
            for bi in 0..b_len {
                if eligible[bi] {
                    if let Some(lkp) = Self::prompt_lookup_draft(histories[bi], anchors[bi], 1) {
                        if lkp.len() == 1 {
                            lookup_hit[bi] = true;
                            lookup_token[bi] = Some(lkp[0]);
                        }
                    }
                }
            }
        }

        let ema: Vec<f32> = slots
            .iter()
            .map(|s| self.packed_slot_ema.get(&s.slot_uid).copied().unwrap_or(0.75))
            .collect();
        let depths = select_packed_draft_lanes(b_len, &eligible, &lookup_hit, &ema);
        let total_snaps: usize = depths.iter().map(|&d| d as usize).sum();
        if total_snaps == 0 {
            // No lane can draft: fall back cleanly to ordinary 1-token batch decode.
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

        // Attribute this step to the packed GPU-drafted lanes.
        let mut drafts_opt: Vec<Option<u32>> = vec![None; b_len];
        let mut gpu_indices: Vec<usize> = Vec::new();
        for bi in 0..b_len {
            if depths[bi] == 1 {
                if lookup_hit[bi] {
                    drafts_opt[bi] = lookup_token[bi];
                } else {
                    gpu_indices.push(bi);
                }
            }
            self.last_batch_gpu_mask[bi] = depths[bi] == 1 && !lookup_hit[bi];
        }
        self.last_batch_eff_drafts = 1;

        // 1. Draft exactly ONE token for GPU lanes only (lookup lanes already have theirs).
        let t_s0 = std::time::Instant::now();
        static PACKED_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_b = *PACKED_PROF
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_BATCH_PROF").as_deref() == Ok("1"));
        if !gpu_indices.is_empty() {
            let backend = Qwen4DraftBackend::gpu(&self.weights, &self.stream);
            let df2 = self.dflash2.as_mut().unwrap();
            if gpu_indices.len() == 1 {
                let bi = gpu_indices[0];
                let (d_ids, _scores) = df2.draft_single(
                    &mut slots[bi].spec,
                    anchors[bi],
                    pos0s[bi],
                    1,
                    &backend,
                )?;
                if d_ids.len() != 1 {
                    bail!(
                        "DFlash2 packed lane {bi}: expected 1 proposal, got {}",
                        d_ids.len()
                    );
                }
                drafts_opt[bi] = Some(d_ids[0]);
            } else {
                let gpu_anchors: Vec<u32> = gpu_indices.iter().map(|&bi| anchors[bi]).collect();
                let gpu_pos0s: Vec<usize> = gpu_indices.iter().map(|&bi| pos0s[bi]).collect();
                let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                    Vec::with_capacity(gpu_indices.len());
                for (bi, s) in slots.iter_mut().enumerate() {
                    if depths[bi] == 1 && !lookup_hit[bi] {
                        spec_refs.push(&mut s.spec);
                    }
                }
                let batch_drafts =
                    df2.draft_batch(&mut spec_refs, &gpu_anchors, &gpu_pos0s, 1, &backend)?;
                if batch_drafts.len() != gpu_indices.len() {
                    bail!(
                        "DFlash2 packed returned {} lanes for {} inputs",
                        batch_drafts.len(),
                        gpu_indices.len()
                    );
                }
                for (&bi, (d_ids, _scores)) in gpu_indices.iter().zip(batch_drafts.into_iter()) {
                    if d_ids.len() != 1 {
                        bail!(
                            "DFlash2 packed lane {bi}: expected 1 proposal, got {}",
                            d_ids.len()
                        );
                    }
                    drafts_opt[bi] = Some(d_ids[0]);
                }
            }
        }

        // 2. Build validated compact packed row layout: anchor + at most 1 draft per lane.
        let pos0s_u32: Vec<u32> = pos0s.iter().map(|&p| p as u32).collect();
        let layout = pack_layout(&depths, &pos0s_u32)
            .map_err(|e| anyhow::anyhow!("pack_layout failed: {e}"))?;
        let total_rows = layout.rows();
        debug_assert_eq!(layout.snaps(), total_snaps);
        let lane_descs: Vec<BarbatosPackedLaneDesc> = packed_lane_descs(&layout);
        let row_start_len: Vec<i32> = packed_row_start_len(&layout);
        let pos0s_i32: Vec<i32> = pos0s.iter().map(|&p| p as i32).collect();

        let mut flat_tokens: Vec<u32> = Vec::with_capacity(total_rows);
        for (bi, lp) in layout.lanes().iter().enumerate() {
            if lp.depth > 1 {
                bail!("packed selector produced unsupported depth {}", lp.depth);
            }
            flat_tokens.push(anchors[bi]);
            if lp.depth == 1 {
                let d = drafts_opt[bi]
                    .ok_or_else(|| anyhow::anyhow!("missing packed draft for lane {bi}"))?;
                flat_tokens.push(d);
            }
        }
        if flat_tokens.len() != total_rows {
            bail!(
                "packed flat_tokens length {} != total_rows {total_rows}",
                flat_tokens.len()
            );
        }
        self.validate_tokens(&flat_tokens, false)?;
        let t_draft_ms = t_s0.elapsed().as_secs_f64() * 1000.0;
        let t_s1 = std::time::Instant::now();

        if total_rows > self.max_exec_rows || !self.scratch.supports_verify_rows(total_rows) {
            bail!(
                "Insufficient packed verification scratch for B={b_len} rows={total_rows}"
            );
        }

        // 3. Stage per-lane PLE row IDs and optional CPU token embeddings.
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = Vec::with_capacity(total_rows * 16);
            for (bi, s) in slots.iter_mut().enumerate() {
                let lp = &layout.lanes()[bi];
                let start = lp.anchor_row;
                let end = start + 1 + lp.depth;
                let r_ids = compute_ple_row_ids(
                    &flat_tokens[start..end],
                    &mut s.ple_prev_tokens,
                    s.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&r_ids);
            }
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&all_ids)?;
            } else {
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
        for (bi, s) in slots.iter_mut().enumerate() {
            let row_len = 1 + layout.lanes()[bi].depth;
            s.ensure_kv_writable_range(s.pos, s.pos + row_len, &self.stream)?;
            if n_lin_visits > s.gdn_conv.len()
                || n_lin_visits > s.gdn_ssm.len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[packed {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm.len(),
                    s.qsa_k.len()
                );
            }
        }

        // 4. Stage slot-agnostic PLE, GDN, and QSA pointer tables + per-row inputs.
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
                ptrs_p[p_idx] = s.gdn_ssm[lin_idx].as_ptr() as u64;
                p_idx += 1;
            }
        }
        let qsa_len = n_full_visits * total_rows;
        let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
        if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
            bail!(
                "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, total_rows={total_rows})",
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
            for (bi, s) in slots.iter().enumerate() {
                let entry = QsaBatchSlotGpu {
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
                for _ in 0..(1 + layout.lanes()[bi].depth) {
                    qsa_p[q_idx] = entry;
                    q_idx += 1;
                }
            }
        }
        let sp_bytes = total_rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let tok_p = std::slice::from_raw_parts_mut(
                self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            let pos_p = std::slice::from_raw_parts_mut(
                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                total_rows,
            );
            for (bi, lp) in layout.lanes().iter().enumerate() {
                let row_len = 1 + lp.depth;
                for r in 0..row_len {
                    let row = lp.anchor_row + r;
                    tok_p[row] = flat_tokens[row] as i32;
                    pos_p[row] = pos0s_i32[bi] + r as i32;
                    params_p[row] = Self::make_sample_param_gpu(
                        samplings[bi],
                        ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44),
                        true,
                    );
                }
            }
        }
        let lane_bytes = b_len * std::mem::size_of::<BarbatosPackedLaneDesc>();
        if self.scratch.packed_lanes_pinned.bytes() < lane_bytes
            || self.scratch.packed_lanes_dev.bytes() < lane_bytes
        {
            bail!(
                "packed_lanes staging overflow: need {lane_bytes} B (B={b_len})"
            );
        }
        unsafe {
            let dst = std::slice::from_raw_parts_mut(
                self.scratch.packed_lanes_pinned.as_mut_ptr() as *mut BarbatosPackedLaneDesc,
                b_len,
            );
            dst.copy_from_slice(&lane_descs);
        }
        let rsl_bytes = total_rows * 4;
        if self.scratch.packed_row_start_len_pinned.bytes() < rsl_bytes
            || self.scratch.packed_row_start_len_dev.bytes() < rsl_bytes
        {
            bail!(
                "packed_row_start_len staging overflow: need {rsl_bytes} B (rows={total_rows})"
            );
        }
        unsafe {
            let dst = std::slice::from_raw_parts_mut(
                self.scratch.packed_row_start_len_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            dst.copy_from_slice(&row_start_len);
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
        self.scratch.tok_ids.copy_from_host_async(
            &self.scratch.tok_ids_pinned.as_slice()[..total_rows * 4],
            &self.stream,
        )?;
        self.scratch.d_pos_batch.copy_from_host_async(
            &self.scratch.d_pos_pinned.as_slice()[..total_rows * 4],
            &self.stream,
        )?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.scratch.packed_lanes_dev.copy_from_host_async(
            &self.scratch.packed_lanes_pinned.as_slice()[..lane_bytes],
            &self.stream,
        )?;
        self.scratch.packed_row_start_len_dev.copy_from_host_async(
            &self.scratch.packed_row_start_len_pinned.as_slice()[..rsl_bytes],
            &self.stream,
        )?;
        self.last_batch_ptrs_key.1.clear();
        self.stage_penalties_for_packed_slots(slots, samplings, &lane_descs, total_rows)?;

        // 5. Launch (or capture once) ONE packed verify CUDA Graph keyed by
        //    `(cfg_key, b_len, total_rows, total_snaps)`.
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        let graph_key = (
            self.graph_config_key_with_overlay(true, overlay),
            b_len,
            total_rows,
            total_snaps,
        );
        let use_graph =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        let shape = GraphShape::new(GraphBank::Verify, b_len, total_rows, true);
        let mut ran_via_graph = false;
        if use_graph {
            if let Some(graph) = self.packed_spec_graphs.get(&graph_key) {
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
                            total_rows,
                            total_snaps,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping packed spec verify CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self.forward_chunk_inner(
                        Qwen4SlotTarget::PackedSpec {
                            slots: &mut *slots,
                            total_rows,
                            total_snaps,
                        },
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
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let before_insert = self.packed_spec_graphs.len().saturating_add(1);
                            evict_one_prefer_pred(
                                &mut self.packed_spec_graphs,
                                QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE,
                                |_| false,
                            );
                            exec.launch(&self.stream)?;
                            self.packed_spec_graphs.insert(graph_key, exec);
                            self.graph_probe.filled(
                                shape,
                                measurement,
                                before_insert.saturating_sub(self.packed_spec_graphs.len()),
                            );
                            self.batch_graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.evict_executor_graphs_for_vram();
                            tracing::warn!(
                                b_len,
                                total_rows,
                                total_snaps,
                                evicted,
                                error = %e,
                                "packed spec verify CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            self.forward_chunk_inner(
                Qwen4SlotTarget::PackedSpec {
                    slots: &mut *slots,
                    total_rows,
                    total_snaps,
                },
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

        // 6. On-device packed accept + GDN SSM/conv + PLE conv commit, ONE sync.
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let descs_ptr = self.scratch.packed_lanes_dev.as_ptr() as *const BarbatosPackedLaneDesc;
        let n_lin_active: usize;
        {
            let bsnap = self.batch_spec.as_mut().unwrap();
            n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
            let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
            let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
            check(unsafe {
                ffi::barbatos_qwen4_spec_accept_packed_i32(
                    self.scratch.tok_ids.as_ptr() as *const i32,
                    bsnap.verify_argmax.as_ptr() as *const i32,
                    bsnap.keep_lens_dev.as_mut_ptr() as *mut i32,
                    descs_ptr,
                    b_len as i32,
                    total_rows as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_packed_all_f32(
                    ssm_ptrs_all,
                    bsnap.gdn_log_all.as_ptr() as *const f32,
                    bsnap.keep_lens_dev.as_ptr() as *const i32,
                    descs_ptr,
                    n_lin_active as i32,
                    b_len as i32,
                    total_rows as i32,
                    g.ssm_key_heads as i32,
                    g.ssm_val_heads as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_commit_packed_all_f32(
                    conv_ptrs_all,
                    bsnap.gdn_conv_snaps_all.as_ptr() as *const f32,
                    bsnap.keep_lens_dev.as_ptr() as *const i32,
                    descs_ptr,
                    n_lin_active as i32,
                    b_len as i32,
                    total_snaps as i32,
                    bsnap.conv_step_elems as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_ple_conv_commit_packed_f32(
                    self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                    bsnap.ple_conv_snaps.as_ptr() as *const f32,
                    bsnap.keep_lens_dev.as_ptr() as *const i32,
                    descs_ptr,
                    b_len as i32,
                    (QWEN4_BATCH_SPEC_MAX_K - 1) as i32,
                    ple_step_elems as i32,
                    st,
                )
            })?;
            bsnap.verify_argmax.copy_to_host_async(
                &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                &self.stream,
            )?;
            bsnap.keep_lens_dev.copy_to_host_async(
                &mut bsnap.keep_lens_pinned.as_mut_slice()[..b_len * 4],
                &self.stream,
            )?;
        }
        self.stream.sync()?;
        let t_verify_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
        let t_s2 = std::time::Instant::now();
        let target_i32: Vec<i32> = unsafe {
            std::slice::from_raw_parts(
                self.scratch.sample_out_pinned.as_ptr() as *const i32,
                total_rows,
            )
        }
        .to_vec();
        let keep_lens_h: Vec<i32> = {
            let bsnap = self.batch_spec.as_ref().unwrap();
            unsafe {
                std::slice::from_raw_parts(bsnap.keep_lens_pinned.as_ptr() as *const i32, b_len)
            }
            .to_vec()
        };

        // 7. Reconstruct per-lane results and update slot state.
        let mut results = Vec::with_capacity(b_len);
        let mut keep_lens_usize: Vec<usize> = Vec::with_capacity(b_len);
        for (bi, s) in slots.iter_mut().enumerate() {
            let lp = &layout.lanes()[bi];
            let row_len = 1 + lp.depth;
            let keep_len = (keep_lens_h[bi] as usize).clamp(1, row_len);
            let start = lp.anchor_row;
            let mut accepted = Vec::with_capacity(keep_len);
            for i in 0..keep_len {
                accepted.push(target_i32[start + i].max(0) as u32);
            }
            let verified_block = flat_tokens[start..start + row_len].to_vec();
            s.pos = pos0s[bi] + keep_len;
            if keep_len < row_len {
                s.ple_prev_tokens = if keep_len >= 2 {
                    [verified_block[keep_len - 2], verified_block[keep_len - 1]]
                } else {
                    [prev_ple_ctxs[bi][1], verified_block[0]]
                };
            }
            keep_lens_usize.push(keep_len);
            results.push(Qwen4SpecStepResult {
                tokens: accepted,
                pos0: pos0s[bi],
                prev_ple_ctx: prev_ple_ctxs[bi],
                verified_block,
                n_committed: keep_len,
            });
        }

        // EMA update for lanes that actually drafted (bounded cache <= 256 entries).
        for (bi, s) in slots.iter().enumerate() {
            if depths[bi] == 1 {
                let prev = if ema[bi].is_nan() { 0.75 } else { ema[bi] };
                let accepted_draft = if keep_lens_usize[bi] > 1 { 1.0f32 } else { 0.0f32 };
                let next_ema = 0.7f32 * prev + 0.3f32 * accepted_draft;
                let uid = s.slot_uid;
                if !self.packed_slot_ema.contains_key(&uid) && self.packed_slot_ema.len() >= 256 {
                    self.packed_slot_ema.clear();
                }
                self.packed_slot_ema.insert(uid, next_ema);
            }
        }

        // 8. Commit DFlash2 taps for the kept prefix and roll back the drafter state.
        {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            let df2 = self.dflash2.as_mut().unwrap();
            let start_idxs: Vec<usize> = layout.lanes().iter().map(|lp| lp.anchor_row).collect();
            let counts: Vec<usize> = keep_lens_usize.clone();
            let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                slots.iter_mut().map(|s| &mut s.spec).collect();
            df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s, &backend)?;
            for (bi, spec) in spec_refs.iter_mut().enumerate() {
                let keep_len = counts[bi];
                df2.on_rollback(spec, pos0s[bi] + keep_len);
                df2.total_steps += 1;
                df2.total_accepted_tokens += keep_len as u64;
            }
        }
        if prof_b {
            self.stream.sync()?;
            let t_commit_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let tot_acc: usize = keep_lens_usize.iter().sum();
            let drafted = depths.iter().filter(|&&d| d == 1).count();
            let lookup_drafted = drafted.saturating_sub(gpu_indices.len());
            eprintln!(
                "[qwen4-packed] B={b_len} rows={total_rows} snaps={total_snaps} lookup={lookup_drafted} gpu={} acc={tot_acc}/{total_rows} | draft={t_draft_ms:.2}ms verify={t_verify_ms:.2}ms commit+taps={t_commit_ms:.2}ms tot={:.2}ms",
                gpu_indices.len(),
                t_draft_ms + t_verify_ms + t_commit_ms
            );
        }

        Ok(results)
    }
}

/// Apply the proposed batch confidence prefix rule (`df2_batch_conf`, matching the
/// single-lane `df2_draft_conf` prefix rule) in shadow mode without changing any
/// verification input. Scores must be probabilities in `0.0..=1.0` of length `requested`.
fn shadow_draft_keep(scores: &[f32], requested: usize, threshold: f32) -> Option<usize> {
    if requested == 0
        || scores.len() != requested
        || !(0.0..=1.0).contains(&threshold)
        || !scores.iter().all(|s| (0.0..=1.0).contains(s))
    {
        return None;
    }
    let mut keep = 1;
    for &score in &scores[1..] {
        if score < threshold {
            break;
        }
        keep += 1;
    }
    Some(keep)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShadowBatchSummary {
    lookup: usize,
    invalid: usize,
    scored: usize,
    proposed: usize,
    accepted: usize,
    omitted_accepted: usize,
    all_gpu_invalid: bool,
}

impl ShadowBatchSummary {
    fn from_batch(
        b_len: usize,
        gpu_indices: &[usize],
        shadow: &[Option<usize>],
        keep_lens_h: &[i32],
    ) -> Self {
        let (mut scored, mut proposed, mut accepted, mut omitted_accepted) = (0, 0, 0, 0);
        for &bi in gpu_indices {
            if let Some(keep) = shadow.get(bi).copied().flatten() {
                // `keep_lens_h[bi]` includes the anchor token; subtract 1 for accepted drafts only.
                let actual = (keep_lens_h[bi] as usize).saturating_sub(1);
                scored += 1;
                proposed += keep;
                accepted += actual;
                omitted_accepted += actual.saturating_sub(keep);
            }
        }
        let lookup = b_len.saturating_sub(gpu_indices.len());
        let invalid = gpu_indices.len().saturating_sub(scored);
        let all_gpu_invalid = !gpu_indices.is_empty() && scored == 0;
        Self {
            lookup,
            invalid,
            scored,
            proposed,
            accepted,
            omitted_accepted,
            all_gpu_invalid,
        }
    }

    fn retention_pct(&self) -> f64 {
        if self.accepted == 0 {
            100.0
        } else {
            let retained = self.accepted.saturating_sub(self.omitted_accepted);
            (retained as f64) * 100.0 / (self.accepted as f64)
        }
    }
}

/// Compute common-width batch draft count from per-lane confidence proposals.
///
/// Only reduces `requested` when EVERY lane in `0..b_len` was GPU-drafted
/// (`gpu_count == b_len`) and produced a valid `Some(keep)` score. Lookup lanes
/// have no confidence score and typically high acceptance, so mixed batches keep
/// the full `requested` width.
fn common_width_trimmed_drafts(
    shadow: &[Option<usize>],
    b_len: usize,
    gpu_count: usize,
    requested: usize,
) -> usize {
    if requested <= 1 || b_len == 0 || gpu_count != b_len || shadow.len() < b_len {
        return requested;
    }
    let mut max_keep = 1usize;
    for &opt in &shadow[..b_len] {
        match opt {
            Some(k) => max_keep = max_keep.max(k),
            None => return requested,
        }
    }
    max_keep.clamp(1, requested)
}

#[cfg(test)]
mod bm_draft_tests {
    use super::{common_width_trimmed_drafts, shadow_draft_keep, ShadowBatchSummary};

    #[test]
    fn bm_common_width_trimming_rules() {
        // All 3 GPU lanes agree on <=2 drafts -> trims 3 -> 2.
        assert_eq!(
            common_width_trimmed_drafts(&[Some(1), Some(2), Some(1)], 3, 3, 3),
            2
        );
        // All 3 GPU lanes want only 1 draft -> trims 3 -> 1.
        assert_eq!(
            common_width_trimmed_drafts(&[Some(1), Some(1), Some(1)], 3, 3, 3),
            1
        );
        // One lane wants full 3 drafts -> preserves 3.
        assert_eq!(
            common_width_trimmed_drafts(&[Some(1), Some(3), Some(1)], 3, 3, 3),
            3
        );
        // Mixed lookup lane (gpu_count < b_len) -> never trims.
        assert_eq!(
            common_width_trimmed_drafts(&[None, Some(1), Some(1)], 3, 2, 3),
            3
        );
        // Invalid score on one GPU lane -> never trims.
        assert_eq!(
            common_width_trimmed_drafts(&[Some(1), None, Some(1)], 3, 3, 3),
            3
        );
    }

    #[test]
    fn bm_draft_keep() {
        assert_eq!(shadow_draft_keep(&[0.99, 0.72, 0.10], 3, 0.70), Some(2));
        assert_eq!(shadow_draft_keep(&[f32::NAN, 0.5], 2, 0.1), None);
        assert_eq!(shadow_draft_keep(&[0.0, 0.7, 0.0], 3, 0.7), Some(2));
        assert_eq!(shadow_draft_keep(&[0.1, 0.1], 2, 0.0), Some(2));
        assert_eq!(shadow_draft_keep(&[0.1, 0.1], 2, 0.7), Some(1));
        assert_eq!(shadow_draft_keep(&[], 0, 0.7), None);
        assert_eq!(shadow_draft_keep(&[0.8], 2, 0.7), None);
        assert_eq!(shadow_draft_keep(&[0.8], 1, f32::NAN), None);
        assert_eq!(shadow_draft_keep(&[1.1], 1, 0.7), None);
        assert_eq!(shadow_draft_keep(&[-0.5, 0.8], 2, 0.7), None);
    }

    #[test]
    fn bm_shadow_summary_tracks_lookup_retention_and_all_invalid_anomaly() {
        // 4 lanes: lane 0 = lookup, lane 1 = scored (proposed 2, keep_len 4 -> 3 accepted drafts -> 1 omitted),
        // lane 2 = scored (proposed 3, keep_len 2 -> 1 accepted draft -> 0 omitted), lane 3 = invalid score.
        let gpu_indices = [1, 2, 3];
        let shadow = [None, Some(2), Some(3), None, None, None];
        let keep_lens_h = [4, 4, 2, 3];
        let s = ShadowBatchSummary::from_batch(4, &gpu_indices, &shadow, &keep_lens_h);
        assert_eq!(s.lookup, 1);
        assert_eq!(s.invalid, 1);
        assert_eq!(s.scored, 2);
        assert_eq!(s.proposed, 5);
        assert_eq!(s.accepted, 4);
        assert_eq!(s.omitted_accepted, 1);
        assert!(!s.all_gpu_invalid);
        assert!((s.retention_pct() - 75.0).abs() < 1e-6);

        // All GPU lanes invalid (e.g. if drafter emitted log-probs/logits) must flag anomaly.
        let bad_shadow = [None, None, None, None, None, None];
        let bad = ShadowBatchSummary::from_batch(3, &[0, 2], &bad_shadow, &[3, 4, 2]);
        assert_eq!(bad.lookup, 1);
        assert_eq!(bad.invalid, 2);
        assert_eq!(bad.scored, 0);
        assert!(bad.all_gpu_invalid);

        // Pure lookup batch (no GPU lanes) is NOT an anomaly.
        let lookup_only = ShadowBatchSummary::from_batch(2, &[], &bad_shadow, &[4, 4]);
        assert_eq!(lookup_only.lookup, 2);
        assert_eq!(lookup_only.invalid, 0);
        assert!(!lookup_only.all_gpu_invalid);
    }
}
