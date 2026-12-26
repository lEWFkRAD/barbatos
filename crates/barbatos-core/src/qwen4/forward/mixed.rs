//! Piggyback mixed prefill + decode scheduling & CUDA-Graphed bucketed mixed execution.

use anyhow::{bail, Result};
use barbatos_cuda_sys::CudaGraphExec;

use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};

use super::super::graphs::{
    cuda_free_vram_bytes, graph_capture_min_free_bytes, has_free_vram_bytes, needs_batch_lane_grow,
    qwen4_graphs_enabled, QWEN4_MAX_MIXED_GRAPH_CACHE,
};
use super::super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::super::scratch::compute_ple_row_ids;
use super::super::slot::{
    QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP,
};
use super::super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::super::{Qwen4Executor, QWEN4_MAX_BATCH_DECODE, QWEN4_QSA_MAX_IDX_BLOCKS};
use super::ForwardChunkOpts;

/// Returns `true` when `(p_len, b_len)` lands in one of the aligned bucketed piggyback
/// shapes (`M = P + B ∈ {128, 256, 512}`, with `p_len > 8` so prefill takes the 2-stage QSA path).
#[inline]
pub(crate) fn is_graphed_piggyback_bucket(p_len: usize, b_len: usize) -> bool {
    p_len > 8 && b_len >= 1 && matches!(p_len.saturating_add(b_len), 128 | 256 | 512)
}

/// Classify QSA prefill regime for a CUDA-Graphed bucketed piggyback step:
/// - `Some(0)`: exact causal prefill (`pos_start + p_len <= budget` or `max_n_blocks <= keep_blocks`)
/// - `Some(1)`: single-wave sparse prefill (`pos_start + p_len > budget`, fits inside `split_scratch_bytes`)
/// - `None`: multi-wave ultra-long context or unsupported shape -> fail-closed eager fallback!
pub(crate) fn classify_mixed_qsa_regime(
    pos_start: usize,
    p_len: usize,
    budget: usize,
    split_scratch_bytes: usize,
) -> Option<u8> {
    const QSA_PREFILL_OFF_SEL_CNT: usize = 2048 * 512 * 4;
    const OFF_WORK: usize = (QSA_PREFILL_OFF_SEL_CNT + 2048 * 4 + 4095) & !4095;
    if p_len <= 8 || p_len > 2048 || budget < 8 {
        return None;
    }
    let max_seq = pos_start.checked_add(p_len)?;
    let keep_blocks = ((budget / 2) >> 2).min(512);
    let max_n_blocks = max_seq.saturating_sub(budget / 2) / 4;
    if max_seq <= budget || max_n_blocks <= keep_blocks {
        Some(0)
    } else {
        let avail_bytes = split_scratch_bytes.saturating_sub(OFF_WORK);
        let hist_aligned = (p_len * 256 * 4 + 4095) & !4095;
        let score_bytes = p_len.checked_mul(max_n_blocks)?.checked_mul(2)?;
        if hist_aligned.checked_add(score_bytes)? <= avail_bytes {
            Some(1)
        } else {
            None
        }
    }
}

impl Qwen4Executor {
    /// Piggyback mixed prefill + decode step in ONE shared forward pass!
    /// Executes `prefill_tokens` (`P >= 1` rows) on `prefill_slot` AND `decode_tokens` (`B` rows,
    /// `1 <= B <= QWEN4_MAX_BATCH_DECODE`) on `decode_slots` simultaneously so all 40 layers of
    /// dense projections, Hyper-Connections, and NVFP4 MoE weights are read ONCE for both.
    /// Computes `lm_head` + penalties + GPU top-k/top-p sampling ONLY for the `B` decode rows.
    pub fn forward_mixed_prefill_decode_sampled(
        &mut self,
        prefill_slot: &mut Qwen4SlotStateGpu,
        prefill_tokens: &[u32],
        decode_slots: &mut [&mut Qwen4SlotStateGpu],
        decode_tokens: &[u32],
        decode_sampling: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<u32>> {
        let p_len = prefill_tokens.len();
        let b_len = decode_slots.len();
        if p_len == 0 {
            bail!("forward_mixed_prefill_decode_sampled requires prefill_tokens.len() >= 1");
        }
        if b_len == 0
            || b_len != decode_tokens.len()
            || b_len != decode_sampling.len()
            || b_len > QWEN4_MAX_BATCH_DECODE
        {
            bail!(
                "forward_mixed_prefill_decode_sampled invalid decode lengths: slots={b_len} tokens={} sampling={} (max={QWEN4_MAX_BATCH_DECODE})",
                decode_tokens.len(),
                decode_sampling.len()
            );
        }
        if p_len + b_len > self.max_exec_rows {
            bail!(
                "forward_mixed_prefill_decode_sampled rows {} + {} > max_exec_rows {}",
                p_len,
                b_len,
                self.max_exec_rows
            );
        }
        self.validate_tokens(prefill_tokens, false)?;
        self.validate_tokens(decode_tokens, false)?;
        if self.last_spec_slot_uid == Some(prefill_slot.slot_uid)
            || decode_slots
                .iter()
                .any(|s| self.last_spec_slot_uid == Some(s.slot_uid))
        {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0s: Vec<i32> = decode_slots.iter().map(|s| s.pos as i32).collect();

        // Stage GPU sampling params & repetition/presence penalties for the B decode lanes.
        let sp_bytes = b_len * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                b_len,
            );
            for bi in 0..b_len {
                params_p[bi] = Self::make_sample_param_gpu(
                    decode_sampling[bi],
                    (pos0s[bi] as u64) ^ ((bi as u64) << 32),
                    true,
                );
            }
        }
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_batch_slots(decode_slots, decode_sampling, 1)?;

        let mut all_tokens = Vec::with_capacity(p_len + b_len);
        all_tokens.extend_from_slice(prefill_tokens);
        all_tokens.extend_from_slice(decode_tokens);

        let allow_piggyback_df2 = super::super::runtime_config::global().piggyback_df2;
        let capture_decode_df2 = allow_piggyback_df2
            && b_len <= self.df2_max_batch
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some();

        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, n_full_visits) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        let qsa_regime_opt = classify_mixed_qsa_regime(
            prefill_slot.pos,
            p_len,
            self.weights.geometry.indexer_budget,
            self.scratch.qsa_split_buf.bytes(),
        );
        let ple_idx = self.ple_layer_idx()?;
        let can_graph_piggyback = cfg!(target_os = "linux")
            && super::super::qwen4_graph_piggyback_enabled()
            && qwen4_graphs_enabled()
            && barbatos_cuda_sys::backend_caps().supports_graphs
            && is_graphed_piggyback_bucket(p_len, b_len)
            && qsa_regime_opt.is_some()
            && self.weights.token_embd.is_some()
            && (ple_idx.is_none() || self.weights.ple_table_gpu.is_some())
            && self.weights.geometry.n_head == 16
            && self.weights.geometry.n_head_kv == 2
            && self.weights.geometry.head_dim == 256
            && prefill_slot.kv_quant == self.kv_quant
            && decode_slots.iter().all(|s| s.kv_quant == self.kv_quant)
            && (p_len + b_len) * 4 <= self.scratch.tok_ids_pinned.bytes()
            && (b_len + 1) * 4 <= self.scratch.d_pos_pinned.bytes()
            && n_lin_visits <= 64
            && n_full_visits <= 32;

        if can_graph_piggyback {
            let qsa_regime = qsa_regime_opt.unwrap();
            // Validate bounds & capacity up front before mutating slot PLE history or staging H2D.
            let p_end = prefill_slot
                .pos
                .checked_add(p_len)
                .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed prefill] pos overflow"))?;
            if p_end > prefill_slot.max_ctx || p_end > max_supported_ctx {
                bail!(
                    "Qwen4SlotStateGpu[mixed prefill] context overflow: pos={} + p={p_len} > max_ctx={} (limit={max_supported_ctx})",
                    prefill_slot.pos,
                    prefill_slot.max_ctx
                );
            }
            if n_lin_visits > prefill_slot.gdn_ssm_len()
                || n_lin_visits > prefill_slot.gdn_conv.len()
                || n_full_visits > prefill_slot.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[mixed prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    prefill_slot.gdn_ssm_len(),
                    prefill_slot.qsa_k.len()
                );
            }
            for (bi, s) in decode_slots.iter().enumerate() {
                if s.slot_uid == prefill_slot.slot_uid {
                    bail!("Qwen4 mixed target aliases prefill slot with decode slot {bi}");
                }
                let end = s.pos.checked_add(1).ok_or_else(|| {
                    anyhow::anyhow!("Qwen4SlotStateGpu[mixed decode {bi}] pos overflow")
                })?;
                if end > s.max_ctx || end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed decode {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                        s.pos,
                        s.max_ctx
                    );
                }
                if n_lin_visits > s.gdn_ssm_len()
                    || n_lin_visits > s.gdn_conv.len()
                    || n_full_visits > s.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed decode {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        s.gdn_ssm_len(),
                        s.qsa_k.len()
                    );
                }
            }

            if needs_batch_lane_grow(b_len, self.scratch.batch_lanes) {
                self.scratch
                    .ensure_batch_lanes(b_len, self.weights.geometry.n_vocab)?;
                self.batch_graphs.clear();
                self.batch_spec_graphs.clear();
                self.packed_spec_graphs.clear();
                self.mixed_graphs.clear();
            }
            prefill_slot.ensure_kv_writable_range(
                prefill_slot.pos,
                prefill_slot.pos + p_len,
                &self.stream,
            )?;
            for s in decode_slots.iter_mut() {
                s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
            }

            // Stage PLE row IDs via pinned memory.
            if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
                let mut all_ids = Vec::with_capacity((p_len + b_len) * 16);
                let p_ids = compute_ple_row_ids(
                    prefill_tokens,
                    &mut prefill_slot.ple_prev_tokens,
                    prefill_slot.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&p_ids);
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    let r_ids = compute_ple_row_ids(
                        &[decode_tokens[bi]],
                        &mut s.ple_prev_tokens,
                        s.eos_token_id,
                        ple_w,
                    );
                    all_ids.extend_from_slice(&r_ids);
                }
                self.stage_ple_row_ids(&all_ids)?;
            }

            // Stage token IDs + dynamic positions (decode slots in d_pos_pinned[..b_len], prefill pos at [b_len]).
            let total_rows = p_len + b_len;
            unsafe {
                let tok_p = std::slice::from_raw_parts_mut(
                    self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                    total_rows,
                );
                for (i, &t) in all_tokens.iter().enumerate() {
                    tok_p[i] = t as i32;
                }
                let pos_p = std::slice::from_raw_parts_mut(
                    self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                    b_len + 1,
                );
                pos_p[..b_len].copy_from_slice(&pos0s[..b_len]);
                pos_p[b_len] = prefill_slot.pos as i32;
            }
            self.scratch.tok_ids.copy_from_host_async(
                &self.scratch.tok_ids_pinned.as_slice()[..total_rows * 4],
                &self.stream,
            )?;
            self.scratch.d_pos_batch.copy_from_host_async(
                &self.scratch.d_pos_pinned.as_slice()[..b_len * 4],
                &self.stream,
            )?;
            self.scratch.d_pos.copy_from_host_async(
                &self.scratch.d_pos_pinned.as_slice()[b_len * 4..(b_len + 1) * 4],
                &self.stream,
            )?;

            // Stage prefill slot indirect pointer tables (<3 KiB pinned H2D).
            unsafe {
                *(self.scratch.prefill_ple_ptr_pinned.as_mut_ptr() as *mut u64) =
                    prefill_slot.ple_conv_hist.as_ptr() as u64;
                let gdn_p = std::slice::from_raw_parts_mut(
                    self.scratch.prefill_gdn_ptrs_pinned.as_mut_ptr() as *mut u64,
                    n_lin_visits * 2,
                );
                for lin_idx in 0..n_lin_visits {
                    gdn_p[lin_idx] = prefill_slot.gdn_conv[lin_idx].as_ptr() as u64;
                    gdn_p[n_lin_visits + lin_idx] = prefill_slot.gdn_ssm_visit_ptr(lin_idx) as u64;
                }
                let qsa_p = std::slice::from_raw_parts_mut(
                    self.scratch.prefill_qsa_ptrs_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                    n_full_visits,
                );
                for f_idx in 0..n_full_visits {
                    qsa_p[f_idx] = QsaBatchSlotGpu {
                        k_cache: prefill_slot.qsa_k[f_idx].as_ptr() as u64,
                        v_cache: prefill_slot.qsa_v[f_idx].as_ptr() as u64,
                        idx_k_raw_cache: prefill_slot.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                        idx_k_blk_cache: prefill_slot.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                        max_ctx: prefill_slot.max_ctx as i32,
                        pad: 0,
                        k_scl: prefill_slot
                            .qsa_k_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                        v_scl: prefill_slot
                            .qsa_v_scl
                            .get(f_idx)
                            .map(|b| b.as_ptr() as u64)
                            .unwrap_or(0),
                    };
                }
            }
            self.scratch.prefill_ple_ptr.copy_from_host_async(
                &self.scratch.prefill_ple_ptr_pinned.as_slice()[..8],
                &self.stream,
            )?;
            self.scratch.prefill_gdn_ptrs.copy_from_host_async(
                &self.scratch.prefill_gdn_ptrs_pinned.as_slice()[..n_lin_visits * 2 * 8],
                &self.stream,
            )?;
            self.scratch.prefill_qsa_ptrs.copy_from_host_async(
                &self.scratch.prefill_qsa_ptrs_pinned.as_slice()
                    [..n_full_visits * std::mem::size_of::<QsaBatchSlotGpu>()],
                &self.stream,
            )?;

            // Stage decode slot pointer tables (reusing cached Batch layout when unchanged!).
            let cur_uids: Vec<u64> = decode_slots.iter().map(|s| s.slot_uid).collect();
            let ptrs_dirty = !self
                .last_batch_ptrs_key
                .matches_batch(eff_passes, &cur_uids);
            if ptrs_dirty {
                self.last_batch_ptrs_key = super::super::BatchPtrsCacheKey::None;
                let ple_ptrs_p = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64,
                        b_len,
                    )
                };
                for (bi, s) in decode_slots.iter().enumerate() {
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
                    for s in decode_slots.iter() {
                        ptrs_p[p_idx] = s.gdn_conv[lin_idx].as_ptr() as u64;
                        p_idx += 1;
                    }
                }
                for lin_idx in 0..n_lin_visits {
                    for s in decode_slots.iter() {
                        ptrs_p[p_idx] = s.gdn_ssm_visit_ptr(lin_idx) as u64;
                        p_idx += 1;
                    }
                }
                let qsa_len = n_full_visits * b_len;
                let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
                if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
                    bail!(
                        "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, B={b_len})",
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
                    for s in decode_slots.iter() {
                        qsa_p[q_idx] = QsaBatchSlotGpu {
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
                        q_idx += 1;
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
                self.last_batch_ptrs_key = super::super::BatchPtrsCacheKey::Batch {
                    eff_passes,
                    slot_uids: cur_uids,
                };
            }

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            prefill_slot.last_loop_fp = cur_fp;
            for s in decode_slots.iter_mut() {
                s.last_loop_fp = cur_fp;
            }
            let graph_key = (
                self.graph_config_key_with_overlay(capture_decode_df2, overlay),
                p_len,
                b_len,
                qsa_regime,
            );
            let shape =
                GraphShape::new(GraphBank::Piggyback, p_len + b_len, b_len, qsa_regime != 0);
            let n_vocab = self.weights.geometry.n_vocab as i32;
            let mut ran_via_graph = false;
            if let Some(graph) = self.mixed_graphs.get_touch(&graph_key) {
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
                            p_len,
                            b_len,
                            qsa_regime,
                            evicted,
                            free_mib = cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                            min_free_mib = min_free / (1024 * 1024),
                            "skipping piggyback CUDA graph capture due to low free VRAM; running eager"
                        );
                    }
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    let st = self.stream.raw();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::Mixed {
                                prefill: prefill_slot,
                                prefill_rows: p_len,
                                decode_slots,
                            },
                            &all_tokens,
                            ForwardChunkOpts {
                                compute_last_logits: true,
                                use_dpos: true,
                                ple_preloaded: true,
                                capture_dflash_taps: capture_decode_df2,
                                overlay,
                                ..Default::default()
                            },
                        )
                        .and_then(|()| {
                            self.apply_penalties_and_sample_batch_logits(b_len as i32, n_vocab, st)
                        });
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let before_insert = self.mixed_graphs.len().saturating_add(1);
                            self.mixed_graphs
                                .evict_lru_for_insert(&graph_key, QWEN4_MAX_MIXED_GRAPH_CACHE);
                            exec.launch(&self.stream)?;
                            self.mixed_graphs.insert_mru(
                                graph_key,
                                exec,
                                QWEN4_MAX_MIXED_GRAPH_CACHE,
                            );
                            self.graph_probe.filled(
                                shape,
                                measurement,
                                before_insert.saturating_sub(self.mixed_graphs.len()),
                            );
                            self.batch_graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted = self.evict_executor_graphs_for_vram();
                            tracing::warn!(
                                p_len,
                                b_len,
                                qsa_regime,
                                evicted,
                                error = %e,
                                "piggyback CUDA graph instantiate failed; evicted graphs and falling back to eager"
                            );
                        }
                    }
                }
            }
            if !ran_via_graph {
                let st = self.stream.raw();
                self.forward_chunk_inner(
                    Qwen4SlotTarget::Mixed {
                        prefill: prefill_slot,
                        prefill_rows: p_len,
                        decode_slots,
                    },
                    &all_tokens,
                    ForwardChunkOpts {
                        compute_last_logits: true,
                        use_dpos: true,
                        ple_preloaded: true,
                        capture_dflash_taps: capture_decode_df2,
                        overlay,
                        ..Default::default()
                    },
                )?;
                self.apply_penalties_and_sample_batch_logits(b_len as i32, n_vocab, st)?;
            }
            prefill_slot.pos += p_len;
            for s in decode_slots.iter_mut() {
                s.pos += 1;
            }
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::Mixed {
                    prefill: prefill_slot,
                    prefill_rows: p_len,
                    decode_slots,
                },
                &all_tokens,
                ForwardChunkOpts {
                    compute_last_logits: true,
                    capture_dflash_taps: capture_decode_df2,
                    overlay,
                    ..Default::default()
                },
            )?;

            self.apply_penalties_and_sample_batch_logits(
                b_len as i32,
                self.weights.geometry.n_vocab as i32,
                self.stream.raw(),
            )?;
        }

        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let out_ids: Vec<i32> = unsafe {
            std::slice::from_raw_parts(self.scratch.sample_out_pinned.as_ptr() as *const i32, b_len)
        }
        .to_vec();

        // Keep active decode lanes' DFlash2 KV rings 100% hot across piggyback prefill chunks
        // via one async batched 6-launch tap commit (overlapping with CPU token delivery!),
        // while resetting the non-tail prefill slot (tail chunks handle their own tap capture).
        if self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some() {
            if let Some(ref mut df2_slot) = prefill_slot.spec.dflash2 {
                df2_slot.reset();
            }
            if capture_decode_df2 {
                let backend = Qwen4DraftBackend::stream_only(&self.stream);
                if let Some(ref mut df2) = self.dflash2 {
                    let start_idxs: Vec<usize> = (0..b_len).collect();
                    let counts: Vec<usize> = vec![1; b_len];
                    let pos0s_u: Vec<usize> = pos0s.iter().map(|&p| p as usize).collect();
                    let mut spec_refs: Vec<&mut super::super::slot::Qwen4SpecSlotState> =
                        decode_slots.iter_mut().map(|s| &mut s.spec).collect();
                    df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s_u, &backend)?;
                }
            } else {
                for s in decode_slots.iter_mut() {
                    if let Some(ref mut df2_slot) = s.spec.dflash2 {
                        df2_slot.reset();
                    }
                }
            }
        }
        Ok(out_ids.into_iter().map(|x| x.max(0) as u32).collect())
    }
}
