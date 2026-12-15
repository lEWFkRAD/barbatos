//! Linux CUDA runner for packed nonuniform-lane speculative verification.
//!
//! Extracted from `speculative.rs`. The safe, CPU-only layout, staging and lane
//! selection helpers live in `packed_verify/` (which keeps `#![forbid(unsafe_code)]`).

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use super::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use super::graphs::{
    cuda_free_vram_bytes, evict_one_prefer_pred, graph_capture_min_free_bytes, has_free_vram_bytes,
    qwen4_graphs_enabled, QWEN4_MAX_BATCH_SPEC_GRAPH_CACHE,
};
use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::scratch::compute_ple_row_ids;
use super::slot::{QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter};
use super::speculative::Qwen4SpecStepResult;
use super::{Qwen4Executor, QWEN4_BATCH_SPEC_MAX_K, QWEN4_QSA_MAX_IDX_BLOCKS};

#[cfg(target_os = "linux")]
impl Qwen4Executor {
    /// Packed nonuniform-lane speculative verify (13..=16 lanes, at most 24 rows,
    /// one draft maximum per selected lane). Opt-in via `BARBATOS_QWEN4_PACKED_VERIFY=1`.
    pub(super) fn speculative_packed_batch_step_sampled(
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
        let df2_ref = self
            .dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("packed verify requires DFlash2 runtime"))?;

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
                    if let Some(lkp) =
                        slots[bi]
                            .prompt_lookup_index
                            .query_and_sync(histories[bi], anchors[bi], 1)
                    {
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
            let df2 = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("packed verify requires DFlash2 runtime"))?;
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
                || n_lin_visits > s.gdn_ssm_len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[packed {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm_len(),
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
                ptrs_p[p_idx] = s.gdn_ssm_visit_ptr(lin_idx) as u64;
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
            let bsnap = self
                .batch_spec
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for PackedSpec"))?;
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
            let bsnap = self
                .batch_spec
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for PackedSpec"))?;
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
            let df2 = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("packed verify requires DFlash2 runtime"))?;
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
