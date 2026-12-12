//! Blackwell CUDA Graph configuration keys, capture/replay cache, and batched 1-token graph decode.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::Qwen4TapMode;

use super::sampling::{Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::scratch::compute_ple_row_ids;
use super::slot::{
    QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, TopKLogitSummary, ACTIVE_QWEN4_LOOP_FP,
};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::{Qwen4Executor, QWEN4_MAX_BATCH_DECODE, QWEN4_QSA_MAX_IDX_BLOCKS};

pub(super) const QWEN4_MAX_BATCH_GRAPH_CACHE: usize = 64;

/// Consistent check for `BARBATOS_QWEN4_DISABLE_GRAPH` / `BARBATOS_QWEN4_PROFILE=1`
/// (treats `"0"` and `"false"` as graphs ENABLED across every Qwen4 graph cache).
#[inline]
pub(super) fn qwen4_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let disabled = std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH")
            .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let profiling = std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1");
        !disabled && !profiling
    })
}

/// Complete Blackwell CUDA Graph cache key for Qwen4 decode / verify / batch kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Qwen4GraphConfigKey {
    pub executor_uid: u64,
    pub loop_start: usize,
    pub loop_end: usize,
    pub eff_passes: usize,
    pub alpha_bits: u32,
    pub adaptive_blend: bool,
    pub dflash2_uid: u64,
    pub spec_method: SpecMethod,
    /// KV storage format the graph was captured against. A slot's format is
    /// fixed for the process lifetime, but keying on it keeps a future
    /// runtime format switch from replaying a graph against packed buffers
    /// of the other format.
    pub kv_quant: super::slot::KvQuant,
    pub do_df2: bool,
    pub tap_mode: u8,
    pub tap_first_pass: bool,
    /// Active `BARBRSI2` surgical expert overlay UID (`0` for base), isolating CUDA graphs per overlay.
    pub overlay_uid: u64,
}

impl Qwen4Executor {
    pub(super) fn graph_config_key(&self, do_df2: bool) -> Qwen4GraphConfigKey {
        self.graph_config_key_with_overlay(do_df2, None)
    }

    pub(super) fn graph_config_key_with_overlay(
        &self,
        do_df2: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Qwen4GraphConfigKey {
        let eff_passes = self.effective_passes();
        let (dflash2_uid, tap_mode, tap_first_pass) = self
            .dflash2
            .as_ref()
            .map(|df| {
                let tm = match df.tap_mode {
                    Qwen4TapMode::NextAttnHc => 1u8,
                    Qwen4TapMode::OutputHc => 2u8,
                    Qwen4TapMode::HcMean => 3u8,
                };
                (df.dflash2_uid, tm, df.tap_first_pass)
            })
            .unwrap_or((0, 0, false));
        let effective_overlay = overlay.or(self.active_overlay.as_deref());
        Qwen4GraphConfigKey {
            executor_uid: self.executor_uid,
            loop_start: self.loop_cfg.loop_start,
            loop_end: self.loop_cfg.loop_end,
            eff_passes,
            alpha_bits: self.loop_cfg.alpha.to_bits(),
            adaptive_blend: self.loop_cfg.adaptive_blend,
            dflash2_uid,
            spec_method: self.spec_method,
            kv_quant: self.kv_quant,
            do_df2,
            tap_mode,
            tap_first_pass,
            overlay_uid: effective_overlay.map(|ov| ov.uid()).unwrap_or(0),
        }
    }

    /// Single-token Blackwell CUDA Graph decode + Top-K extraction (~900 kernels in 1 launch!).
    /// Stages `tok_id` (4 B), `d_pos` (4 B), and offloaded PLE row (8 KiB) async H2D, then
    /// replays the captured 48-visit Qwen4 CUDA Graph for this slot.
    pub fn forward_one_token_topk_graph(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        token_id: u32,
        k: usize,
    ) -> Result<TopKLogitSummary> {
        let k = k.clamp(1, 64);
        self.validate_tokens(&[token_id], false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let end = slot
            .pos
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
        if end > slot.max_ctx || end > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                slot.pos,
                slot.max_ctx
            );
        }
        if self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        // 1. Stage host-gathered PLE embedding (8 KiB) + token ID (4 B) + position (4 B) using zero-alloc stack buffers!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let row_ids = compute_ple_row_ids(
                &[token_id],
                &mut slot.ple_prev_tokens,
                slot.eos_token_id,
                ple_w,
            );
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
            } else {
                let mut ple_stack = [0.0f32; 16 * 128];
                let n_floats = row_ids.len() * 128;
                let ple_slice = &mut ple_stack[..n_floats];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                let ple_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
                };
                self.scratch
                    .ple_emb
                    .copy_from_host_async(ple_bytes, &self.stream)?;
            }
        }
        if self.weights.token_embd.is_none() {
            let mut x_stack = [0.0f32; 2048];
            let h = self.weights.geometry.n_embd;
            if h <= x_stack.len() {
                self.weights
                    .pack
                    .read_token_embd_rows_f32(&[token_id], &mut x_stack[..h])?;
                let x_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(x_stack.as_ptr() as *const u8, h * 4) };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            } else {
                let mut x_vec = vec![0.0f32; h];
                self.weights
                    .pack
                    .read_token_embd_rows_f32(&[token_id], &mut x_vec)?;
                let x_bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, h * 4) };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            }
        }
        let tok_i32 = token_id as i32;
        let pos_i32 = slot.pos as i32;
        unsafe {
            *(self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32) = tok_i32;
            *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos_i32;
        }
        self.scratch
            .tok_ids
            .copy_from_host_async(&self.scratch.tok_ids_pinned.as_slice()[..4], &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;

        // 2. Capture once per full loop-config key per slot, then replay in 1 CUDA Graph launch!
        let eff_passes = self.effective_passes();
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        let gkey = (self.graph_config_key(false), slot.slot_uid, k);
        if let Some(graph) = slot.decode_graphs.get(&gkey) {
            graph.launch(&self.stream)?;
            slot.graph_replays += 1;
        } else {
            self.stream.sync()?;
            CudaGraphExec::begin_capture(&self.stream)?;
            let cap_res = self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &[token_id],
                true,
                true,
                true,
                Some(k),
                false,
                false,
                None,
                None,
            );
            let graph = CudaGraphExec::end_capture(&self.stream);
            cap_res?;
            let graph = graph?;
            graph.launch(&self.stream)?;
            slot.decode_graphs.insert(gkey, graph);
            slot.graph_captures += 1;
        }
        slot.pos += 1;

        // 3. Read back compact GPU Top-K summary (<520 bytes)
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        let mut drift4 = [0.0f32; 4];
        let has_drift = eff_passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0;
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
            if has_drift {
                self.scratch.loop_drift.copy_to_host_async(
                    std::slice::from_raw_parts_mut(drift4.as_mut_ptr() as *mut u8, 16),
                    &self.stream,
                )?;
            }
        }
        self.stream.sync()?;
        let mean_drift = if has_drift {
            (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
        } else {
            0.0
        };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state: None,
        })
    }

    /// Single-token Blackwell CUDA Graph decode + penalties + GPU top-k/top-p/min-p sampling
    /// (+ optional overlay & DFlash2 tap capture!). Eliminates ~756 ungraphed CPU launches/token
    /// for default `temp > 0 / presence_penalty > 0` serving whenever `C=1` drops out of speculation.
    pub fn forward_one_token_sampled_graph(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        token_id: u32,
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<u32> {
        self.validate_tokens(&[token_id], false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let end = slot
            .pos
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
        if end > slot.max_ctx || end > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                slot.pos,
                slot.max_ctx
            );
        }
        if self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0 = slot.pos;

        // 1. Stage dynamic inputs via pinned host buffers async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let row_ids = compute_ple_row_ids(
                &[token_id],
                &mut slot.ple_prev_tokens,
                slot.eos_token_id,
                ple_w,
            );
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
            } else {
                let n_floats = row_ids.len() * 128;
                let n_bytes = n_floats * 4;
                let raw = &mut self.scratch.ple_host_pinned.as_mut_slice()[..n_bytes];
                let ple_slice: &mut [f32] = unsafe {
                    std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut f32, n_floats)
                };
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                self.scratch.ple_emb.copy_from_host_async(
                    &self.scratch.ple_host_pinned.as_slice()[..n_bytes],
                    &self.stream,
                )?;
            }
        }
        if self.weights.token_embd.is_none() {
            let h = self.weights.geometry.n_embd;
            let mut x_vec = vec![0.0f32; h];
            self.weights
                .pack
                .read_token_embd_rows_f32(&[token_id], &mut x_vec)?;
            let x_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, h * 4) };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }

        let sp_gpu = Self::make_sample_param_gpu(sampling, (pos0 + 1) as u64, false);
        let sp_bytes = std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            *(self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32) = token_id as i32;
            *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos0 as i32;
            *(self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu) = sp_gpu;
        }
        self.scratch
            .tok_ids
            .copy_from_host_async(&self.scratch.tok_ids_pinned.as_slice()[..4], &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        let do_df2 = self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some();
        let gkey = (
            self.graph_config_key_with_overlay(do_df2, overlay),
            slot.slot_uid,
        );
        let n_vocab = self.weights.geometry.n_vocab as i32;

        if qwen4_graphs_enabled() {
            if let Some(graph) = slot.sampled_decode_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                slot.graph_replays += 1;
            } else {
                self.stream.sync()?;
                let st = self.stream.raw();
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self
                    .forward_chunk_inner(
                        Qwen4SlotTarget::Single(slot),
                        &[token_id],
                        true,
                        true,
                        true,
                        None,
                        false,
                        do_df2,
                        overlay,
                        None,
                    )
                    .and_then(|()| {
                        check(unsafe {
                            ffi::barbatos_apply_penalties_f32(
                                self.scratch.logits.as_mut_ptr() as *mut f32,
                                1,
                                n_vocab,
                                self.scratch.pen_descs_dev.as_ptr(),
                                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_sample_topkp_f32(
                                self.scratch.logits.as_ptr() as *const f32,
                                self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                                1,
                                n_vocab,
                                self.scratch.sample_params_dev.as_ptr(),
                                st,
                            )
                        })?;
                        Ok(())
                    });
                let exec = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let exec = exec?;
                exec.launch(&self.stream)?;
                slot.sampled_decode_graphs.insert(gkey, exec);
                slot.graph_captures += 1;
            }
        } else {
            let st = self.stream.raw();
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &[token_id],
                true,
                true,
                true,
                None,
                false,
                do_df2,
                overlay,
                None,
            )?;
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    self.scratch.logits.as_mut_ptr() as *mut f32,
                    1,
                    n_vocab,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.logits.as_ptr() as *const f32,
                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                    1,
                    n_vocab,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
        }
        slot.pos += 1;

        // Read back sampled token ID via pinned buffer BEFORE launching DFlash2 tap commit
        // so `commit_taps` executes asynchronously while CPU returns the token!
        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let tok = unsafe { *(self.scratch.sample_out_pinned.as_ptr() as *const i32) }.max(0) as u32;

        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                df2.on_commit(&mut slot.spec, 0, 1, pos0, &backend)?;
            }
        }
        Ok(tok)
    }

    /// Forward arbitrary token sequence (prefill or single decode step) and return full last-token logits.

    /// True multi-slot continuous-batching step for `1 <= B <= 16` concurrent Qwen4 lanes!
    /// Captures the ENTIRE 72-visit + LM_HEAD + GPU `top_k/top_p/min_p` forward pass into ONE
    /// Blackwell CUDA Graph per `(passes, slot_tuple)` -> 1 `cudaGraphLaunch` replacing ~1,080 CPU launches!
    pub fn forward_batch_1tok_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
    ) -> Result<Vec<u32>> {
        self.forward_batch_1tok_sampled_with_overlay(slots, tokens, sampling, None)
    }

    /// Multi-slot continuous-batching step with an immutable per-call RSI overlay handle.
    pub fn forward_batch_1tok_sampled_with_overlay(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<u32>> {
        let b_len = slots.len();
        if b_len == 0 {
            if !tokens.is_empty() || !sampling.is_empty() {
                bail!(
                    "forward_batch_1tok_sampled invalid lengths: slots=0 tokens={} sampling={}",
                    tokens.len(),
                    sampling.len()
                );
            }
            return Ok(Vec::new());
        }
        if b_len != tokens.len() || b_len != sampling.len() || b_len > QWEN4_MAX_BATCH_DECODE {
            bail!(
                "forward_batch_1tok_sampled invalid lengths: slots={b_len} tokens={} sampling={} (max={QWEN4_MAX_BATCH_DECODE})",
                tokens.len(),
                sampling.len()
            );
        }
        self.validate_tokens(tokens, false)?;
        if b_len == 1 {
            let tok = self.forward_tokens_sampled_with_overlay(
                slots[0],
                &[tokens[0]],
                sampling[0],
                overlay,
            )?;
            return Ok(vec![tok]);
        }
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        for (bi, s) in slots.iter().enumerate() {
            let end = s
                .pos
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow"))?;
            if end > s.max_ctx || end > max_supported_ctx {
                bail!(
                    "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                    s.pos,
                    s.max_ctx
                );
            }
            if self.last_spec_slot_uid == Some(s.slot_uid) {
                self.last_spec_slot_uid = None;
                self.last_spec_verify_rows = 0;
            }
        }
        let pos0s: Vec<i32> = slots.iter().map(|s| s.pos as i32).collect();

        let t_batch_start = std::time::Instant::now();
        static BATCH_TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let batch_timing = *BATCH_TIMING
            .get_or_init(|| std::env::var("BARBATOS_BATCH_TIMING").as_deref() == Ok("1"));
        // Stage ALL dynamic per-step inputs async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = Vec::with_capacity(b_len * 16);
            for (bi, s) in slots.iter_mut().enumerate() {
                let r_ids = compute_ple_row_ids(
                    &[tokens[bi]],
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
                let n_bytes = n_floats * 4;
                if n_bytes <= self.scratch.ple_host_pinned.bytes() {
                    let raw = &mut self.scratch.ple_host_pinned.as_mut_slice()[..n_bytes];
                    let ple_slice: &mut [f32] = unsafe {
                        std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut f32, n_floats)
                    };
                    self.weights.pack.read_ple_rows_q4_0(&all_ids, ple_slice)?;
                    let ple_bytes = &self.scratch.ple_host_pinned.as_slice()[..n_bytes];
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                } else {
                    if self.ple_verify_host.len() < n_floats {
                        self.ple_verify_host.resize(n_floats, 0.0f32);
                    }
                    let ple_slice = &mut self.ple_verify_host[..n_floats];
                    self.weights.pack.read_ple_rows_q4_0(&all_ids, ple_slice)?;
                    let ple_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_bytes)
                    };
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                }
            }
        }
        let t_after_ple = if batch_timing { Some(std::time::Instant::now()) } else { None };
        if self.weights.token_embd.is_none() {
            let h = self.weights.geometry.n_embd;
            let mut x_vec = vec![0.0f32; b_len * h];
            self.weights
                .pack
                .read_token_embd_rows_f32(tokens, &mut x_vec)?;
            let x_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4) };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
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
                    "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm.len(),
                    s.qsa_k.len()
                );
            }
        }
        let cur_uids: Vec<u64> = slots.iter().map(|s| s.slot_uid).collect();
        let ptrs_dirty = self.last_batch_ptrs_key.0 != eff_passes
            || self.last_batch_ptrs_key.1 != cur_uids;
        if ptrs_dirty {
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
                for s in slots.iter() {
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
            self.last_batch_ptrs_key = (eff_passes, cur_uids);
        }
        let sp_bytes = b_len * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let tok_p = std::slice::from_raw_parts_mut(
                self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                b_len,
            );
            let pos_p = std::slice::from_raw_parts_mut(
                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                b_len,
            );
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                b_len,
            );
            for bi in 0..b_len {
                tok_p[bi] = tok_i32[bi];
                pos_p[bi] = pos0s[bi];
                params_p[bi] = Self::make_sample_param_gpu(
                    sampling[bi],
                    (pos0s[bi] as u64) ^ ((bi as u64) << 32),
                    true,
                );
            }
        }
        self.scratch.tok_ids.copy_from_host_async(
            &self.scratch.tok_ids_pinned.as_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.scratch.d_pos_batch.copy_from_host_async(
            &self.scratch.d_pos_pinned.as_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_batch_slots(slots, sampling, 1)?;
        let t_after_stage = if batch_timing { Some(std::time::Instant::now()) } else { None };

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        // Layer 1 PLE, GDN, and QSA all read per-slot GPU pointers via device pointer tables staged
        // above, so the captured CUDA Graph depends only on `(cfg_key, b_len)` — zero cache thrash!
        let do_df2 = self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some()
            && b_len <= self.df2_max_batch;
        let graph_key = (
            self.graph_config_key_with_overlay(do_df2, overlay),
            b_len,
        );
        let use_graph = qwen4_graphs_enabled();

        if use_graph {
            let captured_now = !self.batch_graphs.contains_key(&graph_key);
            if captured_now {
                self.stream.sync()?;
                let n_vocab = self.weights.geometry.n_vocab as i32;
                let st = self.stream.raw();
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self
                    .forward_chunk_inner(
                        Qwen4SlotTarget::Batch(slots),
                        tokens,
                        true,
                        true,
                        true,
                        None,
                        false,
                        do_df2,
                        overlay,
                        None,
                    )
                    .and_then(|()| {
                        check(unsafe {
                            ffi::barbatos_apply_penalties_f32(
                                self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                                b_len as i32,
                                n_vocab,
                                self.scratch.pen_descs_dev.as_ptr(),
                                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_sample_topkp_f32(
                                self.scratch.batch_logits.as_ptr() as *const f32,
                                self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                                b_len as i32,
                                n_vocab,
                                self.scratch.sample_params_dev.as_ptr(),
                                st,
                            )
                        })?;
                        Ok(())
                    });
                let exec = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let exec = exec?;
                if self.batch_graphs.len() >= QWEN4_MAX_BATCH_GRAPH_CACHE {
                    self.batch_graphs.clear();
                }
                self.batch_graphs.insert(graph_key.clone(), exec);
                self.batch_graph_captures += 1;
            } else {
                self.batch_graph_replays += 1;
            }
            let graph = self.batch_graphs.get(&graph_key).unwrap();
            graph.launch(&self.stream)?;
        } else {
            let t_stage_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
            self.forward_chunk_inner(
                Qwen4SlotTarget::Batch(slots),
                tokens,
                true,
                true,
                true,
                None,
                false,
                do_df2,
                overlay,
                None,
            )?;
            let t_samp0 = std::time::Instant::now();
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    self.stream.raw(),
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.batch_logits.as_ptr() as *const f32,
                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    self.stream.raw(),
                )
            })?;
            static BATCH_PROF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *BATCH_PROF_ON
                .get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            {
                self.stream.sync()?;
                let t_samp_ms = t_samp0.elapsed().as_secs_f64() * 1000.0;
                let t_all_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[qwen4-batch-prof] B={b_len} temp0={:.2} stage={t_stage_ms:.2}ms sample={t_samp_ms:.2}ms all={t_all_ms:.2}ms",
                    sampling[0].temperature
                );
            }
        }

        for s in slots.iter_mut() {
            s.pos += 1;
        }
        // Copy sampled token IDs to pinned host memory & sync BEFORE launching `df2.on_commit`
        // so `B * 13` tap-commit launches overlap with CPU token delivery & scheduler wakeup!
        self.scratch.sample_out_ids.copy_to_host_async(
            &mut self.scratch.sample_out_pinned.as_mut_slice()[..b_len * 4],
            &self.stream,
        )?;
        self.stream.sync()?;
        let out_ids: Vec<i32> = unsafe {
            std::slice::from_raw_parts(self.scratch.sample_out_pinned.as_ptr() as *const i32, b_len)
        }
        .to_vec();

        // Keep each lane's DFlash2 KV ring synced asynchronously in background on `self.stream`,
        // or invalidate the ring at B > df2_max_batch so lanes never draft against a stale gap.
        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                for (bi, s) in slots.iter_mut().enumerate() {
                    df2.on_commit(&mut s.spec, bi, 1, pos0s[bi] as usize, &backend)?;
                }
            }
        } else if self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some() {
            for s in slots.iter_mut() {
                if let Some(ref mut df2_slot) = s.spec.dflash2 {
                    df2_slot.reset();
                }
            }
        }
        if let (Some(tp), Some(ts)) = (t_after_ple, t_after_stage) {
            static STEP_CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = STEP_CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b_len >= 8 && (n & 7) == 0 {
                let ple_ms = (tp - t_batch_start).as_secs_f64() * 1000.0;
                let h2d_ms = (ts - tp).as_secs_f64() * 1000.0;
                let gpu_ms = ts.elapsed().as_secs_f64() * 1000.0;
                let tot_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[qwen4-batch-timing] B={b_len} ple={ple_ms:.2}ms h2d={h2d_ms:.2}ms gpu={gpu_ms:.2}ms tot={tot_ms:.2}ms (slot_tps={:.1}, agg={:.1})",
                    1000.0 / tot_ms.max(1e-3),
                    (b_len as f64) * 1000.0 / tot_ms.max(1e-3),
                );
            }
        }
        Ok(out_ids.into_iter().map(|x| x.max(0) as u32).collect())
    }
}
