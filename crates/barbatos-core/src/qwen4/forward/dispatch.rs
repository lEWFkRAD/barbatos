//! Chunk execution orchestrator (`forward_chunk*`, `forward_chunk_inner`) and post-layer loop/tap hooks.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi};

use crate::qwen4_dflash2::{Qwen4TapMode, QDF2_TAPS, QDF2_WIDTH};
use crate::qwen4_weights::Qwen4MixerWeights;

use super::super::slot::{QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP};
use super::super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod, SpecTapRequest};
use super::super::{
    batch_draft_limit, packed_verify, qwen4_batch_spec_max_b, qwen4_batch_spec_max_k,
    qwen4_max_batch_decode, verify_row_capacity, verify_snap_capacity, BatchPtrsCacheKey,
    Qwen4Executor, QWEN4_BATCH_SPEC_MAX_B_EXTENDED, QWEN4_MAX_BATCH_DECODE,
    QWEN4_QSA_MAX_IDX_BLOCKS,
};
use super::mixed::classify_mixed_qsa_regime;
use super::prof::{ForwardProf, ProfBucket};
use super::{ForwardChunkOpts, ForwardCtx, LayerMixerStep, MoeLayerStep};

impl Qwen4Executor {
    /// Execute one chunk (`rows <= QWEN4_MAX_EXEC_ROWS`) through all visits (40 layers w/ loop),
    /// leaving final `[rows, 2048]` hidden states in `scratch.branch_in` and last-token logits in `scratch.logits`.
    /// When DFlash2 is attached, captures the 5 target taps and commits them into `slot.dflash2`.
    pub fn forward_chunk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<()> {
        self.forward_chunk_with_taps_and_overlay(slot, tokens, compute_last_logits, true, None)
    }

    /// Execute one chunk with explicit control over DFlash2 target tap capture/commit.
    /// Non-tail prefill chunks (>512 tok before prompt end) pass `capture_dflash_taps = false`
    /// to skip wasted 5-layer DFlash2 KV projections that would be overwritten in the 4096-tok ring.
    pub fn forward_chunk_with_taps(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        capture_dflash_taps: bool,
    ) -> Result<()> {
        self.forward_chunk_with_taps_and_overlay(
            slot,
            tokens,
            compute_last_logits,
            capture_dflash_taps,
            None,
        )
    }

    /// Execute one chunk with explicit DFlash2 tap control and an immutable per-call RSI overlay handle.
    pub fn forward_chunk_with_taps_and_overlay(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        capture_dflash_taps: bool,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<()> {
        self.validate_tokens(tokens, true)?;
        if !tokens.is_empty() && self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0 = slot.pos;
        let do_df2 = capture_dflash_taps
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some();
        self.forward_chunk_inner(
            Qwen4SlotTarget::Single(slot),
            tokens,
            ForwardChunkOpts {
                compute_last_logits,
                capture_dflash_taps: do_df2,
                overlay,
                ..Default::default()
            },
        )?;
        if do_df2 {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            if let Some(ref mut df2) = self.dflash2 {
                df2.on_commit(&mut slot.spec, 0, tokens.len(), pos0, &backend)?;
            }
        }
        Ok(())
    }

    pub(in super::super) fn forward_chunk_inner(
        &mut self,
        mut target: Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        opts: ForwardChunkOpts<'_>,
    ) -> Result<()> {
        let ForwardChunkOpts {
            compute_last_logits,
            use_dpos,
            ple_preloaded,
            topk_in_stream,
            capture_spec_snaps,
            capture_dflash_taps,
            overlay,
            vision,
            spec: spec_opts,
        } = opts;
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_exec_rows {
            bail!(
                "chunk rows {rows} > max_exec_rows {}",
                self.max_exec_rows
            );
        }
        self.validate_tokens(tokens, false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let is_batch = matches!(target, Qwen4SlotTarget::Batch(_));
        let is_tree_spec = matches!(target, Qwen4SlotTarget::SingleTree { .. });
        let is_batch_spec = matches!(
            target,
            Qwen4SlotTarget::BatchSpec { .. }
                | Qwen4SlotTarget::PackedSpec { .. }
                | Qwen4SlotTarget::MixedSpec { .. }
        );
        let mixed_prefill_rows = match &target {
            Qwen4SlotTarget::Mixed { prefill_rows, .. }
            | Qwen4SlotTarget::MixedSpec { prefill_rows, .. } => *prefill_rows,
            _ => 0,
        };
        let needed_lanes = match &target {
            Qwen4SlotTarget::Single(_) | Qwen4SlotTarget::SingleTree { .. } => 1,
            Qwen4SlotTarget::Batch(slots)
            | Qwen4SlotTarget::BatchSpec { slots, .. }
            | Qwen4SlotTarget::PackedSpec { slots, .. } => slots.len(),
            Qwen4SlotTarget::Mixed { decode_slots, .. }
            | Qwen4SlotTarget::MixedSpec { decode_slots, .. } => decode_slots.len(),
        };
        if needed_lanes > self.scratch.batch_lanes {
            self.scratch
                .ensure_batch_lanes(needed_lanes, self.weights.geometry.n_vocab)?;
            self.batch_graphs.clear();
            self.batch_spec_graphs.clear();
            self.packed_spec_graphs.clear();
            self.mixed_graphs.clear();
        }
        let pos_start: i32 = match &target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                let end = slot
                    .pos
                    .checked_add(rows)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
                if end > slot.max_ctx || end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu context overflow in prefill: pos={} + rows={} > max_ctx={} (limit={max_supported_ctx})",
                        slot.pos,
                        rows,
                        slot.max_ctx
                    );
                }
                slot.pos as i32
            }
            Qwen4SlotTarget::Batch(slots) => {
                let max_batch = qwen4_max_batch_decode();
                if slots.len() != rows || rows > max_batch {
                    bail!(
                        "Qwen4 batch size mismatch: slots={} tokens={} (max={max_batch})",
                        slots.len(),
                        rows
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(1).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let k = *k_steps;
                let max_b = qwen4_batch_spec_max_b();
                if slots.is_empty()
                    || slots.len() > max_b
                    || k < 2
                    || k > qwen4_batch_spec_max_k()
                    || k - 1 > batch_draft_limit(slots.len(), max_b)
                    || slots.len() * (k - 1) > verify_snap_capacity(max_b)
                    || slots.len() * k != rows
                {
                    bail!(
                        "Qwen4 batch-spec size mismatch: slots={} k={k} rows={rows}",
                        slots.len()
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(k).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch-spec {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch-spec {bi}] context overflow: pos={} + k={k} > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                total_snaps,
            } => {
                let tr = *total_rows;
                let ts = *total_snaps;
                if slots.is_empty()
                    || slots.len() > QWEN4_BATCH_SPEC_MAX_B_EXTENDED
                    || tr != rows
                    || tr < slots.len()
                    || tr > packed_verify::layout::MAX_ROWS
                    || ts != tr - slots.len()
                    || ts > packed_verify::layout::MAX_SNAPS
                {
                    bail!(
                        "Qwen4 packed-spec size mismatch: slots={} total_rows={tr} total_snaps={ts} rows={rows}",
                        slots.len()
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    if s.pos >= s.max_ctx || s.pos >= max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[packed-spec {bi}] context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                prefill_rows,
                decode_slots,
            } => {
                let p = *prefill_rows;
                if p == 0
                    || decode_slots.is_empty()
                    || decode_slots.len() > QWEN4_MAX_BATCH_DECODE
                    || p + decode_slots.len() != rows
                {
                    bail!(
                        "Qwen4 mixed size mismatch: prefill_rows={p} decode_slots={} rows={rows}",
                        decode_slots.len()
                    );
                }
                let p_end = prefill
                    .pos
                    .checked_add(p)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed prefill] pos overflow"))?;
                if p_end > prefill.max_ctx || p_end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed prefill] context overflow: pos={} + p={p} > max_ctx={} (limit={max_supported_ctx})",
                        prefill.pos,
                        prefill.max_ctx
                    );
                }
                for (bi, s) in decode_slots.iter().enumerate() {
                    if s.slot_uid == prefill.slot_uid {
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
                }
                prefill.pos as i32
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let k = *k_steps;
                let b_len = decode_slots.len();
                let max_b = qwen4_batch_spec_max_b();
                let max_k = qwen4_batch_spec_max_k();
                let dec_rows = b_len.saturating_mul(k);
                let draft_ok = if b_len == 1 {
                    k - 1 < max_k
                } else {
                    k - 1 <= batch_draft_limit(b_len, max_b)
                };
                if p == 0
                    || b_len == 0
                    || b_len > max_b
                    || k < 2
                    || k > max_k
                    || !draft_ok
                    || b_len * (k - 1) > verify_snap_capacity(max_b)
                    || dec_rows > verify_row_capacity(max_b)
                    || p + dec_rows != rows
                {
                    bail!(
                        "Qwen4 mixed-spec size mismatch: prefill_rows={p} decode_slots={b_len} k={k} rows={rows}"
                    );
                }
                let p_end = prefill
                    .pos
                    .checked_add(p)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[mixed-spec prefill] pos overflow"))?;
                if p_end > prefill.max_ctx || p_end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu[mixed-spec prefill] context overflow: pos={} + p={p} > max_ctx={} (limit={max_supported_ctx})",
                        prefill.pos,
                        prefill.max_ctx
                    );
                }
                for (bi, s) in decode_slots.iter().enumerate() {
                    if s.slot_uid == prefill.slot_uid {
                        bail!("Qwen4 mixed-spec target aliases prefill slot with decode slot {bi}");
                    }
                    let end = s.pos.checked_add(k).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[mixed-spec decode {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[mixed-spec decode {bi}] context overflow: pos={} + k={k} > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                prefill.pos as i32
            }
        };
        let eff_passes = self.effective_passes();
        let ple_layer_idx = self.ple_layer_idx()?;
        if eff_passes > 1 {
            if let Some(ple_idx) = ple_layer_idx {
                if self.loop_cfg.loop_start <= ple_idx {
                    bail!(
                        "Invalid Qwen4 loop_start={} (must be > PLE layer_idx={ple_idx} so PLE layer is outside loop)",
                        self.loop_cfg.loop_start
                    );
                }
            }
        }
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        match &mut target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                slot.last_loop_fp = cur_fp
            }
            Qwen4SlotTarget::Batch(slots)
            | Qwen4SlotTarget::BatchSpec { slots, .. }
            | Qwen4SlotTarget::PackedSpec { slots, .. } => {
                for s in slots.iter_mut() {
                    s.last_loop_fp = cur_fp;
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                decode_slots,
                ..
            }
            | Qwen4SlotTarget::MixedSpec {
                prefill,
                decode_slots,
                ..
            } => {
                prefill.last_loop_fp = cur_fp;
                for s in decode_slots.iter_mut() {
                    s.last_loop_fp = cur_fp;
                }
            }
        }
        let g = self.weights.geometry.clone();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let rows_i = rows as i32;

        // Build active visit schedule from runtime `loop_cfg` (clamped to executor/slot capacity)
        let (visits, n_lin_visits, n_full_visits) =
            barbatos_loader::Qwen4ModelGeometry::build_visits(
                g.n_layers,
                self.loop_cfg.loop_start,
                self.loop_cfg.loop_end,
                eff_passes,
                &g.full_pattern,
            );
        match &mut target {
            Qwen4SlotTarget::Single(slot) | Qwen4SlotTarget::SingleTree { slot, .. } => {
                if n_lin_visits > slot.gdn_ssm_len()
                    || n_lin_visits > slot.gdn_conv.len()
                    || n_full_visits > slot.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        slot.gdn_ssm_len(),
                        slot.qsa_k.len()
                    );
                }
                slot.ensure_kv_writable_range(slot.pos, slot.pos + rows, &self.stream)?;
            }
            Qwen4SlotTarget::Batch(slots) => {
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
                }
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let ks = *k_steps;
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + ks, &self.stream)?;
                }
            }
            Qwen4SlotTarget::PackedSpec { slots, .. } => {
                for (bi, s) in slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[packed-spec {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                }
            }
            Qwen4SlotTarget::Mixed {
                prefill,
                decode_slots,
                prefill_rows,
            } => {
                let pf_rows = *prefill_rows;
                if n_lin_visits > prefill.gdn_ssm_len()
                    || n_lin_visits > prefill.gdn_conv.len()
                    || n_full_visits > prefill.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        prefill.gdn_ssm_len(),
                        prefill.qsa_k.len()
                    );
                }
                prefill.ensure_kv_writable_range(prefill.pos, prefill.pos + pf_rows, &self.stream)?;
                for (bi, s) in decode_slots.iter_mut().enumerate() {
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
                    s.ensure_kv_writable_range(s.pos, s.pos + 1, &self.stream)?;
                }
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                decode_slots,
                prefill_rows,
                k_steps,
            } => {
                let pf_rows = *prefill_rows;
                let ks = *k_steps;
                if n_lin_visits > prefill.gdn_ssm_len()
                    || n_lin_visits > prefill.gdn_conv.len()
                    || n_full_visits > prefill.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu[mixed-spec prefill] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        prefill.gdn_ssm_len(),
                        prefill.qsa_k.len()
                    );
                }
                prefill.ensure_kv_writable_range(prefill.pos, prefill.pos + pf_rows, &self.stream)?;
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    if n_lin_visits > s.gdn_ssm_len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[mixed-spec decode {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm_len(),
                            s.qsa_k.len()
                        );
                    }
                    s.ensure_kv_writable_range(s.pos, s.pos + ks, &self.stream)?;
                }
            }
        }

        // In multi-slot continuous batching / mixed piggyback mode, upload per-slot pointer tables
        // (skipped during CUDA Graph capture when caller already staged `batch_*_ptrs`!).
        if !ple_preloaded {
            let qsa_k_steps = match &target {
                Qwen4SlotTarget::MixedSpec { k_steps, .. } => *k_steps,
                _ => 1,
            };
            let batch_slots_opt = match &target {
                Qwen4SlotTarget::Batch(slots) => Some(&**slots),
                Qwen4SlotTarget::BatchSpec { slots, .. } => Some(&**slots),
                Qwen4SlotTarget::PackedSpec { .. } => {
                    bail!("PackedSpec requires ple_preloaded=true")
                }
                Qwen4SlotTarget::Mixed { decode_slots, .. }
                | Qwen4SlotTarget::MixedSpec { decode_slots, .. } => Some(&**decode_slots),
                Qwen4SlotTarget::Single(_) | Qwen4SlotTarget::SingleTree { .. } => None,
            };
            if let Some(slots) = batch_slots_opt {
                let b_len = slots.len();
                // Invalidate cached graph pointer-table key so subsequent CUDA-Graphed batch steps
                // refresh `batch_*_ptrs` if their slot set differs.
                self.last_batch_ptrs_key = BatchPtrsCacheKey::None;
                if mixed_prefill_rows > 0 {
                    let ple_ptrs_p = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64,
                            b_len,
                        )
                    };
                    for (bi, s) in slots.iter().enumerate() {
                        ple_ptrs_p[bi] = s.ple_conv_hist.as_ptr() as u64;
                    }
                    self.scratch.batch_ple_ptrs.copy_from_host_async(
                        &self.scratch.batch_ple_ptrs_pinned.as_slice()[..b_len * 8],
                        &self.stream,
                    )?;
                }
                let ptrs_len = n_lin_visits * b_len * 2;
                let ptrs_bytes = ptrs_len
                    .checked_mul(8)
                    .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
                if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes()
                    || ptrs_bytes > self.scratch.batch_gdn_ptrs_pinned.bytes()
                {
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
                self.scratch.batch_gdn_ptrs.copy_from_host_async(
                    &self.scratch.batch_gdn_ptrs_pinned.as_slice()[..ptrs_bytes],
                    &self.stream,
                )?;
                if is_batch || mixed_prefill_rows > 0 {
                    let qsa_rows = b_len * qsa_k_steps;
                    let qsa_len = n_full_visits * qsa_rows;
                    let qsa_bytes = qsa_len * std::mem::size_of::<QsaBatchSlotGpu>();
                    if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes()
                        || qsa_bytes > self.scratch.batch_qsa_ptrs_pinned.bytes()
                    {
                        bail!(
                            "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B",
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
                            for _ in 0..qsa_k_steps {
                                qsa_p[q_idx] = entry;
                                q_idx += 1;
                            }
                        }
                    }
                    self.scratch.batch_qsa_ptrs.copy_from_host_async(
                        &self.scratch.batch_qsa_ptrs_pinned.as_slice()[..qsa_bytes],
                        &self.stream,
                    )?;
                    if !use_dpos {
                        let pos_bytes = qsa_rows * 4;
                        if pos_bytes > self.scratch.d_pos_batch.bytes()
                            || pos_bytes > self.scratch.d_pos_pinned.bytes()
                        {
                            bail!(
                                "d_pos_batch overflow: need {pos_bytes} B > scratch {} B",
                                self.scratch.d_pos_batch.bytes()
                            );
                        }
                        let pos_p = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                                qsa_rows,
                            )
                        };
                        let mut pi = 0usize;
                        for s in slots.iter() {
                            for r in 0..qsa_k_steps {
                                pos_p[pi] = (s.pos + r) as i32;
                                pi += 1;
                            }
                        }
                        self.scratch.d_pos_batch.copy_from_host_async(
                            &self.scratch.d_pos_pinned.as_slice()[..pos_bytes],
                            &self.stream,
                        )?;
                    }
                }
            }
        }


        let ctx = ForwardCtx {
            #[cfg(not(target_os = "linux"))]
            fast: Default::default(),
            #[cfg(target_os = "linux")]
            fast: match &target {
                Qwen4SlotTarget::BatchSpec { slots, k_steps }
                    if capture_spec_snaps && rows > QWEN4_MAX_BATCH_DECODE =>
                {
                    super::super::verify_fast::Paths::configured().for_target(
                        barbatos_cuda_sys::backend_caps().backend_kind
                            == barbatos_cuda_sys::GpuBackendKind::Cuda,
                        qwen4_batch_spec_max_b(),
                        Some((slots.len(), *k_steps)),
                        rows,
                        (g.n_embd, g.hc_count, g.hc_lowrank, g.n_ff_shared),
                    )
                }
                Qwen4SlotTarget::Batch(_) => super::super::verify_fast::Paths::for_batch_decode64(
                    barbatos_cuda_sys::backend_caps().backend_kind
                        == barbatos_cuda_sys::GpuBackendKind::Cuda,
                    qwen4_max_batch_decode(),
                    rows,
                    (g.n_embd, g.hc_count, g.hc_lowrank, g.n_ff_shared),
                ),
                _ => Default::default(),
            },
            rows,
            rows_i,
            h_dim,
            hc_c,
            hc_dim,
            pos_start,
            eff_passes,
            n_lin_visits,
            is_batch,
            is_batch_spec,
            is_tree_spec,
            mixed_prefill_rows,
            mixed_qsa_regime: match &target {
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    ..
                } if use_dpos => {
                    classify_mixed_qsa_regime(
                        prefill.pos,
                        *prefill_rows,
                        g.indexer_budget,
                        self.scratch.qsa_split_buf.bytes(),
                    )
                    .unwrap_or(0)
                }
                _ => 0,
            },
            use_dpos,
            ple_preloaded,
            compute_last_logits,
            topk_in_stream,
            capture_spec_snaps,
            skip_verify_sample_topkp: spec_opts.skip_verify_sample_topkp,
            overlap_tap_commit: spec_opts.overlap_tap_commit,
        };

        let mut ple_prefetch =
            self.run_embed_and_ple(&mut target, tokens, ple_layer_idx, &ctx, vision)?;

        let mut prof = ForwardProf::new(&target, rows, use_dpos, ple_preloaded, &self.stream)?;

        let tap_req: SpecTapRequest = match self.spec_method {
            SpecMethod::Dflash2 if capture_dflash_taps => self
                .dflash2
                .as_ref()
                .map(Qwen4Drafter::tap_request)
                .unwrap_or(SpecTapRequest::None),
            _ => SpecTapRequest::None,
        };
        let loop_start = self.loop_cfg.loop_start;
        let loop_end = self.loop_cfg.loop_end;

        let mut next_hc_normed = false;
        let all_taps_mask: u8 = (1u8 << QDF2_TAPS) - 1;
        let mut taps_captured_mask: u8 = 0;
        let mut tap_commit_forked = false;

        let body_res: Result<()> = (|| {
            for (vi, v) in visits.iter().enumerate() {
                let l = v.layer;
                self.run_ple_layer_inject(
                    l,
                    &mut target,
                    &g,
                    &ctx,
                    &mut ple_prefetch,
                    &mut prof,
                )?;

                let next_attn_tap_slot: Option<usize> =
                    tap_req.next_attn_tap_slot(l, v.pass, eff_passes, loop_start, loop_end);
                let attn_q8_ready = self.run_attn_hc_pre(
                    l,
                    &g,
                    &ctx,
                    &mut next_hc_normed,
                    next_attn_tap_slot,
                    &mut prof,
                )?;
                if let Some(ti) = next_attn_tap_slot {
                    taps_captured_mask |= 1u8 << ti;
                    if !tap_commit_forked && taps_captured_mask == all_taps_mask {
                        if let (Some(ov), Some(ref mut df2)) =
                            (ctx.overlap_tap_commit, self.dflash2.as_mut())
                        {
                            df2.fork_overlapped_commit_taps_batch(ov, &self.stream)?;
                            tap_commit_forked = true;
                        }
                    }
                }

                match &self.weights.layers[l].mixer {
                    Qwen4MixerWeights::Gdn(_) => {
                        self.run_gdn_layer(
                            LayerMixerStep {
                                layer: l,
                                mixer_idx: v.linear_visit_idx.unwrap(),
                                attn_q8_ready,
                            },
                            &mut target,
                            &g,
                            &ctx,
                            &mut prof,
                        )?;
                    }
                    Qwen4MixerWeights::Qsa(_) => {
                        self.run_qsa_layer(
                            LayerMixerStep {
                                layer: l,
                                mixer_idx: v.full_visit_idx.unwrap(),
                                attn_q8_ready,
                            },
                            &mut target,
                            &g,
                            &ctx,
                            &mut prof,
                        )?;
                    }
                }

                let ffn_q8_ready = self.run_hc_post(l, &g, &ctx, &mut prof)?;

                let post_layer_tap: Option<(usize, Qwen4TapMode)> =
                    tap_req.post_layer_tap(l, v.pass, eff_passes, loop_start, loop_end);
                self.run_moe_layer(
                    MoeLayerStep {
                        layer: l,
                        visit_idx: vi,
                        visits: &visits,
                        ffn_q8_ready,
                        has_post_layer_tap: post_layer_tap.is_some(),
                        overlay,
                    },
                    &g,
                    &ctx,
                    &mut next_hc_normed,
                    &mut prof,
                )?;
                self.run_post_layer_hooks(v, &g, &ctx, post_layer_tap, &mut prof)?;
                if let Some((ti, _)) = post_layer_tap {
                    taps_captured_mask |= 1u8 << ti;
                    if !tap_commit_forked && taps_captured_mask == all_taps_mask {
                        if let (Some(ov), Some(ref mut df2)) =
                            (ctx.overlap_tap_commit, self.dflash2.as_mut())
                        {
                            df2.fork_overlapped_commit_taps_batch(ov, &self.stream)?;
                            tap_commit_forked = true;
                        }
                    }
                }
            }

            match &mut target {
                Qwen4SlotTarget::Single(slot) => {
                    if !use_dpos {
                        slot.pos += rows;
                    }
                }
                Qwen4SlotTarget::SingleTree { .. } => {
                    // Tree speculation advances `slot.pos` by `keep_len` after acceptance & compaction.
                }
                Qwen4SlotTarget::Batch(slots) => {
                    if !use_dpos {
                        for s in slots.iter_mut() {
                            s.pos += 1;
                        }
                    }
                }
                Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                    if !use_dpos {
                        for s in slots.iter_mut() {
                            s.pos += *k_steps;
                        }
                    }
                }
                Qwen4SlotTarget::PackedSpec { .. } => {
                    if !use_dpos {
                        bail!("PackedSpec requires use_dpos=true");
                    }
                }
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    decode_slots,
                } => {
                    if !use_dpos {
                        prefill.pos += *prefill_rows;
                        for s in decode_slots.iter_mut() {
                            s.pos += 1;
                        }
                    }
                }
                Qwen4SlotTarget::MixedSpec {
                    prefill,
                    prefill_rows,
                    decode_slots,
                    k_steps,
                } => {
                    if !use_dpos {
                        prefill.pos += *prefill_rows;
                        for s in decode_slots.iter_mut() {
                            s.pos += *k_steps;
                        }
                    }
                }
            }

            self.run_lm_head_and_verify(&g, &ctx, next_hc_normed, &mut prof)?;
            Ok(())
        })();

        // Always join `df2.side_stream` back into `self.stream` if forked, even on error,
        // so CUDA Graph capture never exits with an unjoined side stream.
        if tap_commit_forked {
            if let Some(ref df2) = self.dflash2 {
                let join_res = df2.join_overlapped_commit_taps_batch(&self.stream);
                body_res?;
                join_res?;
            } else {
                body_res?;
            }
        } else {
            body_res?;
        }
        prof.report(rows, visits.len(), &self.stream);
        Ok(())
    }

    fn run_post_layer_hooks(
        &mut self,
        v: &barbatos_loader::Qwen4Visit,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        post_layer_tap: Option<(usize, Qwen4TapMode)>,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let l = v.layer;
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let eff_passes = ctx.eff_passes;
        let st = self.stream.raw();
        // Post-core loop exit hook: native looped Qwen4 blend
        if eff_passes > 1 && l + 1 == self.loop_cfg.loop_end {
            let n_bytes = rows * (hc_dim as usize) * 4;
            if v.pass == 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.scratch.h_pass0.as_mut_ptr(),
                        self.scratch.h_cur.as_ptr(),
                        n_bytes,
                        st,
                    )
                })?;
            } else if v.pass + 1 == eff_passes && self.loop_cfg.alpha < 1.0 {
                if self.loop_cfg.adaptive_blend {
                    check(unsafe {
                        ffi::barbatos_qwen4_loop_adaptive_blend_f32(
                            self.scratch.h_pass0.as_ptr() as *const f32,
                            self.scratch.h_cur.as_mut_ptr() as *mut f32,
                            self.scratch.loop_drift.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            hc_c,
                            self.loop_cfg.alpha,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_loop_exit_blend_f32(
                            self.scratch.h_pass0.as_ptr() as *const f32,
                            self.scratch.h_cur.as_mut_ptr() as *mut f32,
                            rows_i * hc_dim,
                            self.loop_cfg.alpha,
                            st,
                        )
                    })?;
                }
            }
        }
        prof.lap(ProfBucket::V4, &self.stream)?;

        // Capture post-layer DFlash2 target hidden-state tap (`OutputHc` or `HcMean` modes)
        if let Some((ti, mode)) = post_layer_tap {
            match mode {
                Qwen4TapMode::OutputHc => {
                    Self::run_hc_pre(
                        g,
                        &mut self.scratch,
                        &self.stream,
                        &self.weights.output_hc,
                        rows_i,
                        false,
                        false,
                    )?;
                    if let Some(ref mut df2) = self.dflash2 {
                        let tap_row_off = ctx.mixed_prefill_rows;
                        let tap_rows = rows - tap_row_off;
                        let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                        let src = unsafe {
                            (self.scratch.branch_in.as_ptr() as *const f32)
                                .add(tap_row_off * QDF2_WIDTH)
                                as *const std::ffi::c_void
                        };
                        let bytes = tap_rows * QDF2_WIDTH * 4;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(dst, src, bytes, st)
                        })?;
                    }
                }
                Qwen4TapMode::HcMean => {
                    if let Some(ref mut df2) = self.dflash2 {
                        let tap_row_off = ctx.mixed_prefill_rows;
                        let tap_rows = (rows - tap_row_off) as i32;
                        let dst = df2.tap_slot_ptr(ti);
                        let src = unsafe {
                            (self.scratch.h_cur.as_ptr() as *const f32)
                                .add(tap_row_off * (hc_c as usize) * (h_dim as usize))
                        };
                        check(unsafe {
                            ffi::barbatos_qwen4_hc_mean_f32(
                                src,
                                dst,
                                tap_rows,
                                h_dim,
                                hc_c,
                                st,
                            )
                        })?;
                    }
                }
                Qwen4TapMode::NextAttnHc => {}
            }
        }
        Ok(())
    }
}
