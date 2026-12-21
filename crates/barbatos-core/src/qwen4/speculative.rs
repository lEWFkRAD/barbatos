//! Speculative decoding verification, commit/rollback, prompt-lookup fallback, and batched DFlash2 verify.

use crate::qwen4::graph_probe::{Bank as GraphBank, Shape as GraphShape};
use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::{
    DraftPenaltyPtrs, OverlapTapCommitSpec, QDF2_BLOCK, QDF2_MAX_DRAFTS, QDF2_RING_CAP,
};

use super::forward::{ForwardChunkOpts, ForwardSpecOpts};
use super::graphs::{
    cuda_free_vram_bytes, evict_one_prefer_pred, graph_capture_min_free_bytes, has_free_vram_bytes,
    max_batch_spec_graph_cache, qwen4_graphs_enabled, QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
};
use super::rejection::{
    sample_discrete, spec_rejection_enabled, target_distribution_from_logits, u01_from_u64,
    DraftTokenDist, DRAFT_DIST_TOPK,
};
use super::sampling::{slot_has_active_penalties, Qwen4SamplingParams, SampleTopKpParamsGpu};
use super::scratch::compute_ple_row_ids;
#[cfg(target_os = "linux")]
use super::slot::KvQuant;
use super::slot::{QsaBatchSlotGpu, Qwen4SlotStateGpu, Qwen4SlotTarget, ACTIVE_QWEN4_LOOP_FP};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod};
use super::{
    qwen4_batch_spec_max_k, Qwen4Executor, QWEN4_BATCH_SPEC_MAX_B_EXTENDED,
    QWEN4_BATCH_SPEC_MAX_B_SPEC24, QWEN4_QSA_MAX_IDX_BLOCKS,
};
#[cfg(target_os = "linux")]
use crate::qwen4_weights::Qwen4MixerWeights;

/// Steady-state small bucket for single-lane (`B=1`) speculative verification (`3` drafts -> `4` rows).
/// Keeping single-lane verify widths bucketed to `{4, 8}` eliminates CUDA graph cache thrashing
/// when `df2_draft_conf` trims across `1..=7` drafts.
const QWEN4_SINGLE_VERIFY_SMALL_DRAFTS: usize = 3;
const QWEN4_SINGLE_VERIFY_SMALL_ROWS: usize = 1 + QWEN4_SINGLE_VERIFY_SMALL_DRAFTS;

/// Bucket a confidence-trimmed single-lane draft count into the two hot verify widths
/// (`3` drafts -> `4` rows, or full `avail` -> `8` rows in steady state) so `slot.verify_graphs`
/// never thrashes across intermediate widths `{2, 3, 5, 6, 7}`.
#[inline]
pub(super) fn bucket_single_verify_drafts(keep: usize, avail: usize) -> usize {
    if avail <= QWEN4_SINGLE_VERIFY_SMALL_DRAFTS {
        avail
    } else if keep <= QWEN4_SINGLE_VERIFY_SMALL_DRAFTS {
        QWEN4_SINGLE_VERIFY_SMALL_DRAFTS
    } else {
        avail
    }
}

/// Plan verification width for a prompt-lookup hit of length `lkp_len` (out of `requested`).
///
/// Preserves the FULL `valid_drafts = lkp_len.min(requested)` (no longer truncating 4..6-token
/// lookup continuations down to 3!) while padding verify rows onto the same `{small, full}` hot
/// verify graph widths (`{4, 8}` in steady state via `bucket_single_verify_drafts`) so MOD-438's
/// verify graph cache never thrashes across intermediate widths `{5, 6, 7}`.
#[inline]
pub(super) fn plan_prompt_lookup_verify(lkp_len: usize, requested: usize) -> (usize, usize) {
    let valid = lkp_len.min(requested);
    let verify_drafts = bucket_single_verify_drafts(valid, requested);
    (valid, verify_drafts)
}

/// Mode tag for `batch_spec_graphs` and `slot.verify_graphs` isolating all combinations of:
/// - `on_device_accept` + `use_rejection` (bits 0..1: `0` = !oda&!rej, `1` = oda&!rej,
///   `2` = oda&rej, `3` = !oda&rej; modes `2` and `3` skip redundant `barbatos_sample_topkp_f32`)
/// - `overlap_tap_commit` (bit 2: `4` when `commit_taps_batch` forks onto `df2.side_stream`)
#[inline]
pub(super) fn spec_verify_mode(
    on_device_accept: bool,
    use_rejection: bool,
    overlap_tap_commit: bool,
) -> u8 {
    let accept_bits = match (on_device_accept, use_rejection) {
        (false, false) => 0u8,
        (true, false) => 1u8,
        (true, true) => 2u8,
        (false, true) => 3u8,
    };
    accept_bits | if overlap_tap_commit { 4u8 } else { 0u8 }
}

/// Whether verify forward should skip the redundant 4-launch `barbatos_sample_topkp_f32`
/// because `barbatos_spec_reject_verify_f32` samples directly from verify logits.
#[inline]
pub(super) fn should_skip_verify_sample_topkp(use_rejection: bool) -> bool {
    use_rejection
}

/// Runtime toggle for on-device speculative accept + folded GDN/PLE commits
/// (`BARBATOS_QWEN4_ON_DEVICE_ACCEPT=0` to disable). Default ON.
#[inline]
pub(crate) fn on_device_accept_enabled() -> bool {
    super::runtime_config::global().on_device_accept
}

/// Runtime toggle overlapping DFlash2 `commit_taps_batch` on `df2.side_stream` during target
/// layers 36..39 + LM head (`BARBATOS_QWEN4_OVERLAP_TAP_COMMIT=0` to disable). Default ON on CUDA.
#[inline]
pub(crate) fn overlap_tap_commit_enabled() -> bool {
    super::runtime_config::global().overlap_tap_commit
}

/// Pad a partial prompt-lookup hit on `B >= 2` up to `n_drafts` using `pad_tok` (with one-hot
/// `DraftTokenDist`) so shorter continuations (e.g. 3..6 tokens when `n_drafts == 7`) are
/// preserved instead of discarded back to GPU drafting.
#[inline]
pub(super) fn pad_batch_lookup_drafts(
    mut lkp: Vec<u32>,
    n_drafts: usize,
    pad_tok: u32,
) -> Option<(Vec<u32>, Vec<DraftTokenDist>)> {
    if lkp.is_empty() || n_drafts == 0 {
        return None;
    }
    lkp.truncate(n_drafts);
    if lkp.len() < n_drafts {
        lkp.resize(n_drafts, pad_tok);
    }
    let dists = lkp.iter().map(|&t| DraftTokenDist::one_hot(t)).collect();
    Some((lkp, dists))
}

/// Runtime toggle for Zero-Sync GPU Draft->Verify handoff (`BARBATOS_QWEN4_ZERO_SYNC_SPEC=0` to disable).
/// Default ON on CUDA when `ON_DEVICE_ACCEPT=1`, GPU-resident PLE & token_embd, and hot verify graph!
#[inline]
pub(crate) fn zero_sync_spec_enabled() -> bool {
    super::runtime_config::global().zero_sync_spec
}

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
    /// Enqueue the capture-safe on-device accept/reject + GDN SSM commit + GDN conv commit +
    /// PLE conv commit tail for batched speculative verification (`B >= 2`).
    /// All buffer pointers (`batch_gdn_ptrs`, `batch_ple_ptrs`, `batch_spec.*`, `reject_*`)
    /// are fixed device allocations, so this tail folds directly into `batch_spec_graphs`.
    fn launch_batch_spec_on_device_accept_and_commit(
        &mut self,
        b_len: usize,
        k_steps: usize,
        n_lin_visits: usize,
        use_rejection: bool,
    ) -> Result<()> {
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let bsnap = self
            .batch_spec
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
        let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
        let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
        let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
        let gdn_fp16 = super::qwen4_gdn_state_fp16();
        if use_rejection {
            #[cfg(not(target_os = "macos"))]
            check(unsafe {
                ffi::barbatos_spec_reject_verify_f32(
                    bsnap.verify_logits.as_ptr() as *const f32,
                    self.scratch.reject_draft_ids_dev.as_ptr() as *const i32,
                    self.scratch.reject_q_ids_dev.as_ptr() as *const i32,
                    self.scratch.reject_q_probs_dev.as_ptr() as *const f32,
                    std::ptr::null(),
                    self.scratch.sample_params_dev.as_ptr(),
                    b_len as i32,
                    k_steps as i32,
                    g.n_vocab as i32,
                    self.scratch.reject_out_tokens_dev.as_mut_ptr() as *mut i32,
                    bsnap.keep_lens_dev.as_mut_ptr() as *mut i32,
                    st,
                )
            })?;
        } else {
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
        }
        check(unsafe {
            if gdn_fp16 {
                ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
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
            } else {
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
            }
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
                bsnap.ple_max_snaps as i32,
                ple_step_elems as i32,
                st,
            )
        })?;
        Ok(())
    }

    /// Enqueue the capture-safe on-device accept/reject + GDN SSM (saving `gdn_ssm_base` when
    /// allocated for mid-block TIR rollback safety!) + GDN conv + PLE conv commit tail for
    /// single-lane (`B=1`) speculative verification so all 4 fold directly into `slot.verify_graphs`.
    #[cfg(target_os = "linux")]
    fn launch_single_spec_on_device_accept_and_commit(
        &mut self,
        slot: &Qwen4SlotStateGpu,
        rows: usize,
        n_lin_visits: usize,
        use_rejection: bool,
    ) -> Result<()> {
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let snap = self
            .spec_snap
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("single spec scratch not allocated"))?;
        let n_lin_active = n_lin_visits.min(snap.n_lin_alloc);
        let save_base_ptr = snap
            .gdn_ssm_base
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32);
        let gdn_fp16 = super::qwen4_gdn_state_fp16();
        if use_rejection {
            check(unsafe {
                ffi::barbatos_spec_reject_verify_f32(
                    snap.verify_logits.as_ptr() as *const f32,
                    self.scratch.reject_draft_ids_dev.as_ptr() as *const i32,
                    self.scratch.reject_q_ids_dev.as_ptr() as *const i32,
                    self.scratch.reject_q_probs_dev.as_ptr() as *const f32,
                    self.scratch.reject_valid_drafts_dev.as_ptr() as *const i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    1,
                    rows as i32,
                    g.n_vocab as i32,
                    self.scratch.reject_out_tokens_dev.as_mut_ptr() as *mut i32,
                    self.scratch.reject_keep_lens_dev.as_mut_ptr() as *mut i32,
                    st,
                )
            })?;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_spec_accept_batch_i32(
                    self.scratch.tok_ids.as_ptr() as *const i32,
                    snap.verify_argmax.as_ptr() as *const i32,
                    self.scratch.reject_keep_lens_dev.as_mut_ptr() as *mut i32,
                    1,
                    rows as i32,
                    st,
                )
            })?;
        }
        check(unsafe {
            if gdn_fp16 {
                ffi::barbatos_qwen4_gdn_commit_all_dev_keep_fp16state_f32(
                    slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                    save_base_ptr,
                    snap.gdn_log_all.as_ptr() as *const f32,
                    self.scratch.reject_keep_lens_dev.as_ptr() as *const i32,
                    n_lin_active as i32,
                    QDF2_BLOCK as i32,
                    g.ssm_key_heads as i32,
                    g.ssm_val_heads as i32,
                    st,
                )
            } else {
                ffi::barbatos_qwen4_gdn_commit_all_dev_keep_f32(
                    slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                    save_base_ptr,
                    snap.gdn_log_all.as_ptr() as *const f32,
                    self.scratch.reject_keep_lens_dev.as_ptr() as *const i32,
                    n_lin_active as i32,
                    QDF2_BLOCK as i32,
                    g.ssm_key_heads as i32,
                    g.ssm_val_heads as i32,
                    st,
                )
            }
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_gdn_conv_commit_all_dev_keep_f32(
                slot.gdn_conv_ptrs.as_ptr() as *const u64,
                snap.gdn_conv_snaps_all.as_ptr() as *const f32,
                self.scratch.reject_keep_lens_dev.as_ptr() as *const i32,
                n_lin_active as i32,
                rows as i32,
                QDF2_MAX_DRAFTS as i32,
                snap.conv_step_elems as i32,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_ple_conv_commit_batch_f32(
                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                snap.ple_conv_snaps.as_ptr() as *const f32,
                self.scratch.reject_keep_lens_dev.as_ptr() as *const i32,
                1,
                rows as i32,
                QDF2_MAX_DRAFTS as i32,
                ple_step_elems as i32,
                st,
            )
        })?;
        Ok(())
    }

    /// Enqueue the capture-safe GPU post-accept compaction & commit tail for DDTree + Twig
    /// single-lane (`B=1`, `T <= 24`) tree speculative decoding:
    /// 1. QSA KV + indexer compaction across all `n_qsa_visits` in 1 launch (`pos0 + accepted_nodes[r] -> pos0 + r`)
    /// 2. GDN SSM replay across all `n_lin_visits` in 1 launch (preserving `ssm_base` when allocated)
    /// 3. GDN conv1d snapshot commit across all `n_lin_visits` in 1 launch
    /// 4. PLE dilated conv history snapshot commit in 1 launch
    #[cfg(target_os = "linux")]
    fn launch_single_tree_commit_tail(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        n_lin_visits: usize,
        n_qsa_visits: usize,
        use_dev_keep_len: bool,
        keep_len_host: usize,
        pos0: usize,
    ) -> Result<()> {
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ts = self
            .tree_spec
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("tree_spec scratch not allocated"))?;
        let n_lin_active = n_lin_visits.min(ts.n_lin_alloc);
        let n_qsa_active = n_qsa_visits.min(ts.n_qsa_alloc);
        let max_nodes_i = ts.max_tree_nodes as i32;
        let accepted_nodes_ptr = ts.accepted_nodes_dev.as_ptr() as *const i32;
        let keep_len_dev_ptr = if use_dev_keep_len {
            ts.keep_len_dev.as_ptr() as *const i32
        } else {
            std::ptr::null()
        };
        let keep_len_h_i = if use_dev_keep_len {
            0
        } else {
            keep_len_host as i32
        };
        let pos_dev_ptr = self.scratch.d_pos.as_ptr() as *const i32;
        let kv4 = slot.kv_quant == KvQuant::Nvfp4;
        if n_qsa_active > 0 {
            check(unsafe {
                if kv4 {
                    ffi::barbatos_qwen4_qsa_tree_compact_kv_nvfp4_f32(
                        ts.qsa_slots_dev.as_ptr(),
                        ts.qsa_idx_k_norm_ptrs_dev.as_ptr() as *const u64,
                        ts.qsa_idx_k_save_all.as_ptr() as *const f32,
                        accepted_nodes_ptr,
                        keep_len_dev_ptr,
                        keep_len_h_i,
                        pos0 as i32,
                        pos_dev_ptr,
                        n_qsa_active as i32,
                        max_nodes_i,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                } else {
                    ffi::barbatos_qwen4_qsa_tree_compact_kv_f32(
                        ts.qsa_slots_dev.as_ptr(),
                        ts.qsa_idx_k_norm_ptrs_dev.as_ptr() as *const u64,
                        ts.qsa_idx_k_save_all.as_ptr() as *const f32,
                        accepted_nodes_ptr,
                        keep_len_dev_ptr,
                        keep_len_h_i,
                        pos0 as i32,
                        pos_dev_ptr,
                        n_qsa_active as i32,
                        max_nodes_i,
                        g.n_head_kv as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                }
            })?;
        }
        let save_base_ptr = ts
            .gdn_ssm_base
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr() as *mut f32);
        let gdn_fp16 = super::qwen4_gdn_state_fp16();
        if n_lin_active > 0 {
            check(unsafe {
                if gdn_fp16 {
                    ffi::barbatos_qwen4_gdn_commit_tree_all_fp16state_f32(
                        slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                        save_base_ptr,
                        ts.gdn_log_all.as_ptr() as *const f32,
                        accepted_nodes_ptr,
                        keep_len_dev_ptr,
                        keep_len_h_i,
                        n_lin_active as i32,
                        max_nodes_i,
                        0,
                        g.ssm_key_heads as i32,
                        g.ssm_val_heads as i32,
                        g.ssm_head_dim as i32,
                        st,
                    )
                } else {
                    ffi::barbatos_qwen4_gdn_commit_tree_all_f32(
                        slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                        save_base_ptr,
                        ts.gdn_log_all.as_ptr() as *const f32,
                        accepted_nodes_ptr,
                        keep_len_dev_ptr,
                        keep_len_h_i,
                        n_lin_active as i32,
                        max_nodes_i,
                        0,
                        g.ssm_key_heads as i32,
                        g.ssm_val_heads as i32,
                        g.ssm_head_dim as i32,
                        st,
                    )
                }
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_commit_tree_all_f32(
                    slot.gdn_conv_ptrs.as_ptr() as *const u64,
                    ts.gdn_conv_snaps_all.as_ptr() as *const f32,
                    accepted_nodes_ptr,
                    keep_len_dev_ptr,
                    keep_len_h_i,
                    n_lin_active as i32,
                    max_nodes_i,
                    ts.conv_step_elems as i32,
                    st,
                )
            })?;
        }
        check(unsafe {
            ffi::barbatos_qwen4_ple_conv_commit_tree_f32(
                slot.ple_conv_hist.as_mut_ptr() as *mut f32,
                ts.ple_conv_snaps.as_ptr() as *const f32,
                accepted_nodes_ptr,
                keep_len_dev_ptr,
                keep_len_h_i,
                max_nodes_i,
                (g.hc_count * g.n_embd) as i32,
                st,
            )
        })?;
        Ok(())
    }

    /// Execute ONE 100% lossless DDTree + Twig Hybrid Tree Speculative Decoding step (`B=1`, `T <= 24`,
    /// up to `4` branches, depth `<= 8`), cleanly opt-in via `BARBATOS_QWEN4_TREE_SPEC=1`:
    /// - Single DFlash2 forward pass + GPU DDTree bilinear beam selector (`barbatos_qdf2_select_tree_f32`).
    /// - Single CUDA-Graphed target verification pass over all `T` tree nodes (PLE tree row IDs +
    ///   PLE dilated conv tree + GDN Twig zero-snapshot multi-branch recurrence + QSA ancestor-mask
    ///   attention + existing dense/HC/MoE/LM-head paths).
    /// - Greedy (`temperature <= 0`): on-device `barbatos_spec_tree_accept_greedy_i32` + QSA/GDN/PLE
    ///   compaction & commits ALL folded into ONE CUDA Graph (`slot.tree_verify_graphs`, 1 sync!).
    /// - Sampled (`temperature > 0`): exact lossless SpecInfer multi-child sequential rejection sampling
    ///   over visited winning-path target logits + GPU QSA/GDN/PLE compaction & commits!
    /// - Non-contiguous winning DFlash2 tap commit via `commit_taps_indexed`.
    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_arguments)]
    fn speculative_step_tree_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        n_drafts: usize,
        tree_nodes: usize,
        sampling: Qwen4SamplingParams,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Qwen4SpecStepResult> {
        let pos0 = slot.pos;
        let prev_ple_ctx = slot.ple_prev_tokens;
        let eff_passes = self.effective_passes();
        let (visits, n_lin_visits, n_qsa_visits) =
            barbatos_loader::Qwen4ModelGeometry::build_visits(
                self.weights.geometry.n_layers,
                self.loop_cfg.loop_start,
                self.loop_cfg.loop_end,
                eff_passes,
                &self.weights.geometry.full_pattern,
            );
        if self.tree_spec.is_none() {
            self.tree_spec = Some(super::scratch::Qwen4TreeSpecBuf::alloc(
                &self.weights,
                self.max_passes,
            )?);
        }

        // 1. Stage penalties (for both DFlash2 draft and all `tree_nodes` verify rows) + per-node
        // independent GPU sampling params (exact greedy when temp<=0; exact lossless SpecInfer
        // multi-child rejection coupling when temp>0 via distinct sibling children + independent
        // per-node target draws `y_u ~ p(.|u)` folded into ONE CUDA Graph!).
        let has_pen = slot_has_active_penalties(slot, sampling);
        self.stage_penalties_for_single_slot(slot, sampling, tree_nodes)?;
        let pen_ptrs = if has_pen {
            let draft_desc_bytes =
                n_drafts * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
            self.scratch.draft_pen_descs_dev.copy_from_host_async(
                &self.scratch.pen_descs_pinned.as_slice()[..draft_desc_bytes],
                &self.stream,
            )?;
            Some(DraftPenaltyPtrs {
                descs_dev: self.scratch.draft_pen_descs_dev.as_ptr(),
                ids_dev: self.scratch.pen_ids_dev.as_ptr() as *const i32,
                counts_dev: self.scratch.pen_counts_dev.as_ptr() as *const u16,
            })
        } else {
            None
        };
        {
            let sp_bytes = tree_nodes * std::mem::size_of::<SampleTopKpParamsGpu>();
            unsafe {
                let params_p = std::slice::from_raw_parts_mut(
                    self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                    tree_nodes,
                );
                for (i, slot_p) in params_p.iter_mut().enumerate().take(tree_nodes) {
                    *slot_p = Self::make_sample_param_gpu(
                        sampling,
                        ((pos0 + i) as u64)
                            ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            ^ (slot.slot_uid << 24),
                        true,
                    );
                }
            }
            self.scratch.sample_params_dev.copy_from_host_async(
                &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
                &self.stream,
            )?;
        }

        // 2. Single DFlash2 forward pass + GPU DDTree bilinear beam selector -> `tree_meta_dev`.
        let tree_meta_ptr = self.tree_spec.as_mut().unwrap().tree_meta_dev.as_mut_ptr()
            as *mut ffi::BarbatosQwen4TreeMeta;
        {
            let df2_slot = slot.spec.dflash2.as_mut().ok_or_else(|| {
                anyhow::anyhow!("DFlash2 slot state uninitialized during DDTree draft")
            })?;
            let df2 = self.dflash2.as_mut().unwrap();
            df2.draft_tree_async_gpu(
                df2_slot,
                anchor_token,
                pos0,
                n_drafts,
                tree_nodes,
                super::QWEN4_TREE_SPEC_MAX_BRANCHES,
                &self.weights,
                pen_ptrs,
                tree_meta_ptr,
                &self.stream,
            )?;
        }

        // 3. Stage dynamic `d_pos`, `prev_ple_ctx_dev`, and per-visit QSA compaction tables.
        unsafe {
            *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos0 as i32;
        }
        self.scratch
            .d_pos
            .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;
        {
            let ts = self.tree_spec.as_mut().unwrap();
            let n_qsa_active = n_qsa_visits.min(ts.n_qsa_alloc);
            unsafe {
                let ctx_p = std::slice::from_raw_parts_mut(
                    ts.prev_ple_ctx_pinned.as_mut_ptr() as *mut i32,
                    2,
                );
                ctx_p[0] = prev_ple_ctx[0] as i32;
                ctx_p[1] = prev_ple_ctx[1] as i32;
                let qsa_p = std::slice::from_raw_parts_mut(
                    ts.qsa_slots_pinned.as_mut_ptr() as *mut QsaBatchSlotGpu,
                    n_qsa_active,
                );
                let norm_p = std::slice::from_raw_parts_mut(
                    ts.qsa_idx_k_norm_ptrs_pinned.as_mut_ptr() as *mut u64,
                    n_qsa_active,
                );
                for v in &visits {
                    if let Some(f_idx) = v.full_visit_idx {
                        if f_idx < n_qsa_active {
                            qsa_p[f_idx] = QsaBatchSlotGpu {
                                k_cache: slot.qsa_k[f_idx].as_ptr() as u64,
                                v_cache: slot.qsa_v[f_idx].as_ptr() as u64,
                                idx_k_raw_cache: slot.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                                idx_k_blk_cache: slot.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                                max_ctx: slot.max_ctx as i32,
                                pad: 0,
                                k_scl: slot
                                    .qsa_k_scl
                                    .get(f_idx)
                                    .map(|b| b.as_ptr() as u64)
                                    .unwrap_or(0),
                                v_scl: slot
                                    .qsa_v_scl
                                    .get(f_idx)
                                    .map(|b| b.as_ptr() as u64)
                                    .unwrap_or(0),
                            };
                            let norm_ptr = match &self.weights.layers[v.layer].mixer {
                                Qwen4MixerWeights::Qsa(qsa) => qsa.idx_k_norm.as_ptr() as u64,
                                Qwen4MixerWeights::Gdn(_) => 0,
                            };
                            norm_p[f_idx] = norm_ptr;
                        }
                    }
                }
            }
            ts.prev_ple_ctx_dev
                .copy_from_host_async(&ts.prev_ple_ctx_pinned.as_slice()[..8], &self.stream)?;
            if n_qsa_active > 0 {
                let qsa_bytes = n_qsa_active * std::mem::size_of::<QsaBatchSlotGpu>();
                let norm_bytes = n_qsa_active * 8;
                ts.qsa_slots_dev.copy_from_host_async(
                    &ts.qsa_slots_pinned.as_slice()[..qsa_bytes],
                    &self.stream,
                )?;
                ts.qsa_idx_k_norm_ptrs_dev.copy_from_host_async(
                    &ts.qsa_idx_k_norm_ptrs_pinned.as_slice()[..norm_bytes],
                    &self.stream,
                )?;
            }
        }

        let ple_idx = self.ple_layer_idx()?;
        let ple_const_opt: Option<ffi::BarbatosQwen4PleHashConst> = ple_idx
            .and_then(|idx| self.weights.layers[idx].ple.as_ref())
            .map(|ple_w| {
                let mut vs = [0i64; 16];
                let mut offs = [0i64; 16];
                vs.copy_from_slice(&ple_w.vocab_sizes);
                offs.copy_from_slice(&ple_w.offsets);
                ffi::BarbatosQwen4PleHashConst {
                    multipliers: ple_w.multipliers,
                    vocab_sizes: vs,
                    offsets: offs,
                }
            });

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        slot.ensure_kv_writable_range(pos0, pos0 + tree_nodes, &self.stream)?;
        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = false;

        let dummy_tokens = [0u32; super::QWEN4_TREE_SPEC_MAX_NODES];
        let spec_opts = ForwardSpecOpts {
            skip_verify_sample_topkp: false,
            overlap_tap_commit: None,
        };
        let use_verify_graph =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        // Both greedy (temp<=0) and sampled (temp>0) execute the exact same 1-graph GPU pipeline
        // (`apply_penalties_and_sample_topkp` -> `spec_tree_accept_greedy` -> folded commits),
        // sharing a single captured CUDA Graph!
        let tree_mode = 0u8;
        let gkey = (
            self.graph_config_key_with_overlay(true, overlay),
            slot.slot_uid,
            tree_nodes,
            tree_mode,
        );
        let shape = GraphShape::new(GraphBank::SlotVerify, 1, tree_nodes, true);

        let launch_tree_verify_body = |exec: &mut Self,
                                       slot: &mut Qwen4SlotStateGpu|
         -> Result<()> {
            let (ple_out_ptr, ple_const_ptr) = if let Some(ref pc) = ple_const_opt {
                (
                    exec.scratch.ple_row_ids.as_mut_ptr() as *mut u64,
                    pc as *const ffi::BarbatosQwen4PleHashConst,
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null())
            };
            {
                let ts = exec.tree_spec.as_ref().unwrap();
                check(unsafe {
                    ffi::barbatos_qwen4_ple_tree_row_ids_u64(
                        ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta,
                        ts.prev_ple_ctx_dev.as_ptr() as *const i32,
                        0,
                        0,
                        slot.eos_token_id as i32,
                        ple_const_ptr,
                        tree_nodes as i32,
                        exec.weights.geometry.n_vocab as i32,
                        exec.scratch.tok_ids.as_mut_ptr() as *mut i32,
                        ple_out_ptr,
                        exec.stream.raw(),
                    )
                })?;
            }
            exec.forward_chunk_inner(
                Qwen4SlotTarget::SingleTree { slot, tree_nodes },
                &dummy_tokens[..tree_nodes],
                ForwardChunkOpts {
                    use_dpos: true,
                    ple_preloaded: true,
                    capture_spec_snaps: true,
                    capture_dflash_taps: true,
                    overlay,
                    spec: spec_opts,
                    ..Default::default()
                },
            )?;
            {
                let ts = exec.tree_spec.as_mut().unwrap();
                check(unsafe {
                    ffi::barbatos_spec_tree_accept_greedy_i32(
                        ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta,
                        ts.verify_argmax.as_ptr() as *const i32,
                        ts.accepted_nodes_dev.as_mut_ptr() as *mut i32,
                        ts.accepted_tokens_dev.as_mut_ptr() as *mut i32,
                        ts.keep_len_dev.as_mut_ptr() as *mut i32,
                        exec.stream.raw(),
                    )
                })?;
            }
            exec.launch_single_tree_commit_tail(slot, n_lin_visits, n_qsa_visits, true, 0, pos0)?;
            Ok(())
        };

        // 4. Launch tree verify (+ folded greedy accept & commits) via CUDA Graph or eager fallback.
        let mut ran_via_graph = false;
        if use_verify_graph {
            if let Some(graph) = slot.tree_verify_graphs.get_touch(&gkey) {
                graph.launch(&self.stream)?;
                self.graph_probe.hit(shape);
                slot.graph_replays += 1;
                ran_via_graph = true;
            } else {
                self.graph_probe.miss(shape);
                let min_free = graph_capture_min_free_bytes();
                let mut can_capture = has_free_vram_bytes(min_free);
                if !can_capture {
                    let _ = self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                    can_capture = has_free_vram_bytes(min_free);
                }
                if can_capture {
                    let mut measurement = self.graph_probe.start();
                    self.stream.sync()?;
                    measurement.synced();
                    CudaGraphExec::begin_capture(&self.stream)?;
                    let cap_res = launch_tree_verify_body(self, slot);
                    measurement.recorded();
                    let graph = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match graph {
                        Ok(graph) => {
                            let before_insert = slot.tree_verify_graphs.len().saturating_add(1);
                            slot.tree_verify_graphs.evict_lru_for_insert(
                                &gkey,
                                QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
                            );
                            graph.launch(&self.stream)?;
                            slot.tree_verify_graphs.insert_mru(
                                gkey,
                                graph,
                                QWEN4_MAX_SLOT_VERIFY_GRAPH_CACHE,
                            );
                            self.graph_probe.filled(
                                shape,
                                measurement,
                                before_insert.saturating_sub(slot.tree_verify_graphs.len()),
                            );
                            slot.graph_captures += 1;
                            ran_via_graph = true;
                        }
                        Err(e) => {
                            let evicted =
                                self.evict_executor_graphs_for_vram() + slot.clear_cached_graphs();
                            tracing::warn!(
                                slot_uid = slot.slot_uid,
                                tree_nodes,
                                evicted,
                                error = %e,
                                "tree speculative verify CUDA graph instantiate failed; falling back to eager"
                            );
                        }
                    }
                }
            }
        }
        if !ran_via_graph {
            launch_tree_verify_body(self, slot)?;
        }

        // 5. Read back acceptance result (1 single 836-byte pinned D2H + 1 sync for BOTH greedy
        // and sampled! Eliminates all 248K FP32 logits D2H copies and CPU softmax overhead).
        let meta_bytes = std::mem::size_of::<ffi::BarbatosQwen4TreeMeta>();
        {
            let ts = self.tree_spec.as_mut().unwrap();
            ts.keep_len_dev
                .copy_to_host_async(&mut ts.keep_len_pinned.as_mut_slice()[..4], &self.stream)?;
            ts.accepted_nodes_dev.copy_to_host_async(
                &mut ts.accepted_nodes_pinned.as_mut_slice()[..8 * 4],
                &self.stream,
            )?;
            ts.accepted_tokens_dev.copy_to_host_async(
                &mut ts.accepted_tokens_pinned.as_mut_slice()[..8 * 4],
                &self.stream,
            )?;
            ts.tree_meta_dev.copy_to_host_async(
                &mut ts.tree_meta_pinned.as_mut_slice()[..meta_bytes],
                &self.stream,
            )?;
        }
        self.stream.sync()?;
        let (tree_meta, accepted_nodes, accepted_tokens): (
            ffi::BarbatosQwen4TreeMeta,
            Vec<usize>,
            Vec<u32>,
        ) = {
            let ts = self.tree_spec.as_ref().unwrap();
            let tree_meta =
                unsafe { *(ts.tree_meta_pinned.as_ptr() as *const ffi::BarbatosQwen4TreeMeta) };
            let keep_len = unsafe { *(ts.keep_len_pinned.as_ptr() as *const i32) }
                .clamp(1, ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH as i32)
                as usize;
            let nodes_i32 = unsafe {
                std::slice::from_raw_parts(
                    ts.accepted_nodes_pinned.as_ptr() as *const i32,
                    keep_len,
                )
            };
            let toks_i32 = unsafe {
                std::slice::from_raw_parts(
                    ts.accepted_tokens_pinned.as_ptr() as *const i32,
                    keep_len,
                )
            };
            let nodes = nodes_i32
                .iter()
                .map(|&u| u.clamp(0, (tree_nodes - 1) as i32) as usize)
                .collect();
            let toks = toks_i32.iter().map(|&t| t.max(0) as u32).collect();
            (tree_meta, nodes, toks)
        };

        // 6. Finalize slot position, PLE history, and non-contiguous DFlash2 tap commit!
        let keep_len = accepted_nodes.len();
        let verified_block: Vec<u32> = accepted_nodes
            .iter()
            .map(|&u| tree_meta.tok_ids[u].max(0) as u32)
            .collect();
        slot.pos = pos0 + keep_len;
        slot.ple_prev_tokens = if keep_len >= 2 {
            [verified_block[keep_len - 2], verified_block[keep_len - 1]]
        } else {
            [prev_ple_ctx[1], verified_block[0]]
        };
        if let (Some(ref mut df2), Some(ref mut df2_slot)) =
            (self.dflash2.as_mut(), slot.spec.dflash2.as_mut())
        {
            df2.commit_taps_indexed(df2_slot, &accepted_nodes, pos0, &self.stream)?;
            df2.record_accept(1, keep_len as u64);
        }

        Ok(Qwen4SpecStepResult {
            tokens: accepted_tokens,
            pos0,
            prev_ple_ctx,
            verified_block,
            n_committed: keep_len,
        })
    }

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
        let gdn_fp16 = super::qwen4_gdn_state_fp16();
        check(unsafe {
            if gdn_fp16 {
                ffi::barbatos_qwen4_gdn_commit_all_fp16state_f32(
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
            } else {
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
            }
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
    /// Whether `rollback_to_verify_step` would currently be accepted for
    /// `slot` with a keep_block of `keep_len` tokens. Mirrors every rejection
    /// condition in `commit_verify_step(from_base=true)` so callers can check
    /// BEFORE constructing a rollback: tree-spec and batched-spec steps commit
    /// through their own graph paths and never record a single-lane verify
    /// step here (`last_spec_slot_uid` stays `None` / `last_spec_was_batch`),
    /// so a mid-block rollback against one of their blocks is ALWAYS rejected
    /// and must never be attempted.
    pub fn rollback_available(&self, slot: &Qwen4SlotStateGpu, keep_len: usize) -> bool {
        !self.last_spec_was_batch
            && self.last_spec_slot_uid == Some(slot.slot_uid)
            && (1..QDF2_BLOCK).contains(&keep_len)
            && keep_len < self.last_spec_verify_rows
            && self
                .spec_snap
                .as_ref()
                .is_some_and(|s| s.gdn_ssm_base.is_some())
    }

    pub fn rollback_to_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
    ) -> Result<()> {
        self.commit_verify_step(slot, pos0, prev_ple_ctx, keep_block, true, true)?;
        slot.prompt_lookup_index.truncate(pos0 + keep_block.len());
        Ok(())
    }

    /// Execute ONE exact greedy DFlash2 Block-8 speculative step (draft up to `max_drafts <= 7`
    /// tokens in ~0.5 ms, verify `[anchor, drafts...]` in ONE batched forward pass with per-step
    /// GDN/PLE snapshots, roll back to exact `n_committed`, and commit verified taps!).
    /// Prompt-Lookup n-gram suffix matcher (inspired by qwengine): scans recent prompt+output history
    /// for the latest matching 6-token or 4-token suffix ending at `anchor_token`, proposing up to
    /// `n_drafts` continuation tokens in <3us on CPU (skips entire 5-layer GPU draft pass!).
    #[cfg(test)]
    pub(super) fn prompt_lookup_draft(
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
                    let min_avail = n_drafts.clamp(1, 3);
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
                    && pos0.checked_add(2).is_some_and(|end| end <= eff_max_ctx)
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
            let next_tok =
                self.forward_tokens_sampled_with_overlay(slot, &[anchor_token], sampling, overlay)?;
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

        // 1. Full-262K O(1) Prompt-Lookup fast path (+ fast L1-resident 3-gram tail fallback for B=1),
        //    else active `Qwen4Drafter` (zero-sync GPU Draft->Verify bridge when hot, or synced fallback).
        let allow_lookup = !super::runtime_config::global().disable_lookup;
        let conf_thresh = self.df2_draft_conf;
        let use_rejection = cfg!(not(target_os = "macos"))
            && sampling.temperature > 0.0
            && spec_rejection_enabled();
        let use_verify_graph =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        let is_cuda = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Cuda;
        let single_on_device_accept = cfg!(target_os = "linux")
            && on_device_accept_enabled()
            && (use_verify_graph || self.weights.token_embd.is_some());
        let capture_df2_taps = self.spec_method == SpecMethod::Dflash2;
        let overlap_want = overlap_tap_commit_enabled()
            && is_cuda
            && capture_df2_taps
            && self.dflash2.is_some()
            && slot
                .spec
                .dflash2
                .as_ref()
                .map(|d| d.cap == QDF2_RING_CAP)
                .unwrap_or(false);
        let verify_mode_pre =
            spec_verify_mode(single_on_device_accept, use_rejection, overlap_want);
        let rows_pre = 1 + n_drafts;
        let gkey_pre = (
            self.graph_config_key_with_overlay(capture_df2_taps, overlay),
            slot.slot_uid,
            rows_pre,
            verify_mode_pre,
        );

        let mut penalties_staged_for_rows = 0usize;
        let mut zero_sync_used = false;
        let mut draft_ids: Vec<u32> = Vec::new();
        let mut draft_dists: Vec<DraftTokenDist> = Vec::new();
        let valid_drafts: usize;
        let rows: usize;
        let mut block: Vec<u32> = Vec::new();

        let lkp_hit = allow_lookup
            .then(|| {
                slot.prompt_lookup_index
                    .query_and_sync_b1(history, anchor_token, n_drafts)
            })
            .flatten();

        // Opt-in DDTree + Twig Hybrid Tree Speculative Decoding (`BARBATOS_QWEN4_TREE_SPEC=sampled|1`).
        // Leaves linear B=1 path 100% untouched when disabled (or on greedy when set to `sampled`).
        #[cfg(target_os = "linux")]
        if super::qwen4_tree_spec_active_for_sampling(sampling.temperature)
            && lkp_hit.is_none()
            && n_drafts >= 2
            && self.spec_method == SpecMethod::Dflash2
            && self.weights.ple_table_gpu.is_some()
            && self.weights.token_embd.is_some()
            && self
                .dflash2
                .as_ref()
                .map(|d| d.can_async_gpu_draft())
                .unwrap_or(false)
            && crate::qwen4_dflash2::draft_fits_one_launch(
                1,
                n_drafts,
                super::qwen4_batch_spec_max_b(),
            )
        {
            let tree_nodes = super::qwen4_tree_spec_nodes();
            if pos0
                .checked_add(tree_nodes)
                .is_some_and(|end| end <= eff_max_ctx)
            {
                return self.speculative_step_tree_sampled(
                    slot,
                    anchor_token,
                    n_drafts,
                    tree_nodes,
                    sampling,
                    overlay,
                );
            }
        }

        let can_zero_sync = cfg!(target_os = "linux")
            && lkp_hit.is_none()
            && zero_sync_spec_enabled()
            && single_on_device_accept
            && use_verify_graph
            && slot.verify_graphs.contains_key(&gkey_pre)
            && self.weights.ple_table_gpu.is_some()
            && self.weights.token_embd.is_some()
            && self
                .dflash2
                .as_ref()
                .map(|d| d.can_async_gpu_draft())
                .unwrap_or(false)
            && crate::qwen4_dflash2::draft_fits_one_launch(
                1,
                n_drafts,
                super::qwen4_batch_spec_max_b(),
            );

        if can_zero_sync {
            #[cfg(target_os = "linux")]
            {
                let has_pen = slot_has_active_penalties(slot, sampling);
                let pen_ptrs = if has_pen {
                    let stage_rows = 1 + n_drafts;
                    self.stage_penalties_for_single_slot(slot, sampling, stage_rows)?;
                    let draft_desc_bytes = n_drafts
                        * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
                    self.scratch.draft_pen_descs_dev.copy_from_host_async(
                        &self.scratch.pen_descs_pinned.as_slice()[..draft_desc_bytes],
                        &self.stream,
                    )?;
                    penalties_staged_for_rows = stage_rows;
                    Some(DraftPenaltyPtrs {
                        descs_dev: self.scratch.draft_pen_descs_dev.as_ptr(),
                        ids_dev: self.scratch.pen_ids_dev.as_ptr() as *const i32,
                        counts_dev: self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    })
                } else {
                    None
                };
                let draft_sp_arr = use_rejection.then(|| {
                    let gpu_p = Self::make_sample_param_gpu(
                        sampling,
                        (pos0 as u64) ^ 0x4446_3251_0000_0001u64,
                        true,
                    );
                    [(sampling, gpu_p)]
                });
                let df2_slot = slot.spec.dflash2.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("DFlash2 slot state uninitialized during zero-sync B=1 draft")
                })?;
                let df2 = self.dflash2.as_mut().unwrap();
                let mut df2_refs = [df2_slot];
                let async_draft = df2.draft_block_many_async_gpu(
                    &mut df2_refs,
                    &[anchor_token],
                    &[pos0],
                    n_drafts,
                    &self.weights,
                    pen_ptrs,
                    draft_sp_arr.as_ref().map(|a| a.as_slice()),
                    &self.stream,
                )?;
                unsafe {
                    let meta_p = std::slice::from_raw_parts_mut(
                        self.scratch.bridge_meta_pinned.as_mut_ptr()
                            as *mut ffi::BarbatosQwen4DraftBridgeMeta,
                        1,
                    );
                    meta_p[0] = ffi::BarbatosQwen4DraftBridgeMeta {
                        anchor: anchor_token as i32,
                        prev0: slot.ple_prev_tokens[0] as i32,
                        prev1: slot.ple_prev_tokens[1] as i32,
                        eos_id: slot.eos_token_id as i32,
                        gpu_lane_idx: 0,
                        pad: 0,
                    };
                }
                let meta_bytes = std::mem::size_of::<ffi::BarbatosQwen4DraftBridgeMeta>();
                self.scratch.bridge_meta_dev.copy_from_host_async(
                    &self.scratch.bridge_meta_pinned.as_slice()[..meta_bytes],
                    &self.stream,
                )?;
                let ple_idx = self.ple_layer_idx()?;
                let ple_const_opt: Option<ffi::BarbatosQwen4PleHashConst> = ple_idx
                    .and_then(|idx| self.weights.layers[idx].ple.as_ref())
                    .map(|ple_w| {
                        let mut vs = [0i64; 16];
                        let mut offs = [0i64; 16];
                        vs.copy_from_slice(&ple_w.vocab_sizes);
                        offs.copy_from_slice(&ple_w.offsets);
                        ffi::BarbatosQwen4PleHashConst {
                            multipliers: ple_w.multipliers,
                            vocab_sizes: vs,
                            offsets: offs,
                        }
                    });
                let (ple_out_ptr, ple_const_ptr) = if let Some(ref pc) = ple_const_opt {
                    (
                        self.scratch.ple_row_ids.as_mut_ptr() as *mut u64,
                        pc as *const ffi::BarbatosQwen4PleHashConst,
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null())
                };
                check(unsafe {
                    ffi::barbatos_qwen4_bridge_draft_to_verify(
                        self.scratch.bridge_meta_dev.as_ptr()
                            as *const ffi::BarbatosQwen4DraftBridgeMeta,
                        async_draft.ids_dev,
                        std::ptr::null(),
                        async_draft.q_ids_dev,
                        async_draft.q_probs_dev,
                        self.scratch.tok_ids.as_mut_ptr() as *mut i32,
                        ple_out_ptr,
                        if use_rejection {
                            self.scratch.reject_draft_ids_dev.as_mut_ptr() as *mut i32
                        } else {
                            std::ptr::null_mut()
                        },
                        if use_rejection {
                            self.scratch.reject_q_ids_dev.as_mut_ptr() as *mut i32
                        } else {
                            std::ptr::null_mut()
                        },
                        if use_rejection {
                            self.scratch.reject_q_probs_dev.as_mut_ptr() as *mut f32
                        } else {
                            std::ptr::null_mut()
                        },
                        ple_const_ptr,
                        1,
                        n_drafts as i32,
                        self.weights.geometry.n_vocab as i32,
                        i32::from(use_rejection),
                        self.stream.raw(),
                    )
                })?;
                if use_rejection {
                    unsafe {
                        *(self.scratch.reject_valid_drafts_pinned.as_mut_ptr() as *mut i32) =
                            n_drafts as i32;
                    }
                    self.scratch.reject_valid_drafts_dev.copy_from_host_async(
                        &self.scratch.reject_valid_drafts_pinned.as_slice()[..4],
                        &self.stream,
                    )?;
                }
                zero_sync_used = true;
                valid_drafts = n_drafts;
                rows = 1 + n_drafts;
            }
            #[cfg(not(target_os = "linux"))]
            unreachable!("can_zero_sync requires Linux CUDA")
        } else {
            let (d_ids, d_dists, v_drafts): (Vec<u32>, Vec<DraftTokenDist>, usize) =
                if let Some(mut lkp) = lkp_hit {
                    let (valid, verify_drafts) = plan_prompt_lookup_verify(lkp.len(), n_drafts);
                    lkp.truncate(valid);
                    let mut dists: Vec<DraftTokenDist> =
                        lkp.iter().map(|&t| DraftTokenDist::one_hot(t)).collect();
                    if verify_drafts > valid {
                        let pad_tok = slot.eos_token_id;
                        lkp.resize(verify_drafts, pad_tok);
                        dists.resize(verify_drafts, DraftTokenDist::one_hot(pad_tok));
                    }
                    (lkp, dists, valid)
                } else {
                    match self.spec_method {
                        SpecMethod::Dflash2 => {
                            let has_pen = slot_has_active_penalties(slot, sampling);
                            let pen_ptrs = if has_pen {
                                let stage_rows = 1 + n_drafts;
                                self.stage_penalties_for_single_slot(slot, sampling, stage_rows)?;
                                // Mirror into `draft_pen_descs_dev` so B=1 and B>=2 DFlash2 drafts
                                // share ONE constant `cached_pen_ptrs` triple (zero graph evictions!).
                                let draft_desc_bytes = n_drafts
                                    * std::mem::size_of::<
                                        barbatos_cuda_sys::BarbatosLogitPenaltyDesc,
                                    >();
                                self.scratch.draft_pen_descs_dev.copy_from_host_async(
                                    &self.scratch.pen_descs_pinned.as_slice()[..draft_desc_bytes],
                                    &self.stream,
                                )?;
                                penalties_staged_for_rows = stage_rows;
                                Some(DraftPenaltyPtrs {
                                    descs_dev: self.scratch.draft_pen_descs_dev.as_ptr(),
                                    ids_dev: self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                    counts_dev: self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                })
                            } else {
                                None
                            };
                            let draft_sp = use_rejection.then(|| {
                                let gpu_p = Self::make_sample_param_gpu(
                                    sampling,
                                    (pos0 as u64) ^ 0x4446_3251_0000_0001u64,
                                    true,
                                );
                                (sampling, gpu_p)
                            });
                            let df2_slot = slot.spec.dflash2.as_mut().ok_or_else(|| {
                                anyhow::anyhow!("DFlash2 slot state uninitialized during draft")
                            })?;
                            let df2 = self.dflash2.as_mut().unwrap();
                            let (mut ids, confs, mut dists) = df2.draft_block_with_opts(
                                df2_slot,
                                anchor_token,
                                pos0,
                                n_drafts,
                                &self.weights,
                                pen_ptrs,
                                draft_sp,
                                &self.stream,
                            )?;
                            if conf_thresh > 0.0 && ids.len() > 1 {
                                let mut keep = 1usize;
                                while keep < ids.len() && confs[keep] >= conf_thresh {
                                    keep += 1;
                                }
                                let bucketed = bucket_single_verify_drafts(keep, ids.len());
                                ids.truncate(bucketed);
                                dists.truncate(bucketed);
                            }
                            let valid = ids.len();
                            (ids, dists, valid)
                        }
                        SpecMethod::None => unreachable!("can_spec is false for SpecMethod::None"),
                    }
                };
            draft_ids = d_ids;
            draft_dists = d_dists;
            valid_drafts = v_drafts;
            block.reserve(1 + draft_ids.len());
            block.push(anchor_token);
            block.extend_from_slice(&draft_ids);
            rows = block.len();
            self.validate_tokens(&block, false)?;
        }
        let n_drafts = rows - 1;
        let end = pos0
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("speculative_step_sampled pos overflow"))?;
        if end > eff_max_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow in speculative verify: pos={pos0} + rows={rows} > max_ctx={eff_max_ctx}"
            );
        }

        // Stage per-row sampling params BEFORE verify graph launch (inv_temp==0 -> exact greedy;
        // inv_temp>0 -> target distribution params reused by exact rejection sampling kernel!).
        let sp_bytes = rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                rows,
            );
            for (i, slot_p) in params_p.iter_mut().enumerate().take(rows) {
                *slot_p = Self::make_sample_param_gpu(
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
        if penalties_staged_for_rows < rows {
            self.stage_penalties_for_single_slot(slot, sampling, rows)?;
        }

        // Stage rejection distributions BEFORE verify graph launch when folded on-device accept
        // runs on a non-zero-sync step (e.g., first graph capture or prompt-lookup hit).
        #[cfg(not(target_os = "macos"))]
        if single_on_device_accept && use_rejection && !zero_sync_used {
            let d_bytes = n_drafts * 4;
            let q_bytes = n_drafts * DRAFT_DIST_TOPK * 4;
            unsafe {
                let dids_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_draft_ids_pinned.as_mut_ptr() as *mut i32,
                    n_drafts,
                );
                let qids_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_q_ids_pinned.as_mut_ptr() as *mut i32,
                    n_drafts * DRAFT_DIST_TOPK,
                );
                let qprobs_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_q_probs_pinned.as_mut_ptr() as *mut f32,
                    n_drafts * DRAFT_DIST_TOPK,
                );
                for i in 0..n_drafts {
                    dids_p[i] = draft_ids[i] as i32;
                    let off = i * DRAFT_DIST_TOPK;
                    qids_p[off..off + DRAFT_DIST_TOPK].copy_from_slice(&draft_dists[i].ids);
                    qprobs_p[off..off + DRAFT_DIST_TOPK].copy_from_slice(&draft_dists[i].probs);
                }
                *(self.scratch.reject_valid_drafts_pinned.as_mut_ptr() as *mut i32) =
                    valid_drafts as i32;
            }
            self.scratch.reject_draft_ids_dev.copy_from_host_async(
                &self.scratch.reject_draft_ids_pinned.as_slice()[..d_bytes],
                &self.stream,
            )?;
            self.scratch.reject_q_ids_dev.copy_from_host_async(
                &self.scratch.reject_q_ids_pinned.as_slice()[..q_bytes],
                &self.stream,
            )?;
            self.scratch.reject_q_probs_dev.copy_from_host_async(
                &self.scratch.reject_q_probs_pinned.as_slice()[..q_bytes],
                &self.stream,
            )?;
            self.scratch.reject_valid_drafts_dev.copy_from_host_async(
                &self.scratch.reject_valid_drafts_pinned.as_slice()[..4],
                &self.stream,
            )?;
        }

        if single_on_device_accept {
            // Stage single-lane PLE history pointer into `batch_ple_ptrs[0]` for folded GPU PLE rollback.
            self.last_batch_ptrs_key = super::BatchPtrsCacheKey::None;
            unsafe {
                *(self.scratch.batch_ple_ptrs_pinned.as_mut_ptr() as *mut u64) =
                    slot.ple_conv_hist.as_ptr() as u64;
            }
            self.scratch.batch_ple_ptrs.copy_from_host_async(
                &self.scratch.batch_ple_ptrs_pinned.as_slice()[..8],
                &self.stream,
            )?;
        }

        // Pre-stage DFlash2 tap commit metadata so `commit_taps_batch` overlaps on `df2.side_stream`
        // during target layers 36..39 + LM head (100% hidden!).
        let overlap_spec: Option<OverlapTapCommitSpec> = if overlap_want {
            if let (Some(ref mut df2), Some(df2_slot)) =
                (self.dflash2.as_mut(), slot.spec.dflash2.as_ref())
            {
                df2.stage_commit_taps_batch_meta(&[df2_slot], &[0], &[rows], &[pos0], &self.stream)?
            } else {
                None
            }
        } else {
            None
        };
        let spec_opts = ForwardSpecOpts {
            skip_verify_sample_topkp: should_skip_verify_sample_topkp(use_rejection),
            overlap_tap_commit: overlap_spec,
        };

        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );

        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = false;

        // 2. Batched target verification pass (+ overlapped DFlash2 tap commit + folded on-device
        //    accept/GDN/PLE commits when enabled) in ONE Blackwell CUDA Graph per `(cfg, slot, rows, mode)`!
        if use_verify_graph {
            if !zero_sync_used {
                // Stage host-gathered PLE embeddings (<= 64 KiB) + token IDs (<= 32 B) async H2D via pinned memory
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
                                std::slice::from_raw_parts_mut(
                                    raw.as_mut_ptr() as *mut f32,
                                    n_floats,
                                )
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
                }
                self.scratch.tok_ids.copy_from_host_async(
                    &self.scratch.tok_ids_pinned.as_slice()[..rows * 4],
                    &self.stream,
                )?;
            }
            unsafe {
                *(self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32) = pos0 as i32;
            }
            self.scratch
                .d_pos
                .copy_from_host_async(&self.scratch.d_pos_pinned.as_slice()[..4], &self.stream)?;

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            slot.last_loop_fp = cur_fp;
            slot.ensure_kv_writable_range(slot.pos, slot.pos + rows, &self.stream)?;
            let verify_mode = spec_verify_mode(
                single_on_device_accept,
                use_rejection,
                overlap_spec.is_some(),
            );
            let gkey = (
                self.graph_config_key_with_overlay(capture_df2_taps, overlay),
                slot.slot_uid,
                rows,
                verify_mode,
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
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::Single(slot),
                            &block,
                            ForwardChunkOpts {
                                use_dpos: true,
                                ple_preloaded: true,
                                capture_spec_snaps: true,
                                capture_dflash_taps: capture_df2_taps,
                                overlay,
                                spec: spec_opts,
                                ..Default::default()
                            },
                        )
                        .and_then(|()| {
                            #[cfg(target_os = "linux")]
                            if single_on_device_accept {
                                self.launch_single_spec_on_device_accept_and_commit(
                                    slot,
                                    rows,
                                    n_lin_visits,
                                    use_rejection,
                                )?;
                            }
                            Ok(())
                        });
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
                                |k| k.2 != QDF2_BLOCK && k.2 != QWEN4_SINGLE_VERIFY_SMALL_ROWS,
                            );
                            graph.launch(&self.stream)?;
                            slot.verify_graphs.insert(gkey, graph);
                            self.graph_probe.filled(
                                shape,
                                measurement,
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
                    ForwardChunkOpts {
                        use_dpos: true,
                        ple_preloaded: true,
                        capture_spec_snaps: true,
                        capture_dflash_taps: capture_df2_taps,
                        overlay,
                        spec: spec_opts,
                        ..Default::default()
                    },
                )?;
                #[cfg(target_os = "linux")]
                if single_on_device_accept {
                    self.launch_single_spec_on_device_accept_and_commit(
                        slot,
                        rows,
                        n_lin_visits,
                        use_rejection,
                    )?;
                }
            }
            slot.pos += rows;
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &block,
                ForwardChunkOpts {
                    capture_spec_snaps: true,
                    capture_dflash_taps: capture_df2_taps,
                    overlay,
                    spec: spec_opts,
                    ..Default::default()
                },
            )?;
            #[cfg(target_os = "linux")]
            if single_on_device_accept {
                self.launch_single_spec_on_device_accept_and_commit(
                    slot,
                    rows,
                    n_lin_visits,
                    use_rejection,
                )?;
            }
        }

        // 3, 4 & 5. Verification acceptance + GDN/PLE commit readback.
        let (accepted, n_committed): (Vec<u32>, usize) = if single_on_device_accept {
            #[cfg(target_os = "linux")]
            {
                if use_rejection {
                    self.scratch.reject_out_tokens_dev.copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..rows * 4],
                        &self.stream,
                    )?;
                } else {
                    self.spec_snap
                        .as_ref()
                        .unwrap()
                        .verify_argmax
                        .copy_to_host_async(
                            &mut self.scratch.sample_out_pinned.as_mut_slice()[..rows * 4],
                            &self.stream,
                        )?;
                }
                self.scratch.reject_keep_lens_dev.copy_to_host_async(
                    &mut self.scratch.reject_keep_lens_pinned.as_mut_slice()[..4],
                    &self.stream,
                )?;
                if zero_sync_used {
                    self.scratch.tok_ids.copy_to_host_async(
                        &mut self.scratch.tok_ids_pinned.as_mut_slice()[..rows * 4],
                        &self.stream,
                    )?;
                }
                // Single sync covers zero-sync draft + verify + overlapped tap commit + on-device accept & GDN/PLE commits!
                self.stream.sync()?;
                if zero_sync_used {
                    let toks_i32 = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.tok_ids_pinned.as_ptr() as *const i32,
                            rows,
                        )
                    };
                    block = toks_i32.iter().map(|&x| x.max(0) as u32).collect();
                }
                let keep_len =
                    unsafe { *(self.scratch.reject_keep_lens_pinned.as_ptr() as *const i32) }
                        .clamp(1, rows as i32) as usize;
                let out_i32 = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.sample_out_pinned.as_ptr() as *const i32,
                        keep_len,
                    )
                };
                let accepted: Vec<u32> = out_i32.iter().map(|&t| t.max(0) as u32).collect();
                slot.pos = pos0 + keep_len;
                slot.ple_prev_tokens = if keep_len >= 2 {
                    [block[keep_len - 2], block[keep_len - 1]]
                } else {
                    [prev_ple_ctx[1], block[0]]
                };
                (accepted, keep_len)
            }
            #[cfg(not(target_os = "linux"))]
            unreachable!("single_on_device_accept requires Linux CUDA")
        } else {
            let (accepted, n_committed): (Vec<u32>, usize) = if use_rejection {
                #[cfg(not(target_os = "macos"))]
                {
                    let d_bytes = n_drafts * 4;
                    let q_bytes = n_drafts * DRAFT_DIST_TOPK * 4;
                    unsafe {
                        let dids_p = std::slice::from_raw_parts_mut(
                            self.scratch.reject_draft_ids_pinned.as_mut_ptr() as *mut i32,
                            n_drafts,
                        );
                        let qids_p = std::slice::from_raw_parts_mut(
                            self.scratch.reject_q_ids_pinned.as_mut_ptr() as *mut i32,
                            n_drafts * DRAFT_DIST_TOPK,
                        );
                        let qprobs_p = std::slice::from_raw_parts_mut(
                            self.scratch.reject_q_probs_pinned.as_mut_ptr() as *mut f32,
                            n_drafts * DRAFT_DIST_TOPK,
                        );
                        for i in 0..n_drafts {
                            dids_p[i] = draft_ids[i] as i32;
                            let off = i * DRAFT_DIST_TOPK;
                            qids_p[off..off + DRAFT_DIST_TOPK].copy_from_slice(&draft_dists[i].ids);
                            qprobs_p[off..off + DRAFT_DIST_TOPK]
                                .copy_from_slice(&draft_dists[i].probs);
                        }
                        *(self.scratch.reject_valid_drafts_pinned.as_mut_ptr() as *mut i32) =
                            valid_drafts as i32;
                    }
                    self.scratch.reject_draft_ids_dev.copy_from_host_async(
                        &self.scratch.reject_draft_ids_pinned.as_slice()[..d_bytes],
                        &self.stream,
                    )?;
                    self.scratch.reject_q_ids_dev.copy_from_host_async(
                        &self.scratch.reject_q_ids_pinned.as_slice()[..q_bytes],
                        &self.stream,
                    )?;
                    self.scratch.reject_q_probs_dev.copy_from_host_async(
                        &self.scratch.reject_q_probs_pinned.as_slice()[..q_bytes],
                        &self.stream,
                    )?;
                    self.scratch.reject_valid_drafts_dev.copy_from_host_async(
                        &self.scratch.reject_valid_drafts_pinned.as_slice()[..4],
                        &self.stream,
                    )?;
                    let snap = self.spec_snap.as_ref().unwrap();
                    check(unsafe {
                        ffi::barbatos_spec_reject_verify_f32(
                            snap.verify_logits.as_ptr() as *const f32,
                            self.scratch.reject_draft_ids_dev.as_ptr() as *const i32,
                            self.scratch.reject_q_ids_dev.as_ptr() as *const i32,
                            self.scratch.reject_q_probs_dev.as_ptr() as *const f32,
                            self.scratch.reject_valid_drafts_dev.as_ptr() as *const i32,
                            self.scratch.sample_params_dev.as_ptr(),
                            1,
                            rows as i32,
                            self.weights.geometry.n_vocab as i32,
                            self.scratch.reject_out_tokens_dev.as_mut_ptr() as *mut i32,
                            self.scratch.reject_keep_lens_dev.as_mut_ptr() as *mut i32,
                            self.stream.raw(),
                        )
                    })?;
                    self.scratch.reject_out_tokens_dev.copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..rows * 4],
                        &self.stream,
                    )?;
                    self.scratch.reject_keep_lens_dev.copy_to_host_async(
                        &mut self.scratch.reject_keep_lens_pinned.as_mut_slice()[..4],
                        &self.stream,
                    )?;
                    self.stream.sync()?;
                    let keep_len =
                        unsafe { *(self.scratch.reject_keep_lens_pinned.as_ptr() as *const i32) }
                            .clamp(1, (valid_drafts + 1) as i32) as usize;
                    let out_i32 = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.sample_out_pinned.as_ptr() as *const i32,
                            keep_len,
                        )
                    };
                    let accepted = out_i32.iter().map(|&t| t.max(0) as u32).collect();
                    (accepted, keep_len)
                }
                #[cfg(target_os = "macos")]
                {
                    let _ = &draft_dists;
                    unreachable!("use_rejection is false on macOS")
                }
            } else {
                let _ = &draft_dists;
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
                    std::slice::from_raw_parts(
                        self.scratch.sample_out_pinned.as_ptr() as *const i32,
                        rows,
                    )
                };
                let mut target_next = [0u32; QDF2_BLOCK];
                for i in 0..rows {
                    target_next[i] = target_i32[i].max(0) as u32;
                }
                let mut accepted = Vec::with_capacity(valid_drafts + 1);
                accepted.push(target_next[0]);
                let mut n_committed = 1usize;
                for i in 0..valid_drafts {
                    if draft_ids[i] == target_next[i] {
                        n_committed += 1;
                        accepted.push(target_next[i + 1]);
                    } else {
                        break;
                    }
                }
                (accepted, n_committed)
            };

            // Legacy host-driven GPU commit/replay of GDN SSM (0..n_committed) + conv/PLE rollback
            self.commit_verify_step(
                slot,
                pos0,
                prev_ple_ctx,
                &block[..n_committed],
                n_committed < rows,
                false,
            )?;
            (accepted, n_committed)
        };
        self.last_spec_slot_uid = Some(slot.slot_uid);
        self.last_spec_verify_rows = rows;
        self.last_spec_was_batch = false;

        // 6. Commit/finalize the `n_committed` verified target state into the active drafter
        match self.spec_method {
            SpecMethod::Dflash2 => {
                let df2 = self.dflash2.as_mut().unwrap();
                if overlap_spec.is_some() {
                    if let Some(ref mut df2_slot) = slot.spec.dflash2 {
                        df2_slot.note(pos0, rows);
                        df2_slot.truncate_hi(pos0 + n_committed);
                    }
                } else {
                    let backend = Qwen4DraftBackend::stream_only(&self.stream);
                    df2.on_commit(&mut slot.spec, 0, n_committed, pos0, &backend)?;
                    df2.on_rollback(&mut slot.spec, pos0 + n_committed);
                }
                df2.record_accept(1, n_committed as u64);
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
            b_len,
            self.df2_max_batch,
            Some(n_drafts),
        );
        let mut k_steps = 1 + n_drafts;
        if b_len < 2
            || n_drafts == 0
            || self.spec_method != SpecMethod::Dflash2
            || self.dflash2.is_none()
        {
            let toks =
                self.forward_batch_1tok_sampled_with_overlay(slots, anchors, samplings, overlay)?;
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
            self.mixed_graphs.clear();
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
        let df2_ref = self.dflash2.as_ref().ok_or_else(|| {
            anyhow::anyhow!("DFlash2 runtime not attached for batch speculative step")
        })?;
        let all_ready = slots.iter().all(|s| {
            s.pos
                .checked_add(k_steps)
                .is_some_and(|end| end <= s.max_ctx && end <= max_supported_ctx)
                && df2_ref.can_draft(&s.spec, s.pos)
        });
        if !all_ready {
            let toks =
                self.forward_batch_1tok_sampled_with_overlay(slots, anchors, samplings, overlay)?;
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
        let rt_cfg = super::runtime_config::global();
        let prof_b = rt_cfg.batch_prof;
        let conf_trim = rt_cfg.conf_trim;
        let need_shadow = prof_b || conf_trim;
        let allow_lookup = !rt_cfg.disable_lookup;
        // 1. Check full-262K O(1) prompt-lookup first; batch ALL remaining lanes into ONE
        //    penalty-aware & optionally sampled DFlash2 `draft_block_many_with_opts` launch + 1 sync!
        let use_rejection = cfg!(not(target_os = "macos"))
            && spec_rejection_enabled()
            && samplings.iter().any(|s| s.temperature > 0.0);
        let on_device_accept = on_device_accept_enabled();
        let is_cuda = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Cuda;
        let overlap_want = overlap_tap_commit_enabled()
            && is_cuda
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some()
            && slots.iter().all(|s| {
                s.spec
                    .dflash2
                    .as_ref()
                    .map(|d| d.cap == QDF2_RING_CAP)
                    .unwrap_or(false)
            });
        let mut shadow = [None; QWEN4_BATCH_SPEC_MAX_B_SPEC24];
        let mut drafts_opt: Vec<Option<Vec<u32>>> = vec![None; b_len];
        let mut draft_dists_opt: Vec<Option<Vec<DraftTokenDist>>> = vec![None; b_len];
        let mut gpu_indices: Vec<usize> = Vec::with_capacity(b_len);
        for bi in 0..b_len {
            if allow_lookup {
                if let Some(lkp) = slots[bi].prompt_lookup_index.query_and_sync(
                    histories[bi],
                    anchors[bi],
                    n_drafts,
                ) {
                    if let Some((padded_ids, padded_dists)) =
                        pad_batch_lookup_drafts(lkp, n_drafts, slots[bi].eos_token_id)
                    {
                        drafts_opt[bi] = Some(padded_ids);
                        draft_dists_opt[bi] = Some(padded_dists);
                        continue;
                    }
                }
            }
            gpu_indices.push(bi);
            self.last_batch_gpu_mask[bi] = true;
        }

        let accept_mode = spec_verify_mode(on_device_accept, use_rejection, overlap_want);
        let graph_key_pre = (
            self.graph_config_key_with_overlay(true, overlay),
            k_steps,
            b_len,
            accept_mode,
        );
        let use_graph_pre =
            barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        let total_rows_pre = b_len * k_steps;
        let can_zero_sync = cfg!(not(target_os = "macos"))
            && zero_sync_spec_enabled()
            && on_device_accept
            && !need_shadow
            && !gpu_indices.is_empty()
            && use_graph_pre
            && self.batch_spec_graphs.contains_key(&graph_key_pre)
            && self.weights.ple_table_gpu.is_some()
            && self.weights.token_embd.is_some()
            && total_rows_pre <= self.max_exec_rows
            && total_rows_pre <= super::verify_row_capacity(super::qwen4_batch_spec_max_b())
            && self.scratch.supports_verify_rows(total_rows_pre)
            && self
                .dflash2
                .as_ref()
                .map(|d| d.can_async_gpu_draft())
                .unwrap_or(false)
            && crate::qwen4_dflash2::draft_fits_one_launch(
                gpu_indices.len(),
                n_drafts,
                super::qwen4_batch_spec_max_b(),
            );

        let mut zero_sync_used = false;
        #[allow(unused_mut)]
        let mut flat_tokens: Vec<u32> = Vec::new();
        let mut drafts_per_lane: Vec<Vec<u32>> = Vec::new();
        let mut dists_per_lane: Vec<Vec<DraftTokenDist>> = Vec::new();

        if can_zero_sync {
            #[cfg(not(target_os = "macos"))]
            {
                let any_gpu_pen = gpu_indices
                    .iter()
                    .any(|&bi| slot_has_active_penalties(slots[bi], samplings[bi]));
                self.stage_penalties_for_draft_and_verify(
                    slots,
                    samplings,
                    &gpu_indices,
                    n_drafts,
                    k_steps,
                )?;
                let pen_ptrs = any_gpu_pen.then(|| DraftPenaltyPtrs {
                    descs_dev: self.scratch.draft_pen_descs_dev.as_ptr(),
                    ids_dev: self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    counts_dev: self.scratch.pen_counts_dev.as_ptr() as *const u16,
                });
                let gpu_sampling_opts: Option<Vec<(Qwen4SamplingParams, SampleTopKpParamsGpu)>> =
                    use_rejection.then(|| {
                        gpu_indices
                            .iter()
                            .map(|&bi| {
                                let sp = samplings[bi];
                                let salt = if sp.seed.is_some() {
                                    (pos0s[bi] as u64) ^ 0x4446_3251_0000_0001u64
                                } else {
                                    (pos0s[bi] as u64)
                                        ^ ((bi as u64) << 32)
                                        ^ 0x4446_3251_0000_0001u64
                                };
                                (sp, Self::make_sample_param_gpu(sp, salt, true))
                            })
                            .collect()
                    });
                let gpu_anchors: Vec<u32> = gpu_indices.iter().map(|&bi| anchors[bi]).collect();
                let gpu_pos0s: Vec<usize> = gpu_indices.iter().map(|&bi| pos0s[bi]).collect();
                let df2 = self.dflash2.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("DFlash2 runtime not attached for batch draft")
                })?;
                let mut df2_refs: Vec<&mut crate::qwen4_dflash2::Qwen4Dflash2SlotState> =
                    Vec::with_capacity(gpu_indices.len());
                for (bi, s) in slots.iter_mut().enumerate() {
                    if drafts_opt[bi].is_none() {
                        let ds = s.spec.dflash2.as_mut().ok_or_else(|| {
                            anyhow::anyhow!("DFlash2 slot state uninitialized for batch lane {bi}")
                        })?;
                        df2_refs.push(ds);
                    }
                }
                let async_draft = df2.draft_block_many_async_gpu(
                    &mut df2_refs,
                    &gpu_anchors,
                    &gpu_pos0s,
                    n_drafts,
                    &self.weights,
                    pen_ptrs,
                    gpu_sampling_opts.as_deref(),
                    &self.stream,
                )?;

                // Stage tiny bridge metadata (+ optional prompt-lookup drafts) async H2D, then run
                // ONE 1-warp/lane GPU bridge kernel (<2 us) to populate tok_ids, ple_row_ids, and
                // rejection distributions on GPU with ZERO mid-step stream.sync()!
                let mut lane_to_gpu = [-1i32; super::QWEN4_BATCH_SPEC_MAX_B_SPEC24];
                for (gi, &bi) in gpu_indices.iter().enumerate() {
                    lane_to_gpu[bi] = gi as i32;
                }
                let has_lkp_lanes = gpu_indices.len() < b_len;
                unsafe {
                    let meta_p = std::slice::from_raw_parts_mut(
                        self.scratch.bridge_meta_pinned.as_mut_ptr()
                            as *mut ffi::BarbatosQwen4DraftBridgeMeta,
                        b_len,
                    );
                    for bi in 0..b_len {
                        meta_p[bi] = ffi::BarbatosQwen4DraftBridgeMeta {
                            anchor: anchors[bi] as i32,
                            prev0: slots[bi].ple_prev_tokens[0] as i32,
                            prev1: slots[bi].ple_prev_tokens[1] as i32,
                            eos_id: slots[bi].eos_token_id as i32,
                            gpu_lane_idx: lane_to_gpu[bi],
                            pad: 0,
                        };
                    }
                    if has_lkp_lanes {
                        let lkp_p = std::slice::from_raw_parts_mut(
                            self.scratch.bridge_lkp_drafts_pinned.as_mut_ptr() as *mut i32,
                            b_len * n_drafts,
                        );
                        for bi in 0..b_len {
                            if let Some(ref d_ids) = drafts_opt[bi] {
                                for d in 0..n_drafts {
                                    lkp_p[bi * n_drafts + d] = d_ids[d] as i32;
                                }
                            }
                        }
                    }
                }
                let meta_bytes = b_len * std::mem::size_of::<ffi::BarbatosQwen4DraftBridgeMeta>();
                self.scratch.bridge_meta_dev.copy_from_host_async(
                    &self.scratch.bridge_meta_pinned.as_slice()[..meta_bytes],
                    &self.stream,
                )?;
                if has_lkp_lanes {
                    let lkp_bytes = b_len * n_drafts * 4;
                    self.scratch.bridge_lkp_drafts_dev.copy_from_host_async(
                        &self.scratch.bridge_lkp_drafts_pinned.as_slice()[..lkp_bytes],
                        &self.stream,
                    )?;
                }
                let ple_idx = self.ple_layer_idx()?;
                let ple_const_opt: Option<ffi::BarbatosQwen4PleHashConst> = ple_idx
                    .and_then(|idx| self.weights.layers[idx].ple.as_ref())
                    .map(|ple_w| {
                        let mut vs = [0i64; 16];
                        let mut offs = [0i64; 16];
                        vs.copy_from_slice(&ple_w.vocab_sizes);
                        offs.copy_from_slice(&ple_w.offsets);
                        ffi::BarbatosQwen4PleHashConst {
                            multipliers: ple_w.multipliers,
                            vocab_sizes: vs,
                            offsets: offs,
                        }
                    });
                let (ple_out_ptr, ple_const_ptr) = if let Some(ref pc) = ple_const_opt {
                    (
                        self.scratch.ple_row_ids.as_mut_ptr() as *mut u64,
                        pc as *const ffi::BarbatosQwen4PleHashConst,
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null())
                };
                check(unsafe {
                    ffi::barbatos_qwen4_bridge_draft_to_verify(
                        self.scratch.bridge_meta_dev.as_ptr()
                            as *const ffi::BarbatosQwen4DraftBridgeMeta,
                        async_draft.ids_dev,
                        if has_lkp_lanes {
                            self.scratch.bridge_lkp_drafts_dev.as_ptr() as *const i32
                        } else {
                            std::ptr::null()
                        },
                        async_draft.q_ids_dev,
                        async_draft.q_probs_dev,
                        self.scratch.tok_ids.as_mut_ptr() as *mut i32,
                        ple_out_ptr,
                        if use_rejection {
                            self.scratch.reject_draft_ids_dev.as_mut_ptr() as *mut i32
                        } else {
                            std::ptr::null_mut()
                        },
                        if use_rejection {
                            self.scratch.reject_q_ids_dev.as_mut_ptr() as *mut i32
                        } else {
                            std::ptr::null_mut()
                        },
                        if use_rejection {
                            self.scratch.reject_q_probs_dev.as_mut_ptr() as *mut f32
                        } else {
                            std::ptr::null_mut()
                        },
                        ple_const_ptr,
                        b_len as i32,
                        n_drafts as i32,
                        self.weights.geometry.n_vocab as i32,
                        i32::from(use_rejection),
                        self.stream.raw(),
                    )
                })?;
                self.last_batch_eff_drafts = n_drafts;
                zero_sync_used = true;
            }
        } else {
            if !gpu_indices.is_empty() {
                let any_gpu_pen = gpu_indices
                    .iter()
                    .any(|&bi| slot_has_active_penalties(slots[bi], samplings[bi]));
                let pen_ptrs = if any_gpu_pen {
                    self.stage_penalties_for_subset_slots(
                        slots,
                        samplings,
                        &gpu_indices,
                        n_drafts,
                    )?;
                    Some(DraftPenaltyPtrs {
                        descs_dev: self.scratch.draft_pen_descs_dev.as_ptr(),
                        ids_dev: self.scratch.pen_ids_dev.as_ptr() as *const i32,
                        counts_dev: self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    })
                } else {
                    None
                };
                let gpu_sampling_opts: Option<Vec<(Qwen4SamplingParams, SampleTopKpParamsGpu)>> =
                    use_rejection.then(|| {
                        gpu_indices
                            .iter()
                            .map(|&bi| {
                                let sp = samplings[bi];
                                let salt = if sp.seed.is_some() {
                                    (pos0s[bi] as u64) ^ 0x4446_3251_0000_0001u64
                                } else {
                                    (pos0s[bi] as u64)
                                        ^ ((bi as u64) << 32)
                                        ^ 0x4446_3251_0000_0001u64
                                };
                                (sp, Self::make_sample_param_gpu(sp, salt, true))
                            })
                            .collect()
                    });
                let df2 = self.dflash2.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("DFlash2 runtime not attached for batch draft")
                })?;
                if gpu_indices.len() == 1 {
                    let bi = gpu_indices[0];
                    let df2_slot = slots[bi].spec.dflash2.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("DFlash2 slot state uninitialized for batch lane {bi}")
                    })?;
                    let (d_ids, scores, d_dists) = df2.draft_block_with_opts(
                        df2_slot,
                        anchors[bi],
                        pos0s[bi],
                        n_drafts,
                        &self.weights,
                        pen_ptrs,
                        gpu_sampling_opts.as_ref().map(|v| v[0]),
                        &self.stream,
                    )?;
                    if need_shadow {
                        shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                    }
                    drafts_opt[bi] = Some(d_ids);
                    draft_dists_opt[bi] = Some(d_dists);
                } else {
                    let gpu_anchors: Vec<u32> = gpu_indices.iter().map(|&bi| anchors[bi]).collect();
                    let gpu_pos0s: Vec<usize> = gpu_indices.iter().map(|&bi| pos0s[bi]).collect();
                    let mut df2_refs: Vec<&mut crate::qwen4_dflash2::Qwen4Dflash2SlotState> =
                        Vec::with_capacity(gpu_indices.len());
                    for (bi, s) in slots.iter_mut().enumerate() {
                        if drafts_opt[bi].is_none() {
                            let ds = s.spec.dflash2.as_mut().ok_or_else(|| {
                                anyhow::anyhow!(
                                    "DFlash2 slot state uninitialized for batch lane {bi}"
                                )
                            })?;
                            df2_refs.push(ds);
                        }
                    }
                    let batch_drafts = df2.draft_block_many_with_opts(
                        &mut df2_refs,
                        &gpu_anchors,
                        &gpu_pos0s,
                        n_drafts,
                        &self.weights,
                        pen_ptrs,
                        gpu_sampling_opts.as_deref(),
                        &self.stream,
                    )?;
                    if batch_drafts.len() != gpu_indices.len() {
                        bail!(
                            "DFlash2 returned {} lanes for {} inputs",
                            batch_drafts.len(),
                            gpu_indices.len()
                        );
                    }
                    for (&bi, (d_ids, scores, d_dists)) in gpu_indices.iter().zip(batch_drafts) {
                        if need_shadow {
                            shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                        }
                        drafts_opt[bi] = Some(d_ids);
                        draft_dists_opt[bi] = Some(d_dists);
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
                    for slot_q in draft_dists_opt.iter_mut().flatten() {
                        slot_q.truncate(eff_drafts);
                    }
                    n_drafts = eff_drafts;
                    k_steps = 1 + n_drafts;
                }
            }
            self.last_batch_eff_drafts = n_drafts;
            drafts_per_lane.reserve(b_len);
            dists_per_lane.reserve(b_len);
            flat_tokens.reserve(b_len * k_steps);
            for bi in 0..b_len {
                let d_ids = drafts_opt[bi]
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("missing draft for lane {bi}"))?;
                let d_dists = draft_dists_opt[bi]
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("missing draft dists for lane {bi}"))?;
                if d_ids.len() != n_drafts || d_dists.len() != n_drafts {
                    bail!(
                        "DFlash2 lane {bi}: expected {n_drafts} proposals, got {} / {}",
                        d_ids.len(),
                        d_dists.len()
                    );
                }
                flat_tokens.push(anchors[bi]);
                flat_tokens.extend_from_slice(&d_ids);
                drafts_per_lane.push(d_ids);
                dists_per_lane.push(d_dists);
            }
            self.validate_tokens(&flat_tokens, false)?;
        }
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
        if !zero_sync_used {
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
                let x_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4)
                };
                self.scratch
                    .x_emb
                    .copy_from_host_async(x_bytes, &self.stream)?;
            }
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
                || n_lin_visits > s.gdn_ssm_len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[batch-spec {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm_len(),
                    s.qsa_k.len()
                );
            }
        }
        // Stage slot-agnostic PLE, GDN, and QSA pointer tables (cached across consecutive
        // BatchSpec steps with identical `(eff_passes, k_steps, slot_uids)`) + per-row dynamic inputs!
        let cur_uids: Vec<u64> = slots.iter().map(|s| s.slot_uid).collect();
        let ptrs_dirty = !self
            .last_batch_ptrs_key
            .matches_batch_spec(eff_passes, k_steps, &cur_uids);
        if ptrs_dirty {
            self.last_batch_ptrs_key = super::BatchPtrsCacheKey::None;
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
            self.last_batch_ptrs_key = super::BatchPtrsCacheKey::BatchSpec {
                eff_passes,
                k_steps,
                slot_uids: cur_uids,
            };
        }
        let sp_bytes = total_rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let pos_p = std::slice::from_raw_parts_mut(
                self.scratch.d_pos_pinned.as_mut_ptr() as *mut i32,
                total_rows,
            );
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                total_rows,
            );
            if !zero_sync_used {
                let tok_p = std::slice::from_raw_parts_mut(
                    self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                    total_rows,
                );
                for row in 0..total_rows {
                    tok_p[row] = flat_tokens[row] as i32;
                }
            }
            for bi in 0..b_len {
                for r in 0..k_steps {
                    let row = bi * k_steps + r;
                    pos_p[row] = pos0s_i32[bi] + r as i32;
                    let salt = if samplings[bi].seed.is_some() {
                        ((pos0s[bi] + r) as u64).wrapping_add(1)
                    } else {
                        ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44)
                    };
                    params_p[row] = Self::make_sample_param_gpu(samplings[bi], salt, true);
                }
            }
        }
        if !zero_sync_used {
            self.scratch.tok_ids.copy_from_host_async(
                &self.scratch.tok_ids_pinned.as_slice()[..total_rows * 4],
                &self.stream,
            )?;
        }
        self.scratch.d_pos_batch.copy_from_host_async(
            &self.scratch.d_pos_pinned.as_slice()[..total_rows * 4],
            &self.stream,
        )?;
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        if !zero_sync_used {
            self.stage_penalties_for_batch_slots(slots, samplings, k_steps)?;
        }

        // Stage draft_ids + draft_q_ids + draft_q_probs BEFORE verify graph launch when exact
        // rejection sampling is active (skipped when Zero-Sync GPU Bridge already populated them
        // directly GPU->GPU!), so on-device accept/reject + GDN/PLE commits fold right into the
        // single `batch_spec_graphs` CUDA Graph!
        #[cfg(not(target_os = "macos"))]
        if use_rejection && !zero_sync_used {
            let total_drafts = b_len * n_drafts;
            let d_bytes = total_drafts * 4;
            let q_bytes = total_drafts * DRAFT_DIST_TOPK * 4;
            unsafe {
                let dids_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_draft_ids_pinned.as_mut_ptr() as *mut i32,
                    total_drafts,
                );
                let qids_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_q_ids_pinned.as_mut_ptr() as *mut i32,
                    total_drafts * DRAFT_DIST_TOPK,
                );
                let qprobs_p = std::slice::from_raw_parts_mut(
                    self.scratch.reject_q_probs_pinned.as_mut_ptr() as *mut f32,
                    total_drafts * DRAFT_DIST_TOPK,
                );
                for bi in 0..b_len {
                    for i in 0..n_drafts {
                        let idx = bi * n_drafts + i;
                        dids_p[idx] = drafts_per_lane[bi][i] as i32;
                        let qoff = idx * DRAFT_DIST_TOPK;
                        qids_p[qoff..qoff + DRAFT_DIST_TOPK]
                            .copy_from_slice(&dists_per_lane[bi][i].ids);
                        qprobs_p[qoff..qoff + DRAFT_DIST_TOPK]
                            .copy_from_slice(&dists_per_lane[bi][i].probs);
                    }
                }
            }
            self.scratch.reject_draft_ids_dev.copy_from_host_async(
                &self.scratch.reject_draft_ids_pinned.as_slice()[..d_bytes],
                &self.stream,
            )?;
            self.scratch.reject_q_ids_dev.copy_from_host_async(
                &self.scratch.reject_q_ids_pinned.as_slice()[..q_bytes],
                &self.stream,
            )?;
            self.scratch.reject_q_probs_dev.copy_from_host_async(
                &self.scratch.reject_q_probs_pinned.as_slice()[..q_bytes],
                &self.stream,
            )?;
        }
        #[cfg(target_os = "macos")]
        let _ = &dists_per_lane;

        // Pre-stage DFlash2 tap commit metadata so `commit_taps_batch` overlaps on `df2.side_stream`
        // during target layers 36..39 + LM head (100% hidden!) for all `B * K` verify rows.
        let overlap_spec: Option<OverlapTapCommitSpec> = if overlap_want {
            if let Some(ref mut df2) = self.dflash2 {
                let df2_slots_opt: Option<Vec<&crate::qwen4_dflash2::Qwen4Dflash2SlotState>> =
                    slots.iter().map(|s| s.spec.dflash2.as_ref()).collect();
                if let Some(df2_slots_ref) = df2_slots_opt {
                    let row0s: Vec<usize> = (0..b_len).map(|bi| bi * k_steps).collect();
                    let counts = vec![k_steps; b_len];
                    df2.stage_commit_taps_batch_meta(
                        &df2_slots_ref,
                        &row0s,
                        &counts,
                        &pos0s,
                        &self.stream,
                    )?
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let spec_opts = ForwardSpecOpts {
            skip_verify_sample_topkp: should_skip_verify_sample_topkp(use_rejection),
            overlap_tap_commit: overlap_spec,
        };
        let accept_mode = spec_verify_mode(on_device_accept, use_rejection, overlap_spec.is_some());

        // 3. Launch (or capture once) the ENTIRE 40-layer Batched Speculative Verify pass (+ overlapped
        //    DFlash2 tap commit + folded on-device accept/reject & GDN/PLE commits when enabled!)
        //    into ONE slot-UID-agnostic CUDA Graph keyed by `(cfg_key, k_steps, b_len, accept_mode)`!
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        let graph_key = (
            self.graph_config_key_with_overlay(true, overlay),
            k_steps,
            b_len,
            accept_mode,
        );
        let use_graph = barbatos_cuda_sys::backend_caps().supports_graphs && qwen4_graphs_enabled();
        let shape = GraphShape::new(GraphBank::Verify, b_len, k_steps, use_rejection);
        let mut ran_via_graph = false;
        if use_graph {
            if let Some(graph) = self.batch_spec_graphs.get_touch(&graph_key) {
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
                    let cap_res = self
                        .forward_chunk_inner(
                            Qwen4SlotTarget::BatchSpec { slots, k_steps },
                            &flat_tokens,
                            ForwardChunkOpts {
                                use_dpos: true,
                                ple_preloaded: true,
                                capture_spec_snaps: true,
                                capture_dflash_taps: true,
                                overlay,
                                spec: spec_opts,
                                ..Default::default()
                            },
                        )
                        .and_then(|()| {
                            if on_device_accept {
                                self.launch_batch_spec_on_device_accept_and_commit(
                                    b_len,
                                    k_steps,
                                    n_lin_visits,
                                    use_rejection,
                                )?;
                            }
                            Ok(())
                        });
                    measurement.recorded();
                    let exec = CudaGraphExec::end_capture(&self.stream);
                    measurement.instantiated();
                    cap_res?;
                    match exec {
                        Ok(exec) => {
                            let cap = max_batch_spec_graph_cache();
                            let before_insert = self.batch_spec_graphs.len().saturating_add(1);
                            self.batch_spec_graphs.evict_lru_prefer_pred(
                                &graph_key,
                                cap,
                                // K=3 or K=2 is a steady-state graph at wide B, not a tail.
                                |k| {
                                    k.1 != 1 + super::batch_draft_limit(
                                        k.2,
                                        super::qwen4_batch_spec_max_b(),
                                    )
                                },
                            );
                            exec.launch(&self.stream)?;
                            self.batch_spec_graphs.insert_mru(graph_key, exec, cap);
                            self.graph_probe.filled(
                                shape,
                                measurement,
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
                ForwardChunkOpts {
                    use_dpos: true,
                    ple_preloaded: true,
                    capture_spec_snaps: true,
                    capture_dflash_taps: true,
                    overlay,
                    spec: spec_opts,
                    ..Default::default()
                },
            )?;
            if on_device_accept {
                self.launch_batch_spec_on_device_accept_and_commit(
                    b_len,
                    k_steps,
                    n_lin_visits,
                    use_rejection,
                )?;
            }
        }

        // 4. Speculative acceptance + GDN/PLE commit/rollback readback.
        // When BARBATOS_QWEN4_ON_DEVICE_ACCEPT=1, accept/reject + GDN SSM + GDN conv +
        // PLE conv commits already executed inside the single `batch_spec_graphs` CUDA Graph
        // (or immediately above on eager fallback), so we only enqueue D2H copies and perform
        // ONE stream.sync()!
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let ple_step_bytes = ple_step_elems * 4;
        let ple_lane_bytes = self
            .batch_spec
            .as_ref()
            .map(|b| b.ple_max_snaps)
            .unwrap_or(qwen4_batch_spec_max_k() - 1)
            * ple_step_bytes;

        let (t_verify_ms, t_s2, keep_lens_h, results) = if on_device_accept {
            {
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
                if use_rejection {
                    self.scratch.reject_out_tokens_dev.copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                        &self.stream,
                    )?;
                } else {
                    bsnap.verify_argmax.copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                        &self.stream,
                    )?;
                }
                bsnap.keep_lens_dev.copy_to_host_async(
                    &mut bsnap.keep_lens_pinned.as_mut_slice()[..b_len * 4],
                    &self.stream,
                )?;
                if zero_sync_used {
                    self.scratch.tok_ids.copy_to_host_async(
                        &mut self.scratch.tok_ids_pinned.as_mut_slice()[..total_rows * 4],
                        &self.stream,
                    )?;
                }
            }
            // Single sync covers draft (zero-sync) + verify + on-device accept + GDN/PLE commits!
            self.stream.sync()?;
            if zero_sync_used {
                let toks_i32 = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.tok_ids_pinned.as_ptr() as *const i32,
                        total_rows,
                    )
                };
                flat_tokens = toks_i32.iter().map(|&x| x.max(0) as u32).collect();
            }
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
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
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
                if zero_sync_used || keep_len < k_steps {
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
            let (target_i32, precomputed_keep_lens): (Vec<i32>, Option<Vec<i32>>) = if use_rejection
            {
                #[cfg(not(target_os = "macos"))]
                {
                    let bsnap = self
                        .batch_spec
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
                    check(unsafe {
                        ffi::barbatos_spec_reject_verify_f32(
                            bsnap.verify_logits.as_ptr() as *const f32,
                            self.scratch.reject_draft_ids_dev.as_ptr() as *const i32,
                            self.scratch.reject_q_ids_dev.as_ptr() as *const i32,
                            self.scratch.reject_q_probs_dev.as_ptr() as *const f32,
                            std::ptr::null(),
                            self.scratch.sample_params_dev.as_ptr(),
                            b_len as i32,
                            k_steps as i32,
                            g.n_vocab as i32,
                            self.scratch.reject_out_tokens_dev.as_mut_ptr() as *mut i32,
                            self.scratch.reject_keep_lens_dev.as_mut_ptr() as *mut i32,
                            st,
                        )
                    })?;
                    self.scratch.reject_out_tokens_dev.copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                        &self.stream,
                    )?;
                    self.scratch.reject_keep_lens_dev.copy_to_host_async(
                        &mut self.scratch.reject_keep_lens_pinned.as_mut_slice()[..b_len * 4],
                        &self.stream,
                    )?;
                    self.stream.sync()?;
                    let out_toks = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.sample_out_pinned.as_ptr() as *const i32,
                            total_rows,
                        )
                    }
                    .to_vec();
                    let kls = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.reject_keep_lens_pinned.as_ptr() as *const i32,
                            b_len,
                        )
                    }
                    .to_vec();
                    (out_toks, Some(kls))
                }
                #[cfg(target_os = "macos")]
                unreachable!("use_rejection is false on macOS")
            } else {
                // Legacy host-side exact-match path (default for greedy / A/B).
                self.batch_spec
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?
                    .verify_argmax
                    .copy_to_host_async(
                        &mut self.scratch.sample_out_pinned.as_mut_slice()[..total_rows * 4],
                        &self.stream,
                    )?;
                self.stream.sync()?;
                let out_toks = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.sample_out_pinned.as_ptr() as *const i32,
                        total_rows,
                    )
                }
                .to_vec();
                (out_toks, None)
            };
            let t_verify_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
            let t_s2 = std::time::Instant::now();
            let mut keep_lens_h = Vec::with_capacity(b_len);
            let mut results = Vec::with_capacity(b_len);
            let mut any_rollback = false;
            if let Some(kls) = precomputed_keep_lens {
                for bi in 0..b_len {
                    let base = bi * k_steps;
                    let keep_len = (kls[bi] as usize).clamp(1, k_steps);
                    let mut accepted = Vec::with_capacity(keep_len);
                    for i in 0..keep_len {
                        accepted.push(target_i32[base + i].max(0) as u32);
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
            } else {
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
            }

            // 6. Commit/rollback ALL `B` lanes x ALL `n_lin` GDN visits in 2 single GPU launches!
            {
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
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
                let gdn_fp16 = super::qwen4_gdn_state_fp16();
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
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
                    } else {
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
                    }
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

        // 7. Commit/finalize ALL lanes' verified target taps into their DFlash2 5-layer KV rings
        //    (when overlapped on `df2.side_stream`, taps for `0..k_steps` are already committed;
        //     we simply advance `note(pos0, k_steps)` and `truncate_hi(pos0 + keep_len)`!).
        {
            let df2 = self
                .dflash2
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("DFlash2 runtime not attached for commit"))?;
            let counts: Vec<usize> = keep_lens_h.iter().map(|&k| k as usize).collect();
            if overlap_spec.is_some() {
                for (bi, s) in slots.iter_mut().enumerate() {
                    let keep_len = counts[bi];
                    if let Some(ref mut df2_slot) = s.spec.dflash2 {
                        df2_slot.note(pos0s[bi], k_steps);
                        df2_slot.truncate_hi(pos0s[bi] + keep_len);
                    }
                    df2.record_accept(b_len, keep_len as u64);
                }
            } else {
                let backend = Qwen4DraftBackend::stream_only(&self.stream);
                let start_idxs: Vec<usize> = (0..b_len).map(|bi| bi * k_steps).collect();
                let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                    slots.iter_mut().map(|s| &mut s.spec).collect();
                df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s, &backend)?;
                for (bi, spec) in spec_refs.iter_mut().enumerate() {
                    let keep_len = counts[bi];
                    df2.on_rollback(spec, pos0s[bi] + keep_len);
                    df2.record_accept(b_len, keep_len as u64);
                }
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

    /// Opt-in fused piggyback prefill (`P` rows) + DFlash2 speculative verify (`B*K` rows) in ONE
    /// shared 40-layer forward pass (`BARBATOS_QWEN4_MIXED_SPEC=1`).
    ///
    /// If any precondition is unmet (e.g. `n_drafts == 0`, `B > df2_max_batch`, a lane cannot draft
    /// or lacks `K`-step context headroom, or `P + B*K > max_exec_rows`), cleanly falls back to the
    /// existing `K=1` `forward_mixed_prefill_decode_sampled`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mixed_prefill_spec_sampled(
        &mut self,
        prefill_slot: &mut Qwen4SlotStateGpu,
        prefill_tokens: &[u32],
        decode_slots: &mut [&mut Qwen4SlotStateGpu],
        anchors: &[u32],
        histories: &[&[u32]],
        samplings: &[Qwen4SamplingParams],
        n_drafts: usize,
        overlay: Option<&barbatos_rsi::DynamicOverlayHandle>,
    ) -> Result<Vec<Qwen4SpecStepResult>> {
        let p_len = prefill_tokens.len();
        let b_len = decode_slots.len();
        if p_len == 0 {
            bail!("forward_mixed_prefill_spec_sampled requires prefill_tokens.len() >= 1");
        }
        if b_len == 0
            || anchors.len() != b_len
            || histories.len() != b_len
            || samplings.len() != b_len
        {
            bail!(
                "forward_mixed_prefill_spec_sampled length mismatch: slots={b_len} anchors={} histories={} samplings={}",
                anchors.len(),
                histories.len(),
                samplings.len()
            );
        }
        let pos0s: Vec<usize> = decode_slots.iter().map(|s| s.pos).collect();
        let prev_ple_ctxs: Vec<[u32; 2]> = decode_slots.iter().map(|s| s.ple_prev_tokens).collect();
        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = true;
        self.last_batch_eff_drafts = 0;
        self.last_batch_gpu_mask.fill(false);

        let fallback_k1 = |exec: &mut Self,
                           pf_slot: &mut Qwen4SlotStateGpu,
                           dec_slots: &mut [&mut Qwen4SlotStateGpu]|
         -> Result<Vec<Qwen4SpecStepResult>> {
            let toks = exec.forward_mixed_prefill_decode_sampled(
                pf_slot,
                prefill_tokens,
                dec_slots,
                anchors,
                samplings,
                overlay,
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
            Ok(out)
        };

        let has_df2 = self.spec_method == SpecMethod::Dflash2 && self.dflash2.is_some();
        let all_can_draft = if let Some(ref df2_ref) = self.dflash2 {
            decode_slots
                .iter()
                .all(|s| s.slot_uid != prefill_slot.slot_uid && df2_ref.can_draft(&s.spec, s.pos))
        } else {
            false
        };
        let spec_max_b = super::qwen4_batch_spec_max_b();
        let mut n_drafts = mixed_spec_draft_count(
            true,
            b_len,
            p_len,
            self.df2_max_batch,
            spec_max_b,
            self.max_exec_rows,
            n_drafts,
            None,
            has_df2,
            all_can_draft,
        );
        if n_drafts == 0 {
            return fallback_k1(self, prefill_slot, decode_slots);
        }
        let mut k_steps = 1 + n_drafts;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let all_ctx_ready = decode_slots.iter().all(|s| {
            s.pos
                .checked_add(k_steps)
                .is_some_and(|end| end <= s.max_ctx && end <= max_supported_ctx)
        }) && self.scratch.supports_verify_rows(b_len * k_steps);
        if !all_ctx_ready {
            return fallback_k1(self, prefill_slot, decode_slots);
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
            self.mixed_graphs.clear();
        }

        // 1. Draft `n_drafts` tokens per decode lane (Prompt-Lookup -> DFlash2 single/batch graph).
        let rt_cfg = super::runtime_config::global();
        let prof_b = rt_cfg.batch_prof;
        let conf_trim = rt_cfg.conf_trim;
        let need_shadow = prof_b || conf_trim;
        let allow_lookup = !rt_cfg.disable_lookup;
        let mut shadow = [None; QWEN4_BATCH_SPEC_MAX_B_SPEC24];
        let mut drafts_opt: Vec<Option<Vec<u32>>> = vec![None; b_len];
        let mut gpu_indices: Vec<usize> = Vec::with_capacity(b_len);
        for bi in 0..b_len {
            if allow_lookup {
                if let Some(lkp) = decode_slots[bi].prompt_lookup_index.query_and_sync(
                    histories[bi],
                    anchors[bi],
                    n_drafts,
                ) {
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
            let df2 = self.dflash2.as_mut().ok_or_else(|| {
                anyhow::anyhow!("DFlash2 runtime not attached for mixed-spec draft")
            })?;
            if gpu_indices.len() == 1 {
                let bi = gpu_indices[0];
                let (d_ids, scores) = df2.draft_single(
                    &mut decode_slots[bi].spec,
                    anchors[bi],
                    pos0s[bi],
                    n_drafts,
                    &backend,
                )?;
                if need_shadow {
                    shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                }
                drafts_opt[bi] = Some(d_ids);
            } else {
                let gpu_anchors: Vec<u32> = gpu_indices.iter().map(|&bi| anchors[bi]).collect();
                let gpu_pos0s: Vec<usize> = gpu_indices.iter().map(|&bi| pos0s[bi]).collect();
                let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                    Vec::with_capacity(gpu_indices.len());
                for (bi, s) in decode_slots.iter_mut().enumerate() {
                    if drafts_opt[bi].is_none() {
                        spec_refs.push(&mut s.spec);
                    }
                }
                let batch_drafts =
                    df2.draft_batch(&mut spec_refs, &gpu_anchors, &gpu_pos0s, n_drafts, &backend)?;
                if batch_drafts.len() != gpu_indices.len() {
                    bail!(
                        "DFlash2 returned {} lanes for {} mixed-spec inputs",
                        batch_drafts.len(),
                        gpu_indices.len()
                    );
                }
                for (&bi, (d_ids, scores)) in gpu_indices.iter().zip(batch_drafts) {
                    if need_shadow {
                        shadow[bi] = shadow_draft_keep(&scores, n_drafts, self.df2_batch_conf);
                    }
                    drafts_opt[bi] = Some(d_ids);
                }
            }
        }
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

        let dec_rows = b_len * k_steps;
        let mut drafts_per_lane: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut flat_decode_tokens: Vec<u32> = Vec::with_capacity(dec_rows);
        for bi in 0..b_len {
            let d_ids = drafts_opt[bi]
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing mixed-spec draft for lane {bi}"))?;
            if d_ids.len() != n_drafts {
                bail!(
                    "DFlash2 mixed-spec lane {bi}: expected {n_drafts} proposals, got {}",
                    d_ids.len()
                );
            }
            flat_decode_tokens.push(anchors[bi]);
            flat_decode_tokens.extend_from_slice(&d_ids);
            drafts_per_lane.push(d_ids);
        }
        let mut all_tokens = Vec::with_capacity(p_len + dec_rows);
        all_tokens.extend_from_slice(prefill_tokens);
        all_tokens.extend_from_slice(&flat_decode_tokens);
        self.validate_tokens(&all_tokens, false)?;

        // 2. Stage GPU sampling params & repetition/presence penalties for the `B*K` decode verify rows.
        let sp_bytes = dec_rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        unsafe {
            let params_p = std::slice::from_raw_parts_mut(
                self.scratch.sample_params_pinned.as_mut_ptr() as *mut SampleTopKpParamsGpu,
                dec_rows,
            );
            for bi in 0..b_len {
                for r in 0..k_steps {
                    let row = bi * k_steps + r;
                    let salt = if samplings[bi].seed.is_some() {
                        ((pos0s[bi] + r) as u64).wrapping_add(1)
                    } else {
                        ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44)
                    };
                    params_p[row] = Self::make_sample_param_gpu(samplings[bi], salt, true);
                }
            }
        }
        self.scratch.sample_params_dev.copy_from_host_async(
            &self.scratch.sample_params_pinned.as_slice()[..sp_bytes],
            &self.stream,
        )?;
        self.stage_penalties_for_batch_slots(decode_slots, samplings, k_steps)?;

        // 3. Execute ONE fused forward pass: `[0..P]` prefill + `[P..P + B*K]` speculative verify!
        self.forward_chunk_inner(
            Qwen4SlotTarget::MixedSpec {
                prefill: prefill_slot,
                prefill_rows: p_len,
                decode_slots,
                k_steps,
            },
            &all_tokens,
            ForwardChunkOpts {
                capture_spec_snaps: true,
                capture_dflash_taps: true,
                overlay,
                ..Default::default()
            },
        )?;

        // 4. Speculative acceptance + GDN/PLE commit/rollback (reusing the BatchSpec kernels!).
        let on_device_accept = on_device_accept_enabled();
        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let ple_step_elems = g.hc_count * g.n_embd * 9;
        let ple_step_bytes = ple_step_elems * 4;
        let ple_lane_bytes = self
            .batch_spec
            .as_ref()
            .map(|b| b.ple_max_snaps)
            .unwrap_or(qwen4_batch_spec_max_k() - 1)
            * ple_step_bytes;

        let (keep_lens_h, results) = if on_device_accept {
            // When `token_embd` is GPU-resident, `scratch.tok_ids[p_len..p_len+dec_rows]` already
            // holds `flat_decode_tokens`. When embeddings are host-mmap, upload `flat_decode_tokens`
            // into `scratch.tok_ids[0..dec_rows]` for the on-device accept kernel.
            let flat_toks_dev_ptr = if self.weights.token_embd.is_some() {
                unsafe { (self.scratch.tok_ids.as_ptr() as *const i32).add(p_len) }
            } else {
                unsafe {
                    let tok_p = std::slice::from_raw_parts_mut(
                        self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                        dec_rows,
                    );
                    for (dst, &src) in tok_p.iter_mut().zip(flat_decode_tokens.iter()) {
                        *dst = src as i32;
                    }
                }
                self.scratch.tok_ids.copy_from_host_async(
                    &self.scratch.tok_ids_pinned.as_slice()[..dec_rows * 4],
                    &self.stream,
                )?;
                self.scratch.tok_ids.as_ptr() as *const i32
            };
            {
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
                let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
                let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
                let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
                let gdn_fp16 = super::qwen4_gdn_state_fp16();
                check(unsafe {
                    ffi::barbatos_qwen4_spec_accept_batch_i32(
                        flat_toks_dev_ptr,
                        bsnap.verify_argmax.as_ptr() as *const i32,
                        bsnap.keep_lens_dev.as_mut_ptr() as *mut i32,
                        b_len as i32,
                        k_steps as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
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
                    } else {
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
                    }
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
                        bsnap.ple_max_snaps as i32,
                        ple_step_elems as i32,
                        st,
                    )
                })?;
                bsnap.verify_argmax.copy_to_host_async(
                    &mut self.scratch.sample_out_pinned.as_mut_slice()[..dec_rows * 4],
                    &self.stream,
                )?;
                bsnap.keep_lens_dev.copy_to_host_async(
                    &mut bsnap.keep_lens_pinned.as_mut_slice()[..b_len * 4],
                    &self.stream,
                )?;
            }
            self.stream.sync()?;
            let target_i32: Vec<i32> = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.sample_out_pinned.as_ptr() as *const i32,
                    dec_rows,
                )
            }
            .to_vec();
            let keep_lens_h: Vec<i32> = {
                let bsnap = self
                    .batch_spec
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
                unsafe {
                    std::slice::from_raw_parts(bsnap.keep_lens_pinned.as_ptr() as *const i32, b_len)
                }
                .to_vec()
            };
            let mut results = Vec::with_capacity(b_len);
            for (bi, s) in decode_slots.iter_mut().enumerate() {
                let base = bi * k_steps;
                let keep_len = (keep_lens_h[bi] as usize).clamp(1, k_steps);
                let mut accepted = Vec::with_capacity(keep_len);
                for i in 0..keep_len {
                    accepted.push(target_i32[base + i].max(0) as u32);
                }
                let verified_block = flat_decode_tokens[base..base + k_steps].to_vec();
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
            (keep_lens_h, results)
        } else {
            self.batch_spec
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?
                .verify_argmax
                .copy_to_host_async(
                    &mut self.scratch.sample_out_pinned.as_mut_slice()[..dec_rows * 4],
                    &self.stream,
                )?;
            self.stream.sync()?;
            let target_i32: Vec<i32> = unsafe {
                std::slice::from_raw_parts(
                    self.scratch.sample_out_pinned.as_ptr() as *const i32,
                    dec_rows,
                )
            }
            .to_vec();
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
                    verified_block: flat_decode_tokens[base..base + k_steps].to_vec(),
                    n_committed: keep_len,
                });
            }
            {
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch spec scratch not allocated"))?;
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
                let gdn_fp16 = super::qwen4_gdn_state_fp16();
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_commit_batch_all_fp16state_f32(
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
                    } else {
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
                    }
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
                for (bi, s) in decode_slots.iter_mut().enumerate() {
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
            (keep_lens_h, results)
        };

        // 5. Reset non-tail prefill DFlash2 ring and commit ALL decode lanes' `keep_len` verified
        //    taps into their DFlash2 5-layer KV rings in ONE batched 6-launch pass!
        if let Some(ref mut df2_slot) = prefill_slot.spec.dflash2 {
            df2_slot.reset();
        }
        {
            let backend = Qwen4DraftBackend::stream_only(&self.stream);
            let df2 = self.dflash2.as_mut().ok_or_else(|| {
                anyhow::anyhow!("DFlash2 runtime not attached for mixed-spec commit")
            })?;
            let start_idxs: Vec<usize> = (0..b_len).map(|bi| bi * k_steps).collect();
            let counts: Vec<usize> = keep_lens_h.iter().map(|&k| k as usize).collect();
            let mut spec_refs: Vec<&mut super::slot::Qwen4SpecSlotState> =
                decode_slots.iter_mut().map(|s| &mut s.spec).collect();
            df2.on_commit_batch(&mut spec_refs, &start_idxs, &counts, &pos0s, &backend)?;
            for (bi, spec) in spec_refs.iter_mut().enumerate() {
                let keep_len = counts[bi];
                df2.on_rollback(spec, pos0s[bi] + keep_len);
                df2.record_accept(b_len, keep_len as u64);
            }
        }

        // Shadow-only: pair confidence by original lane index against verified
        // keep_len (anchor excluded in the helper). Aggregates only — no scores
        // or token IDs are written to logs.
        if prof_b {
            let summary =
                ShadowBatchSummary::from_batch(b_len, &gpu_indices, &shadow, &keep_lens_h);
            if summary.all_gpu_invalid {
                tracing::warn!(
                    b_len,
                    n_drafts,
                    invalid = summary.invalid,
                    df2_batch_conf = self.df2_batch_conf,
                    "qwen4 batch shadow confidence (mixed): all GPU lanes produced invalid/out-of-range scores (expected len==n_drafts in 0.0..=1.0)"
                );
            }
            eprintln!(
                "[qwen4-shadow] mixed=1 B={b_len} drafts={n_drafts} lookup={} invalid={} scored={} proposed={} accepted={} omitted_accepted={} retention={:.1}%{}",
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
        }

        Ok(results)
    }
}

/// Pure eligibility and draft-count decision for opt-in fused `MixedSpec` piggyback steps
/// (`BARBATOS_QWEN4_MIXED_SPEC=1`). Returns `0` when Case A must fall back to `K=1` mixed decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_spec_draft_count(
    mixed_spec_enabled: bool,
    b_len: usize,
    p_len: usize,
    df2_max_batch: usize,
    spec_max_b: usize,
    max_exec_rows: usize,
    min_req_drafts: usize,
    env_override: Option<usize>,
    has_dflash2: bool,
    all_can_draft: bool,
) -> usize {
    if !mixed_spec_enabled
        || !has_dflash2
        || !all_can_draft
        || b_len == 0
        || p_len == 0
        || min_req_drafts == 0
    {
        return 0;
    }
    let eff_max_b = df2_max_batch.min(spec_max_b);
    if b_len > eff_max_b {
        return 0;
    }
    let policy = if b_len == 1 {
        qwen4_batch_spec_max_k() - 1
    } else {
        super::batch_draft_limit(b_len, spec_max_b)
    };
    let mut n = env_override
        .unwrap_or(policy)
        .min(policy)
        .min(min_req_drafts);
    let row_cap = super::verify_row_capacity(spec_max_b);
    let snap_cap = super::verify_snap_capacity(spec_max_b);
    while n >= 1 {
        let k = 1 + n;
        let dec_rows = b_len.saturating_mul(k);
        if dec_rows <= row_cap
            && b_len.saturating_mul(n) <= snap_cap
            && p_len.saturating_add(dec_rows) <= max_exec_rows
        {
            return n;
        }
        n -= 1;
    }
    0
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
                // Missing verified keep_len (short array) -> no scored contribution;
                // counted as invalid below via `gpu_indices.len() - scored`.
                let Some(&keep_len) = keep_lens_h.get(bi) else {
                    continue;
                };
                // `keep_lens_h[bi]` includes the anchor token; subtract 1 for accepted drafts only.
                let actual = (keep_len as usize).saturating_sub(1);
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

/// Verified winning walk through a DDTree speculative token tree.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct SpecTreeVerifyResult {
    /// Accepted tree node indices starting from root `0` (`accepted_nodes.len() == keep_len`).
    pub accepted_nodes: Vec<usize>,
    /// Emitted output tokens (`accepted_tokens.len() == keep_len`), ending with the bonus/residual token.
    pub accepted_tokens: Vec<u32>,
}

/// Exact lossless SpecInfer multi-child sequential rejection sampling over a `BarbatosQwen4TreeMeta`
/// tree (`T <= 24`, depth `<= 8`), lazily fetching target logits ONLY for visited nodes along the
/// winning walk (`<= 8` nodes).
///
/// - When `sampling.temperature <= 0.0`, performs exact greedy argmax matching identical to
///   `barbatos_spec_tree_accept_greedy_i32`.
/// - When `sampling.temperature > 0.0`, at each node `u`:
///   1. Computes exact penalized target distribution `p_res = p_target(logits[u])`.
///   2. Iterates children `c_1 .. c_m` of `u`:
///      - Uses per-child draft distribution `q_j` from `child_dists[c_j]` when provided (e.g.,
///        stochastic SWOR / i.i.d. draft sampling), OR `DraftTokenDist::one_hot(tok[c_j])` for
///        deterministic DDTree beam children.
///      - Accepts child `c_j` with probability `min(1, p_res(tok[c_j]) / q_j(tok[c_j]))`.
///        If accepted, emits `tok[c_j]` and advances `u = c_j`.
///      - Otherwise updates `p_res(x) = max(0, p_res(x) - q_j(x))` and renormalizes before `c_{j+1}`.
///   3. If all children reject (or `u` is a leaf), draws the final bonus/residual token from `p_res`.
///
/// By induction on child index `j`, `Pr[output_step = x] == p_target(x)` holds identically for
/// every token `x` in the vocabulary for BOTH stochastic and deterministic multi-child trees!
#[allow(dead_code)]
pub(crate) fn spec_tree_verify_sampled<F>(
    tree: &ffi::BarbatosQwen4TreeMeta,
    mut fetch_node_logits: F,
    sampling: Qwen4SamplingParams,
    child_dists: Option<&[Option<DraftTokenDist>]>,
    base_seed: u64,
) -> Result<SpecTreeVerifyResult>
where
    F: FnMut(usize) -> Result<Vec<f32>>,
{
    let n_nodes = (tree.n_nodes as usize).min(ffi::BARBATOS_QWEN4_TREE_MAX_NODES);
    if n_nodes == 0 {
        bail!("spec_tree_verify_sampled called with empty tree (n_nodes=0)");
    }

    let mut accepted_nodes = Vec::with_capacity(ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH);
    let mut accepted_tokens = Vec::with_capacity(ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH);
    accepted_nodes.push(0usize);

    let mut u = 0usize;
    let mut step = 0usize;
    while step < ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH {
        let logits = fetch_node_logits(u)?;
        if logits.is_empty() {
            bail!("spec_tree_verify_sampled received empty logits for node {u}");
        }

        let off = (tree.child_offset[u].max(0) as usize).min(ffi::BARBATOS_QWEN4_TREE_MAX_NODES);
        let cnt = (tree.child_count[u].max(0) as usize)
            .min(ffi::BARBATOS_QWEN4_TREE_MAX_NODES.saturating_sub(off));

        if sampling.temperature <= 0.0 {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v || (v == best_v && i < best_i) {
                    best_v = v;
                    best_i = i;
                }
            }
            let argmax_tok = best_i as u32;
            let mut matched_child: Option<usize> = None;
            for j in 0..cnt {
                let c = tree.children[off + j];
                if c > 0 && (c as usize) < n_nodes && tree.tok_ids[c as usize] == argmax_tok as i32
                {
                    matched_child = Some(c as usize);
                    break;
                }
            }
            accepted_tokens.push(argmax_tok);
            if let Some(c) = matched_child {
                if accepted_nodes.len() < ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH {
                    accepted_nodes.push(c);
                    u = c;
                    step += 1;
                    continue;
                }
            }
            break;
        }

        let p_target = target_distribution_from_logits(&logits, sampling);
        let mut p_res = p_target.clone();
        let mut accepted_child: Option<(usize, u32)> = None;

        for j in 0..cnt {
            let c_raw = tree.children[off + j];
            if c_raw <= 0 || (c_raw as usize) >= n_nodes {
                continue;
            }
            let c = c_raw as usize;
            let tok_c = tree.tok_ids[c].max(0) as u32;
            let q_dist = child_dists
                .and_then(|arr| arr.get(c))
                .and_then(|opt| *opt)
                .unwrap_or_else(|| DraftTokenDist::one_hot(tok_c));
            let q_c = q_dist.prob_of(tok_c);
            if q_c <= 0.0 {
                continue;
            }
            let p_c = p_res
                .iter()
                .find(|&&(id, _)| id == tok_c)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let accept_prob = (p_c / q_c).min(1.0);
            let child_seed = base_seed
                ^ ((step as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((j as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                ^ ((c as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
            let r = u01_from_u64(child_seed);
            if r < accept_prob {
                accepted_child = Some((c, tok_c));
                break;
            }
            // Reject child c: update exact normalized residual p_res = norm(max(0, p_res - q_dist)).
            let mut z_rem = 0.0f64;
            let mut next_res: Vec<(u32, f64)> = Vec::with_capacity(p_res.len());
            for &(id, p_x) in &p_res {
                let rem = (p_x - q_dist.prob_of(id)).max(0.0);
                if rem > 0.0 {
                    next_res.push((id, rem));
                    z_rem += rem;
                }
            }
            if z_rem > 1e-15 {
                let inv_z = 1.0 / z_rem;
                for (_, w) in &mut next_res {
                    *w *= inv_z;
                }
                p_res = next_res;
            }
        }

        if let Some((c, tok_c)) = accepted_child {
            accepted_tokens.push(tok_c);
            if accepted_nodes.len() < ffi::BARBATOS_QWEN4_TREE_MAX_DEPTH {
                accepted_nodes.push(c);
                u = c;
                step += 1;
                continue;
            }
            break;
        }

        let bonus_seed = base_seed
            ^ ((step as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ ((u as u64 + 17).wrapping_mul(0x2545_f491_4f6c_dd1d));
        let bonus_dist = if p_res.is_empty() { &p_target } else { &p_res };
        let bonus_tok = sample_discrete(bonus_dist, bonus_seed);
        accepted_tokens.push(bonus_tok);
        break;
    }

    Ok(SpecTreeVerifyResult {
        accepted_nodes,
        accepted_tokens,
    })
}

#[cfg(test)]
mod bm_draft_tests {
    use super::{
        bucket_single_verify_drafts, common_width_trimmed_drafts, plan_prompt_lookup_verify,
        shadow_draft_keep, ShadowBatchSummary,
    };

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

    #[test]
    fn bm_shadow_summary_full_partial_rejection_and_missing_not_low() {
        // Full rejection: keep_len==1 is only the anchor -> 0 accepted drafts,
        // proposed 2 drafts are not "omitted" (nothing was accepted beyond them).
        let full = ShadowBatchSummary::from_batch(1, &[0], &[Some(2)], &[1]);
        assert_eq!(full.scored, 1);
        assert_eq!(full.proposed, 2);
        assert_eq!(full.accepted, 0);
        assert_eq!(full.omitted_accepted, 0);
        assert_eq!(full.retention_pct(), 100.0);

        // Partial rejection: proposed 3, keep_len 3 -> 2 accepted drafts, none omitted.
        let partial = ShadowBatchSummary::from_batch(1, &[0], &[Some(3)], &[3]);
        assert_eq!(partial.accepted, 2);
        assert_eq!(partial.omitted_accepted, 0);

        // Accepted beyond the proposed prefix: proposed 1, keep_len 4 -> 3 accepted,
        // 2 omitted by the shadow prefix.
        let over = ShadowBatchSummary::from_batch(1, &[0], &[Some(1)], &[4]);
        assert_eq!(over.accepted, 3);
        assert_eq!(over.omitted_accepted, 2);
        assert!((over.retention_pct() - 100.0 / 3.0).abs() < 1e-6);

        // Missing/invalid scores are NOT low confidence: no proposed/accepted
        // contribution at all, counted separately as `invalid`.
        let missing = ShadowBatchSummary::from_batch(1, &[0], &[None], &[5]);
        assert_eq!(missing.scored, 0);
        assert_eq!(missing.invalid, 1);
        assert_eq!(missing.proposed, 0);
        assert_eq!(missing.accepted, 0);
        assert!(!missing.all_gpu_invalid || missing.scored == 0);

        // Short keep_lens_h must not panic; lanes without a verified keep_len
        // contribute no scored/accepted counts (treated as invalid).
        let short = ShadowBatchSummary::from_batch(2, &[0, 1], &[Some(2), Some(2)], &[4]);
        assert_eq!(short.scored, 1);
        assert_eq!(short.proposed, 2);
        assert_eq!(short.accepted, 3);
        assert_eq!(short.invalid, 1);
    }

    #[test]
    fn single_verify_draft_bucketing_maps_steady_state_to_two_hot_shapes() {
        // Full 7-draft steady state maps every trimmed keep in 1..=7 to {3, 7} (rows {4, 8}).
        assert_eq!(bucket_single_verify_drafts(1, 7), 3);
        assert_eq!(bucket_single_verify_drafts(2, 7), 3);
        assert_eq!(bucket_single_verify_drafts(3, 7), 3);
        assert_eq!(bucket_single_verify_drafts(4, 7), 7);
        assert_eq!(bucket_single_verify_drafts(5, 7), 7);
        assert_eq!(bucket_single_verify_drafts(6, 7), 7);
        assert_eq!(bucket_single_verify_drafts(7, 7), 7);

        // Near end-of-turn max_tokens cap (avail < 7): still respects avail ceiling.
        assert_eq!(bucket_single_verify_drafts(1, 2), 2);
        assert_eq!(bucket_single_verify_drafts(2, 3), 3);
        assert_eq!(bucket_single_verify_drafts(2, 5), 3);
        assert_eq!(bucket_single_verify_drafts(4, 5), 5);

        // Prompt-lookup partial hits preserve FULL 4..6-token lookup length while padding
        // verify width strictly onto MOD-438's hot {3, 7} (rows {4, 8}) verify graphs!
        assert_eq!(plan_prompt_lookup_verify(7, 7), (7, 7));
        assert_eq!(plan_prompt_lookup_verify(6, 7), (6, 7));
        assert_eq!(plan_prompt_lookup_verify(5, 7), (5, 7));
        assert_eq!(plan_prompt_lookup_verify(4, 7), (4, 7));
        assert_eq!(plan_prompt_lookup_verify(3, 7), (3, 3));
        assert_eq!(plan_prompt_lookup_verify(2, 2), (2, 2));
        assert_eq!(plan_prompt_lookup_verify(1, 7), (1, 3));
    }

    #[test]
    fn prompt_lookup_index_matches_linear_scan_within_8k_window() {
        let mut hist: Vec<u32> = (0..1200).map(|i| (i * 17 + 3) as u32 % 5000).collect();
        // Plant an earlier 4-gram and a later 6-gram
        hist[100..108].copy_from_slice(&[7001, 7002, 7003, 7004, 8001, 8002, 8003, 8004]);
        hist[900..913].copy_from_slice(&[
            6001, 6002, 7001, 7002, 7003, 7004, 9001, 9002, 9003, 9004, 9005, 9006, 9007,
        ]);
        // Query ending with the 6-gram prefix
        hist.extend_from_slice(&[6001, 6002, 7001, 7002, 7003]);
        let linear = super::Qwen4Executor::prompt_lookup_draft(&hist, 7004, 7);
        let mut idx = super::super::lookup_index::PromptLookupIndex::new();
        let indexed = idx.query_and_sync(&hist, 7004, 7);
        assert_eq!(indexed, linear);
        assert_eq!(
            indexed.as_deref(),
            Some(&[9001, 9002, 9003, 9004, 9005, 9006, 9007][..])
        );
    }

    #[test]
    fn spec_verify_mode_distinguishes_all_eight_combinations_and_topkp_skip() {
        let mut seen = std::collections::HashSet::new();
        for oda in [false, true] {
            for rej in [false, true] {
                for ov in [false, true] {
                    let m = super::spec_verify_mode(oda, rej, ov);
                    assert!(
                        seen.insert(m),
                        "collision for oda={oda} rej={rej} ov={ov} -> {m}"
                    );
                    assert_eq!(super::should_skip_verify_sample_topkp(rej), rej);
                }
            }
        }
        assert_eq!(seen.len(), 8);
        assert_eq!(super::spec_verify_mode(false, false, false), 0);
        assert_eq!(super::spec_verify_mode(true, false, false), 1);
        assert_eq!(super::spec_verify_mode(true, true, false), 2);
        assert_eq!(super::spec_verify_mode(false, true, false), 3);
        assert_eq!(super::spec_verify_mode(false, false, true), 4);
        assert_eq!(super::spec_verify_mode(true, false, true), 5);
        assert_eq!(super::spec_verify_mode(true, true, true), 6);
        assert_eq!(super::spec_verify_mode(false, true, true), 7);
    }

    #[test]
    fn pad_batch_lookup_drafts_preserves_partial_hits_and_pads_with_eos() {
        let eos = 151_645u32;
        assert!(super::pad_batch_lookup_drafts(vec![], 7, eos).is_none());
        assert!(super::pad_batch_lookup_drafts(vec![10, 20], 0, eos).is_none());

        // Partial 4-token hit for n_drafts=7 -> padded to 7 with eos (one-hot dists)
        let (ids, dists) = super::pad_batch_lookup_drafts(vec![10, 20, 30, 40], 7, eos).unwrap();
        assert_eq!(ids, vec![10, 20, 30, 40, eos, eos, eos]);
        assert_eq!(dists.len(), 7);
        for (tok, dist) in ids.iter().zip(dists.iter()) {
            assert_eq!(dist.ids[0], *tok as i32);
            assert!((dist.probs[0] - 1.0).abs() < 1e-6);
        }

        // Exact 7-token hit stays unchanged; oversized hit truncates cleanly.
        let (ids7, _) = super::pad_batch_lookup_drafts(vec![1, 2, 3, 4, 5, 6, 7], 7, eos).unwrap();
        assert_eq!(ids7, vec![1, 2, 3, 4, 5, 6, 7]);
        let (ids5, _) = super::pad_batch_lookup_drafts(vec![1, 2, 3, 4, 5, 6, 7], 5, eos).unwrap();
        assert_eq!(ids5, vec![1, 2, 3, 4, 5]);
    }

    fn build_test_tree_10nodes() -> barbatos_cuda_sys::ffi::BarbatosQwen4TreeMeta {
        // 10-node, 3-branch tree (root 0 -> children {1, 2, 3}; 1 -> {4, 5}; 2 -> {6}; 4 -> {7}; 6 -> {8, 9})
        // Tokens at root=0: 0; children of 0 have tokens 1, 2, 3; children of 1 have tokens 4, 5; etc.
        let mut t = barbatos_cuda_sys::ffi::BarbatosQwen4TreeMeta {
            n_nodes: 10,
            n_branches: 4,
            ..Default::default()
        };
        let parents: [i8; 10] = [-1, 0, 0, 0, 1, 1, 2, 4, 6, 6];
        let toks: [i32; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        t.parent[..10].copy_from_slice(&parents);
        t.tok_ids[..10].copy_from_slice(&toks);
        // Build CSR children lists matching qdf2_select_tree_kernel.
        let mut cursor = 0usize;
        for u in 0..10 {
            t.child_offset[u] = cursor as i8;
            let mut cnt = 0i8;
            for (c, &p) in parents.iter().enumerate().take(10).skip(1) {
                if p == u as i8 {
                    t.children[cursor] = c as i8;
                    cursor += 1;
                    cnt += 1;
                }
            }
            t.child_count[u] = cnt;
        }
        t
    }

    #[test]
    fn tree_spec_greedy_verify_matches_all_branches_and_bonus_tokens() {
        let tree = build_test_tree_10nodes();
        let greedy = super::Qwen4SamplingParams::greedy();

        // Walk 0 -> 1 -> 4 -> 7 -> bonus 11
        let mut logits = vec![vec![0.0f32; 16]; 10];
        logits[0][1] = 5.0;
        logits[1][4] = 5.0;
        logits[4][7] = 5.0;
        logits[7][11] = 5.0;
        let mut visited = Vec::new();
        let res = super::spec_tree_verify_sampled(
            &tree,
            |u| {
                visited.push(u);
                Ok(logits[u].clone())
            },
            greedy,
            None,
            1,
        )
        .unwrap();
        assert_eq!(res.accepted_nodes, vec![0, 1, 4, 7]);
        assert_eq!(res.accepted_tokens, vec![1, 4, 7, 11]);
        assert_eq!(visited, vec![0, 1, 4, 7]);

        // Walk 0 -> 2 -> 6 -> 9 -> bonus 13
        let mut logits2 = vec![vec![0.0f32; 16]; 10];
        logits2[0][2] = 9.0;
        logits2[2][6] = 9.0;
        logits2[6][9] = 9.0;
        logits2[9][13] = 9.0;
        let res2 =
            super::spec_tree_verify_sampled(&tree, |u| Ok(logits2[u].clone()), greedy, None, 1)
                .unwrap();
        assert_eq!(res2.accepted_nodes, vec![0, 2, 6, 9]);
        assert_eq!(res2.accepted_tokens, vec![2, 6, 9, 13]);

        // Immediate mismatch at root 0 -> bonus 15
        let mut logits3 = vec![vec![0.0f32; 16]; 10];
        logits3[0][15] = 4.0;
        let res3 =
            super::spec_tree_verify_sampled(&tree, |u| Ok(logits3[u].clone()), greedy, None, 1)
                .unwrap();
        assert_eq!(res3.accepted_nodes, vec![0]);
        assert_eq!(res3.accepted_tokens, vec![15]);
    }

    #[test]
    fn tree_spec_specinfer_multi_child_swor_exact_distribution_and_chi_square() {
        // Monte Carlo lossless target distribution proof for SpecInfer multi-child sequential
        // rejection sampling with stochastic sampling-without-replacement (SWOR) children!
        const VOCAB: usize = 8;
        const N_TRIALS: usize = 120_000;
        let target_logits_root = vec![1.6f32, 1.3, 0.9, 0.4, -0.1, -0.5, -0.9, -1.3];
        let target_logits_child = vec![0.3f32, 1.8, 0.7, 1.1, -0.2, 0.5, -0.8, -1.0];
        let draft_base = [0.26f64, 0.22, 0.18, 0.12, 0.08, 0.06, 0.05, 0.03];
        let sampling = super::Qwen4SamplingParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..super::Qwen4SamplingParams::greedy()
        };
        let p_root = super::target_distribution_from_logits(&target_logits_root, sampling);
        let p_child = super::target_distribution_from_logits(&target_logits_child, sampling);

        let mut counts_pos0 = [0usize; VOCAB];
        let mut counts_pos1_when_tok1 = [0usize; VOCAB];
        let mut total_pos1_when_tok1 = 0usize;
        let mut total_accepted_depth1 = 0usize;

        for trial in 0..N_TRIALS {
            // Draw 3 SWOR children at depth 1 from draft_base (recording exact q_j for each child!).
            let mut rem = draft_base;
            let mut tree = barbatos_cuda_sys::ffi::BarbatosQwen4TreeMeta {
                n_nodes: 4,
                n_branches: 3,
                ..Default::default()
            };
            tree.child_offset[0] = 0;
            tree.child_count[0] = 3;
            let mut child_dists: [Option<super::DraftTokenDist>; 4] = [None; 4];

            for j in 0..3 {
                let z: f64 = rem.iter().sum();
                let mut q = super::DraftTokenDist::default();
                for x in 0..VOCAB {
                    q.ids[x] = x as i32;
                    q.probs[x] = (rem[x] / z) as f32;
                }
                let u = super::u01_from_u64(
                    (trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((j as u64 + 1) << 20),
                );
                let mut acc = 0.0f64;
                let mut chosen = VOCAB - 1;
                for (x, &prob) in q.probs.iter().enumerate().take(VOCAB) {
                    acc += prob as f64;
                    if u < acc {
                        chosen = x;
                        break;
                    }
                }
                rem[chosen] = 0.0;
                let node_id = j + 1;
                tree.parent[node_id] = 0;
                tree.tok_ids[node_id] = chosen as i32;
                tree.children[j] = node_id as i8;
                child_dists[node_id] = Some(q);
            }

            let res = super::spec_tree_verify_sampled(
                &tree,
                |u| {
                    if u == 0 {
                        Ok(target_logits_root.clone())
                    } else {
                        Ok(target_logits_child.clone())
                    }
                },
                sampling,
                Some(&child_dists),
                (trial as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0x1234_5678,
            )
            .unwrap();

            let tok0 = res.accepted_tokens[0] as usize;
            counts_pos0[tok0] += 1;
            if res.accepted_nodes.len() >= 2 {
                total_accepted_depth1 += 1;
                if tok0 == 1 {
                    let tok1 = res.accepted_tokens[1] as usize;
                    counts_pos1_when_tok1[tok1] += 1;
                    total_pos1_when_tok1 += 1;
                }
            }
        }

        // Check TV distance and Pearson chi-square at depth 0 (df = 7, crit p=0.001 is 24.32).
        let mut tv0 = 0.0f64;
        let mut chi2_0 = 0.0f64;
        for &(id, p) in &p_root {
            let obs = counts_pos0[id as usize] as f64;
            let exp = p * (N_TRIALS as f64);
            tv0 += 0.5 * ((obs / (N_TRIALS as f64)) - p).abs();
            chi2_0 += (obs - exp).powi(2) / exp;
        }
        assert!(
            tv0 < 0.008 && chi2_0 < 24.32,
            "SpecInfer SWOR depth-0 distribution mismatch: TV={tv0:.6}, chi2={chi2_0:.3}"
        );

        // Also check depth-1 bonus token distribution matches target_logits_child!
        assert!(total_accepted_depth1 > N_TRIALS * 80 / 100);
        assert!(total_pos1_when_tok1 > 10_000);
        let mut tv1 = 0.0f64;
        let mut chi2_1 = 0.0f64;
        for &(id, p) in &p_child {
            let obs = counts_pos1_when_tok1[id as usize] as f64;
            let exp = p * (total_pos1_when_tok1 as f64);
            tv1 += 0.5 * ((obs / (total_pos1_when_tok1 as f64)) - p).abs();
            chi2_1 += (obs - exp).powi(2) / exp;
        }
        assert!(
            tv1 < 0.015 && chi2_1 < 24.32,
            "SpecInfer SWOR depth-1 bonus mismatch: TV={tv1:.6}, chi2={chi2_1:.3}"
        );
    }

    #[test]
    fn tree_spec_specinfer_deterministic_beam_exact_distribution_and_higher_accept() {
        // Monte Carlo lossless target distribution proof for deterministic DDTree beam (`child_dists = None`
        // -> exact `one_hot` multi-child SpecInfer rejection), verifying BOTH:
        // 1. Exact target distribution recovery (TV < 0.008, chi2 < 24.32)
        // 2. Strictly higher acceptance probability than 1-child linear (`sum_{c} p(c)` vs `p(c_0)`).
        const VOCAB: usize = 8;
        const N_TRIALS: usize = 120_000;
        let target_logits = vec![1.2f32, 1.1, 0.95, 0.5, 0.1, -0.3, -0.7, -1.1];
        let sampling = super::Qwen4SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..super::Qwen4SamplingParams::greedy()
        };
        let p_target = super::target_distribution_from_logits(&target_logits, sampling);

        // 3-child deterministic beam at root proposing tokens {0, 1, 2}
        let mut tree = barbatos_cuda_sys::ffi::BarbatosQwen4TreeMeta {
            n_nodes: 4,
            n_branches: 3,
            ..Default::default()
        };
        tree.child_offset[0] = 0;
        tree.child_count[0] = 3;
        for j in 0..3 {
            let c = j + 1;
            tree.parent[c] = 0;
            tree.tok_ids[c] = j as i32;
            tree.children[j] = c as i8;
        }

        let mut counts = [0usize; VOCAB];
        let mut accepted = 0usize;
        for trial in 0..N_TRIALS {
            let res = super::spec_tree_verify_sampled(
                &tree,
                |_| Ok(target_logits.clone()),
                sampling,
                None,
                (trial as u64).wrapping_mul(0x94d0_49bb_1331_11eb) ^ 0xdead_beef,
            )
            .unwrap();
            counts[res.accepted_tokens[0] as usize] += 1;
            if res.accepted_nodes.len() >= 2 {
                accepted += 1;
            }
        }

        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        for &(id, p) in &p_target {
            let obs = counts[id as usize] as f64;
            let exp = p * (N_TRIALS as f64);
            tv += 0.5 * ((obs / (N_TRIALS as f64)) - p).abs();
            chi2 += (obs - exp).powi(2) / exp;
        }
        assert!(
            tv < 0.008 && chi2 < 24.32,
            "Deterministic beam SpecInfer distribution mismatch: TV={tv:.6}, chi2={chi2:.3}"
        );

        let p0 = p_target.iter().find(|&&(id, _)| id == 0).unwrap().1;
        let p012: f64 = p_target
            .iter()
            .filter(|&&(id, _)| id <= 2)
            .map(|&(_, p)| p)
            .sum();
        let emp_accept = (accepted as f64) / (N_TRIALS as f64);
        assert!(
            (emp_accept - p012).abs() < 0.008 && emp_accept > p0 + 0.25,
            "Deterministic beam accept rate {emp_accept:.4} expected ~{p012:.4} (linear {p0:.4})"
        );
    }
}
