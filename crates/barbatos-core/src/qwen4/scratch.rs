//! Device scratch buffers, speculative verification snapshot buffers, and PLE row ID hashing.

use anyhow::Result;
use barbatos_cuda_sys::{DeviceBuf, PinnedBuf};

use crate::qwen4_dflash2::{QDF2_BLOCK, QDF2_MAX_DRAFTS};
use crate::qwen4_weights::{Qwen4PleLayerWeights, Qwen4Weights};

use super::rejection::DRAFT_DIST_TOPK;
use super::sampling::{SampleTopKpParamsGpu, QWEN4_PENALTY_MAX_UNIQUE};
use super::slot::QsaBatchSlotGpu;

// The QSA batch kernel indexes one 1.5 MiB region per *target row*,
// not per request. Keep its address stable when decode logits grow.
const QSA_SPLIT_BYTES_PER_ROW: usize = 1536 * 1024;

pub(super) fn staged_rows_for(decode_cap: usize, max_b: usize, k8: bool, verify32: bool) -> usize {
    decode_cap.max(super::verify_row_capacity_for(max_b, k8, verify32))
}

pub(super) fn staged_rows(max_b: usize) -> usize {
    staged_rows_for(
        super::qwen4_max_batch_decode(),
        max_b,
        super::qwen4_batch_spec_k8_enabled(),
        super::qwen4_verify32_available(),
    )
}

pub(super) struct Qwen4Scratch {
    pub(super) tok_ids: DeviceBuf,
    pub(super) d_pos: DeviceBuf,   // [1] i32 device position for CUDA Graph single-token decode
    pub(super) x_emb: DeviceBuf,   // [R, 2048]
    pub(super) h_cur: DeviceBuf,   // [R, 8192]
    pub(super) h_norm: DeviceBuf,  // [R, 8192]
    pub(super) h_pass0: DeviceBuf, // [R, 8192] (saved at pass-0 exit of core)
    pub(super) hc_z: DeviceBuf,    // [R, 256]
    pub(super) hc_up: DeviceBuf,   // [R, 8192]
    pub(super) hc_inj: DeviceBuf,  // [R, 4]
    pub(super) branch_in: DeviceBuf, // [R, 2048]
    pub(super) branch_out: DeviceBuf, // [R, 2048]
    // GDN / QSA workspaces
    pub(super) qkv_buf: DeviceBuf,       // [R, 8192] (also holds QSA q_proj [R, 8192])
    pub(super) qkv_silu: DeviceBuf,      // [R, 8192]
    pub(super) z_gate: DeviceBuf,        // [R, 4096] (also holds QSA gate [R, 4096])
    pub(super) gdn_out: DeviceBuf,       // [R, 4096] (also holds QSA Q [R, 4096] / attn_out [R, 4096])
    pub(super) gdn_alpha: DeviceBuf,     // [R, 32]
    pub(super) gdn_beta: DeviceBuf,      // [R, 32]
    pub(super) qsa_k: DeviceBuf,         // [R, 512]
    pub(super) qsa_v: DeviceBuf,         // [R, 512]
    pub(super) idx_q_in: DeviceBuf,      // [R, 512]
    pub(super) idx_k_in: DeviceBuf,      // [R, 128]
    pub(super) idx_q_out: DeviceBuf,     // [R, 512]
    pub(super) qsa_split_buf: DeviceBuf, // 1.5 MiB per target row
    // PLE workspaces
    pub(super) ple_row_ids: DeviceBuf, // [R * 16] u64 device row IDs for GPU-resident PLE gather
    pub(super) ple_emb: DeviceBuf,   // [R, 2048]
    pub(super) ple_key: DeviceBuf,   // [R, 8192]
    pub(super) ple_val: DeviceBuf,   // [R, 2048]
    pub(super) ple_gated: DeviceBuf, // [R, 8192]
    // MoE workspaces
    pub(super) q8_act: DeviceBuf, // [R * (4096/32) * 48] pre-quantized Q8_1 activations for fast Q8_0 preq GEMV!
    pub(super) router_logits: DeviceBuf, // [R, 256]
    pub(super) exp_ids: DeviceBuf, // [R, 8]
    pub(super) exp_weights: DeviceBuf, // [R, 8]
    pub(super) moe_scratch_gu: DeviceBuf, // [R * 8 * 512]
    pub(super) moe_scratch_aux: DeviceBuf, // 32 MiB aux for grouped/TC MoE
    pub(super) shexp_h: DeviceBuf, // [R, 512]
    pub(super) shexp_out: DeviceBuf, // [R, 2048]
    pub(super) shexp_scalar: DeviceBuf, // [R, 1]
    // Logits & Top-K
    pub(super) logits: DeviceBuf,       // [1, 248320] F32
    pub(super) topk_ids: DeviceBuf,     // [64] i32
    pub(super) topk_probs: DeviceBuf,   // [64] f32
    pub(super) topk_entropy: DeviceBuf, // [1] f32
    pub(super) topk_margin: DeviceBuf,  // [1] f32
    pub(super) loop_drift: DeviceBuf,   // [R * 4] f32 per-stream pass-0->pass-1 L2 drift telemetry
    // Continuous-batching & GPU top-k/top-p sampling scratch (supports up to B=24 lanes)
    pub(super) ple_host_pinned: PinnedBuf, // [row_cap * 16 * 128] f32 pinned host staging
    pub(super) ple_ids_pinned: PinnedBuf,  // [row_cap * 16] u64 pinned staging for GPU-resident PLE gather
    pub(super) batch_ple_ptrs: DeviceBuf, // [QWEN4_MAX_BATCH_DECODE] u64 (slot ple_conv_hist ptrs)
    pub(super) batch_gdn_ptrs: DeviceBuf, // [64 * QWEN4_MAX_BATCH_DECODE * 2] u64 (conv_ptrs + ssm_ptrs)
    pub(super) batch_qsa_ptrs: DeviceBuf, // [32 * row_cap] QsaBatchSlotGpu
    pub(super) d_pos_batch: DeviceBuf, // [row_cap] i32 per-row dynamic KV positions for CUDA-Graphed batch steps!
    pub(super) batch_logits: DeviceBuf, // [QWEN4_MAX_BATCH_DECODE, 248320] F32 (~15.9 MiB)
    pub(super) sample_params_dev: DeviceBuf, // [row_cap] SampleTopKpParamsGpu
    pub(super) sample_out_ids: DeviceBuf, // [row_cap] i32
    pub(super) pen_descs_dev: DeviceBuf, // [row_cap] BarbatosLogitPenaltyDesc
    pub(super) pen_ids_dev: DeviceBuf, // [B * QWEN4_PENALTY_MAX_UNIQUE] i32
    pub(super) pen_counts_dev: DeviceBuf, // [B * QWEN4_PENALTY_MAX_UNIQUE] u16
    // Pinned host staging buffers for zero-sync async H2D/D2H on decode/batch/verify hot paths
    pub(super) tok_ids_pinned: PinnedBuf,
    pub(super) d_pos_pinned: PinnedBuf,
    pub(super) sample_params_pinned: PinnedBuf,
    pub(super) sample_out_pinned: PinnedBuf,
    pub(super) pen_descs_pinned: PinnedBuf,
    pub(super) pen_ids_pinned: PinnedBuf,
    pub(super) pen_counts_pinned: PinnedBuf,
    pub(super) batch_ple_ptrs_pinned: PinnedBuf,
    pub(super) batch_gdn_ptrs_pinned: PinnedBuf,
    pub(super) batch_qsa_ptrs_pinned: PinnedBuf,
    // Slot-agnostic prefill pointer tables for CUDA-Graphed Bucketed Piggyback (<6 KiB total)
    pub(super) prefill_ple_ptr: DeviceBuf,           // [1] u64
    pub(super) prefill_ple_ptr_pinned: PinnedBuf,    // [1] u64
    pub(super) prefill_gdn_ptrs: DeviceBuf,          // [64 * 2] u64 (conv_ptrs + ssm_ptrs)
    pub(super) prefill_gdn_ptrs_pinned: PinnedBuf,   // [64 * 2] u64
    pub(super) prefill_qsa_ptrs: DeviceBuf,          // [32] QsaBatchSlotGpu
    pub(super) prefill_qsa_ptrs_pinned: PinnedBuf,   // [32] QsaBatchSlotGpu
    // Packed adaptive-verification staging: fixed max 16 lanes (16 B descs) and
    // max 24 rows (i32 row_len table). Sizes are fixed, so ensure_batch_lanes
    // never reallocates these.
    pub(super) packed_lanes_dev: DeviceBuf,          // [16] BarbatosPackedLaneDesc (256 B)
    pub(super) packed_lanes_pinned: PinnedBuf,       // [16] BarbatosPackedLaneDesc (256 B)
    pub(super) packed_row_start_len_dev: DeviceBuf,  // [24] i32 (96 B)
    pub(super) packed_row_start_len_pinned: PinnedBuf, // [24] i32 (96 B)
    // Speculative rejection verification staging (~10 KiB total, zero realloc)
    pub(super) reject_draft_ids_dev: DeviceBuf,       // [row_cap] i32
    pub(super) reject_draft_ids_pinned: PinnedBuf,    // [row_cap] i32
    pub(super) reject_q_ids_dev: DeviceBuf,           // [row_cap, 16] i32
    pub(super) reject_q_ids_pinned: PinnedBuf,        // [row_cap, 16] i32
    pub(super) reject_q_probs_dev: DeviceBuf,         // [row_cap, 16] f32
    pub(super) reject_q_probs_pinned: PinnedBuf,      // [row_cap, 16] f32
    pub(super) reject_valid_drafts_dev: DeviceBuf,    // [cap] i32
    pub(super) reject_valid_drafts_pinned: PinnedBuf, // [cap] i32
    pub(super) reject_out_tokens_dev: DeviceBuf,      // [row_cap] i32
    pub(super) reject_keep_lens_dev: DeviceBuf,       // [cap] i32
    pub(super) reject_keep_lens_pinned: PinnedBuf,    // [cap] i32
    // Zero-sync GPU Draft -> Verify bridge staging (~5 KiB total, zero realloc)
    pub(super) bridge_meta_dev: DeviceBuf,            // [24] BarbatosQwen4DraftBridgeMeta (576 B)
    pub(super) bridge_meta_pinned: PinnedBuf,         // [24] BarbatosQwen4DraftBridgeMeta (576 B)
    pub(super) bridge_lkp_drafts_dev: DeviceBuf,      // [24 * 7] i32 (672 B)
    pub(super) bridge_lkp_drafts_pinned: PinnedBuf,   // [24 * 7] i32 (672 B)
    pub(super) draft_pen_descs_dev: DeviceBuf,        // [row_cap] BarbatosLogitPenaltyDesc (disjoint from verify!)
    pub(super) draft_pen_descs_pinned: PinnedBuf,     // [row_cap] BarbatosLogitPenaltyDesc
    pub(super) batch_lanes: usize,
}

impl Qwen4Scratch {
    pub(super) fn alloc(
        max_rows: usize,
        n_vocab: usize,
        max_passes: usize,
        batch_lanes: usize,
    ) -> Result<Self> {
        let r = max_rows;
        let cap = super::qwen4_max_batch_decode();
        let lanes = batch_lanes.clamp(1, cap);
        let row_cap = staged_rows(super::qwen4_batch_spec_max_b());
        let loop_r = if max_passes > 1 { r } else { 0 };
        let is_metal = barbatos_cuda_sys::backend_caps().backend_kind
            == barbatos_cuda_sys::GpuBackendKind::Metal;
        Ok(Self {
            tok_ids: DeviceBuf::alloc(r * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            x_emb: DeviceBuf::alloc(r * 2048 * 4)?,
            h_cur: DeviceBuf::alloc(r * 8192 * 4)?,
            h_norm: DeviceBuf::alloc(r * 8192 * 4)?,
            h_pass0: DeviceBuf::alloc((loop_r * 8192 * 4).max(16))?,
            hc_z: DeviceBuf::alloc(r * 256 * 4)?,
            hc_up: DeviceBuf::alloc(r * 8192 * 4)?,
            hc_inj: DeviceBuf::alloc(r * 4 * 4)?,
            branch_in: DeviceBuf::alloc(r * 2048 * 4)?,
            branch_out: DeviceBuf::alloc(r * 2048 * 4)?,
            qkv_buf: DeviceBuf::alloc(r * 8192 * 4)?,
            qkv_silu: DeviceBuf::alloc(r * 8192 * 4)?,
            z_gate: DeviceBuf::alloc(r * 4096 * 4)?,
            gdn_out: DeviceBuf::alloc(r * 4096 * 4)?,
            gdn_alpha: DeviceBuf::alloc(r * 32 * 4)?,
            gdn_beta: DeviceBuf::alloc(r * 32 * 4)?,
            qsa_k: DeviceBuf::alloc(r * 512 * 4)?,
            qsa_v: DeviceBuf::alloc(r * 512 * 4)?,
            idx_q_in: DeviceBuf::alloc(r * 512 * 4)?,
            idx_k_in: DeviceBuf::alloc(r * 128 * 4)?,
            idx_q_out: DeviceBuf::alloc(r * 512 * 4)?,
            qsa_split_buf: DeviceBuf::alloc(row_cap * QSA_SPLIT_BYTES_PER_ROW)?,
            ple_row_ids: DeviceBuf::alloc(r * 16 * 8)?,
            ple_emb: DeviceBuf::alloc(r * 2048 * 4)?,
            ple_key: DeviceBuf::alloc(r * 8192 * 4)?,
            ple_val: DeviceBuf::alloc(r * 2048 * 4)?,
            ple_gated: DeviceBuf::alloc(r * 8192 * 4)?,
            q8_act: DeviceBuf::alloc(r * (8192 / 32) * 48)?,
            router_logits: DeviceBuf::alloc(r * 256 * 4)?,
            exp_ids: DeviceBuf::alloc(r * 8 * 4)?,
            exp_weights: DeviceBuf::alloc(r * 8 * 4)?,
            moe_scratch_gu: DeviceBuf::alloc(r * 8 * 512 * 4)?,
            moe_scratch_aux: DeviceBuf::alloc(if is_metal { 16 } else { 36 * 1024 * 1024 })?,
            shexp_h: DeviceBuf::alloc(r * 512 * 4)?,
            shexp_out: DeviceBuf::alloc(r * 2048 * 4)?,
            shexp_scalar: DeviceBuf::alloc(r * 4)?,
            logits: DeviceBuf::alloc(n_vocab * 4)?,
            topk_ids: DeviceBuf::alloc(64 * 4)?,
            topk_probs: DeviceBuf::alloc(64 * 4)?,
            topk_entropy: DeviceBuf::alloc(4)?,
            topk_margin: DeviceBuf::alloc(4)?,
            loop_drift: DeviceBuf::alloc(r * 4 * 4)?,
            ple_host_pinned: PinnedBuf::alloc(row_cap * 16 * 128 * 4)?,
            ple_ids_pinned: PinnedBuf::alloc(r.max(row_cap) * 16 * 8)?,
            batch_ple_ptrs: DeviceBuf::alloc(cap * 8)?,
            batch_gdn_ptrs: DeviceBuf::alloc(64 * cap * 2 * 8)?,
            batch_qsa_ptrs: DeviceBuf::alloc(
                32 * row_cap * std::mem::size_of::<QsaBatchSlotGpu>(),
            )?,
            d_pos_batch: DeviceBuf::alloc(row_cap * 4)?,
            batch_logits: DeviceBuf::alloc(lanes * n_vocab * 4)?,
            sample_params_dev: DeviceBuf::alloc(
                row_cap
                    * std::mem::size_of::<SampleTopKpParamsGpu>(),
            )?,
            sample_out_ids: DeviceBuf::alloc(
                row_cap * 4,
            )?,
            pen_descs_dev: DeviceBuf::alloc(
                row_cap
                    * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
            )?,
            pen_ids_dev: DeviceBuf::alloc(cap * QWEN4_PENALTY_MAX_UNIQUE * 4)?,
            pen_counts_dev: DeviceBuf::alloc(cap * QWEN4_PENALTY_MAX_UNIQUE * 2)?,
            tok_ids_pinned: PinnedBuf::alloc(
                r.max(row_cap) * 4,
            )?,
            d_pos_pinned: PinnedBuf::alloc(
                (row_cap + 1) * 4,
            )?,
            sample_params_pinned: PinnedBuf::alloc(
                row_cap
                    * std::mem::size_of::<SampleTopKpParamsGpu>(),
            )?,
            sample_out_pinned: PinnedBuf::alloc(
                row_cap * 4,
            )?,
            pen_descs_pinned: PinnedBuf::alloc(
                row_cap
                    * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
            )?,
            pen_ids_pinned: PinnedBuf::alloc(cap * QWEN4_PENALTY_MAX_UNIQUE * 4)?,
            pen_counts_pinned: PinnedBuf::alloc(cap * QWEN4_PENALTY_MAX_UNIQUE * 2)?,
            batch_ple_ptrs_pinned: PinnedBuf::alloc(cap * 8)?,
            batch_gdn_ptrs_pinned: PinnedBuf::alloc(64 * cap * 2 * 8)?,
            batch_qsa_ptrs_pinned: PinnedBuf::alloc(
                32 * row_cap * std::mem::size_of::<QsaBatchSlotGpu>(),
            )?,
            prefill_ple_ptr: DeviceBuf::alloc(8)?,
            prefill_ple_ptr_pinned: PinnedBuf::alloc(8)?,
            prefill_gdn_ptrs: DeviceBuf::alloc(64 * 2 * 8)?,
            prefill_gdn_ptrs_pinned: PinnedBuf::alloc(64 * 2 * 8)?,
            prefill_qsa_ptrs: DeviceBuf::alloc(32 * std::mem::size_of::<QsaBatchSlotGpu>())?,
            prefill_qsa_ptrs_pinned: PinnedBuf::alloc(
                32 * std::mem::size_of::<QsaBatchSlotGpu>(),
            )?,
            packed_lanes_dev: DeviceBuf::alloc(16 * 16)?,
            packed_lanes_pinned: PinnedBuf::alloc(16 * 16)?,
            packed_row_start_len_dev: DeviceBuf::alloc(24 * 4)?,
            packed_row_start_len_pinned: PinnedBuf::alloc(24 * 4)?,
            reject_draft_ids_dev: DeviceBuf::alloc(row_cap * 4)?,
            reject_draft_ids_pinned: PinnedBuf::alloc(row_cap * 4)?,
            reject_q_ids_dev: DeviceBuf::alloc(row_cap * DRAFT_DIST_TOPK * 4)?,
            reject_q_ids_pinned: PinnedBuf::alloc(row_cap * DRAFT_DIST_TOPK * 4)?,
            reject_q_probs_dev: DeviceBuf::alloc(row_cap * DRAFT_DIST_TOPK * 4)?,
            reject_q_probs_pinned: PinnedBuf::alloc(row_cap * DRAFT_DIST_TOPK * 4)?,
            reject_valid_drafts_dev: DeviceBuf::alloc(cap * 4)?,
            reject_valid_drafts_pinned: PinnedBuf::alloc(cap * 4)?,
            reject_out_tokens_dev: DeviceBuf::alloc(row_cap * 4)?,
            reject_keep_lens_dev: DeviceBuf::alloc(cap * 4)?,
            reject_keep_lens_pinned: PinnedBuf::alloc(cap * 4)?,
            bridge_meta_dev: DeviceBuf::alloc(
                super::QWEN4_BATCH_SPEC_MAX_B_SPEC24
                    * std::mem::size_of::<barbatos_cuda_sys::ffi::BarbatosQwen4DraftBridgeMeta>(),
            )?,
            bridge_meta_pinned: PinnedBuf::alloc(
                super::QWEN4_BATCH_SPEC_MAX_B_SPEC24
                    * std::mem::size_of::<barbatos_cuda_sys::ffi::BarbatosQwen4DraftBridgeMeta>(),
            )?,
            bridge_lkp_drafts_dev: DeviceBuf::alloc(
                super::QWEN4_BATCH_SPEC_MAX_B_SPEC24 * crate::qwen4_dflash2::QDF2_MAX_DRAFTS * 4,
            )?,
            bridge_lkp_drafts_pinned: PinnedBuf::alloc(
                super::QWEN4_BATCH_SPEC_MAX_B_SPEC24 * crate::qwen4_dflash2::QDF2_MAX_DRAFTS * 4,
            )?,
            draft_pen_descs_dev: DeviceBuf::alloc(
                row_cap
                    * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
            )?,
            draft_pen_descs_pinned: PinnedBuf::alloc(
                row_cap
                    * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
            )?,
            batch_lanes: lanes,
        })
    }

    pub(super) fn supports_verify_rows(&self, rows: usize) -> bool {
        let params = rows * std::mem::size_of::<SampleTopKpParamsGpu>();
        let desc = rows * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>();
        self.qsa_split_buf.bytes() >= rows * QSA_SPLIT_BYTES_PER_ROW
            && self.d_pos_batch.bytes() >= rows * 4
            && self.d_pos_pinned.bytes() >= rows * 4
            && self.tok_ids_pinned.bytes() >= rows * 4
            && self.sample_params_pinned.bytes() >= params
            && self.sample_params_dev.bytes() >= params
            && self.sample_out_pinned.bytes() >= rows * 4
            && self.pen_descs_pinned.bytes() >= desc
            && self.pen_descs_dev.bytes() >= desc
    }

    pub(super) fn ensure_batch_lanes(&mut self, needed: usize, n_vocab: usize) -> Result<()> {
        let target = needed.clamp(1, super::qwen4_max_batch_decode());
        if target > self.batch_lanes {
            self.batch_logits = DeviceBuf::alloc(target * n_vocab * 4)?;
            self.batch_lanes = target;
        }
        Ok(())
    }
}

/// Compute exact Qwen4 PLE 16-head n-gram row indices matching `Qwen4MoeTextNGramEmbedding.forward`.
pub fn compute_ple_row_ids(
    tokens: &[u32],
    prev_ctx: &mut [u32; 2],
    eos_id: u32,
    ple: &Qwen4PleLayerWeights,
) -> Vec<u64> {
    let n = tokens.len();
    let mut hist = Vec::with_capacity(n + 2);
    hist.push(prev_ctx[0]);
    hist.push(prev_ctx[1]);
    hist.extend_from_slice(tokens);

    // Update prev_ctx for next call
    if n >= 2 {
        *prev_ctx = [tokens[n - 2], tokens[n - 1]];
    } else if n == 1 {
        *prev_ctx = [prev_ctx[1], tokens[0]];
    }

    // Track segment_start (inclusive) after every `eos_id`
    let total = hist.len();
    let mut seg_start = vec![0usize; total];
    let mut last_eos: isize = -1;
    for i in 0..total {
        seg_start[i] = (last_eos + 1) as usize;
        if hist[i] == eos_id {
            last_eos = i as isize;
        }
    }

    let m0 = ple.multipliers[0];
    let m1 = ple.multipliers[1];
    let m2 = ple.multipliers[2];

    let mut row_ids = Vec::with_capacity(n * 16);
    for i in 2..total {
        let pos_in_seg = i.saturating_sub(seg_start[i]);
        let s0 = hist[i] as i64;
        let s1 = if pos_in_seg >= 1 { hist[i - 1] } else { eos_id } as i64;
        let s2 = if pos_in_seg >= 2 { hist[i - 2] } else { eos_id } as i64;

        let h2 = s0.wrapping_mul(m0) ^ s1.wrapping_mul(m1);
        let h3 = h2 ^ s2.wrapping_mul(m2);

        for head in 0..8 {
            let v = ple.vocab_sizes[head];
            let r = h2.rem_euclid(v) + ple.offsets[head];
            row_ids.push(r as u64);
        }
        for head in 8..16 {
            let v = ple.vocab_sizes[head];
            let r = h3.rem_euclid(v) + ple.offsets[head];
            row_ids.push(r as u64);
        }
    }
    row_ids
}

/// Lazily allocated compact zero-snapshot log & batched-verify scratch for Qwen4 DFlash2 (~164 MiB vs ~800 MiB!).
pub(super) struct Qwen4SpecSnapBuf {
    /// Optional pre-step S_0 backup `[n_lin, 32, 128, 128]` F32 (60-108 MiB) for exact mid-block TIR double-rollback safety.
    /// Lazily allocated on macOS/unified-memory only when mid-block TIR rollback is enabled.
    pub(super) gdn_ssm_base: Option<DeviceBuf>,
    /// Compact pre-normalized verify log `[n_lin, QDF2_BLOCK, log_row_elems]` F32 (~10.2 MiB vs 756 MiB ssm_snaps!)
    pub(super) gdn_log_all: DeviceBuf,
    /// Contiguous per-visit conv snapshots `[n_lin, QDF2_MAX_DRAFTS, 8192, 3]` F32 (~36 MiB) for 1-launch GPU rollback!
    pub(super) gdn_conv_snaps_all: DeviceBuf,
    /// Number of linear visits allocated
    pub(super) n_lin_alloc: usize,
    /// Per-visit SSM state size in bytes (`ssm_val_heads * 128 * 128 * 4`)
    pub(super) ssm_step_bytes: usize,
    /// Elements per row in `gdn_log_all`: `(num_k_heads + num_v_heads) * 128 + 2 * num_v_heads`
    pub(super) log_row_elems: usize,
    /// Elements per step in `gdn_conv_snaps_all`: `conv_dim * 3`
    pub(super) conv_step_elems: usize,
    /// `[QDF2_MAX_DRAFTS, 8192, 9]` F32 (~2 MiB)
    pub(super) ple_conv_snaps: DeviceBuf,
    /// `[QDF2_BLOCK, n_vocab]` F32 (~7.95 MiB)
    pub(super) verify_logits: DeviceBuf,
    /// `[QDF2_BLOCK]` i32 (32 B)
    pub(super) verify_argmax: DeviceBuf,
}

/// Batched DFlash2 scratch: B*K <= 48 target rows; B*(K-1) <= 28 packed snapshots.
pub(super) struct Qwen4BatchSpecBuf {
    /// `[n_lin, verify_row_cap, log_row_elems]` F32
    pub(super) gdn_log_all: DeviceBuf,
    /// `[n_lin, verify_snap_cap, conv_step_elems]`, packed with the actual K-1 per lane.
    pub(super) gdn_conv_snaps_all: DeviceBuf,
    /// `[lanes, ple_max_snaps, 8192, 9]` F32, fixed stride for host and device rollback.
    pub(super) ple_conv_snaps: DeviceBuf,
    /// `[verify_row_cap, n_vocab]` F32
    pub(super) verify_logits: DeviceBuf,
    /// `[verify_row_cap]` i32
    pub(super) verify_argmax: DeviceBuf,
    /// `[lanes]` i32 per-lane accepted token counts for 2-launch GPU commit/rollback
    pub(super) keep_lens_dev: DeviceBuf,
    /// Pinned `[lanes]` i32 staging for zero-sync async H2D of `keep_lens_dev`
    pub(super) keep_lens_pinned: PinnedBuf,
    pub(super) n_lin_alloc: usize,
    pub(super) log_row_elems: usize,
    pub(super) conv_step_elems: usize,
    /// Per-lane snapshot stride in `ple_conv_snaps` (`7` when K8 enabled, `3` when legacy K4).
    pub(super) ple_max_snaps: usize,
}

impl Qwen4BatchSpecBuf {
    pub(super) fn alloc(w: &Qwen4Weights, max_passes: usize) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        let (_, base_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        let n_lin = if max_passes <= 1 {
            base_lin
        } else {
            base_lin.max(g.num_linear_visits).max(54)
        };
        let log_row_elems =
            (g.ssm_key_heads + g.ssm_val_heads) * g.ssm_head_dim + 2 * g.ssm_val_heads;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_elems = conv_dim * (g.ssm_conv_kernel - 1);
        let max_b = super::qwen4_batch_spec_max_b();
        let rows = super::verify_row_capacity(max_b);
        let snaps = super::verify_snap_capacity(max_b);
        let gdn_log_all = DeviceBuf::alloc(n_lin * rows * log_row_elems * 4)?;
        let gdn_conv_snaps_all = DeviceBuf::alloc(
            n_lin * snaps * conv_step_elems * 4,
        )?;
        // GDN uses packed B*(K-1) above (18/21/24/28). PLE uses a fixed stride of
        // `ple_max_snaps = qwen4_batch_spec_max_k() - 1` (7 when K8 is enabled, 3 when off).
        let lanes = max_b;
        let ple_max_snaps = super::qwen4_batch_spec_max_k() - 1;
        let ple_conv_snaps = DeviceBuf::alloc(
            lanes * ple_max_snaps * g.hc_count * g.n_embd * 9 * 4,
        )?;
        let verify_logits = DeviceBuf::alloc(rows * g.n_vocab * 4)?;
        let verify_argmax = DeviceBuf::alloc(rows * 4)?;
        let keep_lens_dev = DeviceBuf::alloc(lanes * 4)?;
        let keep_lens_pinned = PinnedBuf::alloc(lanes * 4)?;
        Ok(Self {
            gdn_log_all,
            gdn_conv_snaps_all,
            ple_conv_snaps,
            verify_logits,
            verify_argmax,
            keep_lens_dev,
            keep_lens_pinned,
            n_lin_alloc: n_lin,
            log_row_elems,
            conv_step_elems,
            ple_max_snaps,
        })
    }
}

impl Qwen4SpecSnapBuf {
    pub(super) fn alloc(w: &Qwen4Weights, max_passes: usize) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        let (_, base_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        let n_lin = if max_passes <= 1 {
            base_lin
        } else {
            base_lin.max(g.num_linear_visits).max(54)
        };
        let ssm_elem_bytes = if super::qwen4_gdn_state_fp16() { 2 } else { 4 };
        // Scaled FP16 appends one FP32 scale per (v_head, k_row, 16-v_col block):
        // 1 MiB FP16 data + 128 KiB scales = 1.125 MiB/visit (vs 2 MiB FP32).
        let ssm_step_bytes = if super::qwen4_gdn_state_fp16() {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
                + g.ssm_val_heads * g.ssm_head_dim * (g.ssm_head_dim / 16) * 4
        } else {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
        };
        let log_row_elems =
            (g.ssm_key_heads + g.ssm_val_heads) * g.ssm_head_dim + 2 * g.ssm_val_heads;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_elems = conv_dim * (g.ssm_conv_kernel - 1);
        let lazy_ssm_base = std::env::var("BARBATOS_QWEN4_LAZY_SSM_BASE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(cfg!(target_os = "macos"));
        let gdn_ssm_base = if lazy_ssm_base {
            None
        } else {
            Some(DeviceBuf::alloc(n_lin * ssm_step_bytes)?)
        };
        let gdn_log_all = DeviceBuf::alloc(n_lin * QDF2_BLOCK * log_row_elems * 4)?;
        let gdn_conv_snaps_all = DeviceBuf::alloc(n_lin * QDF2_MAX_DRAFTS * conv_step_elems * 4)?;
        let ple_conv_snaps = DeviceBuf::alloc(QDF2_MAX_DRAFTS * g.hc_count * g.n_embd * 9 * 4)?;
        let verify_logits = DeviceBuf::alloc(QDF2_BLOCK * g.n_vocab * 4)?;
        let verify_argmax = DeviceBuf::alloc(QDF2_BLOCK * 4)?;
        Ok(Self {
            gdn_ssm_base,
            gdn_log_all,
            gdn_conv_snaps_all,
            n_lin_alloc: n_lin,
            ssm_step_bytes,
            log_row_elems,
            conv_step_elems,
            ple_conv_snaps,
            verify_logits,
            verify_argmax,
        })
    }

    pub(super) fn ensure_ssm_base(&mut self) -> Result<()> {
        if self.gdn_ssm_base.is_none() {
            self.gdn_ssm_base = Some(DeviceBuf::alloc(self.n_lin_alloc * self.ssm_step_bytes)?);
        }
        Ok(())
    }
}

/// Lazily allocated scratch for DDTree + Twig Hybrid Tree Speculative Decoding (B=1, T <= 24).
/// Allocated ONLY when `BARBATOS_QWEN4_TREE_SPEC=1` (0 extra VRAM when default OFF).
#[allow(dead_code)]
pub(super) struct Qwen4TreeSpecBuf {
    pub(super) tree_meta_dev: DeviceBuf,
    pub(super) tree_meta_pinned: PinnedBuf,
    pub(super) prev_ple_ctx_dev: DeviceBuf,
    pub(super) prev_ple_ctx_pinned: PinnedBuf,
    pub(super) accepted_nodes_dev: DeviceBuf,
    pub(super) accepted_nodes_pinned: PinnedBuf,
    pub(super) accepted_tokens_dev: DeviceBuf,
    pub(super) accepted_tokens_pinned: PinnedBuf,
    pub(super) keep_len_dev: DeviceBuf,
    pub(super) keep_len_pinned: PinnedBuf,
    pub(super) gdn_ssm_base: Option<DeviceBuf>,
    pub(super) gdn_log_all: DeviceBuf,
    pub(super) gdn_conv_snaps_all: DeviceBuf,
    pub(super) ple_conv_snaps: DeviceBuf,
    pub(super) qsa_idx_k_save_all: DeviceBuf,
    pub(super) qsa_slots_dev: DeviceBuf,
    pub(super) qsa_slots_pinned: PinnedBuf,
    pub(super) qsa_idx_k_norm_ptrs_dev: DeviceBuf,
    pub(super) qsa_idx_k_norm_ptrs_pinned: PinnedBuf,
    pub(super) verify_logits: DeviceBuf,
    pub(super) verify_argmax: DeviceBuf,
    pub(super) n_lin_alloc: usize,
    pub(super) n_qsa_alloc: usize,
    pub(super) ssm_step_bytes: usize,
    pub(super) log_row_elems: usize,
    pub(super) conv_step_elems: usize,
    pub(super) max_tree_nodes: usize,
}

impl Qwen4TreeSpecBuf {
    #[allow(dead_code)]
    pub(super) fn alloc(w: &Qwen4Weights, max_passes: usize) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        let (_, base_lin, base_qsa) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        let n_lin = if max_passes <= 1 {
            base_lin
        } else {
            base_lin.max(g.num_linear_visits).max(54)
        };
        let n_qsa = base_qsa.max(g.num_full_visits).max(18);
        let max_tree_nodes = super::QWEN4_TREE_SPEC_MAX_NODES;
        let ssm_elem_bytes = if super::qwen4_gdn_state_fp16() { 2 } else { 4 };
        let ssm_step_bytes = if super::qwen4_gdn_state_fp16() {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
                + g.ssm_val_heads * g.ssm_head_dim * (g.ssm_head_dim / 16) * 4
        } else {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
        };
        let log_row_elems =
            (g.ssm_key_heads + g.ssm_val_heads) * g.ssm_head_dim + 2 * g.ssm_val_heads;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_elems = conv_dim * (g.ssm_conv_kernel - 1);
        let meta_bytes = std::mem::size_of::<barbatos_cuda_sys::ffi::BarbatosQwen4TreeMeta>();
        Ok(Self {
            tree_meta_dev: DeviceBuf::alloc(meta_bytes)?,
            tree_meta_pinned: PinnedBuf::alloc(meta_bytes)?,
            prev_ple_ctx_dev: DeviceBuf::alloc(8)?,
            prev_ple_ctx_pinned: PinnedBuf::alloc(8)?,
            accepted_nodes_dev: DeviceBuf::alloc(8 * 4)?,
            accepted_nodes_pinned: PinnedBuf::alloc(8 * 4)?,
            accepted_tokens_dev: DeviceBuf::alloc(8 * 4)?,
            accepted_tokens_pinned: PinnedBuf::alloc(8 * 4)?,
            keep_len_dev: DeviceBuf::alloc(4)?,
            keep_len_pinned: PinnedBuf::alloc(4)?,
            gdn_ssm_base: None,
            gdn_log_all: DeviceBuf::alloc(n_lin * max_tree_nodes * log_row_elems * 4)?,
            gdn_conv_snaps_all: DeviceBuf::alloc(n_lin * max_tree_nodes * conv_step_elems * 4)?,
            ple_conv_snaps: DeviceBuf::alloc(max_tree_nodes * g.hc_count * g.n_embd * 9 * 4)?,
            qsa_idx_k_save_all: DeviceBuf::alloc(n_qsa * max_tree_nodes * 128 * 4)?,
            qsa_slots_dev: DeviceBuf::alloc(n_qsa * std::mem::size_of::<QsaBatchSlotGpu>())?,
            qsa_slots_pinned: PinnedBuf::alloc(n_qsa * std::mem::size_of::<QsaBatchSlotGpu>())?,
            qsa_idx_k_norm_ptrs_dev: DeviceBuf::alloc(n_qsa * 8)?,
            qsa_idx_k_norm_ptrs_pinned: PinnedBuf::alloc(n_qsa * 8)?,
            verify_logits: DeviceBuf::alloc(max_tree_nodes * g.n_vocab * 4)?,
            verify_argmax: DeviceBuf::alloc(max_tree_nodes * 4)?,
            n_lin_alloc: n_lin,
            n_qsa_alloc: n_qsa,
            ssm_step_bytes,
            log_row_elems,
            conv_step_elems,
            max_tree_nodes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_staged_rows_scales_proportionally_without_overhead_at_batch64() {
        // Default BATCH24: 24 rows (or 32/48 with wide spec).
        assert_eq!(staged_rows_for(24, 6, false, false), 24);
        assert_eq!(staged_rows_for(24, 16, true, true), 32);
        assert_eq!(staged_rows_for(24, 24, true, true), 48);

        // BATCH64 pays 0 extra QSA split VRAM vs before (exactly 64 * 1.5 MiB = 96 MiB).
        let rows64 = staged_rows_for(64, 24, true, true);
        assert_eq!(rows64, 64);
        assert_eq!(rows64 * QSA_SPLIT_BYTES_PER_ROW, 96 * 1024 * 1024);

        // BATCH128 lifts cleanly to 128 rows (128 * 1.5 MiB = 192 MiB).
        let rows128 = staged_rows_for(128, 24, true, true);
        assert_eq!(rows128, 128);
        assert_eq!(rows128 * QSA_SPLIT_BYTES_PER_ROW, 192 * 1024 * 1024);
    }
}
