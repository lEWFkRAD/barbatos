//! MTP (NextN) head runtime for Qwen4-35B-A3B: a single-purpose rows=1
//! forward of the one extra QSA decoder layer in the pack (`mtp.blk.0`),
//! composed ENTIRELY of existing `barbatos_cuda_sys` FFI kernels, and
//! wired into Barbatos via the `Qwen4Drafter` speculative decoding seam.
//!
//! The composition mirrors, call for call, the rows=1 (Single-target)
//! QSA + MoE path inside `Qwen4Executor::forward_chunk_inner`
//! (`qwen4/forward.rs`) and the rows=1 head path (output-HC collapse +
//! shared lm_head) at its end. It deliberately does NOT reuse the
//! executor's scratch or hot loop: the MTP layer runs outside the
//! monolithic forward, with its own small scratch, so the DFlash2 and
//! main paths stay untouched.
//!
//! One layer step:
//!   (a) embed the anchor token from the SHARED `target.token_embd` (or
//!       host `pack.read_token_embd_rows_f32` fallback when CPU-embedded);
//!   (b) input fusion: RMSNorm the embedding with `pre_fc_norm_embedding`
//!       and the captured 4-stream hidden [8192] with
//!       `pre_fc_norm_hidden`, run the two Q8_0 SoA projections
//!       (`fc_embedding`, `fc_hidden`) and SUM the two [2048] results.
//!       NOTE (pack contract): the pack stores the fusion as two separate
//!       projections that are summed — it is NOT one concatenated
//!       `[2048, 4096]` `eh_proj`.
//!   (c) HC pre-attention (same 1-row kernel trio `run_hc_pre` uses);
//!   (d) QSA 1-row: fused q6 projections, `qsa_prep_all_1row` (commits
//!       one KV entry into the SLOT's MTP KV buffers at `mtp_pos`),
//!       `qsa_attn_gate_splitk_q8_1row`;
//!   (e) HC pre-FFN + MoE 1-row (router, NVFP4 prezeroed path or the
//!       generic overlay path for Q8_0 experts, fused shared expert);
//!   (f) post-FFN HC inject-add -> the layer's new 4-stream hidden is
//!       stored back into `slot.spec.mtp.hidden` as the recurrence hidden
//!       for the next chained step; then the MTP `output_hc` collapse +
//!       the SHARED lm_head (`target.output_q8_soa`, or the BF16 head) ->
//!       argmax draft token.
//!
//! Chaining: `draft_block` repeats the step feeding the just-drafted
//! token + recurrence hidden, appending one MTP KV entry per step
//! (`mtp_pos += 1`). Rollback of speculative entries is just rewinding
//! `mtp_pos` — QSA KV is positional and dead entries are overwritten.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf};
use barbatos_loader::Qwen4ModelGeometry;

use crate::qwen4_dflash2::QDF2_MAX_DRAFTS;
use crate::qwen4_weights::{Qwen4HcWeights, Qwen4MixerWeights, Qwen4Weights};

use super::mtp_weights::Qwen4MtpWeights;
use super::slot::{Qwen4MtpSlotState, Qwen4SlotStateGpu, Qwen4SpecSlotState};
use super::spec_trait::{Qwen4DraftBackend, Qwen4Drafter, SpecMethod, SpecTapRequest};

/// Default maximum chained MTP draft tokens per verify step (configurable via
/// `BARBATOS_MTP_MAX_DRAFTS`, clamped to `1..=QDF2_MAX_DRAFTS`).
pub const QMTP_DEFAULT_MAX_DRAFTS: usize = 3;

static NEXT_QWEN4_MTP_UID: AtomicU64 = AtomicU64::new(1);

/// Small private scratch for the 1-row MTP forward (mirrors the field
/// layout / sizing conventions of the executor's `Qwen4Scratch`).
pub struct Qwen4MtpScratch {
    tok_id: DeviceBuf,        // [1] i32
    x_emb: DeviceBuf,         // [2048] F32
    emb_norm: DeviceBuf,      // [2048] F32
    hid_norm: DeviceBuf,      // [8192] F32
    fused_a: DeviceBuf,       // [2048] F32 (fc_embedding out)
    fused_b: DeviceBuf,       // [2048] F32 (fc_hidden out)
    h_cur: DeviceBuf,         // [8192] F32 4-stream hidden
    h_norm: DeviceBuf,        // [8192] F32
    hc_z: DeviceBuf,          // [256] F32
    hc_inj: DeviceBuf,        // [4] F32
    branch_in: DeviceBuf,     // [2048] F32
    branch_out: DeviceBuf,    // [2048] F32
    qkv_buf: DeviceBuf,       // [8192] F32 (QSA q proj)
    qsa_k: DeviceBuf,         // [512] F32
    qsa_v: DeviceBuf,         // [512] F32
    idx_q_in: DeviceBuf,      // [512] F32
    idx_k_in: DeviceBuf,      // [128] F32
    idx_q_out: DeviceBuf,     // [512] F32
    gdn_out: DeviceBuf,       // [4096] F32 (QSA Q)
    z_gate: DeviceBuf,        // [4096] F32 (QSA gate)
    qkv_silu: DeviceBuf,      // [8192] F32 (fallback attn out)
    q8_act: DeviceBuf,        // Q8_1 activations, sized for in_dim=8192
    q8_act2: DeviceBuf,       // second Q8_1 buffer (fusion hidden proj)
    router_logits: DeviceBuf, // [256] F32
    exp_ids: DeviceBuf,       // [8] i32
    exp_weights: DeviceBuf,   // [8] F32
    moe_gu: DeviceBuf,        // [8 * 512] F32
    moe_aux: DeviceBuf,       // grouped/overlay MoE aux (Q8_0 path)
    shexp_h: DeviceBuf,       // [512] F32
    shexp_scalar: DeviceBuf,  // [1] F32
    qsa_split_buf: DeviceBuf, // split-K QSA scratch
    logits: DeviceBuf,        // [n_vocab] F32
    argmax_out: DeviceBuf,    // [1] i32
}

impl Qwen4MtpScratch {
    pub fn alloc(n_vocab: usize) -> Result<Self> {
        Ok(Self {
            tok_id: DeviceBuf::alloc(4)?,
            x_emb: DeviceBuf::alloc(2048 * 4)?,
            emb_norm: DeviceBuf::alloc(2048 * 4)?,
            hid_norm: DeviceBuf::alloc(8192 * 4)?,
            fused_a: DeviceBuf::alloc(2048 * 4)?,
            fused_b: DeviceBuf::alloc(2048 * 4)?,
            h_cur: DeviceBuf::alloc(8192 * 4)?,
            h_norm: DeviceBuf::alloc(8192 * 4)?,
            hc_z: DeviceBuf::alloc(256 * 4)?,
            hc_inj: DeviceBuf::alloc(4 * 4)?,
            branch_in: DeviceBuf::alloc(2048 * 4)?,
            branch_out: DeviceBuf::alloc(2048 * 4)?,
            qkv_buf: DeviceBuf::alloc(8192 * 4)?,
            qsa_k: DeviceBuf::alloc(512 * 4)?,
            qsa_v: DeviceBuf::alloc(512 * 4)?,
            idx_q_in: DeviceBuf::alloc(512 * 4)?,
            idx_k_in: DeviceBuf::alloc(128 * 4)?,
            idx_q_out: DeviceBuf::alloc(512 * 4)?,
            gdn_out: DeviceBuf::alloc(4096 * 4)?,
            z_gate: DeviceBuf::alloc(4096 * 4)?,
            qkv_silu: DeviceBuf::alloc(8192 * 4)?,
            q8_act: DeviceBuf::alloc((8192 / 32) * 48)?,
            q8_act2: DeviceBuf::alloc((8192 / 32) * 48)?,
            router_logits: DeviceBuf::alloc(256 * 4)?,
            exp_ids: DeviceBuf::alloc(8 * 4)?,
            exp_weights: DeviceBuf::alloc(8 * 4)?,
            moe_gu: DeviceBuf::alloc(8 * 512 * 4)?,
            moe_aux: DeviceBuf::alloc(36 * 1024 * 1024)?,
            shexp_h: DeviceBuf::alloc(512 * 4)?,
            shexp_scalar: DeviceBuf::alloc(4)?,
            qsa_split_buf: DeviceBuf::alloc(16 * 1024 * 1024)?,
            logits: DeviceBuf::alloc(n_vocab * 4)?,
            argmax_out: DeviceBuf::alloc(4)?,
        })
    }
}

/// MTP head runtime: weights + private scratch + drafter telemetry.
/// Held by `Qwen4Executor::mtp` after `attach_mtp`, and implements `Qwen4Drafter`.
pub struct Qwen4MtpRuntime {
    pub mtp_uid: u64,
    pub weights: Qwen4MtpWeights,
    pub scratch: Qwen4MtpScratch,
    pub max_drafts_cap: usize,
    pub total_steps: u64,
    pub total_accepted_tokens: u64,
}

impl Qwen4MtpRuntime {
    pub fn new(weights: Qwen4MtpWeights, n_vocab: usize) -> Result<Self> {
        let max_drafts_cap = std::env::var("BARBATOS_MTP_MAX_DRAFTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(QMTP_DEFAULT_MAX_DRAFTS)
            .clamp(1, QDF2_MAX_DRAFTS);
        Ok(Self {
            mtp_uid: NEXT_QWEN4_MTP_UID.fetch_add(1, Ordering::Relaxed),
            scratch: Qwen4MtpScratch::alloc(n_vocab)?,
            weights,
            max_drafts_cap,
            total_steps: 0,
            total_accepted_tokens: 0,
        })
    }

    /// HC pre block, rows=1 Q8_0-SoA fast path — the same three kernel
    /// calls `Qwen4Executor::run_hc_pre` makes for rows=1 (group RMSNorm
    /// with Q8_1 quantize, down/SiLU/inject, up mix), except the up step
    /// uses `hc_up_q8_mix_q8_1row` so `branch_in` AND its Q8_1
    /// quantization both land (exactly the executor's pre-attn fast
    /// path). Bails when the HC block was loaded in BF16 form
    /// (`BARBATOS_QWEN4_BF16_HC=1`): the MTP runtime requires the
    /// default Q8_0 SoA HC path in v1.
    fn hc_pre_attn_1row(
        s: &mut Qwen4MtpScratch,
        g: &Qwen4ModelGeometry,
        hc: &Qwen4HcWeights,
        stream: &CudaStream,
    ) -> Result<()> {
        let (Some(down_q8), Some(up_q8)) = (&hc.down_q8_soa, &hc.up_q8_soa) else {
            bail!("MTP runtime requires Q8_0 SoA HC weights (BARBATOS_QWEN4_BF16_HC=1 is unsupported for MTP)");
        };
        let st = stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let lr = g.hc_lowrank as i32;
        check(unsafe {
            ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                s.h_cur.as_ptr() as *const f32,
                hc.norm.as_ptr() as *const f32,
                s.h_norm.as_mut_ptr() as *mut f32,
                s.q8_act.as_mut_ptr(),
                h_dim,
                hc_c,
                g.rms_eps,
                st,
            )
        })?;
        let inj_ptr = hc
            .inject
            .as_ref()
            .map(|b| b.as_ptr() as *const u16)
            .unwrap_or(std::ptr::null());
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                down_q8.as_ptr(),
                inj_ptr,
                s.q8_act.as_ptr(),
                s.h_norm.as_ptr() as *const f32,
                s.hc_z.as_mut_ptr() as *mut f32,
                s.hc_inj.as_mut_ptr() as *mut f32,
                lr,
                hc_dim,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                up_q8.as_ptr(),
                s.hc_z.as_ptr() as *const f32,
                s.h_norm.as_ptr() as *const f32,
                s.branch_in.as_mut_ptr() as *mut f32,
                s.q8_act.as_mut_ptr(),
                h_dim,
                lr,
                st,
            )
        })?;
        Ok(())
    }

    /// HC pre-FFN, rows=1: fused inject-add of the attention branch into
    /// `h_cur` + group RMSNorm/Q8_1 with the FFN HC norm (the executor's
    /// `hc_inject_rmsnorm_q8_1row`), then down/SiLU/inject and the plain
    /// up mix into `branch_in` — the executor's rows=1 pre-FFN sequence.
    fn hc_pre_ffn_1row(
        s: &mut Qwen4MtpScratch,
        g: &Qwen4ModelGeometry,
        hc: &Qwen4HcWeights,
        stream: &CudaStream,
    ) -> Result<()> {
        let (Some(down_q8), Some(up_q8)) = (&hc.down_q8_soa, &hc.up_q8_soa) else {
            bail!("MTP runtime requires Q8_0 SoA HC weights (BARBATOS_QWEN4_BF16_HC=1 is unsupported for MTP)");
        };
        let st = stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let lr = g.hc_lowrank as i32;
        check(unsafe {
            ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
                s.h_cur.as_mut_ptr() as *mut f32,
                s.branch_out.as_ptr() as *const f32,
                s.hc_inj.as_ptr() as *const f32,
                hc.norm.as_ptr() as *const f32,
                s.h_norm.as_mut_ptr() as *mut f32,
                s.q8_act.as_mut_ptr(),
                h_dim,
                hc_c,
                g.rms_eps,
                st,
            )
        })?;
        let inj_ptr = hc
            .inject
            .as_ref()
            .map(|b| b.as_ptr() as *const u16)
            .unwrap_or(std::ptr::null());
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                down_q8.as_ptr(),
                inj_ptr,
                s.q8_act.as_ptr(),
                s.h_norm.as_ptr() as *const f32,
                s.hc_z.as_mut_ptr() as *mut f32,
                s.hc_inj.as_mut_ptr() as *mut f32,
                lr,
                hc_dim,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
                up_q8.as_ptr(),
                s.hc_z.as_ptr() as *const f32,
                s.h_norm.as_ptr() as *const f32,
                s.branch_in.as_mut_ptr() as *mut f32,
                h_dim,
                lr,
                st,
            )
        })?;
        Ok(())
    }

    /// Output HC collapse, rows=1: the executor's rows=1 head sequence
    /// (group RMSNorm/Q8_1, down with NO inject, up mix) producing
    /// `branch_in` + its Q8_1 quantization in `q8_act` for the lm_head.
    fn hc_collapse_1row(
        s: &mut Qwen4MtpScratch,
        g: &Qwen4ModelGeometry,
        hc: &Qwen4HcWeights,
        stream: &CudaStream,
    ) -> Result<()> {
        let (Some(down_q8), Some(up_q8)) = (&hc.down_q8_soa, &hc.up_q8_soa) else {
            bail!("MTP runtime requires Q8_0 SoA HC weights (BARBATOS_QWEN4_BF16_HC=1 is unsupported for MTP)");
        };
        let st = stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let lr = g.hc_lowrank as i32;
        check(unsafe {
            ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                s.h_cur.as_ptr() as *const f32,
                hc.norm.as_ptr() as *const f32,
                s.h_norm.as_mut_ptr() as *mut f32,
                s.q8_act.as_mut_ptr(),
                h_dim,
                hc_c,
                g.rms_eps,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                down_q8.as_ptr(),
                std::ptr::null(),
                s.q8_act.as_ptr(),
                s.h_norm.as_ptr() as *const f32,
                s.hc_z.as_mut_ptr() as *mut f32,
                s.hc_inj.as_mut_ptr() as *mut f32,
                lr,
                hc_dim,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                up_q8.as_ptr(),
                s.hc_z.as_ptr() as *const f32,
                s.h_norm.as_ptr() as *const f32,
                s.branch_in.as_mut_ptr() as *mut f32,
                s.q8_act.as_mut_ptr(),
                h_dim,
                lr,
                st,
            )
        })?;
        Ok(())
    }

    /// One MTP layer step for `input_token`, reading the recurrence
    /// hidden from `state.hidden`, appending one KV entry at
    /// `state.mtp_pos`, writing the new recurrence hidden back, and
    /// returning the drafted token (greedy argmax of the shared head).
    fn forward_one(
        &mut self,
        target: &Qwen4Weights,
        state: &mut Qwen4MtpSlotState,
        input_token: u32,
        stream: &CudaStream,
    ) -> Result<u32> {
        let g = &target.geometry;
        let st = stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let mw = &self.weights;
        let lw = &mw.layer;
        let qsa = match &lw.mixer {
            Qwen4MixerWeights::Qsa(q) => q,
            Qwen4MixerWeights::Gdn(_) => {
                bail!("MTP layer mixer must be QSA (loader forces the QSA branch)")
            }
        };
        if state.mtp_pos >= state.max_ctx {
            bail!(
                "MTP forward: mtp_pos={} reached slot max_ctx={}",
                state.mtp_pos,
                state.max_ctx
            );
        }
        let pos = state.mtp_pos as i32;
        let s = &mut self.scratch;

        // (a) Embed the input token from the SHARED embedding table (GPU or CPU-embed fallback).
        if let Some(ref te) = target.token_embd {
            let tok_i32 = input_token as i32;
            s.tok_id
                .copy_from_host_async(&tok_i32.to_le_bytes(), stream)?;
            check(unsafe {
                ffi::barbatos_embed_bf16_f32(
                    te.as_ptr() as *const u16,
                    s.tok_id.as_ptr() as *const i32,
                    s.x_emb.as_mut_ptr() as *mut f32,
                    1,
                    h_dim,
                    st,
                )
            })?;
        } else {
            let mut x_vec = vec![0.0f32; g.n_embd];
            target
                .pack
                .read_token_embd_rows_f32(&[input_token], &mut x_vec)?;
            let x_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(x_vec.as_ptr() as *const u8, x_vec.len() * 4)
            };
            s.x_emb.copy_from_host_async(x_bytes, stream)?;
        }

        // (b) Fusion: two RMSNorms, two Q8_0 SoA GEMMs, SUM the results.
        // Pack layout is two separate projections summed:
        // `fc_embedding · enorm(emb) + fc_hidden · hnorm(hidden)`.
        check(unsafe {
            ffi::barbatos_rmsnorm_f32(
                s.x_emb.as_ptr() as *const f32,
                mw.pre_fc_norm_embedding.as_ptr() as *const f32,
                s.emb_norm.as_mut_ptr() as *mut f32,
                1,
                h_dim,
                g.rms_eps,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_rmsnorm_f32(
                state.hidden.as_ptr() as *const f32,
                mw.pre_fc_norm_hidden.as_ptr() as *const f32,
                s.hid_norm.as_mut_ptr() as *mut f32,
                1,
                hc_dim,
                g.rms_eps,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                s.emb_norm.as_ptr() as *const f32,
                s.q8_act.as_mut_ptr(),
                1,
                h_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                mw.fc_embedding.as_ptr(),
                s.q8_act.as_ptr(),
                s.fused_a.as_mut_ptr() as *mut f32,
                1,
                h_dim,
                h_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_quantize_q8_1_f32(
                s.hid_norm.as_ptr() as *const f32,
                s.q8_act2.as_mut_ptr(),
                1,
                hc_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                mw.fc_hidden.as_ptr(),
                s.q8_act2.as_ptr(),
                s.fused_b.as_mut_ptr() as *mut f32,
                1,
                h_dim,
                hc_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_cuda_vec_add_f32(
                s.fused_a.as_ptr() as *const f32,
                s.fused_b.as_ptr() as *const f32,
                s.branch_in.as_mut_ptr() as *mut f32,
                h_dim,
                st,
            )
        })?;

        // Expand the fused [2048] input into the 4-stream hidden [8192].
        check(unsafe {
            ffi::barbatos_qwen4_hc_expand_f32(
                s.branch_in.as_ptr() as *const f32,
                s.h_cur.as_mut_ptr() as *mut f32,
                1,
                h_dim,
                hc_c,
                st,
            )
        })?;

        // (c) HC pre-attention -> branch_in (+ q8_act = Q8_1(branch_in)).
        Self::hc_pre_attn_1row(&mut self.scratch, g, &lw.hc_attn, stream)?;
        let s = &mut self.scratch;

        // (d) QSA projections: fused 5-way Q6 GEMM, exactly as the
        // executor's QSA branch (5th slot unused: null / 0).
        let q_proj_dim = (g.n_head * 2 * g.head_dim) as i32; // 8192
        let kv_dim = (g.n_head_kv * g.head_dim) as i32; // 512
        let q_dim = (g.n_head * g.head_dim) as i32; // 4096
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
                qsa.attn_q.as_ptr(),
                s.qkv_buf.as_mut_ptr() as *mut f32,
                q_proj_dim,
                qsa.attn_k.as_ptr(),
                s.qsa_k.as_mut_ptr() as *mut f32,
                kv_dim,
                qsa.attn_v.as_ptr(),
                s.qsa_v.as_mut_ptr() as *mut f32,
                kv_dim,
                qsa.idx_q_proj.as_ptr(),
                s.idx_q_in.as_mut_ptr() as *mut f32,
                (g.indexer_n_heads * g.indexer_head_dim) as i32,
                qsa.idx_k_proj.as_ptr(),
                s.idx_k_in.as_mut_ptr() as *mut f32,
                g.indexer_head_dim as i32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                s.q8_act.as_ptr(),
                1,
                h_dim,
                st,
            )
        })?;
        // QSA prep + attention at `mtp_pos`, into the slot's MTP KV.
        if g.head_dim == 256 && g.n_head == 16 && g.n_head_kv == 2 {
            check(unsafe {
                ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                    s.qkv_buf.as_ptr() as *const f32,
                    s.qsa_k.as_ptr() as *const f32,
                    s.qsa_v.as_ptr() as *const f32,
                    qsa.attn_q_norm.as_ptr() as *const f32,
                    qsa.attn_k_norm.as_ptr() as *const f32,
                    s.idx_q_in.as_ptr() as *const f32,
                    s.idx_k_in.as_ptr() as *const f32,
                    qsa.idx_q_norm.as_ptr() as *const f32,
                    qsa.idx_k_norm.as_ptr() as *const f32,
                    s.gdn_out.as_mut_ptr() as *mut f32,
                    s.z_gate.as_mut_ptr() as *mut f32,
                    state.qsa_k.as_mut_ptr() as *mut u8,
                    state.qsa_v.as_mut_ptr() as *mut u8,
                    s.idx_q_out.as_mut_ptr() as *mut f32,
                    state.qsa_idx_k_raw.as_mut_ptr() as *mut f32,
                    state.qsa_idx_k_blk.as_mut_ptr() as *mut u8,
                    pos,
                    std::ptr::null(),
                    state.max_ctx as i32,
                    g.n_head as i32,
                    g.n_head_kv as i32,
                    g.head_dim as i32,
                    g.rope_dim as i32,
                    g.rope_theta,
                    g.rms_eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_f32(
                    s.gdn_out.as_ptr() as *const f32,
                    s.z_gate.as_ptr() as *const f32,
                    state.qsa_k.as_ptr() as *const u8,
                    state.qsa_v.as_ptr() as *const u8,
                    s.idx_q_out.as_ptr() as *const f32,
                    state.qsa_idx_k_blk.as_ptr() as *const u8,
                    s.q8_act.as_mut_ptr(),
                    s.qsa_split_buf.as_mut_ptr(),
                    pos,
                    std::ptr::null(),
                    g.n_head as i32,
                    g.n_head_kv as i32,
                    g.indexer_budget as i32,
                    st,
                )
            })?;
        } else {
            // General-geometry fallback: the rows-parameterized prep trio
            // + splitk attention with rows=1 (the executor's non-dpos
            // Single path with rows_i = 1).
            check(unsafe {
                ffi::barbatos_qwen4_qsa_q_prep_f32(
                    s.qkv_buf.as_ptr() as *const f32,
                    qsa.attn_q_norm.as_ptr() as *const f32,
                    s.gdn_out.as_mut_ptr() as *mut f32,
                    s.z_gate.as_mut_ptr() as *mut f32,
                    1,
                    pos,
                    g.n_head as i32,
                    g.head_dim as i32,
                    g.rope_dim as i32,
                    g.rope_theta,
                    g.rms_eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                    s.qsa_k.as_ptr() as *const f32,
                    s.qsa_v.as_ptr() as *const f32,
                    qsa.attn_k_norm.as_ptr() as *const f32,
                    state.qsa_k.as_mut_ptr() as *mut u8,
                    state.qsa_v.as_mut_ptr() as *mut u8,
                    1,
                    pos,
                    state.max_ctx as i32,
                    g.n_head_kv as i32,
                    g.head_dim as i32,
                    g.rope_dim as i32,
                    g.rope_theta,
                    g.rms_eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                    s.idx_q_in.as_ptr() as *const f32,
                    s.idx_k_in.as_ptr() as *const f32,
                    qsa.idx_q_norm.as_ptr() as *const f32,
                    qsa.idx_k_norm.as_ptr() as *const f32,
                    s.idx_q_out.as_mut_ptr() as *mut f32,
                    state.qsa_idx_k_raw.as_mut_ptr() as *mut f32,
                    state.qsa_idx_k_blk.as_mut_ptr() as *mut u8,
                    1,
                    pos,
                    state.max_ctx as i32,
                    g.rope_dim as i32,
                    g.rope_theta,
                    g.rms_eps,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                    s.gdn_out.as_ptr() as *const f32,
                    s.z_gate.as_ptr() as *const f32,
                    state.qsa_k.as_ptr() as *const u8,
                    state.qsa_v.as_ptr() as *const u8,
                    s.idx_q_out.as_ptr() as *const f32,
                    state.qsa_idx_k_blk.as_ptr() as *const u8,
                    s.qkv_silu.as_mut_ptr() as *mut f32,
                    s.qsa_split_buf.as_mut_ptr(),
                    1,
                    pos,
                    g.n_head as i32,
                    g.n_head_kv as i32,
                    g.head_dim as i32,
                    g.indexer_budget as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    s.qkv_silu.as_ptr() as *const f32,
                    s.q8_act.as_mut_ptr(),
                    1,
                    q_dim,
                    st,
                )
            })?;
        }
        // Attention output projection -> branch_out.
        check(unsafe {
            ffi::barbatos_q8_0_soa_gemm_preq_f32(
                qsa.attn_output.as_ptr(),
                s.q8_act.as_ptr(),
                s.branch_out.as_mut_ptr() as *mut f32,
                1,
                h_dim,
                q_dim,
                st,
            )
        })?;

        // (e) HC pre-FFN -> branch_in; router; routed experts; shared expert.
        Self::hc_pre_ffn_1row(&mut self.scratch, g, &lw.hc_ffn, stream)?;
        let s = &mut self.scratch;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                lw.ffn_gate_inp.as_ptr() as *const u16,
                s.branch_in.as_ptr() as *const f32,
                s.router_logits.as_mut_ptr() as *mut f32,
                1,
                g.n_expert as i32,
                h_dim,
                st,
            )
        })?;
        if lw.experts_quant_type == 40 {
            check(unsafe {
                ffi::barbatos_moe_route_softmax_zero_1row(
                    s.router_logits.as_ptr() as *const f32,
                    s.exp_ids.as_mut_ptr() as *mut i32,
                    s.exp_weights.as_mut_ptr() as *mut f32,
                    s.branch_out.as_mut_ptr() as *mut f32,
                    h_dim,
                    g.n_expert as i32,
                    g.n_expert_used as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
                    s.branch_in.as_ptr() as *const f32,
                    s.exp_ids.as_ptr() as *const i32,
                    s.exp_weights.as_ptr() as *const f32,
                    lw.expert_ptrs.as_ptr() as *const u64,
                    s.moe_gu.as_mut_ptr() as *mut f32,
                    s.branch_out.as_mut_ptr() as *mut f32,
                    h_dim,
                    g.n_ff_exp as i32,
                    g.n_expert_used as i32,
                    0.0,
                    0.0,
                    st,
                )
            })?;
        } else {
            // Q8_0 coda-style experts: the executor's generic path
            // (route_softmax + moe_forward_overlay with the layer's
            // quant type; Q8_0 == 8).
            check(unsafe {
                ffi::barbatos_moe_route_softmax(
                    s.router_logits.as_ptr() as *const f32,
                    s.exp_ids.as_mut_ptr() as *mut i32,
                    s.exp_weights.as_mut_ptr() as *mut f32,
                    1,
                    g.n_expert as i32,
                    g.n_expert_used as i32,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_moe_forward_overlay(
                    s.branch_in.as_ptr() as *const f32,
                    s.exp_ids.as_ptr() as *const i32,
                    s.exp_weights.as_ptr() as *const f32,
                    lw.expert_ptrs.as_ptr() as *const u64,
                    s.moe_gu.as_mut_ptr() as *mut f32,
                    s.branch_out.as_mut_ptr() as *mut f32,
                    s.moe_aux.as_mut_ptr(),
                    1,
                    h_dim,
                    g.n_ff_exp as i32,
                    g.n_expert_used as i32,
                    lw.experts_quant_type,
                    0.0,
                    0.0,
                    st,
                )
            })?;
        }
        // Shared expert (fused 1-row path, adds into branch_out).
        check(unsafe {
            ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                lw.ffn_gate_shexp.as_ptr(),
                lw.ffn_up_shexp.as_ptr(),
                lw.ffn_down_shexp.as_ptr(),
                lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                s.branch_in.as_ptr() as *const f32,
                s.shexp_h.as_mut_ptr() as *mut f32,
                s.shexp_scalar.as_mut_ptr() as *mut f32,
                s.branch_out.as_mut_ptr() as *mut f32,
                h_dim,
                g.n_ff_shared as i32,
                h_dim,
                st,
            )
        })?;

        // Post-FFN HC inject-add: h_cur becomes the layer's output
        // 4-stream hidden — the recurrence hidden for the next step.
        check(unsafe {
            ffi::barbatos_qwen4_hc_inject_add_f32(
                s.h_cur.as_mut_ptr() as *mut f32,
                s.branch_out.as_ptr() as *const f32,
                s.hc_inj.as_ptr() as *const f32,
                1,
                h_dim,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                state.hidden.as_mut_ptr(),
                s.h_cur.as_ptr(),
                (hc_dim as usize) * 4,
                st,
            )
        })?;
        state.has_hidden = true;

        // (f) MTP output_hc collapse -> SHARED lm_head -> argmax.
        Self::hc_collapse_1row(&mut self.scratch, g, &mw.output_hc, stream)?;
        let s = &mut self.scratch;
        if let Some(ref out_q8) = target.output_q8_soa {
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    out_q8.as_ptr(),
                    s.q8_act.as_ptr(),
                    s.logits.as_mut_ptr() as *mut f32,
                    1,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )
            })?;
        } else if let Some(ref out_bf) = target.output {
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    out_bf.as_ptr() as *const u16,
                    s.branch_in.as_ptr() as *const f32,
                    s.logits.as_mut_ptr() as *mut f32,
                    1,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )
            })?;
        } else {
            bail!("MTP forward: target has neither output_q8_soa nor BF16 output head");
        }
        check(unsafe {
            ffi::barbatos_argmax_f32(
                s.logits.as_ptr() as *const f32,
                s.argmax_out.as_mut_ptr() as *mut i32,
                1,
                g.n_vocab as i32,
                st,
            )
        })?;
        let mut id_host = [0u8; 4];
        s.argmax_out.copy_to_host_async(&mut id_host, stream)?;
        stream.sync()?;
        let id = i32::from_le_bytes(id_host);
        if id < 0 || (id as usize) >= g.n_vocab {
            bail!("MTP forward: argmax produced out-of-range token {id}");
        }
        Ok(id as u32)
    }

    /// Chained drafting directly on `Qwen4MtpSlotState`: run the MTP layer
    /// `n_drafts` times, feeding each just-drafted token (plus the recurrence
    /// hidden the step stored) back in as the next step's input. Appends one
    /// MTP KV entry per drafted token (`mtp_pos += 1` per step). Requires the
    /// slot's captured hidden (`has_hidden`); bails otherwise.
    pub fn draft_block_state(
        &mut self,
        target: &Qwen4Weights,
        state: &mut Qwen4MtpSlotState,
        anchor_token: u32,
        n_drafts: usize,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        if n_drafts == 0 {
            return Ok(Vec::new());
        }
        if (anchor_token as usize) >= target.geometry.n_vocab {
            bail!(
                "MTP draft_block anchor_token={anchor_token} >= n_vocab={}",
                target.geometry.n_vocab
            );
        }
        if !state.has_hidden {
            bail!(
                "MTP draft_block: slot has no captured MTP hidden yet \
                 (a target forward with SpecMethod::Mtp must run first)"
            );
        }
        if state.mtp_pos + n_drafts > state.max_ctx {
            bail!(
                "MTP draft_block: mtp_pos={} + n_drafts={n_drafts} exceeds slot max_ctx={}",
                state.mtp_pos,
                state.max_ctx
            );
        }
        let mut drafts = Vec::with_capacity(n_drafts);
        let mut cur = anchor_token;
        for _ in 0..n_drafts {
            let tok = self.forward_one(target, state, cur, stream)?;
            state.mtp_pos += 1;
            drafts.push(tok);
            cur = tok;
        }
        Ok(drafts)
    }

    /// Convenience wrapper over `draft_block_state` operating on a full `Qwen4SlotStateGpu`.
    /// Lazily ensures the slot's MTP state before drafting.
    pub fn draft_block(
        &mut self,
        target: &Qwen4Weights,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        n_drafts: usize,
        stream: &CudaStream,
    ) -> Result<Vec<u32>> {
        if n_drafts == 0 {
            return Ok(Vec::new());
        }
        slot.ensure_mtp_state(target, stream)?;
        let state = slot
            .spec
            .mtp
            .as_mut()
            .ok_or_else(|| anyhow!("MTP draft_block: slot MTP state not allocated"))?;
        state.last_draft_base_mtp_pos = state.mtp_pos;
        state.last_draft_target_pos0 = slot.pos;
        self.draft_block_state(target, state, anchor_token, n_drafts, stream)
    }
}

impl Qwen4Drafter for Qwen4MtpRuntime {
    fn kind(&self) -> SpecMethod {
        SpecMethod::Mtp
    }

    fn uid(&self) -> u64 {
        self.mtp_uid
    }

    fn max_drafts(&self) -> usize {
        self.max_drafts_cap
    }

    fn tap_request(&self) -> SpecTapRequest {
        SpecTapRequest::MtpLastHidden
    }

    fn can_draft(&self, slot_state: &Qwen4SpecSlotState, pos0: usize) -> bool {
        slot_state
            .mtp
            .as_ref()
            .map(|m| m.has_hidden && m.mtp_pos < m.max_ctx)
            .unwrap_or(false)
            && slot_state.mtp_hidden_pos == Some(pos0)
    }

    fn on_commit(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        _start_idx: usize,
        count: usize,
        pos0: usize,
        _backend: &Qwen4DraftBackend<'_>,
    ) -> Result<()> {
        if let Some(ref mut m) = slot_state.mtp {
            m.has_hidden = true;
            slot_state.mtp_hidden_pos = Some(pos0 + count);
        }
        Ok(())
    }

    fn on_rollback(&mut self, slot_state: &mut Qwen4SpecSlotState, keep_pos: usize) {
        if let Some(ref mut m) = slot_state.mtp {
            m.rollback_to_target_pos(keep_pos);
        }
    }

    fn draft_single(
        &mut self,
        slot_state: &mut Qwen4SpecSlotState,
        anchor_token: u32,
        pos0: usize,
        n_drafts: usize,
        backend: &Qwen4DraftBackend<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let weights = backend.weights.ok_or_else(|| {
            anyhow!("Qwen4MtpRuntime::draft_single requires Qwen4Weights")
        })?;
        let stream = backend.stream.ok_or_else(|| {
            anyhow!("Qwen4MtpRuntime::draft_single requires CudaStream")
        })?;
        let state = slot_state.mtp.as_mut().ok_or_else(|| {
            anyhow!("Qwen4MtpRuntime::draft_single called with uninitialized MTP slot state")
        })?;
        let k = n_drafts
            .min(self.max_drafts_cap)
            .min(state.max_ctx.saturating_sub(state.mtp_pos));
        state.last_draft_base_mtp_pos = state.mtp_pos;
        state.last_draft_target_pos0 = pos0;
        let drafts = self.draft_block_state(weights, state, anchor_token, k, stream)?;
        let confs = vec![1.0f32; drafts.len()];
        Ok((drafts, confs))
    }
}

#[cfg(test)]
mod tests {
    use barbatos_loader::Qwen4ModelGeometry;

    use crate::qwen4::slot::{compute_mtp_rollback_pos, mtp_slot_sizes, Qwen4SpecSlotState};
    use crate::qwen4::spec_trait::{SpecMethod, SpecTapRequest};

    use super::QMTP_DEFAULT_MAX_DRAFTS;

    fn test_geometry() -> Qwen4ModelGeometry {
        // Production-shaped geometry (values from the pack contract).
        Qwen4ModelGeometry {
            model_name: "test".to_string(),
            n_layers: 40,
            n_embd: 2048,
            n_vocab: 248320,
            context_length: 1048576,
            hc_count: 4,
            hc_lowrank: 256,
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rms_eps: 1e-6,
            full_pattern: vec![false; 40],
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_budget: 2048,
            ssm_key_heads: 16,
            ssm_val_heads: 32,
            ssm_head_dim: 128,
            ssm_conv_kernel: 4,
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            n_ff_shared: 512,
            bos_token_id: 248044,
            eos_token_id: 248044,
            image_token_id: None,
            loop_start: 16,
            loop_end: 24,
            loop_passes: 2,
            loop_alpha: 0.35,
            loop_blend: "exit".to_string(),
            ple: None,
            visits: Vec::new(),
            num_linear_visits: 0,
            num_full_visits: 0,
        }
    }

    #[test]
    fn mtp_slot_sizes_match_alloc_for_passes_qsa_visit() {
        let g = test_geometry();
        let max_ctx = 327_680usize;
        let (kv, idx_raw, idx_blk, hidden) = mtp_slot_sizes(&g, max_ctx);
        // Recompute with the exact expressions used in alloc_for_passes.
        let max_ctx_aligned = max_ctx.div_ceil(4) * 4;
        assert_eq!(kv, max_ctx_aligned * g.n_head_kv * g.head_dim);
        assert_eq!(idx_raw, 32 * g.indexer_head_dim * 4);
        assert_eq!(idx_blk, (max_ctx_aligned / 4) * g.indexer_head_dim);
        assert_eq!(hidden, 8192 * 4);
        // Concrete numbers for the production geometry at 327,680 ctx:
        // KV 167,772,160 B each for K and V; raw ring 16 KiB; blk ~10 MiB.
        assert_eq!(kv, 167_772_160);
        assert_eq!(idx_raw, 16_384);
        assert_eq!(idx_blk, 10_485_760);
    }

    #[test]
    fn mtp_slot_sizes_align_max_ctx_up_to_4() {
        let g = test_geometry();
        let (kv_a, _, blk_a, _) = mtp_slot_sizes(&g, 101);
        let (kv_b, _, blk_b, _) = mtp_slot_sizes(&g, 104);
        assert_eq!(kv_a, kv_b);
        assert_eq!(blk_a, blk_b);
        assert_eq!(kv_a, 104 * 2 * 256);
    }

    #[test]
    fn spec_slot_state_starts_lazy_with_no_mtp_allocation() {
        let mut st = Qwen4SpecSlotState::new();
        assert!(st.dflash2.is_none());
        assert!(st.mtp.is_none());
        assert_eq!(st.mtp_hidden_pos, None);
        st.mtp_hidden_pos = Some(12);
        st.reset_and_invalidate();
        assert_eq!(st.mtp_hidden_pos, None);
        assert!(st.mtp.is_none());
        const { assert!(QMTP_DEFAULT_MAX_DRAFTS >= 1) };
        assert_eq!(SpecMethod::Mtp.as_str(), "mtp");
        assert!(SpecTapRequest::MtpLastHidden.wants_mtp_last_hidden());
    }

    #[test]
    fn mtp_rollback_pos_rewinds_rejected_entries_and_is_idempotent() {
        // Prefill ended at target pos0=100; MTP drafted 3 tokens from base_mtp_pos=10 -> cur=13.
        // Only anchor accepted (keep_pos = 101): keep 1 entry -> mtp_pos=11.
        assert_eq!(compute_mtp_rollback_pos(13, 10, 100, 101), 11);
        // Idempotent if called again with same keep_pos:
        assert_eq!(compute_mtp_rollback_pos(11, 10, 100, 101), 11);
        // Full block accept (anchor + 3 drafts + bonus -> keep_pos = 104): capped at cur=13.
        assert_eq!(compute_mtp_rollback_pos(13, 10, 100, 104), 13);
        // Mid-block TIR rollback to keep_pos = 102 -> mtp_pos=12.
        assert_eq!(compute_mtp_rollback_pos(13, 10, 100, 102), 12);
        // Prompt-lookup step (mtp_pos did not advance: cur == base == 12) stays 12.
        assert_eq!(compute_mtp_rollback_pos(12, 12, 104, 105), 12);
    }
}
