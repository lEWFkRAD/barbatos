//! Hyper-Connections (HC pre/post), token embedding, vision splicing, and Per-Layer Embedding (PLE) stages.

use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::QDF2_WIDTH;
use crate::qwen4_weights::Qwen4HcWeights;

use super::super::scratch::{compute_ple_row_ids, Qwen4Scratch};
use super::super::slot::Qwen4SlotTarget;
use super::super::vision_splice::{
    image_row_positions, splice_vision_rows_device, splice_vision_rows_host,
    validate_vision_splice, Qwen4VisionEmbeddings,
};
use super::super::{
    packed_verify, verify_fast, Qwen4Executor, QWEN4_BATCH_SPEC_MAX_ROWS, QWEN4_MAX_BATCH_DECODE,
};
use super::prof::{ForwardProf, ProfBucket};
use super::{ForwardCtx, PlePrefetchState};

/// Q8_1 quantization (`hc_inject_rmsnorm_q8_*`) so `run_lm_head_and_verify` can skip
/// the standalone `hc_group_rmsnorm_q8_multi_f32` launch.
#[inline]
pub(super) fn should_fuse_last_layer_output_hc(
    capture_spec_snaps: bool,
    mixed_prefill_rows: usize,
    compute_last_logits: bool,
    is_batch: bool,
    rows: usize,
    has_fast_output_head: bool,
    has_output_hc_q8: bool,
) -> bool {
    if !has_output_hc_q8 {
        return false;
    }
    if capture_spec_snaps && mixed_prefill_rows == 0 {
        return true;
    }
    compute_last_logits
        && (rows == 1
            || (is_batch
                && rows <= super::super::QWEN4_MAX_BATCH_DECODE_128
                && has_fast_output_head))
}

impl Qwen4Executor {
    pub(super) fn run_hc_pre(
        g: &barbatos_loader::Qwen4ModelGeometry,
        scratch: &mut Qwen4Scratch,
        stream: &CudaStream,
        hc: &Qwen4HcWeights,
        rows: i32,
        compute_inject: bool,
        pre_normed_q8: bool,
    ) -> Result<()> {
        let _ = Self::run_hc_pre_ex(
            g,
            scratch,
            stream,
            hc,
            rows,
            compute_inject,
            pre_normed_q8,
            false,
            true,
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_pre_ex(
        g: &barbatos_loader::Qwen4ModelGeometry,
        scratch: &mut Qwen4Scratch,
        stream: &CudaStream,
        hc: &Qwen4HcWeights,
        rows: i32,
        compute_inject: bool,
        pre_normed_q8: bool,
        pre_inj_partials_ready: bool,
        save_mixed: bool,
        produce_q8: bool,
    ) -> Result<bool> {
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let lr = g.hc_lowrank as i32;
        let st = stream.raw();

        let inj_ptr = if compute_inject {
            hc.inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null())
        } else {
            std::ptr::null()
        };
        if let (Some(ref down_q8), Some(ref up_q8)) = (&hc.down_q8_soa, &hc.up_q8_soa) {
            if rows == 1 && hc_c == 4 && (hc_dim & 31) == 0 && (lr & 31) == 0 {
                if !pre_normed_q8 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            scratch.q8_act.as_mut_ptr(),
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        down_q8.as_ptr(),
                        inj_ptr,
                        scratch.q8_act.as_ptr(),
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_z.as_mut_ptr() as *mut f32,
                        scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
                        up_q8.as_ptr(),
                        scratch.hc_z.as_ptr() as *const f32,
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.branch_in.as_mut_ptr() as *mut f32,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                return Ok(false);
            }
            let can_fused_prefill = cfg!(not(target_os = "macos"))
                && rows >= 32
                && hc_c == 4
                && h_dim == 2048
                && (lr & 63) == 0;
            let mut inj_partials_ready = pre_inj_partials_ready && can_fused_prefill;
            let inj_partials_ptr = scratch.hc_up.as_mut_ptr() as *mut f32;
            if !pre_normed_q8 {
                if can_fused_prefill && compute_inject && !inj_ptr.is_null() {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_inj_multi_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            scratch.q8_act.as_mut_ptr(),
                            inj_ptr,
                            inj_partials_ptr,
                            rows,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    inj_partials_ready = true;
                } else if (h_dim & 31) == 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            scratch.q8_act.as_mut_ptr(),
                            rows,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                            scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            scratch.h_norm.as_mut_ptr() as *mut f32,
                            rows,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            scratch.h_norm.as_ptr() as *const f32,
                            scratch.q8_act.as_mut_ptr(),
                            rows,
                            hc_dim,
                            st,
                        )
                    })?;
                }
            }
            check(unsafe {
                ffi::barbatos_q8_0_soa_gemm_preq_f32(
                    down_q8.as_ptr(),
                    scratch.q8_act.as_ptr(),
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    rows,
                    lr,
                    hc_dim,
                    st,
                )
            })?;
            if can_fused_prefill {
                // Disjoint region inside idle scratch.hc_up ([0..rows*64] = inj_partials,
                // [align256(rows*64)..] = z_q8_1) so z_q8_1 never aliases q8_out (scratch.q8_act).
                let z_q8_off = ((rows as usize) * 64 + 255) & !255;
                let z_q8_ptr = unsafe {
                    (scratch.hc_up.as_mut_ptr() as *mut u8).add(z_q8_off) as *mut std::ffi::c_void
                };
                let (p_in, p_out) = if inj_partials_ready {
                    (
                        inj_partials_ptr as *const f32,
                        scratch.hc_inj.as_mut_ptr() as *mut f32,
                    )
                } else {
                    (std::ptr::null(), std::ptr::null_mut())
                };
                check(unsafe {
                    ffi::barbatos_qwen4_hc_silu_div_q8_f32(
                        scratch.hc_z.as_ptr() as *const f32,
                        z_q8_ptr,
                        p_in,
                        p_out,
                        rows,
                        lr,
                        hc_c,
                        st,
                    )
                })?;
                let mixed_dst = if save_mixed {
                    scratch.branch_in.as_mut_ptr() as *mut f32
                } else {
                    std::ptr::null_mut()
                };
                let q8_dst = if produce_q8 {
                    scratch.q8_act.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_preq_f32(
                        up_q8.as_ptr(),
                        z_q8_ptr as *const std::ffi::c_void,
                        scratch.h_norm.as_ptr() as *const f32,
                        mixed_dst,
                        q8_dst,
                        rows,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                if compute_inject && !inj_partials_ready {
                    if let Some(ref inj_w) = hc.inject {
                        check(unsafe {
                            ffi::barbatos_bf16_gemm_f32(
                                inj_w.as_ptr() as *const u16,
                                scratch.h_norm.as_ptr() as *const f32,
                                scratch.hc_inj.as_mut_ptr() as *mut f32,
                                rows,
                                hc_c,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                }
                return Ok(produce_q8);
            }
            check(unsafe {
                ffi::barbatos_qwen4_hc_silu_div_f32(
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    rows,
                    lr,
                    hc_c,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    scratch.hc_z.as_ptr() as *const f32,
                    scratch.q8_act.as_mut_ptr(),
                    rows,
                    lr,
                    st,
                )
            })?;
            let used_fused_up_mix =
                if cfg!(not(target_os = "macos")) && rows >= 32 && hc_c == 4 && (lr & 127) == 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_up_q8_mix_preq_f32(
                            up_q8.as_ptr(),
                            scratch.q8_act.as_ptr(),
                            scratch.h_norm.as_ptr() as *const f32,
                            scratch.branch_in.as_mut_ptr() as *mut f32,
                            rows,
                            h_dim,
                            lr,
                            st,
                        )
                    })?;
                    true
                } else {
                    false
                };
            if !used_fused_up_mix {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        up_q8.as_ptr(),
                        scratch.q8_act.as_ptr(),
                        scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows,
                        hc_dim,
                        lr,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_mix_f32(
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_up.as_ptr() as *const f32,
                        scratch.branch_in.as_mut_ptr() as *mut f32,
                        rows,
                        h_dim,
                        hc_c,
                        st,
                    )
                })?;
            }
            if compute_inject {
                if let Some(ref inj_w) = hc.inject {
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            inj_w.as_ptr() as *const u16,
                            scratch.h_norm.as_ptr() as *const f32,
                            scratch.hc_inj.as_mut_ptr() as *mut f32,
                            rows,
                            hc_c,
                            hc_dim,
                            st,
                        )
                    })?;
                }
            }
            return Ok(false);
        }
        let down_bf = hc.down.as_ref().expect("BF16 hc.down");
        let up_bf = hc.up.as_ref().expect("BF16 hc.up");
        check(unsafe {
            ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                scratch.h_cur.as_ptr() as *const f32,
                hc.norm.as_ptr() as *const f32,
                scratch.h_norm.as_mut_ptr() as *mut f32,
                rows,
                h_dim,
                hc_c,
                g.rms_eps,
                st,
            )
        })?;
        if rows == 1 && hc_c == 4 && (hc_dim & 7) == 0 && (lr & 7) == 0 {
            check(unsafe {
                ffi::barbatos_qwen4_hc_down_silu_inject_1row_f32(
                    down_bf.as_ptr() as *const u16,
                    inj_ptr,
                    scratch.h_norm.as_ptr() as *const f32,
                    scratch.hc_z.as_mut_ptr() as *mut f32,
                    scratch.hc_inj.as_mut_ptr() as *mut f32,
                    lr,
                    hc_dim,
                    hc_c,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_qwen4_hc_up_mix_1row_f32(
                    up_bf.as_ptr() as *const u16,
                    scratch.hc_z.as_ptr() as *const f32,
                    scratch.h_norm.as_ptr() as *const f32,
                    scratch.branch_in.as_mut_ptr() as *mut f32,
                    h_dim,
                    lr,
                    st,
                )
            })?;
            return Ok(false);
        }
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                down_bf.as_ptr() as *const u16,
                scratch.h_norm.as_ptr() as *const f32,
                scratch.hc_z.as_mut_ptr() as *mut f32,
                rows,
                lr,
                hc_dim,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_silu_div_f32(
                scratch.hc_z.as_mut_ptr() as *mut f32,
                rows,
                lr,
                hc_c,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_bf16_gemm_f32(
                up_bf.as_ptr() as *const u16,
                scratch.hc_z.as_ptr() as *const f32,
                scratch.hc_up.as_mut_ptr() as *mut f32,
                rows,
                hc_dim,
                lr,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_qwen4_hc_mix_f32(
                scratch.h_norm.as_ptr() as *const f32,
                scratch.hc_up.as_ptr() as *const f32,
                scratch.branch_in.as_mut_ptr() as *mut f32,
                rows,
                h_dim,
                hc_c,
                st,
            )
        })?;
        if compute_inject {
            if let Some(ref inj_w) = hc.inject {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        inj_w.as_ptr() as *const u16,
                        scratch.h_norm.as_ptr() as *const f32,
                        scratch.hc_inj.as_mut_ptr() as *mut f32,
                        rows,
                        hc_c,
                        hc_dim,
                        st,
                    )
                })?;
            }
        }
        Ok(false)
    }

    pub(super) fn run_embed_and_ple(
        &mut self,
        target: &mut Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        ple_layer_idx: Option<usize>,
        ctx: &ForwardCtx,
        vision: Option<&Qwen4VisionEmbeddings>,
    ) -> Result<PlePrefetchState> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let ple_preloaded = ctx.ple_preloaded;
        let st = self.stream.raw();
        // 0a. Vision splice validation (Phase 4): runs before any
        // embedding work so a count/width mismatch aborts the forward
        // cleanly, with no partial splice. Skipped on the preloaded
        // (CUDA-graph capture) path, which stages embeddings ahead of
        // time and never re-embeds; vision embeddings there are an
        // error, since they could not be spliced.
        let image_token_id = self.weights.geometry.image_token_id.map(|id| id as u32);
        let splice_rows = if ple_preloaded {
            if vision.is_some() {
                bail!(
                    "vision splice: embeddings supplied on the preloaded/graph-capture \
                     path, which cannot splice"
                );
            }
            0
        } else {
            let n = validate_vision_splice(tokens, image_token_id, h_dim as usize, vision)?;
            if n > 0 {
                // Flat positions for image rows: `vision_row_position`
                // in vision_splice is the canonical statement of the
                // scheme; assert the assigned positions land inside
                // this chunk's position range.
                let id = image_token_id.expect("validated: image_token_id present");
                for p in image_row_positions(tokens, id, ctx.pos_start) {
                    debug_assert!(p >= ctx.pos_start && p < ctx.pos_start + rows_i);
                }
            }
            n
        };
        // 0. Offloaded PLE gather (skipped during CUDA Graph capture when host already staged `scratch.ple_emb`!)
        let mut ple_inline: Option<Vec<f32>> = None;
        let ple_handle = if ple_preloaded {
            None
        } else if let Some(ple_w) =
            ple_layer_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref())
        {
            let row_ids = match target {
                Qwen4SlotTarget::Single(slot) => {
                    compute_ple_row_ids(tokens, &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w)
                }
                Qwen4SlotTarget::SingleTree { .. } => {
                    bail!("SingleTree requires ple_preloaded=true (GPU PLE tree row_ids)");
                }
                Qwen4SlotTarget::Batch(slots) => {
                    let mut all = Vec::with_capacity(rows * 16);
                    for (bi, s) in slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &[tokens[bi]],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                    let k = *k_steps;
                    let mut all = Vec::with_capacity(rows * 16);
                    for (bi, s) in slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &tokens[bi * k..(bi + 1) * k],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::PackedSpec { .. } => {
                    bail!("PackedSpec requires ple_preloaded=true");
                }
                Qwen4SlotTarget::Mixed {
                    prefill,
                    prefill_rows,
                    decode_slots,
                } => {
                    let p = *prefill_rows;
                    let mut all = Vec::with_capacity(rows * 16);
                    let p_ids = compute_ple_row_ids(
                        &tokens[..p],
                        &mut prefill.ple_prev_tokens,
                        prefill.eos_token_id,
                        ple_w,
                    );
                    all.extend_from_slice(&p_ids);
                    for (bi, s) in decode_slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &[tokens[p + bi]],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
                Qwen4SlotTarget::MixedSpec {
                    prefill,
                    prefill_rows,
                    decode_slots,
                    k_steps,
                } => {
                    let p = *prefill_rows;
                    let k = *k_steps;
                    let mut all = Vec::with_capacity(rows * 16);
                    let p_ids = compute_ple_row_ids(
                        &tokens[..p],
                        &mut prefill.ple_prev_tokens,
                        prefill.eos_token_id,
                        ple_w,
                    );
                    all.extend_from_slice(&p_ids);
                    for (bi, s) in decode_slots.iter_mut().enumerate() {
                        let r_ids = compute_ple_row_ids(
                            &tokens[p + bi * k..p + (bi + 1) * k],
                            &mut s.ple_prev_tokens,
                            s.eos_token_id,
                            ple_w,
                        );
                        all.extend_from_slice(&r_ids);
                    }
                    all
                }
            };
            if self.weights.ple_table_gpu.is_some() {
                self.stage_ple_row_ids(&row_ids)?;
                None
            } else if rows <= QWEN4_BATCH_SPEC_MAX_ROWS {
                let mut buf = vec![0.0f32; row_ids.len() * 128];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, &mut buf)?;
                ple_inline = Some(buf);
                None
            } else {
                let pack = Arc::clone(&self.weights.pack);
                Some(std::thread::spawn(move || -> Result<Vec<f32>> {
                    let mut buf = vec![0.0f32; row_ids.len() * 128];
                    pack.read_ple_rows_q4_0(&row_ids, &mut buf)?;
                    Ok(buf)
                }))
            }
        } else {
            None
        };

        // 1. Upload token IDs -> embed (GPU BF16 or host-mmap Q8_0/BF16) -> 4-stream HC expand
        if let Some(ref te_dev) = self.weights.token_embd {
            if !ple_preloaded {
                let tok_bytes_len = rows * 4;
                if tok_bytes_len <= self.scratch.tok_ids_pinned.bytes() {
                    let tok_p = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.scratch.tok_ids_pinned.as_mut_ptr() as *mut i32,
                            rows,
                        )
                    };
                    for (dst, &src) in tok_p.iter_mut().zip(tokens.iter()) {
                        *dst = src as i32;
                    }
                    self.scratch.tok_ids.copy_from_host_async(
                        &self.scratch.tok_ids_pinned.as_slice()[..tok_bytes_len],
                        &self.stream,
                    )?;
                } else {
                    let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
                    let tok_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, tok_bytes_len)
                    };
                    self.scratch
                        .tok_ids
                        .copy_from_host_async(tok_bytes, &self.stream)?;
                }
            }
            check(unsafe {
                ffi::barbatos_embed_bf16_f32(
                    te_dev.as_ptr() as *const u16,
                    self.scratch.tok_ids.as_ptr() as *const i32,
                    self.scratch.x_emb.as_mut_ptr() as *mut f32,
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
            if splice_rows > 0 {
                splice_vision_rows_device(
                    tokens,
                    image_token_id,
                    &mut self.scratch.x_emb,
                    h_dim as usize,
                    vision,
                    &self.stream,
                )?;
            }
        } else if !ple_preloaded {
            let mut host_x = vec![0.0f32; rows * (h_dim as usize)];
            self.weights
                .pack
                .read_token_embd_rows_f32(tokens, &mut host_x)?;
            if splice_rows > 0 {
                splice_vision_rows_host(
                    tokens,
                    image_token_id,
                    &mut host_x,
                    h_dim as usize,
                    vision,
                )?;
            }
            let x_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(host_x.as_ptr() as *const u8, host_x.len() * 4)
            };
            self.scratch
                .x_emb
                .copy_from_host_async(x_bytes, &self.stream)?;
        }
        check(unsafe {
            ffi::barbatos_qwen4_hc_expand_f32(
                self.scratch.x_emb.as_ptr() as *const f32,
                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                hc_c,
                st,
            )
        })?;
        Ok(PlePrefetchState {
            inline: ple_inline,
            handle: ple_handle,
        })
    }

    /// Stage PLE row IDs onto device (`scratch.ple_row_ids`) via pinned async H2D when small
    /// (`<= 24 * 16` rows = 3 KiB) or direct async H2D for large prefill chunks (`<= 256 KiB`).
    pub(in super::super) fn stage_ple_row_ids(&mut self, row_ids: &[u64]) -> Result<()> {
        let n_bytes = row_ids
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("PLE row_ids byte length overflow"))?;
        if n_bytes == 0 {
            return Ok(());
        }
        if n_bytes > self.scratch.ple_row_ids.bytes() {
            bail!(
                "PLE row_ids overflow: need {n_bytes} B > scratch {} B",
                self.scratch.ple_row_ids.bytes()
            );
        }
        let src_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(row_ids.as_ptr() as *const u8, n_bytes) };
        if n_bytes <= self.scratch.ple_ids_pinned.bytes() {
            self.scratch.ple_ids_pinned.as_mut_slice()[..n_bytes].copy_from_slice(src_bytes);
            let pinned_slice = &self.scratch.ple_ids_pinned.as_slice()[..n_bytes];
            self.scratch
                .ple_row_ids
                .copy_from_host_async(pinned_slice, &self.stream)?;
        } else {
            self.scratch
                .ple_row_ids
                .copy_from_host_async(src_bytes, &self.stream)?;
        }
        Ok(())
    }

    pub(super) fn run_ple_layer_inject(
        &mut self,
        l: usize,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        ple_prefetch: &mut PlePrefetchState,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let ple_preloaded = ctx.ple_preloaded;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        // Optional PLE injection at Layer 1 (before attn_hyper_connection, exact HF order!)
        if let Some(ref ple_w) = lw.ple {
            let run_ple = if let Some(ref ple_gpu) = self.weights.ple_table_gpu {
                check(unsafe {
                    match ple_gpu.format {
                        crate::qwen4_weights::PleGpuFormat::Nvfp4 => {
                            ffi::barbatos_qwen4_ple_gather_nvfp4_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                st,
                            )
                        }
                        crate::qwen4_weights::PleGpuFormat::Q8_0 => {
                            ffi::barbatos_qwen4_ple_gather_q8_0_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                st,
                            )
                        }
                        crate::qwen4_weights::PleGpuFormat::Q4_0
                        | crate::qwen4_weights::PleGpuFormat::Bf16 => {
                            ffi::barbatos_qwen4_ple_gather_f32(
                                ple_gpu.buf.as_ptr() as *const u8,
                                self.scratch.ple_row_ids.as_ptr() as *const u64,
                                self.scratch.ple_emb.as_mut_ptr() as *mut f32,
                                (rows * 16) as i32,
                                ple_gpu.total_rows,
                                ple_gpu.format as i32,
                                st,
                            )
                        }
                    }
                })?;
                true
            } else if ple_preloaded {
                true
            } else {
                let host_ple_opt = if let Some(buf) = ple_prefetch.inline.take() {
                    Some(buf)
                } else if let Some(handle) = ple_prefetch.handle.take() {
                    Some(
                        handle
                            .join()
                            .map_err(|_| anyhow::anyhow!("PLE prefetch thread panicked"))??,
                    )
                } else {
                    None
                };
                if let Some(host_ple) = host_ple_opt {
                    let ple_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            host_ple.as_ptr() as *const u8,
                            host_ple.len() * 4,
                        )
                    };
                    self.scratch
                        .ple_emb
                        .copy_from_host_async(ple_bytes, &self.stream)?;
                    true
                } else {
                    false
                }
            };
            if run_ple {
                // key = key_proj(ple_emb), value = value_proj(ple_emb)
                let ple_key_route = super::super::verify_dispatch::bf16_gemm32_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.decode64 || verify_fast::bf16_gemm32_enabled(),
                    ctx.fast.decode64,
                    rows,
                    hc_dim as usize,
                    h_dim as usize,
                );
                super::super::verify_dispatch::launch_bf16_gemm(
                    ple_key_route,
                    ple_w.key_proj.as_ptr() as *const u16,
                    self.scratch.ple_emb.as_ptr() as *const f32,
                    self.scratch.ple_key.as_mut_ptr() as *mut f32,
                    rows_i,
                    hc_dim,
                    h_dim,
                    st,
                )?;
                let ple_val_route = super::super::verify_dispatch::bf16_gemm32_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.decode64 || verify_fast::bf16_gemm32_enabled(),
                    ctx.fast.decode64,
                    rows,
                    h_dim as usize,
                    h_dim as usize,
                );
                super::super::verify_dispatch::launch_bf16_gemm(
                    ple_val_route,
                    ple_w.value_proj.as_ptr() as *const u16,
                    self.scratch.ple_emb.as_ptr() as *const f32,
                    self.scratch.ple_val.as_mut_ptr() as *mut f32,
                    rows_i,
                    h_dim,
                    h_dim,
                    st,
                )?;
                // norm_key(key) -> hc_up, norm_query(H) -> h_norm
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.ple_key.as_ptr() as *const f32,
                        ple_w.norm_key.as_ptr() as *const f32,
                        self.scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.h_cur.as_ptr() as *const f32,
                        ple_w.norm_query.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_ple_gate_f32(
                        self.scratch.hc_up.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.ple_val.as_ptr() as *const f32,
                        self.scratch.ple_gated.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        st,
                    )
                })?;
                // Pitfall #3: conv1d consumes grouped_norm(gated, ple_norm_conv), NOT raw gated!
                check(unsafe {
                    ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                        self.scratch.ple_gated.as_ptr() as *const f32,
                        ple_w.norm_conv.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                match target {
                    Qwen4SlotTarget::Single(slot) => {
                        if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                            let ple_snaps_ptr = self
                                .spec_snap
                                .as_mut()
                                .ok_or_else(|| {
                                    anyhow::anyhow!("Qwen4 PLE snap: spec_snap scratch is missing")
                                })?
                                .ple_conv_snaps
                                .as_mut_ptr()
                                as *mut f32;
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_snap_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    ple_snaps_ptr,
                                    rows_i,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                    }
                    Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                        #[cfg(target_os = "linux")]
                        {
                            let ts = self.tree_spec.as_mut().ok_or_else(|| {
                                anyhow::anyhow!("Qwen4 PLE tree: tree_spec scratch is missing")
                            })?;
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_tree_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    slot.ple_conv_hist.as_ptr() as *const f32,
                                    ts.ple_conv_snaps.as_mut_ptr() as *mut f32,
                                    ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta,
                                    *tree_nodes as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = (slot, tree_nodes);
                            bail!("SingleTree is Linux CUDA only");
                        }
                    }
                    Qwen4SlotTarget::Batch(slots) => {
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                slots.len() as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                        let k = *k_steps;
                        let bsnap = self
                            .batch_spec
                            .as_mut()
                            .expect("batch_spec allocated for BatchSpec");
                        let ple_snaps_base = bsnap.ple_conv_snaps.as_mut_ptr() as *mut f32;
                        let ple_max_snaps = bsnap.ple_max_snaps as i32;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                ple_snaps_base,
                                slots.len() as i32,
                                k as i32,
                                ple_max_snaps,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::PackedSpec {
                        slots,
                        total_rows,
                        total_snaps,
                    } => {
                        #[cfg(target_os = "linux")]
                        {
                            let ple_snaps_base = if *total_snaps == 0 {
                                std::ptr::null_mut()
                            } else {
                                self.batch_spec
                                    .as_mut()
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("batch_spec not allocated for PackedSpec")
                                    })?
                                    .ple_conv_snaps
                                    .as_mut_ptr() as *mut f32
                            };
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                    ple_snaps_base,
                                    self.scratch.packed_lanes_dev.as_ptr()
                                        as *const ffi::BarbatosPackedLaneDesc,
                                    slots.len() as i32,
                                    *total_rows as i32,
                                    packed_verify::layout::MAX_DRAFTS as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            let _ = (slots, total_rows, total_snaps);
                            bail!("PackedSpec is Linux CUDA only");
                        }
                    }
                    Qwen4SlotTarget::Mixed {
                        prefill,
                        prefill_rows,
                        decode_slots,
                    } => {
                        let p = *prefill_rows;
                        let off = p * (hc_dim as usize);
                        #[cfg(target_os = "linux")]
                        if ctx.use_dpos {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    self.scratch.prefill_ple_ptr.as_ptr() as *const u64,
                                    p as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.ple_gated.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    ple_w.conv1d.as_ptr() as *const u16,
                                    prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                    p as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                        }
                        #[cfg(not(target_os = "linux"))]
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                p as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_f32(
                                (self.scratch.h_cur.as_mut_ptr() as *mut f32).add(off),
                                (self.scratch.ple_gated.as_ptr() as *const f32).add(off),
                                (self.scratch.h_norm.as_ptr() as *const f32).add(off),
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                decode_slots.len() as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                    Qwen4SlotTarget::MixedSpec {
                        prefill,
                        prefill_rows,
                        decode_slots,
                        k_steps,
                    } => {
                        let p = *prefill_rows;
                        let k = *k_steps;
                        let off = p * (hc_dim as usize);
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.ple_gated.as_ptr() as *const f32,
                                self.scratch.h_norm.as_ptr() as *const f32,
                                ple_w.conv1d.as_ptr() as *const u16,
                                prefill.ple_conv_hist.as_mut_ptr() as *mut f32,
                                p as i32,
                                hc_dim,
                                st,
                            )
                        })?;
                        let bsnap = self.batch_spec.as_mut().ok_or_else(|| {
                            anyhow::anyhow!("batch_spec not allocated for MixedSpec")
                        })?;
                        let ple_snaps_base = bsnap.ple_conv_snaps.as_mut_ptr() as *mut f32;
                        let ple_max_snaps = bsnap.ple_max_snaps as i32;
                        check(unsafe {
                            ffi::barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
                                (self.scratch.h_cur.as_mut_ptr() as *mut f32).add(off),
                                (self.scratch.ple_gated.as_ptr() as *const f32).add(off),
                                (self.scratch.h_norm.as_ptr() as *const f32).add(off),
                                ple_w.conv1d.as_ptr() as *const u16,
                                self.scratch.batch_ple_ptrs.as_ptr() as *const u64,
                                ple_snaps_base,
                                decode_slots.len() as i32,
                                k as i32,
                                ple_max_snaps,
                                hc_dim,
                                st,
                            )
                        })?;
                    }
                }
            }
            prof.lap(ProfBucket::Ple, &self.stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_attn_hc_pre(
        &mut self,
        l: usize,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        next_hc_normed: &mut bool,
        next_hc_inj_ready: &mut bool,
        next_attn_tap_slot: Option<usize>,
        prof: &mut ForwardProf,
    ) -> Result<bool> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let st = self.stream.raw();
        let mut attn_q8_ready = rows >= 1
            && (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.hc || ctx.fast.decode64)
            && hc_c == 4
            && (h_dim & 31) == 0
            && g.hc_lowrank == 256
            && self.weights.layers[l].hc_attn.down_q8_soa.is_some()
            && self.weights.layers[l].hc_attn.up_q8_soa.is_some();
        if attn_q8_ready {
            *next_hc_inj_ready = false;
            let hc = &self.weights.layers[l].hc_attn;
            let lr = g.hc_lowrank as i32;
            let inj_ptr = hc
                .inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null());
            let mixed_dst = if next_attn_tap_slot.is_some() {
                self.scratch.branch_in.as_mut_ptr() as *mut f32
            } else {
                std::ptr::null_mut()
            };
            if rows == 1 {
                if *next_hc_normed {
                    *next_hc_normed = false;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            self.scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                        inj_ptr,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        mixed_dst,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                if *next_hc_normed {
                    *next_hc_normed = false;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            self.scratch.h_cur.as_ptr() as *const f32,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            rows_i,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                super::super::verify_dispatch::project_multi_hc(
                    ctx.fast,
                    &mut self.scratch,
                    &self.stream,
                    hc,
                    ctx.rows,
                    ctx.rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    true,
                    next_attn_tap_slot.is_some(),
                )?;
            }
        } else {
            let pre_normed = *next_hc_normed;
            let pre_inj = *next_hc_inj_ready;
            *next_hc_normed = false;
            *next_hc_inj_ready = false;
            attn_q8_ready = Self::run_hc_pre_ex(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_attn,
                rows_i,
                true,
                pre_normed,
                pre_inj,
                next_attn_tap_slot.is_some(),
                true,
            )?;
        }
        if let Some(ti) = next_attn_tap_slot {
            if let Some(ref mut df2) = self.dflash2 {
                let tap_row_off = ctx.mixed_prefill_rows;
                let tap_rows = rows - tap_row_off;
                let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                let src = unsafe {
                    (self.scratch.branch_in.as_ptr() as *const f32).add(tap_row_off * QDF2_WIDTH)
                        as *const std::ffi::c_void
                };
                let bytes = tap_rows * QDF2_WIDTH * 4;
                check(unsafe { ffi::barbatos_cuda_memcpy_d2d_async(dst, src, bytes, st) })?;
            }
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(attn_q8_ready)
    }

    pub(super) fn run_hc_post(
        &mut self,
        l: usize,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        prof: &mut ForwardProf,
    ) -> Result<bool> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let st = self.stream.raw();
        // ---- Fused post-attn HC inject-add + pre-FFN HC group RMSNorm/Q8_1 (rows = 1..=16)! ----
        let hc_ffn = &self.weights.layers[l].hc_ffn;
        let mut ffn_q8_ready = false;
        let hc_fast_pair = if rows >= 1
            && (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.hc || ctx.fast.decode64)
            && hc_c == 4
            && (hc_dim & 31) == 0
            && g.hc_lowrank == 256
        {
            hc_ffn.down_q8_soa.as_ref().zip(hc_ffn.up_q8_soa.as_ref())
        } else {
            None
        };
        if let Some((down_q8_soa, up_q8_soa)) = hc_fast_pair {
            let lr = g.hc_lowrank as i32;
            let inj_ptr = hc_ffn
                .inject
                .as_ref()
                .map(|b| b.as_ptr() as *const u16)
                .unwrap_or(std::ptr::null());
            if rows == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_1row_f32(
                        down_q8_soa.as_ptr(),
                        inj_ptr,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_1row_f32(
                        up_q8_soa.as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.branch_in.as_mut_ptr() as *mut f32,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                super::super::verify_dispatch::project_multi_hc(
                    ctx.fast,
                    &mut self.scratch,
                    &self.stream,
                    hc_ffn,
                    ctx.rows,
                    ctx.rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    true,
                    true,
                )?;
                ffn_q8_ready = true;
            }
        } else if hc_c == 4
            && (h_dim & 31) == 0
            && hc_ffn.down_q8_soa.is_some()
            && hc_ffn.up_q8_soa.is_some()
        {
            // Prefill (rows > QDF2_BLOCK): fuse inject_add + group_rmsnorm + Q8_1 quant (+ inject dot!) in ONE launch!
            let use_fused_inj = cfg!(not(target_os = "macos"))
                && rows >= 32
                && h_dim == 2048
                && (g.hc_lowrank & 63) == 0
                && hc_ffn.inject.is_some();
            if use_fused_inj {
                let inj_ptr = hc_ffn.inject.as_ref().unwrap().as_ptr() as *const u16;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_inj_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        inj_ptr,
                        self.scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        hc_ffn.norm.as_ptr() as *const f32,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
            }
            ffn_q8_ready = Self::run_hc_pre_ex(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_ffn,
                rows_i,
                true,
                true,
                use_fused_inj,
                true,
                true,
            )?;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_hc_inject_add_f32(
                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_ptr() as *const f32,
                    self.scratch.hc_inj.as_ptr() as *const f32,
                    rows_i,
                    h_dim,
                    hc_c,
                    st,
                )
            })?;
            Self::run_hc_pre(
                g,
                &mut self.scratch,
                &self.stream,
                &self.weights.layers[l].hc_ffn,
                rows_i,
                true,
                false,
            )?;
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(ffn_q8_ready)
    }
}
