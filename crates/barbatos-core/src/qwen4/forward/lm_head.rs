//! LM head projection, logit penalty/sampling dispatch, and verify-block top-1/top-k staging.

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi};

use super::super::{Qwen4Executor, QWEN4_MAX_BATCH_DECODE};
use super::prof::{ForwardProf, ProfBucket};
use super::{
    fused_pen_argmax_enabled, nvfp4_dense_dispatch, nvfp4_dense_dispatch_q8_1, ForwardCtx,
};

impl Qwen4Executor {
    /// Apply in-place logit penalties + top-k/top-p/min-p sampling on `scratch.batch_logits` -> `scratch.sample_out_ids`.
    pub(in super::super) fn apply_penalties_and_sample_batch_logits(
        &mut self,
        rows: i32,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        let logits = self.scratch.batch_logits.as_mut_ptr() as *mut f32;
        let out_ids = self.scratch.sample_out_ids.as_mut_ptr() as *mut i32;
        self.apply_penalties_and_sample_topkp(logits, out_ids, rows, vocab, st)
    }

    /// Apply in-place logit penalties + top-k/top-p/min-p sampling on `scratch.logits` -> `scratch.sample_out_ids`.
    pub(in super::super) fn apply_penalties_and_sample_single_logits(
        &mut self,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        let logits = self.scratch.logits.as_mut_ptr() as *mut f32;
        let out_ids = self.scratch.sample_out_ids.as_mut_ptr() as *mut i32;
        self.apply_penalties_and_sample_topkp(logits, out_ids, 1, vocab, st)
    }

    /// Apply in-place logit penalties + top-k/top-p/min-p sampling, using the fused
    /// `barbatos_apply_penalties_and_argmax_part_f32` kernel by default (`BARBATOS_QWEN4_FUSED_PEN_ARGMAX=1`).
    pub(in super::super) fn apply_penalties_and_sample_topkp(
        &self,
        logits: *mut f32,
        out_ids: *mut i32,
        rows: i32,
        vocab: i32,
        st: *mut std::ffi::c_void,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        if fused_pen_argmax_enabled() {
            check(unsafe {
                ffi::barbatos_apply_penalties_and_argmax_part_f32(
                    logits,
                    out_ids,
                    rows,
                    vocab,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
            return Ok(());
        }
        check(unsafe {
            ffi::barbatos_apply_penalties_f32(
                logits,
                rows,
                vocab,
                self.scratch.pen_descs_dev.as_ptr(),
                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                st,
            )
        })?;
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                logits as *const f32,
                out_ids,
                rows,
                vocab,
                self.scratch.sample_params_dev.as_ptr(),
                st,
            )
        })?;
        Ok(())
    }

    pub(super) fn run_lm_head_and_verify(
        &mut self,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        next_hc_normed: bool,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let hc_dim = ctx.hc_dim;
        let is_batch = ctx.is_batch;
        let is_batch_spec = ctx.is_batch_spec;
        let mixed_p = ctx.mixed_prefill_rows;
        let compute_last_logits = ctx.compute_last_logits;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let topk_in_stream = ctx.topk_in_stream;
        let st = self.stream.raw();
        if (is_batch || mixed_p > 0) && compute_last_logits {
            // Batched multi-slot continuous-batching OR mixed piggyback head:
            // for Mixed, slice ONLY the `B` decode rows `[mixed_p..rows]` so we never waste
            // `lm_head` FLOPs on intermediate prefill rows!
            let dec_rows = rows - mixed_p;
            let dec_rows_i = dec_rows as i32;
            let dec_h_cur_ptr = unsafe {
                (self.scratch.h_cur.as_ptr() as *const f32).add(mixed_p * (hc_dim as usize))
            };
            let has_fast_out =
                self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some();
            let need_fp32_out = self.weights.output_nvfp4.is_some();
            let out_q8_multi = dec_rows >= 1
                && (dec_rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.decode64)
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && has_fast_out
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                if !next_hc_normed || mixed_p > 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            dec_h_cur_ptr,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            hc_c,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                if ctx.fast.decode64 {
                    super::super::verify_dispatch::project_multi_hc(
                        ctx.fast,
                        &mut self.scratch,
                        &self.stream,
                        hc,
                        dec_rows,
                        dec_rows_i,
                        h_dim,
                        hc_c,
                        hc_dim,
                        false,
                        need_fp32_out,
                    )?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                            hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                            std::ptr::null(),
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.h_norm.as_ptr() as *const f32,
                            self.scratch.hc_z.as_mut_ptr() as *mut f32,
                            self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                            dec_rows_i,
                            lr,
                            hc_dim,
                            hc_c,
                            st,
                        )
                    })?;
                    let mixed_dst = if need_fp32_out {
                        self.scratch.branch_in.as_mut_ptr() as *mut f32
                    } else {
                        std::ptr::null_mut()
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                            hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                            self.scratch.hc_z.as_ptr() as *const f32,
                            self.scratch.h_norm.as_ptr() as *const f32,
                            mixed_dst,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            lr,
                            st,
                        )
                    })?;
                }
            } else {
                if mixed_p > 0 {
                    let dec_bytes = dec_rows * (hc_dim as usize) * 4;
                    if mixed_p >= dec_rows {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.qkv_buf.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                self.scratch.qkv_buf.as_ptr(),
                                dec_bytes,
                                st,
                            )
                        })?;
                    }
                }
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    dec_rows_i,
                    false,
                    next_hc_normed && mixed_p == 0,
                )?;
            }
            prof.lap(ProfBucket::Hc, &self.stream)?;
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_multi && dec_rows <= 3 {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            st,
                        )
                    })?;
                }
                let lm_route = super::super::verify_dispatch::lm_head_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.gemm,
                    ctx.fast.decode64,
                    dec_rows,
                    h_dim as usize,
                    g.n_vocab,
                );
                super::super::verify_dispatch::launch_verify_lm_head(
                    lm_route,
                    out_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                    dec_rows_i,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        dec_rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
        } else if capture_spec_snaps
            && ((ctx.is_tree_spec && self.tree_spec.is_some())
                || (is_batch_spec && self.batch_spec.is_some())
                || (!is_batch_spec && self.spec_snap.is_some()))
        {
            // Batched verification head (single-lane K<=8, multi-lane B*K<=48, OR MixedSpec
            // slicing ONLY the `B*K` decode verify rows `[mixed_p..rows]`): fused multi-row
            // output_hc -> Q8_1, ONE batched lm_head GEMM, + GPU penalties & top-k/top-p sampling!
            let dec_rows = rows - mixed_p;
            let dec_rows_i = dec_rows as i32;
            let dec_h_cur_ptr = unsafe {
                (self.scratch.h_cur.as_ptr() as *const f32).add(mixed_p * (hc_dim as usize))
            };
            let has_fast_out =
                self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some();
            let need_fp32_out = self.weights.output_nvfp4.is_some();
            let out_q8_multi = dec_rows >= 2
                && (dec_rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.head || ctx.fast.decode64)
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && has_fast_out
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                if !next_hc_normed || mixed_p > 0 {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_multi_f32(
                            dec_h_cur_ptr,
                            hc.norm.as_ptr() as *const f32,
                            self.scratch.h_norm.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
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
                    dec_rows,
                    dec_rows_i,
                    ctx.h_dim,
                    ctx.hc_c,
                    ctx.hc_dim,
                    false,
                    need_fp32_out,
                )?;
            } else {
                if mixed_p > 0 {
                    let dec_bytes = dec_rows * (hc_dim as usize) * 4;
                    if mixed_p >= dec_rows {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.qkv_buf.as_mut_ptr(),
                                dec_h_cur_ptr as *const std::ffi::c_void,
                                dec_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_cur.as_mut_ptr(),
                                self.scratch.qkv_buf.as_ptr(),
                                dec_bytes,
                                st,
                            )
                        })?;
                    }
                }
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    dec_rows_i,
                    false,
                    next_hc_normed && mixed_p == 0,
                )?;
            }
            prof.lap(ProfBucket::Hc, &self.stream)?;
            let (vlogits_ptr, vargmax_ptr) = if ctx.is_tree_spec {
                let ts = self.tree_spec.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: tree_spec scratch is missing")
                })?;
                (
                    ts.verify_logits.as_mut_ptr() as *mut f32,
                    ts.verify_argmax.as_mut_ptr() as *mut i32,
                )
            } else if is_batch_spec {
                let bsnap = self.batch_spec.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: batch_spec scratch is missing")
                })?;
                (
                    bsnap.verify_logits.as_mut_ptr() as *mut f32,
                    bsnap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            } else {
                let snap = self.spec_snap.as_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen4 verify head: spec_snap scratch is missing")
                })?;
                (
                    snap.verify_logits.as_mut_ptr() as *mut f32,
                    snap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            };
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_multi && dec_rows <= 3 {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        vlogits_ptr,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        vlogits_ptr,
                        dec_rows_i,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            dec_rows_i,
                            h_dim,
                            st,
                        )
                    })?;
                }
                let route = super::super::verify_dispatch::lm_head_route(
                    cfg!(target_os = "linux"),
                    ctx.fast.gemm,
                    ctx.fast.decode64,
                    dec_rows,
                    h_dim as usize,
                    g.n_vocab,
                );
                super::super::verify_dispatch::launch_verify_lm_head(
                    route,
                    out_q8.as_ptr(),
                    self.scratch.q8_act.as_ptr(),
                    vlogits_ptr,
                    dec_rows_i,
                    g.n_vocab as i32,
                    h_dim,
                    st,
                )?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        vlogits_ptr,
                        dec_rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            // Skip redundant 4-launch `barbatos_sample_topkp_f32` when exact speculative rejection
            // sampling (`barbatos_spec_reject_verify_f32`) consumes verify logits directly!
            if ctx.skip_verify_sample_topkp {
                check(unsafe {
                    ffi::barbatos_apply_penalties_f32(
                        vlogits_ptr,
                        dec_rows_i,
                        g.n_vocab as i32,
                        self.scratch.pen_descs_dev.as_ptr(),
                        self.scratch.pen_ids_dev.as_ptr() as *const i32,
                        self.scratch.pen_counts_dev.as_ptr() as *const u16,
                        st,
                    )
                })?;
            } else {
                self.apply_penalties_and_sample_topkp(
                    vlogits_ptr,
                    vargmax_ptr,
                    dec_rows_i,
                    g.n_vocab as i32,
                    st,
                )?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
        } else if compute_last_logits {
            // Collapse 4 HC streams via `output_hc` for ONLY the final token row (`rows - 1`) -> direct Q8_1!
            let out_q8_ready = hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && (self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some())
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            let last_h_ptr = if out_q8_ready {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                let last_hc_cur = unsafe {
                    (self.scratch.h_cur.as_ptr() as *const f32).add((rows - 1) * (hc_dim as usize))
                };
                if !(rows == 1 && next_hc_normed) {
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_group_rmsnorm_q8_1row_f32(
                            last_hc_cur,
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
                        std::ptr::null(),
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
                let last_branch_dst = unsafe {
                    (self.scratch.branch_in.as_mut_ptr() as *mut f32).add((rows - 1) * g.n_embd)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        last_branch_dst,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        lr,
                        st,
                    )
                })?;
                last_branch_dst as *const f32
            } else {
                Self::run_hc_pre(
                    g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    rows_i,
                    false,
                    false,
                )?;
                unsafe {
                    (self.scratch.branch_in.as_ptr() as *const f32).add((rows - 1) * g.n_embd)
                }
            };
            prof.lap(ProfBucket::Hc, &self.stream)?;
            // Compute logits for the final token row only (`rows - 1`)
            if let Some(ref out_nv) = self.weights.output_nvfp4 {
                if out_q8_ready {
                    nvfp4_dense_dispatch_q8_1(
                        out_nv,
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                } else {
                    nvfp4_dense_dispatch(
                        out_nv,
                        last_h_ptr,
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        self.scratch.moe_scratch_aux.bytes(),
                        st,
                    )?;
                }
            } else if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_ready {
                    check(unsafe {
                        ffi::barbatos_quantize_q8_1_f32(
                            last_h_ptr,
                            self.scratch.q8_act.as_mut_ptr(),
                            1,
                            h_dim,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        out_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        last_h_ptr,
                        self.scratch.logits.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            prof.lap(ProfBucket::Lm, &self.stream)?;
            if let Some(k) = topk_in_stream {
                check(unsafe {
                    ffi::barbatos_topk_logits_f32(
                        self.scratch.logits.as_ptr() as *const f32,
                        self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                        self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                        self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                        self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                        1,
                        g.n_vocab as i32,
                        k as i32,
                        st,
                    )
                })?;
            }
        }
        Ok(())
    }
}
