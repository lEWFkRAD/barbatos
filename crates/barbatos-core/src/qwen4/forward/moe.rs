//! Mixture-of-Experts (256-expert top-8 + shared expert + HC residual inject) layer execution.

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi};

use super::super::{Qwen4Executor, QWEN4_MAX_BATCH_DECODE};
use super::hc_ple::should_fuse_last_layer_output_hc;
use super::prof::{ForwardProf, ProfBucket};
use super::{fused_moe_router_enabled, nvfp4_dense_dispatch, ForwardCtx, MoeLayerStep};

impl Qwen4Executor {
    pub(super) fn run_moe_layer(
        &mut self,
        step: MoeLayerStep<'_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        next_hc_normed: &mut bool,
        next_hc_inj_ready: &mut bool,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let l = step.layer;
        let vi = step.visit_idx;
        let visits = step.visits;
        let ffn_q8_ready = step.ffn_q8_ready;
        let has_post_layer_tap = step.has_post_layer_tap;
        let overlay = step.overlay;
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let hc_c = ctx.hc_c;
        let eff_passes = ctx.eff_passes;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let compute_last_logits = ctx.compute_last_logits;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        let layer_expert_ptrs = overlay
            .or(self.active_overlay.as_deref())
            .and_then(|ov| ov.layer_ptr_buf(lw.layer))
            .unwrap_or(&lw.expert_ptrs);
        #[cfg(target_os = "linux")]
        let ran_fused_router = if fused_moe_router_enabled()
            && lw.experts_quant_type == 40
            && (1..=64).contains(&rows)
            && h_dim == 2048
            && g.n_ff_exp == 512
            && g.n_expert == 256
            && g.n_expert_used == 8
        {
            check(unsafe {
                ffi::barbatos_moe_router_top8_forward_overlay_f32(
                    lw.ffn_gate_inp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.router_logits.as_mut_ptr() as *mut f32,
                    self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                    self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                    layer_expert_ptrs.as_ptr() as *const u64,
                    self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    rows_i,
                    h_dim,
                    g.n_ff_exp as i32,
                    g.n_expert as i32,
                    g.n_expert_used as i32,
                    lw.experts_quant_type,
                    0.0, // NO softcaps in Qwen4!
                    0.0,
                    st,
                )
            })?;
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let ran_fused_router = false;

        if !ran_fused_router {
            // Router consumes FP32 activations directly (Pitfall #6!)
            let router_route = super::super::verify_dispatch::bf16_gemm32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || super::super::verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                g.n_expert,
                h_dim as usize,
            );
            super::super::verify_dispatch::launch_bf16_gemm(
                router_route,
                lw.ffn_gate_inp.as_ptr() as *const u16,
                self.scratch.branch_in.as_ptr() as *const f32,
                self.scratch.router_logits.as_mut_ptr() as *mut f32,
                rows_i,
                g.n_expert as i32,
                h_dim,
                st,
            )?;
            if rows == 1 && lw.experts_quant_type == 40 {
                check(unsafe {
                    ffi::barbatos_moe_route_softmax_zero_1row(
                        self.scratch.router_logits.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                        self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        h_dim,
                        g.n_expert as i32,
                        g.n_expert_used as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_moe_forward_nvfp4_1row_prezeroed(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_ptr() as *const i32,
                        self.scratch.exp_weights.as_ptr() as *const f32,
                        layer_expert_ptrs.as_ptr() as *const u64,
                        self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        h_dim,
                        g.n_ff_exp as i32,
                        g.n_expert_used as i32,
                        0.0,
                        0.0,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_moe_route_softmax(
                        self.scratch.router_logits.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_mut_ptr() as *mut i32,
                        self.scratch.exp_weights.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_expert as i32,
                        g.n_expert_used as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_moe_forward_overlay(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.exp_ids.as_ptr() as *const i32,
                        self.scratch.exp_weights.as_ptr() as *const f32,
                        layer_expert_ptrs.as_ptr() as *const u64,
                        self.scratch.moe_scratch_gu.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        self.scratch.moe_scratch_aux.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        g.n_ff_exp as i32,
                        g.n_expert_used as i32,
                        lw.experts_quant_type,
                        0.0, // NO softcaps in Qwen4!
                        0.0,
                        st,
                    )
                })?;
            }
        }
        prof.lap(ProfBucket::MoeR, &self.stream)?;
        // Shared expert: fused 3-4 launch NVFP4 dense path when enabled, else fused Q8_0 paths.
        if let (Some(gate_w), Some(up_w), Some(down_w)) = (
            lw.ffn_gate_shexp_nvfp4.as_ref(),
            lw.ffn_up_shexp_nvfp4.as_ref(),
            lw.ffn_down_shexp_nvfp4.as_ref(),
        ) {
            let n_ff = g.n_ff_shared as i32;
            #[cfg(target_os = "linux")]
            let used_fused_nvfp4_shexp = {
                let need =
                    unsafe { ffi::barbatos_qwen4_nvfp4_shexp_scratch_bytes(rows_i, h_dim, n_ff) };
                if need <= self.scratch.moe_scratch_aux.bytes() {
                    check(unsafe {
                        ffi::barbatos_qwen4_nvfp4_shexp_fused_f32(
                            gate_w.buf.as_ptr(),
                            gate_w.global_scale,
                            up_w.buf.as_ptr(),
                            up_w.global_scale,
                            down_w.buf.as_ptr(),
                            down_w.global_scale,
                            lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                            self.scratch.branch_in.as_ptr() as *const f32,
                            self.scratch.branch_out.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            n_ff,
                            h_dim,
                            self.scratch.moe_scratch_aux.as_mut_ptr(),
                            st,
                        )
                    })?;
                    true
                } else {
                    false
                }
            };
            #[cfg(not(target_os = "linux"))]
            let used_fused_nvfp4_shexp = false;

            if !used_fused_nvfp4_shexp {
                // Fallback when scratch is too small for fused shexp
                nvfp4_dense_dispatch(
                    gate_w,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                let up_buf = self.scratch.qkv_silu.as_mut_ptr() as *mut f32;
                nvfp4_dense_dispatch(
                    up_w,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    up_buf,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                let n = rows_i * n_ff;
                #[cfg(target_os = "linux")]
                check(unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        self.scratch.shexp_h.as_ptr() as *const f32,
                        up_buf as *const f32,
                        self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                        n,
                        st,
                    )
                })?;
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = n;
                    anyhow::bail!("NVFP4 SwiGLU requires Linux CUDA");
                }
                nvfp4_dense_dispatch(
                    down_w,
                    self.scratch.shexp_h.as_ptr() as *const f32,
                    self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                    rows_i,
                    self.scratch.moe_scratch_aux.as_mut_ptr(),
                    self.scratch.moe_scratch_aux.bytes(),
                    st,
                )?;
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                        rows_i,
                        1,
                        h_dim,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_shared_expert_gate_add_f32(
                        self.scratch.branch_out.as_mut_ptr() as *mut f32,
                        self.scratch.shexp_out.as_ptr() as *const f32,
                        self.scratch.shexp_scalar.as_ptr() as *const f32,
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
        } else if rows == 1 && h_dim <= 2048 && g.n_ff_shared <= 1024 {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            check(unsafe {
                ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                    gate_q8.as_ptr(),
                    up_q8.as_ptr(),
                    down_q8.as_ptr(),
                    lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                    self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    h_dim,
                    g.n_ff_shared as i32,
                    h_dim,
                    st,
                )
            })?;
        } else if (rows <= QWEN4_MAX_BATCH_DECODE || ctx.fast.shared || ctx.fast.decode64)
            && (h_dim & 127) == 0
            && (g.n_ff_shared & 31) == 0
            && g.n_ff_shared >= 64
        {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            if !ffn_q8_ready {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
            let route = super::super::verify_dispatch::shexp_route(
                cfg!(target_os = "linux"),
                ctx.fast.shared,
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                g.n_ff_shared,
            );
            super::super::verify_dispatch::launch_shexp_multi(
                route,
                gate_q8.as_ptr(),
                up_q8.as_ptr(),
                down_q8.as_ptr(),
                lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_in.as_ptr() as *const f32,
                self.scratch.shexp_h.as_mut_ptr(),
                self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                g.n_ff_shared as i32,
                h_dim,
                st,
            )?;
        } else {
            let gate_q8 = lw
                .ffn_gate_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp gate weight missing"))?;
            let up_q8 = lw
                .ffn_up_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp up weight missing"))?;
            let down_q8 = lw
                .ffn_down_shexp
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 shexp down weight missing"))?;
            if !ffn_q8_ready {
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        st,
                    )
                })?;
            }
            let swiglu_tile32_ctas = (g.n_ff_shared / 32) * rows.div_ceil(32);
            if cfg!(not(target_os = "macos"))
                && rows >= 64
                && swiglu_tile32_ctas >= 188
                && (g.n_ff_shared & 31) == 0
                && (h_dim & 127) == 0
            {
                // Disjoint scratch.shexp_h (rows*n_ff*4 B >= rows*(n_ff/32)*48 B) holds Q8_1 directly,
                // eliminating FP32 shexp_h HBM round-trip + 40x quantize_q8_1 launches per prefill!
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_q8_f32(
                        gate_q8.as_ptr(),
                        up_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.shexp_h.as_mut_ptr(),
                        rows_i,
                        g.n_ff_shared as i32,
                        h_dim,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        down_q8.as_ptr(),
                        self.scratch.shexp_h.as_ptr(),
                        self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        g.n_ff_shared as i32,
                        st,
                    )
                })?;
            } else {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        gate_q8.as_ptr(),
                        up_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.shexp_h.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_ff_shared as i32,
                        h_dim,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.shexp_h.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        g.n_ff_shared as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        down_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        g.n_ff_shared as i32,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    lw.ffn_gate_inp_shexp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.shexp_scalar.as_mut_ptr() as *mut f32,
                    rows_i,
                    1,
                    h_dim,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_shared_expert_gate_add_f32(
                    self.scratch.branch_out.as_mut_ptr() as *mut f32,
                    self.scratch.shexp_out.as_ptr() as *const f32,
                    self.scratch.shexp_scalar.as_ptr() as *const f32,
                    rows_i,
                    h_dim,
                    st,
                )
            })?;
        }
        prof.lap(ProfBucket::MoeS, &self.stream)?;
        let has_post_exit =
            (eff_passes > 1 && l + 1 == self.loop_cfg.loop_end) || has_post_layer_tap;
        let (next_norm_ptr, next_inj_ptr): (Option<*const f32>, Option<*const u16>) =
            if rows >= 1 && hc_c == 4 && (h_dim & 31) == 0 && g.hc_lowrank == 256 && !has_post_exit
            {
                if vi + 1 < visits.len() {
                    let nv = &visits[vi + 1];
                    let nl = nv.layer;
                    let has_ple = self.weights.layers[nl].ple.is_some();
                    if !has_ple
                        && self.weights.layers[nl].hc_attn.down_q8_soa.is_some()
                        && self.weights.layers[nl].hc_attn.up_q8_soa.is_some()
                    {
                        let next_inj = if cfg!(not(target_os = "macos"))
                            && rows >= 32
                            && rows > QWEN4_MAX_BATCH_DECODE
                            && !ctx.fast.hc
                            && !ctx.fast.decode64
                            && h_dim == 2048
                        {
                            self.weights.layers[nl]
                                .hc_attn
                                .inject
                                .as_ref()
                                .map(|b| b.as_ptr() as *const u16)
                        } else {
                            None
                        };
                        (
                            Some(self.weights.layers[nl].hc_attn.norm.as_ptr() as *const f32),
                            next_inj,
                        )
                    } else {
                        (None, None)
                    }
                } else if should_fuse_last_layer_output_hc(
                    capture_spec_snaps,
                    ctx.mixed_prefill_rows,
                    compute_last_logits,
                    ctx.is_batch,
                    rows,
                    self.weights.output_q8_soa.is_some() || self.weights.output_nvfp4.is_some(),
                    self.weights.output_hc.down_q8_soa.is_some()
                        && self.weights.output_hc.up_q8_soa.is_some(),
                ) {
                    (
                        Some(self.weights.output_hc.norm.as_ptr() as *const f32),
                        None,
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
        if let Some(nn_ptr) = next_norm_ptr {
            if rows == 1 {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_1row_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        nn_ptr,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                *next_hc_inj_ready = false;
            } else if let Some(ni_ptr) = next_inj_ptr {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_inj_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        nn_ptr,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        ni_ptr,
                        self.scratch.hc_up.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                *next_hc_inj_ready = true;
            } else {
                check(unsafe {
                    ffi::barbatos_qwen4_hc_inject_rmsnorm_q8_multi_f32(
                        self.scratch.h_cur.as_mut_ptr() as *mut f32,
                        self.scratch.branch_out.as_ptr() as *const f32,
                        self.scratch.hc_inj.as_ptr() as *const f32,
                        nn_ptr,
                        self.scratch.h_norm.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        hc_c,
                        g.rms_eps,
                        st,
                    )
                })?;
                *next_hc_inj_ready = false;
            }
            *next_hc_normed = true;
        } else {
            *next_hc_inj_ready = false;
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
        }
        prof.lap(ProfBucket::Hc, &self.stream)?;
        Ok(())
    }
}
