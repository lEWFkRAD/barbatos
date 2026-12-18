//! Gated DeltaNet (GDN) linear-attention layer execution.

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi};

use crate::qwen4_dflash2::{QDF2_BLOCK, QDF2_MAX_DRAFTS};
use crate::qwen4_weights::Qwen4MixerWeights;

use super::super::slot::Qwen4SlotTarget;
use super::super::{verify_fast, Qwen4Executor, QWEN4_TREE_SPEC_MAX_BRANCHES};
use super::prof::{ForwardProf, ProfBucket};
use super::{nvfp4_dense_dispatch_q8_1, qwen4_gdn_fuse_conv_enabled, ForwardCtx, LayerMixerStep};

impl Qwen4Executor {
    pub(super) fn run_gdn_layer(
        &mut self,
        step: LayerMixerStep,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let l = step.layer;
        let lin_idx = step.mixer_idx;
        let attn_q8_ready = step.attn_q8_ready;
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let n_lin_visits = ctx.n_lin_visits;
        let capture_spec_snaps = ctx.capture_spec_snaps;
        let st = self.stream.raw();
        let gdn_fp16 = super::super::qwen4_gdn_state_fp16();
        let lw = &self.weights.layers[l];
        let Qwen4MixerWeights::Gdn(ref gdn) = lw.mixer else {
            unreachable!("run_gdn_layer called on non-GDN layer {l}");
        };
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let v_dim = g.ssm_val_heads * g.ssm_head_dim;
        if !attn_q8_ready {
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
        let gemm_tiles = (conv_dim as i32 + 15) / 16
            + (v_dim as i32 + 15) / 16
            + ((g.ssm_val_heads as i32) + 15) / 16 * 2;
        let route = super::super::verify_dispatch::gemm_q6_route(
            cfg!(target_os = "linux"),
            ctx.fast.gemm,
            ctx.fast.decode64,
            rows,
            h_dim as usize,
            gemm_tiles,
        );
        super::super::verify_dispatch::launch_gemm_q6(
            route,
            gdn.attn_qkv.as_ptr(),
            self.scratch.qkv_buf.as_mut_ptr() as *mut f32,
            conv_dim as i32,
            gdn.attn_gate.as_ptr(),
            self.scratch.z_gate.as_mut_ptr() as *mut f32,
            v_dim as i32,
            gdn.ssm_alpha.as_ptr(),
            self.scratch.gdn_alpha.as_mut_ptr() as *mut f32,
            g.ssm_val_heads as i32,
            gdn.ssm_beta.as_ptr(),
            self.scratch.gdn_beta.as_mut_ptr() as *mut f32,
            g.ssm_val_heads as i32,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            self.scratch.q8_act.as_ptr(),
            rows_i,
            h_dim,
            st,
        )?;
        prof.lap(ProfBucket::GdnProj, &self.stream)?;
        let mut gdn_q8_fused = false;
        match target {
            Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                #[cfg(target_os = "linux")]
                {
                    let ts = self.tree_spec.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 GDN tree: tree_spec scratch is missing")
                    })?;
                    let conv_snap_ptr = unsafe {
                        (ts.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * ts.max_tree_nodes * ts.conv_step_elems)
                    };
                    let gdn_log_ptr = unsafe {
                        (ts.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * ts.max_tree_nodes * ts.log_row_elems)
                    };
                    let meta_ptr = ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta;
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_tree_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_ptr() as *const f32,
                            meta_ptr,
                            conv_snap_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            *tree_nodes as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_tree_log_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                meta_ptr,
                                gdn_log_ptr,
                                std::ptr::null_mut(),
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                *tree_nodes as i32,
                                QWEN4_TREE_SPEC_MAX_BRANCHES as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_tree_log_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                meta_ptr,
                                gdn_log_ptr,
                                std::ptr::null_mut(),
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                *tree_nodes as i32,
                                QWEN4_TREE_SPEC_MAX_BRANCHES as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slot, tree_nodes);
                    bail!("SingleTree is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::Single(slot) => {
                if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                    let snap = self.spec_snap.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 GDN snap: spec_snap scratch is missing")
                    })?;
                    let conv_snap_ptr = unsafe {
                        (snap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * QDF2_MAX_DRAFTS * snap.conv_step_elems)
                    };
                    let gdn_log_ptr = unsafe {
                        (snap.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * QDF2_BLOCK * snap.log_row_elems)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            conv_snap_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && rows <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_log_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_log_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_ptr(lin_idx) as *const f32,
                                    gdn_log_ptr,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                } else if rows == 1
                    && g.ssm_head_dim == 128
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads.is_multiple_of(g.ssm_key_heads)
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && rows <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else if g.ssm_head_dim == 128 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_prefill_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    slot.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::Batch(slots) => {
                let b_len = slots.len();
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                if g.ssm_head_dim == 128
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads.is_multiple_of(g.ssm_key_heads)
                    && b_len * g.ssm_key_heads <= 2048
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                rows_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_norm_gate_q8_batch_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                rows_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            rows_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_norm_gate_q8_batch_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let b_len = slots.len();
                let k = *k_steps;
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .expect("batch_spec allocated for BatchSpec");
                let conv_snap_visit = unsafe {
                    (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * (k - 1) * bsnap.conv_step_elems)
                };
                let gdn_log_visit = unsafe {
                    (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * k * bsnap.log_row_elems)
                };
                if g.ssm_head_dim == 128
                    && k <= 8
                    && g.ssm_key_heads > 0
                    && g.ssm_val_heads.is_multiple_of(g.ssm_key_heads)
                    && b_len * g.ssm_key_heads <= 2048
                    && qwen4_gdn_fuse_conv_enabled()
                {
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                conv_snap_visit,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                gdn_log_visit,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                b_len as i32,
                                k as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_conv_recurrence_batch_log_norm_gate_q8_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                conv_ptrs,
                                conv_snap_visit,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                ssm_ptrs,
                                gdn_log_visit,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.rms_eps,
                                b_len as i32,
                                k as i32,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                    gdn_q8_fused = true;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            conv_snap_visit,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            b_len as i32,
                            k as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    if g.ssm_head_dim == 128 && k <= 8 {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_norm_gate_q8_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    gdn.ssm_norm.as_ptr() as *const f32,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    g.rms_eps,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                        gdn_q8_fused = true;
                    } else {
                        check(unsafe {
                            if gdn_fp16 {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            } else {
                                ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                                    self.scratch.qkv_silu.as_ptr() as *const f32,
                                    self.scratch.gdn_alpha.as_ptr() as *const f32,
                                    self.scratch.gdn_beta.as_ptr() as *const f32,
                                    gdn.ssm_a.as_ptr() as *const f32,
                                    gdn.ssm_dt_bias.as_ptr() as *const f32,
                                    ssm_ptrs,
                                    gdn_log_visit,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    b_len as i32,
                                    k as i32,
                                    g.ssm_key_heads as i32,
                                    g.ssm_val_heads as i32,
                                    g.ssm_head_dim as i32,
                                    st,
                                )
                            }
                        })?;
                    }
                }
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                total_snaps,
            } => {
                #[cfg(target_os = "linux")]
                {
                    if gdn_fp16 {
                        anyhow::bail!(
                            "PackedSpec GDN recurrence is incompatible with BARBATOS_QWEN4_GDN_STATE_FP16=1"
                        );
                    }
                    let b_len = slots.len();
                    let conv_ptrs = unsafe {
                        (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                    };
                    let ssm_ptrs = unsafe {
                        (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                            .add((n_lin_visits + lin_idx) * b_len)
                    };
                    let bsnap = self.batch_spec.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("batch_spec not allocated for PackedSpec")
                    })?;
                    let conv_snap_visit = if *total_snaps == 0 {
                        std::ptr::null_mut()
                    } else {
                        unsafe {
                            (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                                .add(lin_idx * (*total_snaps) * bsnap.conv_step_elems)
                        }
                    };
                    let gdn_log_visit = unsafe {
                        (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                            .add(lin_idx * (*total_rows) * bsnap.log_row_elems)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_packed_snap_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            conv_ptrs,
                            conv_snap_visit,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            self.scratch.packed_lanes_dev.as_ptr()
                                as *const ffi::BarbatosPackedLaneDesc,
                            b_len as i32,
                            *total_rows as i32,
                            *total_snaps as i32,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_recurrence_packed_log_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.packed_lanes_dev.as_ptr()
                                as *const ffi::BarbatosPackedLaneDesc,
                            b_len as i32,
                            *total_rows as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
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
                let p_i = p as i32;
                let b_len = decode_slots.len();
                let b_i = b_len as i32;
                // 1) Prefill slice [0..p] on `prefill` slot
                #[cfg(target_os = "linux")]
                if ctx.use_dpos {
                    let pf_conv_ptr = unsafe {
                        (self.scratch.prefill_gdn_ptrs.as_ptr() as *const u64).add(lin_idx)
                    };
                    let pf_ssm_ptr = unsafe {
                        (self.scratch.prefill_gdn_ptrs.as_ptr() as *const u64)
                            .add(n_lin_visits + lin_idx)
                    };
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_indirect_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            pf_conv_ptr,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_indirect_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                pf_ssm_ptr,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_indirect_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                pf_ssm_ptr,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    check(unsafe {
                        ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            gdn.ssm_conv1d.as_ptr() as *const f32,
                            prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                            self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                            p_i,
                            conv_dim as i32,
                            st,
                        )
                    })?;
                    check(unsafe {
                        if gdn_fp16 {
                            ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        } else {
                            ffi::barbatos_qwen4_gdn_recurrence_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                p_i,
                                g.ssm_key_heads as i32,
                                g.ssm_val_heads as i32,
                                g.ssm_head_dim as i32,
                                st,
                            )
                        }
                    })?;
                }
                // 2) Decode slice [p..p+b_len] on `decode_slots`
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_batch_f32(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * conv_dim),
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        conv_ptrs,
                        (self.scratch.qkv_silu.as_mut_ptr() as *mut f32).add(p * conv_dim),
                        b_i,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_fp16state_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let b_len = decode_slots.len();
                let k = *k_steps;
                // 1) Prefill slice [0..p] on `prefill` slot
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_f32(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        prefill.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                        p_i,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_fp16state_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            p_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_f32(
                            self.scratch.qkv_silu.as_ptr() as *const f32,
                            self.scratch.gdn_alpha.as_ptr() as *const f32,
                            self.scratch.gdn_beta.as_ptr() as *const f32,
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            prefill.gdn_ssm_visit_mut_ptr(lin_idx) as *mut f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            p_i,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
                // 2) Batched speculative verify slice [p..p + b_len * k] on `decode_slots`
                let conv_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64).add(lin_idx * b_len)
                };
                let ssm_ptrs = unsafe {
                    (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                        .add((n_lin_visits + lin_idx) * b_len)
                };
                let bsnap = self
                    .batch_spec
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("batch_spec not allocated for MixedSpec"))?;
                let conv_snap_visit = unsafe {
                    (bsnap.gdn_conv_snaps_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * (k - 1) * bsnap.conv_step_elems)
                };
                let gdn_log_visit = unsafe {
                    (bsnap.gdn_log_all.as_mut_ptr() as *mut f32)
                        .add(lin_idx * b_len * k * bsnap.log_row_elems)
                };
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv1d_silu_batch_snap_f32(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * conv_dim),
                        gdn.ssm_conv1d.as_ptr() as *const f32,
                        conv_ptrs,
                        conv_snap_visit,
                        (self.scratch.qkv_silu.as_mut_ptr() as *mut f32).add(p * conv_dim),
                        b_len as i32,
                        k as i32,
                        conv_dim as i32,
                        st,
                    )
                })?;
                check(unsafe {
                    if gdn_fp16 {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_fp16state_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_len as i32,
                            k as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    } else {
                        ffi::barbatos_qwen4_gdn_recurrence_batch_log_f32(
                            (self.scratch.qkv_silu.as_ptr() as *const f32).add(p * conv_dim),
                            (self.scratch.gdn_alpha.as_ptr() as *const f32)
                                .add(p * g.ssm_val_heads),
                            (self.scratch.gdn_beta.as_ptr() as *const f32).add(p * g.ssm_val_heads),
                            gdn.ssm_a.as_ptr() as *const f32,
                            gdn.ssm_dt_bias.as_ptr() as *const f32,
                            ssm_ptrs,
                            gdn_log_visit,
                            (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * v_dim),
                            b_len as i32,
                            k as i32,
                            g.ssm_key_heads as i32,
                            g.ssm_val_heads as i32,
                            g.ssm_head_dim as i32,
                            st,
                        )
                    }
                })?;
            }
        }
        if gdn_q8_fused {
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
        } else if g.ssm_head_dim == 128 {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                    self.scratch.gdn_out.as_ptr() as *const f32,
                    self.scratch.z_gate.as_ptr() as *const f32,
                    gdn.ssm_norm.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    (rows * g.ssm_val_heads) as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
        } else {
            check(unsafe {
                ffi::barbatos_qwen4_gdn_norm_gate_f32(
                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                    self.scratch.z_gate.as_ptr() as *const f32,
                    gdn.ssm_norm.as_ptr() as *const f32,
                    rows_i,
                    g.ssm_val_heads as i32,
                    g.ssm_head_dim as i32,
                    g.rms_eps,
                    st,
                )
            })?;
            prof.lap(ProfBucket::GdnRec, &self.stream)?;
            check(unsafe {
                ffi::barbatos_quantize_q8_1_f32(
                    self.scratch.gdn_out.as_ptr() as *const f32,
                    self.scratch.q8_act.as_mut_ptr(),
                    rows_i,
                    v_dim as i32,
                    st,
                )
            })?;
        }
        if let Some(ref ssm_out_nvfp4) = gdn.ssm_out_nvfp4 {
            nvfp4_dense_dispatch_q8_1(
                ssm_out_nvfp4,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                self.scratch.moe_scratch_aux.as_mut_ptr(),
                self.scratch.moe_scratch_aux.bytes(),
                st,
            )?;
        } else {
            let ssm_out_q8 = gdn
                .ssm_out
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 GDN ssm_out weight missing"))?;
            let outproj_route = super::super::verify_dispatch::q8_outproj32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                v_dim,
            );
            super::super::verify_dispatch::launch_q8_outproj32(
                outproj_route,
                ssm_out_q8.as_ptr(),
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                v_dim as i32,
                st,
            )?;
        }
        prof.lap(ProfBucket::GdnProj, &self.stream)?;
        Ok(())
    }
}
