//! Qwen Sparse Attention (QSA) full-attention layer execution and NVFP4 KV shadow buffers.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, DeviceBuf};

use crate::qwen4_dflash2::QDF2_BLOCK;
use crate::qwen4_weights::Qwen4MixerWeights;

use super::super::slot::{KvQuant, QsaBatchSlotGpu, Qwen4SlotTarget};
use super::super::Qwen4Executor;
use super::prof::{ForwardProf, ProfBucket};
use super::{nvfp4_dense_dispatch_q8_1, ForwardCtx, LayerMixerStep};

/// FP8 shadow buffers for the NVFP4 prefill bridge, allocated on first
/// use and grown to the largest slot max_ctx seen. Returns (K, V) raw
/// pointers, each sized `[max_ctx, n_head_kv, head_dim]` FP8 bytes.
/// Free function over the executor's shadow fields so callers can use it
/// while `self.weights` is immutably borrowed.
fn kv4_shadow_ptrs(
    k: &mut Option<DeviceBuf>,
    v: &mut Option<DeviceBuf>,
    g: &barbatos_loader::Qwen4ModelGeometry,
    max_ctx: usize,
) -> Result<(*mut u8, *mut u8)> {
    let bytes = max_ctx * g.n_head_kv * g.head_dim;
    if k.as_ref().is_none_or(|b| b.bytes() < bytes) {
        *k = Some(DeviceBuf::alloc(bytes)?);
        *v = Some(DeviceBuf::alloc(bytes)?);
    }
    Ok((
        k.as_mut().unwrap().as_mut_ptr() as *mut u8,
        v.as_mut().unwrap().as_mut_ptr() as *mut u8,
    ))
}

impl Qwen4Executor {
    pub(super) fn run_qsa_layer(
        &mut self,
        step: LayerMixerStep,
        target: &mut Qwen4SlotTarget<'_, '_>,
        g: &barbatos_loader::Qwen4ModelGeometry,
        ctx: &ForwardCtx,
        prof: &mut ForwardProf,
    ) -> Result<()> {
        let l = step.layer;
        let full_idx = step.mixer_idx;
        let attn_q8_ready = step.attn_q8_ready;
        let rows = ctx.rows;
        let rows_i = ctx.rows_i;
        let h_dim = ctx.h_dim;
        let pos_start = ctx.pos_start;
        let use_dpos = ctx.use_dpos;
        let st = self.stream.raw();
        let lw = &self.weights.layers[l];
        let Qwen4MixerWeights::Qsa(ref qsa) = lw.mixer else {
            unreachable!("run_qsa_layer called on non-QSA layer {l}");
        };
        let f_idx = full_idx;
        let q_proj_dim = (g.n_head * 2 * g.head_dim) as i32; // 8192
        let kv_dim = (g.n_head_kv * g.head_dim) as i32; // 512
        let q_dim = (g.n_head * g.head_dim) as i32; // 4096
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
        let gemm_tiles = (q_proj_dim + 15) / 16
            + (kv_dim + 15) / 16
            + (kv_dim + 15) / 16
            + ((g.indexer_n_heads * g.indexer_head_dim) as i32 + 15) / 16
            + (g.indexer_head_dim as i32 + 15) / 16;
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
            qsa.attn_q.as_ptr(),
            self.scratch.qkv_buf.as_mut_ptr() as *mut f32,
            q_proj_dim,
            qsa.attn_k.as_ptr(),
            self.scratch.qsa_k.as_mut_ptr() as *mut f32,
            kv_dim,
            qsa.attn_v.as_ptr(),
            self.scratch.qsa_v.as_mut_ptr() as *mut f32,
            kv_dim,
            qsa.idx_q_proj.as_ptr(),
            self.scratch.idx_q_in.as_mut_ptr() as *mut f32,
            (g.indexer_n_heads * g.indexer_head_dim) as i32,
            qsa.idx_k_proj.as_ptr(),
            self.scratch.idx_k_in.as_mut_ptr() as *mut f32,
            g.indexer_head_dim as i32,
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            self.scratch.q8_act.as_ptr(),
            rows_i,
            h_dim,
            st,
        )?;
        prof.lap(ProfBucket::QsaProj, &self.stream)?;
        match target {
            Qwen4SlotTarget::Batch(slots) => {
                let b_len = slots.len();
                let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                    bail!("mixed kv_quant formats in one batch target");
                }
                let prep_batch_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_f32
                };
                let attn_batch_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * b_len)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    prep_batch_fn(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        self.scratch.qsa_k.as_ptr() as *const f32,
                        self.scratch.qsa_v.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_len as i32,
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
                    attn_batch_fn(
                        self.scratch.gdn_out.as_ptr() as *const f32,
                        self.scratch.z_gate.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_ptr() as *const f32,
                        qsa_slots_visit,
                        self.scratch.q8_act.as_mut_ptr(),
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_len as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                    bail!("mixed kv_quant formats in one BatchSpec target");
                }
                let k = *k_steps;
                let total_rows = slots.len() * k;
                let prep_batch_multi_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_f32
                };
                let attn_batch_multi_fn = if kv4 {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * total_rows)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    prep_batch_multi_fn(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        self.scratch.qsa_k.as_ptr() as *const f32,
                        self.scratch.qsa_v.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        total_rows as i32,
                        k as i32,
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
                    attn_batch_multi_fn(
                        self.scratch.gdn_out.as_ptr() as *const f32,
                        self.scratch.z_gate.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_ptr() as *const f32,
                        qsa_slots_visit,
                        self.scratch.q8_act.as_mut_ptr(),
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        total_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::PackedSpec {
                slots,
                total_rows,
                ..
            } => {
                #[cfg(target_os = "linux")]
                {
                    let kv4 = slots[0].kv_quant == KvQuant::Nvfp4;
                    if slots.iter().any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4) {
                        bail!("mixed kv_quant formats in one PackedSpec target");
                    }
                    let tr = *total_rows;
                    let prep_batch_fn = if kv4 {
                        ffi::barbatos_qwen4_qsa_prep_all_packed_nvfp4_f32
                    } else {
                        ffi::barbatos_qwen4_qsa_prep_all_packed_f32
                    };
                    let attn_batch_fn = if kv4 {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                    } else {
                        ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                    };
                    let qsa_slots_visit = unsafe {
                        (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                            .add(f_idx * tr)
                            as *const std::ffi::c_void
                    };
                    check(unsafe {
                        prep_batch_fn(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            qsa_slots_visit,
                            self.scratch.d_pos_batch.as_ptr() as *const i32,
                            self.scratch.packed_row_start_len_dev.as_ptr() as *const i32,
                            tr as i32,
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
                        attn_batch_fn(
                            self.scratch.gdn_out.as_ptr() as *const f32,
                            self.scratch.z_gate.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_ptr() as *const f32,
                            qsa_slots_visit,
                            self.scratch.q8_act.as_mut_ptr(),
                            self.scratch.qsa_split_buf.as_mut_ptr(),
                            self.scratch.d_pos_batch.as_ptr() as *const i32,
                            tr as i32,
                            g.n_head as i32,
                            g.n_head_kv as i32,
                            g.indexer_budget as i32,
                            st,
                        )
                    })?;
                    prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slots, total_rows);
                    bail!("PackedSpec is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::SingleTree { slot, tree_nodes } => {
                #[cfg(target_os = "linux")]
                {
                    let ts = self.tree_spec.as_mut().ok_or_else(|| {
                        anyhow::anyhow!("Qwen4 QSA tree: tree_spec scratch is missing")
                    })?;
                    let kv4 = slot.kv_quant == KvQuant::Nvfp4;
                    let dpos_ptr = if use_dpos {
                        self.scratch.d_pos.as_ptr() as *const i32
                    } else {
                        std::ptr::null()
                    };
                    let meta_ptr = ts.tree_meta_dev.as_ptr() as *const ffi::BarbatosQwen4TreeMeta;
                    let idx_k_save_ptr = unsafe {
                        (ts.qsa_idx_k_save_all.as_mut_ptr() as *mut f32)
                            .add(f_idx * ts.max_tree_nodes * 128)
                    };
                    if kv4 {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_tree_nvfp4_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                idx_k_save_ptr,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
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
                            ffi::barbatos_qwen4_qsa_attn_gate_tree_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                slot.qsa_k_scl[f_idx].as_ptr() as *const u8,
                                slot.qsa_v_scl[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_tree_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                idx_k_save_ptr,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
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
                            ffi::barbatos_qwen4_qsa_attn_gate_tree_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                std::ptr::null_mut(),
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                meta_ptr,
                                *tree_nodes as i32,
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                    prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                }
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (slot, tree_nodes);
                    bail!("SingleTree is Linux CUDA only");
                }
            }
            Qwen4SlotTarget::Single(slot) => {
                let kv4 = slot.kv_quant == KvQuant::Nvfp4;
                let k_scl_ptr = slot
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_ptr = slot
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                if rows == 1 && g.head_dim == 256 && g.n_head == 16 && g.n_head_kv == 2 {
                    let dpos_ptr = if use_dpos {
                        self.scratch.d_pos.as_ptr() as *const i32
                    } else {
                        std::ptr::null()
                    };
                    #[cfg(target_os = "linux")]
                    {
                        if kv4 {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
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
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_ptr() as *const u8,
                                    slot.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_ptr,
                                    v_scl_ptr,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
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
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_ptr() as *const u8,
                                    slot.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.q8_act.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    1,
                                    pos_start,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    }
                    #[cfg(not(target_os = "linux"))]
                    if kv4 {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_all_1row_nvfp4_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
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
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_1row_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_ptr,
                                v_scl_ptr,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prep_all_1row_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                pos_start,
                                dpos_ptr,
                                slot.max_ctx as i32,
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
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                slot.qsa_k[f_idx].as_ptr() as *const u8,
                                slot.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.q8_act.as_mut_ptr(),
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                pos_start,
                                dpos_ptr,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    }
                } else {
                    if use_dpos {
                        let dpos_ptr = self.scratch.d_pos.as_ptr() as *const i32;
                        let direct_q8 = rows <= QDF2_BLOCK
                            && g.head_dim == 256
                            && g.n_head == 16
                            && g.n_head_kv == 2;
                        #[cfg(target_os = "linux")]
                        let ran_fused_dpos = if direct_q8 {
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_nvfp4_f32(
                                        self.scratch.qkv_buf.as_ptr() as *const f32,
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_q_norm.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        self.scratch.idx_q_in.as_ptr() as *const f32,
                                        self.scratch.idx_k_in.as_ptr() as *const f32,
                                        qsa.idx_q_norm.as_ptr() as *const f32,
                                        qsa.idx_k_norm.as_ptr() as *const f32,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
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
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prep_all_dpos_multi_f32(
                                        self.scratch.qkv_buf.as_ptr() as *const f32,
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_q_norm.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        self.scratch.idx_q_in.as_ptr() as *const f32,
                                        self.scratch.idx_k_in.as_ptr() as *const f32,
                                        qsa.idx_q_norm.as_ptr() as *const f32,
                                        qsa.idx_k_norm.as_ptr() as *const f32,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                        slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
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
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_prezeroed_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        0,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                            true
                        } else {
                            false
                        };
                        #[cfg(not(target_os = "linux"))]
                        let ran_fused_dpos = false;
                        if !ran_fused_dpos {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    dpos_ptr,
                                    g.n_head as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_nvfp4_f32(
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                        rows_i,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                                        self.scratch.qsa_k.as_ptr() as *const f32,
                                        self.scratch.qsa_v.as_ptr() as *const f32,
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        rows_i,
                                        dpos_ptr,
                                        slot.max_ctx as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                            }
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                                    self.scratch.idx_q_in.as_ptr() as *const f32,
                                    self.scratch.idx_k_in.as_ptr() as *const f32,
                                    qsa.idx_q_norm.as_ptr() as *const f32,
                                    qsa.idx_k_norm.as_ptr() as *const f32,
                                    self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                    slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    dpos_ptr,
                                    slot.max_ctx as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                            if direct_q8 && kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else if direct_q8 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else if kv4 {
                                let (sh_k, sh_v) = kv4_shadow_ptrs(
                                    &mut self.kv4_shadow_k,
                                    &mut self.kv4_shadow_v,
                                    g,
                                    slot.max_ctx,
                                )?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        sh_k,
                                        sh_v,
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        slot.max_ctx as i32,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_quantize_q8_1_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        rows_i,
                                        q_dim,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_dpos_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        dpos_ptr,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_quantize_q8_1_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.q8_act.as_mut_ptr(),
                                        rows_i,
                                        q_dim,
                                        st,
                                    )
                                })?;
                            }
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_q_prep_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                qsa.attn_q_norm.as_ptr() as *const f32,
                                self.scratch.gdn_out.as_mut_ptr() as *mut f32, // Q [R, 4096]
                                self.scratch.z_gate.as_mut_ptr() as *mut f32, // gate [R, 4096]
                                rows_i,
                                pos_start,
                                g.n_head as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        if kv4 {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    pos_start,
                                    slot.max_ctx as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_kv_commit_f32(
                                    self.scratch.qsa_k.as_ptr() as *const f32,
                                    self.scratch.qsa_v.as_ptr() as *const f32,
                                    qsa.attn_k_norm.as_ptr() as *const f32,
                                    slot.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                    slot.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                    rows_i,
                                    pos_start,
                                    slot.max_ctx as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.rope_dim as i32,
                                    g.rope_theta,
                                    g.rms_eps,
                                    st,
                                )
                            })?;
                        }
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                                self.scratch.idx_q_in.as_ptr() as *const f32,
                                self.scratch.idx_k_in.as_ptr() as *const f32,
                                qsa.idx_q_norm.as_ptr() as *const f32,
                                qsa.idx_k_norm.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                slot.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                rows_i,
                                pos_start,
                                slot.max_ctx as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        let use_native_2stage = cfg!(target_os = "linux")
                            && rows > 8
                            && rows <= 2048
                            && g.n_head == 16
                            && g.n_head_kv == 2;
                        #[cfg(target_os = "linux")]
                        if use_native_2stage {
                            if kv4 {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.bytes(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        self.scratch.qsa_split_buf.bytes(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                        }
                        if !use_native_2stage {
                            if kv4 {
                                let (sh_k, sh_v) = if rows <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                                    (std::ptr::null_mut(), std::ptr::null_mut())
                                } else {
                                    kv4_shadow_ptrs(
                                        &mut self.kv4_shadow_k,
                                        &mut self.kv4_shadow_v,
                                        g,
                                        slot.max_ctx,
                                    )?
                                };
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        k_scl_ptr,
                                        v_scl_ptr,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        sh_k,
                                        sh_v,
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            } else {
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                        self.scratch.gdn_out.as_ptr() as *const f32,
                                        self.scratch.z_gate.as_ptr() as *const f32,
                                        slot.qsa_k[f_idx].as_ptr() as *const u8,
                                        slot.qsa_v[f_idx].as_ptr() as *const u8,
                                        self.scratch.idx_q_out.as_ptr() as *const f32,
                                        slot.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        self.scratch.qkv_silu.as_mut_ptr() as *mut f32, // reuse first [R, 4096]
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        rows_i,
                                        pos_start,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                        }
                        prof.lap(ProfBucket::QsaAttn, &self.stream)?;
                        check(unsafe {
                            ffi::barbatos_quantize_q8_1_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                rows_i,
                                q_dim,
                                st,
                            )
                        })?;
                    }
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
                let kv4_p = prefill.kv_quant == KvQuant::Nvfp4;
                let k_scl_p = prefill
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_p = prefill
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                // 1) Prefill slice [0..p] -> writes `q8_act[0..p]`
                #[cfg(target_os = "linux")]
                let ran_prefill_dpos = if use_dpos {
                    let pf_qsa_slot_dev = unsafe {
                        (self.scratch.prefill_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                            .add(f_idx) as *const std::ffi::c_void
                    };
                    let dpos_ptr = self.scratch.d_pos.as_ptr() as *const i32;
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            p_i,
                            dpos_ptr,
                            g.n_head as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_nvfp4_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                p_i,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_slot_dpos_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                p_i,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    }
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_indexer_prep_slot_dpos_f32(
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            pf_qsa_slot_dev,
                            dpos_ptr,
                            p_i,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                ctx.mixed_qsa_regime as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_prefill_slot_dpos_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                pf_qsa_slot_dev,
                                dpos_ptr,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                ctx.mixed_qsa_regime as i32,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                    true
                } else {
                    false
                };
                #[cfg(not(target_os = "linux"))]
                let ran_prefill_dpos = false;
                if !ran_prefill_dpos {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_q_prep_f32(
                            self.scratch.qkv_buf.as_ptr() as *const f32,
                            qsa.attn_q_norm.as_ptr() as *const f32,
                            self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                            self.scratch.z_gate.as_mut_ptr() as *mut f32,
                            p_i,
                            pos_start,
                            g.n_head as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                                p_i,
                                pos_start,
                                prefill.max_ctx as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_kv_commit_f32(
                                self.scratch.qsa_k.as_ptr() as *const f32,
                                self.scratch.qsa_v.as_ptr() as *const f32,
                                qsa.attn_k_norm.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                p_i,
                                pos_start,
                                prefill.max_ctx as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.rope_dim as i32,
                                g.rope_theta,
                                g.rms_eps,
                                st,
                            )
                        })?;
                    }
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                            self.scratch.idx_q_in.as_ptr() as *const f32,
                            self.scratch.idx_k_in.as_ptr() as *const f32,
                            qsa.idx_q_norm.as_ptr() as *const f32,
                            qsa.idx_k_norm.as_ptr() as *const f32,
                            self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                            prefill.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                            prefill.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                    let use_native_2stage = cfg!(target_os = "linux")
                        && p > 8
                        && p <= 2048
                        && g.n_head == 16
                        && g.n_head_kv == 2;
                    #[cfg(target_os = "linux")]
                    if use_native_2stage {
                        if kv4_p {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_p,
                                    v_scl_p,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.bytes(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    self.scratch.qsa_split_buf.bytes(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                    }
                    if !use_native_2stage {
                        if kv4_p {
                            let (sh_k, sh_v) = if p <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            } else {
                                kv4_shadow_ptrs(
                                    &mut self.kv4_shadow_k,
                                    &mut self.kv4_shadow_v,
                                    g,
                                    prefill.max_ctx,
                                )?
                            };
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    k_scl_p,
                                    v_scl_p,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    sh_k,
                                    sh_v,
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                    self.scratch.gdn_out.as_ptr() as *const f32,
                                    self.scratch.z_gate.as_ptr() as *const f32,
                                    prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                    prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                    self.scratch.idx_q_out.as_ptr() as *const f32,
                                    prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                    self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                    self.scratch.qsa_split_buf.as_mut_ptr(),
                                    p_i,
                                    pos_start,
                                    g.n_head as i32,
                                    g.n_head_kv as i32,
                                    g.head_dim as i32,
                                    g.indexer_budget as i32,
                                    st,
                                )
                            })?;
                        }
                    }
                }
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.qkv_silu.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        p_i,
                        q_dim,
                        st,
                    )
                })?;

                // 2) Decode slice [p..p+b_len] -> writes directly into `q8_act[p..p+b_len]`
                let kv4_d = decode_slots[0].kv_quant == KvQuant::Nvfp4;
                if decode_slots
                    .iter()
                    .any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4_d)
                {
                    bail!("mixed kv_quant formats in mixed decode slots");
                }
                let prep_batch_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_f32
                };
                let attn_batch_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * b_len)
                        as *const std::ffi::c_void
                };
                let q_proj_u = q_proj_dim as usize;
                let kv_dim_u = kv_dim as usize;
                let q_dim_u = q_dim as usize;
                let iq_dim_u = g.indexer_n_heads * g.indexer_head_dim;
                let ik_dim_u = g.indexer_head_dim;
                // SmemQ8_1 / QsaSmemQ8_1 is 48 bytes per 32-element block.
                let q8_row_bytes = (q_dim_u / 32) * 48;
                check(unsafe {
                    prep_batch_fn(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * q_proj_u),
                        (self.scratch.qsa_k.as_ptr() as *const f32).add(p * kv_dim_u),
                        (self.scratch.qsa_v.as_ptr() as *const f32).add(p * kv_dim_u),
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        (self.scratch.idx_q_in.as_ptr() as *const f32).add(p * iq_dim_u),
                        (self.scratch.idx_k_in.as_ptr() as *const f32).add(p * ik_dim_u),
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_mut_ptr() as *mut f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_i,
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
                    attn_batch_fn(
                        (self.scratch.gdn_out.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_ptr() as *const f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        (self.scratch.q8_act.as_mut_ptr() as *mut u8).add(p * q8_row_bytes)
                            as *mut std::ffi::c_void,
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        b_i,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
            Qwen4SlotTarget::MixedSpec {
                prefill,
                prefill_rows,
                decode_slots,
                k_steps,
            } => {
                let p = *prefill_rows;
                let p_i = p as i32;
                let k = *k_steps;
                let b_len = decode_slots.len();
                let dec_rows = b_len * k;
                let kv4_p = prefill.kv_quant == KvQuant::Nvfp4;
                let k_scl_p = prefill
                    .qsa_k_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                let v_scl_p = prefill
                    .qsa_v_scl
                    .get(f_idx)
                    .map(|b| b.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                // 1) Prefill slice [0..p] -> writes `q8_act[0..p]`
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_q_prep_f32(
                        self.scratch.qkv_buf.as_ptr() as *const f32,
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                        self.scratch.z_gate.as_mut_ptr() as *mut f32,
                        p_i,
                        pos_start,
                        g.n_head as i32,
                        g.head_dim as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                if kv4_p {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_nvfp4_f32(
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_k_scl[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v_scl[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.n_head_kv as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                } else {
                    check(unsafe {
                        ffi::barbatos_qwen4_qsa_kv_commit_f32(
                            self.scratch.qsa_k.as_ptr() as *const f32,
                            self.scratch.qsa_v.as_ptr() as *const f32,
                            qsa.attn_k_norm.as_ptr() as *const f32,
                            prefill.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                            prefill.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                            p_i,
                            pos_start,
                            prefill.max_ctx as i32,
                            g.n_head_kv as i32,
                            g.head_dim as i32,
                            g.rope_dim as i32,
                            g.rope_theta,
                            g.rms_eps,
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_qwen4_qsa_indexer_prep_f32(
                        self.scratch.idx_q_in.as_ptr() as *const f32,
                        self.scratch.idx_k_in.as_ptr() as *const f32,
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        self.scratch.idx_q_out.as_mut_ptr() as *mut f32,
                        prefill.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                        prefill.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                        p_i,
                        pos_start,
                        prefill.max_ctx as i32,
                        g.rope_dim as i32,
                        g.rope_theta,
                        g.rms_eps,
                        st,
                    )
                })?;
                let use_native_2stage = cfg!(target_os = "linux")
                    && p > 8
                    && p <= 2048
                    && g.n_head == 16
                    && g.n_head_kv == 2;
                #[cfg(target_os = "linux")]
                if use_native_2stage {
                    if kv4_p {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prefill_2stage_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_p,
                                v_scl_p,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                self.scratch.qsa_split_buf.bytes(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_prefill_2stage_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                self.scratch.qsa_split_buf.bytes(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                }
                if !use_native_2stage {
                    if kv4_p {
                        let (sh_k, sh_v) = if p <= 8 && g.n_head == 16 && g.n_head_kv == 2 {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        } else {
                            kv4_shadow_ptrs(
                                &mut self.kv4_shadow_k,
                                &mut self.kv4_shadow_v,
                                g,
                                prefill.max_ctx,
                            )?
                        };
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_nvfp4_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                k_scl_p,
                                v_scl_p,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                sh_k,
                                sh_v,
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_qsa_attn_gate_splitk_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                prefill.qsa_k[f_idx].as_ptr() as *const u8,
                                prefill.qsa_v[f_idx].as_ptr() as *const u8,
                                self.scratch.idx_q_out.as_ptr() as *const f32,
                                prefill.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                self.scratch.qsa_split_buf.as_mut_ptr(),
                                p_i,
                                pos_start,
                                g.n_head as i32,
                                g.n_head_kv as i32,
                                g.head_dim as i32,
                                g.indexer_budget as i32,
                                st,
                            )
                        })?;
                    }
                }
                check(unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        self.scratch.qkv_silu.as_ptr() as *const f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        p_i,
                        q_dim,
                        st,
                    )
                })?;

                // 2) Batched speculative verify slice [p..p + dec_rows] -> writes `q8_act[p..p + dec_rows]`
                let kv4_d = decode_slots[0].kv_quant == KvQuant::Nvfp4;
                if decode_slots
                    .iter()
                    .any(|s| (s.kv_quant == KvQuant::Nvfp4) != kv4_d)
                {
                    bail!("mixed kv_quant formats in mixed-spec decode slots");
                }
                let prep_batch_multi_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_prep_all_batch_multi_f32
                };
                let attn_batch_multi_fn = if kv4_d {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_nvfp4_f32
                } else {
                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_multi_f32
                };
                let qsa_slots_visit = unsafe {
                    (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                        .add(f_idx * dec_rows)
                        as *const std::ffi::c_void
                };
                let q_proj_u = q_proj_dim as usize;
                let kv_dim_u = kv_dim as usize;
                let q_dim_u = q_dim as usize;
                let iq_dim_u = g.indexer_n_heads * g.indexer_head_dim;
                let ik_dim_u = g.indexer_head_dim;
                let q8_row_bytes = (q_dim_u / 32) * 48;
                check(unsafe {
                    prep_batch_multi_fn(
                        (self.scratch.qkv_buf.as_ptr() as *const f32).add(p * q_proj_u),
                        (self.scratch.qsa_k.as_ptr() as *const f32).add(p * kv_dim_u),
                        (self.scratch.qsa_v.as_ptr() as *const f32).add(p * kv_dim_u),
                        qsa.attn_q_norm.as_ptr() as *const f32,
                        qsa.attn_k_norm.as_ptr() as *const f32,
                        (self.scratch.idx_q_in.as_ptr() as *const f32).add(p * iq_dim_u),
                        (self.scratch.idx_k_in.as_ptr() as *const f32).add(p * ik_dim_u),
                        qsa.idx_q_norm.as_ptr() as *const f32,
                        qsa.idx_k_norm.as_ptr() as *const f32,
                        (self.scratch.gdn_out.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_mut_ptr() as *mut f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_mut_ptr() as *mut f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        dec_rows as i32,
                        k as i32,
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
                    attn_batch_multi_fn(
                        (self.scratch.gdn_out.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.z_gate.as_ptr() as *const f32).add(p * q_dim_u),
                        (self.scratch.idx_q_out.as_ptr() as *const f32).add(p * iq_dim_u),
                        qsa_slots_visit,
                        (self.scratch.q8_act.as_mut_ptr() as *mut u8).add(p * q8_row_bytes)
                            as *mut std::ffi::c_void,
                        self.scratch.qsa_split_buf.as_mut_ptr(),
                        self.scratch.d_pos_batch.as_ptr() as *const i32,
                        dec_rows as i32,
                        k as i32,
                        g.n_head as i32,
                        g.n_head_kv as i32,
                        g.indexer_budget as i32,
                        st,
                    )
                })?;
                prof.lap(ProfBucket::QsaAttn, &self.stream)?;
            }
        }
        if let Some(ref attn_output_nvfp4) = qsa.attn_output_nvfp4 {
            nvfp4_dense_dispatch_q8_1(
                attn_output_nvfp4,
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                self.scratch.moe_scratch_aux.as_mut_ptr(),
                self.scratch.moe_scratch_aux.bytes(),
                st,
            )?;
        } else {
            let attn_output_q8 = qsa
                .attn_output
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Qwen4 QSA attn_output weight missing"))?;
            let outproj_route = super::super::verify_dispatch::q8_outproj32_route(
                cfg!(target_os = "linux"),
                ctx.fast.decode64 || super::super::verify_fast::bf16_gemm32_enabled(),
                ctx.fast.decode64,
                rows,
                h_dim as usize,
                q_dim as usize,
            );
            super::super::verify_dispatch::launch_q8_outproj32(
                outproj_route,
                attn_output_q8.as_ptr(),
                self.scratch.q8_act.as_ptr(),
                self.scratch.branch_out.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                q_dim,
                st,
            )?;
        }
        prof.lap(ProfBucket::QsaProj, &self.stream)?;
        Ok(())
    }
}
