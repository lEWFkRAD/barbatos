//! The complete 52-layer Muse Glimmer 1.5 30B forward pass.
//!
//! One flat batch (`rows` tokens, each tagged with its slot id and absolute
//! position) runs:
//!
//! ```text
//! embed_nvfp4 + weightless RMSNorm (eps 1e-5)
//! for l in 0..52:
//!   rmsnorm(x, attn_norm)                                    # pre-shifted 1+w
//!   [quantize x once] -> q, k, v, attn_gate                  # fused QKVG weights
//!   qk_norm(1, 3.87) + NEOX RoPE(theta_l) + KV write         # 39 SWA BF16 / 13 NVFP4|BF16 global
//!   gated GQA (32 Q / 2 KV, head_dim 128) -> sigmoid(gate)*o
//!   o_proj -> post_ablate_rmsnorm_add(eps 1e-8) -> residual
//!   rmsnorm(x, ffn_norm)
//!   fused gate/up + SwiGLU -> ffn_down -> post_ablate_rmsnorm_add(eps 1e-8)
//!   [optional DFlash-2 tap copy for layers 1,13,25,37,49]
//! final rmsnorm(output_norm, eps 1e-5) on all rows
//! gather sample rows -> LM head NVFP4 -> softcap -> GPU sampling
//! ```
//!
//! ## Fused-weight execution
//!
//! `qkvg_proj` and `gate_up_proj` are single contiguous NVFP4 matrices when the
//! pack's `weight_scale_2` values match (see [`super::weights`]). The forward
//! pass then
//!
//! * quantizes the layer input to 48-byte `SmemQ8_1` ONCE with
//!   `barbatos_quantize_q8_1_f32` and feeds every QKVG part from that one
//!   quantization with `barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32` (the split
//!   path would re-quantize the 6656-wide activation four times per layer),
//! * runs the whole MLP gate+up+SwiGLU in one launch with
//!   `barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32`, passing the fused
//!   `gate_up_proj` base and its `up` sub-pointer as `w_gate` / `w_up`.
//!
//! ## CUDA Graphs
//!
//! [`forward_batch_with_graph_cache`] captures the whole decode step (embed +
//! 52 layers + final norm + LM head + softcap + sampling) into one
//! [`CudaGraphExec`] keyed by [`GlimmerGraphKey`]. The executor uploads
//! `tokens` / `slot_ids` / `positions` (and `sample_params` when sampling
//! top-kp) into the fixed scratch addresses before every launch, so a replay
//! handles new tokens with zero CPU work per kernel node.

#![allow(dead_code)]

use std::ffi::c_void;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec, CudaStream, DeviceBuf, StreamCaptureGuard};

use super::graphs::{graph_key_for_batch, GlimmerGraphCache, GlimmerGraphFlags, GlimmerGraphKey};
use super::kv_pool::GlimmerKvPoolGpu;
use super::scratch::{check_rc, GlimmerScratch, GLIMMER_SAMPLE_CHUNK_ROWS};
use super::weights::{GlimmerLayerWeights, GlimmerWeights, GATE_UP_PART_GATE, GATE_UP_PART_UP};

/// Layers whose post-FFN residual stream is copied for the DFlash-2 drafter
/// (`target_layer_ids = [1, 13, 25, 37, 49]`).
pub const GLIMMER_TAP_LAYER_IDS: [usize; 5] = [1, 13, 25, 37, 49];

/// Layer index of `layer` inside [`GLIMMER_TAP_LAYER_IDS`], if it is a tap layer.
#[inline]
pub fn tap_index_for_layer(layer: usize) -> Option<usize> {
    GLIMMER_TAP_LAYER_IDS.iter().position(|&l| l == layer)
}

/// How the LM-head tail turns logits into token ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlimmerSampleMode {
    /// Greedy argmax on device (`barbatos_glimmer_argmax_f32`).
    Greedy,
    /// Per-row 32-byte sampling params already uploaded to
    /// `scratch.sample_params_dev` (`barbatos_sample_topkp_f32`, chunked to
    /// <= 32 rows per launch).
    TopKp,
}

impl GlimmerSampleMode {
    #[inline]
    pub fn is_topkp(self) -> bool {
        matches!(self, Self::TopKp)
    }
}

/// One flat multi-session batch handed to [`forward_batch`].
#[derive(Clone, Copy, Debug)]
pub struct ForwardBatch<'a> {
    /// `[rows]` slot id per row.
    pub slot_ids: &'a [i32],
    /// `[rows]` absolute position per row.
    pub positions: &'a [i32],
    /// `[rows]` token id per row.
    pub tokens: &'a [i32],
    /// Strictly-increasing flat row indices whose logits are needed.
    ///
    /// `None` samples all rows in flat order; `Some(&[])` skips the head
    /// entirely (intermediate prefill chunks pay zero LM-head cost).
    pub sample_rows: Option<&'a [usize]>,
}

impl<'a> ForwardBatch<'a> {
    /// Number of rows the LM head must produce logits for.
    #[inline]
    pub fn n_sample(&self) -> usize {
        match self.sample_rows {
            None => self.tokens.len(),
            Some(s) => s.len(),
        }
    }

    /// True when every row is sampled in flat order (`None` or `0..rows`).
    pub fn samples_all_rows_in_order(&self) -> bool {
        let rows = self.tokens.len();
        match self.sample_rows {
            None => true,
            Some(sr) => sr.len() == rows && sr.iter().enumerate().all(|(k, &r)| k == r),
        }
    }

    /// Validate the flat-batch invariants.
    pub fn validate(&self) -> Result<()> {
        let rows = self.tokens.len();
        if rows == 0 {
            bail!("ForwardBatch: empty token batch");
        }
        if self.slot_ids.len() != rows {
            bail!(
                "ForwardBatch: slot_ids len {} != tokens len {}",
                self.slot_ids.len(),
                rows
            );
        }
        if self.positions.len() != rows {
            bail!(
                "ForwardBatch: positions len {} != tokens len {}",
                self.positions.len(),
                rows
            );
        }
        for (i, &p) in self.positions.iter().enumerate() {
            if p < 0 {
                bail!("ForwardBatch: positions[{i}] = {p} is negative");
            }
        }
        for (i, &s) in self.slot_ids.iter().enumerate() {
            if s < 0 {
                bail!("ForwardBatch: slot_ids[{i}] = {s} is negative");
            }
        }
        if let Some(sr) = self.sample_rows {
            let mut prev: Option<usize> = None;
            for (k, &r) in sr.iter().enumerate() {
                if r >= rows {
                    bail!("ForwardBatch: sample_rows[{k}] = {r} out of range for {rows} rows");
                }
                if let Some(p) = prev {
                    if r <= p {
                        bail!(
                            "ForwardBatch: sample_rows must be strictly increasing \
                             (index {k}: {r} <= {p})"
                        );
                    }
                }
                prev = Some(r);
            }
        }
        Ok(())
    }
}

// Pointer helpers -----------------------------------------------------------

#[inline]
fn f32p(buf: &DeviceBuf) -> *const f32 {
    buf.as_ptr() as *const f32
}

#[inline]
fn f32m(buf: &mut DeviceBuf) -> *mut f32 {
    buf.as_mut_ptr() as *mut f32
}

#[inline]
fn i32p(buf: &DeviceBuf) -> *const i32 {
    buf.as_ptr() as *const i32
}

#[inline]
fn i32m(buf: &mut DeviceBuf) -> *mut i32 {
    buf.as_mut_ptr() as *mut i32
}

#[inline]
fn cvoidp(buf: &DeviceBuf) -> *const c_void {
    buf.as_ptr()
}

#[inline]
fn cvoidm(buf: &mut DeviceBuf) -> *mut c_void {
    buf.as_mut_ptr()
}

#[inline]
fn row_offset_bytes(n_cols: usize, row: usize) -> usize {
    n_cols * 4 * row
}

/// Byte offset of row `row` in a `[rows, n_vocab]` f32 logits matrix.
#[inline]
pub fn logits_row_offset(n_vocab: usize, row: usize) -> usize {
    n_vocab * 4 * row
}

/// D2D copy of `bytes` from `src_off` in `src` to `dst_off` in `dst`.
fn copy_rows_d2d(
    dst: &mut DeviceBuf,
    dst_off: usize,
    src: &DeviceBuf,
    src_off: usize,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if src_off + bytes > src.bytes() || dst_off + bytes > dst.bytes() {
        bail!(
            "glimmer D2D copy out of range: src {src_off}+{bytes} ({} B), dst {dst_off}+{bytes} ({} B)",
            src.bytes(),
            dst.bytes()
        );
    }
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            (dst.as_mut_ptr() as *mut u8).add(dst_off) as *mut c_void,
            (src.as_ptr() as *const u8).add(src_off) as *const c_void,
            bytes,
            stream.raw(),
        )
    })
    .map_err(Into::into)
}

/// Dispatch `barbatos_qwen4_nvfp4_dense_gemm_f32` with a scratch-size check.
#[allow(clippy::too_many_arguments)]
fn gemm_nvfp4(
    w: *const c_void,
    gscale: f32,
    x: *const f32,
    out: *mut f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    scratch: &mut GlimmerScratch,
    stream: &CudaStream,
) -> Result<()> {
    let need =
        unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows as i32, in_dim as i32) };
    if need > scratch.nvfp4_scratch.bytes() {
        bail!(
            "glimmer NVFP4 GEMM scratch {need} B exceeds preallocated {} B (rows={rows}, in_dim={in_dim})",
            scratch.nvfp4_scratch.bytes()
        );
    }
    check_rc(
        "barbatos_qwen4_nvfp4_dense_gemm_f32",
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_f32(
                w,
                gscale,
                x,
                out,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                cvoidm(&mut scratch.nvfp4_scratch),
                stream.raw(),
            )
        },
    )
}

/// Dispatch `barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32` on pre-quantized
/// 48-byte `SmemQ8_1` activations with a scratch-size check.
#[allow(clippy::too_many_arguments)]
fn gemm_nvfp4_q8_1(
    w: *const c_void,
    gscale: f32,
    x_q8_1: *const c_void,
    out: *mut f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    scratch: &mut GlimmerScratch,
    stream: &CudaStream,
) -> Result<()> {
    let need =
        unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows as i32, in_dim as i32) };
    if need > scratch.nvfp4_scratch.bytes() {
        bail!(
            "glimmer NVFP4 GEMM scratch {need} B exceeds preallocated {} B (rows={rows}, in_dim={in_dim})",
            scratch.nvfp4_scratch.bytes()
        );
    }
    check_rc(
        "barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32",
        unsafe {
            ffi::barbatos_qwen4_nvfp4_dense_gemm_q8_1_f32(
                w,
                gscale,
                x_q8_1,
                out,
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                cvoidm(&mut scratch.nvfp4_scratch),
                stream.raw(),
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Stage helpers
// ---------------------------------------------------------------------------

/// Embedding gather + weightless RMSNorm into `scratch.x`.
fn embed_and_norm(
    weights: &GlimmerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    check_rc(
        "barbatos_glimmer_embed_rmsnorm_f32",
        unsafe {
            ffi::barbatos_glimmer_embed_rmsnorm_f32(
                cvoidp(&weights.token_embd),
                weights.token_embd_gscale,
                i32p(&scratch.tokens_dev),
                f32m(&mut scratch.x),
                rows as i32,
                geom.n_embd as i32,
                geom.n_vocab as i32,
                geom.rms_norm_eps,
                stream.raw(),
            )
        },
    )
}

/// QKVG projection: one fused weight matrix, one activation quantization.
///
/// Writes `scratch.q` `[rows, q_dim]`, `scratch.k` / `scratch.v`
/// `[rows, kv_dim]` and `scratch.attn_gate` `[rows, q_dim]` (rows 4096.. is the
/// gate for the qkvg part order `[q, k, v, gate]`).
fn qkvg_projection(
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let n_embd = scratch.n_embd;
    let q_dim = scratch.q_dim;
    let kv_dim = scratch.kv_dim;
    if lw.qkvg.fused {
        // ONE activation quantization for all four parts.
        {
            let q8_out = cvoidm(&mut scratch.q8_1);
            check_rc(
                "barbatos_quantize_q8_1_f32",
                unsafe {
                    ffi::barbatos_quantize_q8_1_f32(
                        f32p(&scratch.x_norm),
                        q8_out,
                        rows as i32,
                        n_embd as i32,
                        stream.raw(),
                    )
                },
            )?;
        }
        // q, k, v, attn_gate off the same fused matrix and quantization.
        let q8_in = cvoidp(&scratch.q8_1);
        let (w_q, w_k, w_v, w_g) = (
            lw.q_ptr(),
            lw.k_ptr(),
            lw.v_ptr(),
            lw.attn_gate_ptr(),
        );
        let (g_q, g_k, g_v, g_g) = (
            lw.qkvg.part_gscale(0),
            lw.qkvg.part_gscale(1),
            lw.qkvg.part_gscale(2),
            lw.qkvg.part_gscale(3),
        );
        let (o_q, o_k, o_v, o_g) = (
            f32m(&mut scratch.q),
            f32m(&mut scratch.k),
            f32m(&mut scratch.v),
            f32m(&mut scratch.attn_gate),
        );
        gemm_nvfp4_q8_1(w_q, g_q, q8_in, o_q, rows, q_dim, n_embd, scratch, stream)?;
        gemm_nvfp4_q8_1(w_k, g_k, q8_in, o_k, rows, kv_dim, n_embd, scratch, stream)?;
        gemm_nvfp4_q8_1(w_v, g_v, q8_in, o_v, rows, kv_dim, n_embd, scratch, stream)?;
        gemm_nvfp4_q8_1(w_g, g_g, q8_in, o_g, rows, q_dim, n_embd, scratch, stream)?;
        Ok(())
    } else {
        // Split weights: each part has its own scale (and its own internal
        // activation quantization).
        let x_norm = f32p(&scratch.x_norm);
        let (w_q, w_k, w_v, w_g) = (
            lw.q_ptr(),
            lw.k_ptr(),
            lw.v_ptr(),
            lw.attn_gate_ptr(),
        );
        let (g_q, g_k, g_v, g_g) = (
            lw.qkvg.part_gscale(0),
            lw.qkvg.part_gscale(1),
            lw.qkvg.part_gscale(2),
            lw.qkvg.part_gscale(3),
        );
        let (o_q, o_k, o_v, o_g) = (
            f32m(&mut scratch.q),
            f32m(&mut scratch.k),
            f32m(&mut scratch.v),
            f32m(&mut scratch.attn_gate),
        );
        gemm_nvfp4(w_q, g_q, x_norm, o_q, rows, q_dim, n_embd, scratch, stream)?;
        gemm_nvfp4(w_k, g_k, x_norm, o_k, rows, kv_dim, n_embd, scratch, stream)?;
        gemm_nvfp4(w_v, g_v, x_norm, o_v, rows, kv_dim, n_embd, scratch, stream)?;
        gemm_nvfp4(w_g, g_g, x_norm, o_g, rows, q_dim, n_embd, scratch, stream)?;
        Ok(())
    }
}

/// QK-norm + RoPE + KV cache write, then gated GQA into `scratch.attn_out`.
fn attention(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let layer = lw.layer;
    let is_swa = kv_pool.is_swa_layer(layer);
    let kv_cap = kv_pool.kv_cap_for(layer);
    let kv_nvfp4 = i32::from(kv_pool.kv_nvfp4);
    let k_ptrs = kv_pool.slot_k_ptrs(layer);
    let v_ptrs = kv_pool.slot_v_ptrs(layer);
    if k_ptrs.is_null() || v_ptrs.is_null() {
        bail!("glimmer forward: layer {layer} has no KV pointer table");
    }

    check_rc(
        "barbatos_glimmer_qk_norm_rope_kv_write_f32",
        unsafe {
            ffi::barbatos_glimmer_qk_norm_rope_kv_write_f32(
                f32m(&mut scratch.q),
                f32m(&mut scratch.k),
                f32p(&scratch.v),
                i32p(&scratch.slot_ids_dev),
                i32p(&scratch.positions_dev),
                k_ptrs,
                v_ptrs,
                rows as i32,
                geom.n_head as i32,
                geom.n_head_kv as i32,
                geom.head_dim as i32,
                geom.rms_norm_eps,
                geom.qk_scale_factor,
                lw.rope_theta,
                is_swa,
                kv_cap,
                kv_nvfp4,
                stream.raw(),
            )
        },
    )?;

    check_rc(
        "barbatos_glimmer_gqa_attn_gate_f32",
        unsafe {
            ffi::barbatos_glimmer_gqa_attn_gate_f32(
                f32p(&scratch.q),
                f32p(&scratch.attn_gate),
                i32p(&scratch.slot_ids_dev),
                i32p(&scratch.positions_dev),
                k_ptrs,
                v_ptrs,
                f32m(&mut scratch.attn_out),
                rows as i32,
                geom.n_head as i32,
                geom.n_head_kv as i32,
                geom.head_dim as i32,
                geom.attn_scale(),
                is_swa,
                geom.sliding_window as i32,
                kv_cap,
                kv_nvfp4,
                stream.raw(),
            )
        },
    )?;
    Ok(())
}

/// Fused `post_ablate_rmsnorm_add`: optional rank-1/2 ablation, post-norm and
/// residual add into `scratch.x`.
///
/// `sublayer_out` / `post_norm_w` / `ablate_*` are raw device pointers so the
/// caller can borrow `scratch` mutably for `residual_inout` without aliasing.
fn post_norm_add(
    sublayer_out: *const f32,
    post_norm_w: *const f32,
    ablate_v: Option<*const f32>,
    ablate_s: Option<*const f32>,
    ablate_rank: usize,
    scratch: &mut GlimmerScratch,
    rows: usize,
    post_eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let n_embd = scratch.n_embd;
    let v_ptr: *const f32 = ablate_v.unwrap_or(std::ptr::null());
    let s_ptr: *const f32 = ablate_s.unwrap_or(std::ptr::null());
    let x = f32m(&mut scratch.x);
    check_rc(
        "barbatos_glimmer_post_ablate_rmsnorm_add_f32",
        unsafe {
            ffi::barbatos_glimmer_post_ablate_rmsnorm_add_f32(
                sublayer_out,
                post_norm_w,
                v_ptr,
                s_ptr,
                ablate_rank as i32,
                x,
                rows as i32,
                n_embd as i32,
                post_eps,
                stream.raw(),
            )
        },
    )
}

/// Post-attention sublayer: `o_proj` then fused post-norm + residual add.
fn attn_sublayer(
    weights: &GlimmerWeights,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let w_o = cvoidp(&lw.o_proj);
    let gs_o = lw.o_gscale;
    let in_o = f32p(&scratch.attn_out);
    let out_o = f32m(&mut scratch.o_out);
    gemm_nvfp4(w_o, gs_o, in_o, out_o, rows, geom.n_embd, geom.q_dim(), scratch, stream)?;

    let sub = f32p(&scratch.o_out);
    let norm_w = f32p(&lw.post_attn_norm);
    let rank = lw.attn_ablation_rank();
    let (av, as_) = match (&lw.ablate_attn, rank) {
        (Some(ab), r) if r > 0 => (
            Some(ab.v.as_ptr() as *const f32),
            Some(ab.s.as_ptr() as *const f32),
        ),
        _ => (None, None),
    };
    post_norm_add(
        sub,
        norm_w,
        av,
        as_,
        rank,
        scratch,
        rows,
        geom.post_norm_eps,
        stream,
    )
}

/// FFN sublayer: `ffn_norm` -> gate/up + SwiGLU -> `ffn_down` -> post-norm add.
fn ffn_sublayer(
    weights: &GlimmerWeights,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let n_embd = geom.n_embd;
    let n_ff = geom.n_ff;

    check_rc(
        "barbatos_glimmer_rmsnorm_f32(ffn_norm)",
        unsafe {
            ffi::barbatos_glimmer_rmsnorm_f32(
                f32p(&scratch.x),
                f32p(&lw.ffn_norm),
                f32m(&mut scratch.x_norm),
                rows as i32,
                n_embd as i32,
                geom.rms_norm_eps,
                stream.raw(),
            )
        },
    )?;

    if lw.gate_up.fused {
        // ONE launch: quantize x -> gate & up -> SwiGLU into `ffn_act`.
        let need = unsafe {
            ffi::barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(
                rows as i32,
                n_ff as i32,
                n_embd as i32,
            )
        };
        if need > scratch.nvfp4_scratch.bytes() {
            bail!(
                "glimmer fused gate_up_swiglu scratch {need} B exceeds preallocated {} B \
                 (rows={rows}, n_ff={n_ff}, in_dim={n_embd})",
                scratch.nvfp4_scratch.bytes()
            );
        }
        let gs = lw.gate_up.gscale;
        let w_gate = lw.gate_up.part_ptr(GATE_UP_PART_GATE);
        let w_up = lw.gate_up.part_ptr(GATE_UP_PART_UP);
        let (x_in, out, ws) = (
            f32p(&scratch.x_norm),
            f32m(&mut scratch.ffn_act),
            cvoidm(&mut scratch.nvfp4_scratch),
        );
        check_rc(
            "barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32",
            unsafe {
                ffi::barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32(
                    w_gate,
                    gs,
                    w_up,
                    gs,
                    x_in,
                    out,
                    rows as i32,
                    n_ff as i32,
                    n_embd as i32,
                    ws,
                    stream.raw(),
                )
            },
        )?;
    } else {
        // Split fallback: two GEMMs into the `[2][max_rows][n_ff]` workspace,
        // then one elementwise SwiGLU into `ffn_act`.
        scratch.ensure_ffn_split_fallback()?;
        let half_elems = scratch.max_rows * n_ff;
        let (gate_ptr, up_ptr) = {
            let buf = scratch.ffn_split_fallback.as_mut().unwrap();
            let base = buf.as_mut_ptr() as *mut f32;
            // SAFETY: the buffer holds exactly 2 * max_rows * n_ff f32 values.
            (base, unsafe { base.add(half_elems) })
        };
        let x_norm = f32p(&scratch.x_norm);
        let (w_gate, w_up) = (lw.ffn_gate_ptr(), lw.ffn_up_ptr());
        let (gs_gate, gs_up) = (
            lw.gate_up.part_gscale(GATE_UP_PART_GATE),
            lw.gate_up.part_gscale(GATE_UP_PART_UP),
        );
        gemm_nvfp4(w_gate, gs_gate, x_norm, gate_ptr, rows, n_ff, n_embd, scratch, stream)?;
        gemm_nvfp4(w_up, gs_up, x_norm, up_ptr, rows, n_ff, n_embd, scratch, stream)?;
        let n = rows * n_ff;
        let out = f32m(&mut scratch.ffn_act);
        check_rc(
            "barbatos_qwen4_nvfp4_dense_swiglu_f32",
            unsafe {
                ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                    gate_ptr,
                    up_ptr,
                    out,
                    n as i32,
                    stream.raw(),
                )
            },
        )?;
    }

    let down_in = f32p(&scratch.ffn_act);
    let down_out = f32m(&mut scratch.ffn_out);
    let w_down = cvoidp(&lw.down);
    let gs_down = lw.down_gscale;
    gemm_nvfp4(w_down, gs_down, down_in, down_out, rows, n_embd, n_ff, scratch, stream)?;

    let (av, as_) = match (&lw.ablate_mlp, lw.mlp_ablation_rank()) {
        (Some(ab), r) if r > 0 => (
            Some(ab.v.as_ptr() as *const f32),
            Some(ab.s.as_ptr() as *const f32),
        ),
        _ => (None, None),
    };
    let sub = f32p(&scratch.ffn_out);
    let norm_w = f32p(&lw.post_ffn_norm);
    let rank = lw.mlp_ablation_rank();
    post_norm_add(
        sub,
        norm_w,
        av,
        as_,
        rank,
        scratch,
        rows,
        geom.post_norm_eps,
        stream,
    )
}

/// Copy the post-layer residual stream into tap `k` of `scratch.tap_out`.
fn copy_tap(scratch: &mut GlimmerScratch, k: usize, rows: usize, stream: &CudaStream) -> Result<()> {
    let n_embd = scratch.n_embd;
    let off = scratch.tap_offset_bytes(k);
    let bytes = rows * n_embd * 4;
    let x_ptr = scratch.x.as_ptr();
    let Some(tap) = scratch.tap_out.as_mut() else {
        return Ok(());
    };
    if off + bytes > tap.bytes() {
        bail!(
            "glimmer tap copy: {} B at offset {off} exceeds tap buffer {} B",
            bytes,
            tap.bytes()
        );
    }
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2d_async(
            (tap.as_mut_ptr() as *mut u8).add(off) as *mut c_void,
            x_ptr,
            bytes,
            stream.raw(),
        )
    })
    .map_err(Into::into)
}

/// One full transformer layer.
fn layer_forward(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    layer: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let lw = &weights.layers[layer];

    // 1. pre-attention RMSNorm (pre-shifted 1+w).
    check_rc(
        "barbatos_glimmer_rmsnorm_f32(attn_norm)",
        unsafe {
            ffi::barbatos_glimmer_rmsnorm_f32(
                f32p(&scratch.x),
                f32p(&lw.attn_norm),
                f32m(&mut scratch.x_norm),
                rows as i32,
                geom.n_embd as i32,
                geom.rms_norm_eps,
                stream.raw(),
            )
        },
    )?;

    // 2. QKVG projection (fused weight matrix, single activation quant).
    qkvg_projection(lw, scratch, rows, stream)?;

    // 3. QK-norm + RoPE/NoPE + KV write, fused gated GQA.
    attention(weights, kv_pool, lw, scratch, rows, stream)?;

    // 4. O projection + fused post-ablate + post-norm + residual add.
    attn_sublayer(weights, lw, scratch, rows, stream)?;

    // 5. FFN norm + fused gate/up/SwiGLU + down + post-ablate/norm/add.
    ffn_sublayer(weights, lw, scratch, rows, stream)?;

    // 6. Optional DFlash-2 hidden tap.
    if let Some(k) = tap_index_for_layer(layer) {
        if scratch.tap_out.is_some() {
            copy_tap(scratch, k, rows, stream)?;
        }
    }
    Ok(())
}

/// Final norm (on all rows), sample-row gather, LM head, softcap, sampling.
fn head(
    weights: &GlimmerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    sample_rows: Option<&[usize]>,
    sample_mode: GlimmerSampleMode,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let n_embd = geom.n_embd;
    let n_vocab = geom.n_vocab;
    let n_sample = sample_rows.map_or(rows, |s| s.len());
    if n_sample == 0 {
        return Ok(());
    }
    if n_sample > scratch.max_slots {
        bail!(
            "glimmer head: n_sample {n_sample} exceeds max_slots {}",
            scratch.max_slots
        );
    }

    // Final RMSNorm with the UNSHIFTED output_norm weight.
    check_rc(
        "barbatos_glimmer_rmsnorm_f32(output_norm)",
        unsafe {
            ffi::barbatos_glimmer_rmsnorm_f32(
                f32p(&scratch.x),
                f32p(&weights.output_norm),
                f32m(&mut scratch.x_norm),
                rows as i32,
                n_embd as i32,
                geom.rms_norm_eps,
                stream.raw(),
            )
        },
    )?;

    // Compact the sample rows into the front of `x_norm` when they are not
    // already `0..n_sample` (strictly increasing => in-place safe: target
    // k <= source r_k, and every later source is > r_k).
    if let Some(list) = sample_rows {
        let identity =
            list.len() == rows && list.iter().enumerate().all(|(k, &r)| k == r);
        if !identity {
            let row_bytes = n_embd * 4;
            for (k, &r) in list.iter().enumerate() {
                if r == k {
                    continue;
                }
                let (src_off, dst_off) = (r * row_bytes, k * row_bytes);
                // Split the borrow via raw pointer arithmetic on the buffer.
                let base = scratch.x_norm.as_mut_ptr() as *mut u8;
                check_rc(
                    "barbatos_cuda_memcpy_d2d_async(sample_gather)",
                    unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            base.add(dst_off) as *mut c_void,
                            base.add(src_off) as *const c_void,
                            row_bytes,
                            stream.raw(),
                        )
                    },
                )?;
            }
        }
    }

    // LM head over the n_sample compacted rows.
    let w_head = cvoidp(&weights.output);
    let gs_head = weights.output_gscale;
    let x_in = f32p(&scratch.x_norm);
    let logits_out = f32m(&mut scratch.logits);
    gemm_nvfp4(
        w_head,
        gs_head,
        x_in,
        logits_out,
        n_sample,
        n_vocab,
        n_embd,
        scratch,
        stream,
    )?;

    // Softcap: v = softcap * tanh((v * output_multiplier) / softcap).
    check_rc(
        "barbatos_glimmer_logits_softcap_f32",
        unsafe {
            ffi::barbatos_glimmer_logits_softcap_f32(
                f32m(&mut scratch.logits),
                n_sample as i32,
                n_vocab as i32,
                geom.output_multiplier,
                geom.final_logit_softcapping,
                stream.raw(),
            )
        },
    )?;

    match sample_mode {
        GlimmerSampleMode::Greedy => {
            check_rc(
                "barbatos_glimmer_argmax_f32",
                unsafe {
                    ffi::barbatos_glimmer_argmax_f32(
                        f32p(&scratch.logits),
                        i32m(&mut scratch.sampled_ids_dev),
                        n_sample as i32,
                        n_vocab as i32,
                        stream.raw(),
                    )
                },
            )?;
        }
        GlimmerSampleMode::TopKp => {
            // `barbatos_sample_topkp_f32` has a 32-row split-vocab limit.
            let mut done = 0usize;
            while done < n_sample {
                let chunk = (n_sample - done).min(GLIMMER_SAMPLE_CHUNK_ROWS);
                let logits_off = logits_row_offset(n_vocab, done);
                let params_off = done * std::mem::size_of::<super::scratch::GlimmerSampleParamsGpu>();
                let logits_ptr = unsafe {
                    (scratch.logits.as_mut_ptr() as *mut u8).add(logits_off) as *const f32
                };
                let ids_ptr = unsafe {
                    (scratch.sampled_ids_dev.as_mut_ptr() as *mut u8).add(done * 4) as *mut i32
                };
                let params_ptr = unsafe {
                    (scratch.sample_params_dev.as_ptr() as *const u8).add(params_off) as *const c_void
                };
                check_rc(
                    "barbatos_sample_topkp_f32",
                    unsafe {
                        ffi::barbatos_sample_topkp_f32(
                            logits_ptr,
                            ids_ptr,
                            chunk as i32,
                            n_vocab as i32,
                            params_ptr,
                            stream.raw(),
                        )
                    },
                )?;
                done += chunk;
            }
        }
    }
    Ok(())
}

/// Eager execution of one flat batch.
fn forward_inner(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    sample_mode: GlimmerSampleMode,
    stream: &CudaStream,
) -> Result<()> {
    let rows = batch.tokens.len();
    let n_sample = batch.n_sample();
    scratch.validate_batch(rows, n_sample)?;

    embed_and_norm(weights, scratch, rows, stream)?;
    for layer in 0..weights.geometry.n_layers {
        layer_forward(weights, kv_pool, scratch, layer, rows, stream)?;
    }
    head(
        weights,
        scratch,
        rows,
        batch.sample_rows,
        sample_mode,
        stream,
    )
}

/// Static [`GlimmerGraphFlags`] for the current weights / pool / scratch.
pub fn graph_flags(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &GlimmerScratch,
    sample_mode: GlimmerSampleMode,
) -> GlimmerGraphFlags {
    let all_qkvg_fused = weights.layers.iter().all(|l| l.qkvg.fused);
    let all_gate_up_fused = weights.layers.iter().all(|l| l.gate_up.fused);
    GlimmerGraphFlags {
        kv_nvfp4: kv_pool.kv_nvfp4,
        ablation: weights.ablation_loaded,
        taps: scratch.tap_out.is_some(),
        fused_qkvg: all_qkvg_fused,
        fused_gate_up: all_gate_up_fused,
        sample_topkp: sample_mode.is_topkp(),
    }
}

/// Eager forward: embedding + 52 layers + final norm + LM head + sampling.
///
/// `scratch.sample_params_dev` must already hold `n_sample` 32-byte
/// [`GlimmerSampleParamsGpu`](super::scratch::GlimmerSampleParamsGpu) blocks
/// when `sample_mode == GlimmerSampleMode::TopKp`.
pub fn forward_batch(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    sample_mode: GlimmerSampleMode,
    stream: &CudaStream,
) -> Result<()> {
    batch.validate()?;
    forward_inner(weights, kv_pool, scratch, batch, sample_mode, stream)
}

/// Capture `body` into a `CudaGraphExec`. The caller must have drained
/// `stream` first; a failing body leaves the stream clean.
fn capture_graph_once<F>(stream: &CudaStream, body: F) -> Result<CudaGraphExec>
where
    F: FnOnce() -> Result<()>,
{
    let guard = StreamCaptureGuard::begin(stream)?;
    body()?;
    guard.finish().map_err(Into::into)
}

/// Forward with CUDA Graph replay/capture.
///
/// A pure decode batch (`rows <= GLIMMER_GRAPH_MAX_ROWS`, every row sampled in
/// flat order) is captured once per [`GlimmerGraphKey`] and replayed with one
/// `cudaGraphLaunch`; every other batch (prefill chunks, mixed steps, wide
/// batches) runs eagerly.
pub fn forward_batch_with_graph_cache(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    sample_mode: GlimmerSampleMode,
    cache: &mut GlimmerGraphCache,
    stream: &CudaStream,
) -> Result<()> {
    batch.validate()?;
    let flags = graph_flags(weights, kv_pool, scratch, sample_mode);
    let key: Option<GlimmerGraphKey> =
        graph_key_for_batch(batch, flags, weights.geometry.n_layers);

    if let (Some(key), false) = (key, cache.capture_disabled()) {
        if !cache.contains_key(key) {
            // The capture stream must be idle before capture begins.
            stream.sync()?;
            match capture_graph_once(stream, || {
                forward_inner(weights, kv_pool, scratch, batch, sample_mode, stream)
            }) {
                Ok(exec) => {
                    cache.insert(key, exec);
                    cache.record_captures(1);
                }
                Err(e) => {
                    let _ = &e;
                    if cache.disable_after_failure() {
                        tracing::warn!(
                            error = %e,
                            "glimmer CUDA graph capture failed; falling back to eager launch"
                        );
                    }
                }
            }
        }
        if let Some(exec) = cache.get(key) {
            exec.launch(stream)?;
            cache.record_replays(1);
            return Ok(());
        }
    }
    forward_inner(weights, kv_pool, scratch, batch, sample_mode, stream)
}

/// The batch a captured decode graph expects: all rows sampled in flat order.
pub fn decode_graph_sample_rows() -> Option<&'static [usize]> {
    None
}

/// Helper to build a flat decode batch (one token per session).
pub fn decode_batch_from_slices<'a>(
    slot_ids: &'a [i32],
    positions: &'a [i32],
    tokens: &'a [i32],
) -> ForwardBatch<'a> {
    ForwardBatch {
        slot_ids,
        positions,
        tokens,
        sample_rows: decode_graph_sample_rows(),
    }
}

// Keep `check` referenced in CPU-only builds (mirrors other glimmer modules).
#[allow(dead_code)]
fn _rc_probe() -> bool {
    check(0).is_ok()
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tap_layers_match_the_dflash2_contract() {
        assert_eq!(GLIMMER_TAP_LAYER_IDS, [1, 13, 25, 37, 49]);
        assert_eq!(tap_index_for_layer(1), Some(0));
        assert_eq!(tap_index_for_layer(13), Some(1));
        assert_eq!(tap_index_for_layer(25), Some(2));
        assert_eq!(tap_index_for_layer(37), Some(3));
        assert_eq!(tap_index_for_layer(49), Some(4));
        assert_eq!(tap_index_for_layer(0), None);
        assert_eq!(tap_index_for_layer(51), None);
        // Every tap layer is inside the model.
        for &l in GLIMMER_TAP_LAYER_IDS.iter() {
            assert!(l < super::super::weights::GLIMMER_N_LAYERS);
        }
    }

    #[test]
    fn batch_validation_and_sample_count() {
        let rows = 6usize;
        let slot: Vec<i32> = vec![0, 0, 0, 1, 1, 2];
        let pos: Vec<i32> = vec![10, 11, 12, 40, 41, 7];
        let tok: Vec<i32> = vec![1, 2, 3, 4, 5, 6];
        let b = ForwardBatch {
            slot_ids: &slot,
            positions: &pos,
            tokens: &tok,
            sample_rows: None,
        };
        b.validate().unwrap();
        assert_eq!(b.n_sample(), rows);
        assert!(b.samples_all_rows_in_order());

        let sr = [2usize, 4, 5];
        let b2 = ForwardBatch {
            sample_rows: Some(&sr),
            ..b
        };
        b2.validate().unwrap();
        assert_eq!(b2.n_sample(), 3);
        assert!(!b2.samples_all_rows_in_order());

        // Empty sample_rows is legal (skip the head entirely).
        let b3 = ForwardBatch {
            sample_rows: Some(&[]),
            ..b
        };
        b3.validate().unwrap();
        assert_eq!(b3.n_sample(), 0);

        // Rejections: unsorted, duplicate, out-of-range, negative pos/slot, len mismatch.
        for bad in [vec![3usize, 2], vec![2, 2], vec![0, 6]] {
            let bb = ForwardBatch {
                sample_rows: Some(&bad),
                ..b
            };
            assert!(bb.validate().is_err(), "sample_rows {bad:?} should be rejected");
        }
        let mut neg_pos = pos.clone();
        neg_pos[3] = -1;
        let bb = ForwardBatch {
            positions: &neg_pos,
            ..b
        };
        assert!(bb.validate().is_err());
        let mut neg_slot = slot.clone();
        neg_slot[0] = -1;
        let bb = ForwardBatch {
            slot_ids: &neg_slot,
            ..b
        };
        assert!(bb.validate().is_err());
        let short = [0i32, 1];
        let bb = ForwardBatch {
            slot_ids: &short,
            ..b
        };
        assert!(bb.validate().is_err());
        let empty: [i32; 0] = [];
        let bb = ForwardBatch {
            slot_ids: &empty,
            positions: &empty,
            tokens: &empty,
            sample_rows: None,
        };
        assert!(bb.validate().is_err());
    }

    #[test]
    fn graph_flags_mirror_static_weight_state() {
        let f = GlimmerGraphFlags {
            kv_nvfp4: true,
            ablation: true,
            taps: false,
            fused_qkvg: true,
            fused_gate_up: true,
            sample_topkp: false,
        };
        // Pure flag equality semantics the forward path relies on.
        assert_ne!(
            f,
            GlimmerGraphFlags {
                taps: true,
                ..f
            }
        );
        assert_ne!(
            f,
            GlimmerGraphFlags {
                sample_topkp: true,
                ..f
            }
        );
        assert_eq!(GlimmerSampleMode::Greedy.is_topkp(), false);
        assert_eq!(GlimmerSampleMode::TopKp.is_topkp(), true);
    }

    #[test]
    fn sample_gather_in_place_is_safe_for_strictly_increasing_rows() {
        // Model the gather: x_norm[row] = row for row in 0..rows.
        for rows in 1..24usize {
            for seed in 0..8usize {
                let n_sample = (rows + 1) / 2;
                // Simple deterministic strictly-increasing subset.
                let mut list = Vec::new();
                let mut cur = seed % 2;
                while list.len() < n_sample && cur < rows {
                    list.push(cur);
                    cur += 2;
                }
                let mut buf: Vec<usize> = (0..rows).collect();
                for (k, &r) in list.iter().enumerate() {
                    if r == k {
                        continue;
                    }
                    buf[k] = buf[r];
                }
                for (k, &r) in list.iter().enumerate() {
                    assert_eq!(buf[k], r, "rows={rows} k={k} r={r} list={list:?}");
                }
            }
        }
    }

    #[test]
    fn logits_row_offsets_are_n_vocab_strided() {
        assert_eq!(logits_row_offset(202048, 0), 0);
        assert_eq!(logits_row_offset(202048, 1), 202048 * 4);
        assert_eq!(logits_row_offset(202048, 63), 63 * 202048 * 4);
        assert!(logits_row_offset(202048, 64) < 64 * 202048 * 4 + 4);
        assert_eq!(row_offset_bytes(6656, 3), 3 * 6656 * 4);
        // TopKp chunking covers every row exactly once.
        for n in [0usize, 1, 31, 32, 33, 64, 128] {
            let mut covered = Vec::new();
            let mut done = 0usize;
            while done < n {
                let chunk = (n - done).min(GLIMMER_SAMPLE_CHUNK_ROWS);
                for i in done..done + chunk {
                    covered.push(i);
                }
                done += chunk;
            }
            assert_eq!(covered.len(), n);
            assert!(covered.iter().enumerate().all(|(i, &c)| i == c));
        }
    }
}
