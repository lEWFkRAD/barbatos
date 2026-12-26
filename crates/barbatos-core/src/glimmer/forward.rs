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
use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{
    check, ffi, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureGuard,
};
use barbatos_rsi::{DenseLoraTarget, DenseOverlayHandle, DenseOverlayTargetSlot};

use super::graphs::{
    detect_uniform_fa2_run_len, graph_key_for_batch_with_overlay, GlimmerGraphCache,
    GlimmerGraphFlags, GlimmerGraphKey,
};
use super::kv_pool::GlimmerKvPoolGpu;
use super::scratch::{
    check_rc, gqa_splitk_scratch_bytes, lt_act_codes_bytes, lt_act_scales_bytes, GlimmerScratch,
    GLIMMER_GQA_MAX_SPLITS, GLIMMER_MAX_LORA_RANK, GLIMMER_SAMPLE_CHUNK_ROWS,
};
use super::weights::{
    GlimmerLayerWeights, GlimmerLtWeight, GlimmerWeights, GATE_UP_PART_GATE, GATE_UP_PART_UP,
};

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

/// Result of a diagnostic JEPA-style hidden-state + next-token probe.
///
/// `hidden_state` is the final pre-LM-head hidden vector (post `output_norm`
/// RMSNorm, `[n_embd]` = 6656 f32). `token_ids` / `probs` hold the top-k
/// next-token distribution (descending probability), with `entropy` in nats
/// and `margin` = top1 - top2 probability.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlimmerHiddenProbeSummary {
    pub hidden_state: Vec<f32>,
    pub token_ids: Vec<i32>,
    pub probs: Vec<f32>,
    pub entropy: f32,
    pub margin: f32,
}

/// Host-side bundle of vision-tower output rows destined for the prefill
/// splice: `row_count * hidden` F32 values in row-major order, one row per
/// `<|patch|>` (200092) position, in token-stream order.
///
/// The rows sit in shared blocks that never change, so a clone (a request, a slot, a cache
/// entry) copies the row hashes but not the rows.
#[derive(Clone, Debug)]
pub struct GlimmerVisionEmbeddings {
    blocks: Vec<Arc<Vec<f32>>>,
    /// Index of the first row of each block.
    block_starts: Vec<usize>,
    hidden: usize,
    /// Per-row 64-bit FNV-1a content hash so KV prefix reuse can verify
    /// bit-identical vision rows under identical `<|patch|>` token IDs.
    row_hashes: Vec<u64>,
}

fn hash_f32_row(row: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut i = 0usize;
    while i + 1 < row.len() {
        let word = (row[i].to_bits() as u64) | ((row[i + 1].to_bits() as u64) << 32);
        h ^= word;
        h = h.wrapping_mul(0x100000001b3);
        i += 2;
    }
    if i < row.len() {
        h ^= row[i].to_bits() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

impl GlimmerVisionEmbeddings {
    /// Wrap raw tower output. `data.len()` must be a non-zero multiple of
    /// `hidden` (the LM embedding width the tower projects to).
    pub fn new(data: Vec<f32>, hidden: usize) -> Result<Self> {
        if hidden == 0 {
            bail!("GlimmerVisionEmbeddings: hidden width must be > 0");
        }
        if data.is_empty() || !data.len().is_multiple_of(hidden) {
            bail!(
                "GlimmerVisionEmbeddings: data len {} is not a non-zero multiple of hidden {hidden}",
                data.len()
            );
        }
        let n_rows = data.len() / hidden;
        let mut row_hashes = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            row_hashes.push(hash_f32_row(&data[r * hidden..(r + 1) * hidden]));
        }
        Ok(Self {
            blocks: vec![Arc::new(data)],
            block_starts: vec![0],
            hidden,
            row_hashes,
        })
    }

    /// Append rows for images that appear later in the token stream (a TIR continuation).
    pub fn append(&mut self, later: Self) -> Result<()> {
        if later.hidden != self.hidden {
            bail!(
                "GlimmerVisionEmbeddings: cannot append hidden width {} to {}",
                later.hidden,
                self.hidden
            );
        }
        let rows = self.row_count();
        self.blocks.extend(later.blocks);
        self.block_starts
            .extend(later.block_starts.iter().map(|start| rows + start));
        self.row_hashes.extend(later.row_hashes);
        Ok(())
    }

    #[inline]
    pub fn row_hash(&self, row_idx: usize) -> Option<u64> {
        self.row_hashes.get(row_idx).copied()
    }

    #[inline]
    pub fn row_count(&self) -> usize {
        self.row_hashes.len()
    }

    #[inline]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// One row of tower output (`hidden` values), by splice order.
    #[inline]
    pub fn row(&self, idx: usize) -> &[f32] {
        let block = self.block_starts.partition_point(|&start| start <= idx) - 1;
        let at = (idx - self.block_starts[block]) * self.hidden;
        &self.blocks[block][at..at + self.hidden]
    }
}

/// One vision row destined to overwrite `scratch.x[batch_row]` during prefill.
#[derive(Clone, Copy, Debug)]
pub struct VisionSpliceRow<'a> {
    pub batch_row: usize,
    pub embedding: &'a [f32],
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
// Dense LoRA scratch + delta helpers (BARBRSI3)
// ---------------------------------------------------------------------------

#[inline]
fn layer_has_active_lora(
    overlay: Option<&DenseOverlayHandle>,
    layer: usize,
    targets: &[DenseLoraTarget],
) -> bool {
    let Some(ov) = overlay else {
        return false;
    };
    targets.iter().any(|&t| {
        ov.target_slot(layer, t)
            .is_some_and(|s| s.scale != 0.0)
    })
}

pub(crate) fn validate_lora_slot_against_dims(
    slot: &DenseOverlayTargetSlot,
    n_layers: usize,
    n_embd: usize,
    n_ff: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<()> {
    if (slot.layer as usize) >= n_layers {
        bail!(
            "glimmer LoRA slot (L{}, {:?}) layer >= model n_layers {n_layers}",
            slot.layer,
            slot.target
        );
    }
    let rank = slot.rank as usize;
    if rank == 0 || rank > GLIMMER_MAX_LORA_RANK {
        bail!("glimmer LoRA rank {rank} out of bounds 1..={GLIMMER_MAX_LORA_RANK}");
    }
    let (exp_in, exp_out) = slot.target.expected_dims(n_embd, n_ff, q_dim, kv_dim);
    if slot.in_dim != exp_in || slot.out_dim != exp_out {
        bail!(
            "glimmer LoRA slot (L{}, {:?}) dims ({}, {}) != expected ({exp_in}, {exp_out})",
            slot.layer,
            slot.target,
            slot.in_dim,
            slot.out_dim
        );
    }
    Ok(())
}

fn compute_lora_delta_into(
    slot: &DenseOverlayTargetSlot,
    x_f32: *const f32,
    rows: usize,
    scratch: &mut GlimmerScratch,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    validate_lora_slot_against_dims(
        slot,
        scratch.n_layers,
        scratch.n_embd,
        scratch.n_ff,
        scratch.q_dim,
        scratch.kv_dim,
    )?;
    let rank = slot.rank as usize;
    let rank_bytes = rows * rank * std::mem::size_of::<f32>();
    if rank_bytes > scratch.lora_rank_tmp.bytes() {
        bail!(
            "glimmer lora_rank_tmp need {rank_bytes} B > {} B",
            scratch.lora_rank_tmp.bytes()
        );
    }
    let delta_bytes = rows * slot.out_dim * std::mem::size_of::<f32>();
    if delta_bytes > scratch.lora_delta_tmp.bytes() {
        bail!(
            "glimmer lora_delta_tmp need {delta_bytes} B > {} B",
            scratch.lora_delta_tmp.bytes()
        );
    }
    let rank_mut = f32m(&mut scratch.lora_rank_tmp);
    if slot.a_is_f32 {
        check_rc("barbatos_f32_gemm_f32(lora_A)", unsafe {
            ffi::barbatos_f32_gemm_f32(
                slot.a_device_addr as *const f32,
                x_f32,
                rank_mut,
                rows as i32,
                rank as i32,
                slot.in_dim as i32,
                stream.raw(),
            )
        })?;
    } else {
        check_rc("barbatos_bf16_gemm_f32(lora_A)", unsafe {
            ffi::barbatos_bf16_gemm_f32(
                slot.a_device_addr as *const u16,
                x_f32,
                rank_mut,
                rows as i32,
                rank as i32,
                slot.in_dim as i32,
                stream.raw(),
            )
        })?;
    }
    let rank_in = f32p(&scratch.lora_rank_tmp);
    let delta_mut = f32m(&mut scratch.lora_delta_tmp);
    if slot.b_is_f32 {
        check_rc("barbatos_f32_gemm_f32(lora_B)", unsafe {
            ffi::barbatos_f32_gemm_f32(
                slot.b_device_addr as *const f32,
                rank_in,
                delta_mut,
                rows as i32,
                slot.out_dim as i32,
                rank as i32,
                stream.raw(),
            )
        })?;
    } else {
        check_rc("barbatos_bf16_gemm_f32(lora_B)", unsafe {
            ffi::barbatos_bf16_gemm_f32(
                slot.b_device_addr as *const u16,
                rank_in,
                delta_mut,
                rows as i32,
                slot.out_dim as i32,
                rank as i32,
                stream.raw(),
            )
        })?;
    }
    Ok(())
}

fn add_lora_delta_to(
    slot: &DenseOverlayTargetSlot,
    x_f32: *const f32,
    out_inout: *mut f32,
    rows: usize,
    scratch: &mut GlimmerScratch,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || slot.scale == 0.0 {
        return Ok(());
    }
    compute_lora_delta_into(slot, x_f32, rows, scratch, stream)?;
    let n = (rows * slot.out_dim) as i32;
    check_rc("barbatos_cuda_vec_add_f32(lora_delta)", unsafe {
        ffi::barbatos_cuda_vec_add_f32(
            out_inout,
            f32p(&scratch.lora_delta_tmp),
            out_inout,
            n,
            stream.raw(),
        )
    })
}

/// Add a strided sub-slice `[col_off .. col_off + slice_dim]` of each row from
/// `src_f32 [rows, src_stride]` onto `dst_inout [rows, dst_stride]` at `dst_col_off`.
#[allow(clippy::too_many_arguments)]
fn add_strided_f32_rows(
    src_f32: *const f32,
    src_stride: usize,
    src_col_off: usize,
    dst_inout: *mut f32,
    dst_stride: usize,
    dst_col_off: usize,
    slice_dim: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || slice_dim == 0 {
        return Ok(());
    }
    if rows == 1
        || (src_stride == slice_dim
            && dst_stride == slice_dim
            && src_col_off == 0
            && dst_col_off == 0)
    {
        let sp = unsafe { src_f32.add(src_col_off) };
        let dp = unsafe { dst_inout.add(dst_col_off) };
        return check_rc("barbatos_cuda_vec_add_f32(strided_1row)", unsafe {
            ffi::barbatos_cuda_vec_add_f32(dp, sp, dp, (rows * slice_dim) as i32, stream.raw())
        });
    }
    for r in 0..rows {
        let sp = unsafe { src_f32.add(r * src_stride + src_col_off) };
        let dp = unsafe { dst_inout.add(r * dst_stride + dst_col_off) };
        check_rc("barbatos_cuda_vec_add_f32(strided_row)", unsafe {
            ffi::barbatos_cuda_vec_add_f32(dp, sp, dp, slice_dim as i32, stream.raw())
        })?;
    }
    Ok(())
}

fn convert_bf16_to_f32(
    in_bf16: *const u16,
    out_f32: *mut f32,
    elems: usize,
    stream: &CudaStream,
) -> Result<()> {
    if elems == 0 {
        return Ok(());
    }
    check_rc("barbatos_glimmer_bf16_to_f32", unsafe {
        ffi::barbatos_glimmer_bf16_to_f32(in_bf16, out_f32, elems as i64, stream.raw())
    })
}

// ---------------------------------------------------------------------------
// Native Blackwell cublasLt NVFP4 W4A4 dispatch
// ---------------------------------------------------------------------------

/// Quantize `x_f32 [rows, k]` into the shared cublasLt activation scratch
/// (`lt_act_codes` / `lt_act_scales` / `lt_gscale_dev`). Zero host sync.
fn lt_quant_f32(
    scratch: &mut GlimmerScratch,
    x_f32: *const f32,
    rows: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let codes_need = lt_act_codes_bytes(rows, k);
    let scales_need = lt_act_scales_bytes(rows, k);
    if codes_need > scratch.lt_act_codes.bytes() as u64
        || scales_need > scratch.lt_act_scales.bytes() as u64
    {
        bail!(
            "glimmer cublasLt activation quant scratch too small for rows={rows}, k={k} \
             (codes {codes_need}/{}, scales {scales_need}/{})",
            scratch.lt_act_codes.bytes(),
            scratch.lt_act_scales.bytes()
        );
    }
    check_rc(
        "barbatos_glimmer_lt_quant_f32",
        unsafe {
            ffi::barbatos_glimmer_lt_quant_f32(
                x_f32,
                scratch.lt_act_codes.as_mut_ptr() as *mut u8,
                scratch.lt_act_scales.as_mut_ptr() as *mut u8,
                scratch.lt_gscale_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                k as i32,
                stream.raw(),
            )
        },
    )
}

/// Fused SwiGLU + direct NVFP4 quantize from the BF16 GateUp GEMM output.
/// Fused RMSNorm + cublasLt NVFP4 activation quantization.
/// When `static_a_gscale > 0.0`, runs as a single 1-pass kernel (zero `x_norm`
/// global write/read, zero amax pass, zero memset). When `<= 0.0`, fuses
/// RMSNorm + amax into `scratch.x_norm` then quantizes.
fn lt_rmsnorm_quant_f32(
    scratch: &mut GlimmerScratch,
    norm_w_f32: *const f32,
    eps: f32,
    static_a_gscale: f32,
    rows: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let codes_need = lt_act_codes_bytes(rows, k);
    let scales_need = lt_act_scales_bytes(rows, k);
    if codes_need > scratch.lt_act_codes.bytes() as u64
        || scales_need > scratch.lt_act_scales.bytes() as u64
    {
        bail!(
            "glimmer cublasLt rmsnorm_quant scratch too small for rows={rows}, k={k} \
             (codes {codes_need}/{}, scales {scales_need}/{})",
            scratch.lt_act_codes.bytes(),
            scratch.lt_act_scales.bytes()
        );
    }
    let x_ptr = f32p(&scratch.x);
    let x_norm_opt = if static_a_gscale > 0.0 {
        std::ptr::null_mut()
    } else {
        f32m(&mut scratch.x_norm)
    };
    check_rc(
        "barbatos_glimmer_lt_rmsnorm_quant_f32",
        unsafe {
            ffi::barbatos_glimmer_lt_rmsnorm_quant_f32(
                x_ptr,
                norm_w_f32,
                eps,
                static_a_gscale,
                x_norm_opt,
                scratch.lt_act_codes.as_mut_ptr() as *mut u8,
                scratch.lt_act_scales.as_mut_ptr() as *mut u8,
                scratch.lt_gscale_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                k as i32,
                stream.raw(),
            )
        },
    )
}

/// Fused BF16 post-ablate + post-RMSNorm + in-place residual add + next
/// sublayer RMSNorm + cublasLt NVFP4 quantize in ONE SMEM pass.
#[allow(clippy::too_many_arguments)]
fn lt_post_add_rmsnorm_quant_bf16(
    sublayer_bf16: *const c_void,
    post_norm_w: *const f32,
    ablate_v: Option<*const f32>,
    ablate_s: Option<*const f32>,
    ablate_rank: usize,
    post_eps: f32,
    next_norm_w: *const f32,
    next_eps: f32,
    static_next_gscale: f32,
    scratch: &mut GlimmerScratch,
    rows: usize,
    k: usize,
    stream: &CudaStream,
) -> Result<()> {
    let codes_need = lt_act_codes_bytes(rows, k);
    let scales_need = lt_act_scales_bytes(rows, k);
    if codes_need > scratch.lt_act_codes.bytes() as u64
        || scales_need > scratch.lt_act_scales.bytes() as u64
    {
        bail!(
            "glimmer cublasLt fused post_add+rmsnorm_quant scratch too small for rows={rows}, k={k}"
        );
    }
    let v_ptr: *const f32 = ablate_v.unwrap_or(std::ptr::null());
    let s_ptr: *const f32 = ablate_s.unwrap_or(std::ptr::null());
    let x_mut = f32m(&mut scratch.x);
    let x_norm_opt = if static_next_gscale > 0.0 {
        std::ptr::null_mut()
    } else {
        f32m(&mut scratch.x_norm)
    };
    check_rc(
        "barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16",
        unsafe {
            ffi::barbatos_glimmer_lt_post_add_rmsnorm_quant_bf16(
                sublayer_bf16,
                post_norm_w,
                v_ptr,
                s_ptr,
                ablate_rank as i32,
                post_eps,
                x_mut,
                next_norm_w,
                next_eps,
                static_next_gscale,
                x_norm_opt,
                scratch.lt_act_codes.as_mut_ptr() as *mut u8,
                scratch.lt_act_scales.as_mut_ptr() as *mut u8,
                scratch.lt_gscale_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                k as i32,
                stream.raw(),
            )
        },
    )
}

/// Fused SwiGLU on BF16 `[rows, 2*n_ff]` + direct NVFP4 quantize.
/// When `static_a_gscale > 0.0`, executes in a single pass reading GateUp BF16 once.
fn lt_swiglu_quant_bf16_ex(
    scratch: &mut GlimmerScratch,
    gate_up_bf16: *const c_void,
    static_a_gscale: f32,
    rows: usize,
    n_ff: usize,
    stream: &CudaStream,
) -> Result<()> {
    let codes_need = lt_act_codes_bytes(rows, n_ff);
    let scales_need = lt_act_scales_bytes(rows, n_ff);
    if codes_need > scratch.lt_act_codes.bytes() as u64
        || scales_need > scratch.lt_act_scales.bytes() as u64
    {
        bail!(
            "glimmer cublasLt swiglu_quant scratch too small for rows={rows}, n_ff={n_ff}"
        );
    }
    check_rc(
        "barbatos_glimmer_lt_swiglu_quant_bf16_ex",
        unsafe {
            ffi::barbatos_glimmer_lt_swiglu_quant_bf16_ex(
                gate_up_bf16,
                static_a_gscale,
                scratch.lt_act_codes.as_mut_ptr() as *mut u8,
                scratch.lt_act_scales.as_mut_ptr() as *mut u8,
                scratch.lt_gscale_dev.as_mut_ptr() as *mut f32,
                rows as i32,
                n_ff as i32,
                stream.raw(),
            )
        },
    )
}

/// On Blackwell SM 12.0 NVFP4, cuBLASLt's fastest native Tensor Core N-tile
/// activates at `M = 64` (23% faster on QKVGate, 12% on GateUp, 22% on Down vs
/// `M = 13`, while avoiding non-multiple-of-16 pad/unpad copies). Because our
/// activation quantizers already zero padded scales up to `round_up(rows, 128)`
/// and scratch outputs hold `cap_rows >= 64` rows, launching with `M = 64`
/// directly into scratch computes rows `0..rows` bit-identically with zero
/// extra copies or VRAM. Rows `1..=4` keep exact `M` so the SM 12.0 low-M GEMV
/// (`M <= 2`) and narrow `OProj` (`M = 4`) stay on their fastest path.
#[inline]
fn lt_padded_rows(rows: usize, cap_rows: usize) -> usize {
    if (5..64).contains(&rows) && cap_rows >= 64 {
        64
    } else {
        rows
    }
}

/// Pre-quantized NVFP4 GEMM with BF16 output (fused QKVG / O / GateUp / Down).
#[allow(clippy::too_many_arguments)]
fn lt_gemm_prequant_bf16(
    weights: &GlimmerWeights,
    w: &GlimmerLtWeight,
    scratch: &GlimmerScratch,
    out_bf16: *mut c_void,
    rows: usize,
    expect_out: usize,
    expect_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let Some(ctx) = weights.lt_ctx.as_ref() else {
        bail!("glimmer cublasLt gemm_bf16 called without a context");
    };
    if w.out_dim != expect_out || w.in_dim != expect_in {
        bail!(
            "glimmer cublasLt gemm_bf16 shape mismatch: weight {}x{}, expected {}x{}",
            w.out_dim,
            w.in_dim,
            expect_out,
            expect_in
        );
    }
    check_rc(
        "barbatos_glimmer_lt_gemm_prequant_bf16",
        unsafe {
            ffi::barbatos_glimmer_lt_gemm_prequant_bf16(
                ctx.raw_ctx(),
                w.codes.as_ptr() as *const u8,
                w.scales.as_ptr() as *const u8,
                w.gscale,
                scratch.lt_act_codes.as_ptr() as *const u8,
                scratch.lt_act_scales.as_ptr() as *const u8,
                scratch.lt_gscale_dev.as_ptr() as *const f32,
                out_bf16,
                scratch.lt_alpha_dev.as_ptr() as *mut f32,
                rows as i32,
                w.out_dim as i32,
                w.in_dim as i32,
                stream.raw(),
            )
        },
    )
}

/// Pre-quantized NVFP4 GEMM with FP32 output (LM head).
#[allow(clippy::too_many_arguments)]
fn lt_gemm_prequant_f32(
    weights: &GlimmerWeights,
    w: &GlimmerLtWeight,
    scratch: &GlimmerScratch,
    out_f32: *mut f32,
    rows: usize,
    expect_out: usize,
    expect_in: usize,
    stream: &CudaStream,
) -> Result<()> {
    let Some(ctx) = weights.lt_ctx.as_ref() else {
        bail!("glimmer cublasLt gemm_f32 called without a context");
    };
    if w.out_dim != expect_out || w.in_dim != expect_in {
        bail!(
            "glimmer cublasLt gemm_f32 shape mismatch: weight {}x{}, expected {}x{}",
            w.out_dim,
            w.in_dim,
            expect_out,
            expect_in
        );
    }
    check_rc(
        "barbatos_glimmer_lt_gemm_prequant_f32",
        unsafe {
            ffi::barbatos_glimmer_lt_gemm_prequant_f32(
                ctx.raw_ctx(),
                w.codes.as_ptr() as *const u8,
                w.scales.as_ptr() as *const u8,
                w.gscale,
                scratch.lt_act_codes.as_ptr() as *const u8,
                scratch.lt_act_scales.as_ptr() as *const u8,
                scratch.lt_gscale_dev.as_ptr() as *const f32,
                out_f32,
                scratch.lt_alpha_dev.as_ptr() as *mut f32,
                rows as i32,
                w.out_dim as i32,
                w.in_dim as i32,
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
    overlay: Option<&DenseOverlayHandle>,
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
    }

    if let Some(ov) = overlay {
        let x_in = f32p(&scratch.x_norm);
        if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::QkvgProj) {
            if slot.scale != 0.0 {
                compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                let qkvg_dim = q_dim + 2 * kv_dim + q_dim;
                let d_ptr = f32p(&scratch.lora_delta_tmp);
                add_strided_f32_rows(
                    d_ptr,
                    qkvg_dim,
                    0,
                    f32m(&mut scratch.q),
                    q_dim,
                    0,
                    q_dim,
                    rows,
                    stream,
                )?;
                add_strided_f32_rows(
                    d_ptr,
                    qkvg_dim,
                    q_dim,
                    f32m(&mut scratch.k),
                    kv_dim,
                    0,
                    kv_dim,
                    rows,
                    stream,
                )?;
                add_strided_f32_rows(
                    d_ptr,
                    qkvg_dim,
                    q_dim + kv_dim,
                    f32m(&mut scratch.v),
                    kv_dim,
                    0,
                    kv_dim,
                    rows,
                    stream,
                )?;
                add_strided_f32_rows(
                    d_ptr,
                    qkvg_dim,
                    q_dim + 2 * kv_dim,
                    f32m(&mut scratch.attn_gate),
                    q_dim,
                    0,
                    q_dim,
                    rows,
                    stream,
                )?;
            }
        }
        if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::QProj) {
            add_lora_delta_to(slot, x_in, f32m(&mut scratch.q), rows, scratch, stream)?;
        }
        if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::KProj) {
            add_lora_delta_to(slot, x_in, f32m(&mut scratch.k), rows, scratch, stream)?;
        }
        if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::VProj) {
            add_lora_delta_to(slot, x_in, f32m(&mut scratch.v), rows, scratch, stream)?;
        }
        if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::AttnGateProj) {
            add_lora_delta_to(
                slot,
                x_in,
                f32m(&mut scratch.attn_gate),
                rows,
                scratch,
                stream,
            )?;
        }
    }
    Ok(())
}

/// True when native Blackwell Tensor Core FlashAttention-2 prefill is enabled
/// (`BARBATOS_GLIMMER_FA2_PREFILL`, default ON).
fn fa2_prefill_enabled_by_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        super::weights::parse_bool_env_var(
            std::env::var("BARBATOS_GLIMMER_FA2_PREFILL").ok().as_deref(),
            true,
        )
    })
}

/// One contiguous slice of a batch dispatched to either Blackwell Tensor Core
/// FlashAttention-2 (`Fa2`) or Split-K/standard GQA (`Scalar`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttnBatchRun {
    Fa2 {
        row_offset: usize,
        len: usize,
        slot_id: usize,
        pos_start: i32,
    },
    Scalar {
        row_offset: usize,
        len: usize,
    },
}

/// Partition `(slot_ids, positions)` into mixed FA2 / Scalar attention runs.
/// Returns `None` when the batch has NO contiguous prefill chunk `>= 64` rows
/// (e.g. pure decode batches, keeping CUDA Graph capture single-launch and
/// zero-allocation). When ANY contiguous single-slot prefill run `>= 64` rows
/// is present (even alongside active decode rows!), every `>= 64` run runs on
/// Blackwell Tensor Core FA2 while short decode runs use Split-K GQA.
fn plan_fa2_runs(slot_ids: &[i32], positions: &[i32]) -> Option<Vec<AttnBatchRun>> {
    const FA2_MIN_Q_LEN: usize = 16;
    let n = slot_ids.len();
    if n < FA2_MIN_Q_LEN || n != positions.len() || !fa2_prefill_enabled_by_env() {
        return None;
    }
    let mut runs: Vec<AttnBatchRun> = Vec::new();
    let mut has_fa2 = false;
    let mut scalar_start: Option<usize> = None;
    let mut i = 0usize;
    while i < n {
        let s0 = slot_ids[i];
        let p0 = positions[i];
        let mut j = i + 1;
        if s0 >= 0 && p0 >= 0 {
            while j < n && slot_ids[j] == s0 && positions[j] == p0 + (j - i) as i32 {
                j += 1;
            }
        }
        let run_len = j - i;
        if run_len >= FA2_MIN_Q_LEN && s0 >= 0 && p0 >= 0 {
            if let Some(st) = scalar_start.take() {
                runs.push(AttnBatchRun::Scalar {
                    row_offset: st,
                    len: i - st,
                });
            }
            runs.push(AttnBatchRun::Fa2 {
                row_offset: i,
                len: run_len,
                slot_id: s0 as usize,
                pos_start: p0,
            });
            has_fa2 = true;
        } else if scalar_start.is_none() {
            scalar_start = Some(i);
        }
        i = j;
    }
    if let Some(st) = scalar_start {
        runs.push(AttnBatchRun::Scalar {
            row_offset: st,
            len: n - st,
        });
    }
    if has_fa2 { Some(runs) } else { None }
}

/// Dispatch Split-K or standard GQA on `rows` rows starting at `row_offset`.
fn gqa_attention_scalar_slice(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    row_offset: usize,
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
    let q_stride = geom.q_dim();
    let q_ptr = unsafe { f32p(&scratch.q).add(row_offset * q_stride) };
    let gate_ptr = unsafe { f32p(&scratch.attn_gate).add(row_offset * q_stride) };
    let out_ptr = unsafe { f32m(&mut scratch.attn_out).add(row_offset * q_stride) };
    let slot_ptr = unsafe { i32p(&scratch.slot_ids_dev).add(row_offset) };
    let pos_ptr = unsafe { i32p(&scratch.positions_dev).add(row_offset) };

    if weights.splitk_gqa {
        let splits = GLIMMER_GQA_MAX_SPLITS;
        let need = gqa_splitk_scratch_bytes(rows, geom.n_head, splits);
        if need > scratch.gqa_splitk_scratch.bytes() as u64 {
            bail!(
                "glimmer Split-K GQA scratch {need} B exceeds preallocated {} B (rows={rows})",
                scratch.gqa_splitk_scratch.bytes()
            );
        }
        check_rc(
            "barbatos_glimmer_gqa_attn_gate_splitk_f32",
            unsafe {
                ffi::barbatos_glimmer_gqa_attn_gate_splitk_f32(
                    q_ptr,
                    gate_ptr,
                    slot_ptr,
                    pos_ptr,
                    k_ptrs,
                    v_ptrs,
                    out_ptr,
                    rows as i32,
                    geom.n_head as i32,
                    geom.n_head_kv as i32,
                    geom.head_dim as i32,
                    geom.attn_scale(),
                    is_swa,
                    geom.sliding_window as i32,
                    kv_cap,
                    kv_nvfp4,
                    cvoidm(&mut scratch.gqa_splitk_scratch),
                    splits as i32,
                    stream.raw(),
                )
            },
        )
    } else {
        check_rc(
            "barbatos_glimmer_gqa_attn_gate_f32",
            unsafe {
                ffi::barbatos_glimmer_gqa_attn_gate_f32(
                    q_ptr,
                    gate_ptr,
                    slot_ptr,
                    pos_ptr,
                    k_ptrs,
                    v_ptrs,
                    out_ptr,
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
        )
    }
}

/// Gated GQA attention: `scratch.q` / `scratch.attn_gate` -> `scratch.attn_out`.
///
/// Uses native Blackwell Tensor Core FlashAttention-2 on every contiguous
/// prefill chunk >= 64 rows (including mixed decode+prefill batches!),
/// FlashDecoding Split-K on decode rows, and standard GQA otherwise.
fn gqa_attention(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    fa2_runs: Option<&[AttnBatchRun]>,
    fa2_verify_run_len: Option<usize>,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let layer = lw.layer;
    let is_swa = kv_pool.is_swa_layer(layer);
    let kv_cap = kv_pool.kv_cap_for(layer);
    let kv_nvfp4 = i32::from(kv_pool.kv_nvfp4);

    if let Some(runs) = fa2_runs {
        if geom.head_dim == 128 && geom.n_head == 16 * geom.n_head_kv {
            let q_stride = geom.q_dim();
            for &run in runs {
                match run {
                    AttnBatchRun::Fa2 {
                        row_offset,
                        len,
                        slot_id,
                        pos_start,
                    } => {
                        let k_slot = kv_pool.slot_k_ptr(layer, slot_id);
                        let v_slot = kv_pool.slot_v_ptr(layer, slot_id);
                        if !k_slot.is_null() && !v_slot.is_null() {
                            let q_ptr = unsafe { f32p(&scratch.q).add(row_offset * q_stride) };
                            let gate_ptr =
                                unsafe { f32p(&scratch.attn_gate).add(row_offset * q_stride) };
                            let out_ptr =
                                unsafe { f32m(&mut scratch.attn_out).add(row_offset * q_stride) };
                            // Reuse preallocated gqa_splitk_scratch for parallel 3D split-K FA2
                            // on short/medium prefill tails (len <= 512) to saturate all 188 SMs.
                            const FA2_PARTIAL_FLOATS: usize = 136;
                            let bytes_per_split = len * geom.n_head * FA2_PARTIAL_FLOATS * 4;
                            let max_splits = if len <= 512 && bytes_per_split > 0 {
                                (scratch.gqa_splitk_scratch.bytes() / bytes_per_split).min(32)
                            } else {
                                1
                            };
                            if max_splits >= 2 {
                                check_rc(
                                    "barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32",
                                    unsafe {
                                        ffi::barbatos_glimmer_fa2_prefill_slot_splitk_gate_f32(
                                            q_ptr,
                                            gate_ptr,
                                            slot_id as i32,
                                            pos_start,
                                            k_slot,
                                            v_slot,
                                            out_ptr,
                                            len as i32,
                                            geom.n_head as i32,
                                            geom.n_head_kv as i32,
                                            geom.head_dim as i32,
                                            geom.attn_scale(),
                                            is_swa,
                                            geom.sliding_window as i32,
                                            kv_cap,
                                            kv_nvfp4,
                                            scratch.gqa_splitk_scratch.as_mut_ptr(),
                                            max_splits as i32,
                                            stream.raw(),
                                        )
                                    },
                                )?;
                            } else {
                                check_rc(
                                    "barbatos_glimmer_fa2_prefill_slot_gate_f32",
                                    unsafe {
                                        ffi::barbatos_glimmer_fa2_prefill_slot_gate_f32(
                                            q_ptr,
                                            gate_ptr,
                                            slot_id as i32,
                                            pos_start,
                                            k_slot,
                                            v_slot,
                                            out_ptr,
                                            len as i32,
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
                            }
                        } else {
                            gqa_attention_scalar_slice(
                                weights, kv_pool, lw, scratch, row_offset, len, stream,
                            )?;
                        }
                    }
                    AttnBatchRun::Scalar { row_offset, len } => {
                        gqa_attention_scalar_slice(
                            weights, kv_pool, lw, scratch, row_offset, len, stream,
                        )?;
                    }
                }
            }
            return Ok(());
        }
    }

    if let Some(run_len) = fa2_verify_run_len {
        if run_len > 0
            && rows % run_len == 0
            && geom.head_dim == 128
            && geom.n_head == 16 * geom.n_head_kv
        {
            let k_ptrs = kv_pool.slot_k_ptrs(layer);
            let v_ptrs = kv_pool.slot_v_ptrs(layer);
            if !k_ptrs.is_null() && !v_ptrs.is_null() {
                const FA2_PARTIAL_FLOATS: usize = 136;
                let bytes_per_split = rows * geom.n_head * FA2_PARTIAL_FLOATS * 4;
                let max_splits = if bytes_per_split > 0 {
                    (scratch.gqa_splitk_scratch.bytes() / bytes_per_split)
                        .min(128)
                        .max(1)
                } else {
                    1
                };
                let n_runs = rows / run_len;
                return check_rc(
                    "barbatos_glimmer_fa2_verify_splitk_gate_f32",
                    unsafe {
                        ffi::barbatos_glimmer_fa2_verify_splitk_gate_f32(
                            f32p(&scratch.q),
                            f32p(&scratch.attn_gate),
                            i32p(&scratch.slot_ids_dev),
                            i32p(&scratch.positions_dev),
                            k_ptrs,
                            v_ptrs,
                            f32m(&mut scratch.attn_out),
                            n_runs as i32,
                            run_len as i32,
                            geom.n_head as i32,
                            geom.n_head_kv as i32,
                            geom.head_dim as i32,
                            geom.attn_scale(),
                            is_swa,
                            geom.sliding_window as i32,
                            kv_cap,
                            kv_nvfp4,
                            scratch.gqa_splitk_scratch.as_mut_ptr(),
                            max_splits as i32,
                            stream.raw(),
                        )
                    },
                );
            }
        }
    }

    gqa_attention_scalar_slice(weights, kv_pool, lw, scratch, 0, rows, stream)
}

/// QK-norm + RoPE + KV cache write, then gated GQA into `scratch.attn_out`.
fn attention(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    fa2_runs: Option<&[AttnBatchRun]>,
    fa2_verify_run_len: Option<usize>,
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

    gqa_attention(weights, kv_pool, lw, scratch, rows, fa2_runs, fa2_verify_run_len, stream)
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

/// Fused `post_ablate_rmsnorm_add` reading the sublayer output as BF16 (from a
/// cublasLt O_proj / Down GEMM), writing the residual add into `scratch.x`.
fn post_norm_add_bf16(
    sublayer_out_bf16: *const u16,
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
        "barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32",
        unsafe {
            ffi::barbatos_glimmer_post_ablate_rmsnorm_add_bf16_in_f32(
                sublayer_out_bf16,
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

/// Native cublasLt attention sublayer:
/// fused QKVG GEMM (BF16) -> optional LoRA delta -> split_qkvg (QK-norm + RoPE + KV write) ->
/// gated GQA -> O_proj GEMM (BF16) -> optional LoRA delta -> post-ablate/post-norm/add.
/// Returns `true` when `lt_act` already holds the quantized input for the FFN sublayer.
#[allow(clippy::too_many_arguments)]
fn attn_sublayer_lt(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    prequantized_input: bool,
    fuse_next_ffn_quant: bool,
    fa2_runs: Option<&[AttnBatchRun]>,
    fa2_verify_run_len: Option<usize>,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<bool> {
    let geom = &weights.geometry;
    let layer = lw.layer;
    let (Some(lt_qkvg), Some(lt_o)) = (lw.lt_qkvg.as_ref(), lw.lt_o.as_ref()) else {
        bail!("glimmer layer {layer}: cublasLt attention weights missing");
    };
    let is_swa = kv_pool.is_swa_layer(layer);
    let kv_cap = kv_pool.kv_cap_for(layer);
    let kv_nvfp4 = i32::from(kv_pool.kv_nvfp4);
    let k_ptrs = kv_pool.slot_k_ptrs(layer);
    let v_ptrs = kv_pool.slot_v_ptrs(layer);
    if k_ptrs.is_null() || v_ptrs.is_null() {
        bail!("glimmer forward: layer {layer} has no KV pointer table");
    }

    // 1. Fused attn_norm + cublasLt NVFP4 activation quantize for QKVG
    //    (skipped when the previous layer's fused Down post-add already populated it).
    if !prequantized_input {
        lt_rmsnorm_quant_f32(
            scratch,
            f32p(&lw.attn_norm),
            geom.rms_norm_eps,
            0.0,
            rows,
            geom.n_embd,
            stream,
        )?;
    }

    // 2. ONE GEMM for Q, K, V and attn_gate -> BF16 [rows, 8704].
    let qkvg_out = scratch.lt_qkvg_bf16.as_mut_ptr();
    let lt_rows = lt_padded_rows(rows, scratch.max_rows);
    lt_gemm_prequant_bf16(
        weights,
        lt_qkvg,
        scratch,
        qkvg_out,
        lt_rows,
        geom.qkvg_dim(),
        geom.n_embd,
        stream,
    )?;

    // 3. Split + QK-norm + RoPE + KV write (with optional FP32 LoRA delta on QKVG).
    let has_qkvg_lora = layer_has_active_lora(
        overlay,
        layer,
        &[
            DenseLoraTarget::QkvgProj,
            DenseLoraTarget::QProj,
            DenseLoraTarget::KProj,
            DenseLoraTarget::VProj,
            DenseLoraTarget::AttnGateProj,
        ],
    );
    if has_qkvg_lora {
        let ov = overlay.expect("checked active");
        let qkvg_dim = geom.qkvg_dim();
        scratch.ensure_ffn_split_fallback()?;
        let qkvg_f32 = scratch.ffn_split_fallback.as_mut().unwrap().as_mut_ptr() as *mut f32;
        convert_bf16_to_f32(
            scratch.lt_qkvg_bf16.as_ptr() as *const u16,
            qkvg_f32,
            rows * qkvg_dim,
            stream,
        )?;
        let x_in = f32p(&scratch.x_norm);
        if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::QkvgProj) {
            add_lora_delta_to(slot, x_in, qkvg_f32, rows, scratch, stream)?;
        }
        let q_dim = geom.q_dim();
        let kv_dim = geom.kv_dim();
        if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::QProj) {
            if slot.scale != 0.0 {
                compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                add_strided_f32_rows(
                    f32p(&scratch.lora_delta_tmp),
                    q_dim,
                    0,
                    qkvg_f32,
                    qkvg_dim,
                    0,
                    q_dim,
                    rows,
                    stream,
                )?;
            }
        }
        if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::KProj) {
            if slot.scale != 0.0 {
                compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                add_strided_f32_rows(
                    f32p(&scratch.lora_delta_tmp),
                    kv_dim,
                    0,
                    qkvg_f32,
                    qkvg_dim,
                    q_dim,
                    kv_dim,
                    rows,
                    stream,
                )?;
            }
        }
        if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::VProj) {
            if slot.scale != 0.0 {
                compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                add_strided_f32_rows(
                    f32p(&scratch.lora_delta_tmp),
                    kv_dim,
                    0,
                    qkvg_f32,
                    qkvg_dim,
                    q_dim + kv_dim,
                    kv_dim,
                    rows,
                    stream,
                )?;
            }
        }
        if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::AttnGateProj) {
            if slot.scale != 0.0 {
                compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                add_strided_f32_rows(
                    f32p(&scratch.lora_delta_tmp),
                    q_dim,
                    0,
                    qkvg_f32,
                    qkvg_dim,
                    q_dim + 2 * kv_dim,
                    q_dim,
                    rows,
                    stream,
                )?;
            }
        }
        check_rc(
            "barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32",
            unsafe {
                ffi::barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_f32(
                    qkvg_f32 as *const f32,
                    f32m(&mut scratch.q),
                    f32m(&mut scratch.attn_gate),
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
    } else {
        let qkvg_in = scratch.lt_qkvg_bf16.as_ptr() as *const u16;
        check_rc(
            "barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16",
            unsafe {
                ffi::barbatos_glimmer_split_qkvg_qk_norm_rope_kv_write_bf16(
                    qkvg_in,
                    f32m(&mut scratch.q),
                    f32m(&mut scratch.attn_gate),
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
    }

    // 4. Gated GQA (Tensor Core FA2 prefill or device-indirect FA2 verify, Split-K fallback).
    gqa_attention(
        weights,
        kv_pool,
        lw,
        scratch,
        rows,
        fa2_runs,
        fa2_verify_run_len,
        stream,
    )?;

    // 5. Quantize attn_out -> ONE BF16 O_proj GEMM.
    let attn_out = f32p(&scratch.attn_out);
    lt_quant_f32(scratch, attn_out, rows, geom.q_dim(), stream)?;
    let o_out = scratch.lt_o_bf16.as_mut_ptr();
    lt_gemm_prequant_bf16(
        weights,
        lt_o,
        scratch,
        o_out,
        lt_rows,
        geom.n_embd,
        geom.q_dim(),
        stream,
    )?;

    // 6. Optional O_proj LoRA + fused post-ablate + post-norm + residual add.
    let norm_w = f32p(&lw.post_attn_norm);
    let rank = lw.attn_ablation_rank();
    let (av, as_) = match (&lw.ablate_attn, rank) {
        (Some(ab), r) if r > 0 => (
            Some(ab.v.as_ptr() as *const f32),
            Some(ab.s.as_ptr() as *const f32),
        ),
        _ => (None, None),
    };
    let has_o_lora = layer_has_active_lora(overlay, layer, &[DenseLoraTarget::OProj]);
    if has_o_lora {
        let ov = overlay.expect("checked active");
        let slot = ov.target_slot(layer, DenseLoraTarget::OProj).expect("checked active");
        convert_bf16_to_f32(
            scratch.lt_o_bf16.as_ptr() as *const u16,
            f32m(&mut scratch.o_out),
            rows * geom.n_embd,
            stream,
        )?;
        add_lora_delta_to(
            slot,
            f32p(&scratch.attn_out),
            f32m(&mut scratch.o_out),
            rows,
            scratch,
            stream,
        )?;
        post_norm_add(
            f32p(&scratch.o_out),
            norm_w,
            av,
            as_,
            rank,
            scratch,
            rows,
            geom.post_norm_eps,
            stream,
        )?;
        return Ok(false);
    }

    let sub = scratch.lt_o_bf16.as_ptr();
    if fuse_next_ffn_quant {
        // When an overlay is active, pass 0.0 static scale so `scratch.x_norm` is
        // populated in FP32 for any FFN LoRA projections in this layer.
        let gate_static = if weights.static_mlp_scale && overlay.is_none() {
            lw.ffn_gate_input_scale
        } else {
            0.0
        };
        lt_post_add_rmsnorm_quant_bf16(
            sub,
            norm_w,
            av,
            as_,
            rank,
            geom.post_norm_eps,
            f32p(&lw.ffn_norm),
            geom.rms_norm_eps,
            gate_static,
            scratch,
            rows,
            geom.n_embd,
            stream,
        )?;
        Ok(true)
    } else {
        post_norm_add_bf16(
            sub as *const u16,
            norm_w,
            av,
            as_,
            rank,
            scratch,
            rows,
            geom.post_norm_eps,
            stream,
        )?;
        Ok(false)
    }
}

/// Post-attention sublayer: `o_proj` (with optional LoRA delta) then fused post-norm + residual add.
fn attn_sublayer(
    weights: &GlimmerWeights,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<()> {
    let geom = &weights.geometry;
    let w_o = cvoidp(&lw.o_proj);
    let gs_o = lw.o_gscale;
    let in_o = f32p(&scratch.attn_out);
    let out_o = f32m(&mut scratch.o_out);
    gemm_nvfp4(w_o, gs_o, in_o, out_o, rows, geom.n_embd, geom.q_dim(), scratch, stream)?;
    if let Some(slot) = overlay.and_then(|ov| ov.target_slot(lw.layer, DenseLoraTarget::OProj)) {
        add_lora_delta_to(
            slot,
            f32p(&scratch.attn_out),
            f32m(&mut scratch.o_out),
            rows,
            scratch,
            stream,
        )?;
    }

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

/// FFN sublayer: `ffn_norm` -> gate/up (+ pre-activation LoRA, bypassing fused
/// `gate_up_swiglu` whenever `overlay` is active) -> SwiGLU -> `ffn_down` (+ LoRA) -> post-norm add.
fn ffn_sublayer(
    weights: &GlimmerWeights,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    overlay: Option<&DenseOverlayHandle>,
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

    let bypass_fused_swiglu = overlay.is_some_and(|ov| ov.id() != 0);
    if lw.gate_up.fused && !bypass_fused_swiglu {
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
        // Split fallback (also forced whenever `overlay_id != 0` so gate/up LoRA
        // deltas apply pre-activation): two GEMMs into `[2][max_rows][n_ff]`,
        // optional pre-activation LoRA deltas, then elementwise SwiGLU into `ffn_act`.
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
        if let Some(ov) = overlay {
            let x_in = f32p(&scratch.x_norm);
            if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::GateUpProj) {
                if slot.scale != 0.0 {
                    compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                    let d_ptr = f32p(&scratch.lora_delta_tmp);
                    add_strided_f32_rows(
                        d_ptr,
                        2 * n_ff,
                        0,
                        gate_ptr,
                        n_ff,
                        0,
                        n_ff,
                        rows,
                        stream,
                    )?;
                    add_strided_f32_rows(
                        d_ptr,
                        2 * n_ff,
                        n_ff,
                        up_ptr,
                        n_ff,
                        0,
                        n_ff,
                        rows,
                        stream,
                    )?;
                }
            }
            if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::FfnGateProj) {
                add_lora_delta_to(slot, x_in, gate_ptr, rows, scratch, stream)?;
            }
            if let Some(slot) = ov.target_slot(lw.layer, DenseLoraTarget::FfnUpProj) {
                add_lora_delta_to(slot, x_in, up_ptr, rows, scratch, stream)?;
            }
        }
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
    if let Some(slot) = overlay.and_then(|ov| ov.target_slot(lw.layer, DenseLoraTarget::FfnDown)) {
        add_lora_delta_to(
            slot,
            f32p(&scratch.ffn_act),
            f32m(&mut scratch.ffn_out),
            rows,
            scratch,
            stream,
        )?;
    }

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

/// Native cublasLt FFN sublayer:
/// `ffn_norm` -> quant -> ONE fused GateUp GEMM (BF16) -> optional pre-activation LoRA ->
/// fused SwiGLU + NVFP4 quantize -> ONE Down GEMM (BF16) -> optional LoRA -> post-ablate/norm/add.
#[allow(clippy::too_many_arguments)]
fn ffn_sublayer_lt(
    weights: &GlimmerWeights,
    lw: &GlimmerLayerWeights,
    scratch: &mut GlimmerScratch,
    rows: usize,
    prequantized_input: bool,
    next_layer_attn_norm: Option<*const f32>,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<bool> {
    let geom = &weights.geometry;
    let n_embd = geom.n_embd;
    let n_ff = geom.n_ff;
    let layer = lw.layer;
    let (Some(lt_gate_up), Some(lt_down)) = (lw.lt_gate_up.as_ref(), lw.lt_down.as_ref()) else {
        bail!("glimmer layer {layer}: cublasLt MLP weights missing");
    };

    // 1. Fused ffn_norm + NVFP4 quantize (skipped if attn post-add already populated it).
    if !prequantized_input {
        let gate_static = if weights.static_mlp_scale && overlay.is_none() {
            lw.ffn_gate_input_scale
        } else {
            0.0
        };
        lt_rmsnorm_quant_f32(
            scratch,
            f32p(&lw.ffn_norm),
            geom.rms_norm_eps,
            gate_static,
            rows,
            n_embd,
            stream,
        )?;
    }

    // 2. ONE GEMM for both gate and up -> BF16 [rows, 39936].
    let gu_out = scratch.lt_gate_up_bf16.as_mut_ptr();
    let lt_rows = lt_padded_rows(rows, scratch.max_rows);
    lt_gemm_prequant_bf16(
        weights,
        lt_gate_up,
        scratch,
        gu_out,
        lt_rows,
        geom.gate_up_dim(),
        n_embd,
        stream,
    )?;

    // 3. Optional pre-activation GateUp LoRA + SwiGLU + direct NVFP4 quantize.
    let has_gu_lora = layer_has_active_lora(
        overlay,
        layer,
        &[
            DenseLoraTarget::GateUpProj,
            DenseLoraTarget::FfnGateProj,
            DenseLoraTarget::FfnUpProj,
        ],
    );
    let has_down_lora = layer_has_active_lora(overlay, layer, &[DenseLoraTarget::FfnDown]);
    if has_gu_lora || has_down_lora {
        let gu_dim = geom.gate_up_dim();
        scratch.ensure_ffn_split_fallback()?;
        let gu_f32 = scratch.ffn_split_fallback.as_mut().unwrap().as_mut_ptr() as *mut f32;
        convert_bf16_to_f32(
            scratch.lt_gate_up_bf16.as_ptr() as *const u16,
            gu_f32,
            rows * gu_dim,
            stream,
        )?;
        if has_gu_lora {
            let ov = overlay.expect("checked active");
            let x_in = f32p(&scratch.x_norm);
            if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::GateUpProj) {
                add_lora_delta_to(slot, x_in, gu_f32, rows, scratch, stream)?;
            }
            if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::FfnGateProj) {
                if slot.scale != 0.0 {
                    compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                    add_strided_f32_rows(
                        f32p(&scratch.lora_delta_tmp),
                        n_ff,
                        0,
                        gu_f32,
                        gu_dim,
                        0,
                        n_ff,
                        rows,
                        stream,
                    )?;
                }
            }
            if let Some(slot) = ov.target_slot(layer, DenseLoraTarget::FfnUpProj) {
                if slot.scale != 0.0 {
                    compute_lora_delta_into(slot, x_in, rows, scratch, stream)?;
                    add_strided_f32_rows(
                        f32p(&scratch.lora_delta_tmp),
                        n_ff,
                        0,
                        gu_f32,
                        gu_dim,
                        n_ff,
                        n_ff,
                        rows,
                        stream,
                    )?;
                }
            }
        }
        // Quantize FP32 GateUp -> SwiGLU NVFP4 activations for `lt_down`.
        let codes_need = lt_act_codes_bytes(rows, n_ff);
        let scales_need = lt_act_scales_bytes(rows, n_ff);
        if codes_need > scratch.lt_act_codes.bytes() as u64
            || scales_need > scratch.lt_act_scales.bytes() as u64
        {
            bail!(
                "glimmer cublasLt swiglu_quant_f32 scratch too small for rows={rows}, n_ff={n_ff}"
            );
        }
        check_rc(
            "barbatos_glimmer_lt_swiglu_quant_f32",
            unsafe {
                ffi::barbatos_glimmer_lt_swiglu_quant_f32(
                    gu_f32 as *const f32,
                    scratch.lt_act_codes.as_mut_ptr() as *mut u8,
                    scratch.lt_act_scales.as_mut_ptr() as *mut u8,
                    scratch.lt_gscale_dev.as_mut_ptr() as *mut f32,
                    rows as i32,
                    n_ff as i32,
                    stream.raw(),
                )
            },
        )?;
        // If `ffn_down` has an active LoRA, also populate FP32 `scratch.ffn_act`.
        if has_down_lora {
            if rows == 1 {
                let gate_p = gu_f32 as *const f32;
                let up_p = unsafe { gate_p.add(n_ff) };
                check_rc("barbatos_qwen4_nvfp4_dense_swiglu_f32(lt_1row)", unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        gate_p,
                        up_p,
                        f32m(&mut scratch.ffn_act),
                        n_ff as i32,
                        stream.raw(),
                    )
                })?;
            } else {
                let row_bytes = n_ff * std::mem::size_of::<f32>();
                let gate_dst = scratch.ffn_act.as_mut_ptr() as *mut u8;
                let up_dst = scratch.lora_delta_tmp.as_mut_ptr() as *mut u8;
                let gu_src = gu_f32 as *const u8;
                for r in 0..rows {
                    let src_base = r * gu_dim * std::mem::size_of::<f32>();
                    let dst_off = r * row_bytes;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            gate_dst.add(dst_off) as *mut c_void,
                            gu_src.add(src_base) as *const c_void,
                            row_bytes,
                            stream.raw(),
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            up_dst.add(dst_off) as *mut c_void,
                            gu_src.add(src_base + row_bytes) as *const c_void,
                            row_bytes,
                            stream.raw(),
                        )
                    })?;
                }
                check_rc("barbatos_qwen4_nvfp4_dense_swiglu_f32(lt_multi)", unsafe {
                    ffi::barbatos_qwen4_nvfp4_dense_swiglu_f32(
                        f32p(&scratch.ffn_act),
                        f32p(&scratch.lora_delta_tmp),
                        f32m(&mut scratch.ffn_act),
                        (rows * n_ff) as i32,
                        stream.raw(),
                    )
                })?;
            }
        }
    } else {
        let down_static = if weights.static_mlp_scale {
            lw.ffn_down_input_scale
        } else {
            0.0
        };
        let gu_in = scratch.lt_gate_up_bf16.as_ptr();
        lt_swiglu_quant_bf16_ex(scratch, gu_in, down_static, rows, n_ff, stream)?;
    }

    // 4. ONE Down GEMM with BF16 output.
    let d_out = scratch.lt_down_bf16.as_mut_ptr();
    lt_gemm_prequant_bf16(
        weights,
        lt_down,
        scratch,
        d_out,
        lt_rows,
        n_embd,
        n_ff,
        stream,
    )?;

    // 5. Optional FfnDown LoRA + fused post-ablate + post-norm + residual add.
    let norm_w = f32p(&lw.post_ffn_norm);
    let rank = lw.mlp_ablation_rank();
    let (av, as_) = match (&lw.ablate_mlp, rank) {
        (Some(ab), r) if r > 0 => (
            Some(ab.v.as_ptr() as *const f32),
            Some(ab.s.as_ptr() as *const f32),
        ),
        _ => (None, None),
    };
    if has_down_lora {
        let ov = overlay.expect("checked active");
        let slot = ov.target_slot(layer, DenseLoraTarget::FfnDown).expect("checked active");
        convert_bf16_to_f32(
            scratch.lt_down_bf16.as_ptr() as *const u16,
            f32m(&mut scratch.ffn_out),
            rows * n_embd,
            stream,
        )?;
        add_lora_delta_to(
            slot,
            f32p(&scratch.ffn_act),
            f32m(&mut scratch.ffn_out),
            rows,
            scratch,
            stream,
        )?;
        post_norm_add(
            f32p(&scratch.ffn_out),
            norm_w,
            av,
            as_,
            rank,
            scratch,
            rows,
            geom.post_norm_eps,
            stream,
        )?;
        return Ok(false);
    }

    let sub = scratch.lt_down_bf16.as_ptr();
    if let Some(next_norm) = next_layer_attn_norm {
        lt_post_add_rmsnorm_quant_bf16(
            sub,
            norm_w,
            av,
            as_,
            rank,
            geom.post_norm_eps,
            next_norm,
            geom.rms_norm_eps,
            0.0,
            scratch,
            rows,
            n_embd,
            stream,
        )?;
        Ok(true)
    } else {
        post_norm_add_bf16(
            sub as *const u16,
            norm_w,
            av,
            as_,
            rank,
            scratch,
            rows,
            geom.post_norm_eps,
            stream,
        )?;
        Ok(false)
    }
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

/// One full transformer layer. Returns `true` when `lt_act` already holds the
/// quantized input for `layer + 1`'s attention sublayer.
#[allow(clippy::too_many_arguments)]
fn layer_forward(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    layer: usize,
    rows: usize,
    attn_prequantized: bool,
    fa2_runs: Option<&[AttnBatchRun]>,
    fa2_verify_run_len: Option<usize>,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<bool> {
    let geom = &weights.geometry;
    let lw = &weights.layers[layer];
    let use_lt_attn = weights.lt_attn_ready(rows) && lw.has_lt_attn();
    let use_lt_mlp = weights.lt_mlp_ready(rows) && lw.has_lt_mlp();

    // 1-4. Attention sublayer (fused attn_norm+quant & fused post-add+ffn_norm_quant).
    let ffn_prequantized = if use_lt_attn {
        attn_sublayer_lt(
            weights,
            kv_pool,
            lw,
            scratch,
            rows,
            attn_prequantized,
            use_lt_mlp,
            fa2_runs,
            fa2_verify_run_len,
            overlay,
            stream,
        )?
    } else {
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
        qkvg_projection(lw, scratch, rows, overlay, stream)?;
        attention(weights, kv_pool, lw, scratch, rows, fa2_runs, fa2_verify_run_len, stream)?;
        attn_sublayer(weights, lw, scratch, rows, overlay, stream)?;
        false
    };

    // 5. FFN norm + fused gate/up/SwiGLU + down + post-ablate/norm/add.
    let next_attn_norm = if use_lt_mlp && layer + 1 < geom.n_layers {
        let next_lw = &weights.layers[layer + 1];
        if weights.lt_attn_ready(rows) && next_lw.has_lt_attn() {
            Some(f32p(&next_lw.attn_norm))
        } else {
            None
        }
    } else {
        None
    };
    let next_prequantized = if use_lt_mlp {
        ffn_sublayer_lt(
            weights,
            lw,
            scratch,
            rows,
            ffn_prequantized,
            next_attn_norm,
            overlay,
            stream,
        )?
    } else {
        ffn_sublayer(weights, lw, scratch, rows, overlay, stream)?;
        false
    };

    // 6. Optional DFlash-2 hidden tap (reads updated residual `scratch.x`).
    if let Some(k) = tap_index_for_layer(layer) {
        if scratch.tap_out.is_some() {
            copy_tap(scratch, k, rows, stream)?;
        }
    }
    Ok(next_prequantized)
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
    if n_sample > scratch.sizes.max_sample_rows {
        bail!(
            "glimmer head: n_sample {n_sample} exceeds max_sample_rows {}",
            scratch.sizes.max_sample_rows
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

    // LM head + softcap + sampling over the n_sample compacted rows.
    if weights.lt_head_ready(n_sample) {
        let Some(lt_head) = weights.lt_output.as_ref() else {
            bail!("glimmer head: cublasLt LM head weights missing");
        };
        let x_in = f32p(&scratch.x_norm);
        lt_quant_f32(scratch, x_in, n_sample, n_embd, stream)?;
        // BF16 LM head into `scratch.logits` cuts GDDR7 write+read traffic in
        // half (-414 MB/step at B=512) with zero extra VRAM allocation.
        let logits_bf16_out = scratch.logits.as_mut_ptr();
        let logits_bf16_cap = scratch.logits.bytes() / (n_vocab * 2);
        let head_rows = lt_padded_rows(n_sample, logits_bf16_cap);
        lt_gemm_prequant_bf16(
            weights,
            lt_head,
            scratch,
            logits_bf16_out,
            head_rows,
            n_vocab,
            n_embd,
            stream,
        )?;
        let params_ptr = match sample_mode {
            GlimmerSampleMode::Greedy => std::ptr::null(),
            GlimmerSampleMode::TopKp => {
                check_rc(
                    "barbatos_glimmer_apply_penalties_bf16",
                    unsafe {
                        ffi::barbatos_glimmer_apply_penalties_bf16(
                            scratch.logits.as_mut_ptr(),
                            scratch.penalty_counts_dev.as_ptr() as *const i32,
                            scratch.penalty_ids_dev.as_ptr() as *const i32,
                            scratch.penalty_vals_dev.as_ptr() as *const f32,
                            n_sample as i32,
                            n_vocab as i32,
                            super::scratch::GLIMMER_PENALTY_CAP as i32,
                            geom.output_multiplier,
                            geom.final_logit_softcapping,
                            stream.raw(),
                        )
                    },
                )?;
                scratch.sample_params_dev.as_ptr()
            }
        };
        check_rc(
            "barbatos_glimmer_softcap_and_sample_bf16",
            unsafe {
                ffi::barbatos_glimmer_softcap_and_sample_bf16(
                    scratch.logits.as_ptr(),
                    i32m(&mut scratch.sampled_ids_dev),
                    n_sample as i32,
                    n_vocab as i32,
                    geom.output_multiplier,
                    geom.final_logit_softcapping,
                    params_ptr,
                    stream.raw(),
                )
            },
        )?;
        return Ok(());
    } else {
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
    }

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
            check_rc(
                "barbatos_glimmer_apply_penalties_f32",
                unsafe {
                    ffi::barbatos_glimmer_apply_penalties_f32(
                        f32m(&mut scratch.logits),
                        scratch.penalty_counts_dev.as_ptr() as *const i32,
                        scratch.penalty_ids_dev.as_ptr() as *const i32,
                        scratch.penalty_vals_dev.as_ptr() as *const f32,
                        n_sample as i32,
                        n_vocab as i32,
                        super::scratch::GLIMMER_PENALTY_CAP as i32,
                        stream.raw(),
                    )
                },
            )?;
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

/// Validate a prefill vision splice without touching any buffer.
fn validate_vision_rows(
    rows: usize,
    n_embd: usize,
    vision_rows: &[VisionSpliceRow<'_>],
) -> Result<()> {
    for (k, r) in vision_rows.iter().enumerate() {
        if r.batch_row >= rows {
            bail!(
                "vision splice: vision_rows[{k}].batch_row {} out of range for {rows} rows",
                r.batch_row
            );
        }
        if r.embedding.len() != n_embd {
            bail!(
                "vision splice: vision_rows[{k}].embedding len {} != n_embd {n_embd}",
                r.embedding.len()
            );
        }
    }
    Ok(())
}

/// Overwrite prefill `scratch.x` rows at the requested batch positions with
/// vision embeddings. Contiguous `(batch_row, embedding)` runs coalesce into a
/// single async H2D copy, ordered before any later kernel on `stream`.
fn splice_vision_rows(
    scratch: &mut GlimmerScratch,
    rows: usize,
    vision_rows: &[VisionSpliceRow<'_>],
    stream: &CudaStream,
) -> Result<()> {
    if vision_rows.is_empty() {
        return Ok(());
    }
    let n_embd = scratch.n_embd;
    validate_vision_rows(rows, n_embd, vision_rows)?;
    let mut order: Vec<&VisionSpliceRow<'_>> = vision_rows.iter().collect();
    order.sort_by_key(|r| r.batch_row);
    for pair in order.windows(2) {
        if pair[0].batch_row == pair[1].batch_row {
            bail!(
                "vision splice: duplicate vision row for batch_row {}",
                pair[0].batch_row
            );
        }
    }
    let row_bytes = n_embd * 4;
    let base = scratch.x.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i < order.len() {
        let mut run = 1usize;
        while i + run < order.len() {
            let prev = order[i + run - 1];
            let next = order[i + run];
            let contiguous_rows = next.batch_row == prev.batch_row + 1;
            // Rows are contiguous in host memory only when the next slice
            // starts exactly one row after the previous one.
            let contiguous_emb = unsafe { next.embedding.as_ptr() == prev.embedding.as_ptr().add(n_embd) };
            if contiguous_rows && contiguous_emb {
                run += 1;
            } else {
                break;
            }
        }
        let first = order[i];
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                base.add(first.batch_row * row_bytes) as *mut c_void,
                first.embedding.as_ptr() as *const c_void,
                run * row_bytes,
                stream.raw(),
            )
        })?;
        i += run;
    }
    Ok(())
}

/// Eager execution of one flat batch.
#[allow(clippy::too_many_arguments)]
fn forward_inner(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    vision_rows: &[VisionSpliceRow<'_>],
    sample_mode: GlimmerSampleMode,
    allow_fa2_prefill: bool,
    fa2_verify_run_len: Option<usize>,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<()> {
    let rows = batch.tokens.len();
    let n_sample = batch.n_sample();
    scratch.validate_batch(rows, n_sample)?;
    if let Some(ov) = overlay {
        let g = &weights.geometry;
        ov.validate_against_dims(
            g.n_layers,
            g.n_embd,
            g.q_dim(),
            g.kv_dim(),
            g.n_ff,
            GLIMMER_MAX_LORA_RANK,
        )?;
    }

    embed_and_norm(weights, scratch, rows, stream)?;
    splice_vision_rows(scratch, rows, vision_rows, stream)?;
    let fa2_runs_vec = if allow_fa2_prefill {
        plan_fa2_runs(batch.slot_ids, batch.positions)
    } else {
        None
    };
    let fa2_runs = fa2_runs_vec.as_deref();
    let effective_verify_run_len = if fa2_runs.is_some() {
        None
    } else if fa2_verify_run_len.is_some() {
        fa2_verify_run_len
    } else if allow_fa2_prefill && fa2_prefill_enabled_by_env() {
        detect_uniform_fa2_run_len(batch.slot_ids, batch.positions)
    } else {
        None
    };
    let mut prequantized = false;
    for layer in 0..weights.geometry.n_layers {
        prequantized = layer_forward(
            weights,
            kv_pool,
            scratch,
            layer,
            rows,
            prequantized,
            fa2_runs,
            effective_verify_run_len,
            overlay,
            stream,
        )?;
    }
    let _ = prequantized;
    head(
        weights,
        scratch,
        rows,
        batch.sample_rows,
        sample_mode,
        stream,
    )
}

/// Upload an `i32` slice into `dev` via the pinned staging buffer.
fn upload_i32_probe(
    dev: &mut DeviceBuf,
    pinned: &mut PinnedBuf,
    values: &[i32],
    stream: &CudaStream,
) -> Result<()> {
    let bytes = values.len() * 4;
    if bytes > pinned.bytes() || bytes > dev.bytes() {
        bail!(
            "glimmer probe upload: {} values ({bytes} B) exceed pinned {} B / device {} B",
            values.len(),
            pinned.bytes(),
            dev.bytes()
        );
    }
    let dst = &mut pinned.as_mut_slice()[..bytes];
    for (i, v) in values.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    check(unsafe {
        ffi::barbatos_cuda_memcpy_h2d_async(
            dev.as_mut_ptr(),
            pinned.as_ptr() as *const c_void,
            bytes,
            stream.raw(),
        )
    })?;
    Ok(())
}

/// D2H copy `bytes` (multiple of 4) from `buf` at `byte_offset` into an f32 vec.
fn download_f32_region(
    buf: &DeviceBuf,
    byte_offset: usize,
    bytes: usize,
    stream: &CudaStream,
) -> Result<Vec<f32>> {
    if bytes % 4 != 0 {
        bail!("glimmer probe download: byte count {bytes} is not a multiple of 4");
    }
    if byte_offset + bytes > buf.bytes() {
        bail!(
            "glimmer probe download: {} B at offset {byte_offset} exceeds device buffer {} B",
            bytes,
            buf.bytes()
        );
    }
    let mut pinned = PinnedBuf::alloc(bytes).map_err(anyhow::Error::from)?;
    check(unsafe {
        ffi::barbatos_cuda_memcpy_d2h_async(
            pinned.as_mut_ptr() as *mut c_void,
            (buf.as_ptr() as *const u8).add(byte_offset) as *const c_void,
            bytes,
            stream.raw(),
        )
    })?;
    stream.sync()?;
    let raw = pinned.as_slice();
    let mut out = Vec::with_capacity(bytes / 4);
    for i in 0..(bytes / 4) {
        out.push(f32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ]));
    }
    Ok(out)
}

/// Diagnostic probe: run the 52-layer prefill chunks for `tokens` on `slot_id`
/// (a free/recycled slot) and return `(final_hidden_state, logits)` for the
/// LAST prompt token only.
///
/// The hidden vector is the post-`output_norm` RMSNorm `[n_embd]` row (6656 f32
/// = 26.6 KB); logits are `[n_vocab]` f32 after `output_multiplier` +
/// `final_logit_softcapping`. Does not sample, does not mutate any other
/// slot's KV, and leaves the temporary slot reusable.
pub fn probe_last_token_hidden_and_logits(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    slot_id: usize,
    tokens: &[i32],
    stream: &CudaStream,
) -> Result<(Vec<f32>, Vec<f32>)> {
    probe_last_token_hidden_and_logits_from_pos(weights, kv_pool, scratch, slot_id, tokens, 0, stream)
}

pub fn probe_last_token_hidden_and_logits_from_pos(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    slot_id: usize,
    tokens: &[i32],
    start_pos: usize,
    stream: &CudaStream,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if tokens.is_empty() {
        bail!("glimmer probe: empty token list");
    }
    if start_pos >= tokens.len() {
        bail!("glimmer probe: start_pos {start_pos} >= tokens.len() {}", tokens.len());
    }
    if slot_id >= kv_pool.max_slots {
        bail!(
            "glimmer probe: slot {slot_id} out of range 0..{}",
            kv_pool.max_slots
        );
    }
    let geom = &weights.geometry;
    let n_embd = geom.n_embd;
    let n_vocab = geom.n_vocab;
    let chunk = scratch.max_rows.max(1);
    let mut pos = start_pos;
    let mut last_rows = 0usize;
    while pos < tokens.len() {
        let end = (pos + chunk).min(tokens.len());
        let chunk_tokens = &tokens[pos..end];
        let rows = chunk_tokens.len();
        if rows > scratch.max_rows {
            bail!("glimmer probe: chunk rows {rows} exceed max_rows {}", scratch.max_rows);
        }
        let slot_ids = vec![slot_id as i32; rows];
        let positions: Vec<i32> = (pos..end).map(|i| i as i32).collect();
        upload_i32_probe(
            &mut scratch.tokens_dev,
            &mut scratch.tokens_pinned,
            chunk_tokens,
            stream,
        )?;
        upload_i32_probe(
            &mut scratch.slot_ids_dev,
            &mut scratch.slot_ids_pinned,
            &slot_ids,
            stream,
        )?;
        upload_i32_probe(
            &mut scratch.positions_dev,
            &mut scratch.positions_pinned,
            &positions,
            stream,
        )?;
        // The pinned host staging buffers may be reused by the next chunk only
        // after the async H2D copies complete; probe is off the hot path.
        stream.sync()?;

        embed_and_norm(weights, scratch, rows, stream)?;
        let fa2_runs_vec = plan_fa2_runs(&slot_ids, &positions);
        let fa2_runs = fa2_runs_vec.as_deref();
        let probe_verify_run_len = if fa2_runs.is_none() && fa2_prefill_enabled_by_env() {
            Some(rows)
        } else {
            None
        };
        let mut prequantized = false;
        for layer in 0..weights.geometry.n_layers {
            prequantized = layer_forward(
                weights,
                kv_pool,
                scratch,
                layer,
                rows,
                prequantized,
                fa2_runs,
                probe_verify_run_len,
                None,
                stream,
            )?;
        }
        let _ = prequantized;
        last_rows = rows;
        pos = end;
    }

    // Final RMSNorm on the LAST prompt token row ONLY -> scratch.x_norm row 0.
    let last_row = last_rows.saturating_sub(1);
    let x_last = unsafe { (scratch.x.as_ptr() as *const f32).add(last_row * n_embd) };
    check_rc(
        "barbatos_glimmer_rmsnorm_f32(output_norm)",
        unsafe {
            ffi::barbatos_glimmer_rmsnorm_f32(
                x_last,
                f32p(&weights.output_norm),
                f32m(&mut scratch.x_norm),
                1,
                n_embd as i32,
                geom.rms_norm_eps,
                stream.raw(),
            )
        },
    )?;

    // LM head on that single row (F32 logits).
    if weights.lt_head_ready(1) {
        let Some(lt_head) = weights.lt_output.as_ref() else {
            bail!("glimmer probe: cublasLt LM head weights missing");
        };
        let x_in = f32p(&scratch.x_norm);
        lt_quant_f32(scratch, x_in, 1, n_embd, stream)?;
        let logits_out = f32m(&mut scratch.logits);
        lt_gemm_prequant_f32(
            weights,
            lt_head,
            scratch,
            logits_out,
            1,
            n_vocab,
            n_embd,
            stream,
        )?;
    } else {
        let x_in = f32p(&scratch.x_norm);
        let logits_out = f32m(&mut scratch.logits);
        gemm_nvfp4(
            cvoidp(&weights.output),
            weights.output_gscale,
            x_in,
            logits_out,
            1,
            n_vocab,
            n_embd,
            scratch,
            stream,
        )?;
    }

    check_rc(
        "barbatos_glimmer_logits_softcap_f32",
        unsafe {
            ffi::barbatos_glimmer_logits_softcap_f32(
                f32m(&mut scratch.logits),
                1,
                n_vocab as i32,
                geom.output_multiplier,
                geom.final_logit_softcapping,
                stream.raw(),
            )
        },
    )?;

    // Copy the single hidden row (26.6 KB) and the [n_vocab] logits row to host.
    let hidden = download_f32_region(&scratch.x_norm, 0, n_embd * 4, stream)?;
    let logits = download_f32_region(&scratch.logits, 0, n_vocab * 4, stream)?;
    Ok((hidden, logits))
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
    let lt_ctx_on = weights.lt_ctx.is_some();
    GlimmerGraphFlags {
        kv_nvfp4: kv_pool.kv_nvfp4,
        ablation: weights.ablation_loaded,
        taps: scratch.tap_out.is_some(),
        fused_qkvg: all_qkvg_fused,
        fused_gate_up: all_gate_up_fused,
        sample_topkp: sample_mode.is_topkp(),
        use_lt_mlp: lt_ctx_on && weights.all_lt_mlp_weights(),
        use_lt_attn: lt_ctx_on && weights.lt_all && weights.all_lt_attn_weights(),
        use_splitk: weights.splitk_gqa,
        use_fa2_verify: fa2_prefill_enabled_by_env()
            && weights.geometry.head_dim == 128
            && weights.geometry.n_head == 16 * weights.geometry.n_head_kv,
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
    forward_inner(
        weights,
        kv_pool,
        scratch,
        batch,
        &[],
        sample_mode,
        true,
        None,
        None,
        stream,
    )
}

/// Eager forward with optional prefill vision rows spliced into `scratch.x`
/// right after text embedding and before layer 0.
///
/// Vestigial/empty `vision_rows` takes the exact text-only path; decode batches
/// must always pass `&[]`.
pub fn forward_batch_with_vision(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    vision_rows: &[VisionSpliceRow<'_>],
    sample_mode: GlimmerSampleMode,
    stream: &CudaStream,
) -> Result<()> {
    forward_batch_with_vision_overlay(
        weights,
        kv_pool,
        scratch,
        batch,
        vision_rows,
        sample_mode,
        None,
        stream,
    )
}

/// Eager forward with optional vision rows and optional dense LoRA overlay.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_with_vision_overlay(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    vision_rows: &[VisionSpliceRow<'_>],
    sample_mode: GlimmerSampleMode,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<()> {
    batch.validate()?;
    forward_inner(
        weights,
        kv_pool,
        scratch,
        batch,
        vision_rows,
        sample_mode,
        true,
        None,
        overlay,
        stream,
    )
}

/// Prewarm every cublasLt GEMM bucket a decode graph of `rows` rows will run
/// (QKVG, O, GateUp, Down BF16 outputs; LM head F32 output). MUST be called
/// BEFORE `StreamCaptureGuard::begin` for every captured bucket.
fn prewarm_lt_buckets(
    weights: &GlimmerWeights,
    scratch: &GlimmerScratch,
    rows: usize,
    n_sample: usize,
) -> Result<()> {
    let Some(ctx) = weights.lt_ctx.as_ref() else {
        return Ok(());
    };
    if rows < weights.lt_min_m {
        return Ok(());
    }
    let g = &weights.geometry;
    let lt_rows = lt_padded_rows(rows, scratch.max_rows);
    let buckets = [
        (lt_rows, g.qkvg_dim(), g.n_embd, true),
        (lt_rows, g.n_embd, g.q_dim(), true),
        (lt_rows, g.gate_up_dim(), g.n_embd, true),
        (lt_rows, g.n_embd, g.n_ff, true),
    ];
    for (r, out_dim, in_dim, out_bf16) in buckets {
        ctx.prewarm(r, out_dim, in_dim, out_bf16)?;
    }
    if n_sample >= weights.lt_min_m {
        let logits_bf16_cap = scratch.logits.bytes() / (g.n_vocab * 2);
        let head_rows = lt_padded_rows(n_sample, logits_bf16_cap);
        ctx.prewarm(head_rows, g.n_vocab, g.n_embd, true)?;
    }
    Ok(())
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
    forward_batch_with_graph_cache_overlay(
        weights,
        kv_pool,
        scratch,
        batch,
        sample_mode,
        cache,
        None,
        stream,
    )
}

/// Overlay-aware graph-cached forward: forces eager bypass whenever
/// `overlay_id != 0` so base CUDA graphs never replay on LoRA slots or vice versa.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_with_graph_cache_overlay(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    sample_mode: GlimmerSampleMode,
    cache: &mut GlimmerGraphCache,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<()> {
    batch.validate()?;
    let overlay_id = overlay.map_or(0, DenseOverlayHandle::id);
    let flags = graph_flags(weights, kv_pool, scratch, sample_mode);
    let key: Option<GlimmerGraphKey> = graph_key_for_batch_with_overlay(
        batch,
        flags,
        weights.geometry.n_layers,
        overlay_id,
    );

    if let (Some(key), false) = (key, cache.capture_disabled()) {
        if !cache.contains_key(key) {
            // Every cublasLt bucket and FA2 verify dynamic-smem attribute
            // executed inside capture must be prewarmed BEFORE capture begins.
            prewarm_lt_buckets(weights, scratch, batch.tokens.len(), batch.n_sample())?;
            let verify_run_len = if key.fa2_run_len > 0 {
                check_rc("barbatos_glimmer_fa2_prewarm", unsafe {
                    ffi::barbatos_glimmer_fa2_prewarm()
                })?;
                Some(key.fa2_run_len)
            } else {
                None
            };
            // The capture stream must be idle before capture begins.
            stream.sync()?;
            match capture_graph_once(stream, || {
                forward_inner(
                    weights,
                    kv_pool,
                    scratch,
                    batch,
                    &[],
                    sample_mode,
                    false,
                    verify_run_len,
                    None,
                    stream,
                )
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
    forward_inner(
        weights,
        kv_pool,
        scratch,
        batch,
        &[],
        sample_mode,
        true,
        None,
        overlay,
        stream,
    )
}

/// Forward with CUDA Graph replay/capture PLUS optional prefill vision rows.
///
/// Vision rows only ever appear during prefill (never single-token decode), so
/// any batch carrying them bypasses graph capture/replay and runs eager; pure
/// decode batches (`vision_rows` empty) take the exact graph path above.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_with_graph_cache_vision(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    vision_rows: &[VisionSpliceRow<'_>],
    sample_mode: GlimmerSampleMode,
    cache: &mut GlimmerGraphCache,
    stream: &CudaStream,
) -> Result<()> {
    forward_batch_with_graph_cache_vision_overlay(
        weights,
        kv_pool,
        scratch,
        batch,
        vision_rows,
        sample_mode,
        cache,
        None,
        stream,
    )
}

/// Overlay-aware vision + CUDA Graph forward: bypasses graphs when
/// `vision_rows` is non-empty OR `overlay_id != 0`.
#[allow(clippy::too_many_arguments)]
pub fn forward_batch_with_graph_cache_vision_overlay(
    weights: &GlimmerWeights,
    kv_pool: &GlimmerKvPoolGpu,
    scratch: &mut GlimmerScratch,
    batch: &ForwardBatch<'_>,
    vision_rows: &[VisionSpliceRow<'_>],
    sample_mode: GlimmerSampleMode,
    cache: &mut GlimmerGraphCache,
    overlay: Option<&DenseOverlayHandle>,
    stream: &CudaStream,
) -> Result<()> {
    if !vision_rows.is_empty() || overlay.is_some_and(|o| o.id() != 0) {
        batch.validate()?;
        return forward_inner(
            weights,
            kv_pool,
            scratch,
            batch,
            vision_rows,
            sample_mode,
            true,
            None,
            overlay,
            stream,
        );
    }
    forward_batch_with_graph_cache_overlay(
        weights,
        kv_pool,
        scratch,
        batch,
        sample_mode,
        cache,
        overlay,
        stream,
    )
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
            use_lt_mlp: false,
            use_lt_attn: false,
            use_splitk: false,
            use_fa2_verify: false,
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
        assert_ne!(
            f,
            GlimmerGraphFlags {
                use_lt_mlp: true,
                ..f
            }
        );
        assert_ne!(
            f,
            GlimmerGraphFlags {
                use_lt_attn: true,
                ..f
            }
        );
        assert_ne!(
            f,
            GlimmerGraphFlags {
                use_splitk: true,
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

    #[test]
    fn vision_embeddings_validate_shape_and_row_access() {
        let emb = GlimmerVisionEmbeddings::new((0..12).map(|x| x as f32).collect(), 4).unwrap();
        assert_eq!(emb.row_count(), 3);
        assert_eq!(emb.hidden(), 4);
        assert_eq!(emb.row(0), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(emb.row(2), &[8.0, 9.0, 10.0, 11.0]);
        assert!(GlimmerVisionEmbeddings::new(vec![0.0; 5], 4).is_err());
        assert!(GlimmerVisionEmbeddings::new(vec![], 4).is_err());
        assert!(GlimmerVisionEmbeddings::new(vec![0.0; 4], 0).is_err());
    }

    #[test]
    fn appended_vision_blocks_read_like_one_block_and_clones_share_them() {
        let all: Vec<f32> = (0..24).map(|x| x as f32 + 0.5).collect();
        let whole = GlimmerVisionEmbeddings::new(all.clone(), 4).unwrap();
        // Images of 1, 3 and 2 rows; the last two are joined first, as a tool round does.
        let part = |rows: std::ops::Range<usize>| {
            GlimmerVisionEmbeddings::new(all[rows.start * 4..rows.end * 4].to_vec(), 4).unwrap()
        };
        let mut tail = part(1..4);
        tail.append(part(4..6)).unwrap();
        let mut joined = part(0..1);
        joined.append(tail).unwrap();
        assert_eq!(joined.row_count(), whole.row_count());
        for i in 0..whole.row_count() {
            assert_eq!(joined.row(i), whole.row(i), "row {i}");
            assert_eq!(joined.row_hash(i), whole.row_hash(i), "hash {i}");
        }
        assert_eq!(joined.row_hash(6), None);
        assert!(joined.append(GlimmerVisionEmbeddings::new(vec![0.0; 3], 3).unwrap()).is_err());
        let copy = joined.clone();
        for i in 0..copy.row_count() {
            assert!(std::ptr::eq(copy.row(i), joined.row(i)), "row {i} was copied");
        }
    }

    #[test]
    fn vision_splice_validation_rejects_bad_rows_and_dimensions() {
        let ok = [1.0f32; 4];
        let rows = [VisionSpliceRow {
            batch_row: 2,
            embedding: &ok,
        }];
        validate_vision_rows(3, 4, &rows).unwrap();
        // Out-of-range batch row.
        let bad_row = [VisionSpliceRow {
            batch_row: 3,
            embedding: &ok,
        }];
        assert!(validate_vision_rows(3, 4, &bad_row).is_err());
        // Wrong embedding width.
        let wide = [1.0f32; 5];
        let bad_w = [VisionSpliceRow {
            batch_row: 0,
            embedding: &wide,
        }];
        assert!(validate_vision_rows(3, 4, &bad_w).is_err());
        // Empty is a no-op.
        validate_vision_rows(0, 4, &[]).unwrap();
    }

    #[test]
    fn lora_cpu_scale_zero_identity_parity_and_preactivation_swiglu() {
        use barbatos_rsi::{apply_dense_lora_delta_cpu, encode_f32_to_lora_bytes, DenseLoraDtype};

        let silu = |v: f32| v / (1.0 + (-v).exp());
        let rows = 2usize;
        let in_dim = 4usize;
        let n_ff = 3usize;
        let rank = 2usize;

        let x = vec![0.5f32, -1.0, 0.25, 0.75, -0.5, 0.2, 1.1, -0.3];
        let base_gate = vec![0.4f32, -0.2, 0.9, -0.1, 0.3, 0.7];
        let base_up = vec![1.0f32, 0.5, -0.4, 0.2, -0.6, 0.8];

        let a_vals = vec![0.25f32; rank * in_dim];
        let b_gate_vals = vec![0.5f32; n_ff * rank];
        let b_up_vals = vec![-0.25f32; n_ff * rank];
        let a_raw = encode_f32_to_lora_bytes(DenseLoraDtype::Bf16, &a_vals);
        let bg_raw = encode_f32_to_lora_bytes(DenseLoraDtype::Bf16, &b_gate_vals);
        let bu_raw = encode_f32_to_lora_bytes(DenseLoraDtype::F16, &b_up_vals);

        // 1) scale = 0.0 -> exact bit-for-bit identity parity with base SwiGLU.
        let mut gate_zero = base_gate.clone();
        let mut up_zero = base_up.clone();
        apply_dense_lora_delta_cpu(
            &x,
            rows,
            in_dim,
            n_ff,
            rank,
            0.0,
            DenseLoraDtype::Bf16,
            &a_raw,
            DenseLoraDtype::Bf16,
            &bg_raw,
            &mut gate_zero,
        )
        .unwrap();
        apply_dense_lora_delta_cpu(
            &x,
            rows,
            in_dim,
            n_ff,
            rank,
            0.0,
            DenseLoraDtype::Bf16,
            &a_raw,
            DenseLoraDtype::F16,
            &bu_raw,
            &mut up_zero,
        )
        .unwrap();
        assert_eq!(gate_zero, base_gate);
        assert_eq!(up_zero, base_up);
        let base_swiglu: Vec<f32> = base_gate
            .iter()
            .zip(base_up.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        let zero_swiglu: Vec<f32> = gate_zero
            .iter()
            .zip(up_zero.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        assert_eq!(zero_swiglu, base_swiglu);

        // 2) non-zero scale -> pre-activation delta alters SwiGLU strictly differently from post-activation.
        let mut gate_act = base_gate.clone();
        let mut up_act = base_up.clone();
        apply_dense_lora_delta_cpu(
            &x,
            rows,
            in_dim,
            n_ff,
            rank,
            1.0,
            DenseLoraDtype::Bf16,
            &a_raw,
            DenseLoraDtype::Bf16,
            &bg_raw,
            &mut gate_act,
        )
        .unwrap();
        apply_dense_lora_delta_cpu(
            &x,
            rows,
            in_dim,
            n_ff,
            rank,
            1.0,
            DenseLoraDtype::Bf16,
            &a_raw,
            DenseLoraDtype::F16,
            &bu_raw,
            &mut up_act,
        )
        .unwrap();
        let pre_swiglu: Vec<f32> = gate_act
            .iter()
            .zip(up_act.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        assert_ne!(pre_swiglu, base_swiglu);
    }

    #[test]
    fn validate_lora_slot_against_dims_rejects_mismatched_dims_and_layer() {
        let make_slot = |layer: u16, target: DenseLoraTarget, in_dim: usize, out_dim: usize, rank: u16| {
            DenseOverlayTargetSlot {
                layer,
                target,
                rank,
                in_dim,
                out_dim,
                scale: 1.0,
                a_device_addr: 0,
                a_is_f32: false,
                b_device_addr: 0,
                b_is_f32: true,
            }
        };
        // Model dims: n_layers=52, n_embd=6656, n_ff=19968, q_dim=4096, kv_dim=256
        let ok = make_slot(0, DenseLoraTarget::KProj, 6656, 256, 16);
        assert!(validate_lora_slot_against_dims(&ok, 52, 6656, 19968, 4096, 256).is_ok());

        let bad_in = make_slot(0, DenseLoraTarget::OProj, 9999, 6656, 16);
        assert!(validate_lora_slot_against_dims(&bad_in, 52, 6656, 19968, 4096, 256).is_err());

        let bad_out = make_slot(0, DenseLoraTarget::KProj, 6656, 4096, 16);
        assert!(validate_lora_slot_against_dims(&bad_out, 52, 6656, 19968, 4096, 256).is_err());

        let bad_layer = make_slot(52, DenseLoraTarget::KProj, 6656, 256, 16);
        assert!(validate_lora_slot_against_dims(&bad_layer, 52, 6656, 19968, 4096, 256).is_err());

        let bad_rank = make_slot(0, DenseLoraTarget::KProj, 6656, 256, (GLIMMER_MAX_LORA_RANK + 1) as u16);
        assert!(validate_lora_slot_against_dims(&bad_rank, 52, 6656, 19968, 4096, 256).is_err());
    }
}
