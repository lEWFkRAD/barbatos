//! Preallocated device / pinned scratch for the flat multi-session Muse Glimmer
//! forward engine.
//!
//! Every buffer is sized once for a flat batch of at most [`GLIMMER_MAX_ROWS`]
//! = 2048 rows (tokens) belonging to at most [`GLIMMER_MAX_SLOTS`] = 640
//! concurrent sessions. The executor sizes the real allocation to
//! `prefill_chunk.max(max_slots)` rows; the default is 2048 x 6656 f32, which
//! covers a full 2048-token prompt chunk plus the decode batch in one step.
//!
//! `max_sample_rows` (stored as `GlimmerScratch::max_slots` so the forward
//! tail's single capacity check covers it) is at least the session count and
//! is lifted to 128 when a DFlash-2 drafter is loaded, so a 32-slot server can
//! run `B=16 * (k=4 + 1) = 80` speculative verification rows.
//!
//! All allocations happen once in [`GlimmerScratch::alloc`]; the forward pass
//! and the executor never allocate on the hot path.
//!
//! ## Tail rows (`sample_rows`)
//!
//! Only the rows that must produce a logits vector need the final RMSNorm, the
//! LM head GEMM and the softcap/argmax tail. For a decode batch those are all
//! `rows` rows; for a prefill chunk only the last token of a finished prompt is
//! sampled, so `sample_rows <= max_slots` by construction. `logits` is
//! therefore `[max_slots, n_vocab]` (51.7 MiB at `max_slots = 64`) rather than
//! `[max_rows, n_vocab]` (1.65 GiB), which is the difference between a 12k
//! tok/s prefill and a memory-bound one.
//!
//! ## DFlash-2 hidden-state taps
//!
//! `tap_out` is an optional `[5][max_rows][n_embd]` f32 buffer for the
//! `target_layer_ids = [1, 13, 25, 37, 49]` hidden states the DFlash-2 drafter
//! consumes. It is allocated lazily via [`GlimmerScratch::ensure_taps`] so a
//! non-speculative run pays zero VRAM for it.

#![allow(dead_code)]

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{ffi, CudaStream, DeviceBuf, PinnedBuf};

use super::kv_pool::GlimmerKvFormat;
use super::weights::GlimmerGeometry;

/// Maximum flat-batch rows (tokens) in one forward step.
pub const GLIMMER_MAX_ROWS: usize = 2048;
/// Default maximum concurrent sessions per KV pool / scratch.
pub const GLIMMER_MAX_SLOTS: usize = 640;
/// Hard upper bound on sessions.
pub const GLIMMER_MAX_SLOTS_LIMIT: usize = 640;
/// Default chunked-prefill chunk size (tokens per step for one prompt).
pub const GLIMMER_DEFAULT_PREFILL_CHUNK: usize = 512;
/// Environment override for the prefill chunk (`1..=GLIMMER_MAX_ROWS`).
pub const GLIMMER_PREFILL_CHUNK_ENV: &str = "BARBATOS_GLIMMER_PREFILL_CHUNK";
/// `barbatos_sample_topkp_f32`'s split-vocab limit is 32 rows per call.
pub const GLIMMER_SAMPLE_CHUNK_ROWS: usize = 32;
/// Number of DFlash-2 hidden-state taps.
pub const GLIMMER_TAP_COUNT: usize = 5;
/// Largest decode batch eligible for CUDA graph replay (covers `B=640` decode
/// and `B=32 * K=16 = 512` batched DFlash-2 verification).
pub const GLIMMER_GRAPH_MAX_ROWS: usize = 640;
/// Widest `in_dim` sharing the cublasLt activation-quantization scratch.
pub const GLIMMER_LT_MAX_K: usize = 19968;
/// Max Split-K splits requested from the FlashDecoding GQA kernel.
pub const GLIMMER_GQA_MAX_SPLITS: usize = 16;
/// Maximum dense LoRA rank supported by preallocated `lora_rank_tmp` scratch.
pub const GLIMMER_MAX_LORA_RANK: usize = 256;

/// Size of one per-row GPU sampling parameter block (matches
/// `BarbatosTopKpParams` / `GlimmerSampleParamsGpu`).
pub const GLIMMER_SAMPLE_PARAMS_BYTES: usize = 32;

/// Parse `BARBATOS_GLIMMER_PREFILL_CHUNK` (`1..=GLIMMER_MAX_ROWS`).
pub fn parse_prefill_chunk(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| (1..=GLIMMER_MAX_ROWS).contains(&n))
}

/// Resolve the prefill chunk from the environment, defaulting to
/// [`GLIMMER_DEFAULT_PREFILL_CHUNK`].
pub fn prefill_chunk_from_env() -> usize {
    std::env::var(GLIMMER_PREFILL_CHUNK_ENV)
        .ok()
        .and_then(|v| parse_prefill_chunk(&v))
        .unwrap_or(GLIMMER_DEFAULT_PREFILL_CHUNK)
}

/// Maximum distinct recent generated tokens per row penalized on GPU.
pub const GLIMMER_PENALTY_CAP: usize = 512;

/// Per-row sampling parameter block, layout-compatible with Barbatos
/// `barbatos_sample_topkp_f32` (`BarbatosTopKpParams` in
/// `crates/barbatos-cuda-sys/src/wrappers.rs`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GlimmerSampleParamsGpu {
    pub inv_temp: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub per_row: u32,
    pub pad: u32,
}

/// Byte size of the pinned/device `i32` metadata slots.
pub const fn meta_i32_bytes(max_rows: usize) -> usize {
    max_rows * std::mem::size_of::<i32>()
}

/// Byte size of the quantized 48-byte `SmemQ8_1` activation matrix
/// `[rows, dim]` produced by `barbatos_quantize_q8_1_f32`.
#[inline]
pub fn q8_1_bytes(rows: usize, dim: usize) -> usize {
    rows * (dim / 32) * 48
}

/// Round `x` up to the next multiple of `a` (`a == 0` leaves `x` unchanged).
#[inline]
pub fn round_up_usize(x: usize, a: usize) -> usize {
    match a.checked_sub(1) {
        None => x,
        Some(a_minus_one) => x
            .checked_add(a_minus_one)
            .and_then(|v| v.checked_div(a))
            .map(|q| q.saturating_mul(a))
            .unwrap_or(x),
    }
}

/// Linear E2M1 code bytes for a `[rows, k]` cublasLt activation quant.
#[inline]
pub fn lt_act_codes_bytes(rows: usize, k: usize) -> u64 {
    (rows * (k / 2)) as u64
}

/// 128x4 swizzled UE4M3 scale bytes for a `[rows, k]` cublasLt activation quant.
#[inline]
pub fn lt_act_scales_bytes(rows: usize, k: usize) -> u64 {
    (round_up_usize(rows, 128) * round_up_usize(k / 16, 4)) as u64
}

/// Scratch bytes required by `barbatos_glimmer_gqa_attn_gate_splitk_f32`:
/// `align256(rows * n_head * max_splits * 136 * 4)`.
#[inline]
pub fn gqa_splitk_scratch_bytes(rows: usize, n_head: usize, max_splits: usize) -> u64 {
    let partial = ffi::BARBATOS_GLIMMER_GQA_SPLIT_PARTIAL_FLOATS as u64;
    let bytes = (rows as u64) * (n_head as u64) * (max_splits as u64) * partial * 4;
    (bytes + 255) & !(255u64)
}

/// Pure byte-size plan for one scratch allocation (no CUDA calls).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerScratchSizes {
    pub max_rows: usize,
    pub max_slots: usize,
    /// Maximum sample rows (LM head / logits capacity).
    pub max_sample_rows: usize,
    pub nvfp4_scratch_bytes: u64,
    pub meta_bytes: u64,
    pub x_bytes: u64,
    pub x_norm_bytes: u64,
    pub q_bytes: u64,
    pub kv_bytes: u64,
    pub attn_gate_bytes: u64,
    pub attn_out_bytes: u64,
    pub o_out_bytes: u64,
    pub ffn_act_bytes: u64,
    pub ffn_out_bytes: u64,
    pub q8_1_bytes: u64,
    pub logits_bytes: u64,
    /// Lazy `[max_sample_rows, n_vocab]` BF16 LM-head output size.
    pub logits_bf16_bytes: u64,
    pub sample_ids_bytes: u64,
    pub sample_params_bytes: u64,
    pub tap_bytes: u64,
    /// `[max_rows, max_k/2]` linear E2M1 activation codes for cublasLt.
    pub lt_act_codes_bytes: u64,
    /// `round_up(max_rows,128) * round_up(max_k/16,4)` swizzled UE4M3 scales.
    pub lt_act_scales_bytes: u64,
    /// 16 B `[a_gscale, amax_scratch]` device pair.
    pub lt_gscale_bytes: u64,
    /// 16 B device alpha scalar slot.
    pub lt_alpha_bytes: u64,
    /// `[max_rows, 8704]` BF16 fused QKVG GEMM output.
    pub lt_qkvg_bf16_bytes: u64,
    /// `[max_rows, 6656]` BF16 O_proj GEMM output.
    pub lt_o_bf16_bytes: u64,
    /// `[max_rows, 39936]` BF16 fused GateUp GEMM output.
    pub lt_gate_up_bf16_bytes: u64,
    /// `[max_rows, 6656]` BF16 Down GEMM output.
    pub lt_down_bf16_bytes: u64,
    /// FlashDecoding Split-K GQA partials scratch.
    pub gqa_splitk_bytes: u64,
    /// `[max_rows, GLIMMER_MAX_LORA_RANK]` FP32 intermediate `x @ A^T` scratch.
    pub lora_rank_bytes: u64,
    /// `[max_rows, max(gate_up_dim, qkvg_dim, n_embd)]` FP32 LoRA delta scratch.
    pub lora_delta_bytes: u64,
    pub total_bytes: u64,
}

/// Compute the exact scratch byte plan.
///
/// `nvfp4_scratch_bytes` is the value returned by
/// `ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes` for the largest GEMM shape
/// the engine issues (`rows = max_rows`, `in_dim = n_ff`).
pub fn scratch_sizes(
    geom: &GlimmerGeometry,
    max_rows: usize,
    max_slots: usize,
    nvfp4_scratch_bytes: u64,
    with_taps: bool,
) -> GlimmerScratchSizes {
    scratch_sizes_with_samples(
        geom,
        max_rows,
        max_slots,
        max_slots,
        nvfp4_scratch_bytes,
        with_taps,
    )
}

/// Compute the exact scratch byte plan with an independent `max_sample_rows`
/// (LM head / logits capacity, `>= max_slots`).
pub fn scratch_sizes_with_samples(
    geom: &GlimmerGeometry,
    max_rows: usize,
    max_slots: usize,
    max_sample_rows: usize,
    nvfp4_scratch_bytes: u64,
    with_taps: bool,
) -> GlimmerScratchSizes {
    let h = geom.n_embd as u64;
    let rows = max_rows as u64;
    let slots = max_sample_rows.max(max_slots) as u64;
    let q_dim = geom.q_dim() as u64;
    let kv_dim = geom.kv_dim() as u64;
    let n_ff = geom.n_ff as u64;
    let f32b = 4u64;

    let x_bytes = rows * h * f32b;
    let x_norm_bytes = rows * h * f32b;
    let q_bytes = rows * q_dim * f32b;
    let kv_bytes = 2 * rows * kv_dim * f32b;
    let attn_gate_bytes = rows * q_dim * f32b;
    let attn_out_bytes = rows * q_dim * f32b;
    let o_out_bytes = rows * h * f32b;
    let ffn_act_bytes = rows * n_ff * f32b;
    let ffn_out_bytes = rows * h * f32b;
    let q8_1 = (rows * (h / 32) * 48) as u64;
    // logits + sampled ids are per *sample* row (<= max_sample_rows).
    let logits_bytes = slots * geom.n_vocab as u64 * f32b;
    let logits_bf16_bytes = slots * geom.n_vocab as u64 * 2;
    let sample_ids_bytes = slots * 4;
    let sample_params_bytes = slots * GLIMMER_SAMPLE_PARAMS_BYTES as u64;
    let meta_bytes = 4 * rows * 4; // tokens, slot_ids, positions, spare
    let tap_bytes = if with_taps {
        (GLIMMER_TAP_COUNT as u64) * rows * h * f32b
    } else {
        0
    };

    // ---- Native Blackwell cublasLt NVFP4 W4A4 scratch ----
    let max_k = geom
        .n_ff
        .max(geom.n_embd)
        .max(geom.q_dim())
        .max(geom.kv_dim());
    let lt_act_codes = lt_act_codes_bytes(max_rows, max_k);
    let lt_act_scales = lt_act_scales_bytes(max_rows, max_k);
    let lt_gscale = 16u64;
    let lt_alpha = 16u64;
    let lt_qkvg_bf16 = rows * (geom.qkvg_dim() as u64) * 2;
    let lt_o_bf16 = rows * h * 2;
    let lt_gate_up_bf16 = rows * (geom.gate_up_dim() as u64) * 2;
    let lt_down_bf16 = rows * h * 2;
    let gqa_splitk = gqa_splitk_scratch_bytes(max_rows, geom.n_head, GLIMMER_GQA_MAX_SPLITS);
    let max_lora_out = geom.gate_up_dim().max(geom.qkvg_dim()).max(geom.n_embd) as u64;
    let lora_rank_bytes = rows * (GLIMMER_MAX_LORA_RANK as u64) * f32b;
    let lora_delta_bytes = rows * max_lora_out * f32b;

    let total_bytes = meta_bytes
        + nvfp4_scratch_bytes
        + x_bytes
        + x_norm_bytes
        + q_bytes
        + kv_bytes
        + attn_gate_bytes
        + attn_out_bytes
        + o_out_bytes
        + ffn_act_bytes
        + ffn_out_bytes
        + q8_1
        + logits_bytes
        + sample_ids_bytes
        + sample_params_bytes
        + tap_bytes
        + lt_act_codes
        + lt_act_scales
        + lt_gscale
        + lt_alpha
        + lt_qkvg_bf16
        + lt_o_bf16
        + lt_gate_up_bf16
        + lt_down_bf16
        + gqa_splitk
        + lora_rank_bytes
        + lora_delta_bytes;

    GlimmerScratchSizes {
        max_rows,
        max_slots,
        max_sample_rows: slots as usize,
        nvfp4_scratch_bytes,
        meta_bytes,
        x_bytes,
        x_norm_bytes,
        q_bytes,
        kv_bytes,
        attn_gate_bytes,
        attn_out_bytes,
        o_out_bytes,
        ffn_act_bytes,
        ffn_out_bytes,
        q8_1_bytes: q8_1,
        logits_bytes,
        logits_bf16_bytes,
        sample_ids_bytes,
        sample_params_bytes,
        tap_bytes,
        lt_act_codes_bytes: lt_act_codes,
        lt_act_scales_bytes: lt_act_scales,
        lt_gscale_bytes: lt_gscale,
        lt_alpha_bytes: lt_alpha,
        lt_qkvg_bf16_bytes: lt_qkvg_bf16,
        lt_o_bf16_bytes: lt_o_bf16,
        lt_gate_up_bf16_bytes: lt_gate_up_bf16,
        lt_down_bf16_bytes: lt_down_bf16,
        gqa_splitk_bytes: gqa_splitk,
        lora_rank_bytes,
        lora_delta_bytes,
        total_bytes,
    }
}

/// `nvfp4` GEMM scratch for the largest shape the forward pass dispatches.
///
/// Covers both the plain qwen4 dense GEMMs (`in_dim` in `{n_embd, n_ff,
/// q_dim}`) and `barbatos_glimmer_nvfp4_fused_gate_up_swiglu_f32`, whose
/// scratch also stages the `[rows, n_ff]` up projection and is therefore
/// larger than the qwen4 GEMM scratch alone.
pub fn nvfp4_scratch_for(geom: &GlimmerGeometry, max_rows: usize) -> u64 {
    let rows = max_rows as i32;
    let n_embd = geom.n_embd as i32;
    let n_ff = geom.n_ff as i32;
    let q_dim = geom.q_dim() as i32;
    let mut need = unsafe {
        ffi::barbatos_glimmer_nvfp4_fused_gate_up_swiglu_scratch_bytes(rows, n_ff, n_embd)
    };
    for in_dim in [n_embd, n_ff, q_dim] {
        let n = unsafe { ffi::barbatos_qwen4_nvfp4_dense_scratch_bytes(rows, in_dim) };
        if n > need {
            need = n;
        }
    }
    need as u64
}

/// Total VRAM footprint of a Glimmer deployment: weights + hybrid KV pool +
/// scratch (no taps), in bytes.
///
/// `max_rows` is fixed at [`GLIMMER_MAX_ROWS`] (2048) and ablation vectors are
/// assumed absent (`ablation_rank = 0` for the estimate; rank-1/2 vectors add
/// only ~11 MiB total).
pub fn estimated_vram_bytes(
    geom: &GlimmerGeometry,
    max_slots: usize,
    max_ctx: usize,
    kv_format: GlimmerKvFormat,
) -> u64 {
    let weights = super::weights::GlimmerWeights::expected_bytes(geom, 0).unwrap_or(0);
    let kv_cfg = super::kv_pool::GlimmerKvPoolConfig::new(
        max_slots.max(1),
        max_ctx.max(1),
        GLIMMER_MAX_ROWS,
    )
    .with_format(kv_format);
    let kv = super::kv_pool::GlimmerKvLayout::compute(geom, &kv_cfg)
        .map(|l| l.total_bytes)
        .unwrap_or(0);
    let scratch = scratch_sizes(
        geom,
        GLIMMER_MAX_ROWS,
        max_slots.max(1),
        nvfp4_scratch_for(geom, GLIMMER_MAX_ROWS),
        false,
    )
    .total_bytes;
    weights + kv + scratch
}

/// Convert an FFI return code to an `anyhow` result.
#[inline]
pub fn check_rc(what: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(anyhow!("{what} failed with code {rc}"))
    }
}

/// Fill a pinned host buffer with `i32` values.
pub fn fill_pinned_i32(pinned: &mut PinnedBuf, values: &[i32]) -> Result<()> {
    let bytes = values.len() * 4;
    if bytes > pinned.bytes() {
        bail!(
            "fill_pinned_i32: {} values ({bytes} B) exceed pinned buffer {} B",
            values.len(),
            pinned.bytes()
        );
    }
    let dst = &mut pinned.as_mut_slice()[..bytes];
    for (i, v) in values.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Read `count` `i32` values out of a pinned host buffer.
pub fn read_pinned_i32(pinned: &PinnedBuf, count: usize) -> Result<Vec<i32>> {
    let bytes = count * 4;
    if bytes > pinned.bytes() {
        bail!(
            "read_pinned_i32: {count} values ({bytes} B) exceed pinned buffer {} B",
            pinned.bytes()
        );
    }
    let src = &pinned.as_slice()[..bytes];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(i32::from_le_bytes([
            src[i * 4],
            src[i * 4 + 1],
            src[i * 4 + 2],
            src[i * 4 + 3],
        ]));
    }
    Ok(out)
}

/// Async H2D copy of `values` into `dev` on `stream`.
pub fn upload_i32_async(dev: &mut DeviceBuf, values: &[i32], stream: &CudaStream) -> Result<()> {
    let bytes = values.len() * 4;
    if bytes > dev.bytes() {
        bail!(
            "upload_i32_async: {} values ({bytes} B) exceed device buffer {} B",
            values.len(),
            dev.bytes()
        );
    }
    // SAFETY: i32 is plain-old-data; the copy is awaited by the caller's stream
    // ordering before `values` is dropped (the executor syncs per step).
    let raw = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, bytes) };
    dev.copy_range_h2d_async(0, raw, stream)
        .map_err(|e| anyhow!("upload_i32_async: {e}"))
}

/// Async H2D copy of `values` into `dev` (f32 payload).
pub fn upload_f32_async(dev: &mut DeviceBuf, values: &[f32], stream: &CudaStream) -> Result<()> {
    let bytes = values.len() * 4;
    if bytes > dev.bytes() {
        bail!(
            "upload_f32_async: {} values ({bytes} B) exceed device buffer {} B",
            values.len(),
            dev.bytes()
        );
    }
    // SAFETY: f32 is plain-old-data.
    let raw = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, bytes) };
    dev.copy_range_h2d_async(0, raw, stream)
        .map_err(|e| anyhow!("upload_f32_async: {e}"))
}

/// Async D2H copy of `count` `i32` values from `dev` into `pinned`.
pub fn download_i32_async(
    dev: &DeviceBuf,
    pinned: &mut PinnedBuf,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    let bytes = count * 4;
    if bytes > dev.bytes() {
        bail!(
            "download_i32_async: {count} values ({bytes} B) exceed device buffer {} B",
            dev.bytes()
        );
    }
    if bytes > pinned.bytes() {
        bail!(
            "download_i32_async: {count} values ({bytes} B) exceed pinned buffer {} B",
            pinned.bytes()
        );
    }
    let dst = &mut pinned.as_mut_slice()[..bytes];
    dev.copy_range_d2h_async(0, dst, stream)
        .map_err(|e| anyhow!("download_i32_async: {e}"))
}

// ---------------------------------------------------------------------------
// Device scratch
// ---------------------------------------------------------------------------

/// All device / pinned buffers for one Muse Glimmer executor.
pub struct GlimmerScratch {
    pub max_rows: usize,
    /// Maximum sample rows (LM head / logits / sampled-id capacity). Kept as
    /// `max_slots` because the forward tail gates on this field; equals
    /// `max(session_slots, max_sample_rows)`.
    pub max_slots: usize,
    /// Configured concurrent session slots (<= `max_slots`).
    pub session_slots: usize,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub sizes: GlimmerScratchSizes,

    // ---- Batch metadata (device + pinned H2D / D2H) ----
    /// `[max_rows]` i32 token ids.
    pub tokens_dev: DeviceBuf,
    pub tokens_pinned: PinnedBuf,
    /// `[max_rows]` i32 slot ids.
    pub slot_ids_dev: DeviceBuf,
    pub slot_ids_pinned: PinnedBuf,
    /// `[max_rows]` i32 absolute positions.
    pub positions_dev: DeviceBuf,
    pub positions_pinned: PinnedBuf,

    // ---- Residual stream + normed input ----
    /// `[max_rows, n_embd]` f32 residual stream (`x`).
    pub x: DeviceBuf,
    /// `[max_rows, n_embd]` f32 pre-layer RMSNorm output.
    pub x_norm: DeviceBuf,

    // ---- Attention workspaces ----
    /// `[max_rows, q_dim]` f32 Q (post QK-norm + RoPE in place).
    pub q: DeviceBuf,
    /// `[max_rows, kv_dim]` f32 K (post QK-norm + RoPE in place).
    pub k: DeviceBuf,
    /// `[max_rows, kv_dim]` f32 V.
    pub v: DeviceBuf,
    /// `[max_rows, q_dim]` f32 attention output gate (`attn_gate_proj`).
    pub attn_gate: DeviceBuf,
    /// `[max_rows, q_dim]` f32 gated GQA output.
    pub attn_out: DeviceBuf,
    /// `[max_rows, n_embd]` f32 `o_proj` sublayer output.
    pub o_out: DeviceBuf,

    // ---- FFN workspaces ----
    /// `[max_rows, n_ff]` f32 SwiGLU output (input of `ffn_down`).
    pub ffn_act: DeviceBuf,
    /// `[max_rows, n_embd]` f32 `ffn_down` sublayer output.
    pub ffn_out: DeviceBuf,

    // ---- NVFP4 dense GEMM ----
    /// Pre-quantized 48-byte `SmemQ8_1` activations for `[max_rows, n_embd]`.
    pub q8_1: DeviceBuf,
    /// Opaque scratch for `barbatos_qwen4_nvfp4_dense_gemm_f32`.
    pub nvfp4_scratch: DeviceBuf,

    // ---- Native Blackwell cublasLt NVFP4 W4A4 workspaces ----
    /// `[max_rows, max_k/2]` linear E2M1 activation codes.
    pub lt_act_codes: DeviceBuf,
    /// 128x4 swizzled UE4M3 activation scales.
    pub lt_act_scales: DeviceBuf,
    /// 2 floats `[a_gscale, amax_scratch]` written by `quant_f32`.
    pub lt_gscale_dev: DeviceBuf,
    /// Device alpha scalar (`a_gscale * w_gscale`).
    pub lt_alpha_dev: DeviceBuf,
    /// `[max_rows, 8704]` BF16 fused QKVG GEMM output.
    pub lt_qkvg_bf16: DeviceBuf,
    /// `[max_rows, 6656]` BF16 O_proj GEMM output.
    pub lt_o_bf16: DeviceBuf,
    /// `[max_rows, 39936]` BF16 fused GateUp GEMM output.
    pub lt_gate_up_bf16: DeviceBuf,
    /// `[max_rows, 6656]` BF16 Down GEMM output.
    pub lt_down_bf16: DeviceBuf,
    /// FlashDecoding Split-K GQA partials scratch.
    pub gqa_splitk_scratch: DeviceBuf,

    // ---- Dense LoRA bounded scratch ----
    /// `[max_rows, GLIMMER_MAX_LORA_RANK]` FP32 intermediate `(x @ A^T)`.
    pub lora_rank_tmp: DeviceBuf,
    /// `[max_rows, max(gate_up_dim, qkvg_dim, n_embd)]` FP32 LoRA delta `(rank_tmp @ B_scaled^T)`.
    pub lora_delta_tmp: DeviceBuf,

    // ---- LM head + sampling ----
    /// `[max_slots, n_vocab]` f32 logits for the sample rows.
    pub logits: DeviceBuf,
    /// Optional lazy `[max_slots, n_vocab]` BF16 LM-head output buffer.
    pub logits_bf16: Option<DeviceBuf>,
    /// `[max_slots]` i32 sampled / argmax token ids.
    pub sampled_ids_dev: DeviceBuf,
    pub sampled_ids_pinned: PinnedBuf,
    /// `[max_slots]` 32-byte per-row sampling params.
    pub sample_params_dev: DeviceBuf,
    pub sample_params_pinned: PinnedBuf,
    /// `[max_slots]` i32 count of active penalized tokens per sampled row (`0` = unpenalized).
    pub penalty_counts_dev: DeviceBuf,
    pub penalty_counts_pinned: PinnedBuf,
    /// `[max_slots * GLIMMER_PENALTY_CAP]` i32 penalized token ids.
    pub penalty_ids_dev: DeviceBuf,
    pub penalty_ids_pinned: PinnedBuf,
    /// `[max_slots * GLIMMER_PENALTY_CAP]` f32 precomputed logit penalties (`pp + fp * count`).
    pub penalty_vals_dev: DeviceBuf,
    pub penalty_vals_pinned: PinnedBuf,

    // ---- DFlash-2 5-layer hidden taps (lazy) ----
    /// `[5][max_rows][n_embd]` f32 hidden taps for `[1, 13, 25, 37, 49]`.
    pub tap_out: Option<DeviceBuf>,

    // ---- Split-projection fallback (lazy) ----
    /// `[2][max_rows][n_ff]` f32 gate/up workspace, only allocated when a pack
    /// stores `ffn_gate` / `ffn_up` with differing `weight_scale_2`.
    pub ffn_split_fallback: Option<DeviceBuf>,
}

impl GlimmerScratch {
    /// Allocate every buffer once for a flat `max_rows` batch and `max_slots`
    /// sessions. `max_sample_rows` sizes the LM-head / logits / sampled-id
    /// buffers and is clamped up to `max_slots`.
    pub fn alloc(
        geom: &GlimmerGeometry,
        kv_max_slots: usize,
        max_rows: usize,
        max_slots: usize,
        max_sample_rows: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        if max_rows == 0 || max_rows > GLIMMER_MAX_ROWS {
            bail!("GlimmerScratch: max_rows {max_rows} out of 1..={GLIMMER_MAX_ROWS}");
        }
        if max_slots == 0 || max_slots > GLIMMER_MAX_SLOTS_LIMIT {
            bail!("GlimmerScratch: max_slots {max_slots} out of 1..={GLIMMER_MAX_SLOTS_LIMIT}");
        }
        if max_slots > kv_max_slots {
            bail!("GlimmerScratch: max_slots {max_slots} exceeds KV pool max_slots {kv_max_slots}");
        }
        let sample_rows = max_sample_rows.max(max_slots);
        if sample_rows > GLIMMER_MAX_ROWS {
            bail!("GlimmerScratch: max_sample_rows {sample_rows} exceeds {GLIMMER_MAX_ROWS}");
        }
        geom.validate()?;
        let _ = stream;
        let nvfp4_scratch_bytes = nvfp4_scratch_for(geom, max_rows);
        let sizes = scratch_sizes_with_samples(
            geom,
            max_rows,
            max_slots,
            sample_rows,
            nvfp4_scratch_bytes,
            false,
        );

        let alloc_dev = |bytes: u64, what: &str| -> Result<DeviceBuf> {
            let n = usize::try_from(bytes)
                .map_err(|_| anyhow!("GlimmerScratch: {what} ({bytes} B) overflows usize"))?;
            DeviceBuf::alloc(n).with_context(|| format!("allocating glimmer {what} ({n} B)"))
        };

        let penalty_counts_bytes = sample_rows * std::mem::size_of::<i32>();
        let penalty_table_bytes = sample_rows * GLIMMER_PENALTY_CAP * std::mem::size_of::<i32>();
        let mut penalty_counts_dev = alloc_dev(penalty_counts_bytes as u64, "penalty_counts_dev")?;
        let penalty_counts_pinned = PinnedBuf::alloc(penalty_counts_bytes)
            .context("allocating glimmer penalty_counts_pinned")?;
        let zero_counts = vec![0i32; sample_rows];
        upload_i32_async(&mut penalty_counts_dev, &zero_counts, stream)?;
        let penalty_ids_dev = alloc_dev(penalty_table_bytes as u64, "penalty_ids_dev")?;
        let penalty_ids_pinned = PinnedBuf::alloc(penalty_table_bytes)
            .context("allocating glimmer penalty_ids_pinned")?;
        let penalty_vals_dev = alloc_dev(penalty_table_bytes as u64, "penalty_vals_dev")?;
        let penalty_vals_pinned = PinnedBuf::alloc(penalty_table_bytes)
            .context("allocating glimmer penalty_vals_pinned")?;

        Ok(Self {
            max_rows,
            max_slots: sample_rows,
            session_slots: max_slots,
            n_layers: geom.n_layers,
            n_embd: geom.n_embd,
            n_ff: geom.n_ff,
            n_vocab: geom.n_vocab,
            q_dim: geom.q_dim(),
            kv_dim: geom.kv_dim(),
            head_dim: geom.head_dim,
            n_head: geom.n_head,
            n_head_kv: geom.n_head_kv,
            sizes,
            tokens_dev: alloc_dev(meta_i32_bytes(max_rows) as u64, "tokens_dev")?,
            tokens_pinned: PinnedBuf::alloc(meta_i32_bytes(max_rows))
                .context("allocating glimmer tokens_pinned")?,
            slot_ids_dev: alloc_dev(meta_i32_bytes(max_rows) as u64, "slot_ids_dev")?,
            slot_ids_pinned: PinnedBuf::alloc(meta_i32_bytes(max_rows))
                .context("allocating glimmer slot_ids_pinned")?,
            positions_dev: alloc_dev(meta_i32_bytes(max_rows) as u64, "positions_dev")?,
            positions_pinned: PinnedBuf::alloc(meta_i32_bytes(max_rows))
                .context("allocating glimmer positions_pinned")?,
            x: alloc_dev(sizes.x_bytes, "x")?,
            x_norm: alloc_dev(sizes.x_norm_bytes, "x_norm")?,
            q: alloc_dev(sizes.q_bytes, "q")?,
            k: alloc_dev(sizes.kv_bytes / 2, "k")?,
            v: alloc_dev(sizes.kv_bytes / 2, "v")?,
            attn_gate: alloc_dev(sizes.attn_gate_bytes, "attn_gate")?,
            attn_out: alloc_dev(sizes.attn_out_bytes, "attn_out")?,
            o_out: alloc_dev(sizes.o_out_bytes, "o_out")?,
            ffn_act: alloc_dev(sizes.ffn_act_bytes, "ffn_act")?,
            ffn_out: alloc_dev(sizes.ffn_out_bytes, "ffn_out")?,
            q8_1: alloc_dev(sizes.q8_1_bytes, "q8_1")?,
            nvfp4_scratch: alloc_dev(sizes.nvfp4_scratch_bytes, "nvfp4_scratch")?,
            lt_act_codes: alloc_dev(sizes.lt_act_codes_bytes, "lt_act_codes")?,
            lt_act_scales: alloc_dev(sizes.lt_act_scales_bytes, "lt_act_scales")?,
            lt_gscale_dev: alloc_dev(sizes.lt_gscale_bytes, "lt_gscale_dev")?,
            lt_alpha_dev: alloc_dev(sizes.lt_alpha_bytes, "lt_alpha_dev")?,
            lt_qkvg_bf16: alloc_dev(sizes.lt_qkvg_bf16_bytes, "lt_qkvg_bf16")?,
            lt_o_bf16: alloc_dev(sizes.lt_o_bf16_bytes, "lt_o_bf16")?,
            lt_gate_up_bf16: alloc_dev(sizes.lt_gate_up_bf16_bytes, "lt_gate_up_bf16")?,
            lt_down_bf16: alloc_dev(sizes.lt_down_bf16_bytes, "lt_down_bf16")?,
            gqa_splitk_scratch: alloc_dev(sizes.gqa_splitk_bytes, "gqa_splitk_scratch")?,
            lora_rank_tmp: alloc_dev(sizes.lora_rank_bytes, "lora_rank_tmp")?,
            lora_delta_tmp: alloc_dev(sizes.lora_delta_bytes, "lora_delta_tmp")?,
            logits: alloc_dev(sizes.logits_bytes, "logits")?,
            logits_bf16: None,
            sampled_ids_dev: alloc_dev(sizes.sample_ids_bytes, "sampled_ids_dev")?,
            sampled_ids_pinned: PinnedBuf::alloc(sizes.sample_ids_bytes as usize)
                .context("allocating glimmer sampled_ids_pinned")?,
            sample_params_dev: alloc_dev(sizes.sample_params_bytes, "sample_params_dev")?,
            sample_params_pinned: PinnedBuf::alloc(sizes.sample_params_bytes as usize)
                .context("allocating glimmer sample_params_pinned")?,
            penalty_counts_dev,
            penalty_counts_pinned,
            penalty_ids_dev,
            penalty_ids_pinned,
            penalty_vals_dev,
            penalty_vals_pinned,
            tap_out: None,
            ffn_split_fallback: None,
        })
    }

    /// Lazily allocate the `[2][max_rows][n_ff]` gate/up fallback workspace
    /// used only when `gate_up_proj` cannot be fused.
    pub fn ensure_ffn_split_fallback(&mut self) -> Result<()> {
        if self.ffn_split_fallback.is_none() {
            let bytes = 2u64 * (self.max_rows as u64) * (self.n_ff as u64) * 4;
            let n = usize::try_from(bytes)
                .map_err(|_| anyhow!("GlimmerScratch: ffn fallback {bytes} B overflows usize"))?;
            let buf = DeviceBuf::alloc(n).context("allocating glimmer ffn_split_fallback")?;
            self.ffn_split_fallback = Some(buf);
        }
        Ok(())
    }

    /// Lazily allocate the `[5][max_rows][n_embd]` DFlash-2 tap buffer.
    pub fn ensure_taps(&mut self) -> Result<&DeviceBuf> {
        if self.tap_out.is_none() {
            let bytes =
                (GLIMMER_TAP_COUNT as u64) * (self.max_rows as u64) * (self.n_embd as u64) * 4;
            let n = usize::try_from(bytes)
                .map_err(|_| anyhow!("GlimmerScratch: tap buffer {bytes} B overflows usize"))?;
            let buf = DeviceBuf::alloc(n).context("allocating glimmer tap_out")?;
            self.sizes.tap_bytes = bytes;
            self.tap_out = Some(buf);
        }
        Ok(self.tap_out.as_ref().unwrap())
    }

    /// Lazily allocate the `[max_slots, n_vocab]` BF16 LM-head output buffer
    /// (`BARBATOS_GLIMMER_BF16_LMHEAD=1` hook; never allocated unless asked).
    pub fn ensure_logits_bf16(&mut self) -> Result<&DeviceBuf> {
        if self.logits_bf16.is_none() {
            let bytes = (self.max_slots as u64) * (self.n_vocab as u64) * 2;
            let n = usize::try_from(bytes)
                .map_err(|_| anyhow!("GlimmerScratch: logits_bf16 {bytes} B overflows usize"))?;
            let buf = DeviceBuf::alloc(n).context("allocating glimmer logits_bf16")?;
            self.sizes.logits_bf16_bytes = bytes;
            self.logits_bf16 = Some(buf);
        }
        Ok(self.logits_bf16.as_ref().unwrap())
    }

    /// Byte size of the BF16 LM-head output for `max_sample_rows` rows.
    #[inline]
    pub fn logits_bf16_bytes_for(&self, rows: usize) -> usize {
        rows * self.n_vocab * 2
    }

    /// Byte offset of tap `k` (0..5) inside `tap_out`.
    #[inline]
    pub fn tap_offset_bytes(&self, k: usize) -> usize {
        debug_assert!(k < GLIMMER_TAP_COUNT);
        k * self.max_rows * self.n_embd * 4
    }

    /// Core count of tokens per row for the pinned batch metadata.
    #[inline]
    pub fn max_sample_rows(&self) -> usize {
        self.max_slots
    }

    /// Validate a batch shape against this scratch allocation.
    pub fn validate_batch(&self, rows: usize, n_sample: usize) -> Result<()> {
        if rows == 0 || rows > self.max_rows {
            bail!(
                "GlimmerScratch: batch rows {rows} out of 1..={}",
                self.max_rows
            );
        }
        if n_sample > rows {
            bail!("GlimmerScratch: n_sample {n_sample} exceeds rows {rows}");
        }
        if n_sample > self.max_slots {
            bail!(
                "GlimmerScratch: n_sample {n_sample} exceeds max_slots {}",
                self.max_slots
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    #[test]
    fn scratch_sizes_match_hand_arithmetic() {
        let g = GlimmerGeometry::stock();
        let s = scratch_sizes(&g, 2048, 64, 1_000_000, false);
        assert_eq!(s.x_bytes, 2048 * 6656 * 4);
        assert_eq!(s.x_norm_bytes, s.x_bytes);
        assert_eq!(s.q_bytes, 2048 * 4096 * 4);
        assert_eq!(s.kv_bytes, 2 * 2048 * 256 * 4);
        assert_eq!(s.attn_gate_bytes, 2048 * 4096 * 4);
        assert_eq!(s.attn_out_bytes, 2048 * 4096 * 4);
        assert_eq!(s.o_out_bytes, 2048 * 6656 * 4);
        assert_eq!(s.ffn_act_bytes, 2048 * 19968 * 4);
        assert_eq!(s.ffn_out_bytes, 2048 * 6656 * 4);
        assert_eq!(s.q8_1_bytes, 2048 * 208 * 48);
        // logits only for sample rows (<= max_slots), not all 2048 rows
        assert_eq!(s.logits_bytes, 64 * 202048 * 4);
        assert!(s.logits_bytes < 60_000_000);
        assert_eq!(s.sample_ids_bytes, 64 * 4);
        assert_eq!(s.sample_params_bytes, 64 * 32);
        assert_eq!(s.tap_bytes, 0);
        assert_eq!(s.meta_bytes, 4 * 2048 * 4);
        // Native Blackwell cublasLt NVFP4 W4A4 scratch (max_k = 19968).
        assert_eq!(s.lt_act_codes_bytes, 2048 * 19968 / 2);
        assert_eq!(s.lt_act_scales_bytes, 2048 * (19968 / 16));
        assert_eq!(s.lt_gscale_bytes, 16);
        assert_eq!(s.lt_alpha_bytes, 16);
        assert_eq!(s.lt_qkvg_bf16_bytes, 2048 * 8704 * 2);
        assert_eq!(s.lt_o_bf16_bytes, 2048 * 6656 * 2);
        assert_eq!(s.lt_gate_up_bf16_bytes, 2048 * 39936 * 2);
        assert_eq!(s.lt_down_bf16_bytes, 2048 * 6656 * 2);
        assert_eq!(
            s.gqa_splitk_bytes,
            gqa_splitk_scratch_bytes(2048, 32, GLIMMER_GQA_MAX_SPLITS)
        );
        assert_eq!(
            s.gqa_splitk_bytes,
            (2048u64 * 32 * 16 * 136 * 4 + 255) & !255
        );
        assert_eq!(s.lora_rank_bytes, 2048 * GLIMMER_MAX_LORA_RANK as u64 * 4);
        assert_eq!(s.lora_delta_bytes, 2048 * 39936 * 4);
        let sum = s.meta_bytes
            + 1_000_000
            + s.x_bytes
            + s.x_norm_bytes
            + s.q_bytes
            + s.kv_bytes
            + s.attn_gate_bytes
            + s.attn_out_bytes
            + s.o_out_bytes
            + s.ffn_act_bytes
            + s.ffn_out_bytes
            + s.q8_1_bytes
            + s.logits_bytes
            + s.sample_ids_bytes
            + s.sample_params_bytes
            + s.tap_bytes
            + s.lt_act_codes_bytes
            + s.lt_act_scales_bytes
            + s.lt_gscale_bytes
            + s.lt_alpha_bytes
            + s.lt_qkvg_bf16_bytes
            + s.lt_o_bf16_bytes
            + s.lt_gate_up_bf16_bytes
            + s.lt_down_bf16_bytes
            + s.gqa_splitk_bytes
            + s.lora_rank_bytes
            + s.lora_delta_bytes;
        assert_eq!(s.total_bytes, sum);
        // ~1.62 GiB for the 2048-row plan including cublasLt + Split-K + bounded LoRA scratch.
        let mib = s.total_bytes as f64 / (1024.0 * 1024.0);
        assert!((mib - 1655.75).abs() < 15.0, "scratch {mib:.1} MiB");
        // Alignment/round-up helpers.
        assert_eq!(round_up_usize(0, 128), 0);
        assert_eq!(round_up_usize(1, 128), 128);
        assert_eq!(round_up_usize(128, 128), 128);
        assert_eq!(round_up_usize(129, 128), 256);
        assert_eq!(round_up_usize(5, 0), 5);
        // rows are padded to 128 for swizzled activation scales.
        assert_eq!(lt_act_scales_bytes(4, 19968), 128 * 1248);
        assert_eq!(lt_act_codes_bytes(4, 19968), 4 * 9984);
    }

    #[test]
    fn max_sample_rows_sizes_logits_for_dflash2_and_b640() {
        let g = GlimmerGeometry::stock();
        // A 32-slot DFlash-2 server gets 128 sample rows for verification.
        let s = scratch_sizes_with_samples(&g, 2048, 32, 128, 0, false);
        assert_eq!(s.max_slots, 32);
        assert_eq!(s.max_sample_rows, 128);
        assert_eq!(s.logits_bytes, 128 * 202048 * 4);
        assert_eq!(s.logits_bf16_bytes, 128 * 202048 * 2);
        assert_eq!(s.sample_ids_bytes, 128 * 4);
        assert_eq!(s.sample_params_bytes, 128 * 32);
        // B=640 layout: logits sized for 640 sample rows.
        let s640 = scratch_sizes(&g, 2048, 640, 0, false);
        assert_eq!(s640.max_slots, 640);
        assert_eq!(s640.max_sample_rows, 640);
        assert_eq!(s640.logits_bytes, 640 * 202048 * 4);
        assert_eq!(GLIMMER_MAX_SLOTS, 640);
        assert_eq!(GLIMMER_MAX_SLOTS_LIMIT, 640);
        assert_eq!(GLIMMER_GRAPH_MAX_ROWS, 640);
        // max_sample_rows below max_slots clamps up.
        let s2 = scratch_sizes_with_samples(&g, 2048, 64, 32, 0, false);
        assert_eq!(s2.max_sample_rows, 64);
        // BF16 logits row size helper contract (2 B / element).
        assert_eq!(128 * g.n_vocab * 2, s.logits_bf16_bytes as usize);
    }

    #[test]
    fn tap_buffer_is_only_counted_when_requested() {
        let g = GlimmerGeometry::stock();
        let off = scratch_sizes(&g, 2048, 64, 0, false);
        let on = scratch_sizes(&g, 2048, 64, 0, true);
        assert_eq!(on.tap_bytes, 5 * 2048 * 6656 * 4);
        assert_eq!(on.total_bytes - off.total_bytes, on.tap_bytes);
        let s = scratch_sizes(&g, 64, 8, 0, true);
        assert_eq!(s.tap_bytes, 5 * 64 * 6656 * 4);
    }

    #[test]
    fn prefill_chunk_env_parsing_bounds() {
        assert_eq!(parse_prefill_chunk("512"), Some(512));
        assert_eq!(parse_prefill_chunk(" 2048 "), Some(2048));
        assert_eq!(parse_prefill_chunk("1"), Some(1));
        assert_eq!(parse_prefill_chunk("0"), None);
        assert_eq!(parse_prefill_chunk("2049"), None);
        assert_eq!(parse_prefill_chunk("-4"), None);
        assert_eq!(parse_prefill_chunk("abc"), None);
        assert_eq!(GLIMMER_DEFAULT_PREFILL_CHUNK, 512);
        assert_eq!(GLIMMER_PREFILL_CHUNK_ENV, "BARBATOS_GLIMMER_PREFILL_CHUNK");
        assert!((1..=GLIMMER_MAX_ROWS).contains(&prefill_chunk_from_env()));
    }

    #[test]
    fn estimated_vram_is_plausible_for_the_rtx_pro_6000() {
        let g = GlimmerGeometry::stock();
        let nv = estimated_vram_bytes(&g, 64, 4096, GlimmerKvFormat::Nvfp4);
        let bf = estimated_vram_bytes(&g, 64, 4096, GlimmerKvFormat::Bf16);
        assert!(bf > nv);
        // NVFP4 against BF16 at 4K x 64 slots: 13 global layers of 4096 rows and 39 SWA layers
        // of 2560 ring rows, K and V.
        assert_eq!(bf - nv, 64 * (512u64 - 144) * 2 * (13 * 4096 + 39 * 2560));
        let gib = nv as f64 / GIB;
        // 14.56 GiB weights + compact 2560-ring SWA KV (~1.7 GiB) + global KV + scratch
        assert!(gib > 17.0 && gib < 21.0, "estimated {gib:.2} GiB");
        // More context / more slots => strictly more VRAM
        let bigger = estimated_vram_bytes(&g, 64, 8192, GlimmerKvFormat::Nvfp4);
        assert!(bigger > nv);
        let more = estimated_vram_bytes(&g, 128, 4096, GlimmerKvFormat::Nvfp4);
        assert!(more > nv);
        // Fits comfortably in a 96 GiB RTX PRO 6000 at 64 slots @ 4K.
        assert!(nv < 96 * 1024 * 1024 * 1024u64);
    }

    #[test]
    fn sample_params_gpu_layout_is_32_bytes_align_16() {
        assert_eq!(std::mem::size_of::<GlimmerSampleParamsGpu>(), 32);
        assert_eq!(std::mem::align_of::<GlimmerSampleParamsGpu>(), 16);
        let p = GlimmerSampleParamsGpu {
            inv_temp: 1.0,
            min_p: 0.0,
            top_p: 0.95,
            top_k: 40,
            seed: 0xdead_beef_cafe_f00d,
            per_row: 1,
            pad: 0,
        };
        let b = unsafe { std::slice::from_raw_parts(&p as *const _ as *const u8, 32) };
        assert_eq!(f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 1.0);
        assert_eq!(i32::from_le_bytes([b[12], b[13], b[14], b[15]]), 40);
        assert_eq!(
            u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            0xdead_beef_cafe_f00d
        );
        assert_eq!(u32::from_le_bytes([b[24], b[25], b[26], b[27]]), 1);
    }

    #[test]
    fn pinned_i32_helpers_round_trip_offsets() {
        // Pure offset math used by fill_pinned_i32 / read_pinned_i32.
        let vals: Vec<i32> = vec![0, 1, -1, 200_001, 202_047, i32::MIN, i32::MAX];
        let mut bytes = vec![0u8; vals.len() * 4];
        for (i, v) in vals.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in vals.iter().enumerate() {
            let back = i32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]);
            assert_eq!(back, *v);
        }
        assert_eq!(q8_1_bytes(1, 6656), 208 * 48);
        assert_eq!(q8_1_bytes(64, 6656), 64 * 208 * 48);
        assert_eq!(meta_i32_bytes(2048), 8192);
    }
}
