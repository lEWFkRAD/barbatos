//! Preallocated device / pinned scratch for the flat multi-session
//! DeepSeek-V4.1-Flash-1214 forward engine.
//!
//! ## Weight contract (read `forward.rs` for the authoritative field list)
//!
//! This module references only:
//! - `super::weights::Dsv41KvPoolGpu` for `max_slots`, `max_ctx`, `fp8` and the
//!   per-slot device pointer tables (`slot_swa_ptrs(layer)`,
//!   `slot_kv_ptrs(kv_src_idx)`, `slot_ik_ptrs(idx_src_idx)`,
//!   `slot_state_kv_ptrs(kv_src_idx)`, `slot_state_score_ptrs(kv_src_idx)`).
//! - `barbatos_loader::DeepSeek41ModelGeometry` for every model dimension.
//!
//! Every buffer is sized for a flat batch of at most [`DSV41_MAX_ROWS`] = 256
//! rows (tokens) belonging to at most [`DSV41_MAX_SLOTS`] = 64 concurrent
//! sessions; the executor sizes the actual allocation dynamically to
//! `prefill_chunk_rows.max(max_slots)` (default 128 rows, ~410 MiB; 256 rows
//! is an opt-in ~820 MiB). Rows of one session are contiguous, which is the layout the
//! batched Engram prefetcher produces (`(session, token, column)`).
//!
//! All allocations happen once in [`Dsv41Scratch::alloc`]; the forward pass and
//! the executor never allocate on the hot path.

use anyhow::{bail, Result};
use barbatos_cuda_sys::{ffi, CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::DeepSeek41ModelGeometry;

use super::engram::MAX_BATCH_SESSIONS;
use super::weights::Dsv41KvPoolGpu;

pub const DSV41_MAX_ROWS: usize = 256;
pub const DSV41_MAX_SLOTS: usize = 64;
/// Default prefill chunk / flat-batch row budget (tokens per row chunk).
pub const DSV41_DEFAULT_PREFILL_CHUNK: usize = 128;
/// Environment override for the prefill chunk (1..=[`DSV41_MAX_ROWS`]).
pub const PREFILL_CHUNK_ENV: &str = "BARBATOS_DSV41_PREFILL_CHUNK";
/// Minimum grouped-MoE pair workspace (covers 256 rows x 6 experts = 1536).
pub const DSV41_MIN_GROUPED_PAIRS: usize = 2048;
/// Maximum rows per `barbatos_sample_topkp_f32` call (its split-vocab global
/// scratch `kSplitMaxRows` in `cuda/src/device.cu` is 32).
pub const DSV41_SAMPLE_CHUNK_ROWS: usize = 32;

/// Parse `BARBATOS_DSV41_PREFILL_CHUNK` values. Returns `None` for anything
/// outside `1..=DSV41_MAX_ROWS` (or non-numeric).
pub fn parse_prefill_chunk(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| (1..=DSV41_MAX_ROWS).contains(&n))
}

/// Resolve the prefill chunk from `BARBATOS_DSV41_PREFILL_CHUNK`, defaulting
/// to [`DSV41_DEFAULT_PREFILL_CHUNK`] (128) when unset or invalid.
pub fn prefill_chunk_from_env() -> usize {
    std::env::var(PREFILL_CHUNK_ENV)
        .ok()
        .and_then(|v| parse_prefill_chunk(&v))
        .unwrap_or(DSV41_DEFAULT_PREFILL_CHUNK)
}
pub const DSV41_HC_MULT: usize = 4;
pub const DSV41_HC_COEF: usize = 24;
pub const DSV41_HC_EPS: f32 = 1e-6;
pub const DSV41_ROPE_DIMS: usize = 64;
pub const DSV41_ROPE_STEPS: usize = DSV41_ROPE_DIMS / 2;
pub const DSV41_WINDOW_SLOTS: usize = 136;
pub const DSV41_ENGRAM_COLS: usize = 24;
pub const DSV41_ENGRAM_ROW_VALUES: usize = 256;
pub const DSV41_ENGRAM_ROW_BYTES: usize = 144;
pub const DSV41_ENGRAM_F32_BYTES: usize = 1024;
pub const DSV41_IDX_HEADS: usize = 32;
pub const DSV41_IDX_DIM: usize = 128;
pub const DSV41_IDX_TOPK: usize = 512;
pub const DSV41_CAND_BLOCKS: usize = 2048;
pub const DSV41_CAND_BLOCK_SIZE: usize = 8;
/// One Q8_1 activation block: 32 int8 values + float scale, 16-byte aligned.
pub const DSV41_Q8_1_BLOCK_BYTES: usize = 48;
/// One 36-byte GGML `block_q8_1` activation block used by the NVFP4 dense kernels.
pub const DSV41_Q8_1_36B_BLOCK_BYTES: usize = 36;

/// Per-row sampling parameter block, layout-compatible with Barbatos
/// `barbatos_sample_topkp_f32` (`SampleTopKpParams` in `cuda/src/device.cu`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41SampleParamsGpu {
    pub inv_temp: f32,
    pub min_p: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub per_row: u32,
    pub pad: u32,
}

/// Convert a device FFI return code to an `anyhow` result with context.
#[inline]
pub fn check_rc(what: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        bail!("{what} failed with code {rc}")
    }
}

/// Bytes of a Q8_1 activation matrix `[rows, dim]` for `barbatos_quantize_q8_1_f32`.
#[inline]
pub fn q8_1_bytes(rows: usize, dim: usize) -> usize {
    rows * (dim / 32) * DSV41_Q8_1_BLOCK_BYTES
}

/// Bytes of a 36-byte `block_q8_1` activation matrix `[rows, dim]` for
/// `dsv41_quantize_q8_1_36b_f32`.
#[inline]
pub fn q8_1_36_bytes(rows: usize, dim: usize) -> usize {
    rows * (dim / 32) * DSV41_Q8_1_36B_BLOCK_BYTES
}

/// Plain RoPE angular steps for adjacent pairs over `rope_dim` dims
/// (iterative recurrence matching Basalt `kernels/attn_mqa.cu:53-71`).
pub fn rope_steps_plain(base: f32, rope_dim: usize) -> Vec<f32> {
    let half = rope_dim / 2;
    let theta_scale = base.powf(-2.0 / rope_dim as f32);
    let mut extrap = 1.0f32;
    let mut out = Vec::with_capacity(half);
    for _ in 0..half {
        out.push(extrap);
        extrap *= theta_scale;
    }
    out
}

/// YaRN-scaled RoPE angular steps (interleaved adjacent pairs) matching Basalt
/// `kernels/attn_mqa.cu:42-77` (linear interpolation in RoPE pair index with
/// floor/ceil logarithmic correction bounds; `mscale = 1`).
pub fn rope_steps_yarn(
    base: f32,
    rope_dim: usize,
    factor: f32,
    orig_ctx: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    if factor <= 0.0 || !factor.is_finite() {
        return rope_steps_plain(base, rope_dim);
    }
    let n = rope_dim as f32;
    let corr = |beta: f32| {
        n * (orig_ctx / (beta * std::f32::consts::TAU)).ln() / (2.0 * base.ln())
    };
    let lo = corr(beta_fast).floor().max(0.0);
    let hi = corr(beta_slow).ceil().min(n - 1.0);
    let theta_scale = base.powf(-2.0 / n);
    let freq_scale = 1.0 / factor;
    let mut extrap = 1.0f32;
    (0..rope_dim / 2)
        .map(|i| {
            let y = (i as f32 - lo) / (hi - lo).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let step = (freq_scale * extrap) * (1.0 - ramp) + extrap * ramp;
            extrap *= theta_scale;
            step
        })
        .collect()
}

/// Persistent device scratch shared by all 40 layers for Rung-1 zero-sync
/// expert-grouped MoE (`dsv41_moe_forward_grouped`).
pub struct Dsv41GroupedWs {
    ptr: *mut ffi::Dsv41GroupedWorkspace,
}

unsafe impl Send for Dsv41GroupedWs {}
unsafe impl Sync for Dsv41GroupedWs {}

impl Dsv41GroupedWs {
    pub fn create(max_pairs: usize, n_expert: usize) -> Result<Self> {
        let mut ptr: *mut ffi::Dsv41GroupedWorkspace = std::ptr::null_mut();
        let rc = unsafe {
            ffi::dsv41_grouped_ws_create(&mut ptr, max_pairs as i32, n_expert as i32)
        };
        if rc != 0 || ptr.is_null() {
            bail!(
                "dsv41_grouped_ws_create failed (rc={rc}, max_pairs={max_pairs}, n_expert={n_expert})"
            );
        }
        Ok(Self { ptr })
    }

    pub fn raw(&self) -> *mut ffi::Dsv41GroupedWorkspace {
        self.ptr
    }

    pub fn read_cold_expert_reads(&self, stream: &CudaStream) -> u64 {
        let dev = unsafe { ffi::dsv41_grouped_ws_cold_reads_dev_ptr(self.ptr) };
        if dev.is_null() {
            return 0;
        }
        let mut val: u64 = 0;
        let rc = unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                (&mut val as *mut u64) as *mut std::ffi::c_void,
                dev as *const std::ffi::c_void,
                std::mem::size_of::<u64>(),
                stream.raw(),
            )
        };
        if rc == 0 && stream.sync().is_ok() {
            val
        } else {
            0
        }
    }
}

impl Drop for Dsv41GroupedWs {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { ffi::dsv41_grouped_ws_destroy(self.ptr) };
        }
    }
}

/// All device / pinned buffers for one executor.
pub struct Dsv41Scratch {
    pub max_rows: usize,
    pub max_slots: usize,
    pub score_cap: usize,
    pub n_blk: usize,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub top_k: usize,
    pub q_lora_rank: usize,
    pub o_width: usize,
    pub head_dim: usize,
    pub n_head: usize,
    pub engram_cols: usize,

    // ---- Batch metadata (device + pinned H2D / D2H) ----
    pub slot_ids_dev: DeviceBuf,
    pub slot_ids_pinned: PinnedBuf,
    pub positions_dev: DeviceBuf,
    pub positions_pinned: PinnedBuf,
    pub tokens_dev: DeviceBuf,
    pub tokens_pinned: PinnedBuf,
    pub sampled_ids_dev: DeviceBuf,
    pub sampled_ids_pinned: PinnedBuf,

    // ---- mHC activation streams + sublayer vectors ----
    /// `[max_rows, 4, n_embd]` f32 ping-pong stream A.
    pub streams_a: DeviceBuf,
    /// `[max_rows, 4, n_embd]` f32 ping-pong stream B.
    pub streams_b: DeviceBuf,
    /// `[max_rows, n_embd]` f32 embedding / collapsed vector.
    pub emb: DeviceBuf,
    /// `[max_rows, n_embd]` f32 collapsed sublayer input.
    pub x_vec: DeviceBuf,
    /// `[max_rows, n_embd]` f32 RMSNorm output.
    pub x_norm: DeviceBuf,

    // ---- Q8_1 quantized activations ----
    pub q8_h: DeviceBuf,
    pub q8_qlora: DeviceBuf,
    pub q8_ffn: DeviceBuf,
    // ---- 36-byte GGML block_q8_1 activations (NVFP4 dense path) ----
    pub q8_engram_36b: DeviceBuf,
    pub q8_h_36b: DeviceBuf,
    pub q8_qlora_36b: DeviceBuf,
    pub q8_oa_36b: DeviceBuf,
    pub q8_ffn_36b: DeviceBuf,

    // ---- Attention workspaces ----
    pub q_latent: DeviceBuf,
    pub q_a_normed: DeviceBuf,
    pub q_full: DeviceBuf,
    /// Pinned host mirror of `q_full` for the Q-RoPE bridge (no dedicated
    /// CUDA q-RoPE kernel exists in the FFI; see `forward.rs`).
    pub q_pinned: PinnedBuf,
    pub kv_raw: DeviceBuf,
    pub ckv: DeviceBuf,
    pub csc: DeviceBuf,
    pub attn_out: DeviceBuf,
    pub attn_oa: DeviceBuf,
    pub attn_proj: DeviceBuf,

    // ---- MoE / shared expert workspaces ----
    pub router_logits: DeviceBuf,
    pub exp_ids: DeviceBuf,
    pub exp_weights: DeviceBuf,
    pub moe_out: DeviceBuf,
    pub shexp_h: DeviceBuf,
    pub shexp_out: DeviceBuf,
    pub branch_out: DeviceBuf,
    pub moe_xq: DeviceBuf,
    pub moe_hq: DeviceBuf,
    pub moe_h: DeviceBuf,
    /// `[n_layers, max_rows, top_k]` i32 route ids logged for online
    /// `TierManager` hit tracking (copied D2D after each layer's router).
    pub route_ids_log: DeviceBuf,
    /// Pinned host mirror for the compact used-prefix of `route_ids_log`
    /// (`[layers_run, rows, top_k]` i32). Allocated once and reused across
    /// steps; only downloaded when executor profiling is enabled.
    pub route_ids_pinned: PinnedBuf,

    // ---- mHC workspaces ----
    pub hc_ws: DeviceBuf,
    pub hc_coef_attn: DeviceBuf,
    pub hc_coef_ffn: DeviceBuf,

    // ---- Engram staging ----
    /// `[max_rows * 24, 144]` u8 raw IQ4_NL rows uploaded from the prefetcher
    /// (legacy shared slab; Rung-5A graphs use the dedicated per-layer slabs).
    pub engram_rows_raw: DeviceBuf,
    /// `[max_rows * 24, 144]` u8 raw IQ4_NL rows for Engram layer 1 (slot 0),
    /// staged before layer 0 so no H2D copy occurs inside a captured graph.
    pub engram_rows_raw_l1: DeviceBuf,
    /// `[max_rows * 24, 144]` u8 raw IQ4_NL rows for Engram layer 14 (slot 1),
    /// staged before layer 0 so no H2D copy occurs inside a captured graph.
    pub engram_rows_raw_l14: DeviceBuf,
    /// `[max_rows * 24, 256]` f32 decoded rows.
    pub engram_rows_f32: DeviceBuf,
    /// Pre-quantized Q8_1 Engram input rows `[max_rows, 6144/32]`.
    pub q8_engram: DeviceBuf,
    /// Pre-quantized Q8_1 grouped attention intermediate `[max_rows, 8192/32]`.
    pub q8_oa: DeviceBuf,
    /// `[max_rows, 5, n_embd]` f32 projected Engram key/value rows.
    pub engram_kv: DeviceBuf,
    pub engram_keep: DeviceBuf,
    pub engram_keep_pinned: PinnedBuf,

    // ---- Compressor scratch (`comp_pre [rows, 512]` f32 + `row_of [rows]` i32) ----
    pub comp_ws: DeviceBuf,

    // ---- Lightning indexer workspaces ----
    pub idx_q: DeviceBuf,
    pub idx_iw: DeviceBuf,
    pub idx_scores: DeviceBuf,
    pub idx_bscore: DeviceBuf,
    pub idx_blk_ok: DeviceBuf,
    pub idx_sel: DeviceBuf,
    pub idx_sel_n: DeviceBuf,
    pub idx_cand: DeviceBuf,
    pub idx_cand_n: DeviceBuf,
    pub sparse_mqa_ws: DeviceBuf,

    // ---- RoPE tables (host copy + device copy) ----
    pub rope_steps_win: Vec<f32>,
    pub rope_steps_comp: Vec<f32>,
    pub rope_freq_win: DeviceBuf,
    pub rope_freq_comp: DeviceBuf,

    // ---- DSpark target-layer hidden-state tap (layers 37/38/39) ----
    /// `[max_rows, 3 * n_embd]` f32: post-layer collapsed stream input of the
    /// three DSpark target layers, laid out as `slot * n_embd`.
    pub dspark_tap_buf: DeviceBuf,
    /// `[max_rows, 24]` f32 constant mHC collapse coefficients selecting the
    /// mean of the four residual streams (`0.25` for streams 0..3).
    pub dspark_tap_coef: DeviceBuf,
    /// Enable the per-layer tap in `forward.rs` (set only when DSpark loads).
    pub dspark_tap_active: bool,
    /// `[max_rows]` i32 greedy argmax readback for speculative verify.
    pub dspark_pred_ids_dev: DeviceBuf,
    pub dspark_pred_ids_pinned: PinnedBuf,

    // ---- LM head + sampling ----
    pub logits: DeviceBuf,
    pub sample_params_dev: DeviceBuf,
    pub sample_params_pinned: PinnedBuf,
    pub sample_out_ids_dev: DeviceBuf,
    pub sample_out_ids_pinned: PinnedBuf,
    pub grouped_ws: Dsv41GroupedWs,
}

impl Dsv41Scratch {
    /// Allocate every buffer once for a flat `max_rows <= 256` batch and
    /// `max_slots <= 64` sessions.
    pub fn alloc(
        geom: &DeepSeek41ModelGeometry,
        kv_pool: &Dsv41KvPoolGpu,
        max_rows: usize,
        max_slots: usize,
        init_stream: &CudaStream,
    ) -> Result<Self> {
        if max_rows == 0 || max_rows > DSV41_MAX_ROWS {
            bail!(
                "Dsv41Scratch: max_rows {} out of 1..={}",
                max_rows,
                DSV41_MAX_ROWS
            );
        }
        if max_slots == 0 || max_slots > DSV41_MAX_SLOTS {
            bail!(
                "Dsv41Scratch: max_slots {} out of 1..={}",
                max_slots,
                DSV41_MAX_SLOTS
            );
        }
        geom.validate()
            .map_err(|e| anyhow::anyhow!("Dsv41Scratch: invalid geometry: {e}"))?;

        let r = max_rows;
        let s = max_slots;
        let h = geom.n_embd;
        let n_ff = geom.n_ff_exp;
        let n_expert = geom.n_expert;
        let top_k = geom.n_expert_used;
        let n_vocab = geom.n_vocab;
        let n_layers = geom.n_layers;
        let n_head = geom.n_head;
        let head_dim = geom.head_dim;
        let q_lora = geom.q_lora_rank;
        let o_width = geom.o_groups * geom.o_lora_rank;
        let engram_cols = geom.engram_n_cols();

        // FFI-derived workspace sizes.
        let (mut xq_bytes, mut hq_bytes, mut h_bytes) = (0u64, 0u64, 0u64);
        check_rc(
            "dsv41_scratch_bytes",
            unsafe {
                ffi::dsv41_scratch_bytes(
                    r as i32,
                    top_k as i32,
                    h as i32,
                    n_ff as i32,
                    &mut xq_bytes,
                    &mut hq_bytes,
                    &mut h_bytes,
                )
            },
        )?;
        let hc_ws_floats = unsafe { ffi::dsv41_ops_hc_mixes_workspace_floats(r as i32) } as usize;
        let sparse_mqa_floats =
            unsafe { ffi::dsv41_ops_sparse_mqa_workspace_floats(r as i32, DSV41_IDX_TOPK as i32) }
                as usize;
        let comp_ws_bytes =
            unsafe { ffi::dsv41_ops_compress_workspace_bytes(r as i32) } as usize;

        let score_cap = kv_pool.max_ctx.max(1) + 1;
        let block_size = geom.candidate_block_size.max(1);
        let n_blk = (score_cap + block_size - 1) / block_size;
        let idx_scores_bytes = unsafe {
            ffi::dsv41_ops_indexer_scores_bytes(r as i32, score_cap as i32)
        } as usize;

        // RoPE tables: window layers (ratio 0) base 10000, compressed layers
        // (ratio != 0) base 160000 with YaRN factor 16 / original context 65536.
        let rope_steps_win = rope_steps_plain(10_000.0, DSV41_ROPE_DIMS);
        let rope_steps_comp = rope_steps_yarn(
            160_000.0,
            DSV41_ROPE_DIMS,
            16.0,
            65_536.0,
            32.0,
            1.0,
        );
        let mut rope_freq_win = DeviceBuf::alloc(DSV41_ROPE_STEPS * 4)?;
        rope_freq_win.copy_from_host_async(as_f32_bytes(&rope_steps_win), init_stream)?;
        let mut rope_freq_comp = DeviceBuf::alloc(DSV41_ROPE_STEPS * 4)?;
        rope_freq_comp.copy_from_host_async(as_f32_bytes(&rope_steps_comp), init_stream)?;
        // DSpark tap coefficients: mean of the four mHC streams (0.25 each).
        let mut tap_coef_host = vec![0f32; r * DSV41_HC_COEF];
        for row in 0..r {
            for s in 0..DSV41_HC_MULT {
                tap_coef_host[row * DSV41_HC_COEF + s] = 0.25;
            }
        }
        let mut dspark_tap_coef = DeviceBuf::alloc(r * DSV41_HC_COEF * 4)?;
        dspark_tap_coef.copy_from_host_async(as_f32_bytes(&tap_coef_host), init_stream)?;
        // The source slices are stack-local; make the one-time upload complete
        // before they go out of scope.
        init_stream.sync()?;

        let sample_size = std::mem::size_of::<Dsv41SampleParamsGpu>();

        Ok(Self {
            max_rows: r,
            max_slots: s,
            score_cap,
            n_blk,
            n_layers,
            n_embd: h,
            n_vocab,
            n_ff,
            n_expert,
            top_k,
            q_lora_rank: q_lora,
            o_width,
            head_dim,
            n_head,
            engram_cols,

            slot_ids_dev: DeviceBuf::alloc(r * 4)?,
            slot_ids_pinned: PinnedBuf::alloc(r * 4)?,
            positions_dev: DeviceBuf::alloc(r * 4)?,
            positions_pinned: PinnedBuf::alloc(r * 4)?,
            tokens_dev: DeviceBuf::alloc(r * 4)?,
            tokens_pinned: PinnedBuf::alloc(r * 4)?,
            sampled_ids_dev: DeviceBuf::alloc(s * 4)?,
            sampled_ids_pinned: PinnedBuf::alloc(s * 4)?,

            streams_a: DeviceBuf::alloc(r * DSV41_HC_MULT * h * 4)?,
            streams_b: DeviceBuf::alloc(r * DSV41_HC_MULT * h * 4)?,
            emb: DeviceBuf::alloc(r * h * 4)?,
            x_vec: DeviceBuf::alloc(r * h * 4)?,
            x_norm: DeviceBuf::alloc(r * h * 4)?,

            q8_h: DeviceBuf::alloc(q8_1_bytes(r, h))?,
            q8_qlora: DeviceBuf::alloc(q8_1_bytes(r, q_lora))?,
            q8_ffn: DeviceBuf::alloc(q8_1_bytes(r, n_ff))?,
            q8_engram_36b: DeviceBuf::alloc(q8_1_36_bytes(
                r,
                engram_cols * DSV41_ENGRAM_ROW_VALUES,
            ))?,
            q8_h_36b: DeviceBuf::alloc(q8_1_36_bytes(r, h))?,
            q8_qlora_36b: DeviceBuf::alloc(q8_1_36_bytes(r, q_lora))?,
            q8_oa_36b: DeviceBuf::alloc(q8_1_36_bytes(r, o_width))?,
            q8_ffn_36b: DeviceBuf::alloc(q8_1_36_bytes(r, n_ff))?,

            q_latent: DeviceBuf::alloc(r * q_lora * 4)?,
            q_a_normed: DeviceBuf::alloc(r * q_lora * 4)?,
            q_full: DeviceBuf::alloc(r * n_head * head_dim * 4)?,
            q_pinned: PinnedBuf::alloc(r * n_head * head_dim * 4)?,
            kv_raw: DeviceBuf::alloc(r * head_dim * 4)?,
            ckv: DeviceBuf::alloc(r * head_dim * 4)?,
            csc: DeviceBuf::alloc(r * head_dim * 4)?,
            attn_out: DeviceBuf::alloc(r * n_head * head_dim * 4)?,
            attn_oa: DeviceBuf::alloc(r * o_width * 4)?,
            attn_proj: DeviceBuf::alloc(r * h * 4)?,

            router_logits: DeviceBuf::alloc(r * n_expert * 4)?,
            exp_ids: DeviceBuf::alloc(r * top_k * 4)?,
            exp_weights: DeviceBuf::alloc(r * top_k * 4)?,
            moe_out: DeviceBuf::alloc(r * h * 4)?,
            shexp_h: DeviceBuf::alloc(r * n_ff * 4)?,
            shexp_out: DeviceBuf::alloc(r * h * 4)?,
            branch_out: DeviceBuf::alloc(r * h * 4)?,
            moe_xq: DeviceBuf::alloc(xq_bytes as usize)?,
            moe_hq: DeviceBuf::alloc(hq_bytes as usize)?,
            moe_h: DeviceBuf::alloc(h_bytes as usize)?,
            route_ids_log: DeviceBuf::alloc(n_layers * r * top_k * 4)?,
            route_ids_pinned: PinnedBuf::alloc(n_layers * r * top_k * 4)?,

            hc_ws: DeviceBuf::alloc(hc_ws_floats * 4)?,
            hc_coef_attn: DeviceBuf::alloc(r * DSV41_HC_COEF * 4)?,
            hc_coef_ffn: DeviceBuf::alloc(r * DSV41_HC_COEF * 4)?,

            engram_rows_raw: DeviceBuf::alloc(r * engram_cols * DSV41_ENGRAM_ROW_BYTES)?,
            engram_rows_raw_l1: DeviceBuf::alloc(r * engram_cols * DSV41_ENGRAM_ROW_BYTES)?,
            engram_rows_raw_l14: DeviceBuf::alloc(r * engram_cols * DSV41_ENGRAM_ROW_BYTES)?,
            engram_rows_f32: DeviceBuf::alloc(r * engram_cols * DSV41_ENGRAM_ROW_VALUES * 4)?,
            q8_engram: DeviceBuf::alloc(q8_1_bytes(r, engram_cols * DSV41_ENGRAM_ROW_VALUES))?,
            q8_oa: DeviceBuf::alloc(q8_1_bytes(r, o_width))?,
            engram_kv: DeviceBuf::alloc(r * (geom.hc_mult + 1) * h * 4)?,
            engram_keep: DeviceBuf::alloc(r * 4)?,
            engram_keep_pinned: PinnedBuf::alloc(r * 4)?,

            comp_ws: DeviceBuf::alloc(comp_ws_bytes)?,

            idx_q: DeviceBuf::alloc(r * DSV41_IDX_HEADS * DSV41_IDX_DIM * 4)?,
            idx_iw: DeviceBuf::alloc(r * DSV41_IDX_HEADS * 4)?,
            idx_scores: DeviceBuf::alloc(idx_scores_bytes)?,
            idx_bscore: DeviceBuf::alloc(r * n_blk * 4)?,
            idx_blk_ok: DeviceBuf::alloc(r * n_blk)?,
            idx_sel: DeviceBuf::alloc(r * DSV41_IDX_TOPK * 4)?,
            idx_sel_n: DeviceBuf::alloc(r * 4)?,
            idx_cand: DeviceBuf::alloc(r * DSV41_CAND_BLOCKS * 4)?,
            idx_cand_n: DeviceBuf::alloc(r * 4)?,
            sparse_mqa_ws: DeviceBuf::alloc(sparse_mqa_floats * 4)?,

            rope_steps_win,
            rope_steps_comp,
            rope_freq_win,
            rope_freq_comp,

            dspark_tap_buf: DeviceBuf::alloc(
                r * 3 * h * 4,
            )?,
            dspark_tap_coef,
            dspark_tap_active: false,
            dspark_pred_ids_dev: DeviceBuf::alloc(r * 4)?,
            dspark_pred_ids_pinned: PinnedBuf::alloc(r * 4)?,

            logits: DeviceBuf::alloc(r * n_vocab * 4)?,
            sample_params_dev: DeviceBuf::alloc(r * sample_size)?,
            sample_params_pinned: PinnedBuf::alloc(r * sample_size)?,
            sample_out_ids_dev: DeviceBuf::alloc(r * 4)?,
            sample_out_ids_pinned: PinnedBuf::alloc(r * 4)?,
            grouped_ws: Dsv41GroupedWs::create(
                (r * top_k).max(DSV41_MIN_GROUPED_PAIRS),
                n_expert,
            )?,
        })
    }

    /// Byte offset of `row_of` inside `comp_ws` (immediately after `comp_pre`).
    #[inline]
    pub fn comp_row_of_offset(&self) -> usize {
        self.max_rows * 512 * 4
    }

    /// Maximum concurrent sessions the Engram prefetcher accepts.
    #[inline]
    pub fn max_batch_sessions(&self) -> usize {
        MAX_BATCH_SESSIONS.min(self.max_slots)
    }

    /// Validate that a batch fits the preallocated row / slot budgets.
    pub fn validate_batch(&self, rows: usize, sessions: usize) -> Result<()> {
        if rows == 0 || rows > self.max_rows {
            bail!(
                "Dsv41 batch rows {} out of 1..={}",
                rows,
                self.max_rows
            );
        }
        if sessions == 0 || sessions > self.max_batch_sessions() {
            bail!(
                "Dsv41 batch sessions {} out of 1..={}",
                sessions,
                self.max_batch_sessions()
            );
        }
        Ok(())
    }
}

/// Exact bytes [`Dsv41Scratch::alloc`] requests for `max_rows`, `max_slots`
/// and `max_ctx` (device + pinned, including grouped-MoE workspace). Mirrors
/// the allocation list one-for-one so tests can assert the default 128-row
/// scratch footprint (~410 MiB @128K with 64 slots) and the opt-in 256-row
/// footprint (~820 MiB) without a GPU.
pub fn estimated_scratch_bytes(
    geom: &DeepSeek41ModelGeometry,
    max_ctx: usize,
    max_rows: usize,
    max_slots: usize,
) -> Result<u64> {
    if max_rows == 0 || max_rows > DSV41_MAX_ROWS {
        bail!(
            "Dsv41Scratch: max_rows {} out of 1..={}",
            max_rows,
            DSV41_MAX_ROWS
        );
    }
    if max_slots == 0 || max_slots > DSV41_MAX_SLOTS {
        bail!(
            "Dsv41Scratch: max_slots {} out of 1..={}",
            max_slots,
            DSV41_MAX_SLOTS
        );
    }
    geom.validate()
        .map_err(|e| anyhow::anyhow!("Dsv41Scratch: invalid geometry: {e}"))?;
    let r = max_rows as u64;
    let s = max_slots as u64;
    let h = geom.n_embd as u64;
    let n_ff = geom.n_ff_exp as u64;
    let n_expert = geom.n_expert as u64;
    let top_k = geom.n_expert_used as u64;
    let n_vocab = geom.n_vocab as u64;
    let n_layers = geom.n_layers as u64;
    let n_head = geom.n_head as u64;
    let head_dim = geom.head_dim as u64;
    let q_lora = geom.q_lora_rank as u64;
    let o_width = (geom.o_groups * geom.o_lora_rank) as u64;
    let engram_cols = geom.engram_n_cols() as u64;
    let (mut xq_bytes, mut hq_bytes, mut h_bytes) = (0u64, 0u64, 0u64);
    check_rc(
        "dsv41_scratch_bytes",
        unsafe {
            ffi::dsv41_scratch_bytes(
                r as i32,
                top_k as i32,
                h as i32,
                n_ff as i32,
                &mut xq_bytes,
                &mut hq_bytes,
                &mut h_bytes,
            )
        },
    )?;
    let hc_ws_floats = unsafe { ffi::dsv41_ops_hc_mixes_workspace_floats(r as i32) } as u64;
    let sparse_mqa_floats = unsafe {
        ffi::dsv41_ops_sparse_mqa_workspace_floats(r as i32, DSV41_IDX_TOPK as i32)
    } as u64;
    let comp_ws_bytes =
        unsafe { ffi::dsv41_ops_compress_workspace_bytes(r as i32) } as u64;
    let score_cap = max_ctx.max(1) as u64 + 1;
    let block_size = geom.candidate_block_size.max(1) as u64;
    let n_blk = (score_cap + block_size - 1) / block_size;
    let idx_scores_bytes =
        unsafe { ffi::dsv41_ops_indexer_scores_bytes(r as i32, score_cap as i32) } as u64;
    let q8 = |rows: u64, dim: u64| q8_1_bytes(rows as usize, dim as usize) as u64;
    let q8_36 = |rows: u64, dim: u64| q8_1_36_bytes(rows as usize, dim as usize) as u64;
    let sample_size = std::mem::size_of::<Dsv41SampleParamsGpu>() as u64;
    let max_pairs = (r * top_k).max(DSV41_MIN_GROUPED_PAIRS as u64);

    // Device + pinned allocations in `alloc`.
    let dev = r * 4
        + r * 4
        + r * 4
        + s * 4 // metadata
        + 2 * r * DSV41_HC_MULT as u64 * h * 4
        + 3 * r * h * 4
        + q8(r, h)
        + q8(r, q_lora)
        + q8(r, n_ff)
        // Rung-6 NVFP4 dense path: 36-byte block_q8_1 activations.
        + q8_36(r, engram_cols * DSV41_ENGRAM_ROW_VALUES as u64)
        + q8_36(r, h)
        + q8_36(r, q_lora)
        + q8_36(r, o_width)
        + q8_36(r, n_ff)
        + 2 * r * q_lora * 4
        + r * n_head * head_dim * 4
        + 3 * r * head_dim * 4
        + r * n_head * head_dim * 4
        + r * o_width * 4
        + r * h * 4
        + r * n_expert * 4
        + 2 * r * top_k * 4
        + 3 * r * h * 4
        + r * n_ff * 4
        + xq_bytes
        + hq_bytes
        + h_bytes
        + 2 * n_layers * r * top_k * 4
        + hc_ws_floats * 4
        + 2 * r * DSV41_HC_COEF as u64 * 4
        + 3 * r * engram_cols * DSV41_ENGRAM_ROW_BYTES as u64
        + r * engram_cols * DSV41_ENGRAM_ROW_VALUES as u64 * 4
        + q8(r, engram_cols * DSV41_ENGRAM_ROW_VALUES as u64)
        + q8(r, o_width)
        + r * (geom.hc_mult as u64 + 1) * h * 4
        + r * 4
        + comp_ws_bytes
        + r * DSV41_IDX_HEADS as u64 * DSV41_IDX_DIM as u64 * 4
        + r * DSV41_IDX_HEADS as u64 * 4
        + idx_scores_bytes
        + r * n_blk * 4
        + r * n_blk
        + r * DSV41_IDX_TOPK as u64 * 4
        + r * 4
        + r * DSV41_CAND_BLOCKS as u64 * 4
        + r * 4
        + sparse_mqa_floats * 4
        + 2 * DSV41_ROPE_STEPS as u64 * 4
        + r * n_vocab * 4
        + 2 * r * sample_size
        + 2 * r * 4
        // Grouped workspace: unique ids, offsets, sorted pairs (device),
        // n_unique and cold-read counters.
        + max_pairs * 4
        + (2 * n_expert + 1) * 4
        + 12;
    // Pinned mirrors: metadata, q_full, route ids, keep, sample params/out.
    let pinned = 3 * r * 4
        + s * 4
        + r * n_head * head_dim * 4
        + n_layers * r * top_k * 4
        + r * 4
        + r * sample_size
        + r * 4;
    Ok(dev + pinned)
}

fn as_f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// Copy `values` into a pinned i32 buffer (little-endian host).
pub fn fill_pinned_i32(pinned: &mut PinnedBuf, values: &[i32]) -> Result<()> {
    let need = values.len() * 4;
    if need > pinned.bytes() {
        bail!(
            "fill_pinned_i32: {} values ({} B) exceed pinned buffer {} B",
            values.len(),
            need,
            pinned.bytes()
        );
    }
    let dst = pinned.as_mut_ptr() as *mut i32;
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
    }
    Ok(())
}

/// Copy `values` into a pinned f32 buffer.
pub fn fill_pinned_f32(pinned: &mut PinnedBuf, values: &[f32]) -> Result<()> {
    let need = values.len() * 4;
    if need > pinned.bytes() {
        bail!(
            "fill_pinned_f32: {} values ({} B) exceed pinned buffer {} B",
            values.len(),
            need,
            pinned.bytes()
        );
    }
    let dst = pinned.as_mut_ptr() as *mut f32;
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
    }
    Ok(())
}

/// Read a pinned i32 buffer.
pub fn read_pinned_i32(pinned: &PinnedBuf, count: usize) -> Result<Vec<i32>> {
    if count * 4 > pinned.bytes() {
        bail!(
            "read_pinned_i32: {} values exceed pinned buffer {} B",
            count,
            pinned.bytes()
        );
    }
    let src = pinned.as_ptr() as *const i32;
    Ok(unsafe { std::slice::from_raw_parts(src, count) }.to_vec())
}

/// Upload an i32 slice from pinned memory to a device buffer.
pub fn upload_i32_async(
    dev: &mut DeviceBuf,
    pinned: &mut PinnedBuf,
    values: &[i32],
    stream: &CudaStream,
) -> Result<()> {
    fill_pinned_i32(pinned, values)?;
    let bytes = values.len() * 4;
    check_rc(
        "barbatos_cuda_memcpy_h2d_async",
        unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                dev.as_mut_ptr(),
                pinned.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream.raw(),
            )
        },
    )
}

/// Upload an f32 slice from pinned memory to a device buffer.
pub fn upload_f32_async(
    dev: &mut DeviceBuf,
    pinned: &mut PinnedBuf,
    values: &[f32],
    stream: &CudaStream,
) -> Result<()> {
    fill_pinned_f32(pinned, values)?;
    let bytes = values.len() * 4;
    check_rc(
        "barbatos_cuda_memcpy_h2d_async",
        unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                dev.as_mut_ptr(),
                pinned.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream.raw(),
            )
        },
    )
}

/// Download an i32 device buffer into a pinned buffer (async; caller syncs).
pub fn download_i32_async(
    pinned: &mut PinnedBuf,
    dev: &DeviceBuf,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    let bytes = count * 4;
    if bytes > pinned.bytes() || bytes > dev.bytes() {
        bail!("download_i32_async: count {} exceeds buffer sizes", count);
    }
    check_rc(
        "barbatos_cuda_memcpy_d2h_async",
        unsafe {
            ffi::barbatos_cuda_memcpy_d2h_async(
                pinned.as_mut_ptr() as *mut std::ffi::c_void,
                dev.as_ptr(),
                bytes,
                stream.raw(),
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::forward::test_geometry_1214;

    #[test]
    fn prefill_chunk_env_parsing() {
        assert_eq!(parse_prefill_chunk("1"), Some(1));
        assert_eq!(parse_prefill_chunk("128"), Some(128));
        assert_eq!(parse_prefill_chunk("256"), Some(256));
        assert_eq!(parse_prefill_chunk("0"), None);
        assert_eq!(parse_prefill_chunk("257"), None);
        assert_eq!(parse_prefill_chunk("-1"), None);
        assert_eq!(parse_prefill_chunk("x"), None);
    }

    #[test]
    #[ignore = "requires real CUDA/C++ dsv41 FFI (not available under CPU fake-nvcc stub)"]
    fn scratch_bytes_are_dynamic_and_wide_ready() {
        let geom = test_geometry_1214();
        const MIB: f64 = 1024.0 * 1024.0;
        // Default 128-row scratch with 64 slots @ 128K stays ~410 MiB.
        let b128 = estimated_scratch_bytes(&geom, 131_072, 128, 64).unwrap();
        assert!(
            b128 as f64 / MIB > 380.0 && b128 as f64 / MIB < 430.0,
            "128-row scratch = {:.2} MiB",
            b128 as f64 / MIB
        );
        // Opt-in 256-row scratch fits inside the 1536 MiB reserve (~856 MiB
        // with the Rung-6 36-byte NVFP4 activation buffers included).
        let b256 = estimated_scratch_bytes(&geom, 131_072, 256, 64).unwrap();
        assert!(
            b256 as f64 / MIB > 780.0 && b256 as f64 / MIB < 880.0,
            "256-row scratch = {:.2} MiB",
            b256 as f64 / MIB
        );
        assert!(b256 <= crate::dsv41::weights::DSV41_SCRATCH_RESERVE_BYTES);
        // Constants cover 64 concurrent slots and 256-row chunks.
        assert_eq!(DSV41_MAX_SLOTS, 64);
        assert_eq!(DSV41_MAX_ROWS, 256);
        assert_eq!(DSV41_DEFAULT_PREFILL_CHUNK, 128);
        assert_eq!(DSV41_MIN_GROUPED_PAIRS, 2048);
        assert_eq!(DSV41_SAMPLE_CHUNK_ROWS, 32);
        // Reject out-of-range sizing.
        assert!(estimated_scratch_bytes(&geom, 131_072, 257, 64).is_err());
        assert!(estimated_scratch_bytes(&geom, 131_072, 128, 65).is_err());
    }
}
