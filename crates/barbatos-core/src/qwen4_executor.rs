//! Native Blackwell SM 12.0 Executor for Looped Qwen4-35B-A3B (`arch = "qwen4_moe"`).
//!
//! Features:
//! - Exact 40-layer hybrid GDN (30) + QSA (10) architecture with 4-stream hyper-connections
//! - Runtime-scheduled Gen-4 looping (`core=[16,24), passes ∈ {1,2,3}, alpha=0.35, blend=exit`)
//! - Offloaded Q4_0 PLE n-gram table (`0 GiB` VRAM) with exact `rem_euclid` hashing
//! - GPU Top-K ($K=64$) + Shannon entropy + top-2 margin extraction (`<2 µs`) for Dual-Motor EVOI
//!   and Precision-Weighted UTF-8 Byte-Trie KL-Barycenter coupling!

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec, CudaStream, DeviceBuf};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::{
    Qwen4Dflash2Runtime, Qwen4Dflash2SlotState, Qwen4Dflash2Weights, Qwen4TapMode, QDF2_BLOCK,
    QDF2_MAX_DRAFTS, QDF2_RING_CAP, QDF2_WIDTH,
};
use crate::qwen4_loop_v4::Qwen4LoopAdapterV4;
use crate::qwen4_weights::{Qwen4HcWeights, Qwen4MixerWeights, Qwen4PleLayerWeights, Qwen4Weights};

pub const QWEN4_MAX_EXEC_ROWS: usize = 2048;
/// Max QSA compressed indexer blocks supported by `qwen4_qsa.cu` (`QSA_MAX_IDX_BLOCKS = 131072` -> 524,288 tokens).
pub const QWEN4_QSA_MAX_IDX_BLOCKS: usize = 131_072;
/// Max cached entries in `batch_graphs` and `batch_spec_graphs` to prevent unbounded permutation growth.
const QWEN4_MAX_BATCH_GRAPH_CACHE: usize = 64;
const QWEN4_PENALTY_WINDOW: usize = 1024;
const QWEN4_PENALTY_MAX_UNIQUE: usize = 1024;
/// Max concurrent lanes supported by Qwen4 continuous batching (`1 <= B <= 16`).
pub const QWEN4_MAX_BATCH_DECODE: usize = 16;
/// Max concurrent lanes supported by Qwen4 Batched DFlash2 speculative verify (`B <= 6`).
pub const QWEN4_BATCH_SPEC_MAX_B: usize = 6;
/// Max tokens per lane in Qwen4 Batched DFlash2 (`1 anchor + 3 drafts = 4` -> `B * K <= 24` rows!).
pub const QWEN4_BATCH_SPEC_MAX_K: usize = 4;
pub const QWEN4_BATCH_SPEC_MAX_ROWS: usize = QWEN4_BATCH_SPEC_MAX_B * QWEN4_BATCH_SPEC_MAX_K;

static NEXT_QWEN4_SLOT_UID: AtomicU64 = AtomicU64::new(1);
static NEXT_QWEN4_EXEC_UID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_QWEN4_LOOP_FP: parking_lot::Mutex<Option<Qwen4LoopFingerprint>> =
    parking_lot::Mutex::new(None);

/// Per-request sampling parameters for GPU `barbatos_sample_topkp_f32` + `barbatos_apply_penalties_f32`.
/// When `temperature <= 0.0`, selects exact greedy argmax (after any active logit penalties).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

impl Qwen4SamplingParams {
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }

    /// Qwen3.5/4 recommended sampling defaults (`top_k=20, top_p=0.95, min_p=0.0`) with optional overrides.
    pub fn for_qwen4(
        temperature: f32,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
    ) -> Self {
        Self {
            temperature,
            top_k: top_k.unwrap_or(20),
            top_p: top_p.unwrap_or(0.95),
            min_p: min_p.unwrap_or(0.0),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }

    pub fn with_penalties(
        mut self,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    ) -> Self {
        self.presence_penalty = presence_penalty.clamp(-2.0, 2.0);
        self.frequency_penalty = frequency_penalty.clamp(-2.0, 2.0);
        self.repetition_penalty = if repetition_penalty.is_finite() && repetition_penalty > 0.0 {
            repetition_penalty.clamp(0.1, 4.0)
        } else {
            1.0
        };
        self
    }

    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QsaBatchSlotGpu {
    k_cache: u64,
    v_cache: u64,
    idx_k_raw_cache: u64,
    idx_k_blk_cache: u64,
    max_ctx: i32,
    pad: i32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct SampleTopKpParamsGpu {
    inv_temp: f32,
    min_p: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    per_row: u32,
    pad: u32,
}

enum Qwen4SlotTarget<'a, 'b> {
    Single(&'a mut Qwen4SlotStateGpu),
    Batch(&'a mut [&'b mut Qwen4SlotStateGpu]),
    BatchSpec {
        slots: &'a mut [&'b mut Qwen4SlotStateGpu],
        k_steps: usize,
    },
}

/// Result of one speculative block-8 draft+verify step on Qwen4Executor.
#[derive(Debug, Clone)]
pub struct Qwen4SpecStepResult {
    /// Newly generated verified tokens (`1 <= tokens.len() <= 1 + n_drafts`).
    /// `tokens[..tokens.len()-1]` are already committed in `slot`, while `tokens.last()`
    /// is the next anchor token (not yet fed into `slot`).
    pub tokens: Vec<u32>,
    /// Start position of the verified block (`pos0`, where `anchor` was placed).
    pub pos0: usize,
    /// `ple_prev_tokens` right before the block was forwarded (for exact mid-block TIR rollback).
    pub prev_ple_ctx: [u32; 2],
    /// Exact input block `[anchor, draft_0, ..., draft_{k-1}]` that was verified.
    pub verified_block: Vec<u32>,
    /// Number of input tokens committed into `slot` (`== tokens.len()`).
    pub n_committed: usize,
}

/// Runtime loop schedule override for Qwen4-35B-A3B (defaults to Gen-5 adaptive HC exit `[16,24) x 2, alpha=0.35`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LoopConfig {
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub alpha: f32,
    /// When true (default), uses Gen-5 per-stream norm-preserving contraction-gated adaptive exit blend
    /// (`barbatos_qwen4_loop_adaptive_blend_f32`) + live `loop_drift` telemetry; set `BARBATOS_QWEN4_LOOP_BLEND=static`
    /// for legacy static `(1-alpha)*h0 + alpha*h1`.
    pub adaptive_blend: bool,
}

impl Qwen4LoopConfig {
    pub fn from_weights(w: &Qwen4Weights) -> Self {
        let adaptive_blend = std::env::var("BARBATOS_QWEN4_LOOP_BLEND")
            .map(|v| !v.eq_ignore_ascii_case("static"))
            .unwrap_or(true);
        Self {
            loop_start: w.geometry.loop_start,
            loop_end: w.geometry.loop_end,
            passes: w.geometry.loop_passes,
            alpha: w.geometry.loop_alpha,
            adaptive_blend,
        }
    }
}

/// Top-K summary returned by `forward_tokens_topk` for EVOI & Byte-Trie KL-Barycenter.
#[derive(Debug, Clone)]
pub struct TopKLogitSummary {
    pub token_ids: Vec<u32>,
    pub probs: Vec<f32>,
    pub entropy: f32,
    pub margin: f32,
    /// Mean pass-0 -> pass-1 relative L2 drift across the 4 Hyper-Connection streams (feeds Level-2 probe & EVOI).
    pub loop_drift: f32,
    /// Optional final pre-lm_head hidden state (`[H]`) for Level 2/3 coupling & paired journals.
    pub hidden_state: Option<Vec<f32>>,
}

/// Full loop-configuration fingerprint used to validate recurrent prefix/conv snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Qwen4LoopFingerprint {
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub alpha_bits: u32,
    pub adaptive_blend: bool,
    pub v4_uid: u64,
}

impl Qwen4LoopFingerprint {
    pub fn from_cfg(cfg: &Qwen4LoopConfig, passes: usize, v4_uid: u64) -> Self {
        Self {
            loop_start: cfg.loop_start,
            loop_end: cfg.loop_end,
            passes,
            alpha_bits: cfg.alpha.to_bits(),
            adaptive_blend: cfg.adaptive_blend,
            v4_uid,
        }
    }
}

/// Complete Blackwell CUDA Graph cache key for Qwen4 decode / verify / batch kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Qwen4GraphConfigKey {
    pub executor_uid: u64,
    pub loop_start: usize,
    pub loop_end: usize,
    pub eff_passes: usize,
    pub alpha_bits: u32,
    pub adaptive_blend: bool,
    pub adapter_uid: u64,
    pub v4_cd_omega_bits: u32,
    pub dflash2_uid: u64,
    pub do_df2: bool,
    pub tap_mode: u8,
    pub tap_first_pass: bool,
}

/// Lightweight GPU recurrent snapshot (`gdn_ssm` + `gdn_conv` + `ple_conv_hist`, ~88 MiB)
/// at a 4-token-aligned prefix boundary (e.g. end of system prompt). QSA KV caches (`qsa_k/v/idx_k_blk`)
/// are append-only in place inside the same slot, so restoring this snapshot + rewinding `slot.pos`
/// gives instant ~0.05 ms prefix-cache hits without re-prefilling!
pub struct Qwen4RecurrentSnap {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub passes: usize,
    pub loop_fp: Qwen4LoopFingerprint,
    pub ple_prev_tokens: [u32; 2],
    pub gdn_ssm: Vec<DeviceBuf>,
    pub gdn_conv: Vec<DeviceBuf>,
    pub ple_conv_hist: DeviceBuf,
}

/// Byte sizes for one QSA visit's worth of MTP slot buffers, computed
/// exactly as `alloc_for_passes` sizes a main-model QSA visit:
/// `(kv_bytes, idx_raw_bytes, idx_blk_bytes, hidden_bytes)` where
/// `kv_bytes = max_ctx_aligned * n_head_kv * head_dim` (FP8 K and V each),
/// `idx_raw_bytes = 32 * indexer_head_dim * 4` (F32 ring),
/// `idx_blk_bytes = (max_ctx_aligned / 4) * indexer_head_dim` (FP8), and
/// `hidden_bytes = hc_count * n_embd * 4` (F32 4-stream hidden, [8192]).
/// Pure / GPU-free so unit tests can pin the math.
pub fn mtp_slot_sizes(
    g: &barbatos_loader::Qwen4ModelGeometry,
    max_ctx: usize,
) -> (usize, usize, usize, usize) {
    let max_ctx_aligned = (max_ctx + 3) / 4 * 4;
    let kv_bytes = max_ctx_aligned * g.n_head_kv * g.head_dim;
    let idx_raw_bytes = 32 * g.indexer_head_dim * 4;
    let idx_blk_bytes = (max_ctx_aligned / 4) * g.indexer_head_dim;
    let hidden_bytes = g.hc_count * g.n_embd * 4;
    (kv_bytes, idx_raw_bytes, idx_blk_bytes, hidden_bytes)
}

/// Per-slot state for the MTP (NextN) head: exactly ONE QSA visit's worth
/// of KV buffers plus the captured 4-stream hidden. Allocated LAZILY via
/// `Qwen4SlotStateGpu::ensure_mtp_state` — `alloc_for_passes` never
/// allocates it, so DFlash2/None modes pay nothing. QSA KV is positional /
/// append-only, so rollback is just rewinding `mtp_pos`; entries past the
/// committed length are overwritten by the next draft block.
pub struct Qwen4MtpSlotState {
    pub qsa_k: DeviceBuf,
    pub qsa_v: DeviceBuf,
    pub qsa_idx_k_raw: DeviceBuf,
    pub qsa_idx_k_blk: DeviceBuf,
    /// Append cursor into the MTP KV buffers (one entry per drafted token).
    pub mtp_pos: usize,
    /// Captured 4-stream hidden `[hc_count * n_embd]` F32 ([8192]).
    pub hidden: DeviceBuf,
    pub has_hidden: bool,
}

impl Qwen4MtpSlotState {
    pub fn alloc(w: &Qwen4Weights, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let (kv_bytes, idx_raw_bytes, idx_blk_bytes, hidden_bytes) =
            mtp_slot_sizes(&w.geometry, max_ctx);
        let mut qsa_k = DeviceBuf::alloc(kv_bytes)?;
        let mut qsa_v = DeviceBuf::alloc(kv_bytes)?;
        let mut qsa_idx_k_raw = DeviceBuf::alloc(idx_raw_bytes)?;
        let mut qsa_idx_k_blk = DeviceBuf::alloc(idx_blk_bytes)?;
        let mut hidden = DeviceBuf::alloc(hidden_bytes)?;
        qsa_k.zero_async(stream)?;
        qsa_v.zero_async(stream)?;
        qsa_idx_k_raw.zero_async(stream)?;
        qsa_idx_k_blk.zero_async(stream)?;
        hidden.zero_async(stream)?;
        stream.sync()?;
        Ok(Self {
            qsa_k,
            qsa_v,
            qsa_idx_k_raw,
            qsa_idx_k_blk,
            mtp_pos: 0,
            hidden,
            has_hidden: false,
        })
    }

    /// Rewind the draft cursor and drop the captured hidden (buffers stay
    /// allocated for reuse).
    pub fn reset(&mut self) {
        self.mtp_pos = 0;
        self.has_hidden = false;
    }
}

/// Per-slot persistent recurrent + QSA KV state for Qwen4-35B-A3B.
pub struct Qwen4SlotStateGpu {
    pub slot_uid: u64,
    pub max_ctx: usize,
    pub pos: usize,
    /// Maximum loop passes (`1..=3`) this slot's GDN & QSA buffers were allocated for.
    pub max_passes: usize,
    /// Last loop-config fingerprint executed on this slot (for exact recurrent snapshot validation).
    pub last_loop_fp: Qwen4LoopFingerprint,
    /// 54 linear visits (30 base + 24 looped): `ssm_state[32 * 128 * 128]` F32 (2 MiB/visit)
    pub gdn_ssm: Vec<DeviceBuf>,
    /// 54 linear visits: `conv_state[8192 * 3]` F32 (96 KiB/visit)
    pub gdn_conv: Vec<DeviceBuf>,
    /// Device pointer tables `[n_lin]` u64 for 1-launch GPU commit/rollback of all GDN SSM & conv states!
    pub gdn_ssm_ptrs: DeviceBuf,
    pub gdn_conv_ptrs: DeviceBuf,
    /// 18 QSA full visits (10 base + 8 looped): FP8 K/V `[max_ctx, 2 * 256]` + indexer raw/compressed keys
    pub qsa_k: Vec<DeviceBuf>,
    pub qsa_v: Vec<DeviceBuf>,
    pub qsa_idx_k_raw: Vec<DeviceBuf>,
    pub qsa_idx_k_blk: Vec<DeviceBuf>,
    /// PLE dilated conv1d history `[8192 * 9]` F32
    pub ple_conv_hist: DeviceBuf,
    /// Previous 2 tokens for exact PLE n-gram hashing (initialized to `[eos_id, eos_id]`)
    pub ple_prev_tokens: [u32; 2],
    pub eos_token_id: u32,
    /// Prefix tokens currently resident in this slot (for zero-recompute prefix cache hits!)
    pub prefix_tokens: Vec<u32>,
    /// Active loop passes (`1..=3`) used to populate `prefix_tokens` (prevents `passes=1` & `passes=3` from evicting each other!)
    pub prefix_passes: usize,
    /// Lazily allocated recurrent-state snapshot at the latest shared system-prompt prefix
    pub prefix_snap: Option<Qwen4RecurrentSnap>,
    /// Lazily allocated rolling full-conversation prefix snapshot (4-aligned end of last prompt)
    pub conv_snap: Option<Qwen4RecurrentSnap>,
    /// Cached Blackwell CUDA Graphs for single-token decode: keyed by `(cfg_key, slot_uid, topk_k)`
    pub decode_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64, usize), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for multi-row speculative verify (`rows = 2..=8`): keyed by `(cfg_key, slot_uid, rows)`
    pub verify_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    /// Lazily allocated 5-layer FP16 sliding-window KV ring (~20 MiB) for Qwen4 DFlash2 drafter.
    pub dflash2: Option<Qwen4Dflash2SlotState>,
    /// Lazily allocated MTP (NextN) head state (one QSA visit of KV +
    /// captured hidden). Allocated ONLY by `ensure_mtp_state` on first
    /// MTP use — never by `alloc_for_passes`.
    pub mtp: Option<Qwen4MtpSlotState>,
    /// Rolling window of recent generated tokens in the active turn for GPU presence/frequency/repetition penalties.
    pub gen_penalty_ring: std::collections::VecDeque<u32>,
    pub gen_penalty_counts: std::collections::HashMap<u32, u16>,
}

impl Qwen4SlotStateGpu {
    pub fn alloc(w: &Qwen4Weights, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        Self::alloc_for_passes(w, max_ctx, 3, stream)
    }

    /// Allocate Qwen4 slot state sized for at most `max_passes` (`1..=3`).
    /// Passing `max_passes = 1` allocates only the 40 base layers (30 GDN + 10 QSA KV caches),
    /// reclaiming ~2.6 GiB per 327K chat lane (~11.8 GiB across 5 slots) vs `max_passes = 3`!
    pub fn alloc_for_passes(
        w: &Qwen4Weights,
        max_ctx: usize,
        max_passes: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        if max_ctx == 0 {
            bail!("Qwen4SlotStateGpu max_ctx must be > 0");
        }
        let max_ctx_aligned = max_ctx
            .checked_add(3)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu max_ctx={max_ctx} overflow"))?
            / 4
            * 4;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        if max_ctx_aligned > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu max_ctx={max_ctx} (aligned {max_ctx_aligned}) exceeds QSA_MAX_IDX_BLOCKS limit ({max_supported_ctx})"
            );
        }
        let (_, base_lin, base_full) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        // When max_passes > 1, ensure room for Open-Channel v4 T=3 on [12,28) (54 linear + 18 full).
        let (n_lin, n_full) = if max_passes <= 1 {
            (base_lin, base_full)
        } else {
            (
                base_lin.max(g.num_linear_visits).max(54),
                base_full.max(g.num_full_visits).max(18),
            )
        };
        let ssm_bytes = g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * 4; // 2 MiB
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim; // 8192
        let conv_bytes = conv_dim * (g.ssm_conv_kernel - 1) * 4; // 96 KiB

        let mut gdn_ssm = Vec::with_capacity(n_lin);
        let mut gdn_conv = Vec::with_capacity(n_lin);
        let mut ssm_ptrs_h = Vec::with_capacity(n_lin);
        let mut conv_ptrs_h = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let mut s = DeviceBuf::alloc(ssm_bytes)?;
            let mut c = DeviceBuf::alloc(conv_bytes)?;
            s.zero_async(stream)?;
            c.zero_async(stream)?;
            ssm_ptrs_h.push(s.as_ptr() as u64);
            conv_ptrs_h.push(c.as_ptr() as u64);
            gdn_ssm.push(s);
            gdn_conv.push(c);
        }
        let mut gdn_ssm_ptrs = DeviceBuf::alloc(n_lin * 8)?;
        let mut gdn_conv_ptrs = DeviceBuf::alloc(n_lin * 8)?;
        unsafe {
            gdn_ssm_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, n_lin * 8),
                stream,
            )?;
            gdn_conv_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(conv_ptrs_h.as_ptr() as *const u8, n_lin * 8),
                stream,
            )?;
        }

        let kv_bytes = max_ctx_aligned * g.n_head_kv * g.head_dim; // FP8 1B/elem
        let idx_raw_bytes = 32 * g.indexer_head_dim * 4; // F32 32-token ring (16 KiB/visit vs >128 MiB!)
        let idx_blk_bytes = (max_ctx_aligned / 4) * g.indexer_head_dim; // FP8
        let mut qsa_k = Vec::with_capacity(n_full);
        let mut qsa_v = Vec::with_capacity(n_full);
        let mut qsa_idx_k_raw = Vec::with_capacity(n_full);
        let mut qsa_idx_k_blk = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let mut k = DeviceBuf::alloc(kv_bytes)?;
            let mut v = DeviceBuf::alloc(kv_bytes)?;
            let mut ir = DeviceBuf::alloc(idx_raw_bytes)?;
            let mut ib = DeviceBuf::alloc(idx_blk_bytes)?;
            k.zero_async(stream)?;
            v.zero_async(stream)?;
            ir.zero_async(stream)?;
            ib.zero_async(stream)?;
            qsa_k.push(k);
            qsa_v.push(v);
            qsa_idx_k_raw.push(ir);
            qsa_idx_k_blk.push(ib);
        }

        let mut ple_conv_hist = DeviceBuf::alloc(g.hc_count * g.n_embd * 9 * 4)?;
        ple_conv_hist.zero_async(stream)?;
        stream.sync()?;

        let default_loop_cfg = Qwen4LoopConfig::from_weights(w);
        let init_fp = Qwen4LoopFingerprint::from_cfg(
            &default_loop_cfg,
            default_loop_cfg.passes.clamp(1, max_passes),
            0,
        );
        Ok(Self {
            slot_uid: NEXT_QWEN4_SLOT_UID.fetch_add(1, Ordering::Relaxed),
            max_ctx: max_ctx_aligned,
            pos: 0,
            max_passes,
            last_loop_fp: init_fp,
            gdn_ssm,
            gdn_conv,
            gdn_ssm_ptrs,
            gdn_conv_ptrs,
            qsa_k,
            qsa_v,
            qsa_idx_k_raw,
            qsa_idx_k_blk,
            ple_conv_hist,
            ple_prev_tokens: [g.eos_token_id, g.eos_token_id],
            eos_token_id: g.eos_token_id,
            prefix_tokens: Vec::new(),
            prefix_passes: 0,
            prefix_snap: None,
            conv_snap: None,
            decode_graphs: std::collections::HashMap::new(),
            verify_graphs: std::collections::HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
            dflash2: None,
            mtp: None,
            gen_penalty_ring: std::collections::VecDeque::with_capacity(QWEN4_PENALTY_WINDOW),
            gen_penalty_counts: std::collections::HashMap::with_capacity(256),
        })
    }

    /// Lazily allocate this slot's MTP state on first use ONLY. Called by
    /// the MTP draft path and by hidden capture; never from
    /// `alloc_for_passes`, so non-MTP modes allocate nothing.
    pub fn ensure_mtp_state(&mut self, w: &Qwen4Weights, stream: &CudaStream) -> Result<()> {
        if self.mtp.is_none() {
            self.mtp = Some(Qwen4MtpSlotState::alloc(w, self.max_ctx, stream)?);
        }
        Ok(())
    }

    pub fn reset_gen_penalty_window(&mut self) {
        self.gen_penalty_ring.clear();
        self.gen_penalty_counts.clear();
    }

    pub fn record_gen_token(&mut self, tok: u32) {
        if self.gen_penalty_ring.len() >= QWEN4_PENALTY_WINDOW {
            if let Some(old) = self.gen_penalty_ring.pop_front() {
                if let Some(c) = self.gen_penalty_counts.get_mut(&old) {
                    if *c <= 1 {
                        self.gen_penalty_counts.remove(&old);
                    } else {
                        *c -= 1;
                    }
                }
            }
        }
        self.gen_penalty_ring.push_back(tok);
        let entry = self.gen_penalty_counts.entry(tok).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        self.pos = 0;
        self.ple_prev_tokens = [self.eos_token_id, self.eos_token_id];
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        // Invalidate snapshot metadata whenever KV positions [0..) will be overwritten
        // (keep allocated DeviceBufs for zero-alloc reuse).
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset();
            df2.invalidate_snaps();
        }
        if let Some(ref mut m) = self.mtp {
            m.reset();
        }
        for b in &mut self.gdn_ssm {
            b.zero_async(stream)?;
        }
        for b in &mut self.gdn_conv {
            b.zero_async(stream)?;
        }
        self.ple_conv_hist.zero_async(stream)?;
        stream.sync()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn save_snap_into(
        target: &mut Option<Qwen4RecurrentSnap>,
        pos: usize,
        ple_prev_tokens: [u32; 2],
        gdn_ssm: &[DeviceBuf],
        gdn_conv: &[DeviceBuf],
        ple_conv_hist: &DeviceBuf,
        dflash2: &mut Option<Qwen4Dflash2SlotState>,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        is_conv: bool,
        stream: &CudaStream,
    ) -> Result<()> {
        if pos == 0 || (pos & 3) != 0 || tokens.len() != pos {
            return Ok(());
        }
        if target.is_none() {
            let mut dst_ssm = Vec::with_capacity(gdn_ssm.len());
            let mut dst_conv = Vec::with_capacity(gdn_conv.len());
            for b in gdn_ssm {
                dst_ssm.push(DeviceBuf::alloc(b.bytes())?);
            }
            for b in gdn_conv {
                dst_conv.push(DeviceBuf::alloc(b.bytes())?);
            }
            let dst_ple = DeviceBuf::alloc(ple_conv_hist.bytes())?;
            *target = Some(Qwen4RecurrentSnap {
                tokens: Vec::new(),
                pos: 0,
                passes: loop_fp.passes,
                loop_fp,
                ple_prev_tokens,
                gdn_ssm: dst_ssm,
                gdn_conv: dst_conv,
                ple_conv_hist: dst_ple,
            });
        }
        let st = stream.raw();
        let snap = target.as_mut().unwrap();
        for (dst, src) in snap.gdn_ssm.iter_mut().zip(gdn_ssm.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        for (dst, src) in snap.gdn_conv.iter_mut().zip(gdn_conv.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                snap.ple_conv_hist.as_mut_ptr(),
                ple_conv_hist.as_ptr(),
                ple_conv_hist.bytes(),
                st,
            )
        })?;
        snap.tokens = tokens.to_vec();
        snap.pos = pos;
        snap.passes = loop_fp.passes;
        snap.loop_fp = loop_fp;
        snap.ple_prev_tokens = ple_prev_tokens;
        if let Some(ref mut df2) = dflash2 {
            if is_conv {
                df2.save_conv_snap(pos, stream)?;
            } else {
                df2.save_prefix_snap(pos, stream)?;
            }
        }
        Ok(())
    }

    fn resolved_restore_loop_fp(&self, passes: usize) -> Qwen4LoopFingerprint {
        let mut fp = ACTIVE_QWEN4_LOOP_FP.lock().unwrap_or(self.last_loop_fp);
        fp.passes = passes;
        fp
    }

    /// Snapshot current GDN + PLE recurrent state at `self.pos` into the system-prompt anchor
    /// (must be a multiple of 4 so QSA 4-token compressed indexer blocks `[0..pos/4)` are complete).
    pub fn save_prefix_snap(
        &mut self,
        tokens: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut fp = self.last_loop_fp;
        fp.passes = passes;
        self.save_prefix_snap_with_fp(tokens, fp, stream)
    }

    /// Snapshot current GDN + PLE recurrent state into the system-prompt anchor with an explicit loop fingerprint.
    pub fn save_prefix_snap_with_fp(
        &mut self,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<()> {
        Self::save_snap_into(
            &mut self.prefix_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.dflash2,
            tokens,
            loop_fp,
            false,
            stream,
        )
    }

    /// Snapshot current GDN + PLE recurrent state at `self.pos` into the rolling multi-turn
    /// conversation prefix checkpoint (must be a multiple of 4).
    pub fn save_conv_snap(
        &mut self,
        tokens: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut fp = self.last_loop_fp;
        fp.passes = passes;
        self.save_conv_snap_with_fp(tokens, fp, stream)
    }

    /// Snapshot current GDN + PLE recurrent state into the rolling conversation checkpoint with an explicit loop fingerprint.
    pub fn save_conv_snap_with_fp(
        &mut self,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<()> {
        Self::save_snap_into(
            &mut self.conv_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.dflash2,
            tokens,
            loop_fp,
            true,
            stream,
        )
    }

    /// Restore recurrent state from the longest matching 4-aligned snapshot (`conv_snap` or `prefix_snap`)
    /// that `prompt_ids` strictly extends. Returns `Some(snap_pos)` on hit (so caller only prefills
    /// `&prompt_ids[snap_pos..]`), else `None`.
    pub fn try_restore_prefix_snap(
        &mut self,
        prompt_ids: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<Option<usize>> {
        let fp = self.resolved_restore_loop_fp(passes);
        self.try_restore_prefix_snap_with_fp(prompt_ids, fp, stream)
    }

    /// Restore recurrent state using an explicit full loop-configuration fingerprint.
    pub fn try_restore_prefix_snap_with_fp(
        &mut self,
        prompt_ids: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<Option<usize>> {
        let matches = |opt: &Option<Qwen4RecurrentSnap>| -> usize {
            match opt {
                Some(snap)
                    if snap.pos > 0
                        && snap.passes == loop_fp.passes
                        && snap.loop_fp == loop_fp
                        && prompt_ids.len() > snap.pos
                        && prompt_ids[..snap.pos] == snap.tokens[..] =>
                {
                    snap.pos
                }
                _ => 0,
            }
        };
        let conv_hit = matches(&self.conv_snap);
        let sys_hit = matches(&self.prefix_snap);
        if conv_hit == 0 && sys_hit == 0 {
            return Ok(None);
        }
        let use_conv = conv_hit >= sys_hit;
        let chosen_pos = if use_conv { conv_hit } else { sys_hit };
        // If we branch from `prefix_snap` (earlier than `conv_snap`), positions `>= sys_hit` will
        // be overwritten, so invalidate `conv_snap` immediately to preserve KV/recurrent consistency.
        if !use_conv {
            if let Some(ref mut cs) = self.conv_snap {
                cs.pos = 0;
                cs.tokens.clear();
            }
            if let Some(ref mut df2) = self.dflash2 {
                df2.invalidate_conv_snap();
            }
        }
        let snap = if use_conv {
            self.conv_snap.as_ref().unwrap()
        } else {
            self.prefix_snap.as_ref().unwrap()
        };
        let st = stream.raw();
        for (dst, src) in self.gdn_ssm.iter_mut().zip(snap.gdn_ssm.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        for (dst, src) in self.gdn_conv.iter_mut().zip(snap.gdn_conv.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ple_conv_hist.as_mut_ptr(),
                snap.ple_conv_hist.as_ptr(),
                snap.ple_conv_hist.bytes(),
                st,
            )
        })?;
        let restored_ple_prev = snap.ple_prev_tokens;
        let restored_tokens = snap.tokens.clone();
        let restored_passes = snap.passes;
        let restored_fp = snap.loop_fp;
        self.pos = chosen_pos;
        self.ple_prev_tokens = restored_ple_prev;
        self.prefix_tokens = restored_tokens;
        self.prefix_passes = restored_passes;
        self.last_loop_fp = restored_fp;
        if let Some(ref mut df2) = self.dflash2 {
            let ok = if use_conv {
                df2.restore_conv_snap(chosen_pos, stream)?
            } else {
                df2.restore_prefix_snap(chosen_pos, stream)?
            };
            if !ok {
                df2.reset();
            }
        }
        Ok(Some(chosen_pos))
    }
}

struct Qwen4Scratch {
    tok_ids: DeviceBuf,
    d_pos: DeviceBuf,   // [1] i32 device position for CUDA Graph single-token decode
    x_emb: DeviceBuf,   // [R, 2048]
    h_cur: DeviceBuf,   // [R, 8192]
    h_norm: DeviceBuf,  // [R, 8192]
    h_pass0: DeviceBuf, // [R, 8192] (saved at pass-0 exit of core)
    loop_anchor: DeviceBuf, // [R, 8192] (v4 prelude exit saved right before core_start)
    loop_s_prev: DeviceBuf, // [R, 8192] (v4 previous pass exit saved at core_end)
    loop_cat: DeviceBuf, // [R, 16384] (v4 WorkspaceEntry [ns, na] concat buffer)
    hc_z: DeviceBuf,    // [R, 256]
    hc_up: DeviceBuf,   // [R, 8192]
    hc_inj: DeviceBuf,  // [R, 4]
    branch_in: DeviceBuf, // [R, 2048]
    branch_out: DeviceBuf, // [R, 2048]
    // GDN / QSA workspaces
    qkv_buf: DeviceBuf,       // [R, 8192] (also holds QSA q_proj [R, 8192])
    qkv_silu: DeviceBuf,      // [R, 8192]
    z_gate: DeviceBuf,        // [R, 4096] (also holds QSA gate [R, 4096])
    gdn_out: DeviceBuf,       // [R, 4096] (also holds QSA Q [R, 4096] / attn_out [R, 4096])
    gdn_alpha: DeviceBuf,     // [R, 32]
    gdn_beta: DeviceBuf,      // [R, 32]
    qsa_k: DeviceBuf,         // [R, 512]
    qsa_v: DeviceBuf,         // [R, 512]
    idx_q_in: DeviceBuf,      // [R, 512]
    idx_k_in: DeviceBuf,      // [R, 128]
    idx_q_out: DeviceBuf,     // [R, 512]
    qsa_split_buf: DeviceBuf, // 1 MiB FlashDecoding Split-KV + parallel sparse QSA indexer scratch
    // PLE workspaces
    ple_emb: DeviceBuf,   // [R, 2048]
    ple_key: DeviceBuf,   // [R, 8192]
    ple_val: DeviceBuf,   // [R, 2048]
    ple_gated: DeviceBuf, // [R, 8192]
    // MoE workspaces
    q8_act: DeviceBuf, // [R * (4096/32) * 48] pre-quantized Q8_1 activations for fast Q8_0 preq GEMV!
    router_logits: DeviceBuf, // [R, 256]
    exp_ids: DeviceBuf, // [R, 8]
    exp_weights: DeviceBuf, // [R, 8]
    moe_scratch_gu: DeviceBuf, // [R * 8 * 512]
    moe_scratch_aux: DeviceBuf, // 32 MiB aux for grouped/TC MoE
    shexp_h: DeviceBuf, // [R, 512]
    shexp_out: DeviceBuf, // [R, 2048]
    shexp_scalar: DeviceBuf, // [R, 1]
    // Logits & Top-K
    logits: DeviceBuf,       // [1, 248320] F32
    topk_ids: DeviceBuf,     // [64] i32
    topk_probs: DeviceBuf,   // [64] f32
    topk_entropy: DeviceBuf, // [1] f32
    topk_margin: DeviceBuf,  // [1] f32
    loop_drift: DeviceBuf,   // [R * 4] f32 per-stream pass-0->pass-1 L2 drift telemetry
    // Continuous-batching & GPU top-k/top-p sampling scratch (~16 MiB total, supports up to B=16 lanes)
    batch_gdn_ptrs: DeviceBuf, // [64 * QWEN4_MAX_BATCH_DECODE * 2] u64 (conv_ptrs + ssm_ptrs)
    batch_qsa_ptrs: DeviceBuf, // [32 * QWEN4_MAX_BATCH_DECODE] QsaBatchSlotGpu
    d_pos_batch: DeviceBuf, // [QWEN4_MAX_BATCH_DECODE] i32 per-lane dynamic KV positions for CUDA-Graphed batch steps!
    batch_logits: DeviceBuf, // [QWEN4_MAX_BATCH_DECODE, 248320] F32 (~15.9 MiB)
    sample_params_dev: DeviceBuf, // [24] SampleTopKpParamsGpu
    sample_out_ids: DeviceBuf, // [24] i32
    pen_descs_dev: DeviceBuf, // [max(24, B)] BarbatosLogitPenaltyDesc
    pen_ids_dev: DeviceBuf, // [B * QWEN4_PENALTY_MAX_UNIQUE] i32
    pen_counts_dev: DeviceBuf, // [B * QWEN4_PENALTY_MAX_UNIQUE] u16
}

impl Qwen4Scratch {
    fn alloc(max_rows: usize, n_vocab: usize) -> Result<Self> {
        let r = max_rows;
        Ok(Self {
            tok_ids: DeviceBuf::alloc(r * 4)?,
            d_pos: DeviceBuf::alloc(4)?,
            x_emb: DeviceBuf::alloc(r * 2048 * 4)?,
            h_cur: DeviceBuf::alloc(r * 8192 * 4)?,
            h_norm: DeviceBuf::alloc(r * 8192 * 4)?,
            h_pass0: DeviceBuf::alloc(r * 8192 * 4)?,
            loop_anchor: DeviceBuf::alloc(r * 8192 * 4)?,
            loop_s_prev: DeviceBuf::alloc(r * 8192 * 4)?,
            loop_cat: DeviceBuf::alloc(r * 16384 * 4)?,
            hc_z: DeviceBuf::alloc(r * 256 * 4)?,
            hc_up: DeviceBuf::alloc(r * 8192 * 4)?,
            hc_inj: DeviceBuf::alloc(r * 4 * 4)?,
            branch_in: DeviceBuf::alloc(r * 2048 * 4)?,
            branch_out: DeviceBuf::alloc(r * 2048 * 4)?,
            qkv_buf: DeviceBuf::alloc(r * 8192 * 4)?,
            qkv_silu: DeviceBuf::alloc(r * 8192 * 4)?,
            z_gate: DeviceBuf::alloc(r * 4096 * 4)?,
            gdn_out: DeviceBuf::alloc(r * 4096 * 4)?,
            gdn_alpha: DeviceBuf::alloc(r * 32 * 4)?,
            gdn_beta: DeviceBuf::alloc(r * 32 * 4)?,
            qsa_k: DeviceBuf::alloc(r * 512 * 4)?,
            qsa_v: DeviceBuf::alloc(r * 512 * 4)?,
            idx_q_in: DeviceBuf::alloc(r * 512 * 4)?,
            idx_k_in: DeviceBuf::alloc(r * 128 * 4)?,
            idx_q_out: DeviceBuf::alloc(r * 512 * 4)?,
            qsa_split_buf: DeviceBuf::alloc(QWEN4_MAX_BATCH_DECODE * 1536 * 1024)?,
            ple_emb: DeviceBuf::alloc(r * 2048 * 4)?,
            ple_key: DeviceBuf::alloc(r * 8192 * 4)?,
            ple_val: DeviceBuf::alloc(r * 2048 * 4)?,
            ple_gated: DeviceBuf::alloc(r * 8192 * 4)?,
            q8_act: DeviceBuf::alloc(r * (8192 / 32) * 48)?,
            router_logits: DeviceBuf::alloc(r * 256 * 4)?,
            exp_ids: DeviceBuf::alloc(r * 8 * 4)?,
            exp_weights: DeviceBuf::alloc(r * 8 * 4)?,
            moe_scratch_gu: DeviceBuf::alloc(r * 8 * 512 * 4)?,
            moe_scratch_aux: DeviceBuf::alloc(36 * 1024 * 1024)?,
            shexp_h: DeviceBuf::alloc(r * 512 * 4)?,
            shexp_out: DeviceBuf::alloc(r * 2048 * 4)?,
            shexp_scalar: DeviceBuf::alloc(r * 4)?,
            logits: DeviceBuf::alloc(n_vocab * 4)?,
            topk_ids: DeviceBuf::alloc(64 * 4)?,
            topk_probs: DeviceBuf::alloc(64 * 4)?,
            topk_entropy: DeviceBuf::alloc(4)?,
            topk_margin: DeviceBuf::alloc(4)?,
            loop_drift: DeviceBuf::alloc(r * 4 * 4)?,
            batch_gdn_ptrs: DeviceBuf::alloc(64 * QWEN4_MAX_BATCH_DECODE * 2 * 8)?,
            batch_qsa_ptrs: DeviceBuf::alloc(
                32 * QWEN4_MAX_BATCH_DECODE * std::mem::size_of::<QsaBatchSlotGpu>(),
            )?,
            d_pos_batch: DeviceBuf::alloc(QWEN4_MAX_BATCH_DECODE * 4)?,
            batch_logits: DeviceBuf::alloc(QWEN4_MAX_BATCH_DECODE * n_vocab * 4)?,
            sample_params_dev: DeviceBuf::alloc(
                QWEN4_BATCH_SPEC_MAX_ROWS.max(QWEN4_MAX_BATCH_DECODE)
                    * std::mem::size_of::<SampleTopKpParamsGpu>(),
            )?,
            sample_out_ids: DeviceBuf::alloc(
                QWEN4_BATCH_SPEC_MAX_ROWS.max(QWEN4_MAX_BATCH_DECODE) * 4,
            )?,
            pen_descs_dev: DeviceBuf::alloc(
                QWEN4_BATCH_SPEC_MAX_ROWS.max(QWEN4_MAX_BATCH_DECODE)
                    * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
            )?,
            pen_ids_dev: DeviceBuf::alloc(QWEN4_MAX_BATCH_DECODE * QWEN4_PENALTY_MAX_UNIQUE * 4)?,
            pen_counts_dev: DeviceBuf::alloc(
                QWEN4_MAX_BATCH_DECODE * QWEN4_PENALTY_MAX_UNIQUE * 2,
            )?,
        })
    }
}

/// Compute exact Qwen4 PLE 16-head n-gram row indices matching `Qwen4MoeTextNGramEmbedding.forward`.
pub fn compute_ple_row_ids(
    tokens: &[u32],
    prev_ctx: &mut [u32; 2],
    eos_id: u32,
    ple: &Qwen4PleLayerWeights,
) -> Vec<u64> {
    let n = tokens.len();
    let mut hist = Vec::with_capacity(n + 2);
    hist.push(prev_ctx[0]);
    hist.push(prev_ctx[1]);
    hist.extend_from_slice(tokens);

    // Update prev_ctx for next call
    if n >= 2 {
        *prev_ctx = [tokens[n - 2], tokens[n - 1]];
    } else if n == 1 {
        *prev_ctx = [prev_ctx[1], tokens[0]];
    }

    // Track segment_start (inclusive) after every `eos_id`
    let total = hist.len();
    let mut seg_start = vec![0usize; total];
    let mut last_eos: isize = -1;
    for i in 0..total {
        seg_start[i] = (last_eos + 1) as usize;
        if hist[i] == eos_id {
            last_eos = i as isize;
        }
    }

    let m0 = ple.multipliers[0];
    let m1 = ple.multipliers[1];
    let m2 = ple.multipliers[2];

    let mut row_ids = Vec::with_capacity(n * 16);
    for i in 2..total {
        let pos_in_seg = i.saturating_sub(seg_start[i]);
        let s0 = hist[i] as i64;
        let s1 = if pos_in_seg >= 1 { hist[i - 1] } else { eos_id } as i64;
        let s2 = if pos_in_seg >= 2 { hist[i - 2] } else { eos_id } as i64;

        let h2 = s0.wrapping_mul(m0) ^ s1.wrapping_mul(m1);
        let h3 = h2 ^ s2.wrapping_mul(m2);

        for head in 0..8 {
            let v = ple.vocab_sizes[head];
            let r = h2.rem_euclid(v) + ple.offsets[head];
            row_ids.push(r as u64);
        }
        for head in 8..16 {
            let v = ple.vocab_sizes[head];
            let r = h3.rem_euclid(v) + ple.offsets[head];
            row_ids.push(r as u64);
        }
    }
    row_ids
}

/// Lazily allocated compact zero-snapshot log & batched-verify scratch for Qwen4 DFlash2 (~164 MiB vs ~800 MiB!).
struct Qwen4SpecSnapBuf {
    /// Pre-step S_0 backup `[n_lin, 32, 128, 128]` F32 (108 MiB) for exact mid-block TIR double-rollback safety
    gdn_ssm_base: DeviceBuf,
    /// Compact pre-normalized verify log `[n_lin, QDF2_BLOCK, log_row_elems]` F32 (~10.2 MiB vs 756 MiB ssm_snaps!)
    gdn_log_all: DeviceBuf,
    /// Contiguous per-visit conv snapshots `[n_lin, QDF2_MAX_DRAFTS, 8192, 3]` F32 (~36 MiB) for 1-launch GPU rollback!
    gdn_conv_snaps_all: DeviceBuf,
    /// Number of linear visits allocated
    n_lin_alloc: usize,
    /// Elements per row in `gdn_log_all`: `(num_k_heads + num_v_heads) * 128 + 2 * num_v_heads`
    log_row_elems: usize,
    /// Elements per step in `gdn_conv_snaps_all`: `conv_dim * 3`
    conv_step_elems: usize,
    /// `[QDF2_MAX_DRAFTS, 8192, 9]` F32 (~2 MiB)
    ple_conv_snaps: DeviceBuf,
    /// `[QDF2_BLOCK, n_vocab]` F32 (~7.95 MiB)
    verify_logits: DeviceBuf,
    /// `[QDF2_BLOCK]` i32 (32 B)
    verify_argmax: DeviceBuf,
}

/// Compact multi-lane Batched DFlash2 scratch (`B <= 6, K <= 4 -> 24 rows`, ~95.5 MiB total VRAM!).
struct Qwen4BatchSpecBuf {
    /// `[n_lin, MAX_B * MAX_K, log_row_elems]` F32 (~17.1 MiB at n_lin=30)
    gdn_log_all: DeviceBuf,
    /// `[n_lin, MAX_B, MAX_K - 1, conv_step_elems]` F32 (~50.6 MiB at n_lin=30)
    gdn_conv_snaps_all: DeviceBuf,
    /// `[MAX_B, MAX_K - 1, 8192, 9]` F32 (~5.1 MiB)
    ple_conv_snaps: DeviceBuf,
    /// `[MAX_B * MAX_K, n_vocab]` F32 (~22.7 MiB)
    verify_logits: DeviceBuf,
    /// `[MAX_B * MAX_K]` i32 (96 B)
    verify_argmax: DeviceBuf,
    /// `[MAX_B]` i32 per-lane accepted token counts for 2-launch GPU commit/rollback
    keep_lens_dev: DeviceBuf,
    n_lin_alloc: usize,
    log_row_elems: usize,
    conv_step_elems: usize,
}

impl Qwen4BatchSpecBuf {
    fn alloc(w: &Qwen4Weights, max_passes: usize) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        let (_, base_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        let n_lin = if max_passes <= 1 {
            base_lin
        } else {
            base_lin.max(g.num_linear_visits).max(54)
        };
        let log_row_elems =
            (g.ssm_key_heads + g.ssm_val_heads) * g.ssm_head_dim + 2 * g.ssm_val_heads;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_elems = conv_dim * (g.ssm_conv_kernel - 1);
        let gdn_log_all = DeviceBuf::alloc(n_lin * QWEN4_BATCH_SPEC_MAX_ROWS * log_row_elems * 4)?;
        let gdn_conv_snaps_all = DeviceBuf::alloc(
            n_lin * QWEN4_BATCH_SPEC_MAX_B * (QWEN4_BATCH_SPEC_MAX_K - 1) * conv_step_elems * 4,
        )?;
        let ple_conv_snaps = DeviceBuf::alloc(
            QWEN4_BATCH_SPEC_MAX_B * (QWEN4_BATCH_SPEC_MAX_K - 1) * g.hc_count * g.n_embd * 9 * 4,
        )?;
        let verify_logits = DeviceBuf::alloc(QWEN4_BATCH_SPEC_MAX_ROWS * g.n_vocab * 4)?;
        let verify_argmax = DeviceBuf::alloc(QWEN4_BATCH_SPEC_MAX_ROWS * 4)?;
        let keep_lens_dev = DeviceBuf::alloc(QWEN4_BATCH_SPEC_MAX_B * 4)?;
        Ok(Self {
            gdn_log_all,
            gdn_conv_snaps_all,
            ple_conv_snaps,
            verify_logits,
            verify_argmax,
            keep_lens_dev,
            n_lin_alloc: n_lin,
            log_row_elems,
            conv_step_elems,
        })
    }
}

impl Qwen4SpecSnapBuf {
    fn alloc(w: &Qwen4Weights, max_passes: usize) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        let (_, base_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        let n_lin = if max_passes <= 1 {
            base_lin
        } else {
            base_lin.max(g.num_linear_visits).max(54)
        };
        let ssm_step_bytes = g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * 4;
        let log_row_elems =
            (g.ssm_key_heads + g.ssm_val_heads) * g.ssm_head_dim + 2 * g.ssm_val_heads;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_elems = conv_dim * (g.ssm_conv_kernel - 1);
        let gdn_ssm_base = DeviceBuf::alloc(n_lin * ssm_step_bytes)?;
        let gdn_log_all = DeviceBuf::alloc(n_lin * QDF2_BLOCK * log_row_elems * 4)?;
        let gdn_conv_snaps_all = DeviceBuf::alloc(n_lin * QDF2_MAX_DRAFTS * conv_step_elems * 4)?;
        let ple_conv_snaps = DeviceBuf::alloc(QDF2_MAX_DRAFTS * g.hc_count * g.n_embd * 9 * 4)?;
        let verify_logits = DeviceBuf::alloc(QDF2_BLOCK * g.n_vocab * 4)?;
        let verify_argmax = DeviceBuf::alloc(QDF2_BLOCK * 4)?;
        Ok(Self {
            gdn_ssm_base,
            gdn_log_all,
            gdn_conv_snaps_all,
            n_lin_alloc: n_lin,
            log_row_elems,
            conv_step_elems,
            ple_conv_snaps,
            verify_logits,
            verify_argmax,
        })
    }
}

/// Speculative decoding method selected for a Qwen4 executor.
///
/// Exactly one method may be active at a time (mutual exclusion is the
/// point of the selector): `Dflash2` is the external 5-layer draft model,
/// `Mtp` is the model's own NextN/MTP head (runtime lands in Phase 2 —
/// selecting it currently hard-fails at startup, never silently falls
/// back), and `None` disables speculative decoding entirely.
///
/// When no explicit selection is made, the method is *derived* from the
/// legacy flags exactly as before this enum existed: attaching a DFlash2
/// drafter (via `--qwen4-dflash2`, `--load-dflash2`, the profile, or the
/// `BARBATOS_QWEN4_DFLASH2` env var) selects `Dflash2`; otherwise `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecMethod {
    Dflash2,
    Mtp,
    #[default]
    None,
}

impl SpecMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecMethod::Dflash2 => "dflash2",
            SpecMethod::Mtp => "mtp",
            SpecMethod::None => "none",
        }
    }

    /// Parse the canonical CLI/profile spelling (`dflash2` | `mtp` | `none`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "dflash2" => Some(SpecMethod::Dflash2),
            "mtp" => Some(SpecMethod::Mtp),
            "none" => Some(SpecMethod::None),
            _ => None,
        }
    }
}

pub struct Qwen4Executor {
    executor_uid: u64,
    pub weights: Arc<Qwen4Weights>,
    pub stream: CudaStream,
    scratch: Qwen4Scratch,
    pub loop_cfg: Qwen4LoopConfig,
    /// Maximum loop passes (`1..=3`) supported by this executor & its allocated slots/spec buffers.
    pub max_passes: usize,
    /// Optional Open-Channel v4 pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`, `T=3`, `L12..27`).
    pub loop_v4: Option<Arc<Qwen4LoopAdapterV4>>,
    /// Optional native Blackwell GPU Qwen4 DFlash2 Block-8 speculative drafter.
    pub dflash2: Option<Qwen4Dflash2Runtime>,
    /// Optional MTP (NextN) head runtime, attached via `attach_mtp`.
    /// Per-slot MTP state is lazy (see `Qwen4SlotStateGpu::mtp`); nothing
    /// per-slot is allocated here.
    pub mtp: Option<crate::qwen4_mtp::Qwen4MtpRuntime>,
    /// Selected speculative decoding method (see `SpecMethod`). Derived on
    /// drafter attach; an explicit startup selection overrides it via
    /// `set_spec_method`. All speculative entry points gate on this, so
    /// `SpecMethod::None` disables speculation even if a drafter is loaded.
    pub spec_method: SpecMethod,
    /// Lazily allocated per-step GDN/PLE snapshot + batched verify logits scratch.
    spec_snap: Option<Qwen4SpecSnapBuf>,
    /// Multi-lane Batched DFlash2 verify/commit scratch (~95.5 MiB).
    batch_spec: Option<Qwen4BatchSpecBuf>,
    /// Ownership & bounds tracking for `rollback_to_verify_step` safety.
    last_spec_slot_uid: Option<u64>,
    last_spec_verify_rows: usize,
    last_spec_was_batch: bool,
    /// Reusable host buffer for block-verify PLE gather (zero heap alloc per verify step).
    ple_verify_host: Vec<f32>,
    /// Cached Blackwell CUDA Graphs for continuous-batching `B=2..=6` 1-tok decode steps keyed by `(cfg_key, slot_uids)`!
    batch_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, Vec<u64>), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for Batched DFlash2 verify (`B=2..=6, K=2..=4`) keyed by `(cfg_key, k_steps, slot_uids)`!
    batch_spec_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, usize, Vec<u64>), CudaGraphExec>,
    /// Runtime-tunable DFlash2 max batch size (`BARBATOS_DF2_MAX_BATCH`, default 3, clamped `1..=12`).
    pub df2_max_batch: usize,
    /// Runtime-tunable DFlash2 single-lane draft confidence threshold (`BARBATOS_DF2_DRAFT_CONF`, default 0.55).
    pub df2_draft_conf: f32,
    /// Runtime-tunable DFlash2 batched confidence threshold (`BARBATOS_DF2_BATCH_CONF`, default 0.70).
    pub df2_batch_conf: f32,
}

impl Qwen4Executor {
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        Self::new_with_max_passes(weights, 3)
    }

    #[inline]
    fn effective_passes(&self) -> usize {
        self.loop_cfg.passes.clamp(1, self.max_passes.max(1))
    }

    pub fn loop_fingerprint(&self) -> Qwen4LoopFingerprint {
        let v4_uid = self.loop_v4.as_ref().map(|a| a.adapter_uid).unwrap_or(0);
        Qwen4LoopFingerprint::from_cfg(&self.loop_cfg, self.effective_passes(), v4_uid)
    }

    fn graph_config_key(&self, do_df2: bool) -> Qwen4GraphConfigKey {
        let eff_passes = self.effective_passes();
        let (adapter_uid, v4_cd_omega_bits) = self
            .loop_v4
            .as_ref()
            .map(|a| (a.adapter_uid, a.loop_cd_omega.to_bits()))
            .unwrap_or((0, 0));
        let (dflash2_uid, tap_mode, tap_first_pass) = self
            .dflash2
            .as_ref()
            .map(|df| {
                let tm = match df.tap_mode {
                    Qwen4TapMode::NextAttnHc => 1u8,
                    Qwen4TapMode::OutputHc => 2u8,
                    Qwen4TapMode::HcMean => 3u8,
                };
                (df.dflash2_uid, tm, df.tap_first_pass)
            })
            .unwrap_or((0, 0, false));
        Qwen4GraphConfigKey {
            executor_uid: self.executor_uid,
            loop_start: self.loop_cfg.loop_start,
            loop_end: self.loop_cfg.loop_end,
            eff_passes,
            alpha_bits: self.loop_cfg.alpha.to_bits(),
            adaptive_blend: self.loop_cfg.adaptive_blend,
            adapter_uid,
            v4_cd_omega_bits,
            dflash2_uid,
            do_df2,
            tap_mode,
            tap_first_pass,
        }
    }

    fn validate_tokens(&self, tokens: &[u32], allow_empty: bool) -> Result<()> {
        if !allow_empty && tokens.is_empty() {
            bail!("Qwen4Executor: empty token slice");
        }
        let n_vocab = self.weights.geometry.n_vocab;
        for (i, &t) in tokens.iter().enumerate() {
            if (t as usize) >= n_vocab {
                bail!("Qwen4Executor: token[{i}]={t} out of bounds (n_vocab={n_vocab})");
            }
        }
        Ok(())
    }

    fn ple_layer_idx(&self) -> Result<Option<usize>> {
        match self.weights.geometry.ple {
            Some(ref ple_spec) => {
                if ple_spec.layer_idx >= self.weights.layers.len() {
                    bail!(
                        "Qwen4 PLE layer_idx={} >= layers.len()={}",
                        ple_spec.layer_idx,
                        self.weights.layers.len()
                    );
                }
                Ok(Some(ple_spec.layer_idx))
            }
            None => Ok(None),
        }
    }

    pub fn new_with_max_passes(weights: Arc<Qwen4Weights>, max_passes: usize) -> Result<Self> {
        let max_passes = max_passes.clamp(1, 3);
        let stream = CudaStream::new()?;
        let scratch = Qwen4Scratch::alloc(QWEN4_MAX_EXEC_ROWS, weights.geometry.n_vocab)?;
        let mut loop_cfg = Qwen4LoopConfig::from_weights(&weights);
        let mut loop_v4 = None;
        if max_passes > 1 {
            if let Ok(path) = std::env::var("BARBATOS_QWEN4_LOOP_ADAPTER") {
                let trimmed = path.trim();
                if !trimmed.is_empty() {
                    let adp = Arc::new(Qwen4LoopAdapterV4::load(
                        std::path::Path::new(trimmed),
                        &stream,
                    )?);
                    if adp.entry_rank > 256 || adp.max_mixer_rank > 256 {
                        bail!(
                            "v4 loop adapter rank ({} / {}) exceeds hc_z scratch capacity 256",
                            adp.entry_rank,
                            adp.max_mixer_rank
                        );
                    }
                    if adp.hc_count != weights.geometry.hc_count
                        || adp.hidden_size != weights.geometry.n_embd
                    {
                        bail!(
                            "v4 loop adapter geometry ({}x{}) != model geometry ({}x{})",
                            adp.hc_count,
                            adp.hidden_size,
                            weights.geometry.hc_count,
                            weights.geometry.n_embd
                        );
                    }
                    if adp.core_end > weights.geometry.n_layers {
                        bail!(
                            "v4 loop adapter core_end={} > model n_layers={}",
                            adp.core_end,
                            weights.geometry.n_layers
                        );
                    }
                    loop_cfg.loop_start = adp.core_start;
                    loop_cfg.loop_end = adp.core_end;
                    loop_cfg.passes = adp.num_passes.clamp(1, max_passes);
                    loop_cfg.alpha = 1.0;
                    loop_v4 = Some(adp);
                }
            }
        }
        if let Some(env_p) = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            loop_cfg.passes = env_p.clamp(1, max_passes);
        } else {
            loop_cfg.passes = loop_cfg.passes.clamp(1, max_passes);
        }
        let qsa_split_k = match std::env::var("BARBATOS_QSA_SPLIT_K") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<i32>() {
                Ok(sk) if matches!(sk, 8 | 16 | 32) => {
                    barbatos_cuda_sys::set_qsa_split_k(sk);
                    Some(sk)
                }
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_QSA_SPLIT_K (expected 8, 16, or 32)"
                    );
                    None
                }
            },
            _ => None,
        };
        let moe_m_tile = match std::env::var("BARBATOS_MOE_M_TILE") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<i32>() {
                Ok(mt) if matches!(mt, 0 | 32 | 64 | 128) => {
                    barbatos_cuda_sys::set_moe_m_tile(mt);
                    Some(mt)
                }
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_MOE_M_TILE (expected 0, 32, 64, or 128)"
                    );
                    None
                }
            },
            _ => None,
        };
        let (df2_max_batch, df2_max_batch_from_env) = match std::env::var("BARBATOS_DF2_MAX_BATCH")
        {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<usize>() {
                Ok(v) if (1..=12).contains(&v) => (v, true),
                Ok(v) => {
                    let clamped = v.clamp(1, 12);
                    tracing::warn!(
                        raw = %raw,
                        clamped,
                        "Clamped BARBATOS_DF2_MAX_BATCH to 1..=12"
                    );
                    (clamped, true)
                }
                Err(_) => {
                    tracing::warn!(
                        raw = %raw,
                        "Ignoring invalid BARBATOS_DF2_MAX_BATCH (using default 3)"
                    );
                    (3, false)
                }
            },
            _ => (3, false),
        };
        let (df2_draft_conf, df2_draft_conf_from_env) =
            match std::env::var("BARBATOS_DF2_DRAFT_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_DRAFT_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_DRAFT_CONF (using default 0.55)"
                        );
                        (0.55, false)
                    }
                },
                _ => (0.55, false),
            };
        let (df2_batch_conf, df2_batch_conf_from_env) =
            match std::env::var("BARBATOS_DF2_BATCH_CONF") {
                Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f32>() {
                    Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => (v, true),
                    Ok(v) if v.is_finite() => {
                        let clamped = v.clamp(0.0, 1.0);
                        tracing::warn!(
                            raw = %raw,
                            clamped,
                            "Clamped BARBATOS_DF2_BATCH_CONF to 0.0..=1.0"
                        );
                        (clamped, true)
                    }
                    _ => {
                        tracing::warn!(
                            raw = %raw,
                            "Ignoring invalid BARBATOS_DF2_BATCH_CONF (using default 0.70)"
                        );
                        (0.70, false)
                    }
                },
                _ => (0.70, false),
            };
        tracing::info!(
            qsa_split_k = ?qsa_split_k,
            moe_m_tile = ?moe_m_tile,
            df2_max_batch,
            df2_max_batch_from_env,
            df2_draft_conf,
            df2_draft_conf_from_env,
            df2_batch_conf,
            df2_batch_conf_from_env,
            "Qwen4Executor runtime knobs initialized"
        );
        let mut exec = Self {
            executor_uid: NEXT_QWEN4_EXEC_UID.fetch_add(1, Ordering::Relaxed),
            weights,
            stream,
            scratch,
            loop_cfg,
            max_passes,
            loop_v4,
            dflash2: None,
            mtp: None,
            spec_method: SpecMethod::None,
            spec_snap: None,
            batch_spec: None,
            last_spec_slot_uid: None,
            last_spec_verify_rows: 0,
            last_spec_was_batch: false,
            ple_verify_host: Vec::new(),
            batch_graphs: std::collections::HashMap::new(),
            batch_spec_graphs: std::collections::HashMap::new(),
            df2_max_batch,
            df2_draft_conf,
            df2_batch_conf,
        };
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(exec.loop_fingerprint());
        if let Ok(df_path) = std::env::var("BARBATOS_QWEN4_DFLASH2") {
            let trimmed = df_path.trim();
            if !trimmed.is_empty() {
                let _ = exec.attach_dflash2(std::path::Path::new(trimmed))?;
            }
        }
        Ok(exec)
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` onto GPU + allocate per-step verify snapshots.
    pub fn attach_dflash2(&mut self, dir: &std::path::Path) -> Result<u64> {
        let df_w = Qwen4Dflash2Weights::load(dir, &self.weights, &self.stream)?;
        let vram = df_w.total_vram_bytes;
        let rt = Qwen4Dflash2Runtime::new(df_w)?;
        if self.spec_snap.is_none() {
            self.spec_snap = Some(Qwen4SpecSnapBuf::alloc(&self.weights, self.max_passes)?);
        }
        if self.batch_spec.is_none() {
            self.batch_spec = Some(Qwen4BatchSpecBuf::alloc(&self.weights, self.max_passes)?);
        }
        self.dflash2 = Some(rt);
        // Derived selection: attaching a drafter selects DFlash2, exactly
        // the pre-selector behavior. An explicit `--spec` selection applied
        // afterwards via `set_spec_method` wins over this.
        self.spec_method = SpecMethod::Dflash2;
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        Ok(vram)
    }

    /// Load the pack's MTP (NextN) head and attach its runtime. Bails
    /// clearly when the pack carries no MTP head. Allocates NOTHING
    /// per-slot (slot MTP state is lazy via `ensure_mtp_state`), selects
    /// `SpecMethod::Mtp`, and returns the MTP weights' VRAM bytes.
    pub fn attach_mtp(&mut self) -> Result<u64> {
        let mw = crate::qwen4_weights::Qwen4MtpWeights::load(
            &self.weights.pack,
            &self.weights.geometry,
            &self.stream,
        )?;
        let vram = mw.total_vram_bytes as u64;
        let rt = crate::qwen4_mtp::Qwen4MtpRuntime::new(mw, self.weights.geometry.n_vocab)?;
        if self.spec_snap.is_none() {
            self.spec_snap = Some(Qwen4SpecSnapBuf::alloc(&self.weights, self.max_passes)?);
        }
        self.mtp = Some(rt);
        self.spec_method = SpecMethod::Mtp;
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        Ok(vram)
    }

    /// Whether the MTP head runtime is attached.
    pub fn mtp_loaded(&self) -> bool {
        self.mtp.is_some()
    }

    /// Produce up to `n_drafts` chained MTP draft tokens for `slot`,
    /// starting from `anchor_token` and the slot's captured MTP hidden.
    /// Ensures the slot's lazy MTP state; bails when no hidden has been
    /// captured yet (a target forward must run first).
    pub fn mtp_draft_block(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        n_drafts: usize,
    ) -> Result<Vec<u32>> {
        slot.ensure_mtp_state(&self.weights, &self.stream)?;
        let has_hidden = slot
            .mtp
            .as_ref()
            .map(|m| m.has_hidden)
            .unwrap_or(false);
        if !has_hidden {
            bail!(
                "mtp_draft_block: slot has no captured MTP hidden yet \
                 (run a target forward with SpecMethod::Mtp first)"
            );
        }
        let rt = self
            .mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("mtp_draft_block: MTP runtime not attached"))?;
        rt.draft_block(&self.weights, slot, anchor_token, n_drafts, &self.stream)
    }

    /// Apply an explicit speculative-method selection (from `--spec` or the
    /// hardware profile). Hard-fails rather than silently degrading:
    /// `Mtp` succeeds iff the MTP head is attached, and `Dflash2` requires
    /// an already-attached drafter.
    pub fn set_spec_method(&mut self, method: SpecMethod) -> Result<()> {
        match method {
            SpecMethod::Mtp => {
                if self.mtp.is_none() {
                    bail!(
                        "--spec mtp requires an attached MTP head \
                         (pack must carry mtp.* tensors; attach via attach_mtp)"
                    );
                }
                self.spec_method = SpecMethod::Mtp;
            }
            SpecMethod::Dflash2 => {
                if self.dflash2.is_none() {
                    bail!(
                        "--spec dflash2 requires an attached DFlash2 drafter \
                         (--qwen4-dflash2 <dir> or BARBATOS_QWEN4_DFLASH2)"
                    );
                }
                self.spec_method = SpecMethod::Dflash2;
            }
            SpecMethod::None => {
                self.spec_method = SpecMethod::None;
            }
        }
        Ok(())
    }

    /// Attach a loaded Open-Channel `v4` pure-recurrence loop adapter and update `loop_cfg` to match.
    pub fn set_loop_v4_adapter(&mut self, adapter: Arc<Qwen4LoopAdapterV4>) -> Result<()> {
        if self.max_passes < 1 {
            bail!("executor max_passes={} must be >= 1", self.max_passes);
        }
        if adapter.entry_rank > 256 || adapter.max_mixer_rank > 256 {
            bail!(
                "v4 loop adapter rank ({} / {}) exceeds hc_z scratch capacity 256",
                adapter.entry_rank,
                adapter.max_mixer_rank
            );
        }
        if adapter.hc_count != self.weights.geometry.hc_count
            || adapter.hidden_size != self.weights.geometry.n_embd
        {
            bail!(
                "v4 loop adapter geometry ({}x{}) != model geometry ({}x{})",
                adapter.hc_count,
                adapter.hidden_size,
                self.weights.geometry.hc_count,
                self.weights.geometry.n_embd
            );
        }
        if adapter.core_end > self.weights.geometry.n_layers {
            bail!(
                "v4 loop adapter core_end={} > model n_layers={}",
                adapter.core_end,
                self.weights.geometry.n_layers
            );
        }
        self.loop_cfg.loop_start = adapter.core_start;
        self.loop_cfg.loop_end = adapter.core_end;
        self.loop_cfg.passes = std::env::var("BARBATOS_QWEN4_DEFAULT_PASSES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(adapter.num_passes)
            .clamp(1, self.max_passes);
        self.loop_cfg.alpha = 1.0;
        self.loop_v4 = Some(adapter);
        self.batch_graphs.clear();
        self.batch_spec_graphs.clear();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(self.loop_fingerprint());
        Ok(())
    }

    fn run_hc_pre(
        g: &barbatos_loader::Qwen4ModelGeometry,
        scratch: &mut Qwen4Scratch,
        stream: &CudaStream,
        hc: &Qwen4HcWeights,
        rows: i32,
        compute_inject: bool,
        pre_normed_q8: bool,
    ) -> Result<()> {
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
                return Ok(());
            }
            if !pre_normed_q8 {
                if (h_dim & 31) == 0 {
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
            return Ok(());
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
            return Ok(());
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
        Ok(())
    }

    /// Execute one chunk (`rows <= QWEN4_MAX_EXEC_ROWS`) through all visits (40 layers w/ loop),
    /// leaving final `[rows, 2048]` hidden states in `scratch.branch_in` and last-token logits in `scratch.logits`.
    /// When DFlash2 is attached, captures the 5 target taps and commits them into `slot.dflash2`.
    pub fn forward_chunk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<()> {
        self.forward_chunk_with_taps(slot, tokens, compute_last_logits, true)
    }

    /// Execute one chunk with explicit control over DFlash2 target tap capture/commit.
    /// Non-tail prefill chunks (>512 tok before prompt end) pass `capture_dflash_taps = false`
    /// to skip wasted 5-layer DFlash2 KV projections that would be overwritten in the 4096-tok ring.
    pub fn forward_chunk_with_taps(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
        capture_dflash_taps: bool,
    ) -> Result<()> {
        self.validate_tokens(tokens, true)?;
        if !tokens.is_empty() && self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        let pos0 = slot.pos;
        let do_df2 = capture_dflash_taps
            && self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some();
        self.forward_chunk_inner(
            Qwen4SlotTarget::Single(slot),
            tokens,
            compute_last_logits,
            false,
            false,
            None,
            false,
            do_df2,
        )?;
        if do_df2 {
            let n_layers = self.dflash2.as_ref().unwrap().weights.layers.len();
            if slot.dflash2.is_none() {
                slot.dflash2 = Some(Qwen4Dflash2SlotState::alloc(n_layers, &self.stream)?);
            }
            if let (Some(ref mut df2), Some(ref mut df2_slot)) =
                (self.dflash2.as_mut(), slot.dflash2.as_mut())
            {
                df2.commit_taps(df2_slot, 0, tokens.len(), pos0, &self.stream)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_inner(
        &mut self,
        mut target: Qwen4SlotTarget<'_, '_>,
        tokens: &[u32],
        compute_last_logits: bool,
        use_dpos: bool,
        ple_preloaded: bool,
        topk_in_stream: Option<usize>,
        capture_spec_snaps: bool,
        capture_dflash_taps: bool,
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        if rows > QWEN4_MAX_EXEC_ROWS {
            bail!("chunk rows {rows} > QWEN4_MAX_EXEC_ROWS {QWEN4_MAX_EXEC_ROWS}");
        }
        self.validate_tokens(tokens, false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let is_batch = matches!(target, Qwen4SlotTarget::Batch(_));
        let is_batch_spec = matches!(target, Qwen4SlotTarget::BatchSpec { .. });
        let pos_start: i32 = match &target {
            Qwen4SlotTarget::Single(slot) => {
                let end = slot
                    .pos
                    .checked_add(rows)
                    .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
                if end > slot.max_ctx || end > max_supported_ctx {
                    bail!(
                        "Qwen4SlotStateGpu context overflow in prefill: pos={} + rows={} > max_ctx={} (limit={max_supported_ctx})",
                        slot.pos,
                        rows,
                        slot.max_ctx
                    );
                }
                slot.pos as i32
            }
            Qwen4SlotTarget::Batch(slots) => {
                if slots.len() != rows || rows > QWEN4_MAX_BATCH_DECODE {
                    bail!(
                        "Qwen4 batch size mismatch: slots={} tokens={} (max={QWEN4_MAX_BATCH_DECODE})",
                        slots.len(),
                        rows
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(1).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} + 1 > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                let k = *k_steps;
                if slots.is_empty()
                    || slots.len() > QWEN4_BATCH_SPEC_MAX_B
                    || k < 2
                    || k > QWEN4_BATCH_SPEC_MAX_K
                    || slots.len() * k != rows
                {
                    bail!(
                        "Qwen4 batch-spec size mismatch: slots={} k={k} rows={rows}",
                        slots.len()
                    );
                }
                for (bi, s) in slots.iter().enumerate() {
                    let end = s.pos.checked_add(k).ok_or_else(|| {
                        anyhow::anyhow!("Qwen4SlotStateGpu[batch-spec {bi}] pos overflow")
                    })?;
                    if end > s.max_ctx || end > max_supported_ctx {
                        bail!(
                            "Qwen4SlotStateGpu[batch-spec {bi}] context overflow: pos={} + k={k} > max_ctx={} (limit={max_supported_ctx})",
                            s.pos,
                            s.max_ctx
                        );
                    }
                }
                0
            }
        };
        let eff_passes = self.effective_passes();
        let ple_layer_idx = self.ple_layer_idx()?;
        if eff_passes > 1 {
            if let Some(ple_idx) = ple_layer_idx {
                if self.loop_cfg.loop_start <= ple_idx {
                    bail!(
                        "Invalid Qwen4 loop_start={} (must be > PLE layer_idx={ple_idx} so PLE layer is outside loop)",
                        self.loop_cfg.loop_start
                    );
                }
            }
        }
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        match &mut target {
            Qwen4SlotTarget::Single(slot) => slot.last_loop_fp = cur_fp,
            Qwen4SlotTarget::Batch(slots) | Qwen4SlotTarget::BatchSpec { slots, .. } => {
                for s in slots.iter_mut() {
                    s.last_loop_fp = cur_fp;
                }
            }
        }
        let g = self.weights.geometry.clone();
        let st = self.stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let rows_i = rows as i32;

        // Build active visit schedule from runtime `loop_cfg` (clamped to executor/slot capacity)
        let (visits, n_lin_visits, n_full_visits) =
            barbatos_loader::Qwen4ModelGeometry::build_visits(
                g.n_layers,
                self.loop_cfg.loop_start,
                self.loop_cfg.loop_end,
                eff_passes,
                &g.full_pattern,
            );
        match &target {
            Qwen4SlotTarget::Single(slot) => {
                if n_lin_visits > slot.gdn_ssm.len()
                    || n_lin_visits > slot.gdn_conv.len()
                    || n_full_visits > slot.qsa_k.len()
                {
                    bail!(
                        "Qwen4SlotStateGpu capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                        slot.gdn_ssm.len(),
                        slot.qsa_k.len()
                    );
                }
            }
            Qwen4SlotTarget::Batch(slots) | Qwen4SlotTarget::BatchSpec { slots, .. } => {
                for (bi, s) in slots.iter().enumerate() {
                    if n_lin_visits > s.gdn_ssm.len()
                        || n_lin_visits > s.gdn_conv.len()
                        || n_full_visits > s.qsa_k.len()
                    {
                        bail!(
                            "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                            s.gdn_ssm.len(),
                            s.qsa_k.len()
                        );
                    }
                }
            }
        }

        // In multi-slot continuous batching mode, upload `[n_lin][B]` conv & SSM pointers in ONE tiny H2D copy
        // (skipped during CUDA Graph capture when caller already staged `batch_gdn_ptrs`!).
        if !ple_preloaded {
            let batch_slots_opt = match &target {
                Qwen4SlotTarget::Batch(slots) => Some(&**slots),
                Qwen4SlotTarget::BatchSpec { slots, .. } => Some(&**slots),
                Qwen4SlotTarget::Single(_) => None,
            };
            if let Some(slots) = batch_slots_opt {
                let b_len = slots.len();
                let mut ptrs_h = Vec::with_capacity(n_lin_visits * b_len * 2);
                for lin_idx in 0..n_lin_visits {
                    for s in slots.iter() {
                        ptrs_h.push(s.gdn_conv[lin_idx].as_ptr() as u64);
                    }
                }
                for lin_idx in 0..n_lin_visits {
                    for s in slots.iter() {
                        ptrs_h.push(s.gdn_ssm[lin_idx].as_ptr() as u64);
                    }
                }
                let ptrs_bytes = ptrs_h
                    .len()
                    .checked_mul(8)
                    .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
                if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
                    bail!(
                        "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                        self.scratch.batch_gdn_ptrs.bytes()
                    );
                }
                unsafe {
                    self.scratch.batch_gdn_ptrs.copy_from_host_async(
                        std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_bytes),
                        &self.stream,
                    )?;
                }
                if is_batch {
                    let mut qsa_h = Vec::with_capacity(n_full_visits * b_len);
                    for f_idx in 0..n_full_visits {
                        for s in slots.iter() {
                            qsa_h.push(QsaBatchSlotGpu {
                                k_cache: s.qsa_k[f_idx].as_ptr() as u64,
                                v_cache: s.qsa_v[f_idx].as_ptr() as u64,
                                idx_k_raw_cache: s.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                                idx_k_blk_cache: s.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                                max_ctx: s.max_ctx as i32,
                                pad: 0,
                            });
                        }
                    }
                    let qsa_bytes = qsa_h.len() * std::mem::size_of::<QsaBatchSlotGpu>();
                    if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
                        bail!(
                            "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B",
                            self.scratch.batch_qsa_ptrs.bytes()
                        );
                    }
                    unsafe {
                        self.scratch.batch_qsa_ptrs.copy_from_host_async(
                            std::slice::from_raw_parts(qsa_h.as_ptr() as *const u8, qsa_bytes),
                            &self.stream,
                        )?;
                    }
                    if !use_dpos {
                        let pos_h: Vec<i32> = slots.iter().map(|s| s.pos as i32).collect();
                        unsafe {
                            self.scratch.d_pos_batch.copy_from_host_async(
                                std::slice::from_raw_parts(
                                    pos_h.as_ptr() as *const u8,
                                    pos_h.len() * 4,
                                ),
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
        }

        // 0. Offloaded PLE gather (skipped during CUDA Graph capture when host already staged `scratch.ple_emb`!)
        let mut ple_inline: Option<Vec<f32>> = None;
        let ple_handle = if ple_preloaded {
            None
        } else if let Some(ple_w) =
            ple_layer_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref())
        {
            let row_ids = match &mut target {
                Qwen4SlotTarget::Single(slot) => {
                    compute_ple_row_ids(tokens, &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w)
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
            };
            if rows <= QWEN4_BATCH_SPEC_MAX_ROWS {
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

        // 1. Upload token IDs (skipped during CUDA Graph capture when host already staged `scratch.tok_ids`!) -> BF16 embed -> 4-stream HC expand
        if !ple_preloaded {
            let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let tok_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, tok_i32.len() * 4)
            };
            self.scratch
                .tok_ids
                .copy_from_host_async(tok_bytes, &self.stream)?;
        }
        check(unsafe {
            ffi::barbatos_embed_bf16_f32(
                self.weights.token_embd.as_ptr() as *const u16,
                self.scratch.tok_ids.as_ptr() as *const i32,
                self.scratch.x_emb.as_mut_ptr() as *mut f32,
                rows_i,
                h_dim,
                st,
            )
        })?;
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

        let mut ple_handle = ple_handle;
        static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROFILE_ON
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            && (!ple_preloaded || matches!(target, Qwen4SlotTarget::Batch(_)));
        let (
            mut t_v4,
            mut t_ple,
            mut t_hc,
            mut t_gdn_proj,
            mut t_gdn_rec,
            mut t_qsa_proj,
            mut t_qsa_attn,
            mut t_moe_r,
            mut t_moe_s,
            mut t_lm,
        ) = (
            0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );
        let mut prof_t0 = std::time::Instant::now();
        if prof {
            self.stream.sync()?;
            prof_t0 = std::time::Instant::now();
        }
        let prof_lap =
            |acc: &mut f64, t0: &mut std::time::Instant, stream: &CudaStream| -> Result<()> {
                if prof {
                    stream.sync()?;
                    *acc += t0.elapsed().as_secs_f64() * 1000.0;
                    *t0 = std::time::Instant::now();
                }
                Ok(())
            };

        let df2_tap_info: Option<([usize; 5], Qwen4TapMode, bool)> = if capture_dflash_taps
            && self.spec_method == SpecMethod::Dflash2
        {
            self.dflash2
                .as_ref()
                .map(|df| (df.weights.target_layers, df.tap_mode, df.tap_first_pass))
        } else {
            None
        };
        let should_tap_visit = |layer: usize, pass: usize, tap_first: bool| -> bool {
            let in_loop = eff_passes > 1
                && layer >= self.loop_cfg.loop_start
                && layer < self.loop_cfg.loop_end;
            if !in_loop {
                true
            } else if tap_first {
                pass == 0
            } else {
                pass + 1 == eff_passes
            }
        };

        let mut next_hc_normed = false;
        for (vi, v) in visits.iter().enumerate() {
            let l = v.layer;

            // Open-Channel v4 pure-recurrence pre-layer hooks (HCWorkspaceEntry at core_start & HCCrossPassMixer)
            if eff_passes > 1 {
                if let Some(ref v4) = self.loop_v4 {
                    let n_bytes = rows * (hc_dim as usize) * 4;
                    if v.pass == 0 && l == v4.core_start {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.loop_anchor.as_mut_ptr(),
                                self.scratch.h_cur.as_ptr(),
                                n_bytes,
                                st,
                            )
                        })?;
                    } else if v.pass >= 1 && l == v4.core_start {
                        let ep = v4.entry_pass(v.pass);
                        check(unsafe {
                            ffi::barbatos_qwen4_loop_v4_entry_prep_f32(
                                self.scratch.loop_anchor.as_ptr() as *const f32,
                                self.scratch.loop_s_prev.as_ptr() as *const f32,
                                v4.norm_a_w1p.as_ptr() as *const f32,
                                v4.norm_s_w1p.as_ptr() as *const f32,
                                self.scratch.loop_cat.as_mut_ptr() as *mut f32,
                                self.scratch.qkv_buf.as_mut_ptr() as *mut f32,
                                rows_i,
                                h_dim,
                                hc_c,
                                v4.s_hat_rms_match as i32,
                                v4.eps,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_bf16_gemm_f32(
                                v4.entry_a.as_ptr() as *const u16,
                                self.scratch.loop_cat.as_ptr() as *const f32,
                                self.scratch.hc_z.as_mut_ptr() as *mut f32,
                                rows_i,
                                v4.entry_rank as i32,
                                2 * hc_dim,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_bf16_gemm_f32(
                                v4.entry_b.as_ptr() as *const u16,
                                self.scratch.hc_z.as_ptr() as *const f32,
                                self.scratch.hc_up.as_mut_ptr() as *mut f32,
                                rows_i,
                                hc_dim,
                                v4.entry_rank as i32,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_loop_v4_entry_finish_f32(
                                self.scratch.loop_anchor.as_ptr() as *const f32,
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                self.scratch.hc_up.as_ptr() as *const f32,
                                ep.gs_tanh.as_ptr() as *const f32,
                                ep.gm_eff.as_ptr() as *const f32,
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                rows_i,
                                h_dim,
                                hc_c,
                                v4.delta_rms_match as i32,
                                v4.eps,
                                st,
                            )
                        })?;
                    }
                    if v.pass >= 1 {
                        if let Some(Some(mx)) = v4.mixers.get(l) {
                            let mp = &mx.passes[v.pass.saturating_sub(1).min(mx.passes.len() - 1)];
                            check(unsafe {
                                ffi::barbatos_qwen4_hc_group_rmsnorm_f32(
                                    self.scratch.loop_s_prev.as_ptr() as *const f32,
                                    mx.norm_w1p.as_ptr() as *const f32,
                                    self.scratch.h_norm.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    h_dim,
                                    hc_c,
                                    v4.eps,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_bf16_gemm_f32(
                                    mx.mix_a.as_ptr() as *const u16,
                                    self.scratch.h_norm.as_ptr() as *const f32,
                                    self.scratch.hc_z.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    mx.rank as i32,
                                    hc_dim,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_bf16_gemm_f32(
                                    mx.mix_b.as_ptr() as *const u16,
                                    self.scratch.hc_z.as_ptr() as *const f32,
                                    self.scratch.hc_up.as_mut_ptr() as *mut f32,
                                    rows_i,
                                    hc_dim,
                                    mx.rank as i32,
                                    st,
                                )
                            })?;
                            check(unsafe {
                                ffi::barbatos_qwen4_loop_v4_mixer_finish_f32(
                                    self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                    self.scratch.hc_up.as_ptr() as *const f32,
                                    mp.one_plus_dk_eff.as_ptr() as *const f32,
                                    mp.gamma_eff.as_ptr() as *const f32,
                                    rows_i,
                                    h_dim,
                                    hc_c,
                                    v4.delta_rms_match as i32,
                                    v4.eps,
                                    st,
                                )
                            })?;
                        }
                    }
                }
            }
            prof_lap(&mut t_v4, &mut prof_t0, &self.stream)?;

            let lw = &self.weights.layers[l];

            // Optional PLE injection at Layer 1 (before attn_hyper_connection, exact HF order!)
            if let Some(ref ple_w) = lw.ple {
                let run_ple = if ple_preloaded {
                    true
                } else {
                    let host_ple_opt = if let Some(buf) = ple_inline.take() {
                        Some(buf)
                    } else if let Some(handle) = ple_handle.take() {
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
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            ple_w.key_proj.as_ptr() as *const u16,
                            self.scratch.ple_emb.as_ptr() as *const f32,
                            self.scratch.ple_key.as_mut_ptr() as *mut f32,
                            rows_i,
                            hc_dim,
                            h_dim,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_bf16_gemm_f32(
                            ple_w.value_proj.as_ptr() as *const u16,
                            self.scratch.ple_emb.as_ptr() as *const f32,
                            self.scratch.ple_val.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            h_dim,
                            st,
                        )
                    })?;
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
                    match &mut target {
                        Qwen4SlotTarget::Single(slot) => {
                            if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                                let ple_snaps_ptr =
                                    self.spec_snap.as_mut().unwrap().ple_conv_snaps.as_mut_ptr()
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
                        Qwen4SlotTarget::Batch(slots) => {
                            let stride = hc_dim as usize;
                            for (bi, s) in slots.iter_mut().enumerate() {
                                check(unsafe {
                                    ffi::barbatos_qwen4_ple_dilated_conv_add_f32(
                                        (self.scratch.h_cur.as_mut_ptr() as *mut f32)
                                            .add(bi * stride),
                                        (self.scratch.ple_gated.as_ptr() as *const f32)
                                            .add(bi * stride),
                                        (self.scratch.h_norm.as_ptr() as *const f32)
                                            .add(bi * stride),
                                        ple_w.conv1d.as_ptr() as *const u16,
                                        s.ple_conv_hist.as_mut_ptr() as *mut f32,
                                        1,
                                        hc_dim,
                                        st,
                                    )
                                })?;
                            }
                        }
                        Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                            let k = *k_steps;
                            let stride = k * (hc_dim as usize);
                            let ple_lane_elems =
                                (QWEN4_BATCH_SPEC_MAX_K - 1) * (hc_dim as usize) * 9;
                            let ple_snaps_base =
                                self.batch_spec
                                    .as_mut()
                                    .expect("batch_spec allocated for BatchSpec")
                                    .ple_conv_snaps
                                    .as_mut_ptr() as *mut f32;
                            for (bi, s) in slots.iter_mut().enumerate() {
                                check(unsafe {
                                    ffi::barbatos_qwen4_ple_dilated_conv_add_snap_f32(
                                        (self.scratch.h_cur.as_mut_ptr() as *mut f32)
                                            .add(bi * stride),
                                        (self.scratch.ple_gated.as_ptr() as *const f32)
                                            .add(bi * stride),
                                        (self.scratch.h_norm.as_ptr() as *const f32)
                                            .add(bi * stride),
                                        ple_w.conv1d.as_ptr() as *const u16,
                                        s.ple_conv_hist.as_mut_ptr() as *mut f32,
                                        ple_snaps_base.add(bi * ple_lane_elems),
                                        k as i32,
                                        hc_dim,
                                        st,
                                    )
                                })?;
                            }
                        }
                    }
                }
                prof_lap(&mut t_ple, &mut prof_t0, &self.stream)?;
            }

            // ---- Attention / GDN Branch ----
            let next_attn_tap_slot: Option<usize> =
                df2_tap_info.and_then(|(tids, mode, tfirst)| {
                    if mode == Qwen4TapMode::NextAttnHc && should_tap_visit(l, v.pass, tfirst) {
                        tids.iter().position(|&tid| tid + 1 == l)
                    } else {
                        None
                    }
                });
            let attn_q8_ready = rows >= 1
                && rows <= QWEN4_MAX_BATCH_DECODE
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && self.weights.layers[l].hc_attn.down_q8_soa.is_some()
                && self.weights.layers[l].hc_attn.up_q8_soa.is_some();
            if attn_q8_ready {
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
                    if next_hc_normed {
                        next_hc_normed = false;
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
                    if next_hc_normed {
                        next_hc_normed = false;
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
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                            hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                            inj_ptr,
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.h_norm.as_ptr() as *const f32,
                            self.scratch.hc_z.as_mut_ptr() as *mut f32,
                            self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                            rows_i,
                            lr,
                            hc_dim,
                            hc_c,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                            hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                            self.scratch.hc_z.as_ptr() as *const f32,
                            self.scratch.h_norm.as_ptr() as *const f32,
                            mixed_dst,
                            self.scratch.q8_act.as_mut_ptr(),
                            rows_i,
                            h_dim,
                            lr,
                            st,
                        )
                    })?;
                }
            } else {
                let pre_normed = next_hc_normed;
                next_hc_normed = false;
                Self::run_hc_pre(
                    &g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.layers[l].hc_attn,
                    rows_i,
                    true,
                    pre_normed,
                )?;
            }
            if let Some(ti) = next_attn_tap_slot {
                if let Some(ref mut df2) = self.dflash2 {
                    let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                    let bytes = rows * QDF2_WIDTH * 4;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            dst,
                            self.scratch.branch_in.as_ptr(),
                            bytes,
                            st,
                        )
                    })?;
                }
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;
            let lw = &self.weights.layers[l];
            match &lw.mixer {
                Qwen4MixerWeights::Gdn(gdn) => {
                    let lin_idx = v.linear_visit_idx.unwrap();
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
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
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
                        )
                    })?;
                    prof_lap(&mut t_gdn_proj, &mut prof_t0, &self.stream)?;
                    match &mut target {
                        Qwen4SlotTarget::Single(slot) => {
                            if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                                let snap = self.spec_snap.as_mut().unwrap();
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
                                check(unsafe {
                                    ffi::barbatos_qwen4_gdn_recurrence_log_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.gdn_alpha.as_ptr() as *const f32,
                                        self.scratch.gdn_beta.as_ptr() as *const f32,
                                        gdn.ssm_a.as_ptr() as *const f32,
                                        gdn.ssm_dt_bias.as_ptr() as *const f32,
                                        slot.gdn_ssm[lin_idx].as_ptr() as *const f32,
                                        gdn_log_ptr,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        rows_i,
                                        g.ssm_key_heads as i32,
                                        g.ssm_val_heads as i32,
                                        g.ssm_head_dim as i32,
                                        st,
                                    )
                                })?;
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
                                check(unsafe {
                                    ffi::barbatos_qwen4_gdn_recurrence_f32(
                                        self.scratch.qkv_silu.as_ptr() as *const f32,
                                        self.scratch.gdn_alpha.as_ptr() as *const f32,
                                        self.scratch.gdn_beta.as_ptr() as *const f32,
                                        gdn.ssm_a.as_ptr() as *const f32,
                                        gdn.ssm_dt_bias.as_ptr() as *const f32,
                                        slot.gdn_ssm[lin_idx].as_mut_ptr() as *mut f32,
                                        self.scratch.gdn_out.as_mut_ptr() as *mut f32,
                                        rows_i,
                                        g.ssm_key_heads as i32,
                                        g.ssm_val_heads as i32,
                                        g.ssm_head_dim as i32,
                                        st,
                                    )
                                })?;
                            }
                        }
                        Qwen4SlotTarget::Batch(slots) => {
                            let b_len = slots.len();
                            let conv_ptrs = unsafe {
                                (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                                    .add(lin_idx * b_len)
                            };
                            let ssm_ptrs = unsafe {
                                (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                                    .add((n_lin_visits + lin_idx) * b_len)
                            };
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
                            check(unsafe {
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
                            })?;
                        }
                        Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                            let b_len = slots.len();
                            let k = *k_steps;
                            let conv_ptrs = unsafe {
                                (self.scratch.batch_gdn_ptrs.as_ptr() as *const u64)
                                    .add(lin_idx * b_len)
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
                            check(unsafe {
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
                            })?;
                        }
                    }
                    if g.ssm_head_dim == 128 {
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
                        prof_lap(&mut t_gdn_rec, &mut prof_t0, &self.stream)?;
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
                        prof_lap(&mut t_gdn_rec, &mut prof_t0, &self.stream)?;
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
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            gdn.ssm_out.as_ptr(),
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.branch_out.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            v_dim as i32,
                            st,
                        )
                    })?;
                    prof_lap(&mut t_gdn_proj, &mut prof_t0, &self.stream)?;
                }
                Qwen4MixerWeights::Qsa(qsa) => {
                    let f_idx = v.full_visit_idx.unwrap();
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
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_q6_preq_f32(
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
                        )
                    })?;
                    prof_lap(&mut t_qsa_proj, &mut prof_t0, &self.stream)?;
                    match &mut target {
                        Qwen4SlotTarget::Batch(slots) => {
                            let b_len = slots.len();
                            let qsa_slots_visit = unsafe {
                                (self.scratch.batch_qsa_ptrs.as_ptr() as *const QsaBatchSlotGpu)
                                    .add(f_idx * b_len)
                                    as *const std::ffi::c_void
                            };
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_prep_all_batch_f32(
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
                                ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_batch_f32(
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
                            prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream)?;
                        }
                        Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                            let k = *k_steps;
                            let k_i = k as i32;
                            let q_proj_stride = (q_dim as usize) * 2;
                            let kv_stride = g.n_head_kv * g.head_dim;
                            let q_stride = q_dim as usize;
                            let q8_row_bytes = (q_stride / 32) * 48;
                            for (bi, s) in slots.iter_mut().enumerate() {
                                let row0 = bi * k;
                                let dpos_bi = unsafe {
                                    (self.scratch.d_pos_batch.as_ptr() as *const i32).add(bi)
                                };
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_q_prep_dpos_f32(
                                        (self.scratch.qkv_buf.as_ptr() as *const f32)
                                            .add(row0 * q_proj_stride),
                                        qsa.attn_q_norm.as_ptr() as *const f32,
                                        (self.scratch.gdn_out.as_mut_ptr() as *mut f32)
                                            .add(row0 * q_stride),
                                        (self.scratch.z_gate.as_mut_ptr() as *mut f32)
                                            .add(row0 * q_stride),
                                        k_i,
                                        dpos_bi,
                                        g.n_head as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_kv_commit_dpos_f32(
                                        (self.scratch.qsa_k.as_ptr() as *const f32)
                                            .add(row0 * kv_stride),
                                        (self.scratch.qsa_v.as_ptr() as *const f32)
                                            .add(row0 * kv_stride),
                                        qsa.attn_k_norm.as_ptr() as *const f32,
                                        s.qsa_k[f_idx].as_mut_ptr() as *mut u8,
                                        s.qsa_v[f_idx].as_mut_ptr() as *mut u8,
                                        k_i,
                                        dpos_bi,
                                        s.max_ctx as i32,
                                        g.n_head_kv as i32,
                                        g.head_dim as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_indexer_prep_dpos_f32(
                                        (self.scratch.idx_q_in.as_ptr() as *const f32)
                                            .add(row0 * 512),
                                        (self.scratch.idx_k_in.as_ptr() as *const f32)
                                            .add(row0 * 128),
                                        qsa.idx_q_norm.as_ptr() as *const f32,
                                        qsa.idx_k_norm.as_ptr() as *const f32,
                                        (self.scratch.idx_q_out.as_mut_ptr() as *mut f32)
                                            .add(row0 * 512),
                                        s.qsa_idx_k_raw[f_idx].as_mut_ptr() as *mut f32,
                                        s.qsa_idx_k_blk[f_idx].as_mut_ptr() as *mut u8,
                                        k_i,
                                        dpos_bi,
                                        s.max_ctx as i32,
                                        g.rope_dim as i32,
                                        g.rope_theta,
                                        g.rms_eps,
                                        st,
                                    )
                                })?;
                                check(unsafe {
                                    ffi::barbatos_qwen4_qsa_attn_gate_splitk_q8_dpos_f32(
                                        (self.scratch.gdn_out.as_ptr() as *const f32)
                                            .add(row0 * q_stride),
                                        (self.scratch.z_gate.as_ptr() as *const f32)
                                            .add(row0 * q_stride),
                                        s.qsa_k[f_idx].as_ptr() as *const u8,
                                        s.qsa_v[f_idx].as_ptr() as *const u8,
                                        (self.scratch.idx_q_out.as_ptr() as *const f32)
                                            .add(row0 * 512),
                                        s.qsa_idx_k_blk[f_idx].as_ptr() as *const u8,
                                        (self.scratch.q8_act.as_mut_ptr() as *mut u8)
                                            .add(row0 * q8_row_bytes)
                                            as *mut std::ffi::c_void,
                                        self.scratch.qsa_split_buf.as_mut_ptr(),
                                        k_i,
                                        dpos_bi,
                                        g.n_head as i32,
                                        g.n_head_kv as i32,
                                        g.indexer_budget as i32,
                                        st,
                                    )
                                })?;
                            }
                            prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream)?;
                        }
                        Qwen4SlotTarget::Single(slot) => {
                            if rows == 1 && g.head_dim == 256 && g.n_head == 16 && g.n_head_kv == 2
                            {
                                let dpos_ptr = if use_dpos {
                                    self.scratch.d_pos.as_ptr() as *const i32
                                } else {
                                    std::ptr::null()
                                };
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
                                prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream)?;
                            } else {
                                if use_dpos {
                                    let dpos_ptr = self.scratch.d_pos.as_ptr() as *const i32;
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
                                    let direct_q8 = rows <= QDF2_BLOCK
                                        && g.head_dim == 256
                                        && g.n_head == 16
                                        && g.n_head_kv == 2;
                                    if direct_q8 {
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
                                    prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream)?;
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
                                    prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream)?;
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
                    }
                    check(unsafe {
                        ffi::barbatos_q8_0_soa_gemm_preq_f32(
                            qsa.attn_output.as_ptr(),
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.branch_out.as_mut_ptr() as *mut f32,
                            rows_i,
                            h_dim,
                            q_dim,
                            st,
                        )
                    })?;
                    prof_lap(&mut t_qsa_proj, &mut prof_t0, &self.stream)?;
                }
            }
            // ---- Fused post-attn HC inject-add + pre-FFN HC group RMSNorm/Q8_1 (rows = 1..=16)! ----
            let hc_ffn = &self.weights.layers[l].hc_ffn;
            let mut ffn_q8_ready = false;
            if rows >= 1
                && rows <= QWEN4_MAX_BATCH_DECODE
                && hc_c == 4
                && (hc_dim & 31) == 0
                && g.hc_lowrank == 256
                && hc_ffn.down_q8_soa.is_some()
                && hc_ffn.up_q8_soa.is_some()
            {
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
                            hc_ffn.down_q8_soa.as_ref().unwrap().as_ptr(),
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
                            hc_ffn.up_q8_soa.as_ref().unwrap().as_ptr(),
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
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                            hc_ffn.down_q8_soa.as_ref().unwrap().as_ptr(),
                            inj_ptr,
                            self.scratch.q8_act.as_ptr(),
                            self.scratch.h_norm.as_ptr() as *const f32,
                            self.scratch.hc_z.as_mut_ptr() as *mut f32,
                            self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                            rows_i,
                            lr,
                            hc_dim,
                            hc_c,
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                            hc_ffn.up_q8_soa.as_ref().unwrap().as_ptr(),
                            self.scratch.hc_z.as_ptr() as *const f32,
                            self.scratch.h_norm.as_ptr() as *const f32,
                            self.scratch.branch_in.as_mut_ptr() as *mut f32,
                            self.scratch.q8_act.as_mut_ptr(),
                            rows_i,
                            h_dim,
                            lr,
                            st,
                        )
                    })?;
                    ffn_q8_ready = true;
                }
            } else if hc_c == 4
                && (h_dim & 31) == 0
                && hc_ffn.down_q8_soa.is_some()
                && hc_ffn.up_q8_soa.is_some()
            {
                // Prefill (rows > QDF2_BLOCK): fuse inject_add + group_rmsnorm + Q8_1 quant in ONE launch!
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
                Self::run_hc_pre(
                    &g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.layers[l].hc_ffn,
                    rows_i,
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
                    &g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.layers[l].hc_ffn,
                    rows_i,
                    true,
                    false,
                )?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;
            let lw = &self.weights.layers[l];
            // Router consumes FP32 activations directly (Pitfall #6!)
            check(unsafe {
                ffi::barbatos_bf16_gemm_f32(
                    lw.ffn_gate_inp.as_ptr() as *const u16,
                    self.scratch.branch_in.as_ptr() as *const f32,
                    self.scratch.router_logits.as_mut_ptr() as *mut f32,
                    rows_i,
                    g.n_expert as i32,
                    h_dim,
                    st,
                )
            })?;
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
                        lw.expert_ptrs.as_ptr() as *const u64,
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
                        lw.expert_ptrs.as_ptr() as *const u64,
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
            prof_lap(&mut t_moe_r, &mut prof_t0, &self.stream)?;
            // Shared expert: fused 2-launch 1-row SMEM path, fused 2-launch multi-row (2..=8) INT8 TC path,
            // or general multi-row INT8 TC path for large prefill batches!
            if rows == 1 && h_dim <= 2048 && g.n_ff_shared <= 1024 {
                check(unsafe {
                    ffi::barbatos_q8_0_soa_shexp_fused_1row_f32(
                        lw.ffn_gate_shexp.as_ptr(),
                        lw.ffn_up_shexp.as_ptr(),
                        lw.ffn_down_shexp.as_ptr(),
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
            } else if rows <= QWEN4_MAX_BATCH_DECODE
                && (h_dim & 127) == 0
                && (g.n_ff_shared & 31) == 0
                && g.n_ff_shared >= 64
            {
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
                check(unsafe {
                    ffi::barbatos_q8_0_soa_shexp_fused_multi_f32(
                        lw.ffn_gate_shexp.as_ptr(),
                        lw.ffn_up_shexp.as_ptr(),
                        lw.ffn_down_shexp.as_ptr(),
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
                    )
                })?;
            } else {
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
                check(unsafe {
                    ffi::barbatos_q8_0_soa_swiglu_preq_f32(
                        lw.ffn_gate_shexp.as_ptr(),
                        lw.ffn_up_shexp.as_ptr(),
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
                        lw.ffn_down_shexp.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.shexp_out.as_mut_ptr() as *mut f32,
                        rows_i,
                        h_dim,
                        g.n_ff_shared as i32,
                        st,
                    )
                })?;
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
            prof_lap(&mut t_moe_s, &mut prof_t0, &self.stream)?;
            let post_layer_tap: Option<(usize, Qwen4TapMode)> =
                df2_tap_info.and_then(|(tids, mode, tfirst)| {
                    if mode != Qwen4TapMode::NextAttnHc && should_tap_visit(l, v.pass, tfirst) {
                        tids.iter().position(|&tid| tid == l).map(|ti| (ti, mode))
                    } else {
                        None
                    }
                });
            let has_post_exit =
                (eff_passes > 1 && l + 1 == self.loop_cfg.loop_end) || post_layer_tap.is_some();
            let next_norm_ptr: Option<*const f32> = if rows >= 1
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && !has_post_exit
            {
                if vi + 1 < visits.len() {
                    let nv = &visits[vi + 1];
                    let nl = nv.layer;
                    let has_v4_pre = eff_passes > 1
                        && self.loop_v4.as_ref().map_or(false, |v4| {
                            nl == v4.core_start
                                || (nv.pass >= 1
                                    && v4.mixers.get(nl).and_then(|m| m.as_ref()).is_some())
                        });
                    let has_ple = self.weights.layers[nl].ple.is_some();
                    if !has_v4_pre
                        && !has_ple
                        && self.weights.layers[nl].hc_attn.down_q8_soa.is_some()
                        && self.weights.layers[nl].hc_attn.up_q8_soa.is_some()
                    {
                        Some(self.weights.layers[nl].hc_attn.norm.as_ptr() as *const f32)
                    } else {
                        None
                    }
                } else if (capture_spec_snaps || (compute_last_logits && rows == 1))
                    && self.weights.output_hc.down_q8_soa.is_some()
                    && self.weights.output_hc.up_q8_soa.is_some()
                {
                    Some(self.weights.output_hc.norm.as_ptr() as *const f32)
                } else {
                    None
                }
            } else {
                None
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
                }
                next_hc_normed = true;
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
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;

            // Post-core loop exit hook: Open-Channel v4 state handoff / LoopCD-Hidden OR legacy Gen-4/Gen-5 blend
            if eff_passes > 1 && l + 1 == self.loop_cfg.loop_end {
                let n_bytes = rows * (hc_dim as usize) * 4;
                if let Some(ref v4) = self.loop_v4 {
                    if v.pass == 0 {
                        if v4.loop_cd_omega != 0.0 && v4.loop_cd_ref_first {
                            check(unsafe {
                                ffi::barbatos_cuda_memcpy_d2d_async(
                                    self.scratch.h_pass0.as_mut_ptr(),
                                    self.scratch.h_cur.as_ptr(),
                                    n_bytes,
                                    st,
                                )
                            })?;
                        }
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.loop_s_prev.as_mut_ptr(),
                                self.scratch.h_cur.as_ptr(),
                                n_bytes,
                                st,
                            )
                        })?;
                    } else if v.pass + 1 < eff_passes {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.loop_s_prev.as_mut_ptr(),
                                self.scratch.h_cur.as_ptr(),
                                n_bytes,
                                st,
                            )
                        })?;
                    } else if v4.loop_cd_omega != 0.0 {
                        let ref_ptr = if v4.loop_cd_ref_first {
                            self.scratch.h_pass0.as_ptr() as *const f32
                        } else {
                            self.scratch.loop_s_prev.as_ptr() as *const f32
                        };
                        check(unsafe {
                            ffi::barbatos_qwen4_loop_v4_loop_cd_f32(
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                ref_ptr,
                                rows_i,
                                h_dim,
                                hc_c,
                                v4.loop_cd_per_stream as i32,
                                v4.loop_cd_omega,
                                v4.eps,
                                st,
                            )
                        })?;
                    }
                } else if v.pass == 0 {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.scratch.h_pass0.as_mut_ptr(),
                            self.scratch.h_cur.as_ptr(),
                            n_bytes,
                            st,
                        )
                    })?;
                } else if v.pass + 1 == eff_passes && self.loop_cfg.alpha < 1.0 {
                    if self.loop_cfg.adaptive_blend {
                        check(unsafe {
                            ffi::barbatos_qwen4_loop_adaptive_blend_f32(
                                self.scratch.h_pass0.as_ptr() as *const f32,
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                self.scratch.loop_drift.as_mut_ptr() as *mut f32,
                                rows_i,
                                h_dim,
                                hc_c,
                                self.loop_cfg.alpha,
                                st,
                            )
                        })?;
                    } else {
                        check(unsafe {
                            ffi::barbatos_qwen4_loop_exit_blend_f32(
                                self.scratch.h_pass0.as_ptr() as *const f32,
                                self.scratch.h_cur.as_mut_ptr() as *mut f32,
                                rows_i * hc_dim,
                                self.loop_cfg.alpha,
                                st,
                            )
                        })?;
                    }
                }
            }
            prof_lap(&mut t_v4, &mut prof_t0, &self.stream)?;

            // Capture post-layer DFlash2 target hidden-state tap (`OutputHc` or `HcMean` modes)
            if let Some((ti, mode)) = post_layer_tap {
                match mode {
                    Qwen4TapMode::OutputHc => {
                        Self::run_hc_pre(
                            &g,
                            &mut self.scratch,
                            &self.stream,
                            &self.weights.output_hc,
                            rows_i,
                            false,
                            false,
                        )?;
                        if let Some(ref mut df2) = self.dflash2 {
                            let dst = df2.tap_slot_ptr(ti) as *mut std::ffi::c_void;
                            let bytes = rows * QDF2_WIDTH * 4;
                            check(unsafe {
                                ffi::barbatos_cuda_memcpy_d2d_async(
                                    dst,
                                    self.scratch.branch_in.as_ptr(),
                                    bytes,
                                    st,
                                )
                            })?;
                        }
                    }
                    Qwen4TapMode::HcMean => {
                        if let Some(ref mut df2) = self.dflash2 {
                            let dst = df2.tap_slot_ptr(ti);
                            check(unsafe {
                                ffi::barbatos_qwen4_hc_mean_f32(
                                    self.scratch.h_cur.as_ptr() as *const f32,
                                    dst,
                                    rows_i,
                                    h_dim,
                                    hc_c,
                                    st,
                                )
                            })?;
                        }
                    }
                    Qwen4TapMode::NextAttnHc => {}
                }
            }
        }

        match &mut target {
            Qwen4SlotTarget::Single(slot) => {
                if !use_dpos {
                    slot.pos += rows;
                }
            }
            Qwen4SlotTarget::Batch(slots) => {
                if !use_dpos {
                    for s in slots.iter_mut() {
                        s.pos += 1;
                    }
                }
            }
            Qwen4SlotTarget::BatchSpec { slots, k_steps } => {
                if !use_dpos {
                    for s in slots.iter_mut() {
                        s.pos += *k_steps;
                    }
                }
            }
        }

        // MTP hidden capture (Phase 2): when the MTP method is active, copy
        // the final row's 4-stream hidden (`scratch.h_cur` row `rows - 1`,
        // [8192] F32) into the slot's MTP hidden buffer — this is the
        // recurrence input the MTP layer consumes on the next draft block.
        // Same D2D-memcpy pattern as the DFlash2 tap capture above. Gated
        // on `SpecMethod::Mtp`, so DFlash2/None modes do zero extra work.
        // Single-target only in v1 (batch lanes stay non-MTP). This also
        // covers the plain single-token decode path: `forward_tokens_sampled`
        // and the graphed decode both route through `forward_chunk_inner`.
        if self.spec_method == SpecMethod::Mtp {
            if let Qwen4SlotTarget::Single(slot) = &mut target {
                slot.ensure_mtp_state(&self.weights, &self.stream)?;
                if let Some(ref mut m) = slot.mtp {
                    let hc_dim_usize = hc_dim as usize;
                    let src = unsafe {
                        (self.scratch.h_cur.as_ptr() as *const f32)
                            .add((rows - 1) * hc_dim_usize)
                    };
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            m.hidden.as_mut_ptr(),
                            src as *const std::ffi::c_void,
                            hc_dim_usize * 4,
                            st,
                        )
                    })?;
                    m.has_hidden = true;
                }
            }
        }

        if is_batch && compute_last_logits {
            // Batched multi-slot continuous-batching head: fused output_hc -> Q8_1, ONE batched LM_HEAD into `batch_logits`!
            let out_q8_multi = rows >= 2
                && rows <= QWEN4_MAX_BATCH_DECODE
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && self.weights.output_q8_soa.is_some()
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                if !next_hc_normed {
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
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                        std::ptr::null(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        rows_i,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        std::ptr::null_mut(),
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                Self::run_hc_pre(
                    &g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    rows_i,
                    false,
                    next_hc_normed,
                )?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;
            if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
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
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        out_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            prof_lap(&mut t_lm, &mut prof_t0, &self.stream)?;
        } else if capture_spec_snaps
            && ((is_batch_spec && self.batch_spec.is_some())
                || (!is_batch_spec && self.spec_snap.is_some()))
        {
            // Batched verification head (single-lane K<=8 OR multi-lane B*K<=24): fused multi-row output_hc -> Q8_1, ONE batched lm_head GEMM, + GPU sampling!
            let out_q8_multi = rows >= 2
                && rows <= QDF2_BLOCK
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && self.weights.output_q8_soa.is_some()
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_multi {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                if !next_hc_normed {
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
                check(unsafe {
                    ffi::barbatos_qwen4_hc_down_q8_silu_inject_multi_f32(
                        hc.down_q8_soa.as_ref().unwrap().as_ptr(),
                        std::ptr::null(),
                        self.scratch.q8_act.as_ptr(),
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.hc_z.as_mut_ptr() as *mut f32,
                        self.scratch.hc_inj.as_mut_ptr() as *mut f32,
                        rows_i,
                        lr,
                        hc_dim,
                        hc_c,
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_multi_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        std::ptr::null_mut(),
                        self.scratch.q8_act.as_mut_ptr(),
                        rows_i,
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                Self::run_hc_pre(
                    &g,
                    &mut self.scratch,
                    &self.stream,
                    &self.weights.output_hc,
                    rows_i,
                    false,
                    next_hc_normed,
                )?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;
            let (vlogits_ptr, vargmax_ptr) = if is_batch_spec {
                let bsnap = self.batch_spec.as_mut().unwrap();
                (
                    bsnap.verify_logits.as_mut_ptr() as *mut f32,
                    bsnap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            } else {
                let snap = self.spec_snap.as_mut().unwrap();
                (
                    snap.verify_logits.as_mut_ptr() as *mut f32,
                    snap.verify_argmax.as_mut_ptr() as *mut i32,
                )
            };
            if let Some(ref out_q8) = self.weights.output_q8_soa {
                if !out_q8_multi {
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
                check(unsafe {
                    ffi::barbatos_q8_0_soa_gemm_preq_f32(
                        out_q8.as_ptr(),
                        self.scratch.q8_act.as_ptr(),
                        vlogits_ptr,
                        rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            } else if let Some(ref out_bf) = self.weights.output {
                check(unsafe {
                    ffi::barbatos_bf16_gemm_f32(
                        out_bf.as_ptr() as *const u16,
                        self.scratch.branch_in.as_ptr() as *const f32,
                        vlogits_ptr,
                        rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    vlogits_ptr,
                    rows_i,
                    g.n_vocab as i32,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    vlogits_ptr as *const f32,
                    vargmax_ptr,
                    rows_i,
                    g.n_vocab as i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    st,
                )
            })?;
            prof_lap(&mut t_lm, &mut prof_t0, &self.stream)?;
        } else if compute_last_logits {
            // Collapse 4 HC streams via `output_hc` for ONLY the final token row (`rows - 1`) -> direct Q8_1!
            let out_q8_ready = hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && self.weights.output_q8_soa.is_some()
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
                    &g,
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
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream)?;
            // Compute logits for the final token row only (`rows - 1`)
            if let Some(ref out_q8) = self.weights.output_q8_soa {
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
            prof_lap(&mut t_lm, &mut prof_t0, &self.stream)?;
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
        if prof {
            let tot = t_v4
                + t_ple
                + t_hc
                + t_gdn_proj
                + t_gdn_rec
                + t_qsa_proj
                + t_qsa_attn
                + t_moe_r
                + t_moe_s
                + t_lm;
            eprintln!(
                "[qwen4-prof] rows={rows} visits={} tot={tot:.2}ms | hc={t_hc:.2} gdn_p={t_gdn_proj:.2} gdn_r={t_gdn_rec:.2} qsa_p={t_qsa_proj:.2} qsa_a={t_qsa_attn:.2} moe_r={t_moe_r:.2} moe_s={t_moe_s:.2} v4={t_v4:.2} ple={t_ple:.2} lm={t_lm:.2}",
                visits.len()
            );
        }
        Ok(())
    }

    /// Single-token Blackwell CUDA Graph decode + Top-K extraction (~900 kernels in 1 launch!).
    /// Stages `tok_id` (4 B), `d_pos` (4 B), and offloaded PLE row (8 KiB) async H2D, then
    /// replays the captured 48-visit Qwen4 CUDA Graph for this slot.
    pub fn forward_one_token_topk_graph(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        token_id: u32,
        k: usize,
    ) -> Result<TopKLogitSummary> {
        let k = k.clamp(1, 64);
        self.validate_tokens(&[token_id], false)?;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let end = slot
            .pos
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu pos overflow"))?;
        if end > slot.max_ctx || end > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                slot.pos,
                slot.max_ctx
            );
        }
        if self.last_spec_slot_uid == Some(slot.slot_uid) {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
        }
        // 1. Stage host-gathered PLE embedding (8 KiB) + token ID (4 B) + position (4 B) using zero-alloc stack buffers!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let row_ids = compute_ple_row_ids(
                &[token_id],
                &mut slot.ple_prev_tokens,
                slot.eos_token_id,
                ple_w,
            );
            let mut ple_stack = [0.0f32; 16 * 128];
            let n_floats = row_ids.len() * 128;
            let ple_slice = &mut ple_stack[..n_floats];
            self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
            let ple_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
            };
            self.scratch
                .ple_emb
                .copy_from_host_async(ple_bytes, &self.stream)?;
        }
        let tok_i32 = token_id as i32;
        let pos_i32 = slot.pos as i32;
        self.scratch
            .tok_ids
            .copy_from_host_async(&tok_i32.to_le_bytes(), &self.stream)?;
        self.scratch
            .d_pos
            .copy_from_host_async(&pos_i32.to_le_bytes(), &self.stream)?;

        // 2. Capture once per full loop-config key per slot, then replay in 1 CUDA Graph launch!
        let eff_passes = self.effective_passes();
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        slot.last_loop_fp = cur_fp;
        let gkey = (self.graph_config_key(false), slot.slot_uid, k);
        if let Some(graph) = slot.decode_graphs.get(&gkey) {
            graph.launch(&self.stream)?;
            slot.graph_replays += 1;
        } else {
            CudaGraphExec::begin_capture(&self.stream)?;
            let cap_res = self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &[token_id],
                true,
                true,
                true,
                Some(k),
                false,
                false,
            );
            let graph = CudaGraphExec::end_capture(&self.stream);
            cap_res?;
            let graph = graph?;
            graph.launch(&self.stream)?;
            slot.decode_graphs.insert(gkey, graph);
            slot.graph_captures += 1;
        }
        slot.pos += 1;

        // 3. Read back compact GPU Top-K summary (<520 bytes)
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        let mut drift4 = [0.0f32; 4];
        let has_drift = self.loop_v4.is_none()
            && eff_passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0;
        unsafe {
            self.scratch.topk_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_probs.copy_to_host_async(
                std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_entropy.copy_to_host_async(
                std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            self.scratch.topk_margin.copy_to_host_async(
                std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            if has_drift {
                self.scratch.loop_drift.copy_to_host_async(
                    std::slice::from_raw_parts_mut(drift4.as_mut_ptr() as *mut u8, 16),
                    &self.stream,
                )?;
            }
        }
        self.stream.sync()?;
        let mean_drift = if has_drift {
            (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
        } else {
            0.0
        };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state: None,
        })
    }

    /// Forward arbitrary token sequence (prefill or single decode step) and return full last-token logits.
    pub fn forward_tokens_logits(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        self.validate_tokens(tokens, false)?;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(QWEN4_MAX_EXEC_ROWS);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4) };
        self.scratch
            .logits
            .copy_to_host_async(bytes, &self.stream)?;
        self.stream.sync()?;
        Ok(host)
    }

    /// Forward token sequence and extract GPU Top-K ($K \le 64$) + Shannon entropy + top-2 margin
    /// in `<2 µs` (zero full-vocab D2H transfer!), plus optional final hidden state `[2048]`.
    pub fn forward_tokens_topk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        self.validate_tokens(tokens, false)?;
        let k = k.clamp(1, 64);
        static DISABLE_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PREFILL_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let disable_graph =
            *DISABLE_GRAPH.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_ok());
        if tokens.len() == 1 && !capture_hidden && self.dflash2.is_none() && !disable_graph {
            return self.forward_one_token_topk_graph(slot, tokens[0], k);
        }
        let chunk_cap = *PREFILL_CHUNK.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| v >= 1 && v <= QWEN4_MAX_EXEC_ROWS)
                .unwrap_or(QWEN4_MAX_EXEC_ROWS)
        });
        let mut off = 0usize;
        let mut last_rows = 1usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_cap);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            last_rows = take;
            off += take;
        }
        let st = self.stream.raw();
        check(unsafe {
            ffi::barbatos_topk_logits_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.topk_ids.as_mut_ptr() as *mut i32,
                self.scratch.topk_probs.as_mut_ptr() as *mut f32,
                self.scratch.topk_entropy.as_mut_ptr() as *mut f32,
                self.scratch.topk_margin.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                k as i32,
                st,
            )
        })?;
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        unsafe {
            self.scratch.topk_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(ids_i32.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_probs.copy_to_host_async(
                std::slice::from_raw_parts_mut(probs.as_mut_ptr() as *mut u8, k * 4),
                &self.stream,
            )?;
            self.scratch.topk_entropy.copy_to_host_async(
                std::slice::from_raw_parts_mut(ent.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
            self.scratch.topk_margin.copy_to_host_async(
                std::slice::from_raw_parts_mut(mar.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        let hidden_state = if capture_hidden {
            let h_dim = self.weights.geometry.n_embd;
            let mut h = vec![0.0f32; h_dim];
            unsafe {
                let src = (self.scratch.branch_in.as_ptr() as *const f32)
                    .add((last_rows - 1) * h_dim)
                    as *const std::ffi::c_void;
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    h.as_mut_ptr() as *mut std::ffi::c_void,
                    src,
                    h_dim * 4,
                    st,
                ))?;
            }
            Some(h)
        } else {
            None
        };
        let eff_passes = self.effective_passes();
        let mean_drift = if self.loop_v4.is_none()
            && eff_passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0
        {
            let mut drift4 = [0.0f32; 4];
            let off = (last_rows - 1) * 4;
            unsafe {
                let src = (self.scratch.loop_drift.as_ptr() as *const f32).add(off)
                    as *const std::ffi::c_void;
                check(ffi::barbatos_cuda_memcpy_d2h_async(
                    drift4.as_mut_ptr() as *mut std::ffi::c_void,
                    src,
                    16,
                    st,
                ))?;
            }
            self.stream.sync()?;
            (drift4[0] + drift4[1] + drift4[2] + drift4[3]) * 0.25
        } else {
            self.stream.sync()?;
            0.0
        };
        Ok(TopKLogitSummary {
            token_ids: ids_i32.into_iter().map(|x| x.max(0) as u32).collect(),
            probs,
            entropy: ent[0],
            margin: mar[0],
            loop_drift: mean_drift,
            hidden_state,
        })
    }

    /// Commit (or roll back) `slot` recurrent states (GDN SSM via 1-launch GPU replay of `gdn_log_all`,
    /// plus 1-launch GPU GDN conv1d rollback & PLE conv1d rollback when `rollback_conv_ple` is true).
    fn commit_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
        rollback_conv_ple: bool,
        from_base: bool,
    ) -> Result<()> {
        let keep_len = keep_block.len();
        if keep_len == 0 || keep_len > QDF2_BLOCK {
            bail!("invalid commit/rollback keep_len={keep_len} (must be in 1..={QDF2_BLOCK})");
        }
        if from_base {
            if self.last_spec_was_batch {
                bail!("rollback_to_verify_step rejected: last speculative step was BatchSpec");
            }
            if self.last_spec_slot_uid != Some(slot.slot_uid) {
                bail!(
                    "rollback_to_verify_step rejected: slot_uid={} != last_spec_slot_uid={:?}",
                    slot.slot_uid,
                    self.last_spec_slot_uid
                );
            }
            if keep_len >= self.last_spec_verify_rows {
                bail!(
                    "rollback_to_verify_step invalid keep_len={keep_len} >= last_spec_verify_rows={}",
                    self.last_spec_verify_rows
                );
            }
        }
        if rollback_conv_ple && keep_len >= QDF2_BLOCK {
            bail!(
                "commit_verify_step rollback_conv_ple requires keep_len={keep_len} < QDF2_BLOCK ({QDF2_BLOCK})"
            );
        }
        let eff_passes = self.effective_passes();
        let Some(ref mut snap) = self.spec_snap else {
            bail!("commit_verify_step called without allocated spec_snap");
        };
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let (_, n_lin, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &g.full_pattern,
        );
        let n_lin_active = n_lin.min(snap.n_lin_alloc);
        let save_base_ptr = snap.gdn_ssm_base.as_mut_ptr() as *mut f32;
        // 1. Single GPU launch replays 0..keep_len across ALL 54 linear visits in parallel!
        check(unsafe {
            ffi::barbatos_qwen4_gdn_commit_all_f32(
                slot.gdn_ssm_ptrs.as_ptr() as *const u64,
                save_base_ptr,
                snap.gdn_log_all.as_ptr() as *const f32,
                n_lin_active as i32,
                QDF2_BLOCK as i32,
                keep_len as i32,
                from_base as i32,
                g.ssm_key_heads as i32,
                g.ssm_val_heads as i32,
                st,
            )
        })?;
        // 2. Roll back GDN conv1d (1 GPU launch replacing 54 D2D memcpys!) & PLE conv1d when keep_len < rows
        if rollback_conv_ple {
            let snap_idx = keep_len - 1;
            check(unsafe {
                ffi::barbatos_qwen4_gdn_conv_commit_all_f32(
                    slot.gdn_conv_ptrs.as_ptr() as *const u64,
                    snap.gdn_conv_snaps_all.as_ptr() as *const f32,
                    n_lin_active as i32,
                    QDF2_MAX_DRAFTS as i32,
                    snap_idx as i32,
                    snap.conv_step_elems as i32,
                    st,
                )
            })?;
            let ple_step_bytes = g.hc_count * g.n_embd * 9 * 4;
            let ple_src = unsafe {
                (snap.ple_conv_snaps.as_ptr() as *const u8).add(snap_idx * ple_step_bytes)
                    as *const std::ffi::c_void
            };
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    slot.ple_conv_hist.as_mut_ptr(),
                    ple_src,
                    ple_step_bytes,
                    st,
                )
            })?;
            slot.pos = pos0 + keep_len;
            slot.ple_prev_tokens = if keep_len >= 2 {
                [keep_block[keep_len - 2], keep_block[keep_len - 1]]
            } else {
                [prev_ple_ctx[1], keep_block[0]]
            };
            if let Some(ref mut df2_slot) = slot.dflash2 {
                df2_slot.truncate_hi(pos0 + keep_len);
            }
        }
        Ok(())
    }

    /// Roll back `slot` recurrent states (GDN SSM from `gdn_ssm_base`, GDN conv1d, PLE conv1d, `ple_prev_tokens`, `pos`,
    /// and DFlash2 KV ring `hi`) to the exact post-step state after `keep_block` (`1 <= keep_block.len() < rows`)
    /// from the immediately preceding speculative verification pass (e.g. mid-block TIR tool call)!
    pub fn rollback_to_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
    ) -> Result<()> {
        self.commit_verify_step(slot, pos0, prev_ple_ctx, keep_block, true, true)
    }

    /// Execute ONE exact greedy DFlash2 Block-8 speculative step (draft up to `max_drafts <= 7`
    /// tokens in ~0.5 ms, verify `[anchor, drafts...]` in ONE batched forward pass with per-step
    /// GDN/PLE snapshots, roll back to exact `n_committed`, and commit verified taps!).
    /// Prompt-Lookup n-gram suffix matcher (inspired by qwengine): scans recent prompt+output history
    /// for the latest matching 6-token or 4-token suffix ending at `anchor_token`, proposing up to
    /// `n_drafts` continuation tokens in <3us on CPU (skips entire 5-layer GPU draft pass!).
    fn prompt_lookup_draft(
        history: &[u32],
        anchor_token: u32,
        n_drafts: usize,
    ) -> Option<Vec<u32>> {
        if history.len() < 8 || n_drafts == 0 {
            return None;
        }
        // Build recent suffix ending with anchor_token (check 6-gram first, then 4-gram)
        let tail_len = history.len();
        let search_start = tail_len.saturating_sub(8192);
        for gram in [6usize, 4usize] {
            if tail_len < gram {
                continue;
            }
            // Suffix is [history[tail_len - (gram-1) .. tail_len], anchor_token]
            let pre_len = gram - 1;
            let pre = &history[tail_len - pre_len..tail_len];
            // Search backwards from most recent occurrence (excluding overlapping end)
            let max_i = tail_len.saturating_sub(gram + 1);
            if max_i <= search_start {
                continue;
            }
            for i in (search_start..=max_i).rev() {
                if history[i + pre_len] == anchor_token && &history[i..i + pre_len] == pre {
                    let cont_start = i + gram;
                    let avail = tail_len.saturating_sub(cont_start).min(n_drafts);
                    let min_avail = n_drafts.min(3).max(1);
                    if avail >= min_avail {
                        return Some(history[cont_start..cont_start + avail].to_vec());
                    }
                }
            }
        }
        None
    }

    /// Produces 100% bit-identical greedy tokens to non-speculative decoding.
    pub fn speculative_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Qwen4SpecStepResult> {
        self.speculative_step_sampled(
            slot,
            anchor_token,
            max_drafts,
            Qwen4SamplingParams::greedy(),
            &[],
        )
    }

    /// Full speculative decode step supporting BOTH exact greedy (`temp <= 0`) AND exact
    /// target-distribution sampled decoding (`temp > 0, top_k, top_p, min_p`) via Greedy-Draft +
    /// Independent Target-Sample Matching (0 extra CUDA Graphs!), plus Prompt-Lookup auto speculation!
    pub fn speculative_step_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        history: &[u32],
    ) -> Result<Qwen4SpecStepResult> {
        self.validate_tokens(&[anchor_token], false)?;
        let pos0 = slot.pos;
        let prev_ple_ctx = slot.ple_prev_tokens;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let eff_max_ctx = slot.max_ctx.min(max_supported_ctx);
        let can_spec = self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some()
            && self.spec_snap.is_some()
            && max_drafts > 0
            && pos0.checked_add(2).map_or(false, |end| end <= eff_max_ctx)
            && slot
                .dflash2
                .as_ref()
                .map(|s| s.can_draft(pos0))
                .unwrap_or(false);

        if !can_spec {
            self.last_spec_slot_uid = None;
            self.last_spec_verify_rows = 0;
            self.last_spec_was_batch = false;
            let next_tok = self.forward_tokens_sampled(slot, &[anchor_token], sampling)?;
            return Ok(Qwen4SpecStepResult {
                tokens: vec![next_tok],
                pos0,
                prev_ple_ctx,
                verified_block: vec![anchor_token],
                n_committed: 1,
            });
        }

        let n_drafts = max_drafts
            .clamp(1, QDF2_MAX_DRAFTS)
            .min(eff_max_ctx.saturating_sub(pos0 + 1));

        // 1. Prompt-Lookup fast path (<3us CPU, skips entire GPU draft pass on repeating/copy/RAG/code spans!)
        //    Fallback: CUDA-Graphed 5-layer Qwen4 DFlash2 with 32K L2-resident draft head!
        static DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup =
            !*DISABLE_LOOKUP.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        let draft_ids: Vec<u32> = if allow_lookup {
            if let Some(lkp) = Self::prompt_lookup_draft(history, anchor_token, n_drafts) {
                lkp
            } else {
                let df2 = self.dflash2.as_mut().unwrap();
                let df2_slot = slot.dflash2.as_mut().unwrap();
                df2.draft_block(
                    df2_slot,
                    anchor_token,
                    pos0,
                    n_drafts,
                    &self.weights,
                    &self.stream,
                )?
                .0
            }
        } else {
            let df2 = self.dflash2.as_mut().unwrap();
            let df2_slot = slot.dflash2.as_mut().unwrap();
            df2.draft_block(
                df2_slot,
                anchor_token,
                pos0,
                n_drafts,
                &self.weights,
                &self.stream,
            )?
            .0
        };
        let n_drafts = draft_ids.len();

        let mut block = Vec::with_capacity(1 + n_drafts);
        block.push(anchor_token);
        block.extend_from_slice(&draft_ids);
        let rows = block.len();
        self.validate_tokens(&block, false)?;
        let end = pos0
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("speculative_step_sampled pos overflow"))?;
        if end > eff_max_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow in speculative verify: pos={pos0} + rows={rows} > max_ctx={eff_max_ctx}"
            );
        }

        // Stage per-row sampling params BEFORE verify graph launch (inv_temp==0 -> exact greedy;
        // inv_temp>0 -> independent 64-bit Gumbel/top_k/top_p/min_p target draw per row!).
        let mut params_h = [SampleTopKpParamsGpu {
            inv_temp: 0.0,
            min_p: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            per_row: 1,
            pad: 0,
        }; QDF2_BLOCK];
        for i in 0..rows {
            params_h[i] = Self::make_sample_param_gpu(
                sampling,
                ((pos0 + i) as u64) ^ ((i as u64) << 40),
                true,
            );
        }
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    rows * std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, rows)?;

        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = false;

        // 2. Batched target verification pass with per-step GDN/PLE snapshots + 5-layer tap capture!
        //    Capture the ENTIRE 72-visit verify pass into a Blackwell CUDA Graph per `(loop_cfg, rows)`!
        static USE_VERIFY_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_verify_graph = *USE_VERIFY_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_err()
                && std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() != Ok("1")
        });
        if use_verify_graph {
            // Stage host-gathered PLE embeddings (<= 64 KiB) + token IDs (<= 32 B) + d_pos (4 B) async H2D
            let ple_idx = self.ple_layer_idx()?;
            if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
                let row_ids = compute_ple_row_ids(
                    &block,
                    &mut slot.ple_prev_tokens,
                    slot.eos_token_id,
                    ple_w,
                );
                let n_floats = row_ids.len() * 128;
                if self.ple_verify_host.len() < n_floats {
                    self.ple_verify_host.resize(n_floats, 0.0f32);
                }
                let ple_slice = &mut self.ple_verify_host[..n_floats];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                let ple_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
                };
                self.scratch
                    .ple_emb
                    .copy_from_host_async(ple_bytes, &self.stream)?;
            }
            let mut tok_i32 = [0i32; QDF2_BLOCK];
            for (i, &t) in block.iter().enumerate() {
                tok_i32[i] = t as i32;
            }
            let tok_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, rows * 4) };
            let pos_i32 = pos0 as i32;
            self.scratch
                .tok_ids
                .copy_from_host_async(tok_bytes, &self.stream)?;
            self.scratch
                .d_pos
                .copy_from_host_async(&pos_i32.to_le_bytes(), &self.stream)?;

            let cur_fp = self.loop_fingerprint();
            *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
            slot.last_loop_fp = cur_fp;
            let gkey = (self.graph_config_key(true), slot.slot_uid, rows);
            if let Some(graph) = slot.verify_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                slot.graph_replays += 1;
            } else {
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self.forward_chunk_inner(
                    Qwen4SlotTarget::Single(slot),
                    &block,
                    false,
                    true,
                    true,
                    None,
                    true,
                    true,
                );
                let graph = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let graph = graph?;
                graph.launch(&self.stream)?;
                slot.verify_graphs.insert(gkey, graph);
                slot.graph_captures += 1;
            }
            slot.pos += rows;
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::Single(slot),
                &block,
                false,
                false,
                false,
                None,
                true,
                true,
            )?;
        }

        // 3. Read back `rows` argmax token IDs (<= 32 bytes!)
        let mut target_i32 = [0i32; QDF2_BLOCK];
        unsafe {
            self.spec_snap
                .as_ref()
                .unwrap()
                .verify_argmax
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(target_i32.as_mut_ptr() as *mut u8, rows * 4),
                    &self.stream,
                )?;
        }
        self.stream.sync()?;
        let mut target_next = [0u32; QDF2_BLOCK];
        for i in 0..rows {
            target_next[i] = target_i32[i].max(0) as u32;
        }

        // 4. Exact greedy prefix acceptance
        let mut accepted = Vec::with_capacity(rows);
        accepted.push(target_next[0]);
        let mut n_committed = 1usize;
        for i in 0..n_drafts {
            if draft_ids[i] == target_next[i] {
                n_committed += 1;
                accepted.push(target_next[i + 1]);
            } else {
                break;
            }
        }

        // 5. Single-launch GPU commit/replay of GDN SSM (0..n_committed) + conv/PLE rollback if any draft rejected
        self.commit_verify_step(
            slot,
            pos0,
            prev_ple_ctx,
            &block[..n_committed],
            n_committed < rows,
            false,
        )?;
        self.last_spec_slot_uid = Some(slot.slot_uid);
        self.last_spec_verify_rows = rows;
        self.last_spec_was_batch = false;

        // 6. Commit the `n_committed` verified target taps into DFlash2's 5-layer KV rings
        {
            let df2 = self.dflash2.as_mut().unwrap();
            let df2_slot = slot.dflash2.as_mut().unwrap();
            df2.commit_taps(df2_slot, 0, n_committed, pos0, &self.stream)?;
            df2_slot.truncate_hi(pos0 + n_committed);
            df2.total_steps += 1;
            df2.total_accepted_tokens += n_committed as u64;
        }

        Ok(Qwen4SpecStepResult {
            tokens: accepted,
            pos0,
            prev_ple_ctx,
            verified_block: block,
            n_committed,
        })
    }

    fn make_sample_param_gpu(
        s: Qwen4SamplingParams,
        salt: u64,
        per_row: bool,
    ) -> SampleTopKpParamsGpu {
        static RNG_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ctr = RNG_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        let seed = nanos.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ ctr.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ salt;
        let inv_temp = if s.temperature > 0.0 {
            1.0 / s.temperature
        } else {
            0.0
        };
        SampleTopKpParamsGpu {
            inv_temp,
            min_p: s.min_p.clamp(0.0, 1.0),
            top_p: s.top_p.clamp(0.0, 1.0),
            top_k: s.top_k.max(0),
            seed,
            per_row: if per_row { 1 } else { 0 },
            pad: 0,
        }
    }

    fn stage_penalties_for_single_slot(
        &mut self,
        slot: &Qwen4SlotStateGpu,
        sampling: Qwen4SamplingParams,
        rows: usize,
    ) -> Result<()> {
        let mut descs_h = vec![barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default(); rows];
        if sampling.has_penalties() && !slot.gen_penalty_counts.is_empty() {
            let n_entries = slot.gen_penalty_counts.len().min(QWEN4_PENALTY_MAX_UNIQUE);
            let mut ids_h = Vec::with_capacity(n_entries);
            let mut cnts_h = Vec::with_capacity(n_entries);
            for (&tok, &cnt) in slot.gen_penalty_counts.iter().take(n_entries) {
                ids_h.push(tok as i32);
                cnts_h.push(cnt);
            }
            unsafe {
                self.scratch.pen_ids_dev.copy_from_host_async(
                    std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4),
                    &self.stream,
                )?;
                self.scratch.pen_counts_dev.copy_from_host_async(
                    std::slice::from_raw_parts(cnts_h.as_ptr() as *const u8, cnts_h.len() * 2),
                    &self.stream,
                )?;
            }
            let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                presence_penalty: sampling.presence_penalty,
                frequency_penalty: sampling.frequency_penalty,
                repetition_penalty: sampling.repetition_penalty,
                n_entries: n_entries as i32,
                entry_offset: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            for d in &mut descs_h {
                *d = desc;
            }
        }
        unsafe {
            self.scratch.pen_descs_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    descs_h.as_ptr() as *const u8,
                    rows * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
                ),
                &self.stream,
            )?;
        }
        Ok(())
    }

    fn stage_penalties_for_batch_slots(
        &mut self,
        slots: &[&mut Qwen4SlotStateGpu],
        samplings: &[Qwen4SamplingParams],
        rows_per_lane: usize,
    ) -> Result<()> {
        let total_rows = slots.len() * rows_per_lane;
        let mut descs_h = vec![barbatos_cuda_sys::BarbatosLogitPenaltyDesc::default(); total_rows];
        let mut ids_h: Vec<i32> = Vec::new();
        let mut cnts_h: Vec<u16> = Vec::new();
        for (bi, (s, &sp)) in slots.iter().zip(samplings.iter()).enumerate() {
            if sp.has_penalties() && !s.gen_penalty_counts.is_empty() {
                let off = ids_h.len();
                let n_entries = s.gen_penalty_counts.len().min(QWEN4_PENALTY_MAX_UNIQUE);
                for (&tok, &cnt) in s.gen_penalty_counts.iter().take(n_entries) {
                    ids_h.push(tok as i32);
                    cnts_h.push(cnt);
                }
                let desc = barbatos_cuda_sys::BarbatosLogitPenaltyDesc {
                    presence_penalty: sp.presence_penalty,
                    frequency_penalty: sp.frequency_penalty,
                    repetition_penalty: sp.repetition_penalty,
                    n_entries: n_entries as i32,
                    entry_offset: off as i32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                for r in 0..rows_per_lane {
                    descs_h[bi * rows_per_lane + r] = desc;
                }
            }
        }
        unsafe {
            if !ids_h.is_empty() {
                self.scratch.pen_ids_dev.copy_from_host_async(
                    std::slice::from_raw_parts(ids_h.as_ptr() as *const u8, ids_h.len() * 4),
                    &self.stream,
                )?;
                self.scratch.pen_counts_dev.copy_from_host_async(
                    std::slice::from_raw_parts(cnts_h.as_ptr() as *const u8, cnts_h.len() * 2),
                    &self.stream,
                )?;
            }
            self.scratch.pen_descs_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    descs_h.as_ptr() as *const u8,
                    total_rows * std::mem::size_of::<barbatos_cuda_sys::BarbatosLogitPenaltyDesc>(),
                ),
                &self.stream,
            )?;
        }
        Ok(())
    }

    /// Forward `tokens` on a single slot and sample the next token on GPU using exact
    /// `temperature + min_p + top_k + top_p` (`barbatos_sample_topkp_f32`).
    pub fn forward_tokens_sampled(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        sampling: Qwen4SamplingParams,
    ) -> Result<u32> {
        self.validate_tokens(tokens, false)?;
        if sampling.temperature <= 0.0
            && !sampling.has_penalties()
            && tokens.len() == 1
            && self.dflash2.is_none()
        {
            let summary = self.forward_tokens_topk(slot, tokens, 1, false)?;
            return Ok(summary
                .token_ids
                .first()
                .copied()
                .unwrap_or(slot.eos_token_id));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(QWEN4_MAX_EXEC_ROWS);
            let is_last = off + take == tokens.len();
            let capture_taps = (tokens.len() - (off + take)) < QDF2_RING_CAP;
            self.forward_chunk_with_taps(slot, &tokens[off..off + take], is_last, capture_taps)?;
            off += take;
        }
        let p = Self::make_sample_param_gpu(sampling, slot.pos as u64, false);
        unsafe {
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    &p as *const SampleTopKpParamsGpu as *const u8,
                    std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_single_slot(slot, sampling, 1)?;
        check(unsafe {
            ffi::barbatos_apply_penalties_f32(
                self.scratch.logits.as_mut_ptr() as *mut f32,
                1,
                self.weights.geometry.n_vocab as i32,
                self.scratch.pen_descs_dev.as_ptr(),
                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                self.stream.raw(),
            )
        })?;
        check(unsafe {
            ffi::barbatos_sample_topkp_f32(
                self.scratch.logits.as_ptr() as *const f32,
                self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                1,
                self.weights.geometry.n_vocab as i32,
                self.scratch.sample_params_dev.as_ptr(),
                self.stream.raw(),
            )
        })?;
        let mut out_id = [0i32; 1];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_id.as_mut_ptr() as *mut u8, 4),
                &self.stream,
            )?;
        }
        self.stream.sync()?;
        Ok(out_id[0].max(0) as u32)
    }

    /// True multi-slot continuous-batching step for `1 <= B <= 16` concurrent Qwen4 lanes!
    /// Captures the ENTIRE 72-visit + LM_HEAD + GPU `top_k/top_p/min_p` forward pass into ONE
    /// Blackwell CUDA Graph per `(passes, slot_tuple)` -> 1 `cudaGraphLaunch` replacing ~1,080 CPU launches!
    pub fn forward_batch_1tok_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        tokens: &[u32],
        sampling: &[Qwen4SamplingParams],
    ) -> Result<Vec<u32>> {
        let b_len = slots.len();
        if b_len == 0 {
            if !tokens.is_empty() || !sampling.is_empty() {
                bail!(
                    "forward_batch_1tok_sampled invalid lengths: slots=0 tokens={} sampling={}",
                    tokens.len(),
                    sampling.len()
                );
            }
            return Ok(Vec::new());
        }
        if b_len != tokens.len() || b_len != sampling.len() || b_len > QWEN4_MAX_BATCH_DECODE {
            bail!(
                "forward_batch_1tok_sampled invalid lengths: slots={b_len} tokens={} sampling={} (max={QWEN4_MAX_BATCH_DECODE})",
                tokens.len(),
                sampling.len()
            );
        }
        self.validate_tokens(tokens, false)?;
        if b_len == 1 {
            let tok = self.forward_tokens_sampled(slots[0], &[tokens[0]], sampling[0])?;
            return Ok(vec![tok]);
        }
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        for (bi, s) in slots.iter().enumerate() {
            let end = s
                .pos
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu[batch {bi}] pos overflow"))?;
            if end > s.max_ctx || end > max_supported_ctx {
                bail!(
                    "Qwen4SlotStateGpu[batch {bi}] context overflow: pos={} >= max_ctx={} (limit={max_supported_ctx})",
                    s.pos,
                    s.max_ctx
                );
            }
            if self.last_spec_slot_uid == Some(s.slot_uid) {
                self.last_spec_slot_uid = None;
                self.last_spec_verify_rows = 0;
            }
        }
        let pos0s: Vec<i32> = slots.iter().map(|s| s.pos as i32).collect();

        let t_batch_start = std::time::Instant::now();
        // Stage ALL dynamic per-step inputs async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = Vec::with_capacity(b_len * 16);
            for (bi, s) in slots.iter_mut().enumerate() {
                let r_ids = compute_ple_row_ids(
                    &[tokens[bi]],
                    &mut s.ple_prev_tokens,
                    s.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&r_ids);
            }
            let n_floats = all_ids.len() * 128;
            if self.ple_verify_host.len() < n_floats {
                self.ple_verify_host.resize(n_floats, 0.0f32);
            }
            let ple_slice = &mut self.ple_verify_host[..n_floats];
            self.weights.pack.read_ple_rows_q4_0(&all_ids, ple_slice)?;
            let ple_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
            };
            self.scratch
                .ple_emb
                .copy_from_host_async(ple_bytes, &self.stream)?;
        }
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, n_full_visits) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        for (bi, s) in slots.iter().enumerate() {
            if n_lin_visits > s.gdn_conv.len()
                || n_lin_visits > s.gdn_ssm.len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[batch {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm.len(),
                    s.qsa_k.len()
                );
            }
        }
        let mut ptrs_h = Vec::with_capacity(n_lin_visits * b_len * 2);
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_conv[lin_idx].as_ptr() as u64);
            }
        }
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_ssm[lin_idx].as_ptr() as u64);
            }
        }
        let ptrs_bytes = ptrs_h
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
        if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
            bail!(
                "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                self.scratch.batch_gdn_ptrs.bytes()
            );
        }
        let mut qsa_h = Vec::with_capacity(n_full_visits * b_len);
        for f_idx in 0..n_full_visits {
            for s in slots.iter() {
                qsa_h.push(QsaBatchSlotGpu {
                    k_cache: s.qsa_k[f_idx].as_ptr() as u64,
                    v_cache: s.qsa_v[f_idx].as_ptr() as u64,
                    idx_k_raw_cache: s.qsa_idx_k_raw[f_idx].as_ptr() as u64,
                    idx_k_blk_cache: s.qsa_idx_k_blk[f_idx].as_ptr() as u64,
                    max_ctx: s.max_ctx as i32,
                    pad: 0,
                });
            }
        }
        let qsa_bytes = qsa_h.len() * std::mem::size_of::<QsaBatchSlotGpu>();
        if qsa_bytes > self.scratch.batch_qsa_ptrs.bytes() {
            bail!(
                "batch_qsa_ptrs overflow: need {qsa_bytes} B > scratch {} B (n_full={n_full_visits}, B={b_len})",
                self.scratch.batch_qsa_ptrs.bytes()
            );
        }
        let mut params_h = Vec::with_capacity(b_len);
        for (bi, &sp) in sampling.iter().enumerate() {
            params_h.push(Self::make_sample_param_gpu(
                sp,
                (pos0s[bi] as u64) ^ ((bi as u64) << 32),
                true,
            ));
        }
        unsafe {
            self.scratch.tok_ids.copy_from_host_async(
                std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, b_len * 4),
                &self.stream,
            )?;
            self.scratch.d_pos_batch.copy_from_host_async(
                std::slice::from_raw_parts(pos0s.as_ptr() as *const u8, b_len * 4),
                &self.stream,
            )?;
            self.scratch.batch_gdn_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_bytes),
                &self.stream,
            )?;
            self.scratch.batch_qsa_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(qsa_h.as_ptr() as *const u8, qsa_bytes),
                &self.stream,
            )?;
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    b_len * std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_batch_slots(slots, sampling, 1)?;

        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        // Only capture & commit DFlash2 taps during small batches (B <= 3) where batched speculation
        // is active; at B >= 4 (K = 1) skipping per-lane ungraphed commit_taps eliminates up to 120
        // ungraphed CUDA launches + 12x5-layer KV commits per step!
        // Layer 1 PLE dilated conv1d binds each slot's `ple_conv_hist` GPU pointer directly into the
        // captured CUDA Graph, so `graph_key` MUST include the ordered `slot_uid` tuple (matching
        // `batch_spec_graphs`) to prevent cross-slot Layer 1 state corruption.
        let do_df2 = self.spec_method == SpecMethod::Dflash2
            && self.dflash2.is_some()
            && b_len <= self.df2_max_batch;
        let graph_key = (
            self.graph_config_key(do_df2),
            slots.iter().map(|s| s.slot_uid).collect::<Vec<u64>>(),
        );
        static DISABLE_BATCH_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = !*DISABLE_BATCH_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_ok()
                || std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1")
        });

        if use_graph {
            if !self.batch_graphs.contains_key(&graph_key) {
                self.stream.sync()?;
                let n_vocab = self.weights.geometry.n_vocab as i32;
                let st = self.stream.raw();
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self
                    .forward_chunk_inner(
                        Qwen4SlotTarget::Batch(slots),
                        tokens,
                        true,
                        true,
                        true,
                        None,
                        false,
                        do_df2,
                    )
                    .and_then(|()| {
                        check(unsafe {
                            ffi::barbatos_apply_penalties_f32(
                                self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                                b_len as i32,
                                n_vocab,
                                self.scratch.pen_descs_dev.as_ptr(),
                                self.scratch.pen_ids_dev.as_ptr() as *const i32,
                                self.scratch.pen_counts_dev.as_ptr() as *const u16,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_sample_topkp_f32(
                                self.scratch.batch_logits.as_ptr() as *const f32,
                                self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                                b_len as i32,
                                n_vocab,
                                self.scratch.sample_params_dev.as_ptr(),
                                st,
                            )
                        })?;
                        Ok(())
                    });
                let exec = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let exec = exec?;
                if self.batch_graphs.len() >= QWEN4_MAX_BATCH_GRAPH_CACHE {
                    self.batch_graphs.clear();
                }
                self.batch_graphs.insert(graph_key.clone(), exec);
            }
            let graph = self.batch_graphs.get(&graph_key).unwrap();
            graph.launch(&self.stream)?;
        } else {
            let t_stage_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
            self.forward_chunk_inner(
                Qwen4SlotTarget::Batch(slots),
                tokens,
                true,
                true,
                true,
                None,
                false,
                do_df2,
            )?;
            let t_samp0 = std::time::Instant::now();
            check(unsafe {
                ffi::barbatos_apply_penalties_f32(
                    self.scratch.batch_logits.as_mut_ptr() as *mut f32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.pen_descs_dev.as_ptr(),
                    self.scratch.pen_ids_dev.as_ptr() as *const i32,
                    self.scratch.pen_counts_dev.as_ptr() as *const u16,
                    self.stream.raw(),
                )
            })?;
            check(unsafe {
                ffi::barbatos_sample_topkp_f32(
                    self.scratch.batch_logits.as_ptr() as *const f32,
                    self.scratch.sample_out_ids.as_mut_ptr() as *mut i32,
                    b_len as i32,
                    self.weights.geometry.n_vocab as i32,
                    self.scratch.sample_params_dev.as_ptr(),
                    self.stream.raw(),
                )
            })?;
            static BATCH_PROF_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *BATCH_PROF_ON
                .get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            {
                self.stream.sync()?;
                let t_samp_ms = t_samp0.elapsed().as_secs_f64() * 1000.0;
                let t_all_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[qwen4-batch-prof] B={b_len} temp0={:.2} stage={t_stage_ms:.2}ms sample={t_samp_ms:.2}ms all={t_all_ms:.2}ms",
                    sampling[0].temperature
                );
            }
        }

        // Keep each lane's DFlash2 KV ring synced across small batch steps (B <= 3),
        // or invalidate the ring at B >= 4 so lanes never draft against a stale gap if they later drop to C=1.
        if do_df2 {
            let n_df_layers = self.dflash2.as_ref().unwrap().weights.layers.len();
            for (bi, s) in slots.iter_mut().enumerate() {
                if s.dflash2.is_none() {
                    s.dflash2 = Some(Qwen4Dflash2SlotState::alloc(n_df_layers, &self.stream)?);
                }
                if let (Some(ref mut df2), Some(ref mut df2_slot)) =
                    (self.dflash2.as_mut(), s.dflash2.as_mut())
                {
                    df2.commit_taps(df2_slot, bi, 1, pos0s[bi] as usize, &self.stream)?;
                }
            }
        } else if self.dflash2.is_some() {
            for s in slots.iter_mut() {
                if let Some(ref mut df2_slot) = s.dflash2 {
                    df2_slot.reset();
                }
            }
        }

        for s in slots.iter_mut() {
            s.pos += 1;
        }
        let mut out_ids = vec![0i32; b_len];
        unsafe {
            self.scratch.sample_out_ids.copy_to_host_async(
                std::slice::from_raw_parts_mut(out_ids.as_mut_ptr() as *mut u8, b_len * 4),
                &self.stream,
            )?;
        }
        self.stream.sync()?;
        Ok(out_ids.into_iter().map(|x| x.max(0) as u32).collect())
    }

    /// True Multi-Lane Batched DFlash2 Speculative Step (`2 <= B <= 6`, `1 <= n_drafts <= 3`, `K = 1 + n_drafts <= 4`)!
    /// Drafts `n_drafts` tokens per lane (Prompt-Lookup `<3us` CPU or CUDA-Graphed 32K-head DFlash2),
    /// verifies all `B * K <= 24` rows in ONE Blackwell CUDA Graph pass (sharing 1x weight read!),
    /// commits/rolls back ALL `B` lanes x ALL `n_lin` GDN visits in 2 GPU launches with per-lane
    /// acceptance lengths, and commits verified taps into each lane's DFlash2 KV ring!
    /// Exact for BOTH greedy (`temp <= 0`) AND `temp > 0, top_k, top_p, min_p`!
    pub fn speculative_batch_step_sampled(
        &mut self,
        slots: &mut [&mut Qwen4SlotStateGpu],
        anchors: &[u32],
        histories: &[&[u32]],
        samplings: &[Qwen4SamplingParams],
        n_drafts: usize,
    ) -> Result<Vec<Qwen4SpecStepResult>> {
        let b_len = slots.len();
        if anchors.len() != b_len || histories.len() != b_len || samplings.len() != b_len {
            bail!(
                "speculative_batch_step_sampled length mismatch: slots={b_len} anchors={} histories={} samplings={}",
                anchors.len(),
                histories.len(),
                samplings.len()
            );
        }
        if b_len == 0 {
            return Ok(Vec::new());
        }
        self.validate_tokens(anchors, false)?;
        let pos0s: Vec<usize> = slots.iter().map(|s| s.pos).collect();
        let prev_ple_ctxs: Vec<[u32; 2]> = slots.iter().map(|s| s.ple_prev_tokens).collect();
        self.last_spec_slot_uid = None;
        self.last_spec_verify_rows = 0;
        self.last_spec_was_batch = true;

        let n_drafts = n_drafts.clamp(1, QWEN4_BATCH_SPEC_MAX_K - 1);
        let k_steps = 1 + n_drafts;
        if b_len < 2
            || b_len > QWEN4_BATCH_SPEC_MAX_B
            || self.spec_method != SpecMethod::Dflash2
            || self.dflash2.is_none()
            || self.batch_spec.is_none()
        {
            let toks = self.forward_batch_1tok_sampled(slots, anchors, samplings)?;
            let mut out = Vec::with_capacity(b_len);
            for bi in 0..b_len {
                out.push(Qwen4SpecStepResult {
                    tokens: vec![toks[bi]],
                    pos0: pos0s[bi],
                    prev_ple_ctx: prev_ple_ctxs[bi],
                    verified_block: vec![anchors[bi]],
                    n_committed: 1,
                });
            }
            return Ok(out);
        }

        // Check every lane is DFlash2-ready and has context headroom for k_steps
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        let all_ready = slots.iter().all(|s| {
            s.pos
                .checked_add(k_steps)
                .map_or(false, |end| end <= s.max_ctx && end <= max_supported_ctx)
                && s.dflash2
                    .as_ref()
                    .map(|d| d.can_draft(s.pos))
                    .unwrap_or(false)
        });
        if !all_ready {
            let toks = self.forward_batch_1tok_sampled(slots, anchors, samplings)?;
            let mut out = Vec::with_capacity(b_len);
            for bi in 0..b_len {
                out.push(Qwen4SpecStepResult {
                    tokens: vec![toks[bi]],
                    pos0: pos0s[bi],
                    prev_ple_ctx: prev_ple_ctxs[bi],
                    verified_block: vec![anchors[bi]],
                    n_committed: 1,
                });
            }
            return Ok(out);
        }

        let pos0s_i32: Vec<i32> = pos0s.iter().map(|&p| p as i32).collect();

        // 1. Draft exactly `n_drafts` tokens per lane (Prompt-Lookup fast path -> CUDA-Graphed DFlash2!)
        let t_s0 = std::time::Instant::now();
        static BATCH_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_b = *BATCH_PROF
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_BATCH_PROF").as_deref() == Ok("1"));
        static DISABLE_LOOKUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_lookup =
            !*DISABLE_LOOKUP.get_or_init(|| std::env::var("BARBATOS_QWEN4_DISABLE_LOOKUP").is_ok());
        let mut drafts_per_lane: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut flat_tokens: Vec<u32> = Vec::with_capacity(b_len * k_steps);
        for bi in 0..b_len {
            let d_ids: Vec<u32> = if allow_lookup {
                if let Some(lkp) = Self::prompt_lookup_draft(histories[bi], anchors[bi], n_drafts) {
                    if lkp.len() == n_drafts {
                        lkp
                    } else {
                        let df2 = self.dflash2.as_mut().unwrap();
                        let df2_slot = slots[bi].dflash2.as_mut().unwrap();
                        df2.draft_block(
                            df2_slot,
                            anchors[bi],
                            pos0s[bi],
                            n_drafts,
                            &self.weights,
                            &self.stream,
                        )?
                        .0
                    }
                } else {
                    let df2 = self.dflash2.as_mut().unwrap();
                    let df2_slot = slots[bi].dflash2.as_mut().unwrap();
                    df2.draft_block(
                        df2_slot,
                        anchors[bi],
                        pos0s[bi],
                        n_drafts,
                        &self.weights,
                        &self.stream,
                    )?
                    .0
                }
            } else {
                let df2 = self.dflash2.as_mut().unwrap();
                let df2_slot = slots[bi].dflash2.as_mut().unwrap();
                df2.draft_block(
                    df2_slot,
                    anchors[bi],
                    pos0s[bi],
                    n_drafts,
                    &self.weights,
                    &self.stream,
                )?
                .0
            };
            flat_tokens.push(anchors[bi]);
            flat_tokens.extend_from_slice(&d_ids);
            drafts_per_lane.push(d_ids);
        }
        self.validate_tokens(&flat_tokens, false)?;
        let t_draft_ms = t_s0.elapsed().as_secs_f64() * 1000.0;
        let t_s1 = std::time::Instant::now();
        let total_rows = b_len * k_steps;

        // 2. Stage ALL dynamic per-step inputs async H2D BEFORE CUDA Graph launch!
        let ple_idx = self.ple_layer_idx()?;
        if let Some(ple_w) = ple_idx.and_then(|idx| self.weights.layers[idx].ple.as_ref()) {
            let mut all_ids = Vec::with_capacity(total_rows * 16);
            for (bi, s) in slots.iter_mut().enumerate() {
                let r_ids = compute_ple_row_ids(
                    &flat_tokens[bi * k_steps..(bi + 1) * k_steps],
                    &mut s.ple_prev_tokens,
                    s.eos_token_id,
                    ple_w,
                );
                all_ids.extend_from_slice(&r_ids);
            }
            let n_floats = all_ids.len() * 128;
            if self.ple_verify_host.len() < n_floats {
                self.ple_verify_host.resize(n_floats, 0.0f32);
            }
            let ple_slice = &mut self.ple_verify_host[..n_floats];
            self.weights.pack.read_ple_rows_q4_0(&all_ids, ple_slice)?;
            let ple_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
            };
            self.scratch
                .ple_emb
                .copy_from_host_async(ple_bytes, &self.stream)?;
        }

        let eff_passes = self.effective_passes();
        let (_, n_lin_visits, n_full_visits) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            self.weights.geometry.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            eff_passes,
            &self.weights.geometry.full_pattern,
        );
        for (bi, s) in slots.iter().enumerate() {
            if n_lin_visits > s.gdn_conv.len()
                || n_lin_visits > s.gdn_ssm.len()
                || n_full_visits > s.qsa_k.len()
            {
                bail!(
                    "Qwen4SlotStateGpu[batch-spec {bi}] capacity exceeded (passes={eff_passes}: need {n_lin_visits} lin / {n_full_visits} full, allocated {} / {})",
                    s.gdn_ssm.len(),
                    s.qsa_k.len()
                );
            }
        }
        let mut ptrs_h = Vec::with_capacity(n_lin_visits * b_len * 2);
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_conv[lin_idx].as_ptr() as u64);
            }
        }
        for lin_idx in 0..n_lin_visits {
            for s in slots.iter() {
                ptrs_h.push(s.gdn_ssm[lin_idx].as_ptr() as u64);
            }
        }
        let ptrs_bytes = ptrs_h
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("batch_gdn_ptrs size overflow"))?;
        if ptrs_bytes > self.scratch.batch_gdn_ptrs.bytes() {
            bail!(
                "batch_gdn_ptrs overflow: need {ptrs_bytes} B > scratch {} B (n_lin={n_lin_visits}, B={b_len})",
                self.scratch.batch_gdn_ptrs.bytes()
            );
        }
        let tok_i32: Vec<i32> = flat_tokens.iter().map(|&t| t as i32).collect();
        let mut params_h = Vec::with_capacity(total_rows);
        for bi in 0..b_len {
            for r in 0..k_steps {
                params_h.push(Self::make_sample_param_gpu(
                    samplings[bi],
                    ((pos0s[bi] + r) as u64) ^ ((bi as u64) << 32) ^ ((r as u64) << 44),
                    true,
                ));
            }
        }
        unsafe {
            self.scratch.tok_ids.copy_from_host_async(
                std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, total_rows * 4),
                &self.stream,
            )?;
            self.scratch.d_pos_batch.copy_from_host_async(
                std::slice::from_raw_parts(pos0s_i32.as_ptr() as *const u8, b_len * 4),
                &self.stream,
            )?;
            self.scratch.batch_gdn_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(ptrs_h.as_ptr() as *const u8, ptrs_bytes),
                &self.stream,
            )?;
            self.scratch.sample_params_dev.copy_from_host_async(
                std::slice::from_raw_parts(
                    params_h.as_ptr() as *const u8,
                    total_rows * std::mem::size_of::<SampleTopKpParamsGpu>(),
                ),
                &self.stream,
            )?;
        }
        self.stage_penalties_for_batch_slots(slots, samplings, k_steps)?;

        // 3. Launch (or capture once) the ENTIRE 40-layer Batched Speculative Verify pass into ONE CUDA Graph!
        let cur_fp = self.loop_fingerprint();
        *ACTIVE_QWEN4_LOOP_FP.lock() = Some(cur_fp);
        for s in slots.iter_mut() {
            s.last_loop_fp = cur_fp;
        }
        let graph_key = (
            self.graph_config_key(true),
            k_steps,
            slots.iter().map(|s| s.slot_uid).collect::<Vec<u64>>(),
        );
        static DISABLE_BATCH_SPEC_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_graph = !*DISABLE_BATCH_SPEC_GRAPH.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_ok()
                || std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1")
        });
        if use_graph {
            if !self.batch_spec_graphs.contains_key(&graph_key) {
                self.stream.sync()?;
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self.forward_chunk_inner(
                    Qwen4SlotTarget::BatchSpec { slots, k_steps },
                    &flat_tokens,
                    false,
                    true,
                    true,
                    None,
                    true,
                    true,
                );
                let exec = CudaGraphExec::end_capture(&self.stream);
                cap_res?;
                let exec = exec?;
                if self.batch_spec_graphs.len() >= QWEN4_MAX_BATCH_GRAPH_CACHE {
                    self.batch_spec_graphs.clear();
                }
                self.batch_spec_graphs.insert(graph_key.clone(), exec);
            }
            self.batch_spec_graphs
                .get(&graph_key)
                .unwrap()
                .launch(&self.stream)?;
        } else {
            self.forward_chunk_inner(
                Qwen4SlotTarget::BatchSpec { slots, k_steps },
                &flat_tokens,
                false,
                true,
                true,
                None,
                true,
                true,
            )?;
        }

        // 4. Read back `B * K` sampled target token IDs (<= 96 bytes!)
        let mut target_i32 = vec![0i32; total_rows];
        unsafe {
            self.batch_spec
                .as_ref()
                .unwrap()
                .verify_argmax
                .copy_to_host_async(
                    std::slice::from_raw_parts_mut(
                        target_i32.as_mut_ptr() as *mut u8,
                        total_rows * 4,
                    ),
                    &self.stream,
                )?;
        }
        self.stream.sync()?;
        let t_verify_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
        let t_s2 = std::time::Instant::now();
        let mut keep_lens_h = Vec::with_capacity(b_len);
        let mut results = Vec::with_capacity(b_len);
        let mut any_rollback = false;
        for bi in 0..b_len {
            let base = bi * k_steps;
            let t0 = target_i32[base].max(0) as u32;
            let mut accepted = Vec::with_capacity(k_steps);
            accepted.push(t0);
            let mut keep_len = 1usize;
            for i in 0..n_drafts {
                let tgt = target_i32[base + i].max(0) as u32;
                if drafts_per_lane[bi][i] == tgt {
                    keep_len += 1;
                    accepted.push(target_i32[base + i + 1].max(0) as u32);
                } else {
                    break;
                }
            }
            if keep_len < k_steps {
                any_rollback = true;
            }
            keep_lens_h.push(keep_len as i32);
            results.push(Qwen4SpecStepResult {
                tokens: accepted,
                pos0: pos0s[bi],
                prev_ple_ctx: prev_ple_ctxs[bi],
                verified_block: flat_tokens[base..base + k_steps].to_vec(),
                n_committed: keep_len,
            });
        }

        // 6. Commit/rollback ALL `B` lanes x ALL `n_lin` GDN visits in 2 single GPU launches!
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        {
            let bsnap = self.batch_spec.as_mut().unwrap();
            let n_lin_active = n_lin_visits.min(bsnap.n_lin_alloc);
            unsafe {
                bsnap.keep_lens_dev.copy_from_host_async(
                    std::slice::from_raw_parts(keep_lens_h.as_ptr() as *const u8, b_len * 4),
                    &self.stream,
                )?;
            }
            let conv_ptrs_all = self.scratch.batch_gdn_ptrs.as_ptr() as *const u64;
            let ssm_ptrs_all = unsafe { conv_ptrs_all.add(n_lin_visits * b_len) };
            check(unsafe {
                ffi::barbatos_qwen4_gdn_commit_batch_all_f32(
                    ssm_ptrs_all,
                    bsnap.gdn_log_all.as_ptr() as *const f32,
                    bsnap.keep_lens_dev.as_ptr() as *const i32,
                    n_lin_active as i32,
                    b_len as i32,
                    k_steps as i32,
                    g.ssm_key_heads as i32,
                    g.ssm_val_heads as i32,
                    st,
                )
            })?;
            if any_rollback {
                check(unsafe {
                    ffi::barbatos_qwen4_gdn_conv_commit_batch_all_f32(
                        conv_ptrs_all,
                        bsnap.gdn_conv_snaps_all.as_ptr() as *const f32,
                        bsnap.keep_lens_dev.as_ptr() as *const i32,
                        n_lin_active as i32,
                        b_len as i32,
                        k_steps as i32,
                        bsnap.conv_step_elems as i32,
                        st,
                    )
                })?;
            }
            let ple_step_bytes = g.hc_count * g.n_embd * 9 * 4;
            let ple_lane_bytes = (QWEN4_BATCH_SPEC_MAX_K - 1) * ple_step_bytes;
            for (bi, s) in slots.iter_mut().enumerate() {
                let keep_len = keep_lens_h[bi] as usize;
                s.pos = pos0s[bi] + keep_len;
                if keep_len < k_steps {
                    let snap_idx = keep_len - 1;
                    let ple_src = unsafe {
                        (bsnap.ple_conv_snaps.as_ptr() as *const u8)
                            .add(bi * ple_lane_bytes + snap_idx * ple_step_bytes)
                            as *const std::ffi::c_void
                    };
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            s.ple_conv_hist.as_mut_ptr(),
                            ple_src,
                            ple_step_bytes,
                            st,
                        )
                    })?;
                    let blk = &results[bi].verified_block;
                    s.ple_prev_tokens = if keep_len >= 2 {
                        [blk[keep_len - 2], blk[keep_len - 1]]
                    } else {
                        [prev_ple_ctxs[bi][1], blk[0]]
                    };
                }
            }
        }

        // 7. Commit each lane's `keep_len` verified target taps into its DFlash2 5-layer KV ring!
        {
            let df2 = self.dflash2.as_mut().unwrap();
            for (bi, s) in slots.iter_mut().enumerate() {
                let keep_len = keep_lens_h[bi] as usize;
                let df2_slot = s.dflash2.as_mut().unwrap();
                df2.commit_taps(df2_slot, bi * k_steps, keep_len, pos0s[bi], &self.stream)?;
                df2_slot.truncate_hi(pos0s[bi] + keep_len);
                df2.total_steps += 1;
                df2.total_accepted_tokens += keep_len as u64;
            }
        }
        if prof_b {
            self.stream.sync()?;
            let t_commit_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let tot_acc: i32 = keep_lens_h.iter().sum();
            eprintln!(
                "[qwen4-bspec] B={b_len} K={k_steps} acc={tot_acc}/{total_rows} | draft={t_draft_ms:.2}ms verify={t_verify_ms:.2}ms commit+taps={t_commit_ms:.2}ms tot={:.2}ms",
                t_draft_ms + t_verify_ms + t_commit_ms
            );
        }

        Ok(results)
    }
}

#[cfg(test)]
mod spec_method_tests {
    use super::SpecMethod;

    #[test]
    fn spec_method_names_round_trip() {
        for m in [SpecMethod::Dflash2, SpecMethod::Mtp, SpecMethod::None] {
            assert_eq!(SpecMethod::from_name(m.as_str()), Some(m));
        }
        assert_eq!(SpecMethod::from_name("DFLASH2"), Some(SpecMethod::Dflash2));
        assert_eq!(SpecMethod::from_name(" mtp "), Some(SpecMethod::Mtp));
        assert_eq!(SpecMethod::from_name("bogus"), None);
        assert_eq!(SpecMethod::default(), SpecMethod::None);
    }
}
