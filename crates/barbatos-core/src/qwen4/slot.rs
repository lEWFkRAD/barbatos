//! Per-slot GPU state, recurrent snapshots, loop configuration, and slot cloning/restoration.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec, CudaStream, DeviceBuf};

use crate::qwen4_dflash2::Qwen4Dflash2SlotState;
use crate::qwen4_weights::Qwen4Weights;

use super::graphs::Qwen4GraphConfigKey;
use super::sampling::QWEN4_PENALTY_WINDOW;
use super::QWEN4_QSA_MAX_IDX_BLOCKS;

/// KV cache storage format for the QSA full-attention layers.
/// `Fp8` is the production format (e4m3, 1 byte/elem, unscaled).
/// `Nvfp4` packs asymmetric 4-bit codes (`0..=15`, 2-per-byte) with per-16-dim
/// FP8 e4m3 `[min, scale]` pairs in the companion `qsa_k_scl`/`qsa_v_scl`
/// buffers (160 bytes per token-head vs 256 for FP8 at head_dim 256 = 1.60x smaller).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvQuant {
    Fp8,
    Nvfp4,
}

impl KvQuant {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fp8" | "none" => Some(Self::Fp8),
            "nvfp4" => Some(Self::Nvfp4),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Data bytes per token per KV head (head_dim elements).
    pub fn data_bytes_per_token_head(&self, head_dim: usize) -> usize {
        match self {
            Self::Fp8 => head_dim,
            Self::Nvfp4 => head_dim / 2,
        }
    }

    /// Scale/metadata bytes per token per KV head (zero for FP8;
    /// 2 bytes `[min_fp8, scale_fp8]` per 16-dim block for 4-bit KV).
    pub fn scale_bytes_per_token_head(&self, head_dim: usize) -> usize {
        match self {
            Self::Fp8 => 0,
            Self::Nvfp4 => (head_dim / 16) * 2,
        }
    }
}

pub(super) static NEXT_QWEN4_SLOT_UID: AtomicU64 = AtomicU64::new(1);
pub(super) static ACTIVE_QWEN4_LOOP_FP: parking_lot::Mutex<Option<Qwen4LoopFingerprint>> =
    parking_lot::Mutex::new(None);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct QsaBatchSlotGpu {
    pub(super) k_cache: u64,
    pub(super) v_cache: u64,
    pub(super) idx_k_raw_cache: u64,
    pub(super) idx_k_blk_cache: u64,
    pub(super) max_ctx: i32,
    pub(super) pad: i32,
    /// NVFP4 block-scale buffers (0 when the slot is FP8). Appended at the
    /// end so the FP8 field offsets are unchanged; the CUDA `QsaBatchSlot`
    /// struct matches this layout exactly.
    pub(super) k_scl: u64,
    pub(super) v_scl: u64,
}

pub(super) enum Qwen4SlotTarget<'a, 'b> {
    Single(&'a mut Qwen4SlotStateGpu),
    Batch(&'a mut [&'b mut Qwen4SlotStateGpu]),
    BatchSpec {
        slots: &'a mut [&'b mut Qwen4SlotStateGpu],
        k_steps: usize,
    },
    /// Piggyback mixed prefill + decode in ONE shared 40-layer forward pass:
    /// rows `[0..prefill_rows]` advance `prefill`, while rows `[prefill_rows..prefill_rows+B]`
    /// advance `decode_slots` by 1 token each and compute logits/sampling ONLY for the `B` decode rows.
    Mixed {
        prefill: &'a mut Qwen4SlotStateGpu,
        prefill_rows: usize,
        decode_slots: &'a mut [&'b mut Qwen4SlotStateGpu],
    },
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

/// Grouped per-slot speculative decoding state (DFlash2 KV ring).
#[derive(Default)]
pub struct Qwen4SpecSlotState {
    /// Lazily allocated 5-layer FP16 sliding-window KV ring (~20 MiB) for Qwen4 DFlash2 drafter.
    pub dflash2: Option<Qwen4Dflash2SlotState>,
}

impl Qwen4SpecSlotState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_and_invalidate(&mut self) {
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset();
            df2.invalidate_snaps();
        }
    }

    pub fn invalidate_conv_snap(&mut self) {
        if let Some(ref mut df2) = self.dflash2 {
            df2.invalidate_conv_snap();
        }
    }

    pub fn restore_snap(&mut self, use_conv: bool, chosen_pos: usize, stream: &CudaStream) -> Result<()> {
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
        Ok(())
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
    /// 18 QSA full visits (10 base + 8 looped): K/V `[max_ctx, 2 * 256]` + indexer raw/compressed keys.
    /// Storage format is `kv_quant`: FP8 (1 B/elem) by default; NVFP4 packs the
    /// same logical layout at half the data bytes plus per-block scales below.
    pub kv_quant: KvQuant,
    pub qsa_k: Vec<DeviceBuf>,
    pub qsa_v: Vec<DeviceBuf>,
    /// 4-bit KV per-block metadata buffers (empty unless `kv_quant == Nvfp4`):
    /// `[max_ctx, n_head_kv, (head_dim / 16) * 2]` packed FP8 e4m3 `[min, scale]` pairs.
    pub qsa_k_scl: Vec<DeviceBuf>,
    pub qsa_v_scl: Vec<DeviceBuf>,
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
    /// Cached Blackwell CUDA Graphs for single-token sampled/penalized/overlay decode: keyed by `(cfg_key, slot_uid)`
    pub sampled_decode_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for multi-row speculative verify (`rows = 2..=8`): keyed by `(cfg_key, slot_uid, rows)`
    pub verify_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    /// Grouped per-slot speculative drafter state (DFlash2 KV ring).
    pub spec: Qwen4SpecSlotState,
    /// Rolling window of recent generated tokens in the active turn for GPU presence/frequency/repetition penalties.
    pub gen_penalty_ring: std::collections::VecDeque<u32>,
    pub gen_penalty_counts: std::collections::HashMap<u32, u16>,
    /// True when this slot's cached conversation belongs to a `TurnPriority::Background` turn
    /// (preferred eviction victim over warm interactive chats).
    pub is_background: bool,
    /// Optional client session ID (`X-Basalt-Session`) that last populated this slot.
    pub session_id: Option<String>,
    /// Unix timestamp (seconds) when this slot was last updated.
    pub last_used_unix: u64,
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
        Self::alloc_for_passes_kv(w, max_ctx, max_passes, stream, KvQuant::Fp8)
    }

    /// Allocate with an explicit KV storage format. NVFP4 slots allocate
    /// packed data buffers plus per-block scale buffers; kernels must be
    /// launched with the matching format (see `kv_quant`).
    pub fn alloc_for_passes_kv(
        w: &Qwen4Weights,
        max_ctx: usize,
        max_passes: usize,
        stream: &CudaStream,
        kv_quant: KvQuant,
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

        let kv_bytes = max_ctx_aligned * g.n_head_kv * kv_quant.data_bytes_per_token_head(g.head_dim);
        let kv_scl_bytes =
            max_ctx_aligned * g.n_head_kv * kv_quant.scale_bytes_per_token_head(g.head_dim);
        let idx_raw_bytes = 32 * g.indexer_head_dim * 4; // F32 32-token ring (16 KiB/visit vs >128 MiB!)
        let idx_blk_bytes = (max_ctx_aligned / 4) * g.indexer_head_dim; // FP8
        let mut qsa_k = Vec::with_capacity(n_full);
        let mut qsa_v = Vec::with_capacity(n_full);
        let mut qsa_k_scl = Vec::with_capacity(n_full);
        let mut qsa_v_scl = Vec::with_capacity(n_full);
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
            if kv_scl_bytes > 0 {
                let mut ks = DeviceBuf::alloc(kv_scl_bytes)?;
                let mut vs = DeviceBuf::alloc(kv_scl_bytes)?;
                ks.zero_async(stream)?;
                vs.zero_async(stream)?;
                qsa_k_scl.push(ks);
                qsa_v_scl.push(vs);
            }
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
            kv_quant,
            qsa_k,
            qsa_v,
            qsa_k_scl,
            qsa_v_scl,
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
            sampled_decode_graphs: std::collections::HashMap::new(),
            verify_graphs: std::collections::HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
            spec: Qwen4SpecSlotState::new(),
            gen_penalty_ring: std::collections::VecDeque::with_capacity(QWEN4_PENALTY_WINDOW),
            gen_penalty_counts: std::collections::HashMap::with_capacity(256),
            is_background: false,
            session_id: None,
            last_used_unix: 0,
        })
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
        self.spec.reset_and_invalidate();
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

    /// Deep-clone the live GPU KV + GDN SSM + PLE recurrent state from `src` into `self`
    /// using zero-alloc async D2D memcpys (`[0..src.pos)` for QSA KV and compressed indexer blocks).
    /// Used by `fork_think` to launch simultaneous parallel thought branches across sibling GPU slots.
    pub fn clone_state_from(&mut self, src: &Qwen4SlotStateGpu, stream: &CudaStream) -> Result<()> {
        if src.pos > self.max_ctx {
            bail!(
                "cannot clone slot state: src.pos={} exceeds dst.max_ctx={}",
                src.pos,
                self.max_ctx
            );
        }
        if src.gdn_ssm.len() > self.gdn_ssm.len() || src.qsa_k.len() > self.qsa_k.len() {
            bail!(
                "cannot clone slot state: layer visit count mismatch (src lin={} full={}, dst lin={} full={})",
                src.gdn_ssm.len(),
                src.qsa_k.len(),
                self.gdn_ssm.len(),
                self.qsa_k.len()
            );
        }
        if src.kv_quant != self.kv_quant {
            bail!(
                "cannot clone slot state: kv_quant mismatch (src={}, dst={})",
                src.kv_quant.as_str(),
                self.kv_quant.as_str()
            );
        }
        // Invalidate child's prefix/conv cache affinity so temporary forked branches never falsely
        // match a future unrelated chat turn, while keeping allocated snapshot buffers reusable.
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        self.spec.reset_and_invalidate();

        let st = stream.raw();
        for (dst, s) in self.gdn_ssm.iter_mut().zip(src.gdn_ssm.iter()) {
            let n = s.bytes().min(dst.bytes());
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), s.as_ptr(), n, st)
            })?;
        }
        for (dst, s) in self.gdn_conv.iter_mut().zip(src.gdn_conv.iter()) {
            let n = s.bytes().min(dst.bytes());
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), s.as_ptr(), n, st)
            })?;
        }
        let ple_n = src.ple_conv_hist.bytes().min(self.ple_conv_hist.bytes());
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ple_conv_hist.as_mut_ptr(),
                src.ple_conv_hist.as_ptr(),
                ple_n,
                st,
            )
        })?;

        if src.pos > 0 {
            let kv_row_bytes = src.qsa_k[0].bytes() / src.max_ctx;
            let kv_copy_bytes = src.pos * kv_row_bytes;
            let blk_count = src.pos.div_ceil(4);
            let idx_blk_row_bytes = src.qsa_idx_k_blk[0].bytes() / (src.max_ctx / 4);
            let idx_blk_copy_bytes = blk_count * idx_blk_row_bytes;

            for i in 0..src.qsa_k.len() {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_k[i].as_mut_ptr(),
                        src.qsa_k[i].as_ptr(),
                        kv_copy_bytes.min(self.qsa_k[i].bytes()),
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_v[i].as_mut_ptr(),
                        src.qsa_v[i].as_ptr(),
                        kv_copy_bytes.min(self.qsa_v[i].bytes()),
                        st,
                    )
                })?;
                if !src.qsa_k_scl.is_empty() {
                    let scl_row_bytes = src.qsa_k_scl[0].bytes() / src.max_ctx;
                    let scl_copy_bytes = src.pos * scl_row_bytes;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.qsa_k_scl[i].as_mut_ptr(),
                            src.qsa_k_scl[i].as_ptr(),
                            scl_copy_bytes.min(self.qsa_k_scl[i].bytes()),
                            st,
                        )
                    })?;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.qsa_v_scl[i].as_mut_ptr(),
                            src.qsa_v_scl[i].as_ptr(),
                            scl_copy_bytes.min(self.qsa_v_scl[i].bytes()),
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_idx_k_raw[i].as_mut_ptr(),
                        src.qsa_idx_k_raw[i].as_ptr(),
                        src.qsa_idx_k_raw[i]
                            .bytes()
                            .min(self.qsa_idx_k_raw[i].bytes()),
                        st,
                    )
                })?;
                if idx_blk_copy_bytes > 0 {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.qsa_idx_k_blk[i].as_mut_ptr(),
                            src.qsa_idx_k_blk[i].as_ptr(),
                            idx_blk_copy_bytes.min(self.qsa_idx_k_blk[i].bytes()),
                            st,
                        )
                    })?;
                }
            }
        }

        self.pos = src.pos;
        self.ple_prev_tokens = src.ple_prev_tokens;
        self.last_loop_fp = src.last_loop_fp;
        self.eos_token_id = src.eos_token_id;
        Ok(())
    }

    /// Seed this slot's system-prompt `prefix_snap` and QSA KV prefix `[0..snap.pos)` from a
    /// sibling slot via async D2D memcpys (~0.2 ms for a 21K system prompt vs ~3.5 s cold prefill).
    /// Synchronizes `stream` before returning so `src` may be unlocked safely immediately after.
    pub fn clone_prefix_snap_from(
        &mut self,
        src: &Qwen4SlotStateGpu,
        stream: &CudaStream,
    ) -> Result<bool> {
        let Some(ref ps) = src.prefix_snap else {
            return Ok(false);
        };
        let sp = ps.pos;
        if sp == 0
            || (sp & 3) != 0
            || ps.tokens.len() != sp
            || sp > self.max_ctx
            || src.gdn_ssm.len() > self.gdn_ssm.len()
            || src.qsa_k.len() > self.qsa_k.len()
            || src.kv_quant != self.kv_quant
        {
            return Ok(false);
        }

        if self.prefix_snap.is_none() {
            let needed = Self::snap_alloc_bytes(&ps.gdn_ssm, &ps.gdn_conv, &ps.ple_conv_hist);
            let min_free = super::graphs::snap_alloc_min_free_bytes();
            if !super::graphs::has_free_vram_for_alloc(needed, min_free) {
                tracing::warn!(
                    slot_uid = self.slot_uid,
                    needed_mib = needed / (1024 * 1024),
                    free_mib = super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    min_free_mib = min_free / (1024 * 1024),
                    "skipping sibling prefix_snap seed to preserve GPU VRAM reserve"
                );
                return Ok(false);
            }
        }

        self.pos = 0;
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        if let Some(ref mut cs) = self.conv_snap {
            cs.pos = 0;
            cs.tokens.clear();
        }
        self.spec.reset_and_invalidate();

        let st = stream.raw();
        let kv_row_bytes = src.qsa_k[0].bytes() / src.max_ctx;
        let kv_copy_bytes = sp * kv_row_bytes;
        let idx_blk_row_bytes = src.qsa_idx_k_blk[0].bytes() / (src.max_ctx / 4);
        let idx_blk_copy_bytes = (sp / 4) * idx_blk_row_bytes;

        for i in 0..src.qsa_k.len() {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    self.qsa_k[i].as_mut_ptr(),
                    src.qsa_k[i].as_ptr(),
                    kv_copy_bytes.min(self.qsa_k[i].bytes()),
                    st,
                )
            })?;
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    self.qsa_v[i].as_mut_ptr(),
                    src.qsa_v[i].as_ptr(),
                    kv_copy_bytes.min(self.qsa_v[i].bytes()),
                    st,
                )
            })?;
            if !src.qsa_k_scl.is_empty() {
                let scl_row_bytes = src.qsa_k_scl[0].bytes() / src.max_ctx;
                let scl_copy_bytes = sp * scl_row_bytes;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_k_scl[i].as_mut_ptr(),
                        src.qsa_k_scl[i].as_ptr(),
                        scl_copy_bytes.min(self.qsa_k_scl[i].bytes()),
                        st,
                    )
                })?;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_v_scl[i].as_mut_ptr(),
                        src.qsa_v_scl[i].as_ptr(),
                        scl_copy_bytes.min(self.qsa_v_scl[i].bytes()),
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    self.qsa_idx_k_raw[i].as_mut_ptr(),
                    src.qsa_idx_k_raw[i].as_ptr(),
                    src.qsa_idx_k_raw[i]
                        .bytes()
                        .min(self.qsa_idx_k_raw[i].bytes()),
                    st,
                )
            })?;
            if idx_blk_copy_bytes > 0 {
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.qsa_idx_k_blk[i].as_mut_ptr(),
                        src.qsa_idx_k_blk[i].as_ptr(),
                        idx_blk_copy_bytes.min(self.qsa_idx_k_blk[i].bytes()),
                        st,
                    )
                })?;
            }
        }

        let saved = Self::save_snap_into(
            &mut self.prefix_snap,
            sp,
            ps.ple_prev_tokens,
            &ps.gdn_ssm,
            &ps.gdn_conv,
            &ps.ple_conv_hist,
            &mut self.spec.dflash2,
            &ps.tokens,
            ps.loop_fp,
            false,
            stream,
        )?;
        self.last_loop_fp = ps.loop_fp;
        self.eos_token_id = src.eos_token_id;
        stream.sync()?;
        Ok(saved)
    }

    /// Clears all cached CUDA Graphs owned by this slot to reclaim driver memory under VRAM pressure.
    pub fn clear_cached_graphs(&mut self) -> usize {
        let n = self.decode_graphs.len()
            + self.sampled_decode_graphs.len()
            + self.verify_graphs.len();
        self.decode_graphs.clear();
        self.sampled_decode_graphs.clear();
        self.verify_graphs.clear();
        n
    }

    fn snap_alloc_bytes(
        gdn_ssm: &[DeviceBuf],
        gdn_conv: &[DeviceBuf],
        ple_conv_hist: &DeviceBuf,
    ) -> u64 {
        let ssm: u64 = gdn_ssm.iter().map(|b| b.bytes() as u64).sum();
        let conv: u64 = gdn_conv.iter().map(|b| b.bytes() as u64).sum();
        ssm.saturating_add(conv)
            .saturating_add(ple_conv_hist.bytes() as u64)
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
    ) -> Result<bool> {
        if pos == 0 || (pos & 3) != 0 || tokens.len() != pos {
            return Ok(false);
        }
        if target.is_none() {
            let needed = Self::snap_alloc_bytes(gdn_ssm, gdn_conv, ple_conv_hist);
            let min_free = super::graphs::snap_alloc_min_free_bytes();
            if !super::graphs::has_free_vram_for_alloc(needed, min_free) {
                tracing::warn!(
                    is_conv,
                    needed_mib = needed / (1024 * 1024),
                    free_mib = super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    min_free_mib = min_free / (1024 * 1024),
                    "skipping optional recurrent snapshot allocation to preserve GPU VRAM reserve"
                );
                return Ok(false);
            }
            let alloc_res: barbatos_cuda_sys::Result<(Vec<DeviceBuf>, Vec<DeviceBuf>, DeviceBuf)> =
                (|| {
                    let mut dst_ssm = Vec::with_capacity(gdn_ssm.len());
                    let mut dst_conv = Vec::with_capacity(gdn_conv.len());
                    for b in gdn_ssm {
                        dst_ssm.push(DeviceBuf::alloc(b.bytes())?);
                    }
                    for b in gdn_conv {
                        dst_conv.push(DeviceBuf::alloc(b.bytes())?);
                    }
                    let dst_ple = DeviceBuf::alloc(ple_conv_hist.bytes())?;
                    Ok((dst_ssm, dst_conv, dst_ple))
                })();
            let (dst_ssm, dst_conv, dst_ple) = match alloc_res {
                Ok(bufs) => bufs,
                Err(e) => {
                    tracing::warn!(
                        is_conv,
                        needed_mib = needed / (1024 * 1024),
                        error = %e,
                        "skipping optional recurrent snapshot allocation after GPU allocation failure"
                    );
                    return Ok(false);
                }
            };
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
        Ok(true)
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
        let _ = Self::save_snap_into(
            &mut self.prefix_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.spec.dflash2,
            tokens,
            loop_fp,
            false,
            stream,
        )?;
        Ok(())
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
        let _ = Self::save_snap_into(
            &mut self.conv_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.spec.dflash2,
            tokens,
            loop_fp,
            true,
            stream,
        )?;
        Ok(())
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
        let conv_meta = self
            .conv_snap
            .as_ref()
            .map(|s| (s.pos, s.passes, s.loop_fp, s.tokens.as_slice()));
        let prefix_meta = self
            .prefix_snap
            .as_ref()
            .map(|s| (s.pos, s.passes, s.loop_fp, s.tokens.as_slice()));
        let Some((use_conv, chosen_pos)) =
            select_recurrent_snap_hit(conv_meta, prefix_meta, prompt_ids, loop_fp)
        else {
            return Ok(None);
        };
        // If we branch from `prefix_snap` (earlier than `conv_snap`), positions `>= sys_hit` will
        // be overwritten, so invalidate `conv_snap` immediately to preserve KV/recurrent consistency.
        if !use_conv {
            if let Some(ref mut cs) = self.conv_snap {
                cs.pos = 0;
                cs.tokens.clear();
            }
            self.spec.invalidate_conv_snap();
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
        self.spec.restore_snap(use_conv, chosen_pos, stream)?;
        Ok(Some(chosen_pos))
    }
}

/// Pure prefix-snapshot selection helper shared by `try_restore_prefix_snap_with_fp`
/// and offline boundary tests (MOD-288).
///
/// Returns `Some((use_conv, chosen_pos))` only when `prompt_ids` is a **strict**
/// extension (`prompt_ids.len() > snap.pos`) with byte/token-identical prefix AND
/// identical `passes` and full `Qwen4LoopFingerprint`.
fn select_recurrent_snap_hit(
    conv_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prefix_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prompt_ids: &[u32],
    loop_fp: Qwen4LoopFingerprint,
) -> Option<(bool, usize)> {
    let matches = |opt: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>| -> usize {
        match opt {
            Some((pos, passes, fp, tokens))
                if pos > 0
                    && passes == loop_fp.passes
                    && fp == loop_fp
                    && prompt_ids.len() > pos
                    && tokens.len() == pos
                    && prompt_ids[..pos] == tokens[..] =>
            {
                pos
            }
            _ => 0,
        }
    };
    let conv_hit = matches(conv_snap);
    let sys_hit = matches(prefix_snap);
    if conv_hit == 0 && sys_hit == 0 {
        return None;
    }
    let use_conv = conv_hit >= sys_hit;
    Some((use_conv, if use_conv { conv_hit } else { sys_hit }))
}

#[cfg(test)]
mod bm_prefix_snap_tests {
    use super::*;

    fn fp(passes: usize, v4_uid: u64) -> Qwen4LoopFingerprint {
        Qwen4LoopFingerprint {
            loop_start: 0,
            loop_end: 0,
            passes,
            alpha_bits: 0,
            adaptive_blend: false,
            v4_uid,
        }
    }

    #[test]
    fn bm_prefix_snap_requires_strict_prefix_exact_tokens_and_matching_fingerprint() {
        let sys_toks = [10u32, 20, 30, 40];
        let conv_toks = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let fp1 = fp(1, 0);
        let fp_overlay = fp(1, 7);
        let fp_passes2 = fp(2, 0);

        let sys = Some((4, 1, fp1, sys_toks.as_slice()));
        let conv = Some((8, 1, fp1, conv_toks.as_slice()));

        // Warm continuation extending conv_snap chooses conv_snap (pos 8).
        let warm = [10u32, 20, 30, 40, 50, 60, 70, 80, 90];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &warm, fp1), Some((true, 8)));

        // Exact equal length (no suffix token to prefill) must NOT match conv_snap; falls back to sys (pos 4).
        assert_eq!(select_recurrent_snap_hit(conv, sys, &conv_toks, fp1), Some((false, 4)));
        assert_eq!(select_recurrent_snap_hit(None, sys, &sys_toks, fp1), None);

        // Single-token edit inside system prefix (e.g., memory replacement / one space / delimiter)
        // must force full cold recomputation (None).
        let edited_sys = [10u32, 20, 999, 40, 50, 60, 70, 80, 90];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &edited_sys, fp1), None);
        let edited_delim = [10u32, 20, 30, 41, 50];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &edited_delim, fp1), None);

        // Branching after system prefix (e.g., fork / compaction / retry) hits prefix_snap (use_conv=false),
        // signaling caller to invalidate stale conv_snap.
        let branched = [10u32, 20, 30, 40, 99, 100];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &branched, fp1), Some((false, 4)));

        // Overlay or loop-pass mismatch cannot spuriously match even with identical tokens.
        assert_eq!(select_recurrent_snap_hit(conv, sys, &warm, fp_overlay), None);
        assert_eq!(select_recurrent_snap_hit(conv, sys, &warm, fp_passes2), None);
    }
}
