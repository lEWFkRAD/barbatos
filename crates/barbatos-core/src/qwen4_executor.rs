//! Native Blackwell SM 12.0 Executor for Looped Qwen4-35B-A3B (`arch = "qwen4_moe"`).
//!
//! Features:
//! - Exact 40-layer hybrid GDN (30) + QSA (10) architecture with 4-stream hyper-connections
//! - Runtime-scheduled Gen-4 looping (`core=[16,24), passes ∈ {1,2,3}, alpha=0.35, blend=exit`)
//! - Offloaded Q4_0 PLE n-gram table (`0 GiB` VRAM) with exact `rem_euclid` hashing
//! - GPU Top-K ($K=64$) + Shannon entropy + top-2 margin extraction (`<2 µs`) for Dual-Motor EVOI
//!   and Precision-Weighted UTF-8 Byte-Trie KL-Barycenter coupling!

use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{check, ffi, CudaGraphExec, CudaStream, DeviceBuf};
use barbatos_loader::ModelPack;

use crate::qwen4_dflash2::{
    Qwen4Dflash2Runtime, Qwen4Dflash2SlotState, Qwen4Dflash2Weights, Qwen4TapMode, QDF2_BLOCK,
    QDF2_MAX_DRAFTS, QDF2_WIDTH,
};
use crate::qwen4_loop_v4::Qwen4LoopAdapterV4;
use crate::qwen4_weights::{Qwen4HcWeights, Qwen4MixerWeights, Qwen4PleLayerWeights, Qwen4Weights};

pub const QWEN4_MAX_EXEC_ROWS: usize = 2048;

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

/// Lightweight GPU recurrent snapshot (`gdn_ssm` + `gdn_conv` + `ple_conv_hist`, ~88 MiB)
/// at a 4-token-aligned prefix boundary (e.g. end of system prompt). QSA KV caches (`qsa_k/v/idx_k_blk`)
/// are append-only in place inside the same slot, so restoring this snapshot + rewinding `slot.pos`
/// gives instant ~0.05 ms prefix-cache hits without re-prefilling!
pub struct Qwen4RecurrentSnap {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub passes: usize,
    pub ple_prev_tokens: [u32; 2],
    pub gdn_ssm: Vec<DeviceBuf>,
    pub gdn_conv: Vec<DeviceBuf>,
    pub ple_conv_hist: DeviceBuf,
}

/// Per-slot persistent recurrent + QSA KV state for Qwen4-35B-A3B.
pub struct Qwen4SlotStateGpu {
    pub max_ctx: usize,
    pub pos: usize,
    /// 36 linear visits (30 base + 6 looped): `ssm_state[32 * 128 * 128]` F32 (2 MiB/visit)
    pub gdn_ssm: Vec<DeviceBuf>,
    /// 36 linear visits: `conv_state[8192 * 3]` F32 (96 KiB/visit)
    pub gdn_conv: Vec<DeviceBuf>,
    /// 12 QSA full visits (10 base + 2 looped): FP8 K/V `[max_ctx, 2 * 256]` + indexer raw/compressed keys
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
    /// Lazily allocated recurrent-state snapshot at the latest shared system-prompt prefix
    pub prefix_snap: Option<Qwen4RecurrentSnap>,
    /// Cached Blackwell CUDA Graph for single-token decode: keyed by
    /// `(loop_start, loop_end, passes, alpha_bits, adaptive_blend, has_v4, v4_cd_omega_bits, topk_k)`
    pub decode_graph: Option<(usize, usize, usize, u32, bool, bool, u32, usize, CudaGraphExec)>,
    /// Cached Blackwell CUDA Graphs for multi-row speculative verify (`rows = 2..=8`): keyed by
    /// `(loop_start, loop_end, passes, alpha_bits, adaptive_blend, has_v4, v4_cd_omega_bits, rows)`
    pub verify_graphs: std::collections::HashMap<(usize, usize, usize, u32, bool, bool, u32, usize), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    /// Lazily allocated 5-layer FP16 sliding-window KV ring (~20 MiB) for Qwen4 DFlash2 drafter.
    pub dflash2: Option<Qwen4Dflash2SlotState>,
}

impl Qwen4SlotStateGpu {
    pub fn alloc(w: &Qwen4Weights, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        let g = &w.geometry;
        let max_ctx_aligned = ((max_ctx + 3) / 4) * 4;
        // Allocate enough isolated visit slots for up to passes=3 on [12,28) (54 linear + 18 full -> cap at 60/18)
        let n_lin = g.num_linear_visits.max(60);
        let n_full = g.num_full_visits.max(18);
        let ssm_bytes = g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * 4; // 2 MiB
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim; // 8192
        let conv_bytes = conv_dim * (g.ssm_conv_kernel - 1) * 4; // 96 KiB

        let mut gdn_ssm = Vec::with_capacity(n_lin);
        let mut gdn_conv = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let mut s = DeviceBuf::alloc(ssm_bytes)?;
            let mut c = DeviceBuf::alloc(conv_bytes)?;
            s.zero_async(stream)?;
            c.zero_async(stream)?;
            gdn_ssm.push(s);
            gdn_conv.push(c);
        }

        let kv_bytes = max_ctx_aligned * g.n_head_kv * g.head_dim; // FP8 1B/elem
        let idx_raw_bytes = max_ctx_aligned * g.indexer_head_dim * 4; // F32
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

        Ok(Self {
            max_ctx: max_ctx_aligned,
            pos: 0,
            gdn_ssm,
            gdn_conv,
            qsa_k,
            qsa_v,
            qsa_idx_k_raw,
            qsa_idx_k_blk,
            ple_conv_hist,
            ple_prev_tokens: [g.eos_token_id, g.eos_token_id],
            eos_token_id: g.eos_token_id,
            prefix_tokens: Vec::new(),
            prefix_snap: None,
            decode_graph: None,
            verify_graphs: std::collections::HashMap::new(),
            graph_captures: 0,
            graph_replays: 0,
            dflash2: None,
        })
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        self.pos = 0;
        self.ple_prev_tokens = [self.eos_token_id, self.eos_token_id];
        self.prefix_tokens.clear();
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset();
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

    /// Snapshot current GDN + PLE recurrent state at `self.pos` (must be a multiple of 4 so QSA
    /// 4-token compressed indexer blocks `[0..pos/4)` are completely populated in place).
    pub fn save_prefix_snap(&mut self, tokens: &[u32], passes: usize, stream: &CudaStream) -> Result<()> {
        if self.pos == 0 || (self.pos & 3) != 0 || tokens.len() != self.pos {
            return Ok(());
        }
        if self.prefix_snap.is_none() {
            let mut gdn_ssm = Vec::with_capacity(self.gdn_ssm.len());
            let mut gdn_conv = Vec::with_capacity(self.gdn_conv.len());
            for b in &self.gdn_ssm {
                gdn_ssm.push(DeviceBuf::alloc(b.bytes())?);
            }
            for b in &self.gdn_conv {
                gdn_conv.push(DeviceBuf::alloc(b.bytes())?);
            }
            let ple_conv_hist = DeviceBuf::alloc(self.ple_conv_hist.bytes())?;
            self.prefix_snap = Some(Qwen4RecurrentSnap {
                tokens: Vec::new(),
                pos: 0,
                passes,
                ple_prev_tokens: self.ple_prev_tokens,
                gdn_ssm,
                gdn_conv,
                ple_conv_hist,
            });
        }
        let st = stream.raw();
        let snap = self.prefix_snap.as_mut().unwrap();
        for (dst, src) in snap.gdn_ssm.iter_mut().zip(self.gdn_ssm.iter()) {
            check(unsafe { ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st) })?;
        }
        for (dst, src) in snap.gdn_conv.iter_mut().zip(self.gdn_conv.iter()) {
            check(unsafe { ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st) })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                snap.ple_conv_hist.as_mut_ptr(),
                self.ple_conv_hist.as_ptr(),
                self.ple_conv_hist.bytes(),
                st,
            )
        })?;
        snap.tokens = tokens.to_vec();
        snap.pos = self.pos;
        snap.passes = passes;
        snap.ple_prev_tokens = self.ple_prev_tokens;
        if let Some(ref mut df2) = self.dflash2 {
            df2.save_prefix_snap(self.pos, stream)?;
        }
        Ok(())
    }

    /// Restore recurrent state if `prompt_ids` strictly extends our saved 4-aligned prefix snapshot.
    /// Returns `Some(snap_pos)` on hit (so caller only prefills `&prompt_ids[snap_pos..]`), else `None`.
    pub fn try_restore_prefix_snap(
        &mut self,
        prompt_ids: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<Option<usize>> {
        let Some(ref snap) = self.prefix_snap else {
            return Ok(None);
        };
        if snap.pos == 0
            || snap.passes != passes
            || prompt_ids.len() <= snap.pos
            || prompt_ids[..snap.pos] != snap.tokens[..]
        {
            return Ok(None);
        }
        let st = stream.raw();
        for (dst, src) in self.gdn_ssm.iter_mut().zip(snap.gdn_ssm.iter()) {
            check(unsafe { ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st) })?;
        }
        for (dst, src) in self.gdn_conv.iter_mut().zip(snap.gdn_conv.iter()) {
            check(unsafe { ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st) })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ple_conv_hist.as_mut_ptr(),
                snap.ple_conv_hist.as_ptr(),
                snap.ple_conv_hist.bytes(),
                st,
            )
        })?;
        self.pos = snap.pos;
        self.ple_prev_tokens = snap.ple_prev_tokens;
        if let Some(ref mut df2) = self.dflash2 {
            if !df2.restore_prefix_snap(snap.pos, stream)? {
                df2.reset();
            }
        }
        Ok(Some(snap.pos))
    }
}

struct Qwen4Scratch {
    tok_ids: DeviceBuf,
    d_pos: DeviceBuf,       // [1] i32 device position for CUDA Graph single-token decode
    x_emb: DeviceBuf,       // [R, 2048]
    h_cur: DeviceBuf,       // [R, 8192]
    h_norm: DeviceBuf,      // [R, 8192]
    h_pass0: DeviceBuf,     // [R, 8192] (saved at pass-0 exit of core)
    loop_anchor: DeviceBuf, // [R, 8192] (v4 prelude exit saved right before core_start)
    loop_s_prev: DeviceBuf, // [R, 8192] (v4 previous pass exit saved at core_end)
    loop_cat: DeviceBuf,    // [R, 16384] (v4 WorkspaceEntry [ns, na] concat buffer)
    hc_z: DeviceBuf,        // [R, 256]
    hc_up: DeviceBuf,       // [R, 8192]
    hc_inj: DeviceBuf,      // [R, 4]
    branch_in: DeviceBuf,   // [R, 2048]
    branch_out: DeviceBuf,  // [R, 2048]
    // GDN / QSA workspaces
    qkv_buf: DeviceBuf,     // [R, 8192] (also holds QSA q_proj [R, 8192])
    qkv_silu: DeviceBuf,    // [R, 8192]
    z_gate: DeviceBuf,      // [R, 4096] (also holds QSA gate [R, 4096])
    gdn_out: DeviceBuf,     // [R, 4096] (also holds QSA Q [R, 4096] / attn_out [R, 4096])
    gdn_alpha: DeviceBuf,   // [R, 32]
    gdn_beta: DeviceBuf,    // [R, 32]
    qsa_k: DeviceBuf,       // [R, 512]
    qsa_v: DeviceBuf,       // [R, 512]
    idx_q_in: DeviceBuf,    // [R, 512]
    idx_k_in: DeviceBuf,    // [R, 128]
    idx_q_out: DeviceBuf,   // [R, 512]
    qsa_split_buf: DeviceBuf,// 1 MiB FlashDecoding Split-KV + parallel sparse QSA indexer scratch
    // PLE workspaces
    ple_emb: DeviceBuf,     // [R, 2048]
    ple_key: DeviceBuf,     // [R, 8192]
    ple_val: DeviceBuf,     // [R, 2048]
    ple_gated: DeviceBuf,   // [R, 8192]
    // MoE workspaces
    q8_act: DeviceBuf,        // [R * (4096/32) * 48] pre-quantized Q8_1 activations for fast Q8_0 preq GEMV!
    router_logits: DeviceBuf, // [R, 256]
    exp_ids: DeviceBuf,       // [R, 8]
    exp_weights: DeviceBuf,   // [R, 8]
    moe_scratch_gu: DeviceBuf,// [R * 8 * 512]
    moe_scratch_aux: DeviceBuf,// 32 MiB aux for grouped/TC MoE
    shexp_h: DeviceBuf,       // [R, 512]
    shexp_out: DeviceBuf,     // [R, 2048]
    shexp_scalar: DeviceBuf,  // [R, 1]
    // Logits & Top-K
    logits: DeviceBuf,        // [1, 248320] F32
    topk_ids: DeviceBuf,      // [64] i32
    topk_probs: DeviceBuf,    // [64] f32
    topk_entropy: DeviceBuf,  // [1] f32
    topk_margin: DeviceBuf,   // [1] f32
    loop_drift: DeviceBuf,    // [R * 4] f32 per-stream pass-0->pass-1 L2 drift telemetry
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
            qsa_split_buf: DeviceBuf::alloc(8 * 1024 * 1024)?,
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

/// Lazily allocated per-step recurrent snapshot & batched-verify scratch for Qwen4 DFlash2 (~800 MiB).
struct Qwen4SpecSnapBuf {
    /// Per linear visit: `[QDF2_MAX_DRAFTS, 32, 128, 128]` F32 (14 MiB / visit)
    gdn_ssm_snaps: Vec<DeviceBuf>,
    /// Per linear visit: `[QDF2_MAX_DRAFTS, 8192, 3]` F32 (672 KiB / visit)
    gdn_conv_snaps: Vec<DeviceBuf>,
    /// `[QDF2_MAX_DRAFTS, 8192, 9]` F32 (~2 MiB)
    ple_conv_snaps: DeviceBuf,
    /// `[QDF2_BLOCK, n_vocab]` F32 (~7.95 MiB)
    verify_logits: DeviceBuf,
    /// `[QDF2_BLOCK]` i32 (32 B)
    verify_argmax: DeviceBuf,
}

impl Qwen4SpecSnapBuf {
    fn alloc(w: &Qwen4Weights) -> Result<Self> {
        let g = &w.geometry;
        let n_lin = g.num_linear_visits.max(60);
        let ssm_step_bytes = g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * 4;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_bytes = conv_dim * (g.ssm_conv_kernel - 1) * 4;
        let mut gdn_ssm_snaps = Vec::with_capacity(n_lin);
        let mut gdn_conv_snaps = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            gdn_ssm_snaps.push(DeviceBuf::alloc(QDF2_MAX_DRAFTS * ssm_step_bytes)?);
            gdn_conv_snaps.push(DeviceBuf::alloc(QDF2_MAX_DRAFTS * conv_step_bytes)?);
        }
        let ple_conv_snaps = DeviceBuf::alloc(QDF2_MAX_DRAFTS * g.hc_count * g.n_embd * 9 * 4)?;
        let verify_logits = DeviceBuf::alloc(QDF2_BLOCK * g.n_vocab * 4)?;
        let verify_argmax = DeviceBuf::alloc(QDF2_BLOCK * 4)?;
        Ok(Self {
            gdn_ssm_snaps,
            gdn_conv_snaps,
            ple_conv_snaps,
            verify_logits,
            verify_argmax,
        })
    }
}

pub struct Qwen4Executor {
    pub weights: Arc<Qwen4Weights>,
    pub stream: CudaStream,
    scratch: Qwen4Scratch,
    pub loop_cfg: Qwen4LoopConfig,
    /// Optional Open-Channel v4 pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`, `T=3`, `L12..27`).
    pub loop_v4: Option<Arc<Qwen4LoopAdapterV4>>,
    /// Optional native Blackwell GPU Qwen4 DFlash2 Block-8 speculative drafter.
    pub dflash2: Option<Qwen4Dflash2Runtime>,
    /// Lazily allocated per-step GDN/PLE snapshot + batched verify logits scratch.
    spec_snap: Option<Qwen4SpecSnapBuf>,
    /// Reusable host buffer for block-verify PLE gather (zero heap alloc per verify step).
    ple_verify_host: Vec<f32>,
}

impl Qwen4Executor {
    pub fn new(weights: Arc<Qwen4Weights>) -> Result<Self> {
        let stream = CudaStream::new()?;
        let scratch = Qwen4Scratch::alloc(QWEN4_MAX_EXEC_ROWS, weights.geometry.n_vocab)?;
        let mut loop_cfg = Qwen4LoopConfig::from_weights(&weights);
        let mut loop_v4 = None;
        if let Ok(path) = std::env::var("BARBATOS_QWEN4_LOOP_ADAPTER") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                let adp = Arc::new(Qwen4LoopAdapterV4::load(std::path::Path::new(trimmed), &stream)?);
                if adp.entry_rank > 256 || adp.max_mixer_rank > 256 {
                    bail!(
                        "v4 loop adapter rank ({} / {}) exceeds hc_z scratch capacity 256",
                        adp.entry_rank,
                        adp.max_mixer_rank
                    );
                }
                loop_cfg.loop_start = adp.core_start;
                loop_cfg.loop_end = adp.core_end;
                loop_cfg.passes = adp.num_passes;
                loop_cfg.alpha = 1.0;
                loop_v4 = Some(adp);
            }
        }
        let mut exec = Self {
            weights,
            stream,
            scratch,
            loop_cfg,
            loop_v4,
            dflash2: None,
            spec_snap: None,
            ple_verify_host: Vec::new(),
        };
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
            self.spec_snap = Some(Qwen4SpecSnapBuf::alloc(&self.weights)?);
        }
        self.dflash2 = Some(rt);
        Ok(vram)
    }

    /// Attach a loaded Open-Channel `v4` pure-recurrence loop adapter and update `loop_cfg` to match.
    pub fn set_loop_v4_adapter(&mut self, adapter: Arc<Qwen4LoopAdapterV4>) -> Result<()> {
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
        self.loop_cfg.loop_start = adapter.core_start;
        self.loop_cfg.loop_end = adapter.core_end;
        self.loop_cfg.passes = adapter.num_passes;
        self.loop_cfg.alpha = 1.0;
        self.loop_v4 = Some(adapter);
        Ok(())
    }

    fn run_hc_pre(
        g: &barbatos_loader::Qwen4ModelGeometry,
        scratch: &mut Qwen4Scratch,
        stream: &CudaStream,
        hc: &Qwen4HcWeights,
        rows: i32,
        compute_inject: bool,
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
    fn forward_chunk(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<()> {
        let pos0 = slot.pos;
        let has_df2 = self.dflash2.is_some();
        self.forward_chunk_inner(
            slot,
            tokens,
            compute_last_logits,
            false,
            false,
            None,
            false,
            has_df2,
        )?;
        if has_df2 {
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
        slot: &mut Qwen4SlotStateGpu,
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
        if slot.pos + rows > slot.max_ctx {
            bail!(
                "Qwen4SlotStateGpu context overflow in prefill: pos={} + rows={} > max_ctx={}",
                slot.pos,
                rows,
                slot.max_ctx
            );
        }
        if self.loop_cfg.passes > 1 && self.loop_cfg.loop_start <= 1 {
            bail!("Invalid Qwen4 loop_start={} (must be > 1 so PLE layer 1 is outside loop)", self.loop_cfg.loop_start);
        }
        let pos_start = slot.pos as i32;
        let g = self.weights.geometry.clone();
        let st = self.stream.raw();
        let h_dim = g.n_embd as i32;
        let hc_c = g.hc_count as i32;
        let hc_dim = h_dim * hc_c;
        let rows_i = rows as i32;

        // 0. Offloaded PLE gather (skipped during CUDA Graph capture when host already staged `scratch.ple_emb`!)
        let mut ple_inline: Option<Vec<f32>> = None;
        let ple_handle = if ple_preloaded {
            None
        } else if let Some(ref ple_w) = self.weights.layers[1].ple {
            let row_ids = compute_ple_row_ids(tokens, &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w);
            if rows == 1 {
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
            self.scratch.tok_ids.copy_from_host_async(tok_bytes, &self.stream)?;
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

        // Build active visit schedule from runtime `loop_cfg`
        let (visits, _, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            self.loop_cfg.passes,
            &g.full_pattern,
        );

        let mut ple_handle = ple_handle;
        static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROFILE_ON.get_or_init(|| std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() == Ok("1"))
            && !ple_preloaded;
        let (mut t_v4, mut t_ple, mut t_hc, mut t_gdn_proj, mut t_gdn_rec, mut t_qsa_proj, mut t_qsa_attn, mut t_moe_r, mut t_moe_s, mut t_lm) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut prof_t0 = std::time::Instant::now();
        if prof {
            let _ = self.stream.sync();
            prof_t0 = std::time::Instant::now();
        }
        let prof_lap = |acc: &mut f64, t0: &mut std::time::Instant, stream: &CudaStream| {
            if prof {
                let _ = stream.sync();
                *acc += t0.elapsed().as_secs_f64() * 1000.0;
                *t0 = std::time::Instant::now();
            }
        };

        let df2_tap_info: Option<([usize; 5], Qwen4TapMode, bool)> = if capture_dflash_taps {
            self.dflash2
                .as_ref()
                .map(|df| (df.weights.target_layers, df.tap_mode, df.tap_first_pass))
        } else {
            None
        };
        let should_tap_visit = |layer: usize, pass: usize, tap_first: bool| -> bool {
            let in_loop = self.loop_cfg.passes > 1
                && layer >= self.loop_cfg.loop_start
                && layer < self.loop_cfg.loop_end;
            if !in_loop {
                true
            } else if tap_first {
                pass == 0
            } else {
                pass + 1 == self.loop_cfg.passes
            }
        };

        let mut next_hc_normed = false;
        for (vi, v) in visits.iter().enumerate() {
            let l = v.layer;

            // Open-Channel v4 pure-recurrence pre-layer hooks (HCWorkspaceEntry at core_start & HCCrossPassMixer)
            if self.loop_cfg.passes > 1 {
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
            prof_lap(&mut t_v4, &mut prof_t0, &self.stream);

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
                            std::slice::from_raw_parts(host_ple.as_ptr() as *const u8, host_ple.len() * 4)
                        };
                        self.scratch.ple_emb.copy_from_host_async(ple_bytes, &self.stream)?;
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
                    if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                        let ple_snaps_ptr = self
                            .spec_snap
                            .as_mut()
                            .unwrap()
                            .ple_conv_snaps
                            .as_mut_ptr() as *mut f32;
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
                prof_lap(&mut t_ple, &mut prof_t0, &self.stream);
            }

            // ---- Attention / GDN Branch ----
            let next_attn_tap_slot: Option<usize> = df2_tap_info.and_then(|(tids, mode, tfirst)| {
                if mode == Qwen4TapMode::NextAttnHc && should_tap_visit(l, v.pass, tfirst) {
                    tids.iter().position(|&tid| tid + 1 == l)
                } else {
                    None
                }
            });
            let attn_q8_ready = rows >= 1
                && rows <= QDF2_BLOCK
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
                next_hc_normed = false;
                Self::run_hc_pre(&g, &mut self.scratch, &self.stream, &self.weights.layers[l].hc_attn, rows_i, true)?;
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
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream);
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
                    prof_lap(&mut t_gdn_proj, &mut prof_t0, &self.stream);
                    if capture_spec_snaps && rows > 1 && self.spec_snap.is_some() {
                        let snap = self.spec_snap.as_mut().unwrap();
                        check(unsafe {
                            ffi::barbatos_qwen4_gdn_conv1d_silu_snap_f32(
                                self.scratch.qkv_buf.as_ptr() as *const f32,
                                gdn.ssm_conv1d.as_ptr() as *const f32,
                                slot.gdn_conv[lin_idx].as_mut_ptr() as *mut f32,
                                snap.gdn_conv_snaps[lin_idx].as_mut_ptr() as *mut f32,
                                self.scratch.qkv_silu.as_mut_ptr() as *mut f32,
                                rows_i,
                                conv_dim as i32,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_qwen4_gdn_recurrence_snap_f32(
                                self.scratch.qkv_silu.as_ptr() as *const f32,
                                self.scratch.gdn_alpha.as_ptr() as *const f32,
                                self.scratch.gdn_beta.as_ptr() as *const f32,
                                gdn.ssm_a.as_ptr() as *const f32,
                                gdn.ssm_dt_bias.as_ptr() as *const f32,
                                slot.gdn_ssm[lin_idx].as_mut_ptr() as *mut f32,
                                snap.gdn_ssm_snaps[lin_idx].as_mut_ptr() as *mut f32,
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
                    if rows == 1 && g.ssm_head_dim == 128 {
                        check(unsafe {
                            ffi::barbatos_qwen4_gdn_norm_gate_q8_1row_f32(
                                self.scratch.gdn_out.as_ptr() as *const f32,
                                self.scratch.z_gate.as_ptr() as *const f32,
                                gdn.ssm_norm.as_ptr() as *const f32,
                                self.scratch.q8_act.as_mut_ptr(),
                                g.ssm_val_heads as i32,
                                g.rms_eps,
                                st,
                            )
                        })?;
                        prof_lap(&mut t_gdn_rec, &mut prof_t0, &self.stream);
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
                        prof_lap(&mut t_gdn_rec, &mut prof_t0, &self.stream);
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
                    prof_lap(&mut t_gdn_proj, &mut prof_t0, &self.stream);
                }
                Qwen4MixerWeights::Qsa(qsa) => {
                    let f_idx = v.full_visit_idx.unwrap();
                    let q_proj_dim = (g.n_head * 2 * g.head_dim) as i32; // 8192
                    let kv_dim = (g.n_head_kv * g.head_dim) as i32;      // 512
                    let q_dim = (g.n_head * g.head_dim) as i32;          // 4096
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
                    prof_lap(&mut t_qsa_proj, &mut prof_t0, &self.stream);
                    if rows == 1 && g.head_dim == 256 && g.n_head == 16 && g.n_head_kv == 2 {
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
                        prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream);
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
                        } else {
                            check(unsafe {
                                ffi::barbatos_qwen4_qsa_q_prep_f32(
                                    self.scratch.qkv_buf.as_ptr() as *const f32,
                                    qsa.attn_q_norm.as_ptr() as *const f32,
                                    self.scratch.gdn_out.as_mut_ptr() as *mut f32, // Q [R, 4096]
                                    self.scratch.z_gate.as_mut_ptr() as *mut f32,  // gate [R, 4096]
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
                        }
                        prof_lap(&mut t_qsa_attn, &mut prof_t0, &self.stream);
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
                    prof_lap(&mut t_qsa_proj, &mut prof_t0, &self.stream);
                }
            }
            // ---- Fused post-attn HC inject-add + pre-FFN HC group RMSNorm/Q8_1 (rows = 1..=8)! ----
            let hc_ffn = &self.weights.layers[l].hc_ffn;
            let mut ffn_q8_ready = false;
            if rows >= 1
                && rows <= QDF2_BLOCK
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
                Self::run_hc_pre(&g, &mut self.scratch, &self.stream, &self.weights.layers[l].hc_ffn, rows_i, true)?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream);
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
            prof_lap(&mut t_moe_r, &mut prof_t0, &self.stream);
            // Shared expert: fused 2-launch 1-row SMEM path OR multi-row INT8 Tensor Core MMA SoA path!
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
            prof_lap(&mut t_moe_s, &mut prof_t0, &self.stream);
            let post_layer_tap: Option<(usize, Qwen4TapMode)> = df2_tap_info.and_then(|(tids, mode, tfirst)| {
                if mode != Qwen4TapMode::NextAttnHc && should_tap_visit(l, v.pass, tfirst) {
                    tids.iter().position(|&tid| tid == l).map(|ti| (ti, mode))
                } else {
                    None
                }
            });
            let has_post_exit = (self.loop_cfg.passes > 1 && l + 1 == self.loop_cfg.loop_end)
                || post_layer_tap.is_some();
            let next_norm_ptr: Option<*const f32> = if rows >= 1
                && rows <= QDF2_BLOCK
                && hc_c == 4
                && (hc_dim & 31) == 0
                && g.hc_lowrank == 256
                && !has_post_exit
            {
                if vi + 1 < visits.len() {
                    let nv = &visits[vi + 1];
                    let nl = nv.layer;
                    let has_v4_pre = self.loop_cfg.passes > 1
                        && self.loop_v4.as_ref().map_or(false, |v4| {
                            nl == v4.core_start
                                || (nv.pass >= 1 && v4.mixers.get(nl).and_then(|m| m.as_ref()).is_some())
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
                } else if (compute_last_logits || capture_spec_snaps)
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
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream);

            // Post-core loop exit hook: Open-Channel v4 state handoff / LoopCD-Hidden OR legacy Gen-4/Gen-5 blend
            if self.loop_cfg.passes > 1 && l + 1 == self.loop_cfg.loop_end {
                let n_bytes = rows * (hc_dim as usize) * 4;
                if let Some(ref v4) = self.loop_v4 {
                    if v.pass == 0 {
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.h_pass0.as_mut_ptr(),
                                self.scratch.h_cur.as_ptr(),
                                n_bytes,
                                st,
                            )
                        })?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                self.scratch.loop_s_prev.as_mut_ptr(),
                                self.scratch.h_cur.as_ptr(),
                                n_bytes,
                                st,
                            )
                        })?;
                    } else if v.pass + 1 < self.loop_cfg.passes {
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
                } else if v.pass + 1 == self.loop_cfg.passes && self.loop_cfg.alpha < 1.0 {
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
            prof_lap(&mut t_v4, &mut prof_t0, &self.stream);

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

        if !use_dpos {
            slot.pos += rows;
        }

        if capture_spec_snaps && self.spec_snap.is_some() {
            // Batched verification head: fused multi-row output_hc -> Q8_1, ONE batched lm_head GEMM, + argmax!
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
                Self::run_hc_pre(&g, &mut self.scratch, &self.stream, &self.weights.output_hc, rows_i, false)?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream);
            let snap = self.spec_snap.as_mut().unwrap();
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
                        snap.verify_logits.as_mut_ptr() as *mut f32,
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
                        snap.verify_logits.as_mut_ptr() as *mut f32,
                        rows_i,
                        g.n_vocab as i32,
                        h_dim,
                        st,
                    )
                })?;
            }
            check(unsafe {
                ffi::barbatos_argmax_rows_f32(
                    snap.verify_logits.as_ptr() as *const f32,
                    snap.verify_argmax.as_mut_ptr() as *mut i32,
                    rows_i,
                    g.n_vocab as i32,
                    st,
                )
            })?;
            prof_lap(&mut t_lm, &mut prof_t0, &self.stream);
        } else if compute_last_logits {
            // Collapse 4 HC streams via `output_hc` -> `scratch.branch_in[rows, 2048]` (or direct Q8_1 on rows==1!)
            let out_q8_ready = rows == 1
                && hc_c == 4
                && (h_dim & 31) == 0
                && g.hc_lowrank == 256
                && self.weights.output_q8_soa.is_some()
                && self.weights.output_hc.down_q8_soa.is_some()
                && self.weights.output_hc.up_q8_soa.is_some();
            if out_q8_ready {
                let hc = &self.weights.output_hc;
                let lr = g.hc_lowrank as i32;
                if !next_hc_normed {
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
                check(unsafe {
                    ffi::barbatos_qwen4_hc_up_q8_mix_q8_1row_f32(
                        hc.up_q8_soa.as_ref().unwrap().as_ptr(),
                        self.scratch.hc_z.as_ptr() as *const f32,
                        self.scratch.h_norm.as_ptr() as *const f32,
                        self.scratch.branch_in.as_mut_ptr() as *mut f32,
                        self.scratch.q8_act.as_mut_ptr(),
                        h_dim,
                        lr,
                        st,
                    )
                })?;
            } else {
                Self::run_hc_pre(&g, &mut self.scratch, &self.stream, &self.weights.output_hc, rows_i, false)?;
            }
            prof_lap(&mut t_hc, &mut prof_t0, &self.stream);
            // Compute logits for the final token row only (`rows - 1`)
            let last_h_ptr = unsafe {
                (self.scratch.branch_in.as_ptr() as *const f32).add((rows - 1) * g.n_embd)
            };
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
            prof_lap(&mut t_lm, &mut prof_t0, &self.stream);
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
            let tot = t_v4 + t_ple + t_hc + t_gdn_proj + t_gdn_rec + t_qsa_proj + t_qsa_attn + t_moe_r + t_moe_s + t_lm;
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
        if slot.pos + 1 > slot.max_ctx {
            bail!("Qwen4SlotStateGpu context overflow: pos={} >= max_ctx={}", slot.pos, slot.max_ctx);
        }
        // 1. Stage host-gathered PLE embedding (8 KiB) + token ID (4 B) + position (4 B) using zero-alloc stack buffers!
        if let Some(ref ple_w) = self.weights.layers[1].ple {
            let row_ids = compute_ple_row_ids(&[token_id], &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w);
            let mut ple_stack = [0.0f32; 16 * 128];
            let n_floats = row_ids.len() * 128;
            let ple_slice = &mut ple_stack[..n_floats];
            self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
            let ple_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
            };
            self.scratch.ple_emb.copy_from_host_async(ple_bytes, &self.stream)?;
        }
        let tok_i32 = token_id as i32;
        let pos_i32 = slot.pos as i32;
        self.scratch.tok_ids.copy_from_host_async(&tok_i32.to_le_bytes(), &self.stream)?;
        self.scratch.d_pos.copy_from_host_async(&pos_i32.to_le_bytes(), &self.stream)?;

        // 2. Capture once per full loop-config key per slot, then replay in 1 CUDA Graph launch!
        let has_v4 = self.loop_v4.is_some();
        let v4_cd_bits = self
            .loop_v4
            .as_ref()
            .map(|a| a.loop_cd_omega.to_bits())
            .unwrap_or(0);
        let gkey = (
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            self.loop_cfg.passes,
            self.loop_cfg.alpha.to_bits(),
            self.loop_cfg.adaptive_blend,
            has_v4,
            v4_cd_bits,
            k,
        );
        let need_capture = match slot.decode_graph {
            Some((ls, le, p, ab, ad, hv4, cd, gk, _)) => (ls, le, p, ab, ad, hv4, cd, gk) != gkey,
            None => true,
        };
        if need_capture {
            slot.decode_graph = None;
            CudaGraphExec::begin_capture(&self.stream)?;
            let cap_res = self.forward_chunk_inner(slot, &[token_id], true, true, true, Some(k), false, false);
            let graph = CudaGraphExec::end_capture(&self.stream)?;
            cap_res?;
            graph.launch(&self.stream)?;
            slot.decode_graph = Some((gkey.0, gkey.1, gkey.2, gkey.3, gkey.4, gkey.5, gkey.6, gkey.7, graph));
            slot.graph_captures += 1;
        } else if let Some((_, _, _, _, _, _, _, _, ref graph)) = slot.decode_graph {
            graph.launch(&self.stream)?;
            slot.graph_replays += 1;
        }
        slot.pos += 1;

        // 3. Read back compact GPU Top-K summary (<520 bytes)
        let mut ids_i32 = vec![0i32; k];
        let mut probs = vec![0.0f32; k];
        let mut ent = [0.0f32; 1];
        let mut mar = [0.0f32; 1];
        let mut drift4 = [0.0f32; 4];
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
            let has_drift = self.loop_v4.is_none()
                && self.loop_cfg.passes > 1
                && self.loop_cfg.adaptive_blend
                && self.loop_cfg.alpha < 1.0;
            if has_drift {
                self.scratch.loop_drift.copy_to_host_async(
                    std::slice::from_raw_parts_mut(drift4.as_mut_ptr() as *mut u8, 16),
                    &self.stream,
                )?;
            }
        }
        self.stream.sync()?;
        let mean_drift = if self.loop_v4.is_none()
            && self.loop_cfg.passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0
        {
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
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(QWEN4_MAX_EXEC_ROWS);
            let is_last = off + take == tokens.len();
            self.forward_chunk(slot, &tokens[off..off + take], is_last)?;
            off += take;
        }
        let n_vocab = self.weights.geometry.n_vocab;
        let mut host = vec![0.0f32; n_vocab];
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, n_vocab * 4)
        };
        self.scratch.logits.copy_to_host_async(bytes, &self.stream)?;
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
        let k = k.clamp(1, 64);
        if tokens.len() == 1
            && !capture_hidden
            && self.dflash2.is_none()
            && std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_err()
        {
            return self.forward_one_token_topk_graph(slot, tokens[0], k);
        }
        let chunk_cap = std::env::var("BARBATOS_QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= 1 && v <= QWEN4_MAX_EXEC_ROWS)
            .unwrap_or(QWEN4_MAX_EXEC_ROWS);
        let mut off = 0usize;
        let mut last_rows = 1usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(chunk_cap);
            let is_last = off + take == tokens.len();
            self.forward_chunk(slot, &tokens[off..off + take], is_last)?;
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
                let src = (self.scratch.branch_in.as_ptr() as *const f32).add((last_rows - 1) * h_dim)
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
        let mean_drift = if self.loop_v4.is_none()
            && self.loop_cfg.passes > 1
            && self.loop_cfg.adaptive_blend
            && self.loop_cfg.alpha < 1.0
        {
            let mut drift4 = [0.0f32; 4];
            let off = (last_rows - 1) * 4;
            unsafe {
                let src = (self.scratch.loop_drift.as_ptr() as *const f32).add(off) as *const std::ffi::c_void;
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

    /// Roll back `slot` recurrent states (GDN SSM, GDN conv1d, PLE conv1d, `ple_prev_tokens`, `pos`,
    /// and DFlash2 KV ring `hi`) to the exact post-step state after `keep_block` (`1 <= keep_block.len() < rows`)
    /// from the immediately preceding speculative verification pass!
    pub fn rollback_to_verify_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        pos0: usize,
        prev_ple_ctx: [u32; 2],
        keep_block: &[u32],
    ) -> Result<()> {
        let keep_len = keep_block.len();
        if keep_len == 0 || keep_len > QDF2_MAX_DRAFTS {
            bail!("invalid rollback keep_len={keep_len} (must be in 1..={QDF2_MAX_DRAFTS})");
        }
        let Some(ref snap) = self.spec_snap else {
            bail!("rollback_to_verify_step called without allocated spec_snap");
        };
        let snap_idx = keep_len - 1;
        let g = &self.weights.geometry;
        let st = self.stream.raw();
        let (visits, _, _) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            self.loop_cfg.loop_start,
            self.loop_cfg.loop_end,
            self.loop_cfg.passes,
            &g.full_pattern,
        );
        let ssm_step_bytes = g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * 4;
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim;
        let conv_step_bytes = conv_dim * (g.ssm_conv_kernel - 1) * 4;
        let ple_step_bytes = g.hc_count * g.n_embd * 9 * 4;

        for v in &visits {
            if let Some(lin_idx) = v.linear_visit_idx {
                let ssm_src = unsafe {
                    (snap.gdn_ssm_snaps[lin_idx].as_ptr() as *const u8).add(snap_idx * ssm_step_bytes)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        slot.gdn_ssm[lin_idx].as_mut_ptr(),
                        ssm_src,
                        ssm_step_bytes,
                        st,
                    )
                })?;
                let conv_src = unsafe {
                    (snap.gdn_conv_snaps[lin_idx].as_ptr() as *const u8).add(snap_idx * conv_step_bytes)
                        as *const std::ffi::c_void
                };
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        slot.gdn_conv[lin_idx].as_mut_ptr(),
                        conv_src,
                        conv_step_bytes,
                        st,
                    )
                })?;
            }
        }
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
        Ok(())
    }

    /// Execute ONE exact greedy DFlash2 Block-8 speculative step (draft up to `max_drafts <= 7`
    /// tokens in ~0.5 ms, verify `[anchor, drafts...]` in ONE batched forward pass with per-step
    /// GDN/PLE snapshots, roll back to exact `n_committed`, and commit verified taps!).
    /// Produces 100% bit-identical greedy tokens to non-speculative decoding.
    pub fn speculative_step(
        &mut self,
        slot: &mut Qwen4SlotStateGpu,
        anchor_token: u32,
        max_drafts: usize,
    ) -> Result<Qwen4SpecStepResult> {
        let pos0 = slot.pos;
        let prev_ple_ctx = slot.ple_prev_tokens;
        let can_spec = self.dflash2.is_some()
            && self.spec_snap.is_some()
            && max_drafts > 0
            && pos0 + 2 <= slot.max_ctx
            && slot
                .dflash2
                .as_ref()
                .map(|s| s.can_draft(pos0))
                .unwrap_or(false);

        if !can_spec {
            let summary = self.forward_tokens_topk(slot, &[anchor_token], 1, false)?;
            let next_tok = summary.token_ids.first().copied().unwrap_or(slot.eos_token_id);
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
            .min(slot.max_ctx.saturating_sub(pos0 + 1));

        // 1. Draft `n_drafts` speculative tokens via CUDA-Graphed 5-layer Qwen4 DFlash2 (~0.5 ms!)
        let (draft_ids, _confs) = {
            let df2 = self.dflash2.as_mut().unwrap();
            let df2_slot = slot.dflash2.as_mut().unwrap();
            df2.draft_block(df2_slot, anchor_token, pos0, n_drafts, &self.weights, &self.stream)?
        };

        let mut block = Vec::with_capacity(1 + n_drafts);
        block.push(anchor_token);
        block.extend_from_slice(&draft_ids);
        let rows = block.len();

        // 2. Batched target verification pass with per-step GDN/PLE snapshots + 5-layer tap capture!
        //    Capture the ENTIRE 72-visit verify pass into a Blackwell CUDA Graph per `(loop_cfg, rows)`!
        let use_verify_graph = std::env::var("BARBATOS_QWEN4_DISABLE_GRAPH").is_err()
            && std::env::var("BARBATOS_QWEN4_PROFILE").as_deref() != Ok("1");
        if use_verify_graph {
            // Stage host-gathered PLE embeddings (<= 64 KiB) + token IDs (<= 32 B) + d_pos (4 B) async H2D
            if let Some(ref ple_w) = self.weights.layers[1].ple {
                let row_ids = compute_ple_row_ids(&block, &mut slot.ple_prev_tokens, slot.eos_token_id, ple_w);
                let n_floats = row_ids.len() * 128;
                if self.ple_verify_host.len() < n_floats {
                    self.ple_verify_host.resize(n_floats, 0.0f32);
                }
                let ple_slice = &mut self.ple_verify_host[..n_floats];
                self.weights.pack.read_ple_rows_q4_0(&row_ids, ple_slice)?;
                let ple_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(ple_slice.as_ptr() as *const u8, n_floats * 4)
                };
                self.scratch.ple_emb.copy_from_host_async(ple_bytes, &self.stream)?;
            }
            let mut tok_i32 = [0i32; QDF2_BLOCK];
            for (i, &t) in block.iter().enumerate() {
                tok_i32[i] = t as i32;
            }
            let tok_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(tok_i32.as_ptr() as *const u8, rows * 4)
            };
            let pos_i32 = pos0 as i32;
            self.scratch.tok_ids.copy_from_host_async(tok_bytes, &self.stream)?;
            self.scratch.d_pos.copy_from_host_async(&pos_i32.to_le_bytes(), &self.stream)?;

            let has_v4 = self.loop_v4.is_some();
            let v4_cd_bits = self
                .loop_v4
                .as_ref()
                .map(|a| a.loop_cd_omega.to_bits())
                .unwrap_or(0);
            let gkey = (
                self.loop_cfg.loop_start,
                self.loop_cfg.loop_end,
                self.loop_cfg.passes,
                self.loop_cfg.alpha.to_bits(),
                self.loop_cfg.adaptive_blend,
                has_v4,
                v4_cd_bits,
                rows,
            );
            if let Some(graph) = slot.verify_graphs.get(&gkey) {
                graph.launch(&self.stream)?;
                slot.graph_replays += 1;
            } else {
                CudaGraphExec::begin_capture(&self.stream)?;
                let cap_res = self.forward_chunk_inner(slot, &block, false, true, true, None, true, true);
                let graph = CudaGraphExec::end_capture(&self.stream)?;
                cap_res?;
                graph.launch(&self.stream)?;
                slot.verify_graphs.insert(gkey, graph);
                slot.graph_captures += 1;
            }
            slot.pos += rows;
        } else {
            self.forward_chunk_inner(slot, &block, false, false, false, None, true, true)?;
        }

        // 3. Read back `rows` argmax token IDs (<= 32 bytes!)
        let mut target_i32 = [0i32; QDF2_BLOCK];
        unsafe {
            self.spec_snap.as_ref().unwrap().verify_argmax.copy_to_host_async(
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

        // 5. Instant O(1) D2D rollback of GDN/PLE recurrent state + QSA pos if any draft rejected
        if n_committed < rows {
            self.rollback_to_verify_step(slot, pos0, prev_ple_ctx, &block[..n_committed])?;
        }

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
}
