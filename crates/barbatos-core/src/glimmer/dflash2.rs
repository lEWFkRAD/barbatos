//! Muse Glimmer 1.5 30B NVFP4 paired DFlash-2 drafter runtime.
//!
//! Loads Meta's 81-tensor `muse_glimmer_dflash2` sidecar pack
//! (`/data/packs/Muse-Glimmer-1.5-30B-DFlash2-NVFP4.basalt`) into VRAM, binds
//! the shared target token embedding / LM head from [`GlimmerWeights`], and
//! exposes a clean API for `GlimmerExecutor`:
//!
//! * [`GlimmerDflash2Weights::from_pack`] — exact 81-tensor loader (NVFP4
//!   matrices + BF16 codebooks/projections + BF16→F32 norms/base kernels).
//! * [`GlimmerDflash2Runtime::load`] — allocates per-slot SWA-2048 KV rings,
//!   forward workspace/input buffers and builds the C `GdfDescriptor`.
//! * [`GlimmerDflash2Runtime::commit_taps`] — projects target hidden taps
//!   through `fc` + `hidden_norm`, per-layer `k/v` projections, k-norm + RoPE,
//!   and commits them into the per-slot context ring.
//! * [`GlimmerDflash2Runtime::propose_batch`] — runs the 5-layer block-16
//!   non-causal diffusion forward for B=1..=32 with NVFP4 Tensor Core GEMMs and
//!   the rank-256 top-16 bilinear selector, captured as a CUDA Graph per
//!   `(B, draft_k)` bucket.
//! * [`GlimmerDflash2Runtime::rollback_slot`] / `reset_slot` — logical ring
//!   repositioning (ring cells are overwritten on the next commit).
//! * [`verify_drafts_greedy`] — exact greedy verification helper.
//!
//! The exact math matches Meta's `DFlash2DraftModel` reference: 2-tap group-16
//! dynamic causal convolutions on attention/MLP pre+post sides, bidirectional
//! block attention over 16 block tokens plus SWA-2048 context, and the
//! `unary + (succ[cand] · (pred[prev] * hidden_projection))` bilinear reranker.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{ffi, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf, StreamCaptureGuard};
use barbatos_loader::{BasaltContainer, ModelPack};
use serde_json::Value;

use super::scratch::check_rc;
use super::weights::{
    glimmer_meta_json, glimmer_nvfp4_scales_from_meta, parse_bool_env_var, GlimmerLtWeight,
    GlimmerWeights,
};

// ---------------------------------------------------------------------------
// Constants (must match cuda/include/barbatos_glimmer_dflash2.h)
// ---------------------------------------------------------------------------

pub const DF2_HIDDEN: usize = 6656;
pub const DF2_INTERMEDIATE: usize = 19968;
pub const DF2_Q_DIM: usize = 4096;
pub const DF2_KV_DIM: usize = 1024;
pub const DF2_VOCAB: usize = 202048;
pub const DF2_GROUPS: usize = 416; // DF2_HIDDEN / 16
pub const DF2_CONV_PROJ_DIM: usize = 4 * DF2_GROUPS; // 1664
pub const DF2_N_LAYERS: usize = 5;
pub const DF2_BLOCK_SIZE: usize = 16;
pub const DF2_MASK_TOKEN_ID: i32 = 201818;
pub const DF2_SELECTOR_RANK: usize = 256;
pub const DF2_SELECTOR_TOP_K: usize = 16;
pub const DF2_SLIDING_WINDOW: usize = 2048;
pub const DF2_RING_CAP: usize = 4096;

/// True when a DFlash-2 context ring of capacity `ring_cap` that has committed
/// positions `0..src_committed` still holds every entry the sliding window at
/// position `matched_len` needs.
///
/// The ring is a modulo buffer (`cell = pos & (ring_cap - 1)`). Writing up to
/// `src_committed - 1` leaves positions `p >= src_committed - ring_cap` intact.
/// Block attention anchored at `matched_len` reads context positions
/// `[matched_len - (window - 1), matched_len)`; using the conservative window
/// start `matched_len - window`, reuse is safe iff
/// `src_committed - ring_cap <= matched_len - window` (saturating).
pub fn df2_ring_intact(
    src_committed: usize,
    matched_len: usize,
    ring_cap: usize,
    window: usize,
) -> bool {
    if ring_cap == 0 || matched_len > src_committed {
        return false;
    }
    src_committed.saturating_sub(ring_cap) <= matched_len.saturating_sub(window)
}
pub const DF2_N_HEADS: usize = 32;
pub const DF2_N_KV_HEADS: usize = 8;
pub const DF2_HEAD_DIM: usize = 128;
pub const DF2_TARGET_LAYER_IDS: [usize; DF2_N_LAYERS] = [1, 13, 25, 37, 49];
pub const DF2_MAX_BATCH: usize = 32;
pub const DF2_RING_SLOTS_LIMIT: usize = 640;

/// Number of drafter SWA-2048 context rings to allocate for a server with
/// `max_slots` sessions and speculative batch cap `dflash2_max_b`.
///
/// Slots `>= ring_slots` run ordinary non-speculative target decode, so the
/// drafter only needs rings for the largest batch it can actually speculate.
pub fn ring_slots_for(max_slots: usize, dflash2_max_b: usize) -> usize {
    max_slots.min(dflash2_max_b).max(1)
}
pub const DF2_MAX_DRAFT_K: usize = 15;
pub const DF2_MAX_COMMIT_ROWS: usize = 16;
pub const DF2_MAX_COMMIT_ROWS_BATCHED: usize = 512;
pub const DF2_TENSOR_COUNT: usize = 81;
pub const DF2_NVFP4_SCALE_COUNT: usize = 36;
pub const DF2_RMS_NORM_EPS: f32 = 1e-5;
pub const DF2_ROPE_THETA: f32 = 500000.0;
pub const DF2_PACK_PATH: &str =
    "/data/packs/Muse-Glimmer-1.5-30B-DFlash2-NVFP4.basalt";
pub const DF2_FAST_ENV: &str = "BARBATOS_GLIMMER_DF2_FAST";
/// `1` (default) routes every DFlash-2 GEMM (rows >= 4) through the native
/// Blackwell cublasLt NVFP4 W4A4 engine (`barbatos_glimmer_lt_*`); `0` forces
/// the legacy `qwen4_nvfp4_dense` path for exact A/B comparison.
pub const DF2_CUBLASLT_ENV: &str = "BARBATOS_GLIMMER_DF2_CUBLASLT";
/// Minimum rows for the DFlash-2 cublasLt path (block-16 forward always has
/// rows = 16*B >= 16; commit with n_tokens <= 3 stays on qwen4_nvfp4_dense).
pub const DF2_CUBLASLT_MIN_ROWS: usize = 4;

/// True when the DFlash-2 cublasLt NVFP4 path is enabled (default ON).
pub fn df2_cublaslt_by_env() -> bool {
    parse_bool_env_var(
        std::env::var(DF2_CUBLASLT_ENV).ok().as_deref(),
        true,
    )
}

// ---------------------------------------------------------------------------
// Existing batching policy / verification helpers (kept ABI-stable)
// ---------------------------------------------------------------------------

pub const TAPS: [usize; 5] = [1, 13, 25, 37, 49];

pub fn adaptive_draft_k(b: usize, rate: f64) -> usize {
    if !(1..=32).contains(&b) || !(0.25..=1.).contains(&rate) {
        return 0;
    }
    let cap = match b {
        1..=4 => 15,
        5..=8 => 6,
        9..=16 => 4,
        _ => 3,
    };
    if rate >= 0.8 {
        cap
    } else if rate >= 0.55 {
        cap - 1
    } else if b <= 4 {
        // B=1..=4 verify rows (B*(K+1) <= 64) all pad into the exact same M=64
        // Blackwell SM120 cuBLASLt tile (`lt_padded_rows`), and DFlash-2 always
        // runs a 16*B block forward regardless of K. Keep K in 12..=15 so low
        // batch sizes do not leave free verify lanes empty; BARBATOS_GLIMMER_DFLASH2_K
        // still caps the effective K.
        cap.saturating_sub(3)
    } else {
        cap / 2
    }
}

pub fn plan(b: usize, rate: f64, max_verify_rows: usize) -> Option<usize> {
    if !(1..=32).contains(&b) || max_verify_rows < b {
        return None;
    }
    Some(adaptive_draft_k(b, rate).min(max_verify_rows / b - 1))
}

#[derive(Debug, PartialEq)]
pub struct Verdict {
    pub accepted: usize,
    pub pending: u32,
}

impl Verdict {
    /// Logical rollback from end of verified rows. Target ring overwrites must be staged by caller.
    pub fn rollback(&self, end: usize, k: usize) -> Option<usize> {
        if k > 15 || self.accepted > k || end <= k {
            return None;
        }
        Some(end - (k - self.accepted))
    }
}

pub fn greedy(d: &[u32], target: &[u32]) -> Option<Verdict> {
    if d.len() > 15 || target.len() != d.len() + 1 || d.iter().chain(target).any(|&i| i >= 202048) {
        return None;
    }
    let accepted = d.iter().zip(target).take_while(|(a, b)| a == b).count();
    Some(Verdict {
        accepted,
        pending: target[accepted],
    })
}

fn mass(p: &[f64]) -> Option<f64> {
    let s = p.iter().sum::<f64>();
    (s.is_finite() && s > 0. && p.iter().all(|&x| x >= 0.)).then_some(s)
}

fn draw(p: &[f64], u: f64) -> Option<u32> {
    let threshold = u * mass(p)?;
    let mut sum = 0.;
    let mut last = None;
    for (i, &x) in p.iter().enumerate() {
        if x > 0. {
            last = Some(i as u32);
            sum += x;
            if sum > threshold {
                break;
            }
        }
    }
    last
}

/// Supply actual proposal masses (one-hot for deterministic CUDA IDs), target
/// masses after all sampler transforms, K independent uniforms and a fresh bonus/residual uniform.
pub fn sampled(d: &[u32], q: &[&[f64]], p: &[&[f64]], u: &[f64]) -> Option<Verdict> {
    let k = d.len();
    if k > 15
        || q.len() != k
        || p.len() != k + 1
        || u.len() != k + 1
        || u.iter().any(|v| !(0.0..1.0).contains(v))
    {
        return None;
    }
    let n = p[0].len();
    if n > 202048 || p.iter().chain(q).any(|row| row.len() != n) {
        return None;
    }
    for (i, &id) in d.iter().enumerate() {
        let x = id as usize;
        let a = mass(p[i])?;
        let b = mass(q[i])?;
        let proposal = *q[i].get(x)? / b;
        if proposal <= 0. {
            return None;
        }
        if u[i] * proposal >= p[i][x] / a {
            let residual: Vec<_> = p[i]
                .iter()
                .zip(q[i])
                .map(|(&v, &w)| (v / a - w / b).max(0.))
                .collect();
            return Some(Verdict {
                accepted: i,
                pending: draw(&residual, u[k])?,
            });
        }
    }
    Some(Verdict {
        accepted: k,
        pending: draw(p[k], u[k])?,
    })
}

/// Exact greedy speculative verification.
///
/// `draft_tokens` are the `k <= 15` proposed tokens; `verify_argmax` holds the
/// target's greedy argmax for the `k + 1` verification positions (the target's
/// prediction after the anchor, after each draft token, and the bonus token).
/// Returns `(accepted_tokens_plus_bonus, n_drafts_accepted)`: the accepted
/// draft prefix followed by the first target token that either corrects a
/// mismatch or is the bonus token when every draft is accepted.
pub fn verify_drafts_greedy(draft_tokens: &[i32], verify_argmax: &[i32]) -> (Vec<i32>, usize) {
    let k = draft_tokens.len();
    if k > DF2_MAX_DRAFT_K || verify_argmax.len() != k + 1 {
        return (Vec::new(), 0);
    }
    if draft_tokens
        .iter()
        .chain(verify_argmax.iter())
        .any(|&t| t < 0 || t >= DF2_VOCAB as i32)
    {
        return (Vec::new(), 0);
    }
    let mut accepted = 0usize;
    while accepted < k && draft_tokens[accepted] == verify_argmax[accepted] {
        accepted += 1;
    }
    let mut out = Vec::with_capacity(accepted + 1);
    out.extend_from_slice(&draft_tokens[..accepted]);
    out.push(verify_argmax[accepted]);
    (out, accepted)
}

// ---------------------------------------------------------------------------
// Pack metadata schema (81 tensors) + geometry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dflash2Dtype {
    Nvfp4,
    Bf16,
}

impl Dflash2Dtype {
    pub fn type_name(self) -> &'static str {
        match self {
            Dflash2Dtype::Nvfp4 => "NVFP4",
            Dflash2Dtype::Bf16 => "BF16",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2TensorExpectation {
    pub name: String,
    pub dtype: Dflash2Dtype,
    pub shape: Vec<usize>,
    pub bytes: usize,
    /// NVFP4 tensors carry a global scale keyed by the same tensor name.
    pub has_scale: bool,
}

#[inline]
pub fn df2_nvfp4_bytes(rows: usize, cols: usize) -> Result<usize> {
    if rows == 0 || cols == 0 || cols % 64 != 0 {
        bail!("dflash2 NVFP4 shape [{rows}, {cols}] must have cols % 64 == 0");
    }
    rows.checked_mul(cols / 64)
        .and_then(|v| v.checked_mul(36))
        .ok_or_else(|| anyhow!("dflash2 NVFP4 byte size overflow ({rows} x {cols})"))
}

fn bf16_bytes(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow!("dflash2 BF16 byte size overflow {shape:?}"))
}

fn push_bf16(
    out: &mut Vec<Dflash2TensorExpectation>,
    name: impl Into<String>,
    shape: &[usize],
) -> Result<()> {
    out.push(Dflash2TensorExpectation {
        name: name.into(),
        dtype: Dflash2Dtype::Bf16,
        shape: shape.to_vec(),
        bytes: bf16_bytes(shape)?,
        has_scale: false,
    });
    Ok(())
}

fn push_nvfp4(
    out: &mut Vec<Dflash2TensorExpectation>,
    name: impl Into<String>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    out.push(Dflash2TensorExpectation {
        name: name.into(),
        dtype: Dflash2Dtype::Nvfp4,
        shape: vec![rows, cols],
        bytes: df2_nvfp4_bytes(rows, cols)?,
        has_scale: true,
    });
    Ok(())
}

/// The exact 81-tensor table of Meta's `muse_glimmer_dflash2` NVFP4 sidecar.
pub fn expected_tensor_table() -> Result<Vec<Dflash2TensorExpectation>> {
    let h = DF2_HIDDEN;
    let i = DF2_INTERMEDIATE;
    let q = DF2_Q_DIM;
    let d = DF2_KV_DIM;
    let v = DF2_VOCAB;
    let proj = DF2_CONV_PROJ_DIM;
    let r = DF2_SELECTOR_RANK;
    let mut out = Vec::with_capacity(DF2_TENSOR_COUNT);

    // Global / selector tensors.
    push_bf16(
        &mut out,
        "candidate_selector.hidden_projection.weight",
        &[r, h],
    )?;
    push_bf16(&mut out, "candidate_selector.predecessor_codebook", &[v, r])?;
    push_bf16(&mut out, "candidate_selector.successor_codebook", &[v, r])?;
    push_nvfp4(&mut out, "fc.weight", h, DF2_N_LAYERS * h)?;
    push_bf16(&mut out, "hidden_norm.weight", &[h])?;
    push_bf16(&mut out, "norm.weight", &[h])?;

    // Per-layer tensors.
    for l in 0..DF2_N_LAYERS {
        let p = format!("layers.{l}.");
        push_bf16(
            &mut out,
            format!("{p}attention_conv.base_kernel"),
            &[2, 2, h],
        )?;
        push_bf16(
            &mut out,
            format!("{p}attention_conv.kernel_projection.weight"),
            &[proj, h],
        )?;
        push_bf16(
            &mut out,
            format!("{p}input_layernorm.weight"),
            &[h],
        )?;
        push_nvfp4(&mut out, format!("{p}mlp.down_proj.weight"), h, i)?;
        push_nvfp4(&mut out, format!("{p}mlp.gate_proj.weight"), i, h)?;
        push_nvfp4(&mut out, format!("{p}mlp.up_proj.weight"), i, h)?;
        push_bf16(&mut out, format!("{p}mlp_conv.base_kernel"), &[2, 2, h])?;
        push_bf16(
            &mut out,
            format!("{p}mlp_conv.kernel_projection.weight"),
            &[proj, h],
        )?;
        push_bf16(
            &mut out,
            format!("{p}post_attention_layernorm.weight"),
            &[h],
        )?;
        push_bf16(&mut out, format!("{p}self_attn.k_norm.weight"), &[DF2_HEAD_DIM])?;
        push_nvfp4(&mut out, format!("{p}self_attn.k_proj.weight"), d, h)?;
        push_nvfp4(&mut out, format!("{p}self_attn.o_proj.weight"), h, q)?;
        push_bf16(&mut out, format!("{p}self_attn.q_norm.weight"), &[DF2_HEAD_DIM])?;
        push_nvfp4(&mut out, format!("{p}self_attn.q_proj.weight"), q, h)?;
        push_nvfp4(&mut out, format!("{p}self_attn.v_proj.weight"), d, h)?;
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    if out.len() != DF2_TENSOR_COUNT {
        bail!("internal: expected tensor table has {} rows", out.len());
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerDflash2Geometry {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl GlimmerDflash2Geometry {
    pub fn from_meta(meta: &Value) -> Result<Self> {
        let g = meta
            .get("geometry")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("glimmer dflash2 meta missing 'geometry' object"))?;
        let req_usize = |k: &str| -> Result<usize> {
            g.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("glimmer dflash2 geometry missing integer '{k}'"))
        };
        let req_f32 = |k: &str| -> Result<f32> {
            g.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| anyhow!("glimmer dflash2 geometry missing number '{k}'"))
        };
        let target_layer_ids: Vec<usize> = g
            .get("target_layer_ids")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("glimmer dflash2 geometry missing 'target_layer_ids'"))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|u| u as usize)
                    .ok_or_else(|| anyhow!("non-integer target_layer_ids entry"))
            })
            .collect::<Result<_>>()?;
        let geom = Self {
            n_layers: req_usize("n_layers")?,
            n_embd: req_usize("n_embd")?,
            n_ff: req_usize("n_ff")?,
            n_vocab: req_usize("n_vocab")?,
            n_head: req_usize("n_head")?,
            n_head_kv: req_usize("n_head_kv")?,
            head_dim: req_usize("head_dim")?,
            sliding_window: req_usize("sliding_window")?,
            rms_norm_eps: req_f32("rms_norm_eps")?,
            rope_theta: req_f32("rope_theta")?,
            block_size: req_usize("block_size")?,
            mask_token_id: g
                .get("mask_token_id")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
                .ok_or_else(|| anyhow!("glimmer dflash2 geometry missing 'mask_token_id'"))?,
            target_layer_ids,
            conv_kernel_size: req_usize("conv_kernel_size")?,
            conv_group_size: req_usize("conv_group_size")?,
            selector_rank: req_usize("selector_rank")?,
            selector_top_k: req_usize("selector_top_k")?,
        };
        geom.validate()?;
        Ok(geom)
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_layers != DF2_N_LAYERS
            || self.n_embd != DF2_HIDDEN
            || self.n_ff != DF2_INTERMEDIATE
            || self.n_vocab != DF2_VOCAB
            || self.n_head != DF2_N_HEADS
            || self.n_head_kv != DF2_N_KV_HEADS
            || self.head_dim != DF2_HEAD_DIM
            || self.sliding_window != DF2_SLIDING_WINDOW
            || self.block_size != DF2_BLOCK_SIZE
            || self.mask_token_id != DF2_MASK_TOKEN_ID
            || self.target_layer_ids != DF2_TARGET_LAYER_IDS
            || self.conv_kernel_size != 2
            || self.conv_group_size != 16
            || self.selector_rank != DF2_SELECTOR_RANK
            || self.selector_top_k != DF2_SELECTOR_TOP_K
        {
            bail!("glimmer dflash2 geometry does not match Muse Glimmer 1.5 DFlash-2");
        }
        if !self.rms_norm_eps.is_finite() || (self.rms_norm_eps - DF2_RMS_NORM_EPS).abs() > 1e-9 {
            bail!("glimmer dflash2 rms_norm_eps {} != {DF2_RMS_NORM_EPS}", self.rms_norm_eps);
        }
        if !self.rope_theta.is_finite() || (self.rope_theta - DF2_ROPE_THETA).abs() > 1e-3 {
            bail!("glimmer dflash2 rope_theta {} != {DF2_ROPE_THETA}", self.rope_theta);
        }
        Ok(())
    }
}

/// Validate `meta` against the exact 81-tensor `muse_glimmer_dflash2` contract.
pub fn parse_and_validate_dflash2_meta(meta: &Value) -> Result<GlimmerDflash2Geometry> {
    let arch = meta.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    if arch != "muse_glimmer_dflash2" {
        bail!("dflash2 pack arch '{arch}' != 'muse_glimmer_dflash2'");
    }
    if let Some(role) = meta.get("role").and_then(|v| v.as_str()) {
        if role != "dflash2_assistant" {
            bail!("dflash2 pack role '{role}' != 'dflash2_assistant'");
        }
    }
    let geom = GlimmerDflash2Geometry::from_meta(meta)?;

    let tensors = meta
        .get("tensors")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("dflash2 meta missing 'tensors' object"))?;
    let expected = expected_tensor_table()?;
    if tensors.len() != expected.len() {
        bail!(
            "dflash2 meta has {} tensors, expected {}",
            tensors.len(),
            expected.len()
        );
    }
    for exp in &expected {
        let actual = tensors
            .get(&exp.name)
            .ok_or_else(|| anyhow!("dflash2 meta missing tensor '{}'", exp.name))?;
        let dtype = actual
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("dflash2 tensor '{}' missing type", exp.name))?;
        if dtype != exp.dtype.type_name() {
            bail!(
                "dflash2 tensor '{}' type '{dtype}' != '{}'",
                exp.name,
                exp.dtype.type_name()
            );
        }
        let shape: Vec<usize> = actual
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("dflash2 tensor '{}' missing shape", exp.name))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|u| u as usize)
                    .ok_or_else(|| anyhow!("dflash2 tensor '{}' non-integer shape", exp.name))
            })
            .collect::<Result<_>>()?;
        if shape != exp.shape {
            bail!(
                "dflash2 tensor '{}' shape {:?} != expected {:?}",
                exp.name,
                shape,
                exp.shape
            );
        }
        let bytes = actual
            .get("bytes")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("dflash2 tensor '{}' missing bytes", exp.name))? as usize;
        if bytes != exp.bytes {
            bail!(
                "dflash2 tensor '{}' bytes {bytes} != expected {}",
                exp.name,
                exp.bytes
            );
        }
        let section = actual.get("section").and_then(|v| v.as_str()).unwrap_or("");
        if section != "weights" {
            bail!("dflash2 tensor '{}' section '{section}' != 'weights'", exp.name);
        }
    }

    let scales = meta
        .get("nvfp4_scales")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("dflash2 meta missing 'nvfp4_scales' object"))?;
    let expected_scales: Vec<&Dflash2TensorExpectation> =
        expected.iter().filter(|e| e.has_scale).collect();
    if expected_scales.len() != DF2_NVFP4_SCALE_COUNT || scales.len() != DF2_NVFP4_SCALE_COUNT {
        bail!(
            "dflash2 nvfp4_scales has {} entries, expected {DF2_NVFP4_SCALE_COUNT}",
            scales.len()
        );
    }
    for exp in expected_scales {
        let v = scales
            .get(&exp.name)
            .ok_or_else(|| anyhow!("dflash2 nvfp4_scales missing '{}'", exp.name))?
            .as_f64()
            .ok_or_else(|| anyhow!("dflash2 nvfp4_scales['{}'] is not a number", exp.name))?;
        if !v.is_finite() || v <= 0.0 || !(v as f32).is_finite() || (v as f32) <= 0.0 {
            bail!("dflash2 nvfp4_scales['{}'] = {v} is not a positive f32", exp.name);
        }
    }
    Ok(geom)
}

// ---------------------------------------------------------------------------
// Weight loading (81 tensors, GPU DeviceBufs)
// ---------------------------------------------------------------------------

fn read_tensor_bytes(pack: &BasaltContainer, name: &str, expect: usize) -> Result<Vec<u8>> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("glimmer dflash2 pack is missing tensor '{name}'"))?;
    let bytes = usize::try_from(spec.bytes)
        .map_err(|_| anyhow!("glimmer dflash2 tensor '{name}' size overflows usize"))?;
    if bytes != expect {
        bail!(
            "glimmer dflash2 tensor '{name}' is {bytes} B, expected {expect} B (type={}, shape={:?})",
            spec.dtype_name,
            spec.shape
        );
    }
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)
        .with_context(|| format!("reading glimmer dflash2 tensor '{name}'"))?;
    Ok(raw)
}

fn bf16_raw_to_f32_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % 2 != 0 {
        bail!("BF16 raw byte length {} is odd", raw.len());
    }
    let mut out = Vec::with_capacity(raw.len() * 2);
    for c in raw.chunks_exact(2) {
        let u = u16::from_le_bytes([c[0], c[1]]);
        let f = f32::from_bits((u as u32) << 16);
        out.extend_from_slice(&f.to_le_bytes());
    }
    Ok(out)
}

fn upload_bytes(raw: &[u8], stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    let mut dev = DeviceBuf::alloc(raw.len())
        .with_context(|| format!("allocating glimmer dflash2 {what} ({} B)", raw.len()))?;
    if !raw.is_empty() {
        dev.copy_from_host_async(raw, stream)
            .with_context(|| format!("uploading glimmer dflash2 {what}"))?;
        // `raw` is a transient host Vec; wait for the H2D transfer before it
        // is dropped (load-time only, ~1.75 GiB total).
        stream
            .sync()
            .with_context(|| format!("syncing glimmer dflash2 {what} upload"))?;
    }
    Ok(dev)
}

fn load_nvfp4(
    pack: &BasaltContainer,
    scales: &BTreeMap<String, f32>,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<(DeviceBuf, f32)> {
    let expect = df2_nvfp4_bytes(rows, cols)?;
    let raw = read_tensor_bytes(pack, name, expect)?;
    let scale = scales
        .get(name)
        .copied()
        .ok_or_else(|| anyhow!("glimmer dflash2 meta.nvfp4_scales missing '{name}'"))?;
    let dev = upload_bytes(&raw, stream, name)?;
    Ok((dev, scale))
}

fn load_bf16_to_f32(
    pack: &BasaltContainer,
    name: &str,
    shape: &[usize],
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let expect = bf16_bytes(shape)?;
    let raw = read_tensor_bytes(pack, name, expect)?;
    let f32_raw = bf16_raw_to_f32_bytes(&raw)?;
    upload_bytes(&f32_raw, stream, name)
}

fn load_bf16_raw(
    pack: &BasaltContainer,
    name: &str,
    shape: &[usize],
    stream: &CudaStream,
) -> Result<DeviceBuf> {
    let expect = bf16_bytes(shape)?;
    let raw = read_tensor_bytes(pack, name, expect)?;
    upload_bytes(&raw, stream, name)
}

/// Convert one 36-byte NVFP4 `[out_dim, in_dim]` DeviceBuf into the native
/// cublasLt W4A4 layout (linear E2M1 codes + 128x4 swizzled UE4M3 scales).
fn convert_df2_lt_weight(
    w_36b: &DeviceBuf,
    gscale: f32,
    out_dim: usize,
    in_dim: usize,
    stream: &CudaStream,
) -> Result<GlimmerLtWeight> {
    let codes_bytes =
        unsafe { ffi::barbatos_glimmer_lt_weight_codes_bytes(out_dim as i32, in_dim as i32) };
    let scales_bytes =
        unsafe { ffi::barbatos_glimmer_lt_weight_scales_bytes(out_dim as i32, in_dim as i32) };
    if codes_bytes == 0 || scales_bytes == 0 {
        bail!("glimmer dflash2 lt convert_weight: invalid shape {out_dim} x {in_dim}");
    }
    let mut codes = DeviceBuf::alloc(codes_bytes)
        .with_context(|| format!("allocating dflash2 lt codes [{out_dim}, {in_dim}]"))?;
    let mut scales = DeviceBuf::alloc(scales_bytes)
        .with_context(|| format!("allocating dflash2 lt scales [{out_dim}, {in_dim}]"))?;
    check_rc(
        "barbatos_glimmer_lt_convert_weight",
        unsafe {
            ffi::barbatos_glimmer_lt_convert_weight(
                w_36b.as_ptr(),
                codes.as_mut_ptr() as *mut u8,
                scales.as_mut_ptr() as *mut u8,
                out_dim as i32,
                in_dim as i32,
                stream.raw(),
            )
        },
    )?;
    Ok(GlimmerLtWeight {
        codes,
        scales,
        gscale,
        out_dim,
        in_dim,
    })
}

/// One layer of Meta's Muse Glimmer DFlash-2 drafter in VRAM.
pub struct GlimmerDflash2LayerWeights {
    pub layer: usize,
    pub q: DeviceBuf,
    pub q_scale: f32,
    pub k: DeviceBuf,
    pub k_scale: f32,
    pub v: DeviceBuf,
    pub v_scale: f32,
    pub o: DeviceBuf,
    pub o_scale: f32,
    pub gate: DeviceBuf,
    pub gate_scale: f32,
    pub up: DeviceBuf,
    pub up_scale: f32,
    pub down: DeviceBuf,
    pub down_scale: f32,
    /// Native cublasLt W4A4 copies of the layer projections.
    pub lt_q: Option<GlimmerLtWeight>,
    pub lt_k: Option<GlimmerLtWeight>,
    pub lt_v: Option<GlimmerLtWeight>,
    pub lt_o: Option<GlimmerLtWeight>,
    pub lt_gate: Option<GlimmerLtWeight>,
    pub lt_up: Option<GlimmerLtWeight>,
    pub lt_down: Option<GlimmerLtWeight>,
    /// F32 [H] RMSNorm input weight.
    pub input_norm: DeviceBuf,
    /// F32 [H] RMSNorm post-attention weight.
    pub post_norm: DeviceBuf,
    /// F32 [128] Q/K per-head RMSNorm weights.
    pub qn: DeviceBuf,
    pub kn: DeviceBuf,
    /// F32 [2,2,H] attention_conv / mlp_conv base kernels.
    pub attn_base: DeviceBuf,
    pub mlp_base: DeviceBuf,
    /// BF16 raw [1664,H] conv kernel projections.
    pub attn_proj: DeviceBuf,
    pub mlp_proj: DeviceBuf,
}

/// All 81 tensors of the `muse_glimmer_dflash2` sidecar pack in VRAM.
pub struct GlimmerDflash2Weights {
    pub fc: DeviceBuf,
    pub fc_scale: f32,
    /// Native cublasLt W4A4 copy of `fc` `[H, 5*H]` (when enabled).
    pub lt_fc: Option<GlimmerLtWeight>,
    /// F32 [H] encoder hidden norm (after fc).
    pub hidden_norm: DeviceBuf,
    /// F32 [H] decoder final norm.
    pub norm: DeviceBuf,
    /// BF16 raw [256,H] selector hidden projection.
    pub selector: DeviceBuf,
    /// BF16 raw [V,256] predecessor / successor codebooks.
    pub pred: DeviceBuf,
    pub succ: DeviceBuf,
    pub layers: Vec<GlimmerDflash2LayerWeights>,
    pub bytes_total: usize,
}

impl GlimmerDflash2Weights {
    /// Load every one of the 81 real tensors from `pack` into GPU buffers.
    ///
    /// Uses a private stream and synchronizes before returning.
    pub fn from_pack(pack: &BasaltContainer) -> Result<Self> {
        let stream = CudaStream::new().context("creating glimmer dflash2 upload stream")?;
        let weights = Self::from_pack_with_stream(pack, &stream)?;
        stream
            .sync()
            .context("syncing glimmer dflash2 weight upload")?;
        Ok(weights)
    }

    /// Load every one of the 81 tensors using the caller's stream (ordered
    /// before subsequent work on the same stream).
    pub fn from_pack_with_stream(
        pack: &BasaltContainer,
        stream: &CudaStream,
    ) -> Result<Self> {
        let meta = glimmer_meta_json(pack).context("reading glimmer dflash2 meta")?;
        let geom = parse_and_validate_dflash2_meta(&meta)?;
        let scales = glimmer_nvfp4_scales_from_meta(&meta)
            .context("parsing glimmer dflash2 nvfp4_scales")?;
        let h = geom.n_embd;
        let i = geom.n_ff;
        let q = geom.n_head * geom.head_dim;
        let d = geom.n_head_kv * geom.head_dim;
        let v = geom.n_vocab;
        let r = geom.selector_rank;
        let proj = 2 * geom.conv_kernel_size * (h / geom.conv_group_size);

        let (fc, fc_scale) = load_nvfp4(pack, &scales, "fc.weight", h, DF2_N_LAYERS * h, stream)?;
        let hidden_norm = load_bf16_to_f32(pack, "hidden_norm.weight", &[h], stream)?;
        let norm = load_bf16_to_f32(pack, "norm.weight", &[h], stream)?;
        let selector = load_bf16_raw(
            pack,
            "candidate_selector.hidden_projection.weight",
            &[r, h],
            stream,
        )?;
        let pred = load_bf16_raw(pack, "candidate_selector.predecessor_codebook", &[v, r], stream)?;
        let succ = load_bf16_raw(pack, "candidate_selector.successor_codebook", &[v, r], stream)?;

        let mut layers = Vec::with_capacity(geom.n_layers);
        for l in 0..geom.n_layers {
            let p = format!("layers.{l}.");
            let (wq, q_scale) =
                load_nvfp4(pack, &scales, &format!("{p}self_attn.q_proj.weight"), q, h, stream)?;
            let (wk, k_scale) =
                load_nvfp4(pack, &scales, &format!("{p}self_attn.k_proj.weight"), d, h, stream)?;
            let (wv, v_scale) =
                load_nvfp4(pack, &scales, &format!("{p}self_attn.v_proj.weight"), d, h, stream)?;
            let (wo, o_scale) =
                load_nvfp4(pack, &scales, &format!("{p}self_attn.o_proj.weight"), h, q, stream)?;
            let (gate, gate_scale) =
                load_nvfp4(pack, &scales, &format!("{p}mlp.gate_proj.weight"), i, h, stream)?;
            let (up, up_scale) =
                load_nvfp4(pack, &scales, &format!("{p}mlp.up_proj.weight"), i, h, stream)?;
            let (down, down_scale) =
                load_nvfp4(pack, &scales, &format!("{p}mlp.down_proj.weight"), h, i, stream)?;
            let input_norm =
                load_bf16_to_f32(pack, &format!("{p}input_layernorm.weight"), &[h], stream)?;
            let post_norm = load_bf16_to_f32(
                pack,
                &format!("{p}post_attention_layernorm.weight"),
                &[h],
                stream,
            )?;
            let qn = load_bf16_to_f32(
                pack,
                &format!("{p}self_attn.q_norm.weight"),
                &[geom.head_dim],
                stream,
            )?;
            let kn = load_bf16_to_f32(
                pack,
                &format!("{p}self_attn.k_norm.weight"),
                &[geom.head_dim],
                stream,
            )?;
            let attn_base = load_bf16_to_f32(
                pack,
                &format!("{p}attention_conv.base_kernel"),
                &[2, 2, h],
                stream,
            )?;
            let mlp_base = load_bf16_to_f32(
                pack,
                &format!("{p}mlp_conv.base_kernel"),
                &[2, 2, h],
                stream,
            )?;
            let attn_proj = load_bf16_raw(
                pack,
                &format!("{p}attention_conv.kernel_projection.weight"),
                &[proj, h],
                stream,
            )?;
            let mlp_proj = load_bf16_raw(
                pack,
                &format!("{p}mlp_conv.kernel_projection.weight"),
                &[proj, h],
                stream,
            )?;
            layers.push(GlimmerDflash2LayerWeights {
                layer: l,
                q: wq,
                q_scale,
                k: wk,
                k_scale,
                v: wv,
                v_scale,
                o: wo,
                o_scale,
                gate,
                gate_scale,
                up,
                up_scale,
                down,
                down_scale,
                lt_q: None,
                lt_k: None,
                lt_v: None,
                lt_o: None,
                lt_gate: None,
                lt_up: None,
                lt_down: None,
                input_norm,
                post_norm,
                qn,
                kn,
                attn_base,
                mlp_base,
                attn_proj,
                mlp_proj,
            });
        }

        let mut bytes_total = 0usize;
        let mut add = |b: &DeviceBuf| bytes_total += b.bytes();
        add(&fc);
        add(&hidden_norm);
        add(&norm);
        add(&selector);
        add(&pred);
        add(&succ);
        for lw in &layers {
            add(&lw.q);
            add(&lw.k);
            add(&lw.v);
            add(&lw.o);
            add(&lw.gate);
            add(&lw.up);
            add(&lw.down);
            add(&lw.input_norm);
            add(&lw.post_norm);
            add(&lw.qn);
            add(&lw.kn);
            add(&lw.attn_base);
            add(&lw.mlp_base);
            add(&lw.attn_proj);
            add(&lw.mlp_proj);
        }
        Ok(Self {
            fc,
            fc_scale,
            lt_fc: None,
            hidden_norm,
            norm,
            selector,
            pred,
            succ,
            layers,
            bytes_total,
        })
    }

    /// Convert fc + all 5 layer projections into the native Blackwell cublasLt
    /// NVFP4 W4A4 layout on `stream` and sync. Idempotent no-op if already
    /// converted.
    pub fn convert_lt_weights(
        &mut self,
        stream: &CudaStream,
    ) -> Result<()> {
        if self.lt_fc.is_some() {
            return Ok(());
        }
        let h = DF2_HIDDEN;
        let i = DF2_INTERMEDIATE;
        let q = DF2_Q_DIM;
        let d = DF2_KV_DIM;
        self.lt_fc = Some(convert_df2_lt_weight(
            &self.fc,
            self.fc_scale,
            h,
            DF2_N_LAYERS * h,
            stream,
        )?);
        let mut added = self.lt_fc.as_ref().map_or(0u64, |w| w.bytes_total());
        for lw in self.layers.iter_mut() {
            lw.lt_q = Some(convert_df2_lt_weight(&lw.q, lw.q_scale, q, h, stream)?);
            lw.lt_k = Some(convert_df2_lt_weight(&lw.k, lw.k_scale, d, h, stream)?);
            lw.lt_v = Some(convert_df2_lt_weight(&lw.v, lw.v_scale, d, h, stream)?);
            lw.lt_o = Some(convert_df2_lt_weight(&lw.o, lw.o_scale, h, q, stream)?);
            lw.lt_gate = Some(convert_df2_lt_weight(&lw.gate, lw.gate_scale, i, h, stream)?);
            lw.lt_up = Some(convert_df2_lt_weight(&lw.up, lw.up_scale, i, h, stream)?);
            lw.lt_down = Some(convert_df2_lt_weight(&lw.down, lw.down_scale, h, i, stream)?);
            for w in [
                &lw.lt_q,
                &lw.lt_k,
                &lw.lt_v,
                &lw.lt_o,
                &lw.lt_gate,
                &lw.lt_up,
                &lw.lt_down,
            ] {
                added += w.as_ref().map_or(0, |w| w.bytes_total());
            }
        }
        stream
            .sync()
            .context("syncing glimmer dflash2 cublasLt weight conversions")?;
        self.bytes_total += added as usize;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// C ABI mirror (cuda/include/barbatos_glimmer_dflash2.h)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct GdfMatrix {
    data: *const u8,
    scale: f32,
}

impl GdfMatrix {
    fn null() -> Self {
        Self {
            data: std::ptr::null(),
            scale: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdfLtMatrix {
    codes: *const u8,
    scales: *const u8,
}

impl GdfLtMatrix {
    fn null() -> Self {
        Self {
            codes: std::ptr::null(),
            scales: std::ptr::null(),
        }
    }
}

fn lt_matrix(w: Option<&GlimmerLtWeight>) -> GdfLtMatrix {
    match w {
        Some(w) => GdfLtMatrix {
            codes: w.codes.as_ptr() as *const u8,
            scales: w.scales.as_ptr() as *const u8,
        },
        None => GdfLtMatrix::null(),
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GdfLayer {
    q: GdfMatrix,
    k: GdfMatrix,
    v: GdfMatrix,
    o: GdfMatrix,
    gate: GdfMatrix,
    up: GdfMatrix,
    down: GdfMatrix,
    q_lt: GdfLtMatrix,
    k_lt: GdfLtMatrix,
    v_lt: GdfLtMatrix,
    o_lt: GdfLtMatrix,
    gate_lt: GdfLtMatrix,
    up_lt: GdfLtMatrix,
    down_lt: GdfLtMatrix,
    input_norm: *const f32,
    post_norm: *const f32,
    qn: *const f32,
    kn: *const f32,
    base: [*const f32; 2],
    projection: [*const u16; 2],
    keys: *mut u16,
    values: *mut u16,
}

#[repr(C)]
struct GdfDescriptor {
    fc: GdfMatrix,
    embedding: GdfMatrix,
    head: GdfMatrix,
    fc_lt: GdfLtMatrix,
    head_lt: GdfLtMatrix,
    lt_ctx: *mut c_void,
    lt: i32,
    hidden_norm: *const f32,
    norm: *const f32,
    layers: [GdfLayer; DF2_N_LAYERS],
    selector: *const u16,
    pred: *const u16,
    succ: *const u16,
    anchors: *const i32,
    positions: *const i32,
    slot_ids: *const i32,
    ids: *mut i32,
    workspace: *mut f32,
    fast: i32,
    ring_cap: i32,
}

unsafe extern "C" {
    fn barbatos_glimmer_df2_workspace_bytes(batch: i32) -> usize;
    fn barbatos_glimmer_df2_forward(
        d: *const c_void,
        b: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    fn barbatos_glimmer_df2_commit_slot(
        d: *const c_void,
        n: i32,
        taps: *const f32,
        token_stride: i32,
        tap_stride: i32,
        slot: i32,
        pos0: i32,
        stream: *mut c_void,
    ) -> i32;
    fn barbatos_glimmer_df2_commit_indexed(
        d: *const c_void,
        n: i32,
        taps: *const f32,
        token_stride: i32,
        tap_stride: i32,
        src_rows: *const i32,
        pairs: *const i32,
        stream: *mut c_void,
    ) -> i32;
    fn barbatos_glimmer_df2_clear_cells(
        d: *const c_void,
        slot: i32,
        lo_pos: i32,
        hi_pos: i32,
        stream: *mut c_void,
    ) -> i32;
}

// ---------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------

struct Dflash2Rings {
    keys: DeviceBuf,
    values: DeviceBuf,
}

/// Loaded DFlash-2 drafter bound to a fixed stream, with per-slot SWA-2048
/// context rings and CUDA Graph cache for the block forward pass.
pub struct GlimmerDflash2Runtime {
    // Declared first so graphs are destroyed before device buffers on drop.
    graphs: HashMap<(usize, usize), CudaGraphExec>,
    graphs_enabled: bool,
    weights: GlimmerDflash2Weights,
    rings: Vec<Dflash2Rings>,
    workspace: DeviceBuf,
    anchors_dev: DeviceBuf,
    positions_dev: DeviceBuf,
    slot_ids_dev: DeviceBuf,
    ids_dev: DeviceBuf,
    commit_rows_dev: DeviceBuf,
    commit_pairs_dev: DeviceBuf,
    anchors_pinned: PinnedBuf,
    positions_pinned: PinnedBuf,
    slot_ids_pinned: PinnedBuf,
    ids_pinned: PinnedBuf,
    commit_rows_pinned: PinnedBuf,
    commit_pairs_pinned: PinnedBuf,
    descriptor: Box<GdfDescriptor>,
    max_slots: usize,
    max_batch: usize,
    workspace_rows: usize,
    embedding_addr: u64,
    head_addr: u64,
    slot_committed: Vec<usize>,
    warmed_up: bool,
}

impl GlimmerDflash2Runtime {
    /// Load the sidecar pack and bind the shared target embedding / LM head.
    ///
    /// `max_slots` is the number of drafter context rings (each 5 layers x
    /// 2048 x 1024 x F32 x 2 = 80 MiB). Callers pass
    /// [`ring_slots_for`]`(server_max_slots, dflash2_max_b)` so a unified
    /// `B=256` server allocates only e.g. 16 rings (1.25 GiB) instead of 256
    /// (20 GiB). The batch cap is `min(max_slots, 32)`.
    pub fn load(
        dflash2_pack_path: &Path,
        target_weights: &GlimmerWeights,
        max_slots: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        if max_slots == 0 {
            bail!("GlimmerDflash2Runtime: max_slots must be >= 1");
        }
        if max_slots > DF2_RING_SLOTS_LIMIT {
            bail!(
                "GlimmerDflash2Runtime: max_slots {max_slots} exceeds {DF2_RING_SLOTS_LIMIT}"
            );
        }
        let pack = BasaltContainer::open(dflash2_pack_path)
            .with_context(|| format!("opening glimmer dflash2 pack {}", dflash2_pack_path.display()))?;
        let mut weights = GlimmerDflash2Weights::from_pack_with_stream(&pack, stream)?;
        drop(pack);

        // Native Blackwell cublasLt NVFP4 weights: convert every drafter matrix
        // at load time when the shared target weights expose a cublasLt context
        // and LM head (and BARBATOS_GLIMMER_DF2_CUBLASLT != 0).
        let lt_enabled = df2_cublaslt_by_env()
            && target_weights.lt_ctx.is_some()
            && target_weights.lt_output.is_some();
        if lt_enabled {
            weights.convert_lt_weights(stream)?;
        }

        let max_batch = max_slots.min(DF2_MAX_BATCH);
        let ws_bytes = unsafe { barbatos_glimmer_df2_workspace_bytes(max_batch as i32) };
        if ws_bytes == 0 {
            bail!("GlimmerDflash2Runtime: workspace bytes is 0 for batch {max_batch}");
        }
        let mut workspace = DeviceBuf::alloc(ws_bytes)
            .context("allocating glimmer dflash2 workspace")?;
        workspace
            .zero_async(stream)
            .context("zeroing glimmer dflash2 workspace")?;

        let ring_elems = max_slots
            .checked_mul(DF2_RING_CAP)
            .and_then(|v| v.checked_mul(DF2_KV_DIM))
            .ok_or_else(|| anyhow!("glimmer dflash2 ring element overflow"))?;
        let ring_bytes = ring_elems
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| anyhow!("glimmer dflash2 ring byte overflow"))?;
        let mut rings = Vec::with_capacity(DF2_N_LAYERS);
        for l in 0..DF2_N_LAYERS {
            let mut keys = DeviceBuf::alloc(ring_bytes)
                .with_context(|| format!("allocating glimmer dflash2 layer {l} keys ring ({ring_bytes} B)"))?;
            let mut values = DeviceBuf::alloc(ring_bytes)
                .with_context(|| format!("allocating glimmer dflash2 layer {l} values ring ({ring_bytes} B)"))?;
            keys.zero_async(stream)
                .with_context(|| format!("zeroing glimmer dflash2 layer {l} keys ring"))?;
            values
                .zero_async(stream)
                .with_context(|| format!("zeroing glimmer dflash2 layer {l} values ring"))?;
            rings.push(Dflash2Rings { keys, values });
        }

        let workspace_rows = max_batch * DF2_BLOCK_SIZE;
        let mut anchors_dev = DeviceBuf::alloc(max_batch * 4).context("allocating df2 anchors")?;
        let mut positions_dev =
            DeviceBuf::alloc(max_batch * 4).context("allocating df2 positions")?;
        let mut slot_ids_dev = DeviceBuf::alloc(max_batch * 4).context("allocating df2 slot_ids")?;
        let mut ids_dev = DeviceBuf::alloc(max_batch * DF2_MAX_DRAFT_K * 4)
            .context("allocating df2 ids")?;
        let mut commit_rows_dev = DeviceBuf::alloc(workspace_rows * 4)
            .context("allocating df2 commit_rows")?;
        let mut commit_pairs_dev = DeviceBuf::alloc(workspace_rows * 2 * 4)
            .context("allocating df2 commit_pairs")?;
        // Zero metadata buffers so a first launch before upload is deterministic.
        anchors_dev.zero_async(stream)?;
        positions_dev.zero_async(stream)?;
        slot_ids_dev.zero_async(stream)?;
        ids_dev.zero_async(stream)?;
        commit_rows_dev.zero_async(stream)?;
        commit_pairs_dev.zero_async(stream)?;

        let anchors_pinned = PinnedBuf::alloc(max_batch * 4)
            .context("allocating df2 pinned anchors")?;
        let positions_pinned = PinnedBuf::alloc(max_batch * 4)
            .context("allocating df2 pinned positions")?;
        let slot_ids_pinned = PinnedBuf::alloc(max_batch * 4)
            .context("allocating df2 pinned slot_ids")?;
        let ids_pinned = PinnedBuf::alloc(max_batch * DF2_MAX_DRAFT_K * 4)
            .context("allocating df2 pinned ids")?;
        let commit_rows_pinned = PinnedBuf::alloc(workspace_rows * 4)
            .context("allocating df2 pinned commit_rows")?;
        let commit_pairs_pinned = PinnedBuf::alloc(workspace_rows * 2 * 4)
            .context("allocating df2 pinned commit_pairs")?;

        let mut layer_arr = Vec::with_capacity(DF2_N_LAYERS);
        for (l, lw) in weights.layers.iter().enumerate() {
            let mat = |buf: &DeviceBuf, scale: f32| GdfMatrix {
                data: buf.as_ptr() as *const u8,
                scale,
            };
            layer_arr.push(GdfLayer {
                q: mat(&lw.q, lw.q_scale),
                k: mat(&lw.k, lw.k_scale),
                v: mat(&lw.v, lw.v_scale),
                o: mat(&lw.o, lw.o_scale),
                gate: mat(&lw.gate, lw.gate_scale),
                up: mat(&lw.up, lw.up_scale),
                down: mat(&lw.down, lw.down_scale),
                q_lt: lt_matrix(lw.lt_q.as_ref()),
                k_lt: lt_matrix(lw.lt_k.as_ref()),
                v_lt: lt_matrix(lw.lt_v.as_ref()),
                o_lt: lt_matrix(lw.lt_o.as_ref()),
                gate_lt: lt_matrix(lw.lt_gate.as_ref()),
                up_lt: lt_matrix(lw.lt_up.as_ref()),
                down_lt: lt_matrix(lw.lt_down.as_ref()),
                input_norm: lw.input_norm.as_ptr() as *const f32,
                post_norm: lw.post_norm.as_ptr() as *const f32,
                qn: lw.qn.as_ptr() as *const f32,
                kn: lw.kn.as_ptr() as *const f32,
                base: [
                    lw.attn_base.as_ptr() as *const f32,
                    lw.mlp_base.as_ptr() as *const f32,
                ],
                projection: [
                    lw.attn_proj.as_ptr() as *const u16,
                    lw.mlp_proj.as_ptr() as *const u16,
                ],
                keys: rings[l].keys.as_ptr() as *mut u16,
                values: rings[l].values.as_ptr() as *mut u16,
            });
        }
        let layers: [GdfLayer; DF2_N_LAYERS] = layer_arr
            .try_into()
            .map_err(|_| anyhow!("glimmer dflash2 layer count != {DF2_N_LAYERS}"))?;

        let fast = match std::env::var(DF2_FAST_ENV) {
            Ok(v) => {
                let t = v.trim();
                !(t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off"))
            }
            Err(_) => true,
        };

        let embedding_addr = target_weights.token_embd.device_addr();
        let head_addr = target_weights.output.device_addr();

        let descriptor = Box::new(GdfDescriptor {
            fc: GdfMatrix {
                data: weights.fc.as_ptr() as *const u8,
                scale: weights.fc_scale,
            },
            embedding: GdfMatrix {
                data: target_weights.token_embd.as_ptr() as *const u8,
                scale: target_weights.token_embd_gscale,
            },
            head: GdfMatrix {
                data: target_weights.output.as_ptr() as *const u8,
                scale: target_weights.output_gscale,
            },
            fc_lt: lt_matrix(weights.lt_fc.as_ref()),
            head_lt: if lt_enabled {
                lt_matrix(target_weights.lt_output.as_ref())
            } else {
                GdfLtMatrix::null()
            },
            lt_ctx: if lt_enabled {
                target_weights
                    .lt_ctx
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |c| c.raw_void())
            } else {
                std::ptr::null_mut()
            },
            lt: i32::from(lt_enabled),
            hidden_norm: weights.hidden_norm.as_ptr() as *const f32,
            norm: weights.norm.as_ptr() as *const f32,
            layers,
            selector: weights.selector.as_ptr() as *const u16,
            pred: weights.pred.as_ptr() as *const u16,
            succ: weights.succ.as_ptr() as *const u16,
            anchors: anchors_dev.as_ptr() as *const i32,
            positions: positions_dev.as_ptr() as *const i32,
            slot_ids: slot_ids_dev.as_ptr() as *const i32,
            ids: ids_dev.as_mut_ptr() as *mut i32,
            workspace: workspace.as_mut_ptr() as *mut f32,
            fast: if fast { 1 } else { 0 },
            ring_cap: DF2_RING_CAP as i32,
        });

        Ok(Self {
            graphs: HashMap::new(),
            graphs_enabled: true,
            weights,
            rings,
            workspace,
            anchors_dev,
            positions_dev,
            slot_ids_dev,
            ids_dev,
            commit_rows_dev,
            commit_pairs_dev,
            anchors_pinned,
            positions_pinned,
            slot_ids_pinned,
            ids_pinned,
            commit_rows_pinned,
            commit_pairs_pinned,
            descriptor,
            max_slots,
            max_batch,
            workspace_rows,
            embedding_addr,
            head_addr,
            slot_committed: vec![0; max_slots],
            warmed_up: false,
        })
    }

    /// Batch capacity (`min(max_slots, 32)`).
    #[inline]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Number of loaded context ring slots.
    #[inline]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Number of loaded drafter context rings (`= max_slots` at load time,
    /// i.e. `ring_slots_for(server_slots, dflash2_max_b)`). Executor slots
    /// with `slot_id >= ring_slots()` run non-speculative target decode.
    #[inline]
    pub fn ring_slots(&self) -> usize {
        self.max_slots
    }

    /// Total VRAM bytes held by drafter weights (excludes rings/workspace).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights.bytes_total
    }

    /// Logical committed context length of `slot` (positions `0..len`).
    #[inline]
    pub fn committed_len(&self, slot: usize) -> usize {
        self.slot_committed.get(slot).copied().unwrap_or(0)
    }

    #[inline]
    pub fn ring_cap(&self) -> usize {
        DF2_RING_CAP
    }

    #[inline]
    pub fn sliding_window(&self) -> usize {
        DF2_SLIDING_WINDOW
    }

    /// Logical committed lengths for every ring-backed drafter slot (`0..ring_slots()`).
    #[inline]
    pub fn slot_committed_slice(&self) -> &[usize] {
        &self.slot_committed
    }

    /// Logically advance `slot_committed[slot]` over prefill positions that are
    /// guaranteed to be overwritten before the prompt ends (`pos_end <= prompt_len - ring_cap`),
    /// avoiding wasted 5-layer tap copies and DFlash-2 projections on dead prefix chunks.
    pub fn advance_committed_only(
        &mut self,
        slot: usize,
        pos_start: usize,
        n_tokens: usize,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        if self.slot_committed[slot] != pos_start {
            bail!(
                "glimmer dflash2 advance_committed_only: slot {slot} committed {} != pos_start {pos_start}",
                self.slot_committed[slot]
            );
        }
        self.slot_committed[slot] = pos_start + n_tokens;
        Ok(())
    }

    fn validate_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.max_slots {
            bail!(
                "glimmer dflash2 slot {slot} out of range (max_slots={})",
                self.max_slots
            );
        }
        Ok(())
    }

    fn commit_with_ptr(
        &mut self,
        slot: usize,
        pos_start: usize,
        n_tokens: usize,
        taps_ptr: *const f32,
        token_stride: usize,
        tap_stride: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.validate_slot(slot)?;
        if n_tokens == 0 || n_tokens > self.workspace_rows {
            bail!(
                "glimmer dflash2 commit_taps: n_tokens {n_tokens} out of 1..={} (workspace rows)",
                self.workspace_rows
            );
        }
        let committed = self.slot_committed[slot];
        if pos_start != committed {
            bail!(
                "glimmer dflash2 commit_taps: slot {slot} pos_start {pos_start} != committed length {committed} (call rollback_slot/reset_slot first)"
            );
        }
        if pos_start
            .checked_add(n_tokens)
            .map_or(true, |e| e > 1_000_000_000)
        {
            bail!("glimmer dflash2 commit_taps: position overflow");
        }
        let rc = unsafe {
            barbatos_glimmer_df2_commit_slot(
                &*self.descriptor as *const GdfDescriptor as *const c_void,
                n_tokens as i32,
                taps_ptr,
                token_stride as i32,
                tap_stride as i32,
                slot as i32,
                pos_start as i32,
                stream.raw(),
            )
        };
        if rc != 0 {
            bail!("glimmer dflash2 commit failed rc={rc}");
        }
        self.slot_committed[slot] = pos_start + n_tokens;
        Ok(())
    }

    /// Commit `n_tokens <= workspace_rows` target hidden taps for `slot` into
    /// the drafter's context ring (`workspace_rows = 16 * min(max_slots, 32)`,
    /// up to 512). Per-step verification commits are `1..=16` rows; longer
    /// prompt prefill chunks can be committed up to `workspace_rows` rows. Positions must be contiguous starting at the slot's current committed length.
    ///
    /// `taps_dev` is `[n_tokens][5][DF2_HIDDEN]` F32 contiguous, in target tap
    /// order `[1, 13, 25, 37, 49]`, covering absolute positions
    /// `pos_start..pos_start + n_tokens` (which must be the current committed
    /// length; e.g. the anchor position plus accepted draft positions).
    pub fn commit_taps(
        &mut self,
        slot: usize,
        pos_start: usize,
        n_tokens: usize,
        taps_dev: &DeviceBuf,
        stream: &CudaStream,
    ) -> Result<()> {
        if n_tokens == 0 {
            bail!("glimmer dflash2 commit_taps: n_tokens must be >= 1");
        }
        let need = n_tokens
            .checked_mul(DF2_N_LAYERS)
            .and_then(|v| v.checked_mul(DF2_HIDDEN))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("glimmer dflash2 commit tap size overflow"))?;
        if taps_dev.bytes() < need {
            bail!(
                "glimmer dflash2 commit_taps: taps buffer {} B < required {need} B ({} tokens x 5 x {})",
                taps_dev.bytes(),
                n_tokens,
                DF2_HIDDEN
            );
        }
        // Chunk into workspace-sized commits so long prompt prefills work even
        // when max_slots (and therefore workspace_rows) is small.
        let mut done = 0usize;
        while done < n_tokens {
            let chunk = (n_tokens - done).min(self.workspace_rows);
            let ptr = unsafe {
                (taps_dev.as_ptr() as *const f32).add(done * DF2_N_LAYERS * DF2_HIDDEN)
            };
            self.commit_with_ptr(
                slot,
                pos_start + done,
                chunk,
                ptr,
                DF2_N_LAYERS * DF2_HIDDEN,
                DF2_HIDDEN,
                stream,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Commit taps directly from `GlimmerScratch::tap_out` layout
    /// `[5][tap_stride_rows][DF2_HIDDEN]` (no gather copy).
    pub fn commit_taps_tap_major(
        &mut self,
        slot: usize,
        pos_start: usize,
        n_tokens: usize,
        tap_out: &DeviceBuf,
        tap_stride_rows: usize,
        row0: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if n_tokens == 0 {
            bail!("glimmer dflash2 commit_taps_tap_major: n_tokens must be >= 1");
        }
        if tap_stride_rows == 0 || row0 + n_tokens > tap_stride_rows {
            bail!(
                "glimmer dflash2 commit_taps_tap_major: rows {row0}+{n_tokens} out of {tap_stride_rows}"
            );
        }
        let need = DF2_N_LAYERS
            .checked_mul(tap_stride_rows)
            .and_then(|v| v.checked_mul(DF2_HIDDEN))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("glimmer dflash2 tap major size overflow"))?;
        if tap_out.bytes() < need {
            bail!(
                "glimmer dflash2 commit_taps_tap_major: tap buffer {} B < required {need} B",
                tap_out.bytes()
            );
        }
        let base = unsafe { (tap_out.as_ptr() as *const f32).add(row0 * DF2_HIDDEN) };
        let mut done = 0usize;
        while done < n_tokens {
            let chunk = (n_tokens - done).min(self.workspace_rows);
            let ptr = unsafe { base.add(done * DF2_HIDDEN) };
            self.commit_with_ptr(
                slot,
                pos_start + done,
                chunk,
                ptr,
                DF2_HIDDEN,
                tap_stride_rows * DF2_HIDDEN,
                stream,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Commit multiple per-slot tap segments `(slot, pos_start, n_tokens, row0)`
    /// from `GlimmerScratch::tap_out` (`[5][tap_stride_rows][DF2_HIDDEN]`) in
    /// ONE batched DFlash-2 fc + 5-layer K/V pass.
    ///
    /// For a single segment (`B = 1`), delegates directly to
    /// [`commit_taps_tap_major`] with zero metadata upload. For multi-slot
    /// batches (`B >= 2`), gathers all valid rows across slots on GPU so the
    /// drafter weights (~165 MB) are read once per step instead of `B` times.
    pub fn commit_taps_tap_major_batch(
        &mut self,
        segments: &[(usize, usize, usize, usize)],
        tap_out: &DeviceBuf,
        tap_stride_rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if segments.is_empty() {
            return Ok(());
        }
        if segments.len() == 1 {
            let (slot, pos_start, n_tokens, row0) = segments[0];
            return self.commit_taps_tap_major(
                slot,
                pos_start,
                n_tokens,
                tap_out,
                tap_stride_rows,
                row0,
                stream,
            );
        }
        let need = DF2_N_LAYERS
            .checked_mul(tap_stride_rows)
            .and_then(|v| v.checked_mul(DF2_HIDDEN))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("glimmer dflash2 tap major batch size overflow"))?;
        if tap_out.bytes() < need {
            bail!(
                "glimmer dflash2 commit_taps_tap_major_batch: tap buffer {} B < required {need} B",
                tap_out.bytes()
            );
        }
        let (src_rows, pairs) = pack_batched_commit_rows(
            segments,
            &self.slot_committed,
            self.max_slots,
            tap_stride_rows,
        )?;
        let total = src_rows.len();
        let taps_ptr = tap_out.as_ptr() as *const f32;
        let mut done = 0usize;
        while done < total {
            let chunk = (total - done).min(self.workspace_rows);
            if done > 0 {
                // Ensure the prior chunk's async H2D finished reading pinned memory.
                stream.sync().context("syncing between df2 batched commit chunks")?;
            }
            let row_bytes = chunk * 4;
            let pair_bytes = chunk * 2 * 4;
            {
                let dst = &mut self.commit_rows_pinned.as_mut_slice()[..row_bytes];
                for (i, &r) in src_rows[done..done + chunk].iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&r.to_le_bytes());
                }
            }
            {
                let dst = &mut self.commit_pairs_pinned.as_mut_slice()[..pair_bytes];
                for (i, &v) in pairs[done * 2..(done + chunk) * 2].iter().enumerate() {
                    dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            self.commit_rows_dev
                .copy_from_host_async(&self.commit_rows_pinned.as_slice()[..row_bytes], stream)
                .context("uploading df2 batched commit row indices")?;
            self.commit_pairs_dev
                .copy_from_host_async(&self.commit_pairs_pinned.as_slice()[..pair_bytes], stream)
                .context("uploading df2 batched commit (slot, pos) pairs")?;
            let rc = unsafe {
                barbatos_glimmer_df2_commit_indexed(
                    &*self.descriptor as *const GdfDescriptor as *const c_void,
                    chunk as i32,
                    taps_ptr,
                    DF2_HIDDEN as i32,
                    (tap_stride_rows * DF2_HIDDEN) as i32,
                    self.commit_rows_dev.as_ptr() as *const i32,
                    self.commit_pairs_dev.as_ptr() as *const i32,
                    stream.raw(),
                )
            };
            if rc != 0 {
                bail!("glimmer dflash2 batched commit failed rc={rc}");
            }
            done += chunk;
        }
        for &(slot, pos_start, n_tokens, _) in segments {
            self.slot_committed[slot] = pos_start + n_tokens;
        }
        Ok(())
    }

    /// Propose `draft_k <= 15` tokens for each lane in `slots` (`B = 1..=32`).
    ///
    /// `anchor_tokens[b]` is the next token to draft from (embedded at
    /// `positions[b]`); `positions[b]` must equal the slot's committed length.
    /// Runs the 5-layer DFlash-2 block forward with CUDA Graph replay per
    /// `(B, draft_k)` bucket and returns `B` proposals of length `draft_k`.
    pub fn propose_batch(
        &mut self,
        slots: &[usize],
        anchor_tokens: &[i32],
        positions: &[i32],
        draft_k: usize,
        target_weights: &GlimmerWeights,
        stream: &CudaStream,
    ) -> Result<Vec<Vec<i32>>> {
        let b = slots.len();
        if b == 0 || b > self.max_batch {
            bail!(
                "glimmer dflash2 propose_batch: batch {b} out of 1..={}",
                self.max_batch
            );
        }
        if anchor_tokens.len() != b || positions.len() != b {
            bail!(
                "glimmer dflash2 propose_batch: slots/anchor_tokens/positions length mismatch ({b}/{}/{})",
                anchor_tokens.len(),
                positions.len()
            );
        }
        if draft_k == 0 || draft_k > DF2_MAX_DRAFT_K {
            bail!(
                "glimmer dflash2 propose_batch: draft_k {draft_k} out of 1..={DF2_MAX_DRAFT_K}"
            );
        }
        if target_weights.token_embd.device_addr() != self.embedding_addr
            || target_weights.output.device_addr() != self.head_addr
        {
            bail!("glimmer dflash2 propose_batch: target embedding/head buffers changed since load");
        }
        for i in 0..b {
            let slot = slots[i];
            self.validate_slot(slot)?;
            if slots[..i].contains(&slot) {
                bail!("glimmer dflash2 propose_batch: duplicate slot {slot}");
            }
            if anchor_tokens[i] < 0 || anchor_tokens[i] >= DF2_VOCAB as i32 {
                bail!(
                    "glimmer dflash2 propose_batch: anchor token {} out of vocab",
                    anchor_tokens[i]
                );
            }
            if positions[i] < 0 {
                bail!("glimmer dflash2 propose_batch: negative position {}", positions[i]);
            }
            if positions[i] as usize != self.slot_committed[slot] {
                bail!(
                    "glimmer dflash2 propose_batch: slot {slot} position {} != committed length {}",
                    positions[i],
                    self.slot_committed[slot]
                );
            }
        }

        let bytes = b * 4;
        {
            let a = &mut self.anchors_pinned.as_mut_slice()[..bytes];
            let p = &mut self.positions_pinned.as_mut_slice()[..bytes];
            let s = &mut self.slot_ids_pinned.as_mut_slice()[..bytes];
            for i in 0..b {
                a[i * 4..i * 4 + 4].copy_from_slice(&anchor_tokens[i].to_le_bytes());
                p[i * 4..i * 4 + 4].copy_from_slice(&positions[i].to_le_bytes());
                s[i * 4..i * 4 + 4].copy_from_slice(&(slots[i] as i32).to_le_bytes());
            }
        }
        self.anchors_dev
            .copy_from_host_async(&self.anchors_pinned.as_slice()[..bytes], stream)
            .context("uploading glimmer dflash2 anchors")?;
        self.positions_dev
            .copy_from_host_async(&self.positions_pinned.as_slice()[..bytes], stream)
            .context("uploading glimmer dflash2 positions")?;
        self.slot_ids_dev
            .copy_from_host_async(&self.slot_ids_pinned.as_slice()[..bytes], stream)
            .context("uploading glimmer dflash2 slot_ids")?;

        let key = (b, draft_k);
        let mut launched = false;
        if !self.warmed_up {
            // First-launch warmup outside CUDA Graph capture: loads the drafter
            // cubins and initializes the dense NVFP4 GEMM PDL path before any
            // graph recording starts. The output is overwritten by the real
            // graph/eager launch below.
            let rc = unsafe {
                barbatos_glimmer_df2_forward(
                    &*self.descriptor as *const GdfDescriptor as *const c_void,
                    b as i32,
                    draft_k as i32,
                    stream.raw(),
                )
            };
            if rc != 0 {
                bail!("glimmer dflash2 warmup forward failed rc={rc}");
            }
            self.warmed_up = true;
            if !self.graphs_enabled {
                launched = true;
            }
        }
        if self.graphs_enabled {
            if !self.graphs.contains_key(&key) {
                // Every cublasLt bucket executed inside capture must be
                // prewarmed BEFORE StreamCaptureGuard::begin (host-side plan
                // build / heuristic query only outside capture).
                if self.descriptor.lt != 0 {
                    Self::prewarm_lt_buckets(target_weights, b, draft_k)?;
                }
                stream.sync().context("syncing before glimmer dflash2 graph capture")?;
                match Self::capture_graph(&self.descriptor, b, draft_k, stream) {
                    Ok(exec) => {
                        self.graphs.insert(key, exec);
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            b,
                            draft_k,
                            "glimmer dflash2 CUDA graph capture failed; falling back to eager launch"
                        );
                        self.graphs_enabled = false;
                    }
                }
            }
            if let Some(exec) = self.graphs.get(&key) {
                exec.launch(stream)
                    .with_context(|| format!("launching glimmer dflash2 graph b={b} k={draft_k}"))?;
                launched = true;
            }
        }
        if !launched {
            let rc = unsafe {
                barbatos_glimmer_df2_forward(
                    &*self.descriptor as *const GdfDescriptor as *const c_void,
                    b as i32,
                    draft_k as i32,
                    stream.raw(),
                )
            };
            if rc != 0 {
                bail!("glimmer dflash2 forward failed rc={rc}");
            }
        }

        let n = b * draft_k;
        let bytes = n * 4;
        {
            let dst = &mut self.ids_pinned.as_mut_slice()[..bytes];
            self.ids_dev
                .copy_range_to_host_async(0, dst, stream)
                .context("downloading glimmer dflash2 proposals")?;
        }
        stream.sync().context("syncing glimmer dflash2 proposal download")?;
        let raw = &self.ids_pinned.as_slice()[..bytes];
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let mut row = Vec::with_capacity(draft_k);
            for d in 0..draft_k {
                let off = (bi * draft_k + d) * 4;
                row.push(i32::from_le_bytes([
                    raw[off],
                    raw[off + 1],
                    raw[off + 2],
                    raw[off + 3],
                ]));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// Prewarm every cublasLt GEMM bucket `forward(b, draft_k)` executes:
    /// attention (q/k/v/o), MLP (gate/up/down) and the shared LM head.
    fn prewarm_lt_buckets(
        target_weights: &GlimmerWeights,
        b: usize,
        draft_k: usize,
    ) -> Result<()> {
        let Some(ctx) = target_weights.lt_ctx.as_ref() else {
            return Ok(());
        };
        let rows = b * DF2_BLOCK_SIZE;
        let out_rows = b * draft_k;
        let buckets = [
            (rows, DF2_Q_DIM, DF2_HIDDEN, false),
            (rows, DF2_KV_DIM, DF2_HIDDEN, false),
            (rows, DF2_HIDDEN, DF2_Q_DIM, true),
            (rows, DF2_INTERMEDIATE, DF2_HIDDEN, true),
            (rows, DF2_HIDDEN, DF2_INTERMEDIATE, true),
        ];
        for (r, out_dim, in_dim, out_bf16) in buckets {
            ctx.prewarm(r, out_dim, in_dim, out_bf16)
                .with_context(|| {
                    format!("prewarming glimmer dflash2 lt bucket ({r}, {out_dim}, {in_dim}, bf16={out_bf16})")
                })?;
        }
        if out_rows >= DF2_CUBLASLT_MIN_ROWS {
            let head_rows = if b == 4 && out_rows >= 5 && out_rows < 64 {
                64
            } else {
                out_rows
            };
            ctx.prewarm(head_rows, DF2_VOCAB, DF2_HIDDEN, true)
                .with_context(|| {
                    format!("prewarming glimmer dflash2 bf16 lm_head ({head_rows}, {DF2_VOCAB}, {DF2_HIDDEN})")
                })?;
        }
        // Prewarm BF16 Tensor Core GEMMs for the 10 conv projections and selector.
        ctx.prewarm_bf16(rows, DF2_CONV_PROJ_DIM, DF2_HIDDEN)
            .with_context(|| {
                format!("prewarming glimmer dflash2 bf16 conv proj ({rows}, {DF2_CONV_PROJ_DIM}, {DF2_HIDDEN})")
            })?;
        ctx.prewarm_bf16(out_rows, DF2_SELECTOR_RANK, DF2_HIDDEN)
            .with_context(|| {
                format!("prewarming glimmer dflash2 bf16 selector ({out_rows}, {DF2_SELECTOR_RANK}, {DF2_HIDDEN})")
            })?;
        Ok(())
    }

    fn capture_graph(
        descriptor: &GdfDescriptor,
        b: usize,
        draft_k: usize,
        stream: &CudaStream,
    ) -> Result<CudaGraphExec> {
        let guard = StreamCaptureGuard::begin(stream).context("begin glimmer dflash2 capture")?;
        let rc = unsafe {
            barbatos_glimmer_df2_forward(
                descriptor as *const GdfDescriptor as *const c_void,
                b as i32,
                draft_k as i32,
                stream.raw(),
            )
        };
        if rc != 0 {
            drop(guard);
            bail!("glimmer dflash2 forward during capture failed rc={rc}");
        }
        guard.finish().context("end glimmer dflash2 capture")
    }

    /// Roll the slot's committed context back to `new_pos` (keep `0..new_pos`).
    ///
    /// Pure logical rollback: no ring clears are needed because attention for
    /// anchor position `p <= new_pos` only reads context positions `< p`, and
    /// future commits overwrite the discarded ring cells before they can be
    /// read. Callers should pass `new_pos` as the slot's next `position`.
    pub fn rollback_slot(&mut self, slot: usize, new_pos: usize) -> Result<()> {
        self.validate_slot(slot)?;
        let old = self.slot_committed[slot];
        if new_pos > old {
            bail!(
                "glimmer dflash2 rollback_slot: new_pos {new_pos} > committed length {old} for slot {slot}"
            );
        }
        self.slot_committed[slot] = new_pos;
        Ok(())
    }

    /// Reset the slot's logical context to empty (next commit starts at 0).
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.validate_slot(slot)?;
        self.slot_committed[slot] = 0;
        Ok(())
    }

    /// Fast-path info: whether dense NVFP4 GEMM is enabled for this runtime.
    pub fn fast_gemm(&self) -> bool {
        self.descriptor.fast != 0
    }

    /// Reuse the drafter context ring of `src_slot`'s committed context
    /// `0..matched_len` for `dst_slot` (prefix reuse on admit).
    ///
    /// Returns `Ok(true)` when the destination ring is now logically synced at
    /// `matched_len` (and, for `src_slot != dst_slot`, every layer's K and V
    /// ring slice was D2D-copied). Returns `Ok(false)` when the source ring has
    /// wrapped past the SWA-2048 window at `matched_len`, or when the source
    /// ring's committed length trails `matched_len` (see [`df2_ring_intact`]);
    /// callers should still reuse the target KV prefix but must leave the
    /// destination marked unsynced for this turn.
    ///
    /// **Zero-copy self-reuse** (`src_slot == dst_slot`): when the ring entries
    /// are intact, only the logical committed length is updated — no bytes are
    /// copied and no GPU kernels are launched.
    pub fn copy_slot_ring_from(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        matched_len: usize,
        stream: &CudaStream,
    ) -> Result<bool> {
        self.validate_slot(src_slot)?;
        self.validate_slot(dst_slot)?;
        let src_committed = self.slot_committed[src_slot];
        // A donor whose drafter ring trails the matched KV prefix is a
        // drafter cache miss, not an error: tap commits are skipped or land
        // short for real turns (concurrent batches, verify-boundary tails,
        // chunks outside the ring window), while the target KV prefix stays
        // fully valid. df2_ring_intact already returns false for
        // matched_len > src_committed, so fall through and let the caller
        // take the Ok(false) path: reuse the KV prefix, reset the drafter
        // slot, and run this turn without speculation. (MOD-735: this bail
        // hard-failed admission for ordinary multi-turn sessions.)
        if matched_len == 0 {
            self.slot_committed[dst_slot] = 0;
            return Ok(true);
        }
        if !df2_ring_intact(src_committed, matched_len, DF2_RING_CAP, DF2_SLIDING_WINDOW) {
            return Ok(false);
        }
        if src_slot == dst_slot {
            self.slot_committed[dst_slot] = matched_len;
            return Ok(true);
        }
        let per_slot_bytes = DF2_RING_CAP * DF2_KV_DIM * std::mem::size_of::<u16>();
        let src_off = (src_slot as u64) * per_slot_bytes as u64;
        let dst_off = (dst_slot as u64) * per_slot_bytes as u64;
        for (l, ring) in self.rings.iter().enumerate() {
            for (name, buf) in [("keys", &ring.keys), ("values", &ring.values)] {
                let base = buf.device_addr();
                let rc = unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        (base + dst_off) as *mut c_void,
                        (base + src_off) as *const c_void,
                        per_slot_bytes,
                        stream.raw(),
                    )
                };
                check_rc(
                    &format!(
                        "barbatos_cuda_memcpy_d2d_async dflash2 ring layer {l} {name} slot {src_slot}->{dst_slot}"
                    ),
                    rc,
                )?;
            }
        }
        self.slot_committed[dst_slot] = matched_len;
        Ok(true)
    }

    /// Explicitly zero the slot's ring buffers (optional; not required for
    /// correctness because stale cells are overwritten by commits).
    pub fn clear_slot_ring(&mut self, slot: usize, stream: &CudaStream) -> Result<()> {
        self.validate_slot(slot)?;
        let rc = unsafe {
            barbatos_glimmer_df2_clear_cells(
                &*self.descriptor as *const GdfDescriptor as *const c_void,
                slot as i32,
                0,
                DF2_RING_CAP as i32,
                stream.raw(),
            )
        };
        if rc != 0 {
            bail!("glimmer dflash2 clear_slot_ring failed rc={rc}");
        }
        self.slot_committed[slot] = 0;
        Ok(())
    }

    /// Keep unused field warning-free while documenting live ownership.
    pub fn ring_count(&self) -> usize {
        self.rings.len()
    }
}

// Device buffers and the C descriptor are immutable/mutable under &mut self
// only; moving the runtime between host threads is safe while the bound target
// weights outlive it.
unsafe impl Send for GlimmerDflash2Runtime {}

impl Drop for GlimmerDflash2Runtime {
    fn drop(&mut self) {
        // graphs drop before device memory (declared first); nothing else to do.
    }
}

/// Validate and flatten multi-slot tap-commit segments
/// `(slot, pos_start, n_tokens, row0)` into contiguous `(src_rows, pairs)`
/// arrays for `barbatos_glimmer_df2_commit_indexed`.
pub fn pack_batched_commit_rows(
    segments: &[(usize, usize, usize, usize)],
    slot_committed: &[usize],
    max_slots: usize,
    tap_stride_rows: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    if tap_stride_rows == 0 {
        bail!("glimmer dflash2 batched commit: tap_stride_rows must be >= 1");
    }
    let mut seen_slots: Vec<usize> = Vec::with_capacity(segments.len());
    let mut total = 0usize;
    for &(slot, pos_start, n_tokens, row0) in segments {
        if slot >= max_slots || slot >= slot_committed.len() {
            bail!(
                "glimmer dflash2 batched commit: slot {slot} out of range (max_slots={max_slots})"
            );
        }
        if seen_slots.contains(&slot) {
            bail!("glimmer dflash2 batched commit: duplicate slot {slot}");
        }
        seen_slots.push(slot);
        if n_tokens == 0 {
            bail!("glimmer dflash2 batched commit: n_tokens must be >= 1 for slot {slot}");
        }
        if n_tokens > DF2_RING_CAP {
            bail!(
                "glimmer dflash2 batched commit: n_tokens {n_tokens} exceeds ring cap {DF2_RING_CAP}"
            );
        }
        if pos_start != slot_committed[slot] {
            bail!(
                "glimmer dflash2 batched commit: slot {slot} pos_start {pos_start} != committed length {}",
                slot_committed[slot]
            );
        }
        if pos_start
            .checked_add(n_tokens)
            .map_or(true, |e| e > 1_000_000_000)
        {
            bail!("glimmer dflash2 batched commit: position overflow for slot {slot}");
        }
        if row0.checked_add(n_tokens).map_or(true, |e| e > tap_stride_rows) {
            bail!(
                "glimmer dflash2 batched commit: rows {row0}+{n_tokens} out of {tap_stride_rows}"
            );
        }
        total = total
            .checked_add(n_tokens)
            .ok_or_else(|| anyhow!("glimmer dflash2 batched commit: total row overflow"))?;
    }
    let mut src_rows = Vec::with_capacity(total);
    let mut pairs = Vec::with_capacity(total * 2);
    for &(slot, pos_start, n_tokens, row0) in segments {
        for j in 0..n_tokens {
            src_rows.push((row0 + j) as i32);
            pairs.push(slot as i32);
            pairs.push((pos_start + j) as i32);
        }
    }
    Ok((src_rows, pairs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn ring_slots_are_capped_at_the_speculative_batch() {
        assert_eq!(ring_slots_for(256, 16), 16);
        assert_eq!(ring_slots_for(64, 16), 16);
        assert_eq!(ring_slots_for(8, 16), 8);
        assert_eq!(ring_slots_for(640, 32), 32);
        assert_eq!(ring_slots_for(640, 16), 16);
        // Never zero even for degenerate inputs.
        assert_eq!(ring_slots_for(0, 0), 1);
        // 16 rings = 16 * 5 layers * 4096 * 1024 * 4 B * 2 = 2.5 GiB.
        // BF16 context rings: 5 layers * 4096 cells * 1024 dims * 2 B * 2 (K,V) = 80 MiB/slot.
        let ring_bytes_per_slot = 5usize * DF2_RING_CAP * DF2_KV_DIM * 2 * 2;
        assert_eq!(ring_bytes_per_slot, 80 * 1024 * 1024);
        assert_eq!(ring_slots_for(256, 16) * ring_bytes_per_slot, 1280 * 1024 * 1024);
    }

    #[test]
    fn df2_ring_intact_exact_boundaries() {
        let cap = DF2_RING_CAP;
        let win = DF2_SLIDING_WINDOW;
        assert_eq!(cap, 4096);
        assert_eq!(win, 2048);
        // 4096 ring = 2048 SWA window + 2048 multi-turn headroom.
        assert!(df2_ring_intact(4096, 2048, cap, win));
        assert!(df2_ring_intact(28_486, 28_422, cap, win));
        assert!(!df2_ring_intact(4097, 2048, cap, win));
        assert!(!df2_ring_intact(6000, 3951, cap, win));
        assert!(df2_ring_intact(6000, 3952, cap, win));
        // Tight ring of exactly the SWA window (2048).
        assert!(df2_ring_intact(2048, 2048, 2048, win));
        assert!(df2_ring_intact(1000, 900, 2048, win));
        assert!(df2_ring_intact(2048, 2040, 2048, win));
        assert!(!df2_ring_intact(2049, 2048, 2048, win));
        assert!(!df2_ring_intact(2100, 2050, 2048, win));
        assert!(!df2_ring_intact(6000, 5970, 2048, win));
        assert!(df2_ring_intact(6000, 6000, 2048, win));
        assert!(!df2_ring_intact(6000, 5995, 2048, win));
        // Higher-capacity ring (e.g. 2304 = window + 256 headroom): any turn
        // whose matched prefix trails the committed length by <= 256 is intact.
        assert!(df2_ring_intact(2100, 2050, 2304, win));
        assert!(df2_ring_intact(2304, 2048, 2304, win));
        assert!(!df2_ring_intact(2305, 2048, 2304, win));
        assert!(!df2_ring_intact(2353, 2050, 2304, win));
        // Reuse beyond the source's committed length is never intact.
        assert!(!df2_ring_intact(100, 101, cap, win));
        assert!(!df2_ring_intact(0, 1, cap, win));
        // Degenerate capacities refuse.
        assert!(!df2_ring_intact(10, 10, 0, win));
    }

    #[test]
    fn policy() {
        for (b, k) in [(1, 15), (16, 4), (32, 3)] {
            assert_eq!(adaptive_draft_k(b, 0.9), k);
            assert_eq!(adaptive_draft_k(b, 0.6), k - 1)
        }
    }

    #[test]
    fn draft_k_b1_allows_12_to_15() {
        for rate in [0.25, 0.4, 0.5, 0.55, 0.8, 1.0] {
            let k = adaptive_draft_k(1, rate);
            assert!((12..=15).contains(&k), "b=1 rate={rate} -> k={k}");
        }
        assert_eq!(adaptive_draft_k(1, 0.9), 15);
        assert_eq!(adaptive_draft_k(1, 0.6), 14);
        assert_eq!(adaptive_draft_k(1, 0.5), 12);
        // BARBATOS_GLIMMER_DFLASH2_K caps it at <= 15; full range reachable.
        assert_eq!(adaptive_draft_k(1, 1.0).min(15), 15);
    }

    #[test]
    fn draft_k_b2_to_b4_allows_12_to_15_within_m64_tile() {
        for b in 2..=4 {
            for rate in [0.25, 0.4, 0.5, 0.55, 0.8, 1.0] {
                let k = adaptive_draft_k(b, rate);
                assert!((12..=15).contains(&k), "b={b} rate={rate} -> k={k}");
                assert!(b * (k + 1) <= 64, "b={b} k={k} exceeds M=64 tile");
            }
            assert_eq!(adaptive_draft_k(b, 0.9), 15);
            assert_eq!(adaptive_draft_k(b, 0.6), 14);
            assert_eq!(adaptive_draft_k(b, 0.4), 12);
        }
    }

    #[test]
    fn pack_batched_commit_rows_flattens_and_validates() {
        let committed = [100usize, 250, 42, 900];
        let segs = [
            (0usize, 100usize, 3usize, 0usize),
            (1, 250, 1, 13),
            (2, 42, 4, 26),
            (3, 900, 2, 39),
        ];
        let (rows, pairs) = pack_batched_commit_rows(&segs, &committed, 4, 64).unwrap();
        assert_eq!(rows, vec![0, 1, 2, 13, 26, 27, 28, 29, 39, 40]);
        assert_eq!(
            pairs,
            vec![
                0, 100, 0, 101, 0, 102, 1, 250, 2, 42, 2, 43, 2, 44, 2, 45, 3, 900, 3, 901
            ]
        );
        // Reject duplicate slot, misaligned pos_start, out-of-range rows.
        assert!(pack_batched_commit_rows(&[(0, 100, 1, 0), (0, 101, 1, 1)], &committed, 4, 64).is_err());
        assert!(pack_batched_commit_rows(&[(1, 249, 1, 0)], &committed, 4, 64).is_err());
        assert!(pack_batched_commit_rows(&[(2, 42, 5, 60)], &committed, 4, 64).is_err());
    }

    #[test]
    fn backoff() {
        for x in [0., 0.24, f64::NAN, 1.1] {
            assert_eq!(plan(16, x, 128), Some(0))
        }
    }

    #[test]
    fn budget() {
        for b in 1..=32 {
            for n in 0..=512 {
                assert_eq!(
                    plan(b, 1., n).map(|k| b * (k + 1) <= n),
                    (n >= b).then_some(true)
                )
            }
        }
    }

    #[test]
    fn invalid_batch() {
        assert_eq!(plan(0, 1., 4), None);
        assert_eq!(plan(33, 1., 512), None)
    }

    #[test]
    fn all_prefixes() {
        for k in 0..=15 {
            for i in 0..=k {
                let mut p = vec![1; k + 1];
                p[i] = 2;
                let v = greedy(&vec![1; k], &p).unwrap();
                assert_eq!(
                    v,
                    Verdict {
                        accepted: i,
                        pending: 2
                    }
                );
                assert_eq!(v.rollback(2047 + k + 1, k), Some(2048 + i))
            }
        }
    }

    #[test]
    fn rollback_guard() {
        let v = greedy(&[1], &[1, 2]).unwrap();
        assert_eq!(v.rollback(1, 1), None);
        assert_eq!(v.rollback(2, 0), None)
    }

    #[test]
    fn malformed() {
        assert!(greedy(&[1], &[1]).is_none());
        assert!(greedy(&[], &[202048]).is_none())
    }

    #[test]
    fn rejection() {
        assert_eq!(
            sampled(&[0], &[&[3., 1.]], &[&[1., 3.], &[1., 0.]], &[0.5, 0.]),
            Some(Verdict {
                accepted: 0,
                pending: 1
            })
        )
    }

    #[test]
    fn bonus() {
        assert_eq!(
            sampled(&[0], &[&[1., 0.]], &[&[1., 0.], &[1., 4.]], &[0.99, 0.5]),
            Some(Verdict {
                accepted: 1,
                pending: 1
            })
        )
    }

    #[test]
    fn zero_mass() {
        assert!(sampled(&[], &[], &[&[0.]], &[0.]).is_none());
        assert!(sampled(&[0], &[&[0., 1.]], &[&[1., 1.][..]; 2], &[0., 0.]).is_none())
    }

    #[test]
    fn deterministic_residual() {
        for (i, id) in [1, 2, 2, 2].iter().enumerate() {
            assert_eq!(
                sampled(
                    &[0],
                    &[&[1., 0., 0.]],
                    &[&[0., 1., 3.][..]; 2],
                    &[0., i as f64 / 4.]
                )
                .unwrap()
                .pending,
                *id
            )
        }
    }

    #[test]
    fn verify_greedy_exact() {
        // All accepted -> bonus appended.
        assert_eq!(verify_drafts_greedy(&[5, 6, 7], &[5, 6, 7, 8]), (vec![5, 6, 7, 8], 3));
        // Mismatch at index 1 -> corrected target token appended.
        assert_eq!(verify_drafts_greedy(&[5, 6, 7], &[5, 9, 7, 8]), (vec![5, 9], 1));
        // First mismatch.
        assert_eq!(verify_drafts_greedy(&[5, 6], &[4, 6, 7]), (vec![4], 0));
        // Empty drafts -> bonus target token only.
        assert_eq!(verify_drafts_greedy(&[], &[42]), (vec![42], 0));
        // Malformed shapes / token ids.
        assert_eq!(verify_drafts_greedy(&[1], &[1]), (vec![], 0));
        assert_eq!(verify_drafts_greedy(&[1], &[1, 202048]), (vec![], 0));
    }

    #[test]
    fn tensor_table_counts() {
        let table = expected_tensor_table().unwrap();
        assert_eq!(table.len(), DF2_TENSOR_COUNT);
        let scales: Vec<_> = table.iter().filter(|t| t.has_scale).collect();
        assert_eq!(scales.len(), DF2_NVFP4_SCALE_COUNT);
        let mut names: Vec<&str> = table.iter().map(|t| t.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), DF2_TENSOR_COUNT);
        let total: usize = table.iter().map(|t| t.bytes).sum();
        // Sum of tensor byte sizes; the packer aligns each tensor to 4096 B,
        // so the section is slightly larger (1,870,279,680 B).
        assert_eq!(total, 1_870_207_488);
        assert!(total <= 1_870_279_680);
    }

    /// Read every `*_scale_2` scalar from the real Meta safetensors header.
    fn read_safetensors_scale2(path: &Path) -> Result<BTreeMap<String, f32>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let mut lenb = [0u8; 8];
        f.read_exact(&mut lenb)?;
        let hdr_len = u64::from_le_bytes(lenb) as usize;
        let mut hdr = vec![0u8; hdr_len];
        f.read_exact(&mut hdr)?;
        let hdr: Value = serde_json::from_slice(&hdr)?;
        let base = 8u64 + hdr_len as u64;
        let obj = hdr
            .as_object()
            .ok_or_else(|| anyhow!("invalid safetensors header"))?;
        let mut out = BTreeMap::new();
        for (k, v) in obj {
            if !k.ends_with("weight_scale_2") || k == "__metadata__" {
                continue;
            }
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| anyhow!("{k}: missing data_offsets"))?;
            let start = offs[0]
                .as_u64()
                .ok_or_else(|| anyhow!("{k}: bad data_offsets"))?;
            f.seek(SeekFrom::Start(base + start))?;
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            out.insert(k.clone(), f32::from_le_bytes(b));
        }
        Ok(out)
    }

    #[test]
    #[ignore = "requires real DFlash-2 pack at /data/packs/Muse-Glimmer-1.5-30B-DFlash2-NVFP4.basalt"]
    fn real_pack_metadata_matches_glimmer_dflash2_weights() {
        let pack_path = Path::new(DF2_PACK_PATH);
        assert!(
            pack_path.exists(),
            "real DFlash-2 pack not found at {}",
            pack_path.display()
        );
        let pack = BasaltContainer::open(pack_path).expect("open real DFlash-2 basalt pack");
        assert_eq!(pack.tensor_count(), DF2_TENSOR_COUNT);

        let meta = glimmer_meta_json(&pack).expect("read meta json");
        let geom = parse_and_validate_dflash2_meta(&meta).expect("validate real pack meta");
        assert_eq!(geom.n_layers, 5);
        assert_eq!(geom.n_embd, 6656);
        assert_eq!(geom.n_ff, 19968);
        assert_eq!(geom.n_head, 32);
        assert_eq!(geom.n_head_kv, 8);
        assert_eq!(geom.head_dim, 128);
        assert_eq!(geom.block_size, 16);
        assert_eq!(geom.mask_token_id, 201818);
        assert_eq!(geom.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(geom.conv_kernel_size, 2);
        assert_eq!(geom.conv_group_size, 16);
        assert_eq!(geom.selector_rank, 256);
        assert_eq!(geom.selector_top_k, 16);

        // Every one of the 81 expected tensors exists in the container with the
        // exact type, shape and byte size, and the scales map has the exact 36
        // NVFP4 entries.
        let expected = expected_tensor_table().unwrap();
        let scales_map = glimmer_nvfp4_scales_from_meta(&meta).unwrap();
        assert_eq!(scales_map.len(), DF2_NVFP4_SCALE_COUNT);
        let meta_scales = meta["nvfp4_scales"].as_object().unwrap();
        let mut expected_scale_names = Vec::new();
        for exp in &expected {
            let spec = pack
                .tensor_meta(&exp.name)
                .unwrap_or_else(|| panic!("container missing tensor '{}'", exp.name));
            assert_eq!(spec.dtype_name, exp.dtype.type_name(), "{}", exp.name);
            let actual_shape: Vec<usize> = spec.shape.iter().map(|&x| x as usize).collect();
            assert_eq!(actual_shape, exp.shape, "{}", exp.name);
            assert_eq!(spec.bytes as usize, exp.bytes, "{}", exp.name);
            assert_eq!(spec.section, "weights", "{}", exp.name);
            assert_eq!(
                spec.type_id,
                match exp.dtype {
                    Dflash2Dtype::Nvfp4 => 40,
                    Dflash2Dtype::Bf16 => 30,
                },
                "{}",
                exp.name
            );
            if exp.has_scale {
                let raw = meta_scales
                    .get(&exp.name)
                    .unwrap_or_else(|| panic!("meta scale missing '{}'", exp.name))
                    .as_f64()
                    .unwrap();
                let expected_f32 = raw as f32;
                let loaded = scales_map[&exp.name];
                assert_eq!(
                    loaded.to_bits(),
                    expected_f32.to_bits(),
                    "scale mismatch for {}",
                    exp.name
                );
                assert!(loaded.is_finite() && loaded > 0.0, "{}", exp.name);
                expected_scale_names.push(exp.name.clone());
            }
        }
        assert_eq!(expected_scale_names.len(), DF2_NVFP4_SCALE_COUNT);
        let mut actual_scale_names: Vec<String> = meta_scales.keys().cloned().collect();
        actual_scale_names.sort();
        expected_scale_names.sort();
        assert_eq!(actual_scale_names, expected_scale_names);

        // Cross-check pack scales against the real Meta checkpoint's
        // weight_scale_2 scalars.
        let st_path = Path::new(
            "/data/models/Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors",
        );
        if st_path.exists() {
            let st = read_safetensors_scale2(st_path).unwrap();
            assert_eq!(st.len(), DF2_NVFP4_SCALE_COUNT);
            for name in &expected_scale_names {
                let key = format!("{name}_scale_2");
                let st_val = st
                    .get(&key)
                    .unwrap_or_else(|| panic!("safetensors missing {key}"));
                assert_eq!(
                    st_val.to_bits(),
                    scales_map[name].to_bits(),
                    "pack scale for {name} does not match checkpoint weight_scale_2"
                );
            }
        }
    }
}
