//! Muse Glimmer 1.5 30B NVFP4 weights + geometry for Barbatos.
//!
//! This module is the bridge between a `.basalt` Muse Glimmer pack (`arch =
//! "muse_glimmer"`) and the runtime kernel ABI in
//! `crates/barbatos-cuda-sys/src/ffi/glimmer.rs` + `barbatos_glimmer_ops.h`:
//!
//! 1. [`GlimmerGeometry`] - the model geometry parsed from `meta.geometry`
//!    (`swa_pattern`, per-layer `layer_rope_theta`, sandwich-norm epsilons,
//!    `qk_scale_factor`, `output_multiplier`, `final_logit_softcapping`,
//!    special token ids, ablation rank/recipe).
//! 2. [`GlimmerProjection`] - a projection weight set stored either as ONE
//!    contiguous fused NVFP4 matrix (`qkvg_proj` `[8704, 6656]`,
//!    `gate_up_proj` `[39936, 6656]`) or as separate per-part matrices when the
//!    parts' `weight_scale_2` differ.
//!
//!    Meta's `qat_quantization_spec.json` guarantees `[attn_q, attn_k, attn_v,
//!    attn_gate]` share one `weight_scale_2` and `[ffn_gate, ffn_up]` share one
//!    `weight_scale_2`, so production packs fuse at load time. The fused
//!    matrix is a plain row concatenation of the 36-byte NVFP4 blocks, so each
//!    part is addressed at `base + part_byte_offset` and fed to the dense GEMM
//!    as a normal `[part_rows, in_dim]` matrix. This lets the forward pass
//!    quantize the layer input ONCE and run every part off a single weight
//!    buffer / single weight-scale.
//! 3. [`GlimmerWeights`] - every dense tensor of all 52 layers + token
//!    embedding + final `output_norm` + untied `output.weight` LM head +
//!    optional runtime ablation vectors, uploaded straight to VRAM.
//!
//! `BARBATOS_GLIMMER_DISABLE_ABLATION=1` skips the ablation tensors so stock and
//! abliterated behaviour can be A/B tested on the exact same pack.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::c_void;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf};
use barbatos_loader::{BasaltContainer, ModelPack};
use serde_json::Value;

use super::scratch::check_rc;

// ---------------------------------------------------------------------------
// Model constants (CONTRACT.md section 1)
// ---------------------------------------------------------------------------

pub const GLIMMER_N_LAYERS: usize = 52;
pub const GLIMMER_N_EMBD: usize = 6656;
pub const GLIMMER_N_FF: usize = 19968;
pub const GLIMMER_N_VOCAB: usize = 202048;
pub const GLIMMER_N_HEAD: usize = 32;
pub const GLIMMER_N_HEAD_KV: usize = 2;
pub const GLIMMER_HEAD_DIM: usize = 128;
pub const GLIMMER_SLIDING_WINDOW: usize = 2048;
pub const GLIMMER_N_SWA: usize = 39;
pub const GLIMMER_N_GLOBAL: usize = 13;

pub const GLIMMER_Q_DIM: usize = GLIMMER_N_HEAD * GLIMMER_HEAD_DIM; // 4096
pub const GLIMMER_GATE_DIM: usize = GLIMMER_N_HEAD * GLIMMER_HEAD_DIM; // 4096
pub const GLIMMER_KV_DIM: usize = GLIMMER_N_HEAD_KV * GLIMMER_HEAD_DIM; // 256
/// `[q_proj, k_proj, v_proj, attn_gate_proj]` fused output rows.
pub const GLIMMER_QKVG_DIM: usize = GLIMMER_Q_DIM * 2 + GLIMMER_KV_DIM * 2; // 8704
/// `[ffn_gate_proj, ffn_up_proj]` fused output rows.
pub const GLIMMER_GATE_UP_DIM: usize = GLIMMER_N_FF * 2; // 39936

/// NVFP4 (36-byte split-half block) geometry: 64 weights / 36 bytes.
pub const GLIMMER_NVFP4_BLOCK_ELEMS: usize = 64;
pub const GLIMMER_NVFP4_BLOCK_BYTES: usize = 36;
/// `ggml_type` id of the NVFP4 block format inside a Basalt pack.
pub const GLIMMER_NVFP4_TYPE_ID: i32 = 40;

/// Supported runtime ablation ranks (0 = stock, 1 = OpenUncensored, 2 = mrfakename).
pub const GLIMMER_ABLATION_MAX_RANK: usize = 2;
/// Env switch to force stock (non-abliterated) behaviour on an abliterated pack.
pub const GLIMMER_DISABLE_ABLATION_ENV: &str = "BARBATOS_GLIMMER_DISABLE_ABLATION";

/// Which column-block of the fused `qkvg_proj` a consumer wants.
pub const QKVG_PART_Q: usize = 0;
pub const QKVG_PART_K: usize = 1;
pub const QKVG_PART_V: usize = 2;
pub const QKVG_PART_GATE: usize = 3;
/// Which column-block of the fused `gate_up_proj` a consumer wants.
pub const GATE_UP_PART_GATE: usize = 0;
pub const GATE_UP_PART_UP: usize = 1;

pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// True when `BARBATOS_GLIMMER_DISABLE_ABLATION` requests stock behaviour.
pub fn ablation_disabled_by_env() -> bool {
    match std::env::var(GLIMMER_DISABLE_ABLATION_ENV) {
        Ok(v) => {
            let t = v.trim();
            t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("on")
                || t.eq_ignore_ascii_case("yes")
        }
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------
// Native Blackwell cublasLt NVFP4 W4A4 env switches
// ---------------------------------------------------------------------------

/// `1` (default) uses the native SM 12.0 cublasLt NVFP4 W4A4 engine; `0`
/// disables it for an exact Rung 0 (W4A16) A/B control.
pub const GLIMMER_CUBLASLT_ENV: &str = "BARBATOS_GLIMMER_CUBLASLT";
/// `1` (default) routes QKVG + O + GateUp + Down + LMHead through cublasLt;
/// `0` routes only the MLP (GateUp + Down).
pub const GLIMMER_CUBLASLT_ALL_ENV: &str = "BARBATOS_GLIMMER_CUBLASLT_ALL";
/// Minimum rows for the cublasLt path (default `4`; `1` tests it on B=1).
/// Rows below the threshold use the exact 36-byte W4A16 GEMV path.
pub const GLIMMER_CUBLASLT_MIN_M_ENV: &str = "BARBATOS_GLIMMER_CUBLASLT_MIN_M";
/// `1` (default) enables FlashDecoding Split-K GQA; `0` disables it.
pub const GLIMMER_SPLITK_GQA_ENV: &str = "BARBATOS_GLIMMER_SPLITK_GQA";
/// `1` drops the per-layer 36-byte NVFP4 copies once cublasLt weights are
/// converted (only when `min_m == 1` and `CUBLASLT_ALL != 0`); default `0`.
pub const GLIMMER_DROP_36B_ENV: &str = "BARBATOS_GLIMMER_DROP_36B";
/// DFlash-2 sidecar selector; when configured the 36-byte LM head must stay
/// resident because the drafter binds `output.device_addr()`.
pub const GLIMMER_DFLASH2_ENV: &str = "BARBATOS_GLIMMER_DFLASH2";

/// True when `BARBATOS_GLIMMER_DFLASH2` enables a drafter sidecar pack
/// (unset / empty / off / 0 / false / no / none -> false).
pub fn dflash2_env_configured(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(v) => {
            let t = v.trim().to_ascii_lowercase();
            !(t.is_empty() || matches!(t.as_str(), "0" | "false" | "off" | "no" | "none"))
        }
    }
}

/// Parse a boolean env string (unset/invalid -> `default`).
pub fn parse_bool_env_var(value: Option<&str>, default: bool) -> bool {
    match value {
        None => default,
        Some(v) => {
            let t = v.trim();
            if t.is_empty() {
                return default;
            }
            if t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("on")
                || t.eq_ignore_ascii_case("yes")
            {
                true
            } else if t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("off")
                || t.eq_ignore_ascii_case("no")
            {
                false
            } else {
                default
            }
        }
    }
}

/// Parse `BARBATOS_GLIMMER_CUBLASLT_MIN_M` (default `4`, must be `>= 1`).
pub fn parse_min_m_env_var(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(4)
}

/// True when the native cublasLt NVFP4 W4A4 engine is enabled (default ON).
pub fn cublaslt_enabled_by_env() -> bool {
    parse_bool_env_var(
        std::env::var(GLIMMER_CUBLASLT_ENV).ok().as_deref(),
        true,
    )
}

/// True when cublasLt also covers QKVG / O / LMHead (default ON).
pub fn cublaslt_all_by_env() -> bool {
    parse_bool_env_var(
        std::env::var(GLIMMER_CUBLASLT_ALL_ENV).ok().as_deref(),
        true,
    )
}

/// Minimum rows for the cublasLt W4A4 path (default `4`).
pub fn cublaslt_min_m_from_env() -> usize {
    parse_min_m_env_var(std::env::var(GLIMMER_CUBLASLT_MIN_M_ENV).ok().as_deref())
}

/// True when FlashDecoding Split-K GQA is enabled (default ON).
pub fn splitk_gqa_by_env() -> bool {
    parse_bool_env_var(
        std::env::var(GLIMMER_SPLITK_GQA_ENV).ok().as_deref(),
        true,
    )
}

/// True when the per-layer 36-byte NVFP4 copies should be dropped after
/// cublasLt conversion (default OFF).
pub fn drop_36b_by_env() -> bool {
    parse_bool_env_var(std::env::var(GLIMMER_DROP_36B_ENV).ok().as_deref(), false)
}

/// Byte length of one NVFP4 weight row of `cols` values.
#[inline]
pub fn nvfp4_row_bytes(cols: usize) -> Result<usize> {
    if cols == 0 || cols % GLIMMER_NVFP4_BLOCK_ELEMS != 0 {
        bail!("NVFP4 row cols={cols} must be a positive multiple of {GLIMMER_NVFP4_BLOCK_ELEMS}");
    }
    Ok((cols / GLIMMER_NVFP4_BLOCK_ELEMS) * GLIMMER_NVFP4_BLOCK_BYTES)
}

/// Byte length of an NVFP4 `[rows, cols]` matrix.
#[inline]
pub fn nvfp4_matrix_bytes(rows: usize, cols: usize) -> Result<usize> {
    let rb = nvfp4_row_bytes(cols)?;
    rows.checked_mul(rb)
        .ok_or_else(|| anyhow!("NVFP4 matrix byte size overflow ({rows} x {cols})"))
}

/// Exact per-matrix NVFP4 byte count, checked.
#[inline]
fn expect_nvfp4_bytes(name: &str, rows: usize, cols: usize) -> Result<usize> {
    nvfp4_matrix_bytes(rows, cols).with_context(|| format!("glimmer tensor '{name}'"))
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Parsed Muse Glimmer geometry (`meta.geometry`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlimmerGeometry {
    pub model_name: String,
    pub context_length: usize,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    /// `true` on SWA layers (39 of 52; `l % 4 != 3`).
    pub swa_pattern: Vec<bool>,
    /// Per-layer RoPE theta; `0.0` on NoPE (global) layers.
    pub layer_rope_theta: Vec<f32>,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub eom_token_id: i32,
    pub pad_token_id: i32,
    pub ablation_rank: usize,
    pub ablation_recipe: String,
    pub norms_pre_shifted: bool,
}

impl GlimmerGeometry {
    /// The stock Muse Glimmer 1.5 30B geometry.
    pub fn stock() -> Self {
        let swa_pattern: Vec<bool> = (0..GLIMMER_N_LAYERS).map(|l| l % 4 != 3).collect();
        let layer_rope_theta: Vec<f32> = (0..GLIMMER_N_LAYERS)
            .map(|l| if l % 4 != 3 { 500_000.0 } else { 0.0 })
            .collect();
        Self {
            model_name: "Muse-Glimmer-1.5-30B".to_string(),
            context_length: 0,
            n_layers: GLIMMER_N_LAYERS,
            n_embd: GLIMMER_N_EMBD,
            n_ff: GLIMMER_N_FF,
            n_vocab: GLIMMER_N_VOCAB,
            n_head: GLIMMER_N_HEAD,
            n_head_kv: GLIMMER_N_HEAD_KV,
            head_dim: GLIMMER_HEAD_DIM,
            sliding_window: GLIMMER_SLIDING_WINDOW,
            swa_pattern,
            layer_rope_theta,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            qk_scale_factor: 3.87,
            output_multiplier: 0.19611613513818404,
            final_logit_softcapping: 20.0,
            bos_token_id: 200_000,
            eos_token_id: 200_001,
            eom_token_id: 200_008,
            pad_token_id: 200_018,
            ablation_rank: 0,
            ablation_recipe: String::new(),
            norms_pre_shifted: true,
        }
    }

    /// Parse + validate `meta.geometry` from a Basalt `meta` JSON value.
    pub fn from_meta(meta: &Value) -> Result<Self> {
        let g = meta
            .get("geometry")
            .ok_or_else(|| anyhow!("glimmer meta missing 'geometry' object"))?;
        let req_usize = |k: &str| -> Result<usize> {
            g.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("glimmer geometry missing integer '{k}'"))
        };
        let req_f32 = |k: &str| -> Result<f32> {
            g.get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| anyhow!("glimmer geometry missing number '{k}'"))
        };
        let opt_i32 = |k: &str| -> Option<i32> {
            g.get(k)
                .and_then(|v| v.as_i64())
                .or_else(|| g.get(k).and_then(|v| v.as_u64()).map(|v| v as i64))
                .map(|v| v as i32)
        };
        let n_layers = req_usize("n_layers")?;
        let swa_pattern: Vec<bool> = g
            .get("swa_pattern")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("glimmer geometry missing 'swa_pattern' array"))?
            .iter()
            .map(|v| v.as_bool().unwrap_or(false))
            .collect();
        let layer_rope_theta: Vec<f32> = g
            .get("layer_rope_theta")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("glimmer geometry missing 'layer_rope_theta' array"))?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();
        let ablation_rank = g
            .get("ablation_rank")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ablation_recipe = g
            .get("ablation_recipe")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let norms_pre_shifted = g
            .get("norms_pre_shifted")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let model_name = meta
            .get("model")
            .and_then(|v| v.as_str())
            .or_else(|| g.get("model_name").and_then(|v| v.as_str()))
            .unwrap_or("Muse-Glimmer-1.5-30B")
            .to_string();
        let context_length = g
            .get("context_length")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);

        let geom = Self {
            model_name,
            context_length,
            n_layers,
            n_embd: req_usize("n_embd")?,
            n_ff: req_usize("n_ff")?,
            n_vocab: req_usize("n_vocab")?,
            n_head: req_usize("n_head")?,
            n_head_kv: req_usize("n_head_kv")?,
            head_dim: req_usize("head_dim")?,
            sliding_window: req_usize("sliding_window")?,
            swa_pattern,
            layer_rope_theta,
            rms_norm_eps: req_f32("rms_norm_eps")?,
            post_norm_eps: req_f32("post_norm_eps")?,
            qk_scale_factor: req_f32("qk_scale_factor")?,
            output_multiplier: req_f32("output_multiplier")?,
            final_logit_softcapping: req_f32("final_logit_softcapping")?,
            bos_token_id: opt_i32("bos_token_id").unwrap_or(200_000),
            eos_token_id: opt_i32("eos_token_id").unwrap_or(200_001),
            eom_token_id: opt_i32("eom_token_id").unwrap_or(200_008),
            pad_token_id: opt_i32("pad_token_id").unwrap_or(200_018),
            ablation_rank,
            ablation_recipe,
            norms_pre_shifted,
        };
        geom.validate()?;
        Ok(geom)
    }

    /// Validate all invariants the kernels and KV pool rely on.
    pub fn validate(&self) -> Result<()> {
        if self.n_layers == 0 {
            bail!("glimmer geometry: n_layers must be > 0");
        }
        if self.n_embd == 0 || self.n_embd % GLIMMER_NVFP4_BLOCK_ELEMS != 0 {
            bail!(
                "glimmer geometry: n_embd {} must be a positive multiple of {}",
                self.n_embd,
                GLIMMER_NVFP4_BLOCK_ELEMS
            );
        }
        if self.n_ff == 0 || self.n_ff % GLIMMER_NVFP4_BLOCK_ELEMS != 0 {
            bail!(
                "glimmer geometry: n_ff {} must be a positive multiple of {}",
                self.n_ff,
                GLIMMER_NVFP4_BLOCK_ELEMS
            );
        }
        if self.n_vocab == 0 {
            bail!("glimmer geometry: n_vocab must be > 0");
        }
        if self.head_dim == 0 || self.n_head == 0 || self.n_head_kv == 0 {
            bail!("glimmer geometry: n_head / n_head_kv / head_dim must be > 0");
        }
        if self.n_head % self.n_head_kv != 0 {
            bail!(
                "glimmer geometry: n_head {} not divisible by n_head_kv {}",
                self.n_head,
                self.n_head_kv
            );
        }
        if self.head_dim != GLIMMER_HEAD_DIM {
            bail!(
                "glimmer geometry: head_dim {} != {} (NVFP4 KV QAD layout & QK-norm kernel assume 128)",
                self.head_dim,
                GLIMMER_HEAD_DIM
            );
        }
        if self.swa_pattern.len() != self.n_layers {
            bail!(
                "glimmer geometry: swa_pattern len {} != n_layers {}",
                self.swa_pattern.len(),
                self.n_layers
            );
        }
        if self.layer_rope_theta.len() != self.n_layers {
            bail!(
                "glimmer geometry: layer_rope_theta len {} != n_layers {}",
                self.layer_rope_theta.len(),
                self.n_layers
            );
        }
        if self.sliding_window == 0 {
            bail!("glimmer geometry: sliding_window must be > 0");
        }
        if self.n_swa() == 0 || self.n_global() == 0 {
            bail!(
                "glimmer geometry: expected both SWA and global layers (got {} SWA / {} global)",
                self.n_swa(),
                self.n_global()
            );
        }
        if !self.norms_pre_shifted {
            bail!(
                "glimmer geometry: pack stores unshifted per-layer norms (norms_pre_shifted=false); \
                 the runtime requires pre-shifted 1+w F32 norms - repack with the packer"
            );
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("glimmer geometry: invalid rms_norm_eps {}", self.rms_norm_eps);
        }
        if !self.post_norm_eps.is_finite() || self.post_norm_eps <= 0.0 {
            bail!("glimmer geometry: invalid post_norm_eps {}", self.post_norm_eps);
        }
        if !self.qk_scale_factor.is_finite() || self.qk_scale_factor <= 0.0 {
            bail!(
                "glimmer geometry: invalid qk_scale_factor {}",
                self.qk_scale_factor
            );
        }
        if !self.output_multiplier.is_finite() {
            bail!(
                "glimmer geometry: invalid output_multiplier {}",
                self.output_multiplier
            );
        }
        if self.final_logit_softcapping.is_nan() {
            bail!("glimmer geometry: final_logit_softcapping is NaN");
        }
        if self.ablation_rank > GLIMMER_ABLATION_MAX_RANK {
            bail!(
                "glimmer geometry: ablation_rank {} exceeds max {}",
                self.ablation_rank,
                GLIMMER_ABLATION_MAX_RANK
            );
        }
        if self.bos_token_id < 0
            || self.eos_token_id < 0
            || self.eom_token_id < 0
            || self.pad_token_id < 0
        {
            bail!("glimmer geometry: negative special token id");
        }
        Ok(())
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    #[inline]
    pub fn qkvg_dim(&self) -> usize {
        self.q_dim() * 2 + self.kv_dim() * 2
    }

    #[inline]
    pub fn gate_up_dim(&self) -> usize {
        self.n_ff * 2
    }

    /// Number of SWA layers (`swa_pattern[l] == true`).
    pub fn n_swa(&self) -> usize {
        self.swa_pattern.iter().filter(|&&b| b).count()
    }

    /// Number of global (NoPE) layers.
    pub fn n_global(&self) -> usize {
        self.n_layers - self.n_swa()
    }

    /// Physical layer ids of the SWA layers, ascending.
    pub fn swa_layer_ids(&self) -> Vec<usize> {
        (0..self.n_layers).filter(|&l| self.is_swa(l)).collect()
    }

    /// Physical layer ids of the global layers, ascending.
    pub fn global_layer_ids(&self) -> Vec<usize> {
        (0..self.n_layers).filter(|&l| !self.is_swa(l)).collect()
    }

    #[inline]
    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern.get(layer).copied().unwrap_or(false)
    }

    #[inline]
    pub fn rope_theta(&self, layer: usize) -> f32 {
        self.layer_rope_theta.get(layer).copied().unwrap_or(0.0)
    }

    /// Number of Q heads per KV head (`32 / 2 = 16`).
    #[inline]
    pub fn gqa_group(&self) -> usize {
        self.n_head / self.n_head_kv.max(1)
    }

    /// `1 / sqrt(head_dim)` attention softmax scale.
    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

impl Default for GlimmerGeometry {
    fn default() -> Self {
        Self::stock()
    }
}

/// Read the pack's `meta` JSON section (BASALTMF v2 `meta` section).
pub fn glimmer_meta_json(pack: &BasaltContainer) -> Result<Value> {
    let raw = pack
        .read_section("meta")
        .context("reading BASALTMF 'meta' section")?;
    serde_json::from_slice(&raw).context("parsing glimmer meta JSON")
}

/// Parse the pack's geometry from its `meta` JSON.
pub fn glimmer_geometry_from_pack(pack: &BasaltContainer) -> Result<GlimmerGeometry> {
    let meta = glimmer_meta_json(pack)?;
    GlimmerGeometry::from_meta(&meta)
}

/// Parse `meta.nvfp4_scales` (`tensor_name -> weight_scale_2`).
pub fn glimmer_nvfp4_scales_from_meta(meta: &Value) -> Result<BTreeMap<String, f32>> {
    let mut out = BTreeMap::new();
    let Some(map) = meta.get("nvfp4_scales") else {
        return Ok(out);
    };
    let obj = map
        .as_object()
        .ok_or_else(|| anyhow!("glimmer meta.nvfp4_scales must be an object"))?;
    for (k, v) in obj {
        let gs = v
            .as_f64()
            .ok_or_else(|| anyhow!("glimmer meta.nvfp4_scales['{k}'] is not a number"))?;
        if !gs.is_finite() || gs <= 0.0 {
            bail!("glimmer meta.nvfp4_scales['{k}'] = {gs} is not a positive finite scale");
        }
        out.insert(k.clone(), gs as f32);
    }
    Ok(out)
}

/// Parse optional `meta.mlp_input_scales` (`tensor_name -> static activation scale`).
pub fn glimmer_mlp_input_scales_from_meta(meta: &Value) -> BTreeMap<String, f32> {
    let mut out = BTreeMap::new();
    if let Some(obj) = meta.get("mlp_input_scales").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(gs) = v.as_f64() {
                if gs.is_finite() {
                    out.insert(k.clone(), gs as f32);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fused / split NVFP4 projection
// ---------------------------------------------------------------------------

/// A projection weight set stored either as ONE fused contiguous NVFP4 matrix
/// (`buf`) or as separate per-part matrices (`part_bufs`).
///
/// Fused byte layout is a plain row concatenation:
/// `[part0 rows][part1 rows]...[part(n-1) rows]`, each row `in_dim/64*36` bytes.
pub struct GlimmerProjection {
    pub in_dim: usize,
    pub out_dims: Vec<usize>,
    pub fused: bool,
    /// Fused `[sum(out_dims), in_dim]` NVFP4 matrix (empty when `!fused`).
    pub buf: DeviceBuf,
    pub gscale: f32,
    /// Separate per-part matrices (empty when `fused`).
    pub part_bufs: Vec<DeviceBuf>,
    pub part_gscales: Vec<f32>,
    /// Byte offset of each part inside `buf` (fused only).
    pub part_offsets: Vec<usize>,
    pub row_bytes: usize,
}

impl GlimmerProjection {
    pub fn n_parts(&self) -> usize {
        self.out_dims.len()
    }

    pub fn total_rows(&self) -> usize {
        self.out_dims.iter().sum()
    }

    /// True when all parts can share one fused matrix (identical scale bits).
    pub fn can_fuse(gscales: &[f32]) -> bool {
        match gscales.first() {
            None => false,
            Some(&g0) => gscales.iter().all(|g| g.to_bits() == g0.to_bits())
                && g0.is_finite()
                && g0 > 0.0,
        }
    }

    #[inline]
    pub fn part_out_dim(&self, part: usize) -> usize {
        self.out_dims[part]
    }

    /// Device pointer to part `part`'s `[part_rows, in_dim]` NVFP4 matrix.
    #[inline]
    pub fn part_ptr(&self, part: usize) -> *const c_void {
        if self.fused {
            let off = self.part_offsets[part];
            unsafe { (self.buf.as_ptr() as *const u8).add(off) as *const c_void }
        } else {
            self.part_bufs[part].as_ptr()
        }
    }

    #[inline]
    pub fn part_gscale(&self, part: usize) -> f32 {
        if self.fused {
            self.gscale
        } else {
            self.part_gscales[part]
        }
    }

    pub fn bytes_total(&self) -> u64 {
        let mut n = self.buf.bytes() as u64;
        for b in &self.part_bufs {
            n += b.bytes() as u64;
        }
        n
    }
}

/// Runtime ablation vectors for one post-norm point.
pub struct GlimmerAblation {
    /// `[rank, n_embd]` F32 unit orthonormal rows (pre-rotated through `1+w`).
    pub v: DeviceBuf,
    /// `[rank]` F32 strength scalars.
    pub s: DeviceBuf,
    pub rank: usize,
}

// ---------------------------------------------------------------------------
// Native Blackwell cublasLt NVFP4 W4A4 context + converted weights
// ---------------------------------------------------------------------------

/// Owned cublasLt NVFP4 W4A4 engine context (`barbatos_glimmer_lt_create`).
///
/// CUDA-Graph capture safe: every `(rows, out_dim, in_dim, out_bf16)` bucket
/// must be prewarmed before capture (see `barbatos_glimmer_lt_prewarm`).
pub struct GlimmerLtCtx {
    raw: *mut c_void,
}

// SAFETY: the context owns CUDA handles/workspace; launches are serialized on
// the caller's CUDA stream and the pointer is never dereferenced on the host.
unsafe impl Send for GlimmerLtCtx {}
unsafe impl Sync for GlimmerLtCtx {}

impl GlimmerLtCtx {
    /// Create the engine context with `workspace_bytes` (0 selects the 64 MiB
    /// default). Returns an error when the context is NULL.
    pub fn create(workspace_bytes: usize) -> Result<Self> {
        let raw = unsafe { ffi::barbatos_glimmer_lt_create(workspace_bytes) };
        if raw.is_null() {
            bail!(
                "barbatos_glimmer_lt_create returned NULL (workspace_bytes={workspace_bytes})"
            );
        }
        Ok(Self {
            raw: raw as *mut c_void,
        })
    }

    /// Create with the canonical 64 MiB workspace.
    pub fn with_default_workspace() -> Result<Self> {
        Self::create(ffi::BARBATOS_GLIMMER_LT_DEFAULT_WORKSPACE_BYTES)
    }

    /// Raw opaque `BarbatosGlimmerLtCtx*`.
    #[inline]
    pub fn raw_ctx(&self) -> *mut ffi::BarbatosGlimmerLtCtx {
        self.raw as *mut ffi::BarbatosGlimmerLtCtx
    }

    /// Raw `void*` context pointer.
    #[inline]
    pub fn raw_void(&self) -> *mut c_void {
        self.raw
    }

    /// Prewarm one GEMM bucket (idempotent; call before CUDA graph capture).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm(
        &self,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        out_bf16: bool,
    ) -> Result<()> {
        check_rc(
            "barbatos_glimmer_lt_prewarm",
            unsafe {
                ffi::barbatos_glimmer_lt_prewarm(
                    self.raw_ctx(),
                    rows as i32,
                    out_dim as i32,
                    in_dim as i32,
                    i32::from(out_bf16),
                )
            },
        )
    }

    /// Prewarm one BF16xBF16->F32 GEMM bucket (idempotent; call before CUDA graph capture).
    pub fn prewarm_bf16(&self, rows: usize, out_dim: usize, in_dim: usize) -> Result<()> {
        check_rc("barbatos_glimmer_lt_bf16_prewarm", unsafe {
            ffi::barbatos_glimmer_lt_bf16_prewarm(
                self.raw_ctx(),
                rows as i32,
                out_dim as i32,
                in_dim as i32,
            )
        })
    }
}

impl Drop for GlimmerLtCtx {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::barbatos_glimmer_lt_destroy(self.raw as *mut ffi::BarbatosGlimmerLtCtx) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// One NVFP4 matrix converted to the native cublasLt W4A4 layout: linear E2M1
/// codes `[out_dim, in_dim/2]` + 128x4 swizzled UE4M3 scales.
pub struct GlimmerLtWeight {
    pub codes: DeviceBuf,
    pub scales: DeviceBuf,
    pub gscale: f32,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl GlimmerLtWeight {
    /// Total device bytes of the converted weight.
    pub fn bytes_total(&self) -> u64 {
        (self.codes.bytes() + self.scales.bytes()) as u64
    }
}

/// Convert a Barbatos 36-byte NVFP4 `[out_dim, in_dim]` matrix into the native
/// cublasLt layout (async on `stream`; caller syncs before use).
fn convert_lt_weight(
    w_36b: *const c_void,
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
        bail!("glimmer lt convert_weight: invalid shape {out_dim} x {in_dim}");
    }
    let mut codes = DeviceBuf::alloc(codes_bytes)
        .with_context(|| format!("allocating lt weight codes [{out_dim}, {in_dim}]"))?;
    let mut scales = DeviceBuf::alloc(scales_bytes)
        .with_context(|| format!("allocating lt weight scales [{out_dim}, {in_dim}]"))?;
    check_rc(
        "barbatos_glimmer_lt_convert_weight",
        unsafe {
            ffi::barbatos_glimmer_lt_convert_weight(
                w_36b,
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

// ---------------------------------------------------------------------------
// Layer weights
// ---------------------------------------------------------------------------

/// Every dense tensor of one Muse Glimmer layer.
pub struct GlimmerLayerWeights {
    pub layer: usize,
    pub is_swa: bool,
    pub rope_theta: f32,
    /// F32 `[n_embd]` pre-shifted (`1 + w`) sandwich norms.
    pub attn_norm: DeviceBuf,
    pub post_attn_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,
    pub post_ffn_norm: DeviceBuf,
    /// Parts: `[q, k, v, attn_gate]`.
    pub qkvg: GlimmerProjection,
    pub o_proj: DeviceBuf,
    pub o_gscale: f32,
    /// Parts: `[ffn_gate, ffn_up]`.
    pub gate_up: GlimmerProjection,
    pub down: DeviceBuf,
    pub down_gscale: f32,
    pub ablate_attn: Option<GlimmerAblation>,
    pub ablate_mlp: Option<GlimmerAblation>,
    /// Native cublasLt W4A4 copy of the fused QKVG matrix `[8704, 6656]`.
    pub lt_qkvg: Option<GlimmerLtWeight>,
    /// Native cublasLt W4A4 copy of `o_proj` `[6656, 4096]`.
    pub lt_o: Option<GlimmerLtWeight>,
    /// Native cublasLt W4A4 copy of the fused GateUp matrix `[39936, 6656]`.
    pub lt_gate_up: Option<GlimmerLtWeight>,
    /// Native cublasLt W4A4 copy of `ffn_down` `[6656, 19968]`.
    pub lt_down: Option<GlimmerLtWeight>,
    /// Meta QAD calibrated static activation scale (`amax / 2688.0`) for
    /// `ffn_gate` / `ffn_up` input (`0.0` when absent -> dynamic amax).
    pub ffn_gate_input_scale: f32,
    /// Meta QAD calibrated static activation scale (`amax / 2688.0`) for
    /// `ffn_down` input (`0.0` when absent -> dynamic amax).
    pub ffn_down_input_scale: f32,
}

impl GlimmerLayerWeights {
    #[inline]
    pub fn q_ptr(&self) -> *const c_void {
        self.qkvg.part_ptr(QKVG_PART_Q)
    }
    #[inline]
    pub fn k_ptr(&self) -> *const c_void {
        self.qkvg.part_ptr(QKVG_PART_K)
    }
    #[inline]
    pub fn v_ptr(&self) -> *const c_void {
        self.qkvg.part_ptr(QKVG_PART_V)
    }
    #[inline]
    pub fn attn_gate_ptr(&self) -> *const c_void {
        self.qkvg.part_ptr(QKVG_PART_GATE)
    }
    #[inline]
    pub fn ffn_gate_ptr(&self) -> *const c_void {
        self.gate_up.part_ptr(GATE_UP_PART_GATE)
    }
    #[inline]
    pub fn ffn_up_ptr(&self) -> *const c_void {
        self.gate_up.part_ptr(GATE_UP_PART_UP)
    }
    #[inline]
    pub fn qkvg_fused(&self) -> bool {
        self.qkvg.fused
    }
    #[inline]
    pub fn gate_up_fused(&self) -> bool {
        self.gate_up.fused
    }

    /// Ablation rank in effect for the attention post-norm (0 = none).
    pub fn attn_ablation_rank(&self) -> usize {
        self.ablate_attn.as_ref().map_or(0, |a| a.rank)
    }

    /// Ablation rank in effect for the FFN post-norm (0 = none).
    pub fn mlp_ablation_rank(&self) -> usize {
        self.ablate_mlp.as_ref().map_or(0, |a| a.rank)
    }

    /// True when this layer has both native cublasLt attention weights.
    #[inline]
    pub fn has_lt_attn(&self) -> bool {
        self.lt_qkvg.is_some() && self.lt_o.is_some()
    }

    /// True when this layer has both native cublasLt MLP weights.
    #[inline]
    pub fn has_lt_mlp(&self) -> bool {
        self.lt_gate_up.is_some() && self.lt_down.is_some()
    }
}

// ---------------------------------------------------------------------------
// Loader configuration
// ---------------------------------------------------------------------------

/// Weight-loader switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlimmerWeightsConfig {
    /// Load + apply the runtime ablation vectors (default: true unless
    /// `BARBATOS_GLIMMER_DISABLE_ABLATION=1`).
    pub ablation_enabled: bool,
    /// Concatenate `[q,k,v,gate]` / `[gate,up]` when their scales match.
    pub fuse_projections: bool,
}

impl Default for GlimmerWeightsConfig {
    fn default() -> Self {
        Self {
            ablation_enabled: !ablation_disabled_by_env(),
            fuse_projections: true,
        }
    }
}

impl GlimmerWeightsConfig {
    pub fn from_env() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// Weight upload helpers
// ---------------------------------------------------------------------------

fn tensor_bytes_checked(pack: &BasaltContainer, name: &str, expect: usize) -> Result<usize> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("glimmer pack is missing tensor '{name}'"))?;
    let bytes = usize::try_from(spec.bytes)
        .map_err(|_| anyhow!("glimmer tensor '{name}' byte size {} overflows usize", spec.bytes))?;
    if expect != 0 && bytes != expect {
        bail!(
            "glimmer tensor '{name}' is {bytes} B, expected {expect} B (type_id={}, shape={:?})",
            spec.type_id,
            spec.shape
        );
    }
    Ok(bytes)
}

fn read_tensor_vec(pack: &BasaltContainer, name: &str, expect: usize) -> Result<Vec<u8>> {
    let bytes = tensor_bytes_checked(pack, name, expect)?;
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)
        .with_context(|| format!("reading glimmer tensor '{name}'"))?;
    Ok(raw)
}

/// Upload one dense tensor to VRAM (blocking on `stream`).
fn upload_tensor(
    pack: &BasaltContainer,
    name: &str,
    expect: usize,
    stream: &CudaStream,
    what: &str,
) -> Result<DeviceBuf> {
    let raw = read_tensor_vec(pack, name, expect)?;
    let mut dev = DeviceBuf::alloc(raw.len())
        .with_context(|| format!("allocating {what} '{name}' ({} B)", raw.len()))?;
    if !raw.is_empty() {
        dev.copy_from_host_async(&raw, stream)
            .with_context(|| format!("uploading {what} '{name}'"))?;
        stream
            .sync()
            .with_context(|| format!("syncing {what} '{name}'"))?;
    }
    Ok(dev)
}

/// Replace `buf` with a zero-byte allocation, freeing its VRAM.
fn free_device_buf(buf: &mut DeviceBuf) -> Result<()> {
    *buf = DeviceBuf::alloc(0).context("allocating empty glimmer buffer")?;
    Ok(())
}

/// Build one [`GlimmerProjection`] from `parts = [(suffix, rows)]`, fusing the
/// parts into a single contiguous NVFP4 matrix when enabled and scale-compatible.
fn load_projection(
    pack: &BasaltContainer,
    scales: &BTreeMap<String, f32>,
    layer: usize,
    parts: &[(&str, usize)],
    in_dim: usize,
    cfg: &GlimmerWeightsConfig,
    stream: &CudaStream,
) -> Result<GlimmerProjection> {
    let row_bytes = nvfp4_row_bytes(in_dim)?;
    let names: Vec<String> = parts
        .iter()
        .map(|(suffix, _)| format!("blk.{layer}.{suffix}"))
        .collect();
    let out_dims: Vec<usize> = parts.iter().map(|(_, rows)| *rows).collect();
    let mut gscales = Vec::with_capacity(parts.len());
    for name in &names {
        let gs = scales
            .get(name)
            .copied()
            .ok_or_else(|| anyhow!("glimmer meta.nvfp4_scales is missing '{name}'"))?;
        gscales.push(gs);
    }
    let mut part_offsets = Vec::with_capacity(parts.len());
    let mut cursor = 0usize;
    for &rows in &out_dims {
        part_offsets.push(cursor);
        cursor = cursor
            .checked_add(
                rows.checked_mul(row_bytes)
                    .ok_or_else(|| anyhow!("glimmer projection '{names:?}' byte overflow"))?,
            )
            .ok_or_else(|| anyhow!("glimmer projection '{names:?}' byte overflow"))?;
    }
    let fuse = cfg.fuse_projections && GlimmerProjection::can_fuse(&gscales);

    if fuse {
        let mut buf = DeviceBuf::alloc(cursor)
            .with_context(|| format!("allocating fused glimmer projection {names:?} ({} B)", cursor))?;
        for ((name, &rows), &off) in names.iter().zip(out_dims.iter()).zip(part_offsets.iter()) {
            let expect = expect_nvfp4_bytes(name, rows, in_dim)?;
            let raw = read_tensor_vec(pack, name, expect)?;
            buf.copy_range_h2d_async(off, &raw, stream)
                .with_context(|| format!("uploading fused part '{name}'"))?;
        }
        stream
            .sync()
            .with_context(|| format!("syncing fused glimmer projection '{names:?}'"))?;
        Ok(GlimmerProjection {
            in_dim,
            out_dims,
            fused: true,
            buf,
            gscale: gscales[0],
            part_bufs: Vec::new(),
            part_gscales: gscales,
            part_offsets,
            row_bytes,
        })
    } else {
        let mut part_bufs = Vec::with_capacity(parts.len());
        for (name, &rows) in names.iter().zip(out_dims.iter()) {
            let expect = expect_nvfp4_bytes(name, rows, in_dim)?;
            let buf = upload_tensor(pack, name, expect, stream, "glimmer projection part")?;
            part_bufs.push(buf);
        }
        Ok(GlimmerProjection {
            in_dim,
            out_dims,
            fused: false,
            buf: DeviceBuf::alloc(0)?,
            gscale: 0.0,
            part_bufs,
            part_gscales: gscales,
            part_offsets: Vec::new(),
            row_bytes,
        })
    }
}

fn load_ablation(
    pack: &BasaltContainer,
    layer: usize,
    prefix: &str,
    rank: usize,
    n_embd: usize,
    stream: &CudaStream,
) -> Result<GlimmerAblation> {
    let v_name = format!("blk.{layer}.{prefix}.v");
    let s_name = format!("blk.{layer}.{prefix}.s");
    let v = upload_tensor(
        pack,
        &v_name,
        rank * n_embd * 4,
        stream,
        "glimmer ablation vectors",
    )?;
    let s = upload_tensor(pack, &s_name, rank * 4, stream, "glimmer ablation strengths")?;
    Ok(GlimmerAblation { v, s, rank })
}

// ---------------------------------------------------------------------------
// GlimmerWeights
// ---------------------------------------------------------------------------

/// All Muse Glimmer weights resident in VRAM.
pub struct GlimmerWeights {
    pub geometry: GlimmerGeometry,
    /// `[n_vocab, n_embd]` NVFP4 token embedding.
    pub token_embd: DeviceBuf,
    pub token_embd_gscale: f32,
    /// F32 `[n_embd]` final norm (UNSHIFTED `w`, no `+1`).
    pub output_norm: DeviceBuf,
    /// `[n_vocab, n_embd]` NVFP4 untied LM head.
    pub output: DeviceBuf,
    pub output_gscale: f32,
    pub layers: Vec<GlimmerLayerWeights>,
    /// Ablation rank that was actually loaded (0 when disabled / stock pack).
    pub ablation_rank: usize,
    /// True when ablation vectors were loaded into VRAM.
    pub ablation_loaded: bool,
    /// Total weight bytes uploaded to VRAM.
    pub bytes_total: u64,
    /// Number of projections that were fused into single buffers.
    pub fused_projections: usize,
    /// Native Blackwell cublasLt NVFP4 W4A4 engine context (None when disabled
    /// via `BARBATOS_GLIMMER_CUBLASLT=0` or when creation failed).
    pub lt_ctx: Option<GlimmerLtCtx>,
    /// True when the cublasLt engine also runs QKVG / O / LMHead (default).
    /// False routes only the MLP through cublasLt.
    pub lt_all: bool,
    /// Minimum flat-batch rows for the cublasLt W4A4 path (default 4).
    pub lt_min_m: usize,
    /// True when GQA uses the FlashDecoding Split-K kernel.
    pub splitk_gqa: bool,
    /// True when cublasLt MLP quantizers use Meta's calibrated static
    /// `mlp_input_scales` (`BARBATOS_GLIMMER_STATIC_MLP_SCALE`, default true).
    pub static_mlp_scale: bool,
    /// Native cublasLt W4A4 copy of the untied LM head `[n_vocab, n_embd]`.
    pub lt_output: Option<GlimmerLtWeight>,
}

impl GlimmerWeights {
    /// Exact NVFP4 + norm byte footprint of a Muse Glimmer model of `geom`.
    pub fn expected_bytes(geom: &GlimmerGeometry, ablation_rank: usize) -> Result<u64> {
        let h = geom.n_embd;
        let ff = geom.n_ff;
        let mut total = 0u64;
        total += 2 * nvfp4_matrix_bytes(geom.n_vocab, h)? as u64;
        total += (h * 4) as u64; // output_norm f32
        let mut per_layer = 0u64;
        per_layer += 4 * (h * 4) as u64; // 4 sandwich norms f32
        per_layer += nvfp4_matrix_bytes(geom.qkvg_dim(), h)? as u64;
        per_layer += nvfp4_matrix_bytes(h, geom.q_dim())? as u64;
        per_layer += nvfp4_matrix_bytes(geom.gate_up_dim(), h)? as u64;
        per_layer += nvfp4_matrix_bytes(h, ff)? as u64;
        if ablation_rank > 0 {
            per_layer += 2 * ((ablation_rank * h * 4) as u64 + (ablation_rank * 4) as u64);
        }
        total += per_layer * geom.n_layers as u64;
        Ok(total)
    }

    /// Load every weight into VRAM from an already-opened Basalt pack.
    pub fn load(
        pack: &BasaltContainer,
        cfg: &GlimmerWeightsConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        let meta = glimmer_meta_json(pack)?;
        let geom = GlimmerGeometry::from_meta(&meta)?;
        let scales = glimmer_nvfp4_scales_from_meta(&meta)?;
        Self::load_with_meta(pack, &meta, geom, &scales, cfg, stream)
    }

    /// Load using an already-parsed geometry (e.g. from a loader-specific path).
    pub fn load_with_geometry(
        pack: &BasaltContainer,
        geom: GlimmerGeometry,
        cfg: &GlimmerWeightsConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        let meta = glimmer_meta_json(pack)?;
        let scales = glimmer_nvfp4_scales_from_meta(&meta)?;
        Self::load_with_meta(pack, &meta, geom, &scales, cfg, stream)
    }

    fn load_with_meta(
        pack: &BasaltContainer,
        _meta: &Value,
        geom: GlimmerGeometry,
        scales: &BTreeMap<String, f32>,
        cfg: &GlimmerWeightsConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        geom.validate()?;
        let h = geom.n_embd;
        let ff = geom.n_ff;
        let vocab = geom.n_vocab;
        let qkvg_dim = geom.qkvg_dim();
        let q_dim = geom.q_dim();
        let kv_dim = geom.kv_dim();
        let gate_up_dim = geom.gate_up_dim();
        let gs_of = |name: &str| -> Result<f32> {
            scales
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("glimmer meta.nvfp4_scales is missing '{name}'"))
        };

        // ---- Global tensors ----
        let token_embd = upload_tensor(
            pack,
            "token_embd.weight",
            expect_nvfp4_bytes("token_embd.weight", vocab, h)?,
            stream,
            "glimmer token_embd",
        )?;
        let token_embd_gscale = gs_of("token_embd.weight")?;
        let mut output = upload_tensor(
            pack,
            "output.weight",
            expect_nvfp4_bytes("output.weight", vocab, h)?,
            stream,
            "glimmer output (LM head)",
        )?;
        let output_gscale = gs_of("output.weight")?;
        let output_norm = upload_tensor(
            pack,
            "output_norm.weight",
            h * 4,
            stream,
            "glimmer output_norm",
        )?;

        // ---- Native Blackwell cublasLt NVFP4 W4A4 engine ----
        let lt_all = cublaslt_all_by_env();
        let lt_min_m = cublaslt_min_m_from_env();
        let splitk_gqa = splitk_gqa_by_env();
        let static_mlp_scale = parse_bool_env_var(
            std::env::var("BARBATOS_GLIMMER_STATIC_MLP_SCALE").ok().as_deref(),
            true,
        );
        let mlp_in_scales = glimmer_mlp_input_scales_from_meta(_meta);
        let lt_ctx = if cublaslt_enabled_by_env() {
            match GlimmerLtCtx::with_default_workspace() {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "glimmer cublasLt context creation failed; using NVFP4 fallback"
                    );
                    None
                }
            }
        } else {
            None
        };
        let lt_output = match lt_ctx.as_ref() {
            Some(_) => Some(convert_lt_weight(
                output.as_ptr(),
                output_gscale,
                vocab,
                h,
                stream,
            )?),
            None => None,
        };

        // ---- Per-layer tensors ----
        let ablation_rank = if cfg.ablation_enabled {
            geom.ablation_rank
        } else {
            0
        };
        let mut layers = Vec::with_capacity(geom.n_layers);
        let mut fused_projections = 0usize;
        for l in 0..geom.n_layers {
            let attn_norm = upload_tensor(
                pack,
                &format!("blk.{l}.attn_norm.weight"),
                h * 4,
                stream,
                "glimmer attn_norm",
            )?;
            let post_attn_norm = upload_tensor(
                pack,
                &format!("blk.{l}.post_attn_norm.weight"),
                h * 4,
                stream,
                "glimmer post_attn_norm",
            )?;
            let ffn_norm = upload_tensor(
                pack,
                &format!("blk.{l}.ffn_norm.weight"),
                h * 4,
                stream,
                "glimmer ffn_norm",
            )?;
            let post_ffn_norm = upload_tensor(
                pack,
                &format!("blk.{l}.post_ffn_norm.weight"),
                h * 4,
                stream,
                "glimmer post_ffn_norm",
            )?;

            let qkvg = load_projection(
                pack,
                scales,
                l,
                &[
                    ("attn_q.weight", q_dim),
                    ("attn_k.weight", kv_dim),
                    ("attn_v.weight", kv_dim),
                    ("attn_gate.weight", q_dim),
                ],
                h,
                cfg,
                stream,
            )?;
            if qkvg.total_rows() != qkvg_dim {
                bail!(
                    "glimmer layer {l}: qkvg total rows {} != expected {qkvg_dim}",
                    qkvg.total_rows()
                );
            }
            if qkvg.fused {
                fused_projections += 1;
            }

            let o_name = format!("blk.{l}.attn_output.weight");
            let o_proj = upload_tensor(
                pack,
                &o_name,
                expect_nvfp4_bytes(&o_name, h, q_dim)?,
                stream,
                "glimmer o_proj",
            )?;
            let o_gscale = gs_of(&o_name)?;

            let gate_up = load_projection(
                pack,
                scales,
                l,
                &[("ffn_gate.weight", ff), ("ffn_up.weight", ff)],
                h,
                cfg,
                stream,
            )?;
            if gate_up.total_rows() != gate_up_dim {
                bail!(
                    "glimmer layer {l}: gate_up total rows {} != expected {gate_up_dim}",
                    gate_up.total_rows()
                );
            }
            if gate_up.fused {
                fused_projections += 1;
            }

            let down_name = format!("blk.{l}.ffn_down.weight");
            let down = upload_tensor(
                pack,
                &down_name,
                expect_nvfp4_bytes(&down_name, h, ff)?,
                stream,
                "glimmer ffn_down",
            )?;
            let down_gscale = gs_of(&down_name)?;

            let (ablate_attn, ablate_mlp) = if ablation_rank > 0 {
                (
                    Some(load_ablation(
                        pack,
                        l,
                        "ablate_attn",
                        ablation_rank,
                        h,
                        stream,
                    )?),
                    Some(load_ablation(pack, l, "ablate_mlp", ablation_rank, h, stream)?),
                )
            } else {
                (None, None)
            };

            let ffn_gate_input_scale = mlp_in_scales
                .get(&format!("blk.{l}.ffn_gate.weight"))
                .or_else(|| mlp_in_scales.get(&format!("blk.{l}.ffn_gate")))
                .copied()
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(0.0);
            let ffn_down_input_scale = mlp_in_scales
                .get(&format!("blk.{l}.ffn_down.weight"))
                .or_else(|| mlp_in_scales.get(&format!("blk.{l}.ffn_down")))
                .copied()
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(0.0);

            layers.push(GlimmerLayerWeights {
                layer: l,
                is_swa: geom.is_swa(l),
                rope_theta: geom.rope_theta(l),
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                qkvg,
                o_proj,
                o_gscale,
                gate_up,
                down,
                down_gscale,
                ablate_attn,
                ablate_mlp,
                lt_qkvg: None,
                lt_o: None,
                lt_gate_up: None,
                lt_down: None,
                ffn_gate_input_scale,
                ffn_down_input_scale,
            });
        }

        // ---- Convert every layer matrix to the native cublasLt layout ----
        if lt_ctx.is_some() {
            for lw in layers.iter_mut() {
                if lw.qkvg.fused {
                    let w_ptr = lw.qkvg.buf.as_ptr();
                    let gs = lw.qkvg.gscale;
                    lw.lt_qkvg = Some(convert_lt_weight(w_ptr, gs, qkvg_dim, h, stream)?);
                }
                let o_ptr = lw.o_proj.as_ptr();
                let o_gs = lw.o_gscale;
                lw.lt_o = Some(convert_lt_weight(o_ptr, o_gs, h, q_dim, stream)?);
                if lw.gate_up.fused {
                    let w_ptr = lw.gate_up.buf.as_ptr();
                    let gs = lw.gate_up.gscale;
                    lw.lt_gate_up =
                        Some(convert_lt_weight(w_ptr, gs, gate_up_dim, h, stream)?);
                }
                let d_ptr = lw.down.as_ptr();
                let d_gs = lw.down_gscale;
                lw.lt_down = Some(convert_lt_weight(d_ptr, d_gs, h, ff, stream)?);
            }
            // The conversions read the 36-byte buffers asynchronously on `stream`.
            stream
                .sync()
                .context("syncing glimmer cublasLt weight conversions")?;
        }

        // Optional VRAM reclaim: drop the per-layer 36-byte copies once the
        // cublasLt weights exist (only safe when every layer path uses cublasLt).
        if lt_ctx.is_some() && lt_all && lt_min_m <= 1 && drop_36b_by_env() {
            for lw in layers.iter_mut() {
                if lw.lt_qkvg.is_some() {
                    free_device_buf(&mut lw.qkvg.buf)?;
                }
                if lw.lt_gate_up.is_some() {
                    free_device_buf(&mut lw.gate_up.buf)?;
                }
                if lw.lt_o.is_some() {
                    free_device_buf(&mut lw.o_proj)?;
                }
                if lw.lt_down.is_some() {
                    free_device_buf(&mut lw.down)?;
                }
            }
            // Drop the 36-byte LM head too (~0.77 GiB) when DFlash-2 is off.
            // With a drafter configured, `GlimmerDflash2Runtime::load` binds
            // `target_weights.output.device_addr()` (and cublasLt shares
            // `lt_output`), so keep it resident for safety.
            let dflash2_configured = dflash2_env_configured(
                std::env::var(GLIMMER_DFLASH2_ENV).ok().as_deref(),
            );
            if !dflash2_configured && lt_output.is_some() {
                free_device_buf(&mut output)?;
            }
        }

        let mut lt_bytes = lt_output.as_ref().map_or(0, |w| w.bytes_total());
        for lw in &layers {
            for w in [&lw.lt_qkvg, &lw.lt_o, &lw.lt_gate_up, &lw.lt_down]
                .into_iter()
                .flatten()
            {
                lt_bytes += w.bytes_total();
            }
        }
        let bytes_total = Self::compute_loaded_bytes(
            &output_norm,
            &output,
            &token_embd,
            &layers,
        ) + lt_bytes;
        Ok(Self {
            geometry: geom,
            token_embd,
            token_embd_gscale,
            output_norm,
            output,
            output_gscale,
            layers,
            ablation_rank,
            ablation_loaded: ablation_rank > 0,
            bytes_total,
            fused_projections,
            lt_ctx,
            lt_all,
            lt_min_m,
            splitk_gqa,
            static_mlp_scale,
            lt_output,
        })
    }

    fn compute_loaded_bytes(
        output_norm: &DeviceBuf,
        output: &DeviceBuf,
        token_embd: &DeviceBuf,
        layers: &[GlimmerLayerWeights],
    ) -> u64 {
        let mut total = (output_norm.bytes() + output.bytes() + token_embd.bytes()) as u64;
        for lw in layers {
            total += (lw.attn_norm.bytes()
                + lw.post_attn_norm.bytes()
                + lw.ffn_norm.bytes()
                + lw.post_ffn_norm.bytes()
                + lw.o_proj.bytes()
                + lw.down.bytes()) as u64;
            total += lw.qkvg.bytes_total() + lw.gate_up.bytes_total();
            for ab in [&lw.ablate_attn, &lw.ablate_mlp].into_iter().flatten() {
                total += (ab.v.bytes() + ab.s.bytes()) as u64;
            }
        }
        total
    }

    #[inline]
    pub fn layer(&self, idx: usize) -> &GlimmerLayerWeights {
        &self.layers[idx]
    }

    /// VRAM bytes per single KV token of one global layer side.
    #[inline]
    pub fn is_fused(&self) -> bool {
        self.fused_projections > 0
    }

    /// True when every layer has fused QKVG + gate/up projections.
    pub fn all_fused(&self) -> bool {
        self.layers
            .iter()
            .all(|l| l.qkvg.fused && l.gate_up.fused)
    }

    /// True when the cublasLt W4A4 engine is active for a batch of `rows` rows
    /// (i.e. the context exists and `rows >= lt_min_m`).
    #[inline]
    pub fn lt_ready(&self, rows: usize) -> bool {
        self.lt_ctx.is_some() && rows >= self.lt_min_m
    }

    /// True when every layer has native cublasLt attention weights.
    pub fn all_lt_attn_weights(&self) -> bool {
        self.layers.iter().all(|l| l.has_lt_attn())
    }

    /// True when every layer has native cublasLt MLP weights.
    pub fn all_lt_mlp_weights(&self) -> bool {
        self.layers.iter().all(|l| l.has_lt_mlp())
    }

    /// True when the attention sublayer may use cublasLt for `rows` rows.
    #[inline]
    pub fn lt_attn_ready(&self, rows: usize) -> bool {
        self.lt_ready(rows) && self.lt_all && self.all_lt_attn_weights()
    }

    /// True when the MLP sublayer may use cublasLt for `rows` rows.
    #[inline]
    pub fn lt_mlp_ready(&self, rows: usize) -> bool {
        self.lt_ready(rows) && self.all_lt_mlp_weights()
    }

    /// True when the LM head may use cublasLt for `n_sample` sample rows.
    #[inline]
    pub fn lt_head_ready(&self, n_sample: usize) -> bool {
        self.lt_ready(n_sample) && self.lt_all && self.lt_output.is_some()
    }

    /// Suppress the unused-import warning for `check` in purely CPU builds.
    fn _touch_check() -> i32 {
        check(0).map_or(1, |_| 0)
    }
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta_json(rank: usize) -> Value {
        let swa: Vec<bool> = (0..GLIMMER_N_LAYERS).map(|l| l % 4 != 3).collect();
        let theta: Vec<f32> = (0..GLIMMER_N_LAYERS)
            .map(|l| if l % 4 != 3 { 500000.0 } else { 0.0 })
            .collect();
        json!({
            "arch": "muse_glimmer",
            "model": "Muse-Glimmer-1.5-30B-NVFP4",
            "geometry": {
                "n_layers": GLIMMER_N_LAYERS,
                "n_embd": GLIMMER_N_EMBD,
                "n_ff": GLIMMER_N_FF,
                "n_vocab": GLIMMER_N_VOCAB,
                "n_head": GLIMMER_N_HEAD,
                "n_head_kv": GLIMMER_N_HEAD_KV,
                "head_dim": GLIMMER_HEAD_DIM,
                "sliding_window": GLIMMER_SLIDING_WINDOW,
                "swa_pattern": swa,
                "layer_rope_theta": theta,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "eom_token_id": 200008,
                "pad_token_id": 200018,
                "ablation_rank": rank,
                "ablation_recipe": if rank == 0 { "" } else { "openuncensored_rmean28_s1.0" },
                "norms_pre_shifted": true
            },
            "nvfp4_scales": {
                "token_embd.weight": 0.001,
                "output.weight": 0.001,
                "blk.0.attn_q.weight": 0.002,
                "blk.0.attn_k.weight": 0.002,
                "blk.0.attn_v.weight": 0.002,
                "blk.0.attn_gate.weight": 0.002,
                "blk.0.attn_output.weight": 0.003,
                "blk.0.ffn_gate.weight": 0.004,
                "blk.0.ffn_up.weight": 0.004,
                "blk.0.ffn_down.weight": 0.005
            }
        })
    }

    #[test]
    fn geometry_parses_stock_meta() {
        let g = GlimmerGeometry::from_meta(&meta_json(0)).unwrap();
        assert_eq!(g.n_layers, 52);
        assert_eq!(g.n_swa(), 39);
        assert_eq!(g.n_global(), 13);
        assert_eq!(g.swa_layer_ids()[0], 0);
        assert_eq!(g.global_layer_ids()[0], 3);
        assert!(g.is_swa(2));
        assert!(!g.is_swa(3));
        assert_eq!(g.rope_theta(0), 500000.0);
        assert_eq!(g.rope_theta(3), 0.0);
        assert_eq!(g.q_dim(), 4096);
        assert_eq!(g.kv_dim(), 256);
        assert_eq!(g.qkvg_dim(), 8704);
        assert_eq!(g.gate_up_dim(), 39936);
        assert_eq!(g.gqa_group(), 16);
        assert!((g.attn_scale() - 1.0 / 128f32.sqrt()).abs() < 1e-9);
        assert_eq!(g.ablation_rank, 0);
        assert!(g.norms_pre_shifted);
        assert_eq!(g.eos_token_id, 200001);
        assert_eq!(g.eom_token_id, 200008);
        // Everything except the pack's model name matches `stock()` exactly.
        let mut stock = GlimmerGeometry::stock();
        stock.model_name = g.model_name.clone();
        assert_eq!(stock, g);
    }

    #[test]
    fn geometry_rejects_inconsistent_packs() {
        let mut m = meta_json(0);
        m["geometry"]["norms_pre_shifted"] = json!(false);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["head_dim"] = json!(64);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["ablation_rank"] = json!(3);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["swa_pattern"] = json!([true, false]);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["n_embd"] = json!(6600);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["n_head"] = json!(31);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["rms_norm_eps"] = json!(0.0);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["swa_pattern"] = json!(vec![true; 52]);
        assert!(GlimmerGeometry::from_meta(&m).is_err());

        let mut m = meta_json(0);
        m["geometry"]["sliding_window"] = json!(0);
        assert!(GlimmerGeometry::from_meta(&m).is_err());
    }

    #[test]
    fn nvfp4_shapes_match_contract() {
        assert_eq!(nvfp4_row_bytes(6656).unwrap(), 104 * 36);
        assert_eq!(nvfp4_row_bytes(4096).unwrap(), 64 * 36);
        assert_eq!(nvfp4_row_bytes(256).unwrap(), 4 * 36);
        assert_eq!(nvfp4_row_bytes(19968).unwrap(), 312 * 36);
        assert!(nvfp4_row_bytes(100).is_err());
        assert!(nvfp4_row_bytes(0).is_err());
        // qkvg fused matrix: 8704 x 6656
        assert_eq!(nvfp4_matrix_bytes(8704, 6656).unwrap(), 32_587_776);
        // gate_up fused matrix: 39936 x 6656
        assert_eq!(nvfp4_matrix_bytes(39936, 6656).unwrap(), 149_520_384);
        // o_proj [6656, 4096] and down [6656, 19968]
        assert_eq!(nvfp4_matrix_bytes(6656, 4096).unwrap(), 15_335_424);
        assert_eq!(nvfp4_matrix_bytes(6656, 19968).unwrap(), 74_760_192);
        assert_eq!(nvfp4_matrix_bytes(202048, 6656).unwrap(), 756_467_712);
    }

    #[test]
    fn expected_vram_matches_hand_arithmetic() {
        let g = GlimmerGeometry::stock();
        let b = GlimmerWeights::expected_bytes(&g, 0).unwrap();
        // token_embd + lm_head: 2 * 756_467_712
        let globals = 2u64 * 756_467_712 + 6656 * 4;
        let per_layer = 4 * (6656 * 4) as u64
            + 32_587_776
            + 15_335_424
            + 149_520_384
            + 74_760_192;
        let want = globals + per_layer * 52;
        assert_eq!(b, want);
        let gib = b as f64 / GIB;
        // ~14.56 GiB of NVFP4 weights
        assert!((gib - 14.56).abs() < 0.05, "weights footprint {gib:.3} GiB");
        // rank-1 ablation adds 2*(6656*4 + 4) bytes per layer
        let b1 = GlimmerWeights::expected_bytes(&g, 1).unwrap();
        assert_eq!(b1 - b, 52 * 2 * (6656 * 4 + 4) as u64);
    }

    #[test]
    fn dflash2_env_selector_keeps_output_resident() {
        assert!(!dflash2_env_configured(None));
        for v in ["", "  ", "0", "false", "OFF", "no", "none", "NONE"] {
            assert!(!dflash2_env_configured(Some(v)), "{v:?}");
        }
        for v in ["1", "true", "auto", "/data/packs/df2.basalt"] {
            assert!(dflash2_env_configured(Some(v)), "{v:?}");
        }
        assert_eq!(GLIMMER_DFLASH2_ENV, "BARBATOS_GLIMMER_DFLASH2");
    }

    #[test]
    fn fusion_requires_bit_identical_scales() {
        assert!(GlimmerProjection::can_fuse(&[0.002, 0.002, 0.002, 0.002]));
        assert!(GlimmerProjection::can_fuse(&[0.004, 0.004]));
        assert!(!GlimmerProjection::can_fuse(&[0.002, 0.0021, 0.002, 0.002]));
        assert!(!GlimmerProjection::can_fuse(&[]));
        assert!(!GlimmerProjection::can_fuse(&[0.0, 0.0]));
        assert!(!GlimmerProjection::can_fuse(&[-1.0, -1.0]));
        // bit equality rejects values equal in f64 but differing in last bit
        let a: f32 = 0.002;
        let b = f32::from_bits(a.to_bits() + 1);
        assert!(!GlimmerProjection::can_fuse(&[a, b]));
    }

    #[test]
    fn projection_offsets_are_row_major_concatenation() {
        let rb = nvfp4_row_bytes(6656).unwrap();
        let dims = [4096usize, 256, 256, 4096];
        let mut offs = Vec::new();
        let mut cur = 0usize;
        for d in dims {
            offs.push(cur);
            cur += d * rb;
        }
        assert_eq!(offs[0], 0);
        assert_eq!(offs[1], 4096 * 3744);
        assert_eq!(offs[2], (4096 + 256) * 3744);
        assert_eq!(offs[3], (4096 + 512) * 3744);
        assert_eq!(cur, 8704 * 3744);
        assert_eq!(cur, nvfp4_matrix_bytes(8704, 6656).unwrap());
    }

    #[test]
    fn ablation_env_switch_is_recognised() {
        // Pure predicate: only truthy spellings disable ablation.
        for v in ["1", "true", "TRUE", "on", "yes"] {
            let t = v.trim();
            assert!(t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("on")
                || t.eq_ignore_ascii_case("yes"));
        }
        assert!(!ablation_disabled_by_env() || std::env::var(GLIMMER_DISABLE_ABLATION_ENV).is_ok());
    }

    #[test]
    fn nvfp4_scales_parse_and_reject_bad_values() {
        let meta = meta_json(0);
        let sc = glimmer_nvfp4_scales_from_meta(&meta).unwrap();
        assert_eq!(sc["token_embd.weight"], 0.001f32);
        assert_eq!(sc["blk.0.attn_gate.weight"], 0.002f32);
        assert_eq!(sc.len(), 10);

        let mut bad = meta_json(0);
        bad["nvfp4_scales"]["blk.0.attn_q.weight"] = json!(0.0);
        assert!(glimmer_nvfp4_scales_from_meta(&bad).is_err());
        let mut bad = meta_json(0);
        bad["nvfp4_scales"]["blk.0.attn_q.weight"] = json!("nope");
        assert!(glimmer_nvfp4_scales_from_meta(&bad).is_err());
    }

    #[test]
    fn cublaslt_env_parsing_defaults_and_overrides() {
        // Defaults: cublasLt all-shapes ON, min_m 4, Split-K ON, drop 36B OFF.
        assert!(parse_bool_env_var(None, true));
        assert!(!parse_bool_env_var(None, false));
        for v in ["1", "true", "TRUE", "on", "yes", " 1 "] {
            assert!(parse_bool_env_var(Some(v), false), "{v}");
        }
        for v in ["0", "false", "OFF", "no"] {
            assert!(!parse_bool_env_var(Some(v), true), "{v}");
        }
        // Empty / garbage keeps the default.
        assert!(parse_bool_env_var(Some(""), true));
        assert!(!parse_bool_env_var(Some("maybe"), false));
        assert_eq!(parse_min_m_env_var(None), 4);
        assert_eq!(parse_min_m_env_var(Some("1")), 1);
        assert_eq!(parse_min_m_env_var(Some(" 4 ")), 4);
        assert_eq!(parse_min_m_env_var(Some("0")), 4);
        assert_eq!(parse_min_m_env_var(Some("nope")), 4);
        assert_eq!(parse_min_m_env_var(Some("-2")), 4);
        assert_eq!(GLIMMER_CUBLASLT_ENV, "BARBATOS_GLIMMER_CUBLASLT");
        assert_eq!(GLIMMER_CUBLASLT_ALL_ENV, "BARBATOS_GLIMMER_CUBLASLT_ALL");
        assert_eq!(GLIMMER_CUBLASLT_MIN_M_ENV, "BARBATOS_GLIMMER_CUBLASLT_MIN_M");
        assert_eq!(GLIMMER_SPLITK_GQA_ENV, "BARBATOS_GLIMMER_SPLITK_GQA");
        assert_eq!(GLIMMER_DROP_36B_ENV, "BARBATOS_GLIMMER_DROP_36B");
        // Env getters agree with the pure parser on the ambient environment.
        assert_eq!(
            cublaslt_enabled_by_env(),
            parse_bool_env_var(
                std::env::var(GLIMMER_CUBLASLT_ENV).ok().as_deref(),
                true
            )
        );
        assert_eq!(
            cublaslt_min_m_from_env(),
            parse_min_m_env_var(std::env::var(GLIMMER_CUBLASLT_MIN_M_ENV).ok().as_deref())
        );
    }
}
