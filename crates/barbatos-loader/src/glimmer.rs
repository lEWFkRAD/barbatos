//! Muse Glimmer 1.5 30B (`arch = "muse_glimmer"`) metadata parsing.
//!
//! Mirrors CONTRACT.md Section 1: the BASALTMF v2 `meta.geometry` layout,
//! NVFP4 / MLP input scale maps, runtime ablation metadata, and the canonical
//! text tensor name list. Pure Rust over `serde_json` and `anyhow`; no CUDA.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use serde_json::Value;

/// Verified special token ids from the shipped `tokenizer.json` / `config.json`.
pub const GLIMMER_BOS_TOKEN_ID: i32 = 200_000;
pub const GLIMMER_EOS_TOKEN_ID: i32 = 200_001;
/// `<|eom|>` (end of message) — verified id 200007 in the shipped tokenizer.
pub const GLIMMER_EOM_TOKEN_ID: i32 = 200_007;
/// `<|eot|>` (end of turn) — verified id 200008 in the shipped tokenizer.
pub const GLIMMER_EOT_TOKEN_ID: i32 = 200_008;
pub const GLIMMER_PAD_TOKEN_ID: i32 = 200_018;

/// Text-model geometry for a Muse Glimmer 1.5 30B NVFP4 pack.
#[derive(Debug, Clone, PartialEq)]
pub struct GlimmerModelGeometry {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    /// Length `n_layers`; `true` on sliding-window attention layers (`l % 4 != 3`).
    pub swa_pattern: Vec<bool>,
    /// Length `n_layers`; RoPE theta per layer (`0.0` disables RoPE on global layers).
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
    /// `0` = none, `1` = OpenUncensored, `2` = mrfakename.
    pub ablation_rank: usize,
    pub ablation_recipe: String,
    /// Per-layer norms are stored already shifted (`1.0 + w`) as F32.
    pub norms_pre_shifted: bool,
    /// tensor name -> NVFP4 `w_global_scale` (`weight_scale_2`).
    pub nvfp4_scales: BTreeMap<String, f32>,
    /// tensor name -> calibrated static MLP input activation scale.
    pub mlp_input_scales: BTreeMap<String, f32>,
}

impl GlimmerModelGeometry {
    #[inline]
    pub fn is_swa(&self, layer: usize) -> bool {
        self.swa_pattern.get(layer).copied().unwrap_or(false)
    }

    #[inline]
    pub fn rope_theta(&self, layer: usize) -> f32 {
        self.layer_rope_theta.get(layer).copied().unwrap_or(0.0)
    }

    /// Number of sliding-window attention layers.
    pub fn num_swa_layers(&self) -> usize {
        self.swa_pattern.iter().filter(|&&s| s).count()
    }

    /// Number of global (full attention) layers.
    pub fn num_global_layers(&self) -> usize {
        self.swa_pattern.iter().filter(|&&s| !s).count()
    }

    /// Index among the SWA layers (`0..num_swa_layers`) when `layer` is SWA.
    pub fn swa_layer_idx(&self, layer: usize) -> Option<usize> {
        if layer >= self.swa_pattern.len() || !self.swa_pattern[layer] {
            return None;
        }
        Some(self.swa_pattern[..layer].iter().filter(|&&s| s).count())
    }

    /// Index among the global layers (`0..num_global_layers`) when `layer` is global.
    pub fn global_layer_idx(&self, layer: usize) -> Option<usize> {
        if layer >= self.swa_pattern.len() || self.swa_pattern[layer] {
            return None;
        }
        Some(self.swa_pattern[..layer].iter().filter(|&&s| !s).count())
    }

    /// Validate the geometry against the invariants assumed by the CUDA kernels.
    pub fn validate(&self) -> Result<()> {
        if self.n_layers == 0 {
            bail!("n_layers must be > 0");
        }
        if self.n_embd == 0 || self.n_ff == 0 || self.n_vocab == 0 {
            bail!(
                "invalid dimensions: n_embd={} n_ff={} n_vocab={}",
                self.n_embd,
                self.n_ff,
                self.n_vocab
            );
        }
        if self.n_head == 0 || self.n_head_kv == 0 || self.head_dim == 0 {
            bail!(
                "invalid attention dims: n_head={} n_head_kv={} head_dim={}",
                self.n_head,
                self.n_head_kv,
                self.head_dim
            );
        }
        if self.n_head % self.n_head_kv != 0 {
            bail!(
                "n_head {} is not divisible by n_head_kv {}",
                self.n_head,
                self.n_head_kv
            );
        }
        if self.sliding_window == 0 {
            bail!("sliding_window must be > 0");
        }
        if self.n_embd % 64 != 0 || self.n_ff % 64 != 0 {
            bail!(
                "NVFP4 inner dimensions must be multiples of 64 (n_embd={}, n_ff={})",
                self.n_embd,
                self.n_ff
            );
        }
        if self.swa_pattern.len() != self.n_layers {
            bail!(
                "swa_pattern length {} != n_layers {}",
                self.swa_pattern.len(),
                self.n_layers
            );
        }
        if self.layer_rope_theta.len() != self.n_layers {
            bail!(
                "layer_rope_theta length {} != n_layers {}",
                self.layer_rope_theta.len(),
                self.n_layers
            );
        }
        for (layer, (&swa, &theta)) in self
            .swa_pattern
            .iter()
            .zip(self.layer_rope_theta.iter())
            .enumerate()
        {
            if !theta.is_finite() || theta < 0.0 {
                bail!("layer_rope_theta[{layer}] = {theta} is not a finite non-negative float");
            }
            if swa != (theta > 0.0) {
                bail!(
                    "swa_pattern[{layer}] = {swa} disagrees with layer_rope_theta[{layer}] = {theta} (SWA layers have theta > 0; global layers have theta == 0)"
                );
            }
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            bail!("rms_norm_eps = {} must be finite and > 0", self.rms_norm_eps);
        }
        if !(self.post_norm_eps.is_finite() && self.post_norm_eps > 0.0) {
            bail!(
                "post_norm_eps = {} must be finite and > 0",
                self.post_norm_eps
            );
        }
        if !(self.qk_scale_factor.is_finite() && self.qk_scale_factor > 0.0) {
            bail!(
                "qk_scale_factor = {} must be finite and > 0",
                self.qk_scale_factor
            );
        }
        if !(self.output_multiplier.is_finite() && self.output_multiplier > 0.0) {
            bail!(
                "output_multiplier = {} must be finite and > 0",
                self.output_multiplier
            );
        }
        if !self.final_logit_softcapping.is_finite() || self.final_logit_softcapping < 0.0 {
            bail!(
                "final_logit_softcapping = {} must be finite and >= 0",
                self.final_logit_softcapping
            );
        }
        for (name, id) in [
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("eom_token_id", self.eom_token_id),
            ("pad_token_id", self.pad_token_id),
        ] {
            if id < 0 || id as usize >= self.n_vocab {
                bail!(
                    "{name} = {id} is out of vocab range 0..{}",
                    self.n_vocab
                );
            }
        }
        if self.bos_token_id == self.eos_token_id
            || self.bos_token_id == self.eom_token_id
            || self.bos_token_id == self.pad_token_id
            || self.eos_token_id == self.eom_token_id
            || self.eos_token_id == self.pad_token_id
            || self.eom_token_id == self.pad_token_id
        {
            bail!("bos/eos/eom/pad token ids must be distinct");
        }
        if self.ablation_rank > 2 {
            bail!("ablation_rank {} must be 0, 1, or 2", self.ablation_rank);
        }
        if self.ablation_rank > 0 && self.ablation_recipe.trim().is_empty() {
            bail!(
                "ablation_rank {} requires a non-empty ablation_recipe",
                self.ablation_rank
            );
        }
        if !self.norms_pre_shifted {
            bail!("norms_pre_shifted must be true (per-layer norms are stored as 1.0 + w)");
        }
        for (name, scale) in &self.nvfp4_scales {
            if !scale.is_finite() || *scale <= 0.0 {
                bail!("nvfp4_scales['{name}'] = {scale} must be finite and > 0");
            }
        }
        for (name, scale) in &self.mlp_input_scales {
            if !scale.is_finite() || *scale <= 0.0 {
                bail!("mlp_input_scales['{name}'] = {scale} must be finite and > 0");
            }
        }
        Ok(())
    }

    /// Canonical text tensor names stored in the pack's `weights` section.
    pub fn expected_text_tensor_names(&self) -> Vec<String> {
        let mut names = vec![
            "token_embd.weight".to_string(),
            "output_norm.weight".to_string(),
            "output.weight".to_string(),
        ];
        for layer in 0..self.n_layers {
            for suffix in [
                "attn_norm.weight",
                "post_attn_norm.weight",
                "ffn_norm.weight",
                "post_ffn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                names.push(format!("blk.{layer}.{suffix}"));
            }
            if self.ablation_rank > 0 {
                for suffix in [
                    "ablate_attn.v",
                    "ablate_attn.s",
                    "ablate_mlp.v",
                    "ablate_mlp.s",
                ] {
                    names.push(format!("blk.{layer}.{suffix}"));
                }
            }
        }
        names
    }
}

fn as_usize(v: &Value) -> Option<usize> {
    v.as_u64()
        .or_else(|| v.as_i64().filter(|x| *x >= 0).map(|x| x as u64))
        .and_then(|x| usize::try_from(x).ok())
}

fn as_f32(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn first_value<'a>(g: &'a Value, meta: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    for key in keys {
        // Support dotted keys (e.g. `attention.head_count`) as nested lookups.
        if let Some(v) = g.get(*key) {
            if !v.is_null() {
                return Some(v);
            }
        }
        if let Some((head, tail)) = key.split_once('.') {
            if let Some(v) = g.get(head).and_then(|o| o.get(tail)) {
                if !v.is_null() {
                    return Some(v);
                }
            }
        }
        if let Some(v) = meta.get(*key) {
            if !v.is_null() {
                return Some(v);
            }
        }
    }
    None
}

fn req_usize(g: &Value, meta: &Value, keys: &[&str], label: &str) -> Result<usize> {
    first_value(g, meta, keys)
        .and_then(as_usize)
        .ok_or_else(|| anyhow!("missing or invalid Muse-Glimmer geometry key '{label}'"))
}

fn opt_usize(g: &Value, meta: &Value, keys: &[&str], default: usize) -> Result<usize> {
    match first_value(g, meta, keys) {
        Some(v) => as_usize(v)
            .ok_or_else(|| anyhow!("invalid Muse-Glimmer geometry key '{keys:?}'")),
        None => Ok(default),
    }
}

fn opt_f32(g: &Value, meta: &Value, keys: &[&str], default: f32) -> Result<f32> {
    match first_value(g, meta, keys) {
        Some(v) => as_f32(v)
            .ok_or_else(|| anyhow!("invalid Muse-Glimmer geometry float key '{keys:?}'")),
        None => Ok(default),
    }
}

fn parse_scale_map(v: Option<&Value>, label: &str) -> Result<BTreeMap<String, f32>> {
    let mut out = BTreeMap::new();
    let Some(v) = v else {
        return Ok(out);
    };
    if v.is_null() {
        return Ok(out);
    }
    let obj = v
        .as_object()
        .ok_or_else(|| anyhow!("{label} must be a JSON object mapping tensor name -> f32"))?;
    for (name, val) in obj {
        let scale = as_f32(val)
            .ok_or_else(|| anyhow!("{label}['{name}'] is not a numeric scale"))?;
        out.insert(name.clone(), scale);
    }
    Ok(out)
}

/// Parse `meta.geometry` (or an HF `text_config` / `config.json` object) into a
/// validated [`GlimmerModelGeometry`].
pub fn parse_glimmer_geometry(meta: &Value) -> Result<GlimmerModelGeometry> {
    let g = meta
        .get("geometry")
        .filter(|v| v.is_object())
        .or_else(|| meta.get("text_config").filter(|v| v.is_object()))
        .unwrap_or(meta);
    if !g.is_object() {
        bail!("Muse-Glimmer metadata has no geometry object");
    }

    let n_layers = req_usize(
        g,
        meta,
        &["n_layers", "num_hidden_layers", "block_count"],
        "n_layers",
    )?;
    let n_embd = req_usize(
        g,
        meta,
        &["n_embd", "hidden_size", "embedding_length"],
        "n_embd",
    )?;
    let n_ff = req_usize(
        g,
        meta,
        &["n_ff", "intermediate_size", "feed_forward_length"],
        "n_ff",
    )?;
    let n_vocab = req_usize(g, meta, &["n_vocab", "vocab_size"], "n_vocab")?;
    let n_head = req_usize(
        g,
        meta,
        &[
            "n_head",
            "num_attention_heads",
            "attention.head_count",
        ],
        "n_head",
    )?;
    let n_head_kv = req_usize(
        g,
        meta,
        &[
            "n_head_kv",
            "num_key_value_heads",
            "attention.head_count_kv",
        ],
        "n_head_kv",
    )?;
    let head_dim = req_usize(
        g,
        meta,
        &["head_dim", "attention.key_length"],
        "head_dim",
    )?;
    let sliding_window = opt_usize(
        g,
        meta,
        &["sliding_window", "attention.sliding_window"],
        2048,
    )?;

    // SWA pattern: explicit `swa_pattern`, else `layer_types`, else `l % 4 != 3`.
    let swa_pattern: Vec<bool> = if let Some(arr) = first_value(g, meta, &["swa_pattern"]) {
        let arr = arr
            .as_array()
            .ok_or_else(|| anyhow!("swa_pattern must be a boolean array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let b = v
                .as_bool()
                .ok_or_else(|| anyhow!("swa_pattern[{i}] is not a boolean"))?;
            out.push(b);
        }
        out
    } else if let Some(arr) = first_value(g, meta, &["layer_types"]) {
        let arr = arr
            .as_array()
            .ok_or_else(|| anyhow!("layer_types must be an array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let s = v
                .as_str()
                .ok_or_else(|| anyhow!("layer_types[{i}] is not a string"))?;
            out.push(matches!(s, "sliding_attention" | "window_attention"));
        }
        out
    } else {
        (0..n_layers).map(|l| l % 4 != 3).collect()
    };

    let layer_rope_theta: Vec<f32> = if let Some(arr) = first_value(g, meta, &["layer_rope_theta"])
    {
        let arr = arr
            .as_array()
            .ok_or_else(|| anyhow!("layer_rope_theta must be a numeric array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            let x = as_f32(v).ok_or_else(|| {
                anyhow!("layer_rope_theta[{i}] is not a numeric value")
            })?;
            out.push(x);
        }
        out
    } else {
        let base_theta = first_value(g, meta, &["rope_parameters.rope_theta", "rope_theta"])
            .and_then(as_f32)
            .unwrap_or(500_000.0);
        (0..n_layers)
            .map(|l| {
                if swa_pattern.get(l).copied().unwrap_or(false) {
                    base_theta
                } else {
                    0.0
                }
            })
            .collect()
    };

    let rms_norm_eps = opt_f32(
        g,
        meta,
        &["rms_norm_eps", "attention.layer_norm_rms_epsilon"],
        1e-5,
    )?;
    let post_norm_eps = opt_f32(g, meta, &["post_norm_eps"], 1e-8)?;
    let qk_scale_factor = opt_f32(g, meta, &["qk_scale_factor"], 3.87)?;
    let output_multiplier = opt_f32(g, meta, &["output_multiplier"], 0.19611613513818404)?;
    let final_logit_softcapping =
        opt_f32(g, meta, &["final_logit_softcapping"], 20.0)?;

    let tok = |key: &str, default: i32| -> i32 {
        first_value(g, meta, &[key])
            .and_then(|v| v.as_i64())
            .map(|x| x as i32)
            .unwrap_or(default)
    };
    let bos_token_id = tok("bos_token_id", GLIMMER_BOS_TOKEN_ID);
    let eos_token_id = tok("eos_token_id", GLIMMER_EOS_TOKEN_ID);
    let eom_token_id = tok("eom_token_id", GLIMMER_EOM_TOKEN_ID);
    let pad_token_id = tok("pad_token_id", GLIMMER_PAD_TOKEN_ID);

    let ablation_rank = first_value(g, meta, &["ablation_rank"])
        .or_else(|| meta.get("ablation").and_then(|a| a.get("rank")))
        .and_then(as_usize)
        .unwrap_or(0);
    let ablation_recipe = first_value(g, meta, &["ablation_recipe"])
        .or_else(|| meta.get("ablation").and_then(|a| a.get("recipe")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let norms_pre_shifted = first_value(g, meta, &["norms_pre_shifted"])
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let nvfp4_scales = parse_scale_map(
        meta.get("nvfp4_scales")
            .filter(|v| v.is_object())
            .or_else(|| g.get("nvfp4_scales")),
        "nvfp4_scales",
    )?;
    let mlp_input_scales = parse_scale_map(
        meta.get("mlp_input_scales")
            .filter(|v| v.is_object())
            .or_else(|| g.get("mlp_input_scales")),
        "mlp_input_scales",
    )?;

    let geom = GlimmerModelGeometry {
        n_layers,
        n_embd,
        n_ff,
        n_vocab,
        n_head,
        n_head_kv,
        head_dim,
        sliding_window,
        swa_pattern,
        layer_rope_theta,
        rms_norm_eps,
        post_norm_eps,
        qk_scale_factor,
        output_multiplier,
        final_logit_softcapping,
        bos_token_id,
        eos_token_id,
        eom_token_id,
        pad_token_id,
        ablation_rank,
        ablation_recipe,
        norms_pre_shifted,
        nvfp4_scales,
        mlp_input_scales,
    };
    geom.validate()
        .map_err(|e| anyhow!("invalid Muse-Glimmer geometry: {e}"))?;
    Ok(geom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn full_meta() -> Value {
        json!({
            "geometry": {
                "n_layers": 52,
                "n_embd": 6656,
                "n_ff": 19968,
                "n_vocab": 202048,
                "n_head": 32,
                "n_head_kv": 2,
                "head_dim": 128,
                "sliding_window": 2048,
                "swa_pattern": (0..52).map(|l| l % 4 != 3).collect::<Vec<bool>>(),
                "layer_rope_theta": (0..52).map(|l| if l % 4 != 3 { 500000.0 } else { 0.0 }).collect::<Vec<f64>>(),
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "eom_token_id": 200007,
                "pad_token_id": 200018,
                "ablation_rank": 0,
                "ablation_recipe": "",
                "norms_pre_shifted": true
            },
            "nvfp4_scales": { "token_embd.weight": 0.5, "output.weight": 0.75 }
        })
    }

    #[test]
    fn parses_contract_geometry() {
        let g = parse_glimmer_geometry(&full_meta()).unwrap();
        assert_eq!(g.n_layers, 52);
        assert_eq!(g.n_embd, 6656);
        assert_eq!(g.n_ff, 19968);
        assert_eq!(g.n_vocab, 202048);
        assert_eq!(g.n_head, 32);
        assert_eq!(g.n_head_kv, 2);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.sliding_window, 2048);
        assert_eq!(g.num_swa_layers(), 39);
        assert_eq!(g.num_global_layers(), 13);
        assert!(g.is_swa(0));
        assert!(!g.is_swa(3));
        assert_eq!(g.rope_theta(0), 500000.0);
        assert_eq!(g.rope_theta(3), 0.0);
        assert_eq!(g.swa_layer_idx(0), Some(0));
        assert_eq!(g.swa_layer_idx(3), None);
        assert_eq!(g.global_layer_idx(3), Some(0));
        assert_eq!(g.global_layer_idx(7), Some(1));
        assert_eq!(g.global_layer_idx(4), None);
        assert_eq!(g.nvfp4_scales.len(), 2);
    }

    #[test]
    fn parses_real_config_json() {
        let path = "/data/models/Muse-Glimmer-1.5-30B-NVFP4/config.json";
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let cfg: Value = serde_json::from_str(&text).unwrap();
        let g = parse_glimmer_geometry(&cfg).unwrap();
        assert_eq!(g.n_layers, 52);
        assert_eq!(g.num_swa_layers(), 39);
        assert_eq!(g.num_global_layers(), 13);
        assert_eq!(g.layer_rope_theta[3], 0.0);
        assert_eq!(g.layer_rope_theta[51], 0.0);
        assert!((g.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((g.final_logit_softcapping - 20.0).abs() < 1e-6);
    }

    #[test]
    fn expected_tensor_names_counts_and_contents() {
        let mut g = parse_glimmer_geometry(&full_meta()).unwrap();
        let base = g.expected_text_tensor_names();
        assert_eq!(base.len(), 3 + 52 * 12);
        for n in [
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_norm.weight",
            "blk.0.post_attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.post_ffn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_gate.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.51.ffn_down.weight",
        ] {
            assert!(base.iter().any(|x| x == n), "missing {n}");
        }
        assert!(!base.iter().any(|x| x.contains("ablate")));
        g.ablation_rank = 2;
        g.ablation_recipe = "mrfakename_rank2".into();
        g.validate().unwrap();
        let with_ablate = g.expected_text_tensor_names();
        assert_eq!(with_ablate.len(), base.len() + 52 * 4);
        assert!(with_ablate.iter().any(|x| x == "blk.0.ablate_attn.v"));
        assert!(with_ablate.iter().any(|x| x == "blk.51.ablate_mlp.s"));
    }

    #[test]
    fn rejects_invalid_geometry() {
        let mut m = full_meta();
        m["geometry"]["n_layers"] = json!(0);
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["swa_pattern"] = json!([true, false]);
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["layer_rope_theta"] = json!(vec![500000.0; 52]);
        // all theta > 0 disagrees with SWA pattern that has 13 global layers
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["ablation_rank"] = json!(3);
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["ablation_rank"] = json!(1);
        m["geometry"]["ablation_recipe"] = json!("");
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["norms_pre_shifted"] = json!(false);
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["geometry"]["n_head"] = json!(31);
        assert!(parse_glimmer_geometry(&m).is_err());

        let mut m = full_meta();
        m["nvfp4_scales"]["output.weight"] = json!(0.0);
        assert!(parse_glimmer_geometry(&m).is_err());
    }
}
