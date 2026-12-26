//! DeepSeek-V4.1 (`arch = "deepseek41"`) BASALTMF v2 metadata parsing,
//! expert-layout decoding (v5/v7/v8), Engram table spec, optional DSpark
//! section, and the prefix-safe Engram n-gram hash.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use serde_json::Value;

use crate::basalt_mf::SectionEntry;
use crate::traits::{
    DeepSeek41ModelGeometry, DsparkExpertStageSpec, DsparkNvfp4Spec, DsparkSpec, EngramTableSpec,
    ExpertBlobDesc, ExpertLayerSpec,
};

/// GGML block geometry `(values_per_block, bytes_per_block)` for the type ids
/// used by DeepSeek-V4.1 packs. Type 43 is treated as the 256-value Engram
/// MXFP8 row type used by the packer (32 values -> 33 bytes).
pub fn ggml_block_geometry(type_id: i32) -> Option<(u64, u64)> {
    Some(match type_id {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        42 => (64, 18),   // Q2_0
        43 => (32, 33),   // MXFP8 (packer Engram row type)
        44 => (1, 1),     // F8_E4M3
        46 => (128, 132), // MXFP8 (GGUF native)
        _ => return None,
    })
}

/// Bytes for `elements` values of a GGML type when the element count is a whole
/// number of blocks.
pub fn ggml_type_bytes(type_id: i32, elements: u64) -> Option<u64> {
    let (v, b) = ggml_block_geometry(type_id)?;
    if v == 0 || !elements.is_multiple_of(v) {
        None
    } else {
        Some(elements / v * b)
    }
}

pub fn engram_type_name(type_id: i32) -> Option<&'static str> {
    Some(match type_id {
        20 => "IQ4_NL",
        13 => "Q5_K",
        14 => "Q6_K",
        39 => "MXFP4",
        43 => "MXFP8",
        _ => return None,
    })
}

pub fn engram_type_id_from_name(name: &str) -> Option<i32> {
    Some(match name {
        "IQ4_NL" => 20,
        "Q5_K" => 13,
        "Q6_K" => 14,
        "MXFP4" => 39,
        "MXFP8" => 43,
        _ => return None,
    })
}

/// Row bytes for an Engram row of `row_values` values (256 for DSv4.1).
pub fn engram_row_bytes(type_id: i32, row_values: u32) -> Option<u32> {
    if !matches!(type_id, 20 | 13 | 14 | 39 | 43) {
        return None;
    }
    let (v, b) = ggml_block_geometry(type_id)?;
    let rv = row_values as u64;
    if rv == 0 || !rv.is_multiple_of(v) {
        return None;
    }
    u32::try_from(rv / v * b).ok()
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().filter(|x| *x >= 0).map(|x| x as u64))
}

fn as_usize(v: &Value) -> Option<usize> {
    as_u64(v).and_then(|x| usize::try_from(x).ok())
}

fn as_u64_vec(v: &Value) -> Option<Vec<u64>> {
    let arr = v.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        out.push(as_u64(x)?);
    }
    Some(out)
}

fn as_usize_vec(v: &Value) -> Option<Vec<usize>> {
    let arr = v.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        out.push(as_usize(x)?);
    }
    Some(out)
}

fn as_u8_vec(v: &Value) -> Option<Vec<u8>> {
    let arr = v.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let n = as_u64(x)?;
        if n > u8::MAX as u64 {
            return None;
        }
        out.push(n as u8);
    }
    Some(out)
}

fn as_f32(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

/// Look a DeepSeek-V4.1 geometry key up in `meta.geometry` first (stripped key),
/// then in `gguf_kv` under the `deepseek41.` prefix (and finally the bare key).
fn geometry_value<'a>(
    meta: &'a Value,
    kv: &'a serde_json::Map<String, Value>,
    key: &str,
) -> Option<&'a Value> {
    if let Some(v) = meta.get("geometry").and_then(|g| g.get(key)) {
        return Some(v);
    }
    let prefixed = format!("deepseek41.{key}");
    if let Some(v) = kv.get(&prefixed) {
        return Some(v);
    }
    kv.get(key)
}

fn meta_or_kv_value<'a>(
    meta: &'a Value,
    kv: &'a serde_json::Map<String, Value>,
    section_key: &str,
    key: &str,
) -> Option<&'a Value> {
    if let Some(v) = meta.get(section_key).and_then(|o| o.get(key)) {
        return Some(v);
    }
    geometry_value(meta, kv, key)
}

fn required_usize(meta: &Value, kv: &serde_json::Map<String, Value>, key: &str) -> Result<usize> {
    geometry_value(meta, kv, key)
        .and_then(as_usize)
        .ok_or_else(|| anyhow!("missing or invalid DeepSeek-V4.1 geometry key '{key}'"))
}

fn parse_token_map(meta: &Value, kv: &serde_json::Map<String, Value>) -> Result<Vec<i32>> {
    // Sidecar section `engram/token_map` (little-endian i32) is preferred when present.
    // The packer currently stores it in `gguf_kv` as `deepseek41.engram.token_map`
    // and records the pointer in `meta.engram.token_map`.
    let mut source = meta.get("engram").and_then(|e| e.get("token_map")).cloned();
    if let Some(Value::String(s)) = &source {
        if let Some(rest) = s.strip_prefix("gguf_kv:") {
            source = kv.get(rest).cloned();
        } else if let Some(rest) = s.strip_prefix("meta.") {
            source = meta
                .pointer(&format!("/{}", rest.replace('.', "/")))
                .cloned();
        }
    }
    if source.is_none() {
        source = kv.get("deepseek41.engram.token_map").cloned();
    }
    let source = source.ok_or_else(|| anyhow!("missing Engram token map"))?;
    let arr = source
        .as_array()
        .ok_or_else(|| anyhow!("Engram token map is not an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        let n = x
            .as_i64()
            .ok_or_else(|| anyhow!("Engram token map entry is not an integer"))?;
        out.push(n as i32);
    }
    if out.is_empty() {
        bail!("Engram token map is empty");
    }
    Ok(out)
}

/// Parse `meta.engram` into an [`EngramTableSpec`] and validate it against the
/// container's `engram` section.
pub fn parse_engram(
    meta: &Value,
    kv: &serde_json::Map<String, Value>,
    sections: &BTreeMap<String, SectionEntry>,
) -> Result<EngramTableSpec> {
    let em = meta
        .get("engram")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("deepseek41 pack is missing meta.engram"))?;

    let section_name = em
        .get("section")
        .and_then(|v| v.as_str())
        .unwrap_or("engram");
    let sec = sections
        .get(section_name)
        .ok_or_else(|| anyhow!("missing '{section_name}' section referenced by meta.engram"))?;
    if sec.offset % 4096 != 0 {
        bail!(
            "engram section '{}' offset {} is not 4096-byte aligned",
            section_name,
            sec.offset
        );
    }
    if let Some(align) = em.get("align").and_then(as_u64) {
        if align == 0 || align > 4096 || sec.offset % align != 0 {
            bail!(
                "engram section offset {} does not satisfy meta.engram.align {align}",
                sec.offset
            );
        }
    }

    let row_values = em
        .get("row_values")
        .and_then(as_u64)
        .map(|x| u32::try_from(x).map_err(|_| anyhow!("row_values overflow")))
        .transpose()?
        .unwrap_or(256);
    let type_id = if let Some(t) = em.get("type_id").and_then(|v| v.as_i64()) {
        t as i32
    } else if let Some(name) = em.get("type").and_then(|v| v.as_str()) {
        engram_type_id_from_name(name)
            .ok_or_else(|| anyhow!("unsupported Engram type name '{name}'"))?
    } else {
        bail!("meta.engram is missing type_id/type");
    };
    if engram_type_name(type_id).is_none() {
        bail!("unsupported Engram type_id {type_id}");
    }
    if let Some(name) = em.get("type").and_then(|v| v.as_str()) {
        if let Some(expected) = engram_type_name(type_id) {
            if name != expected {
                bail!("meta.engram type '{name}' disagrees with type_id {type_id} ({expected})");
            }
        }
    }
    let computed_row_bytes = engram_row_bytes(type_id, row_values).ok_or_else(|| {
        anyhow!("Engram type_id {type_id} does not divide row_values {row_values}")
    })?;
    let row_bytes = em
        .get("row_bytes")
        .and_then(as_u64)
        .map(|x| u32::try_from(x).map_err(|_| anyhow!("row_bytes overflow")))
        .transpose()?
        .unwrap_or(computed_row_bytes);
    if row_bytes != computed_row_bytes {
        bail!(
            "meta.engram.row_bytes {row_bytes} != {computed_row_bytes} for type_id {type_id} x {row_values} values"
        );
    }
    let rows = em
        .get("rows")
        .and_then(as_u64)
        .ok_or_else(|| anyhow!("meta.engram is missing rows"))?;
    let bytes_needed = rows
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| anyhow!("Engram table byte size overflow"))?;
    if bytes_needed > sec.bytes {
        bail!(
            "Engram table needs {rows} x {row_bytes} = {bytes_needed} B, exceeding '{section_name}' section size {}",
            sec.bytes
        );
    }
    if let Some(meta_bytes) = em.get("bytes").and_then(as_u64) {
        if meta_bytes != bytes_needed {
            bail!("meta.engram.bytes {meta_bytes} != rows*row_bytes {bytes_needed}");
        }
    }

    let layer_ids = meta_or_kv_value(meta, kv, "engram", "ple.layers")
        .and_then(as_usize_vec)
        .or_else(|| geometry_value(meta, kv, "ple.layers").and_then(as_usize_vec))
        .ok_or_else(|| anyhow!("missing Engram layer list (ple.layers)"))?;
    if layer_ids.is_empty() {
        bail!("Engram layer list is empty");
    }
    let n_gram = meta_or_kv_value(meta, kv, "engram", "ple.ngram_size")
        .and_then(as_usize)
        .unwrap_or(4);
    let n_heads = meta_or_kv_value(meta, kv, "engram", "ple.heads_per_ngram")
        .and_then(as_usize)
        .unwrap_or(8);
    let n_cols = n_gram.saturating_sub(1) * n_heads;
    if n_cols == 0 {
        bail!("Engram n_cols is zero (n_gram {n_gram}, n_heads {n_heads})");
    }
    let primes = meta_or_kv_value(meta, kv, "engram", "ple.head_vocab_sizes")
        .and_then(as_u64_vec)
        .or_else(|| geometry_value(meta, kv, "ple.head_vocab_sizes").and_then(as_u64_vec))
        .ok_or_else(|| anyhow!("missing Engram head_vocab_sizes"))?;
    let offsets = meta_or_kv_value(meta, kv, "engram", "ple.head_offsets")
        .and_then(as_u64_vec)
        .or_else(|| geometry_value(meta, kv, "ple.head_offsets").and_then(as_u64_vec))
        .ok_or_else(|| anyhow!("missing Engram head_offsets"))?;
    if primes.len() != layer_ids.len() * n_cols {
        bail!(
            "Engram head_vocab_sizes len {} != {} layers * {n_cols} columns",
            primes.len(),
            layer_ids.len()
        );
    }
    if offsets.len() != primes.len() {
        bail!(
            "Engram head_offsets len {} != head_vocab_sizes len {}",
            offsets.len(),
            primes.len()
        );
    }

    let rows_per_layer: Vec<u64> = if let Some(v) = em.get("num_embeddings").and_then(as_u64_vec) {
        v
    } else if let Some(v) = geometry_value(meta, kv, "engram.num_embeddings").and_then(as_u64_vec) {
        v
    } else if layer_ids.len() == 1 {
        vec![rows]
    } else {
        // Derive per-layer rows from the per-column head vocab sizes.
        let mut per_layer = Vec::with_capacity(layer_ids.len());
        for e in 0..layer_ids.len() {
            let s: u64 = primes[e * n_cols..(e + 1) * n_cols].iter().sum();
            per_layer.push(s);
        }
        if per_layer.iter().sum::<u64>() != rows {
            bail!(
                "Engram rows {rows} != sum of per-layer head vocab sizes {}",
                per_layer.iter().sum::<u64>()
            );
        }
        per_layer
    };
    if rows_per_layer.len() != layer_ids.len() {
        bail!(
            "Engram rows_per_layer len {} != layer count {}",
            rows_per_layer.len(),
            layer_ids.len()
        );
    }
    if rows_per_layer.iter().sum::<u64>() != rows {
        bail!(
            "Engram rows_per_layer sum {} != meta.engram.rows {rows}",
            rows_per_layer.iter().sum::<u64>()
        );
    }
    for (e, &l) in layer_ids.iter().enumerate() {
        let rows_e = rows_per_layer[e];
        let base: u64 = rows_per_layer[..e].iter().sum();
        for c in 0..n_cols {
            let i = e * n_cols + c;
            let pr = primes[i];
            let off = offsets[i];
            if pr == 0 {
                bail!("Engram head {i} has zero vocab size");
            }
            // Real packs store offsets globally cumulative across the table; the
            // prototype's single-layer tests use local offsets. Accept both forms.
            let global_ok =
                off >= base && off.checked_add(pr).is_some_and(|end| end <= base + rows_e);
            let local_ok = off.checked_add(pr).is_some_and(|end| end <= rows_e);
            if !global_ok && !local_ok {
                bail!(
                    "Engram head {i} (layer {l}) range offset {off} + prime {pr} exceeds table rows {rows}"
                );
            }
        }
    }

    let mult = meta_or_kv_value(meta, kv, "engram", "ple.layer_multipliers")
        .and_then(as_u64_vec)
        .or_else(|| geometry_value(meta, kv, "ple.layer_multipliers").and_then(as_u64_vec))
        .ok_or_else(|| anyhow!("missing Engram layer_multipliers"))?;
    if mult.len() != layer_ids.len() * n_gram {
        bail!(
            "Engram layer_multipliers len {} != {} layers * {n_gram} n-gram",
            mult.len(),
            layer_ids.len()
        );
    }

    let pad_token_id = meta_or_kv_value(meta, kv, "engram", "engram.pad_token_id")
        .and_then(as_usize)
        .unwrap_or(2);
    let token_map = parse_token_map(meta, kv)?;
    if pad_token_id >= token_map.len() {
        bail!(
            "Engram pad_token_id {pad_token_id} out of token_map range {}",
            token_map.len()
        );
    }

    Ok(EngramTableSpec {
        section: section_name.to_string(),
        file_offset: sec.offset,
        row_bytes,
        row_values,
        type_id,
        layer_ids,
        rows_per_layer,
        n_gram,
        n_heads,
        pad_token_id,
        mult,
        primes,
        offsets,
        token_map,
    })
}

/// Parse DeepSeek-V4.1 geometry from `meta.geometry` / `gguf_kv`.
pub fn parse_geometry(
    meta: &Value,
    kv: &serde_json::Map<String, Value>,
    engram: &EngramTableSpec,
) -> Result<DeepSeek41ModelGeometry> {
    let model_name = meta
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("DeepSeek-V4.1-Flash-1214")
        .to_string();
    let n_layers = required_usize(meta, kv, "block_count")?;
    let n_embd = required_usize(meta, kv, "embedding_length")?;
    let n_vocab = geometry_value(meta, kv, "vocab_size")
        .and_then(as_usize)
        .or_else(|| {
            kv.get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
        })
        .unwrap_or(129_280);
    let context_length = geometry_value(meta, kv, "context_length")
        .and_then(as_usize)
        .unwrap_or(1_048_576);
    let n_head = required_usize(meta, kv, "attention.head_count")?;
    let n_head_kv = required_usize(meta, kv, "attention.head_count_kv")?;
    let head_dim = geometry_value(meta, kv, "attention.key_length")
        .and_then(as_usize)
        .or_else(|| geometry_value(meta, kv, "attention.value_length").and_then(as_usize))
        .ok_or_else(|| anyhow!("missing DeepSeek-V4.1 attention.key_length"))?;
    let qk_rope_head_dim = geometry_value(meta, kv, "rope.dimension_count")
        .and_then(as_usize)
        .unwrap_or(64);
    let q_lora_rank = geometry_value(meta, kv, "attention.q_lora_rank")
        .and_then(as_usize)
        .unwrap_or(1280);
    let o_lora_rank = geometry_value(meta, kv, "attention.output_lora_rank")
        .and_then(as_usize)
        .unwrap_or(1024);
    let o_groups = geometry_value(meta, kv, "attention.output_group_count")
        .and_then(as_usize)
        .unwrap_or(8);
    let sliding_window = geometry_value(meta, kv, "attention.sliding_window")
        .and_then(as_usize)
        .unwrap_or(128);

    let compress_ratios = match geometry_value(meta, kv, "attention.compress_ratios") {
        Some(v) => {
            let raw = as_u8_vec(v)
                .ok_or_else(|| anyhow!("attention.compress_ratios is not a byte array"))?;
            if raw.len() == n_layers {
                raw
            } else if raw.len() == n_layers + 3 && raw[n_layers..].iter().all(|&x| x == 0) {
                // Live 1214 GGUF metadata appends three trailing zeros for the
                // DSpark target layers; they are not extra layer entries.
                raw[..n_layers].to_vec()
            } else {
                bail!(
                    "attention.compress_ratios length {} disagrees with n_layers {n_layers}",
                    raw.len()
                );
            }
        }
        None => vec![0u8; n_layers],
    };
    for (l, &r) in compress_ratios.iter().enumerate() {
        if r > 2 {
            bail!("attention.compress_ratios[{l}] = {r} is not 0, 1, or 2");
        }
    }

    let kv_source_layer_ids =
        match geometry_value(meta, kv, "attention.kv_source_layers").and_then(as_usize_vec) {
            Some(v) => v,
            None => [2usize, 8, 14, 20]
                .into_iter()
                .filter(|&l| l < n_layers)
                .collect(),
        };
    let index_source_layer_ids =
        match geometry_value(meta, kv, "attention.indexer.source_layers").and_then(as_usize_vec) {
            Some(v) => v,
            None => [2usize, 8, 14, 20, 24, 28, 32, 36]
                .into_iter()
                .filter(|&l| l < n_layers)
                .collect(),
        };
    let index_n_heads = geometry_value(meta, kv, "attention.indexer.head_count")
        .and_then(as_usize)
        .unwrap_or(32);
    let index_head_dim = geometry_value(meta, kv, "attention.indexer.key_length")
        .and_then(as_usize)
        .unwrap_or(128);
    let index_topk = geometry_value(meta, kv, "attention.indexer.top_k")
        .and_then(as_usize)
        .unwrap_or(512);
    let candidate_source_layer_id =
        geometry_value(meta, kv, "attention.indexer.candidate_source_layer")
            .and_then(as_usize)
            .unwrap_or(20);
    let candidate_topk_blocks =
        geometry_value(meta, kv, "attention.indexer.candidate_top_k_blocks")
            .and_then(as_usize)
            .unwrap_or(2048);
    let candidate_block_size = geometry_value(meta, kv, "attention.indexer.candidate_block_size")
        .and_then(as_usize)
        .unwrap_or(8);

    let hc_mult = geometry_value(meta, kv, "hyper_connection.count")
        .and_then(as_usize)
        .unwrap_or(4);
    let hc_sinkhorn_iters = geometry_value(meta, kv, "hyper_connection.sinkhorn_iterations")
        .and_then(as_usize)
        .unwrap_or(20);

    let engram_max_ngram_size = engram.n_gram;
    let engram_n_heads = engram.n_heads;
    let engram_head_dim = meta_or_kv_value(meta, kv, "engram", "embedding_length_per_layer_input")
        .and_then(as_usize)
        .unwrap_or(256);

    let dspark_block_size = meta
        .get("dspark")
        .and_then(|d| d.get("block_size"))
        .and_then(as_usize)
        .or_else(|| geometry_value(meta, kv, "dspark.block_size").and_then(as_usize))
        .unwrap_or(5);
    let mut dspark_target_layer_ids = meta
        .get("dspark")
        .and_then(|d| d.get("target_layers"))
        .and_then(as_usize_vec)
        .or_else(|| geometry_value(meta, kv, "dspark.target_layers").and_then(as_usize_vec))
        .unwrap_or_else(|| {
            [37usize, 38, 39]
                .into_iter()
                .filter(|&l| l < n_layers)
                .collect()
        });
    if dspark_target_layer_ids.is_empty() && n_layers > 0 {
        dspark_target_layer_ids.push(n_layers - 1);
    }

    let n_expert = required_usize(meta, kv, "expert_count")?;
    let n_expert_used = geometry_value(meta, kv, "expert_used_count")
        .and_then(as_usize)
        .unwrap_or(6);
    let n_ff_exp = required_usize(meta, kv, "expert_feed_forward_length")?;
    let n_expert_shared = geometry_value(meta, kv, "expert_shared_count")
        .and_then(as_usize)
        .unwrap_or(1);
    let routed_scaling_factor = geometry_value(meta, kv, "expert_weights_scale")
        .and_then(as_f32)
        .unwrap_or(1.5);
    let swiglu_limit = geometry_value(meta, kv, "swiglu_clamp_exp")
        .and_then(|v| {
            v.as_array()
                .and_then(|a| a.first())
                .and_then(as_f32)
                .or_else(|| as_f32(v))
        })
        .unwrap_or(10.0);
    let rms_eps = geometry_value(meta, kv, "attention.layer_norm_rms_epsilon")
        .and_then(as_f32)
        .unwrap_or(1e-20);

    let geometry = DeepSeek41ModelGeometry {
        model_name,
        n_layers,
        n_embd,
        n_vocab,
        context_length,
        n_head,
        n_head_kv,
        head_dim,
        qk_rope_head_dim,
        q_lora_rank,
        o_lora_rank,
        o_groups,
        kv_source_layer_ids,
        index_source_layer_ids,
        index_n_heads,
        index_head_dim,
        index_topk,
        candidate_source_layer_id,
        candidate_topk_blocks,
        candidate_block_size,
        compress_ratios,
        sliding_window,
        hc_mult,
        hc_sinkhorn_iters,
        engram_layer_ids: engram.layer_ids.clone(),
        engram_num_embeddings: engram.rows_per_layer.clone(),
        engram_max_ngram_size,
        engram_n_heads,
        engram_head_dim,
        dspark_block_size,
        dspark_target_layer_ids,
        n_expert,
        n_expert_used,
        n_ff_exp,
        n_expert_shared,
        routed_scaling_factor,
        swiglu_limit,
        rms_eps,
    };
    geometry
        .validate()
        .map_err(|e| anyhow!("invalid DeepSeek-V4.1 geometry: {e}"))?;
    Ok(geometry)
}

fn role_bytes(geom: &DeepSeek41ModelGeometry, type_id: i32, role: &str) -> Result<u64> {
    let elems = (geom.n_embd as u64)
        .checked_mul(geom.n_ff_exp as u64)
        .ok_or_else(|| anyhow!("expert role element count overflow"))?;
    ggml_type_bytes(type_id, elems).ok_or_else(|| {
        anyhow!(
            "expert {role} type_id {type_id} does not divide {elems} elements \
             (n_embd {} x n_ff_exp {})",
            geom.n_embd,
            geom.n_ff_exp
        )
    })
}

/// Parse `experts.layout` v5/v7 (per-layer) or v8 (per-expert hybrid).
/// Returns the layer summary specs and the full per-expert descriptor table.
pub fn parse_experts_layout(
    meta: &Value,
    layout_str: &str,
    exp_sec: &SectionEntry,
    geom: &DeepSeek41ModelGeometry,
) -> Result<(Vec<ExpertLayerSpec>, Vec<Vec<ExpertBlobDesc>>)> {
    let n_layers = geom.n_layers;
    let n_expert = geom.n_expert;
    let meta_layout = meta.get("experts_layout");
    let declared_version = meta_layout
        .and_then(|v| v.get("version"))
        .and_then(as_u64)
        .map(|x| x as u32);
    let declared_columns = meta_layout
        .and_then(|v| v.get("columns"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect::<Vec<_>>()
        });
    if let Some(ne) = meta_layout.and_then(|v| v.get("n_expert")).and_then(as_u64) {
        if ne as usize != n_expert {
            bail!("meta.experts_layout.n_expert {ne} != geometry.n_expert {n_expert}");
        }
    }

    // Determine layout version from the header comment or field count.
    let mut version: Option<u32> = declared_version;
    let mut records_v8: Vec<(usize, usize, i32, i32, i32, u64, u64)> = Vec::new();
    let mut records_layer: Vec<(usize, i32, i32, i32, u64, u64)> = Vec::new();
    let mut header_seen = false;
    for line in layout_str.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('#') {
            if t.contains("experts v8") {
                version = Some(8);
            } else if t.contains("experts v7") {
                version = Some(7);
            } else if t.contains("experts v5") {
                version = Some(5);
            }
            header_seen = true;
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        match version {
            Some(8) => {
                if parts.len() != 7 {
                    bail!("malformed experts.layout v8 line (expected 7 fields): '{t}'");
                }
                let layer: usize = parts[0].parse()?;
                let expert: usize = parts[1].parse()?;
                let gate_type: i32 = parts[2].parse()?;
                let up_type: i32 = parts[3].parse()?;
                let down_type: i32 = parts[4].parse()?;
                let offset: u64 = parts[5].parse()?;
                let blob_bytes: u64 = parts[6].parse()?;
                records_v8.push((
                    layer, expert, gate_type, up_type, down_type, offset, blob_bytes,
                ));
            }
            Some(7) => {
                if parts.len() != 6 {
                    bail!("malformed experts.layout v7 line (expected 6 fields): '{t}'");
                }
                let layer: usize = parts[0].parse()?;
                let gu_type: i32 = parts[1].parse()?;
                let d_type: i32 = parts[2].parse()?;
                let offset: u64 = parts[3].parse()?;
                let blob_bytes: u64 = parts[4].parse()?;
                let up_type: i32 = parts[5].parse()?;
                records_layer.push((layer, gu_type, up_type, d_type, offset, blob_bytes));
            }
            Some(5) => {
                if parts.len() != 5 {
                    bail!("malformed experts.layout v5 line (expected 5 fields): '{t}'");
                }
                let layer: usize = parts[0].parse()?;
                let gu_type: i32 = parts[1].parse()?;
                let d_type: i32 = parts[2].parse()?;
                let offset: u64 = parts[3].parse()?;
                let blob_bytes: u64 = parts[4].parse()?;
                records_layer.push((layer, gu_type, gu_type, d_type, offset, blob_bytes));
            }
            _ => {
                // Infer from field count if no version is declared anywhere.
                match parts.len() {
                    7 => {
                        version = Some(8);
                        let layer: usize = parts[0].parse()?;
                        let expert: usize = parts[1].parse()?;
                        let gate_type: i32 = parts[2].parse()?;
                        let up_type: i32 = parts[3].parse()?;
                        let down_type: i32 = parts[4].parse()?;
                        let offset: u64 = parts[5].parse()?;
                        let blob_bytes: u64 = parts[6].parse()?;
                        records_v8.push((
                            layer, expert, gate_type, up_type, down_type, offset, blob_bytes,
                        ));
                    }
                    6 => {
                        version = Some(7);
                        let layer: usize = parts[0].parse()?;
                        let gu_type: i32 = parts[1].parse()?;
                        let d_type: i32 = parts[2].parse()?;
                        let offset: u64 = parts[3].parse()?;
                        let blob_bytes: u64 = parts[4].parse()?;
                        let up_type: i32 = parts[5].parse()?;
                        records_layer.push((layer, gu_type, up_type, d_type, offset, blob_bytes));
                    }
                    5 => {
                        version = Some(5);
                        let layer: usize = parts[0].parse()?;
                        let gu_type: i32 = parts[1].parse()?;
                        let d_type: i32 = parts[2].parse()?;
                        let offset: u64 = parts[3].parse()?;
                        let blob_bytes: u64 = parts[4].parse()?;
                        records_layer.push((layer, gu_type, gu_type, d_type, offset, blob_bytes));
                    }
                    n => bail!("malformed experts.layout line ({n} fields): '{t}'"),
                }
            }
        }
    }
    let version = version.ok_or_else(|| anyhow!("experts.layout is empty"))?;
    if !header_seen && declared_version.is_none() {
        // A bare data-only layout is still accepted if its field count matched.
    }
    if let Some(cols) = declared_columns {
        let expected: &[&str] = match version {
            8 => &[
                "layer",
                "expert",
                "gate_type",
                "up_type",
                "down_type",
                "offset",
                "blob_bytes",
            ],
            7 => &[
                "layer",
                "gu_type",
                "d_type",
                "offset",
                "blob_bytes",
                "up_type",
            ],
            5 => &["layer", "gu_type", "d_type", "offset", "blob_bytes"],
            _ => bail!("unsupported experts.layout version {version}"),
        };
        if cols != expected {
            bail!(
                "meta.experts_layout.columns {cols:?} disagrees with v{version} layout {expected:?}"
            );
        }
    }

    if version == 8 {
        let mut layer_specs: Vec<Option<ExpertLayerSpec>> = vec![None; n_layers];
        let mut blobs: Vec<Vec<Option<ExpertBlobDesc>>> = vec![vec![None; n_expert]; n_layers];
        for (layer, expert, gate_type, up_type, down_type, offset, blob_bytes) in records_v8 {
            if layer >= n_layers {
                bail!("experts.layout v8 layer {layer} out of range");
            }
            if expert >= n_expert {
                bail!("experts.layout v8 expert {expert} out of range (n_expert {n_expert})");
            }
            let gate_bytes = role_bytes(geom, gate_type, "gate")?;
            let up_bytes = role_bytes(geom, up_type, "up")?;
            let down_bytes = role_bytes(geom, down_type, "down")?;
            let sum = gate_bytes
                .checked_add(up_bytes)
                .and_then(|x| x.checked_add(down_bytes))
                .ok_or_else(|| anyhow!("expert role byte sum overflow"))?;
            if sum != blob_bytes {
                bail!(
                    "experts.layout v8 ({layer},{expert}) blob_bytes {blob_bytes} != gate+up+down {sum}"
                );
            }
            let end = offset
                .checked_add(blob_bytes)
                .ok_or_else(|| anyhow!("experts.layout v8 ({layer},{expert}) end overflow"))?;
            if end > exp_sec.bytes {
                bail!(
                    "experts.layout v8 ({layer},{expert}) range {offset}..{end} exceeds 'experts' section size {}",
                    exp_sec.bytes
                );
            }
            let file_offset = exp_sec.offset.checked_add(offset).ok_or_else(|| {
                anyhow!("experts.layout v8 ({layer},{expert}) file_offset overflow")
            })?;
            if blobs[layer][expert].is_some() {
                bail!("duplicate expert ({layer},{expert}) in experts.layout v8");
            }
            blobs[layer][expert] = Some(ExpertBlobDesc {
                layer,
                expert,
                gate_type,
                up_type,
                down_type,
                gate_bytes,
                up_bytes,
                down_bytes,
                blob_bytes,
                section_offset: offset,
                file_offset,
            });
            if layer_specs[layer].is_none() {
                layer_specs[layer] = Some(ExpertLayerSpec {
                    layer,
                    gu_type: gate_type,
                    d_type: down_type,
                    up_type,
                    per_expert: true,
                    section_offset: offset,
                    file_offset,
                    blob_bytes,
                });
            }
        }
        let layer_specs = layer_specs
            .into_iter()
            .enumerate()
            .map(|(l, s)| s.ok_or_else(|| anyhow!("experts.layout v8 missing layer {l}")))
            .collect::<Result<Vec<_>>>()?;
        let blobs = blobs
            .into_iter()
            .enumerate()
            .map(|(l, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(e, b)| {
                        b.ok_or_else(|| anyhow!("experts.layout v8 missing expert ({l},{e})"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((layer_specs, blobs))
    } else {
        let mut layer_specs: Vec<Option<ExpertLayerSpec>> = vec![None; n_layers];
        for (layer, gu_type, up_type, d_type, offset, blob_bytes) in records_layer {
            if layer >= n_layers {
                bail!("experts.layout layer {layer} out of range");
            }
            if layer_specs[layer].is_some() {
                bail!("duplicate layer {layer} in experts.layout");
            }
            let gate_bytes = role_bytes(geom, gu_type, "gate")?;
            let up_bytes = role_bytes(geom, up_type, "up")?;
            let down_bytes = role_bytes(geom, d_type, "down")?;
            let sum = gate_bytes
                .checked_add(up_bytes)
                .and_then(|x| x.checked_add(down_bytes))
                .ok_or_else(|| anyhow!("expert role byte sum overflow"))?;
            if sum != blob_bytes {
                bail!(
                    "experts.layout layer {layer} blob_bytes {blob_bytes} != gate+up+down {sum} (types {gu_type}/{up_type}/{d_type})"
                );
            }
            let layer_bytes = (n_expert as u64)
                .checked_mul(blob_bytes)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} byte span overflow"))?;
            let sec_end = offset
                .checked_add(layer_bytes)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} section end overflow"))?;
            if sec_end > exp_sec.bytes {
                bail!(
                    "experts.layout layer {layer} range {offset}..{sec_end} exceeds 'experts' section size {}",
                    exp_sec.bytes
                );
            }
            let file_offset = exp_sec
                .offset
                .checked_add(offset)
                .ok_or_else(|| anyhow!("experts.layout layer {layer} file_offset overflow"))?;
            layer_specs[layer] = Some(ExpertLayerSpec {
                layer,
                gu_type,
                d_type,
                up_type,
                per_expert: false,
                section_offset: offset,
                file_offset,
                blob_bytes,
            });
        }
        let layer_specs = layer_specs
            .into_iter()
            .enumerate()
            .map(|(l, s)| s.ok_or_else(|| anyhow!("experts.layout missing layer {l}")))
            .collect::<Result<Vec<_>>>()?;
        let mut blobs: Vec<Vec<ExpertBlobDesc>> = Vec::with_capacity(n_layers);
        for spec in &layer_specs {
            let gate_bytes = role_bytes(geom, spec.gu_type, "gate")?;
            let up_bytes = role_bytes(geom, spec.up_type, "up")?;
            let down_bytes = role_bytes(geom, spec.d_type, "down")?;
            let mut row = Vec::with_capacity(n_expert);
            for e in 0..n_expert {
                let delta = (e as u64)
                    .checked_mul(spec.blob_bytes)
                    .ok_or_else(|| anyhow!("expert offset overflow"))?;
                let section_offset = spec
                    .section_offset
                    .checked_add(delta)
                    .ok_or_else(|| anyhow!("expert section_offset overflow"))?;
                let file_offset = spec
                    .file_offset
                    .checked_add(delta)
                    .ok_or_else(|| anyhow!("expert file_offset overflow"))?;
                row.push(ExpertBlobDesc {
                    layer: spec.layer,
                    expert: e,
                    gate_type: spec.gu_type,
                    up_type: spec.up_type,
                    down_type: spec.d_type,
                    gate_bytes,
                    up_bytes,
                    down_bytes,
                    blob_bytes: spec.blob_bytes,
                    section_offset,
                    file_offset,
                });
            }
            blobs.push(row);
        }
        Ok((layer_specs, blobs))
    }
}

/// Parse the optional `meta.dspark` section metadata and, when NVFP4 experts
/// are present, its `dspark/experts.layout` v1 stage table.
pub fn parse_dspark(
    meta: &Value,
    sections: &BTreeMap<String, SectionEntry>,
    nvfp4_layout_text: Option<&str>,
) -> Result<Option<DsparkSpec>> {
    let Some(dm) = meta.get("dspark").and_then(|v| v.as_object()) else {
        return Ok(None);
    };
    let section_name = dm
        .get("section")
        .and_then(|v| v.as_str())
        .unwrap_or("dspark/gguf");
    let sec = sections
        .get(section_name)
        .ok_or_else(|| anyhow!("meta.dspark references missing section '{section_name}'"))?;
    let bytes = dm.get("bytes").and_then(as_u64).unwrap_or(sec.bytes);
    if bytes != sec.bytes {
        bail!(
            "meta.dspark.bytes {bytes} != '{section_name}' section size {}",
            sec.bytes
        );
    }
    let architecture = dm
        .get("architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("dflash")
        .to_string();

    let mut nvfp4_spec = None;
    let mut stage_layout = Vec::new();
    if let Some(nv) = dm.get("nvfp4").and_then(|v| v.as_object()) {
        let nv_section = nv
            .get("section")
            .and_then(|v| v.as_str())
            .unwrap_or("dspark/experts");
        let nv_sec = sections.get(nv_section).ok_or_else(|| {
            anyhow!("meta.dspark.nvfp4 references missing section '{nv_section}'")
        })?;
        let layout_name = nv
            .get("layout")
            .and_then(|v| v.as_str())
            .unwrap_or("dspark/experts.layout");
        let _layout_sec = sections.get(layout_name).ok_or_else(|| {
            anyhow!("meta.dspark.nvfp4 references missing layout section '{layout_name}'")
        })?;
        let stages = nv
            .get("stages")
            .and_then(as_usize_vec)
            .ok_or_else(|| anyhow!("meta.dspark.nvfp4 missing stages"))?;
        let n_expert = nv
            .get("n_expert")
            .and_then(as_usize)
            .ok_or_else(|| anyhow!("meta.dspark.nvfp4 missing n_expert"))?;
        let blob_bytes = nv
            .get("blob_bytes")
            .and_then(as_u64)
            .ok_or_else(|| anyhow!("meta.dspark.nvfp4 missing blob_bytes"))?;
        let expected = (stages.len() as u64)
            .checked_mul(n_expert as u64)
            .and_then(|x| x.checked_mul(blob_bytes))
            .ok_or_else(|| anyhow!("dspark NVFP4 byte size overflow"))?;
        if expected > nv_sec.bytes {
            bail!(
                "dspark NVFP4 layout needs {expected} B, exceeding '{nv_section}' section size {}",
                nv_sec.bytes
            );
        }
        let layout_text = nvfp4_layout_text.ok_or_else(|| {
            anyhow!("dspark NVFP4 layout section '{layout_name}' was not provided")
        })?;
        for line in layout_text.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = t.split_whitespace().collect();
            if parts.len() != 6 {
                bail!("malformed dspark experts layout line: '{t}'");
            }
            let stage: usize = parts[0].parse()?;
            let gate_type: i32 = parts[1].parse()?;
            let up_type: i32 = parts[2].parse()?;
            let down_type: i32 = parts[3].parse()?;
            let offset: u64 = parts[4].parse()?;
            let blob: u64 = parts[5].parse()?;
            if blob != blob_bytes {
                bail!("dspark experts layout stage {stage} blob_bytes {blob} != meta {blob_bytes}");
            }
            let stage_bytes = (n_expert as u64)
                .checked_mul(blob)
                .ok_or_else(|| anyhow!("dspark stage byte span overflow"))?;
            let end = offset
                .checked_add(stage_bytes)
                .ok_or_else(|| anyhow!("dspark stage end overflow"))?;
            if end > nv_sec.bytes {
                bail!(
                    "dspark stage {stage} range {offset}..{end} exceeds '{nv_section}' size {}",
                    nv_sec.bytes
                );
            }
            let file_offset = nv_sec
                .offset
                .checked_add(offset)
                .ok_or_else(|| anyhow!("dspark stage file_offset overflow"))?;
            stage_layout.push(DsparkExpertStageSpec {
                stage,
                gate_type,
                up_type,
                down_type,
                section_offset: offset,
                file_offset,
                blob_bytes: blob,
            });
        }
        if stage_layout.len() != stages.len() {
            bail!(
                "dspark experts layout has {} stages, meta declares {}",
                stage_layout.len(),
                stages.len()
            );
        }
        nvfp4_spec = Some(DsparkNvfp4Spec {
            section: nv_section.to_string(),
            layout: layout_name.to_string(),
            type_name: nv
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("NVFP4")
                .to_string(),
            type_id: nv.get("type_id").and_then(|v| v.as_i64()).unwrap_or(40) as i32,
            stages,
            n_expert,
            blob_bytes,
            tail: nv
                .get("tail")
                .and_then(|v| v.as_str())
                .unwrap_or("fp32 {s_gate, s_up, s_down, 0} per expert")
                .to_string(),
            original_expert_bytes: nv
                .get("original_expert_bytes")
                .and_then(as_u64)
                .unwrap_or(0),
            nvfp4_expert_bytes: nv.get("nvfp4_expert_bytes").and_then(as_u64).unwrap_or(0),
            saved_bytes: nv.get("saved_bytes").and_then(as_u64).unwrap_or(0),
            dspark_gguf_bytes: nv.get("dspark_gguf_bytes").and_then(as_u64).unwrap_or(0),
            kept_tensors: nv
                .get("kept_tensors")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default(),
        });
    }

    Ok(Some(DsparkSpec {
        section: section_name.to_string(),
        file_offset: sec.offset,
        bytes,
        architecture,
        nvfp4: nvfp4_spec,
        stage_layout,
    }))
}

// ---------------------------------------------------------------------------
// Engram n-gram hash and prefix-safe token history
// ---------------------------------------------------------------------------

pub const MAX_NGRAM: usize = 9;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramHashParams {
    pub n_gram: usize,
    pub n_head: usize,
    pub pad_token_id: usize,
    /// token id -> compressed id; negative or out of range is "dead".
    pub token_map: Vec<i32>,
    /// `[engram layer][n_gram]`
    pub mult: Vec<u64>,
    /// `[engram layer][n_cols]`
    pub primes: Vec<u64>,
    /// `[engram layer][n_cols]`
    pub offsets: Vec<u64>,
    /// Table rows per Engram layer, for bounds validation.
    pub rows_per_layer: Vec<u64>,
    /// Bytes per table row (144 for IQ4_NL with 256 values).
    pub row_bytes: usize,
}

impl EngramTableSpec {
    /// Build validated hash parameters from a parsed Engram table spec.
    pub fn hash_params(&self) -> Result<EngramHashParams, String> {
        let p = EngramHashParams {
            n_gram: self.n_gram,
            n_head: self.n_heads,
            pad_token_id: self.pad_token_id,
            token_map: self.token_map.clone(),
            mult: self.mult.clone(),
            primes: self.primes.clone(),
            offsets: self.offsets.clone(),
            rows_per_layer: self.rows_per_layer.clone(),
            row_bytes: self.row_bytes as usize,
        };
        p.validate()?;
        Ok(p)
    }
}

impl EngramHashParams {
    pub fn n_cols(&self) -> usize {
        self.n_gram.saturating_sub(1) * self.n_head
    }

    pub fn n_layers(&self) -> usize {
        self.rows_per_layer.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_gram < 2 || self.n_gram > MAX_NGRAM {
            return Err(format!("n_gram {} out of 2..={MAX_NGRAM}", self.n_gram));
        }
        if self.n_head == 0 {
            return Err("n_head must be > 0".into());
        }
        let nl = self.n_layers();
        if nl == 0 {
            return Err("no Engram layers".into());
        }
        let cols = self.n_cols();
        if self.mult.len() != nl * self.n_gram {
            return Err(format!(
                "mult len {} != {} * {}",
                self.mult.len(),
                nl,
                self.n_gram
            ));
        }
        if self.primes.len() != nl * cols || self.offsets.len() != nl * cols {
            return Err("primes/offsets length mismatch".into());
        }
        if self.pad_token_id >= self.token_map.len() {
            return Err("pad_token_id out of token_map".into());
        }
        let total_rows: u64 = self.rows_per_layer.iter().copied().sum();
        let mut base = 0u64;
        for e in 0..nl {
            let rows = self.rows_per_layer[e];
            for c in 0..cols {
                let i = e * cols + c;
                let pr = self.primes[i];
                if pr == 0 {
                    return Err(format!("zero prime at column {i}"));
                }
                let off = self.offsets[i];
                let global_ok =
                    off >= base && off.checked_add(pr).is_some_and(|x| x <= base + rows);
                let local_ok = off.checked_add(pr).is_some_and(|x| x <= rows);
                if !global_ok && !local_ok {
                    return Err(format!(
                        "head range exceeds table rows at column {i}: off {off} + prime {pr} > rows {rows} (total {total_rows})"
                    ));
                }
            }
            base += rows;
        }
        Ok(())
    }

    #[inline]
    fn cid(&self, t: u32) -> i64 {
        if (t as usize) >= self.token_map.len() {
            -1
        } else {
            self.token_map[t as usize] as i64
        }
    }

    /// Exact port of Basalt `engram_hash`.
    ///
    /// `tokens[i]` sits at absolute position `pos0 + i`. `prev` holds the `n_gram - 1`
    /// tokens before `tokens[0]`, oldest first; pass `None` when `pos0 == 0`.
    pub fn row_ids(
        &self,
        e: usize,
        tokens: &[u32],
        pos0: i64,
        prev: Option<&[u32]>,
    ) -> Result<Vec<u64>, String> {
        self.validate()?;
        if e >= self.n_layers() {
            return Err(format!("engram layer slot {e} out of range"));
        }
        let n_gram = self.n_gram;
        let n_prev = n_gram - 1;
        let n_head = self.n_head;
        let cols = self.n_cols();
        if let Some(p) = prev {
            if p.len() != n_prev {
                return Err(format!("prev len {} != {}", p.len(), n_prev));
            }
        }
        if pos0 < 0 {
            return Err("negative pos0".into());
        }
        let pad = self.token_map[self.pad_token_id] as i64;
        let mult = &self.mult[e * n_gram..(e + 1) * n_gram];
        let primes = &self.primes[e * cols..(e + 1) * cols];
        let offsets = &self.offsets[e * cols..(e + 1) * cols];

        let mut out = Vec::with_capacity(tokens.len() * cols);
        let mut toks = vec![0u64; n_gram];
        for (i, &tok) in tokens.iter().enumerate() {
            let c = self.cid(tok);
            let mut blocked = c < 0;
            toks[0] = if blocked { pad as u64 } else { c as u64 };
            for (s, slot) in toks.iter_mut().enumerate().take(n_gram).skip(1) {
                let abs = pos0 + i as i64 - s as i64;
                let c_s: i64 = if abs < 0 {
                    -1
                } else {
                    let j = i as i64 - s as i64;
                    if j >= 0 {
                        self.cid(tokens[j as usize])
                    } else {
                        match prev {
                            Some(p) => {
                                let idx = n_prev as i64 + j;
                                if idx < 0 || idx >= n_prev as i64 {
                                    -1
                                } else {
                                    self.cid(p[idx as usize])
                                }
                            }
                            None => -1,
                        }
                    }
                };
                blocked = blocked || c_s < 0;
                *slot = if blocked { pad as u64 } else { c_s as u64 };
            }
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..n_gram {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..n_head {
                    let col = (o - 1) * n_head + h;
                    let pr = primes[col];
                    let r = (if pr == 0 { 0 } else { rolling % pr }) + offsets[col];
                    out.push(r);
                }
            }
        }
        Ok(out)
    }
}

/// Per-slot Engram token history (last `n_gram - 1` committed tokens + next position).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTokenState {
    n_gram: usize,
    last: Vec<u32>,
    next_pos: u64,
}

impl EngramTokenState {
    pub fn new(n_gram: usize) -> Result<Self, String> {
        if !(2..=MAX_NGRAM).contains(&n_gram) {
            return Err(format!("n_gram {n_gram} out of 2..={MAX_NGRAM}"));
        }
        Ok(Self {
            n_gram,
            last: vec![0u32; n_gram - 1],
            next_pos: 0,
        })
    }

    pub fn reset(&mut self) {
        for v in self.last.iter_mut() {
            *v = 0;
        }
        self.next_pos = 0;
    }

    pub fn next_pos(&self) -> u64 {
        self.next_pos
    }

    pub fn n_gram(&self) -> usize {
        self.n_gram
    }

    /// The `n_gram - 1` tokens before `next_pos`, oldest first.
    pub fn prev(&self) -> &[u32] {
        &self.last
    }

    /// Rebuild the history from an authoritative prompt prefix `prompt[..prefix_len]`.
    pub fn set_from_prefix(&mut self, prompt: &[u32], prefix_len: u64) -> Result<(), String> {
        if prefix_len > prompt.len() as u64 {
            return Err(format!(
                "prefix_len {prefix_len} exceeds prompt len {}",
                prompt.len()
            ));
        }
        let np = self.n_gram - 1;
        for (j, slot) in self.last.iter_mut().enumerate().take(np) {
            let q = prefix_len as i64 - np as i64 + j as i64;
            *slot = if q >= 0 { prompt[q as usize] } else { 0 };
        }
        self.next_pos = prefix_len;
        Ok(())
    }

    pub fn commit(&mut self, accepted: &[u32]) -> Result<(), String> {
        if accepted.is_empty() {
            return Ok(());
        }
        let np = self.n_gram - 1;
        let n = accepted.len();
        if n >= np {
            self.last.copy_from_slice(&accepted[n - np..]);
        } else {
            self.last.copy_within(n..np, 0);
            self.last[np - n..].copy_from_slice(accepted);
        }
        self.next_pos += n as u64;
        Ok(())
    }

    pub fn rollback(&mut self, to_pos: u64, prompt: &[u32]) -> Result<(), String> {
        if to_pos > self.next_pos {
            return Err(format!("rollback to {to_pos} > next_pos {}", self.next_pos));
        }
        self.set_from_prefix(prompt, to_pos)
    }

    pub fn rows_for_block(
        &self,
        params: &EngramHashParams,
        e: usize,
        tokens: &[u32],
    ) -> Result<Vec<u64>, String> {
        if params.n_gram != self.n_gram {
            return Err(format!(
                "state n_gram {} != params n_gram {}",
                self.n_gram, params.n_gram
            ));
        }
        let prev = if self.next_pos == 0 {
            None
        } else {
            Some(self.last.as_slice())
        };
        params.row_ids(e, tokens, self.next_pos as i64, prev)
    }

    pub fn hash_and_commit(
        &mut self,
        params: &EngramHashParams,
        e: usize,
        tokens: &[u32],
    ) -> Result<Vec<u64>, String> {
        let rows = self.rows_for_block(params, e, tokens)?;
        self.commit(tokens)?;
        Ok(rows)
    }
}

/// A prefix snapshot carrying the Engram history; `restore` re-derives and
/// verifies the tail so a stale reused prefix can never feed a wrong n-gram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotEngramSnapshot {
    pub prefix_len: u64,
    pub prefix_tail: Vec<u32>,
    pub state: EngramTokenState,
}

impl SlotEngramSnapshot {
    pub fn capture(state: &EngramTokenState, prompt: &[u32]) -> Result<Self, String> {
        let prefix_len = state.next_pos;
        if prefix_len != prompt.len() as u64 {
            return Err(format!(
                "state next_pos {prefix_len} != prompt len {}",
                prompt.len()
            ));
        }
        let np = state.n_gram - 1;
        let take = np.min(prefix_len as usize);
        let tail = prompt[prefix_len as usize - take..].to_vec();
        Ok(Self {
            prefix_len,
            prefix_tail: tail,
            state: state.clone(),
        })
    }

    pub fn restore(&self, prompt: &[u32]) -> Result<EngramTokenState, String> {
        if (prompt.len() as u64) < self.prefix_len {
            return Err(format!(
                "prompt len {} < snapshot prefix_len {}",
                prompt.len(),
                self.prefix_len
            ));
        }
        let tail_len = self.prefix_tail.len();
        let end = self.prefix_len as usize;
        if prompt[end - tail_len..end] != self.prefix_tail[..] {
            return Err(
                "prompt prefix tail differs from snapshot: refusing stale Engram history".into(),
            );
        }
        let mut st = EngramTokenState::new(self.state.n_gram)?;
        st.set_from_prefix(prompt, self.prefix_len)?;
        if st != self.state {
            return Err("re-derived Engram history differs from snapshot state".into());
        }
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basalt_mf::{
        BasaltContainer, BASALTMF_MAGIC, BASALTMF_VERSION, HEADER_SIZE, SECTION_ALIGN,
        SECTION_ENTRY_SIZE,
    };
    use crate::traits::{ModelArch, ModelPack};
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    const N_LAYERS: usize = 2;
    const N_EXPERT: usize = 4;
    const HIDDEN: usize = 5120;
    const FF: usize = 64;
    const N_COLS: usize = 6;

    fn unique_tmp(tag: &str) -> PathBuf {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "barbatos_dsv41_{}_{}_{}.basalt",
            std::process::id(),
            tag,
            id
        ))
    }

    fn write_basalt(path: &Path, sections: &[(String, Vec<u8>)]) {
        let mut file_bytes = vec![0u8; SECTION_ALIGN as usize];
        let mut cursor = SECTION_ALIGN as usize;
        let mut entries = Vec::new();
        for (name, data) in sections {
            let off = cursor as u64;
            let sha: [u8; 32] = Sha256::digest(data).into();
            entries.push((name.clone(), off, data.len() as u64, sha));
            let padded =
                (data.len() + (SECTION_ALIGN as usize) - 1) & !((SECTION_ALIGN as usize) - 1);
            cursor += padded.max(SECTION_ALIGN as usize);
        }
        file_bytes.resize(cursor, 0u8);
        file_bytes[0..8].copy_from_slice(BASALTMF_MAGIC);
        file_bytes[8..12].copy_from_slice(&BASALTMF_VERSION.to_le_bytes());
        file_bytes[12..16].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        let total_len = file_bytes.len() as u64;
        file_bytes[16..24].copy_from_slice(&total_len.to_le_bytes());
        for (i, (name, off, len, sha)) in entries.iter().enumerate() {
            let base = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
            let nb = name.as_bytes();
            assert!(nb.len() < 64);
            file_bytes[base..base + nb.len()].copy_from_slice(nb);
            file_bytes[base + 64..base + 72].copy_from_slice(&off.to_le_bytes());
            file_bytes[base + 72..base + 80].copy_from_slice(&len.to_le_bytes());
            file_bytes[base + 80..base + 112].copy_from_slice(sha);
            let data = &sections[i].1;
            file_bytes[*off as usize..(*off as usize) + data.len()].copy_from_slice(data);
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&file_bytes).unwrap();
    }

    fn engram_bytes() -> Vec<u8> {
        let mut v = Vec::with_capacity(24 * 144);
        for row in 0..24usize {
            for j in 0..144usize {
                v.push(((row * 37 + j * 11 + 3) % 251) as u8);
            }
        }
        v
    }

    fn engram_meta_json() -> Value {
        serde_json::json!({
            "section": "engram",
            "tensor": "per_layer_token_embd.weight",
            "type": "IQ4_NL",
            "type_id": 20,
            "rows": 24,
            "row_values": 256,
            "row_bytes": 144,
            "bytes": 24 * 144,
            "align": 4096,
            "ple.layers": [0, 1],
            "ple.ngram_size": 4,
            "ple.heads_per_ngram": 2,
            "ple.layer_multipliers": [3, 5, 7, 11, 13, 17, 19, 23],
            "ple.head_vocab_sizes": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            "ple.head_offsets": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
            "embedding_length_per_layer_input": 256,
            "engram.pad_token_id": 0,
            "token_map": "gguf_kv:deepseek41.engram.token_map"
        })
    }

    fn base_meta(
        version: u32,
        columns: &[&str],
        layout_total: u64,
        dspark: Option<Value>,
    ) -> Value {
        let kv = serde_json::json!({
            "general.architecture": "deepseek41",
            "general.name": "Tiny-DSv41",
            "deepseek41.block_count": N_LAYERS,
            "deepseek41.context_length": 1_048_576,
            "deepseek41.embedding_length": HIDDEN,
            "deepseek41.attention.head_count": 64,
            "deepseek41.attention.head_count_kv": 1,
            "deepseek41.attention.key_length": 512,
            "deepseek41.attention.value_length": 512,
            "deepseek41.rope.dimension_count": 64,
            "deepseek41.attention.q_lora_rank": 1280,
            "deepseek41.attention.output_lora_rank": 1024,
            "deepseek41.attention.output_group_count": 8,
            "deepseek41.attention.sliding_window": 128,
            "deepseek41.attention.indexer.head_count": 32,
            "deepseek41.attention.indexer.key_length": 128,
            "deepseek41.attention.indexer.top_k": 512,
            "deepseek41.attention.compress_ratios": [0, 0, 0, 0, 0],
            "deepseek41.hyper_connection.count": 4,
            "deepseek41.hyper_connection.sinkhorn_iterations": 20,
            "deepseek41.attention.layer_norm_rms_epsilon": 1e-20,
            "deepseek41.expert_count": N_EXPERT,
            "deepseek41.expert_used_count": 2,
            "deepseek41.expert_feed_forward_length": FF,
            "deepseek41.expert_shared_count": 1,
            "deepseek41.expert_weights_scale": 1.5,
            "deepseek41.swiglu_clamp_exp": [10.0, 10.0],
            "deepseek41.ple.layers": [0, 1],
            "deepseek41.ple.ngram_size": 4,
            "deepseek41.ple.heads_per_ngram": 2,
            "deepseek41.ple.layer_multipliers": [3, 5, 7, 11, 13, 17, 19, 23],
            "deepseek41.ple.head_vocab_sizes": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
            "deepseek41.ple.head_offsets": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
            "deepseek41.embedding_length_per_layer_input": 256,
            "deepseek41.engram.pad_token_id": 0,
            "deepseek41.engram.token_map": [10, 11, 12, 13, 14, 15, 16, 17],
            "tokenizer.ggml.tokens": ["a", "b", "c", "d"],
            "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.token_type": [1, 1, 1, 1]
        });
        // Packer copies only GEOMETRY_KEYS into meta.geometry, stripped of the prefix.
        let geometry = serde_json::json!({
            "block_count": N_LAYERS,
            "context_length": 1_048_576,
            "embedding_length": HIDDEN,
            "attention.head_count": 64,
            "attention.head_count_kv": 1,
            "attention.key_length": 512,
            "attention.value_length": 512,
            "attention.q_lora_rank": 1280,
            "attention.sliding_window": 128,
            "attention.output_group_count": 8,
            "attention.output_lora_rank": 1024,
            "rope.dimension_count": 64,
            "attention.layer_norm_rms_epsilon": 1e-20,
            "expert_count": N_EXPERT,
            "expert_used_count": 2,
            "expert_shared_count": 1,
            "expert_feed_forward_length": FF,
            "expert_weights_scale": 1.5,
            "swiglu_clamp_exp": [10.0, 10.0],
            "attention.indexer.head_count": 32,
            "attention.indexer.key_length": 128,
            "attention.indexer.top_k": 512,
            "attention.compress_ratios": [0, 0, 0, 0, 0],
            "hyper_connection.count": 4,
            "hyper_connection.sinkhorn_iterations": 20
        });
        let mut meta = serde_json::json!({
            "format": "basalt",
            "version": 2,
            "name": "Tiny-DSv41",
            "converter": {"tool": "tools/pack_deepseek41_basalt.py"},
            "sources": [],
            "gguf_kv": kv,
            "tensors": {
                "token_embd.weight": {
                    "type": "Q8_0", "type_id": 8, "shape": [HIDDEN, 4],
                    "bytes": 4096, "offset": 0
                },
                "blk.0.attn_norm.weight": {
                    "type": "F32", "type_id": 0, "shape": [HIDDEN],
                    "bytes": 4096, "offset": 4096
                },
                "per_layer_token_embd.weight": {
                    "type": "IQ4_NL", "type_id": 20, "shape": [256, 24],
                    "bytes": 24 * 144, "offset": 0, "section": "engram"
                }
            },
            "conversions": {"compat_bf16": false, "tensors": []},
            "license": {"name": "MIT", "text": "MIT"},
            "arch": "deepseek41",
            "geometry": geometry,
            "engram": engram_meta_json(),
            "experts_layout": {
                "version": version,
                "n_expert": N_EXPERT,
                "total": layout_total,
                "columns": columns
            },
            "mtp": null,
            "vision": null
        });
        if let Some(ds) = dspark {
            meta["dspark"] = ds;
        }
        meta
    }

    fn role_bytes(type_id: i32) -> u64 {
        ggml_type_bytes(type_id, (HIDDEN * FF) as u64).unwrap()
    }

    fn pattern(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((seed * 29 + i * 7 + 1) % 251) as u8)
            .collect()
    }

    struct LayoutBuild {
        version: u32,
        columns: Vec<&'static str>,
        text: String,
        experts: Vec<u8>,
        specs: Vec<ExpertSpec>,
    }

    #[derive(Clone, Copy)]
    struct ExpertSpec {
        layer: usize,
        expert: usize,
        gate: i32,
        up: i32,
        down: i32,
        offset: u64,
        blob: u64,
    }

    fn build_layout_v5(types: &[(i32, i32, i32)]) -> LayoutBuild {
        let mut text = format!(
            "# experts v5: layer gu_type d_type offset blob_bytes (n_expert {N_EXPERT}, total 0)\n"
        );
        let mut experts = Vec::new();
        let mut specs = Vec::new();
        let mut off = 0u64;
        let mut lines = String::new();
        for (l, &(gate, up, down)) in types.iter().enumerate() {
            assert_eq!(gate, up);
            let blob = role_bytes(gate) + role_bytes(up) + role_bytes(down);
            lines.push_str(&format!("{l} {gate} {down} {off} {blob}\n"));
            for e in 0..N_EXPERT {
                let data = pattern(blob as usize, l * 100 + e);
                experts.extend_from_slice(&data);
                specs.push(ExpertSpec {
                    layer: l,
                    expert: e,
                    gate,
                    up,
                    down,
                    offset: off + e as u64 * blob,
                    blob,
                });
            }
            off += blob * N_EXPERT as u64;
        }
        text = text.replace("total 0", &format!("total {off}"));
        text.push_str(&lines);
        LayoutBuild {
            version: 5,
            columns: vec!["layer", "gu_type", "d_type", "offset", "blob_bytes"],
            text,
            experts,
            specs,
        }
    }

    fn build_layout_v7(types: &[(i32, i32, i32)]) -> LayoutBuild {
        let mut text = format!(
            "# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert {N_EXPERT}, total 0)\n"
        );
        let mut experts = Vec::new();
        let mut specs = Vec::new();
        let mut off = 0u64;
        let mut lines = String::new();
        for (l, &(gate, up, down)) in types.iter().enumerate() {
            let blob = role_bytes(gate) + role_bytes(up) + role_bytes(down);
            lines.push_str(&format!("{l} {gate} {down} {off} {blob} {up}\n"));
            for e in 0..N_EXPERT {
                let data = pattern(blob as usize, l * 100 + e);
                experts.extend_from_slice(&data);
                specs.push(ExpertSpec {
                    layer: l,
                    expert: e,
                    gate,
                    up,
                    down,
                    offset: off + e as u64 * blob,
                    blob,
                });
            }
            off += blob * N_EXPERT as u64;
        }
        text = text.replace("total 0", &format!("total {off}"));
        text.push_str(&lines);
        LayoutBuild {
            version: 7,
            columns: vec![
                "layer",
                "gu_type",
                "d_type",
                "offset",
                "blob_bytes",
                "up_type",
            ],
            text,
            experts,
            specs,
        }
    }

    fn build_layout_v8(types: &[Vec<(i32, i32, i32)>]) -> LayoutBuild {
        let mut text = format!(
            "# experts v8: layer expert gate_type up_type down_type offset blob_bytes (n_expert {N_EXPERT}, total 0)\n"
        );
        let mut experts = Vec::new();
        let mut specs = Vec::new();
        let mut off = 0u64;
        let mut lines = String::new();
        for (l, layer_types) in types.iter().enumerate() {
            assert_eq!(layer_types.len(), N_EXPERT);
            for (e, &(gate, up, down)) in layer_types.iter().enumerate() {
                let blob = role_bytes(gate) + role_bytes(up) + role_bytes(down);
                lines.push_str(&format!("{l} {e} {gate} {up} {down} {off} {blob}\n"));
                experts.extend_from_slice(&pattern(blob as usize, l * 100 + e));
                specs.push(ExpertSpec {
                    layer: l,
                    expert: e,
                    gate,
                    up,
                    down,
                    offset: off,
                    blob,
                });
                off += blob;
            }
        }
        text = text.replace("total 0", &format!("total {off}"));
        text.push_str(&lines);
        LayoutBuild {
            version: 8,
            columns: vec![
                "layer",
                "expert",
                "gate_type",
                "up_type",
                "down_type",
                "offset",
                "blob_bytes",
            ],
            text,
            experts,
            specs,
        }
    }

    fn write_pack(
        path: &Path,
        layout: &LayoutBuild,
        dspark: Option<Value>,
        dspark_sections: &[(&str, Vec<u8>)],
    ) {
        let mut meta = base_meta(
            layout.version,
            &layout.columns,
            layout.experts.len() as u64,
            dspark,
        );
        if layout.version == 8 {
            meta["hybrid"] = serde_json::json!({"enabled": true, "hot_count": 2});
        }
        let mut sections: Vec<(String, Vec<u8>)> = vec![
            ("tokenizer/vocab.json".into(), b"{\"a\":0,\"b\":1}".to_vec()),
            ("tokenizer/merges.txt".into(), b"a b".to_vec()),
            ("tokenizer/token_type.json".into(), b"[1,1]".to_vec()),
            ("tokenizer/tokenizer.json".into(), b"{}".to_vec()),
            ("dense".into(), vec![0u8; 64]),
            ("dense.index".into(), b"# dense index v3\n".to_vec()),
            ("experts".into(), layout.experts.clone()),
            ("experts.layout".into(), layout.text.clone().into_bytes()),
            ("gguf".into(), vec![0u8; 8192]),
            ("engram".into(), engram_bytes()),
        ];
        for (name, data) in dspark_sections {
            sections.push(((*name).to_string(), data.clone()));
        }
        sections.push(("meta".into(), serde_json::to_vec(&meta).unwrap()));
        write_basalt(path, &sections);
    }

    fn assert_engram_and_hash(pack: &BasaltContainer, engram_raw: &[u8]) {
        let et = pack.engram_table().expect("engram table spec");
        let sec = pack.sections().get("engram").unwrap();
        assert_eq!(et.section, "engram");
        assert_eq!(et.file_offset, sec.offset);
        assert_eq!(et.file_offset % 4096, 0);
        assert_eq!(et.file_offset % SECTION_ALIGN, 0);
        assert_eq!(et.row_bytes, 144);
        assert_eq!(et.row_values, 256);
        assert_eq!(et.type_id, 20);
        assert_eq!(et.layer_ids, vec![0, 1]);
        assert_eq!(et.rows_per_layer, vec![12, 12]);
        assert_eq!(et.n_gram, 4);
        assert_eq!(et.n_heads, 2);
        assert_eq!(et.n_cols(), N_COLS);
        assert_eq!(et.pad_token_id, 0);
        assert_eq!(et.token_map, vec![10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(et.total_rows(), 24);
        assert!(pack.verify_section_sha256("engram").unwrap());

        // Raw row reads hit the exact bytes in the section.
        let mut rows = vec![0u8; 3 * 144];
        pack.read_engram_rows_raw(&[0, 5, 23], &mut rows).unwrap();
        for (k, rid) in [0usize, 5, 23].iter().enumerate() {
            assert_eq!(
                &rows[k * 144..(k + 1) * 144],
                &engram_raw[rid * 144..(rid + 1) * 144]
            );
        }
        assert!(pack
            .read_engram_rows_raw(&[24], &mut vec![0u8; 144])
            .is_err());

        // Prefix-safe hash: every split of a prompt reproduces the full pass,
        // for both Engram layers; snapshots reject a mutated prefix tail.
        let p = et.hash_params().unwrap();
        p.validate().unwrap();
        assert_eq!(p.n_cols(), N_COLS);
        let prompt: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3];
        for e in 0..2usize {
            let full = p.row_ids(e, &prompt, 0, None).unwrap();
            for &rid in &full {
                if e == 0 {
                    assert!(rid < 12, "layer 0 row {rid} out of range");
                } else {
                    assert!((12..24).contains(&rid), "layer 1 row {rid} out of range");
                }
            }
            for split in 0..=prompt.len() {
                let mut st = EngramTokenState::new(4).unwrap();
                st.set_from_prefix(&prompt, split as u64).unwrap();
                let prev = if split == 0 { None } else { Some(st.prev()) };
                let tail = p.row_ids(e, &prompt[split..], split as i64, prev).unwrap();
                assert_eq!(tail, full[split * N_COLS..], "split {split} layer {e}");
                assert_eq!(
                    st.rows_for_block(&p, e, &prompt[split..]).unwrap(),
                    tail,
                    "state path split {split} layer {e}"
                );
            }
            // Snapshot restore and stale-history rejection.
            let mut st = EngramTokenState::new(4).unwrap();
            st.hash_and_commit(&p, e, &prompt[..9]).unwrap();
            let snap = SlotEngramSnapshot::capture(&st, &prompt[..9]).unwrap();
            let mut extended = prompt[..9].to_vec();
            extended.extend_from_slice(&[5, 6, 7]);
            let restored = snap.restore(&extended).unwrap();
            let mut restored = restored;
            assert_eq!(
                restored.hash_and_commit(&p, e, &extended[9..]).unwrap(),
                p.row_ids(e, &extended, 0, None).unwrap()[9 * N_COLS..]
            );
            let mut mutated = prompt[..9].to_vec();
            mutated[8] = 7; // was 0
            mutated.extend_from_slice(&[5, 6, 7]);
            assert!(snap.restore(&mutated).is_err());
        }
    }

    #[test]
    fn open_synthetic_deepseek41_v7_pack_end_to_end() {
        let layout = build_layout_v7(&[(29, 16, 19), (29, 29, 29)]);
        let path = unique_tmp("v7");
        write_pack(&path, &layout, None, &[]);
        let pack = BasaltContainer::open(&path).expect("open v7 DSv41 pack");
        assert_eq!(pack.arch(), ModelArch::DeepSeek41);
        let g = pack.deepseek41_geometry().expect("deepseek41 geometry");
        assert_eq!(g.n_layers, N_LAYERS);
        assert_eq!(g.n_embd, HIDDEN);
        assert_eq!(g.n_head, 64);
        assert_eq!(g.n_head_kv, 1);
        assert_eq!(g.head_dim, 512);
        assert_eq!(g.n_expert, N_EXPERT);
        assert_eq!(g.n_expert_used, 2);
        assert_eq!(g.n_ff_exp, FF);
        assert_eq!(g.compress_ratios, vec![0, 0]);
        assert_eq!(g.engram_layer_ids, vec![0, 1]);
        assert_eq!(g.engram_num_embeddings, vec![12, 12]);
        assert_eq!(g.engram_max_ngram_size, 4);
        assert_eq!(g.engram_n_heads, 2);
        assert_eq!(g.engram_head_dim, 256);
        assert_eq!(g.dspark_block_size, 5);
        assert_eq!(g.dspark_target_layer_ids, vec![1]);
        assert_eq!(g.engram_n_cols(), N_COLS);
        assert!(g.dense_total_params() > 0);
        // Compatibility geometry mirrors the 40-layer unrolled stack semantics.
        let cg = pack.geometry();
        assert_eq!(cg.arch, ModelArch::DeepSeek41);
        assert_eq!(cg.n_layers, N_LAYERS);
        assert_eq!(cg.loop_start, N_LAYERS);
        assert_eq!(cg.loop_end, N_LAYERS);
        assert_eq!(cg.loop_passes, 1);
        assert_eq!(cg.swa_pattern, vec![true, true]);
        assert_eq!(cg.visits.len(), N_LAYERS);

        // v7 per-layer mixed types keep independent gate/up/down types.
        let l0 = pack.expert_layer(0).unwrap();
        assert_eq!((l0.gu_type, l0.up_type, l0.d_type), (29, 16, 19));
        assert!(!l0.per_expert);
        let blob0 = role_bytes(29) + role_bytes(16) + role_bytes(19);
        let blob1 = 3 * role_bytes(29);
        assert_eq!(l0.blob_bytes, blob0);
        assert_eq!(pack.expert_layer(1).unwrap().blob_bytes, blob1);
        assert_eq!(
            (
                pack.expert_layer(1).unwrap().gu_type,
                pack.expert_layer(1).unwrap().up_type
            ),
            (29, 29)
        );

        let exp_sec = pack.sections().get("experts").unwrap();
        for spec in &layout.specs {
            let d = pack.expert_descriptor(spec.layer, spec.expert).unwrap();
            assert_eq!(
                (d.gate_type, d.up_type, d.down_type),
                (spec.gate, spec.up, spec.down)
            );
            assert_eq!(
                (d.gate_bytes, d.up_bytes, d.down_bytes),
                (
                    role_bytes(spec.gate),
                    role_bytes(spec.up),
                    role_bytes(spec.down)
                )
            );
            assert_eq!(d.blob_bytes, spec.blob);
            assert_eq!(d.section_offset, spec.offset);
            assert_eq!(d.file_offset, exp_sec.offset + spec.offset);
            let mut got = vec![0u8; spec.blob as usize];
            pack.read_expert_blob_into(spec.layer, spec.expert, &mut got)
                .unwrap();
            let off = spec.offset as usize;
            assert_eq!(
                got.as_slice(),
                &layout.experts[off..off + spec.blob as usize],
                "expert ({},{})",
                spec.layer,
                spec.expert
            );
        }

        assert_engram_and_hash(&pack, &engram_bytes());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_deepseek41_v5_pack_uniform_types() {
        let layout = build_layout_v5(&[(29, 29, 29), (29, 29, 29)]);
        let path = unique_tmp("v5");
        write_pack(&path, &layout, None, &[]);
        let pack = BasaltContainer::open(&path).expect("open v5 DSv41 pack");
        let blob = 3 * role_bytes(29);
        for l in 0..N_LAYERS {
            let s = pack.expert_layer(l).unwrap();
            assert_eq!((s.gu_type, s.up_type, s.d_type), (29, 29, 29));
            assert_eq!(s.blob_bytes, blob);
            assert!(!s.per_expert);
            let d = pack.expert_descriptor(l, 3).unwrap();
            assert_eq!(
                d.section_offset,
                l as u64 * N_EXPERT as u64 * blob + 3 * blob
            );
            assert_eq!(d.gate_bytes, role_bytes(29));
        }
        assert_engram_and_hash(&pack, &engram_bytes());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_deepseek41_v8_hybrid_per_expert_layout() {
        // Hot and cold sources have different types, so every expert has its own
        // offset and blob length.
        let layer0 = vec![(16, 17, 22), (29, 29, 19), (29, 16, 19), (19, 29, 22)];
        let layer1 = vec![(29, 29, 29), (16, 16, 16), (17, 22, 29), (19, 16, 29)];
        let layout = build_layout_v8(&[layer0, layer1]);
        let path = unique_tmp("v8");
        write_pack(&path, &layout, None, &[]);
        let pack = BasaltContainer::open(&path).expect("open v8 DSv41 pack");
        assert_eq!(pack.arch(), ModelArch::DeepSeek41);
        let exp_sec = pack.sections().get("experts").unwrap();
        // Per-layer summary marks per-expert layout and uses the first expert.
        for l in 0..N_LAYERS {
            assert!(pack.expert_layer(l).unwrap().per_expert);
        }
        for spec in &layout.specs {
            let d = pack.expert_descriptor(spec.layer, spec.expert).unwrap();
            assert_eq!(
                (d.gate_type, d.up_type, d.down_type),
                (spec.gate, spec.up, spec.down)
            );
            assert_eq!(d.blob_bytes, spec.blob);
            assert_eq!(d.section_offset, spec.offset);
            assert_eq!(d.file_offset, exp_sec.offset + spec.offset);
            assert_eq!(d.gate_bytes + d.up_bytes + d.down_bytes, d.blob_bytes);
            let mut got = vec![0u8; spec.blob as usize];
            pack.read_expert_blob_into(spec.layer, spec.expert, &mut got)
                .unwrap();
            let off = spec.offset as usize;
            assert_eq!(
                got.as_slice(),
                &layout.experts[off..off + spec.blob as usize],
                "hybrid expert ({},{})",
                spec.layer,
                spec.expert
            );
        }
        // Expert 0 of layer 0 and expert 1 of layer 0 have different lengths.
        let d0 = pack.expert_descriptor(0, 0).unwrap();
        let d1 = pack.expert_descriptor(0, 1).unwrap();
        assert_ne!(d0.blob_bytes, d1.blob_bytes);
        assert_eq!(d1.section_offset, d0.section_offset + d0.blob_bytes);
        assert_engram_and_hash(&pack, &engram_bytes());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_deepseek41_with_plain_and_nvfp4_dspark() {
        let layout = build_layout_v7(&[(29, 29, 29), (29, 29, 29)]);
        // Plain dspark/gguf.
        let path = unique_tmp("dspark_plain");
        let dspark_meta = serde_json::json!({
            "section": "dspark/gguf",
            "bytes": 64,
            "architecture": "dflash"
        });
        write_pack(
            &path,
            &layout,
            Some(dspark_meta),
            &[("dspark/gguf", vec![0xabu8; 64])],
        );
        let pack = BasaltContainer::open(&path).expect("open plain dspark pack");
        let ds = pack.dspark_section().expect("dspark spec");
        assert_eq!(ds.section, "dspark/gguf");
        assert_eq!(ds.bytes, 64);
        assert_eq!(ds.architecture, "dflash");
        assert!(ds.nvfp4.is_none());
        assert_eq!(
            ds.file_offset,
            pack.sections().get("dspark/gguf").unwrap().offset
        );
        let _ = std::fs::remove_file(&path);

        // NVFP4 repacked dspark with two stages, 4 experts, blob 36 bytes.
        let path = unique_tmp("dspark_nvfp4");
        let blob = 36u64;
        let nv_total = 2 * N_EXPERT as u64 * blob;
        let layout_text = format!(
            "# dspark experts v1: stage gate_type up_type down_type offset blob_bytes (n_expert {N_EXPERT}, total {nv_total})\n0 40 40 40 0 {blob}\n1 40 40 40 {} {blob}\n",
            N_EXPERT as u64 * blob
        );
        let dspark_meta = serde_json::json!({
            "section": "dspark/gguf",
            "bytes": 128,
            "architecture": "dflash",
            "nvfp4": {
                "section": "dspark/experts",
                "layout": "dspark/experts.layout",
                "type": "NVFP4",
                "type_id": 40,
                "stages": [0, 1],
                "n_expert": N_EXPERT,
                "blob_bytes": blob,
                "tail": "fp32 {s_gate, s_up, s_down, 0} per expert",
                "original_expert_bytes": 1000,
                "nvfp4_expert_bytes": nv_total,
                "saved_bytes": 1000 - nv_total,
                "dspark_gguf_bytes": 128,
                "kept_tensors": ["fc.weight"]
            }
        });
        write_pack(
            &path,
            &layout,
            Some(dspark_meta),
            &[
                ("dspark/gguf", vec![0x11u8; 128]),
                ("dspark/experts", vec![0x22u8; nv_total as usize]),
                ("dspark/experts.layout", layout_text.into_bytes()),
            ],
        );
        let pack = BasaltContainer::open(&path).expect("open nvfp4 dspark pack");
        let ds = pack.dspark_section().expect("dspark spec");
        let nv = ds.nvfp4.as_ref().expect("nvfp4 spec");
        assert_eq!(nv.section, "dspark/experts");
        assert_eq!(nv.layout, "dspark/experts.layout");
        assert_eq!(nv.type_name, "NVFP4");
        assert_eq!(nv.type_id, 40);
        assert_eq!(nv.stages, vec![0, 1]);
        assert_eq!(nv.n_expert, N_EXPERT);
        assert_eq!(nv.blob_bytes, blob);
        assert_eq!(nv.kept_tensors, vec!["fc.weight".to_string()]);
        assert_eq!(ds.stage_layout.len(), 2);
        let nv_sec = pack.sections().get("dspark/experts").unwrap();
        assert_eq!(ds.stage_layout[0].section_offset, 0);
        assert_eq!(ds.stage_layout[0].file_offset, nv_sec.offset);
        assert_eq!(ds.stage_layout[1].section_offset, N_EXPERT as u64 * blob);
        assert_eq!(
            ds.stage_layout[1].file_offset,
            nv_sec.offset + N_EXPERT as u64 * blob
        );
        assert_eq!(
            (
                ds.stage_layout[0].gate_type,
                ds.stage_layout[0].up_type,
                ds.stage_layout[0].down_type
            ),
            (40, 40, 40)
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn open_synthetic_deepseek41_rejects_bad_metadata() {
        let layout = build_layout_v7(&[(29, 29, 29), (29, 29, 29)]);
        // Missing engram section.
        let path = unique_tmp("no_engram");
        let mut sections = vec![
            ("experts".to_string(), layout.experts.clone()),
            (
                "experts.layout".to_string(),
                layout.text.clone().into_bytes(),
            ),
            ("gguf".to_string(), vec![0u8; 8192]),
        ];
        let meta = base_meta(
            layout.version,
            &layout.columns,
            layout.experts.len() as u64,
            None,
        );
        sections.push(("meta".to_string(), serde_json::to_vec(&meta).unwrap()));
        write_basalt(&path, &sections);
        let err = BasaltContainer::open(&path)
            .err()
            .expect("missing engram must fail");
        assert!(err.to_string().contains("engram"), "unexpected: {err}");
        let _ = std::fs::remove_file(&path);

        // Compress ratios of a wrong length must fail loudly.
        let path = unique_tmp("bad_ratios");
        let mut meta = base_meta(
            layout.version,
            &layout.columns,
            layout.experts.len() as u64,
            None,
        );
        meta["geometry"]["attention.compress_ratios"] = serde_json::json!([0, 2, 1, 0, 0, 0]);
        meta["gguf_kv"]["deepseek41.attention.compress_ratios"] =
            serde_json::json!([0, 2, 1, 0, 0, 0]);
        write_pack_with_meta(&path, &layout, meta);
        let err = BasaltContainer::open(&path)
            .err()
            .expect("bad ratios must fail");
        assert!(
            err.to_string().contains("compress_ratios"),
            "unexpected: {err}"
        );
        let _ = std::fs::remove_file(&path);

        // A v7 layout blob_bytes that disagrees with the type geometry must fail.
        let path = unique_tmp("bad_blob");
        let mut bad_layout = layout.clone_for_bad_blob();
        bad_layout.text = bad_layout.text.replacen(
            &format!(
                "{} 0 {} ",
                29,
                role_bytes(29) + role_bytes(16) + role_bytes(19)
            ),
            &format!("{} 0 {} ", 29, 12345),
            1,
        );
        // Simpler: rebuild text with one wrong blob value.
        let lines: Vec<&str> = layout.text.lines().collect();
        let mut rebuilt = String::from(lines[0]);
        rebuilt.push('\n');
        for line in &lines[1..] {
            let mut parts: Vec<String> = line.split_whitespace().map(|s| s.to_string()).collect();
            if parts[0] == "0" {
                parts[4] = "12345".to_string();
            }
            rebuilt.push_str(&parts.join(" "));
            rebuilt.push('\n');
        }
        bad_layout.text = rebuilt;
        write_pack(&path, &bad_layout, None, &[]);
        let err = BasaltContainer::open(&path)
            .err()
            .expect("bad blob must fail");
        assert!(err.to_string().contains("blob_bytes"), "unexpected: {err}");
        let _ = std::fs::remove_file(&path);
    }

    fn write_pack_with_meta(path: &Path, layout: &LayoutBuild, meta: Value) {
        let sections: Vec<(String, Vec<u8>)> = vec![
            ("experts".into(), layout.experts.clone()),
            ("experts.layout".into(), layout.text.clone().into_bytes()),
            ("gguf".into(), vec![0u8; 8192]),
            ("engram".into(), engram_bytes()),
            ("meta".into(), serde_json::to_vec(&meta).unwrap()),
        ];
        write_basalt(path, &sections);
    }

    impl LayoutBuild {
        fn clone_for_bad_blob(&self) -> LayoutBuild {
            LayoutBuild {
                version: self.version,
                columns: self.columns.clone(),
                text: self.text.clone(),
                experts: self.experts.clone(),
                specs: self.specs.clone(),
            }
        }
    }

    fn small_hash_params() -> EngramHashParams {
        EngramHashParams {
            n_gram: 4,
            n_head: 2,
            pad_token_id: 0,
            token_map: vec![10, 11, 12, 13, 14, 15],
            mult: vec![3, 5, 7, 11],
            primes: vec![101, 103, 107, 109, 113, 127],
            offsets: vec![0, 1000, 2000, 3000, 4000, 5000],
            rows_per_layer: vec![6000],
            row_bytes: 144,
        }
    }

    #[test]
    fn engram_hash_matches_reference_vectors_and_rejects_bad_inputs() {
        let p = small_hash_params();
        p.validate().unwrap();
        assert_eq!(p.n_cols(), 6);
        let a = p.row_ids(0, &[1, 2, 3, 4], 0, None).unwrap();
        assert_eq!(
            a,
            vec![
                19, 1019, 2085, 3085, 4059, 5059, 19, 1019, 2085, 3085, 4059, 5059, 27, 1027, 2086,
                3086, 4056, 5056, 6, 1004, 2063, 3063, 4070, 5070
            ]
        );
        let b = p.row_ids(0, &[3, 4], 4, Some(&[1, 2, 3])).unwrap();
        assert_eq!(
            b,
            vec![1, 1102, 2050, 3050, 4075, 5075, 6, 1004, 2048, 3048, 4067, 5053]
        );
        let c = p.row_ids(0, &[1, 99, 3], 3, Some(&[0, 1, 2])).unwrap();
        assert_eq!(
            c,
            vec![
                29, 1029, 2080, 3080, 4062, 5062, 44, 1044, 2106, 3106, 4004, 5004, 21, 1021, 2083,
                3083, 4061, 5061
            ]
        );
        let d = p.row_ids(0, &[0, 1], 0, None).unwrap();
        assert_eq!(
            d,
            vec![44, 1044, 2106, 3106, 4004, 5004, 19, 1019, 2085, 3085, 4059, 5059]
        );

        assert!(p.row_ids(1, &[1], 0, None).is_err());
        assert!(p.row_ids(0, &[1], 0, Some(&[1, 2])).is_err());
        assert!(p.row_ids(0, &[1], -1, None).is_err());
        let mut q = small_hash_params();
        q.primes[0] = 0;
        assert!(q.validate().is_err());
        let mut q = small_hash_params();
        q.offsets[0] = 6000;
        assert!(q.validate().is_err());
    }
}
