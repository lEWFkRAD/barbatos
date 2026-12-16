//! Qwen4 metadata / geometry parsing from BASALTMF `meta` + `gguf_kv`.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};
use serde_json::Value;

use crate::traits::{LoopModelGeometry, ModelArch, PleTableSpec, Qwen4ModelGeometry};

use super::{SectionEntry, MAX_PLE_ROW_BYTES};

pub(crate) fn parse_qwen4_meta(
    arch_str: &str,
    meta: &Value,
    kv: &serde_json::Map<String, Value>,
    sections: &BTreeMap<String, SectionEntry>,
) -> Result<(LoopModelGeometry, Qwen4ModelGeometry, usize)> {
    let is_exp = arch_str == "qwen4exp";
    let pfx = if is_exp { "qwen4exp" } else { "qwen4_moe" };
    let get_qu = |suffix: &str| -> Result<usize> {
        let key = format!("{pfx}.{suffix}");
        kv.get(&key)
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .ok_or_else(|| anyhow!("missing gguf_kv '{key}'"))
    };
    let get_qf = |suffix: &str, default: f32| -> f32 {
        let key = format!("{pfx}.{suffix}");
        kv.get(&key)
            .and_then(|v| v.as_f64())
            .map(|x| x as f32)
            .unwrap_or(default)
    };
    let n_layers = get_qu("block_count")?;
    let n_embd = get_qu("embedding_length")?;
    let n_vocab = get_qu("vocab_size")
        .ok()
        .or_else(|| {
            kv.get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
        })
        .unwrap_or(248320);
    let context_length = get_qu("context_length").unwrap_or(1048576);
    let hc_count = if is_exp {
        get_qu("hyper_connection.count").unwrap_or(4)
    } else {
        get_qu("hc_count").unwrap_or(4)
    };
    let hc_lowrank = if is_exp {
        get_qu("hyper_connection.low_rank").unwrap_or(256)
    } else {
        get_qu("hc_lowrank").unwrap_or(256)
    };
    let n_head = get_qu("attention.head_count")?;
    let n_head_kv = get_qu("attention.head_count_kv")?;
    let head_dim = get_qu("attention.key_length")?;
    let rms_eps = get_qf("attention.layer_norm_rms_epsilon", 1e-6);
    let full_pattern: Vec<bool> = if let Some(arr) = kv
        .get("qwen4_moe.attention.full_pattern")
        .and_then(|v| v.as_array())
    {
        arr.iter()
            .map(|x| x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
            .collect()
    } else if let Some(arr) = kv
        .get("qwen4exp.attention.recurrent_layers")
        .and_then(|v| v.as_array())
    {
        arr.iter()
            .map(|x| !x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
            .collect()
    } else {
        bail!("missing qwen4_moe.attention.full_pattern / qwen4exp.attention.recurrent_layers");
    };
    if full_pattern.len() != n_layers {
        bail!(
            "full_pattern length {} != n_layers {}",
            full_pattern.len(),
            n_layers
        );
    }
    let (loop_start, loop_end, loop_passes, loop_alpha, loop_blend) = if is_exp {
        (
            get_qu("loop.start").unwrap_or(0),
            get_qu("loop.end").unwrap_or(0),
            get_qu("loop.count").unwrap_or(1),
            get_qf("loop.alpha", 0.0),
            kv.get("qwen4exp.loop.blend")
                .and_then(|v| v.as_str())
                .unwrap_or("none")
                .to_string(),
        )
    } else {
        (
            get_qu("loop.start").unwrap_or(16),
            get_qu("loop.end").unwrap_or(24),
            get_qu("loop.count").unwrap_or(2),
            get_qf("loop.alpha", 0.35),
            kv.get("qwen4_moe.loop.blend")
                .and_then(|v| v.as_str())
                .unwrap_or("exit")
                .to_string(),
        )
    };
    let n_expert = get_qu("expert_count").unwrap_or(256);
    let n_expert_used = get_qu("expert_used_count").unwrap_or(8);
    let n_ff_exp = get_qu("expert_feed_forward_length").unwrap_or(512);
    let n_ff_shared = if is_exp {
        get_qu("expert_shared_feed_forward_length").unwrap_or(512)
    } else {
        get_qu("shared_expert_feed_forward_length").unwrap_or(512)
    };

    let (qvisits, num_linear_visits, num_full_visits) = Qwen4ModelGeometry::build_visits(
        n_layers,
        loop_start,
        loop_end,
        loop_passes,
        &full_pattern,
    );
    let parse_i64_arr = |key: &str| -> Option<Vec<i64>> {
        kv.get(key)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
    };
    let ple_multipliers = parse_i64_arr("qwen4exp.ple.layer_multipliers")
        .filter(|v| v.len() == 3)
        .map(|v| [v[0], v[1], v[2]]);
    let ple_offsets = parse_i64_arr("qwen4exp.ple.head_offsets")
        .filter(|v| v.len() == 16)
        .map(|v| v.try_into().unwrap());
    let ple_vocab_sizes = parse_i64_arr("qwen4exp.ple.head_vocab_sizes")
        .filter(|v| v.len() == 16)
        .map(|v| v.try_into().unwrap());

    let ple = if let Some(sec) = sections.get("ple") {
        let dim = kv
            .get("qwen4_moe.ple.embed_dim")
            .and_then(|v| v.as_u64())
            .map(|v| (v as usize) / 16)
            .unwrap_or(128);
        let row_bytes = kv
            .get("qwen4_moe.ple.row_bytes")
            .and_then(|v| v.as_u64())
            .map(usize::try_from)
            .transpose()
            .map_err(|_| anyhow!("qwen4_moe.ple.row_bytes overflows usize"))?
            .unwrap_or(72);
        if dim == 0 || dim % 32 != 0 {
            bail!("invalid PLE dim {dim} (must be positive multiple of 32)");
        }
        let q4_row_bytes = (dim / 32)
            .checked_mul(18)
            .ok_or_else(|| anyhow!("PLE Q4_0 row byte calculation overflow"))?;
        let q8_row_bytes = (dim / 32)
            .checked_mul(34)
            .ok_or_else(|| anyhow!("PLE Q8_0 row byte calculation overflow"))?;
        let bf16_row_bytes = dim
            .checked_mul(2)
            .ok_or_else(|| anyhow!("PLE BF16 row byte calculation overflow"))?;
        if row_bytes == 0
            || row_bytes > MAX_PLE_ROW_BYTES
            || (row_bytes != q4_row_bytes
                && row_bytes != q8_row_bytes
                && row_bytes != bf16_row_bytes)
        {
            bail!(
                "invalid PLE row_bytes {row_bytes} (expected {q4_row_bytes} for Q4_0, {q8_row_bytes} for Q8_0, or {bf16_row_bytes} for BF16, max {MAX_PLE_ROW_BYTES})"
            );
        }
        let total_rows = kv
            .get("qwen4_moe.ple.total_rows")
            .and_then(|v| v.as_u64())
            .unwrap_or(sec.bytes / (row_bytes as u64));
        let ple_bytes_needed = total_rows
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("PLE total_rows * row_bytes overflow"))?;
        if ple_bytes_needed > sec.bytes {
            bail!(
                "PLE table size ({total_rows} * {row_bytes} = {ple_bytes_needed} B) exceeds 'ple' section bytes ({})",
                sec.bytes
            );
        }
        Some(PleTableSpec {
            section: "ple".to_string(),
            file_offset: sec.offset,
            total_rows,
            dim,
            row_bytes,
            layer_idx: get_qu("ple.layer_idx").unwrap_or(1),
            ngram_size: get_qu("ple.ngram_size").unwrap_or(3),
            heads_per_ngram: get_qu("ple.heads_per_ngram").unwrap_or(8),
            conv_kernel: get_qu("ple.conv_kernel").unwrap_or(4),
            conv_dilation: get_qu("ple.conv_dilation").unwrap_or(3),
            multipliers: ple_multipliers,
            offsets: ple_offsets,
            vocab_sizes: ple_vocab_sizes,
        })
    } else if let (Some(gguf_sec), Some(ple_t)) = (
        sections.get("gguf"),
        meta.get("tensors")
            .and_then(|t| t.get("per_layer_token_embd.weight")),
    ) {
        let rel_off = ple_t.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
        let t_bytes = ple_t.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        let shape: Vec<u64> = ple_t
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        let dim = shape.first().copied().unwrap_or(128) as usize;
        let total_rows = shape.get(1).copied().unwrap_or(0);
        let type_id = ple_t.get("type_id").and_then(|v| v.as_i64()).unwrap_or(8) as i32;
        if dim == 0 || dim % 32 != 0 {
            bail!("invalid gguf PLE dim {dim} (must be positive multiple of 32)");
        }
        let row_bytes = match type_id {
            2 => (dim / 32) * 18,  // Q4_0
            8 => (dim / 32) * 34,  // Q8_0
            30 => dim * 2,         // BF16
            other => bail!("unsupported per_layer_token_embd.weight type_id {other}"),
        };
        if row_bytes > MAX_PLE_ROW_BYTES {
            bail!("gguf PLE row_bytes {row_bytes} exceeds MAX_PLE_ROW_BYTES {MAX_PLE_ROW_BYTES}");
        }
        let need = total_rows
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| anyhow!("gguf PLE byte span overflow"))?;
        let rel_end = rel_off
            .checked_add(t_bytes)
            .ok_or_else(|| anyhow!("gguf PLE offset+bytes overflow"))?;
        if need > t_bytes || rel_end > gguf_sec.bytes {
            bail!(
                "gguf PLE table ({total_rows}x{row_bytes}={need} B) out of bounds for tensor/gguf"
            );
        }
        let file_offset = gguf_sec
            .offset
            .checked_add(rel_off)
            .ok_or_else(|| anyhow!("gguf PLE file_offset overflow"))?;
        let layer_idx = kv
            .get("qwen4exp.ple.layers")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .unwrap_or(1);
        Some(PleTableSpec {
            section: "gguf".to_string(),
            file_offset,
            total_rows,
            dim,
            row_bytes,
            layer_idx,
            ngram_size: get_qu("ple.ngram_size").unwrap_or(3),
            heads_per_ngram: get_qu("ple.heads_per_ngram").unwrap_or(8),
            conv_kernel: get_qu("ple.conv_kernel").unwrap_or(4),
            conv_dilation: get_qu("ple.conv_dilation").unwrap_or(3),
            multipliers: ple_multipliers,
            offsets: ple_offsets,
            vocab_sizes: ple_vocab_sizes,
        })
    } else {
        None
    };

    let model_name = meta
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("Qwen4-35B-A3B-Looped")
        .to_string();

    let indexer_compress_ratio = if is_exp {
        kv.get("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.as_array())
            .and_then(|a| a.iter().filter_map(|x| x.as_u64()).find(|&c| c > 0))
            .map(|c| c as usize)
            .unwrap_or(4)
    } else {
        get_qu("indexer.compress_ratio").unwrap_or(4)
    };

    let bos_token_id = get_qu("bos_token_id")
        .ok()
        .or_else(|| {
            kv.get("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
        })
        .unwrap_or(248044) as u32;
    let eos_token_id = get_qu("ple.eos_token_id")
        .ok()
        .or_else(|| get_qu("eos_token_id").ok())
        .or_else(|| {
            kv.get("tokenizer.ggml.eos_token_id")
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
        })
        .unwrap_or(248044) as u32;

    let qg = Qwen4ModelGeometry {
        model_name: model_name.clone(),
        n_layers,
        n_embd,
        n_vocab,
        context_length,
        hc_count,
        hc_lowrank,
        n_head,
        n_head_kv,
        head_dim,
        rms_eps,
        full_pattern: full_pattern.clone(),
        rope_dim: get_qu("rope.dimension_count").unwrap_or(64),
        rope_theta: get_qf("rope.freq_base", 10_000_000.0),
        indexer_n_heads: if is_exp {
            get_qu("attention.indexer.head_count").unwrap_or(4)
        } else {
            get_qu("indexer.head_count").unwrap_or(4)
        },
        indexer_kv_heads: get_qu("indexer.head_count_kv").unwrap_or(1),
        indexer_head_dim: if is_exp {
            get_qu("attention.indexer.key_length").unwrap_or(128)
        } else {
            get_qu("indexer.head_dim").unwrap_or(128)
        },
        indexer_compress_ratio,
        indexer_budget: if is_exp {
            get_qu("attention.indexer.top_k").unwrap_or(2048)
        } else {
            get_qu("indexer.budget").unwrap_or(2048)
        },
        ssm_key_heads: if is_exp {
            get_qu("ssm.group_count").unwrap_or(16)
        } else {
            get_qu("ssm.key_head_count").unwrap_or(16)
        },
        ssm_val_heads: if is_exp {
            get_qu("ssm.time_step_rank").unwrap_or(32)
        } else {
            get_qu("ssm.value_head_count").unwrap_or(32)
        },
        ssm_head_dim: if is_exp {
            get_qu("ssm.state_size").unwrap_or(128)
        } else {
            get_qu("ssm.head_dim").unwrap_or(128)
        },
        ssm_conv_kernel: get_qu("ssm.conv_kernel").unwrap_or(4),
        n_expert,
        n_expert_used,
        n_ff_exp,
        n_ff_shared,
        bos_token_id,
        eos_token_id,
        image_token_id: kv
            .get("qwen4_moe.image_token_id")
            .or_else(|| kv.get("qwen4exp.ple.image_token_id"))
            .and_then(|v| v.as_i64())
            .map(|x| x as i32),
        loop_start,
        loop_end,
        loop_passes,
        loop_alpha,
        loop_blend,
        ple,
        visits: qvisits,
        num_linear_visits,
        num_full_visits,
    };

    let swa_pattern: Vec<bool> = full_pattern.iter().map(|&f| !f).collect();
    let (visits, fv, sv) = LoopModelGeometry::build_visits(
        n_layers,
        loop_start,
        loop_end,
        loop_passes,
        &swa_pattern,
    );
    let compat_geom = LoopModelGeometry {
        arch: ModelArch::Qwen4Moe,
        model_name,
        n_layers,
        n_embd,
        n_vocab,
        unpadded_vocab: n_vocab,
        n_head,
        n_head_kv,
        head_dim,
        sliding_window: 0,
        swa_pattern,
        rel_len: 0,
        rel_extent: 0,
        conv_len: qg.ssm_conv_kernel,
        attn_res_block_size: 0,
        qk_clip: 0.0,
        rel_clip: 0.0,
        log_floor: 0.0,
        log_alpha: 0.0,
        rms_eps,
        n_expert,
        n_expert_used,
        n_ff_exp,
        expert_scale: 1.0,
        gate_softcap: 0.0,
        up_softcap: 0.0,
        logit_softcap: 0.0,
        loop_start,
        loop_end,
        loop_passes,
        gate_rank: hc_lowrank,
        context_length,
        image_token_id: qg.image_token_id,
        visits,
        num_full_visits: fv,
        num_swa_visits: sv,
    };
    Ok((compat_geom, qg, n_layers))
}
