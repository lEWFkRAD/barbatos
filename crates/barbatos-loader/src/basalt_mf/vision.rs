//! Vision tower (Qwen3-VL ViT + merger projector) derivation from BASALTMF tensors.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, Result};

use crate::traits::{TensorSpec, VisionTowerSpec};

use super::{SectionEntry, VISION_SECTION};

/// Per-block tensor suffixes every ViT block must enumerate (12 tensors per block).
const VISION_BLOCK_SUFFIXES: [&str; 12] = [
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
];

/// Derive the vision-tower configuration from the tensors enumerated in the
/// `vision/mmproj` section (see `docs/vision-design.md` sections 2-3).
///
/// Returns `Ok(None)` when the pack enumerates no vision tensors at all —
/// vision support is additive and keyed off the tensor enumeration, never
/// off section presence alone (a pack may carry a `vision/mmproj` section
/// with zero enumerated vision tensors). A pack that enumerates *some*
/// vision tensors but fails validation is a corrupt or mismatched pack:
/// fail loudly instead of silently dropping its tower.
pub(crate) fn derive_vision_tower(
    sections: &BTreeMap<String, SectionEntry>,
    vision_tensors: &BTreeMap<String, TensorSpec>,
) -> Result<Option<VisionTowerSpec>> {
    if vision_tensors.is_empty() {
        return Ok(None);
    }
    let sec = sections.get(VISION_SECTION).ok_or_else(|| {
        anyhow!("vision tensors are enumerated but section '{VISION_SECTION}' is missing")
    })?;
    let get = |name: &str| -> Result<&TensorSpec> {
        vision_tensors
            .get(name)
            .ok_or_else(|| anyhow!("vision tower is missing required tensor '{name}'"))
    };
    let expect_shape = |name: &str, shape: &[u64], want: &[u64]| -> Result<()> {
        if shape != want {
            bail!("vision tensor '{name}' has shape {shape:?}, expected {want:?}");
        }
        Ok(())
    };

    // Patch embed: stored shape is GGUF dim order [kw, kh, temporal, in_ch, out_ch].
    let patch_w = get("model.visual.patch_embed.proj.weight")?;
    if patch_w.shape.len() != 5 {
        bail!(
            "vision tensor 'model.visual.patch_embed.proj.weight' has shape {:?}, expected 5 dims [kw, kh, temporal, in_ch, out_ch]",
            patch_w.shape
        );
    }
    let (kw, kh) = (patch_w.shape[0], patch_w.shape[1]);
    if kw != kh || kw == 0 {
        bail!("vision patch_embed kernel {kw}x{kh} is not a non-zero square");
    }
    let patch_size = kw as usize;
    let temporal_patch = patch_w.shape[2] as usize;
    let in_channels = patch_w.shape[3] as usize;
    let hidden_size = patch_w.shape[4] as usize;
    if temporal_patch == 0 || in_channels == 0 || hidden_size == 0 {
        bail!(
            "vision patch_embed shape {:?} has a zero temporal/channel/hidden dim",
            patch_w.shape
        );
    }
    let dtype_name = patch_w.dtype_name.clone();
    expect_shape(
        "model.visual.patch_embed.proj.bias",
        &get("model.visual.patch_embed.proj.bias")?.shape,
        &[hidden_size as u64],
    )?;

    // Position embedding: [hidden, rows] in stored order.
    let pos_w = get("model.visual.pos_embed.weight")?;
    if pos_w.shape.len() != 2 || pos_w.shape[0] != hidden_size as u64 || pos_w.shape[1] == 0 {
        bail!(
            "vision tensor 'model.visual.pos_embed.weight' has shape {:?}, expected [{hidden_size}, rows]",
            pos_w.shape
        );
    }
    let pos_embed_len = pos_w.shape[1] as usize;

    // Blocks: indices must be contiguous 0..n_blocks, each with the full tensor set.
    let mut block_idx: Vec<usize> = Vec::new();
    for name in vision_tensors.keys() {
        if let Some(rest) = name.strip_prefix("model.visual.blocks.") {
            if let Some((idx, _)) = rest.split_once('.') {
                if let Ok(i) = idx.parse::<usize>() {
                    block_idx.push(i);
                }
            }
        }
    }
    block_idx.sort_unstable();
    block_idx.dedup();
    if block_idx.is_empty() {
        bail!("vision tower enumerates no 'model.visual.blocks.*' tensors");
    }
    let n_blocks = block_idx.len();
    if block_idx != (0..n_blocks).collect::<Vec<_>>() {
        bail!("vision block indices {block_idx:?} are not contiguous 0..{n_blocks}");
    }
    let mut mlp_size = 0usize;
    for i in 0..n_blocks {
        for suffix in VISION_BLOCK_SUFFIXES {
            let name = format!("model.visual.blocks.{i}.{suffix}");
            let t = get(&name)?;
            match suffix {
                "mlp.linear_fc1.weight" => {
                    if t.shape.len() != 2 || t.shape[0] != hidden_size as u64 || t.shape[1] == 0 {
                        bail!(
                            "vision tensor '{name}' has shape {:?}, expected [{hidden_size}, mlp]",
                            t.shape
                        );
                    }
                    if i == 0 {
                        mlp_size = t.shape[1] as usize;
                    } else if t.shape[1] as usize != mlp_size {
                        bail!(
                            "vision tensor '{name}' MLP size {} differs from block 0 ({mlp_size})",
                            t.shape[1]
                        );
                    }
                }
                "mlp.linear_fc1.bias" => {
                    expect_shape(&name, &t.shape, &[mlp_size as u64])?;
                }
                "mlp.linear_fc2.weight" => {
                    expect_shape(&name, &t.shape, &[mlp_size as u64, hidden_size as u64])?;
                }
                "attn.qkv.weight" => {
                    expect_shape(
                        &name,
                        &t.shape,
                        &[hidden_size as u64, (hidden_size * 3) as u64],
                    )?;
                }
                "attn.qkv.bias" => {
                    expect_shape(&name, &t.shape, &[(hidden_size * 3) as u64])?;
                }
                "attn.proj.weight" => {
                    expect_shape(&name, &t.shape, &[hidden_size as u64, hidden_size as u64])?;
                }
                _ => {
                    expect_shape(&name, &t.shape, &[hidden_size as u64])?;
                }
            }
        }
    }
    if mlp_size == 0 {
        bail!("vision tower MLP size could not be derived from block 0 linear_fc1");
    }

    // Merger: norm on hidden, fc1 from hidden*merge^2, fc2 to the output width.
    expect_shape(
        "model.visual.merger.norm.weight",
        &get("model.visual.merger.norm.weight")?.shape,
        &[hidden_size as u64],
    )?;
    expect_shape(
        "model.visual.merger.norm.bias",
        &get("model.visual.merger.norm.bias")?.shape,
        &[hidden_size as u64],
    )?;
    let fc1 = get("model.visual.merger.linear_fc1.weight")?;
    if fc1.shape.len() != 2 || fc1.shape[1] != fc1.shape[0] {
        bail!(
            "vision tensor 'model.visual.merger.linear_fc1.weight' has shape {:?}, expected a square [inner, inner]",
            fc1.shape
        );
    }
    let merger_inner = fc1.shape[0] as usize;
    if !merger_inner.is_multiple_of(hidden_size) {
        bail!(
            "vision merger inner dim {merger_inner} is not a multiple of hidden size {hidden_size}"
        );
    }
    let merge_area = merger_inner / hidden_size;
    let spatial_merge = (merge_area as f64).sqrt() as usize;
    if spatial_merge == 0 || spatial_merge * spatial_merge != merge_area {
        bail!(
            "vision merger inner/hidden ratio {merge_area} is not a perfect square (spatial merge area)"
        );
    }
    expect_shape(
        "model.visual.merger.linear_fc1.bias",
        &get("model.visual.merger.linear_fc1.bias")?.shape,
        &[merger_inner as u64],
    )?;
    let fc2 = get("model.visual.merger.linear_fc2.weight")?;
    if fc2.shape.len() != 2 || fc2.shape[0] != merger_inner as u64 || fc2.shape[1] == 0 {
        bail!(
            "vision tensor 'model.visual.merger.linear_fc2.weight' has shape {:?}, expected [{merger_inner}, out]",
            fc2.shape
        );
    }
    let out_dim = fc2.shape[1] as usize;
    expect_shape(
        "model.visual.merger.linear_fc2.bias",
        &get("model.visual.merger.linear_fc2.bias")?.shape,
        &[out_dim as u64],
    )?;

    // One dtype across the whole tower (the reference conversion is uniform BF16).
    for t in vision_tensors.values() {
        if t.dtype_name != dtype_name {
            bail!(
                "vision tensor '{}' has dtype {}, expected uniform {dtype_name}",
                t.name,
                t.dtype_name
            );
        }
    }

    Ok(Some(VisionTowerSpec {
        section: VISION_SECTION.to_string(),
        file_offset: sec.offset,
        section_bytes: sec.bytes,
        tensor_count: vision_tensors.len(),
        n_blocks,
        hidden_size,
        mlp_size,
        patch_size,
        temporal_patch,
        in_channels,
        pos_embed_len,
        spatial_merge,
        merger_inner,
        out_dim,
        dtype_name,
    }))
}
