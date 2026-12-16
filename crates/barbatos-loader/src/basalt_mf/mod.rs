//! Byte-exact reader for `BASALTMF` v2 monolithic model packs (`.basalt`).

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::platform_io::{
    linux_mem_available_bytes, read_exact_at as file_read_exact_at, AnonRegion, MmapRegion,
};

use crate::traits::{
    DeepSeek41ModelGeometry, DenseI8TensorSpec, DsparkSpec, EngramTableSpec, ExpertBlobDesc,
    ExpertLayerSpec, LoopModelGeometry, ModelArch, ModelPack, Qwen4ModelGeometry, TensorSpec,
    TokenizerAssets, VisionTowerSpec,
};

pub const BASALTMF_MAGIC: &[u8; 8] = b"BASALTMF";
pub const BASALTMF_VERSION: u32 = 2;
pub const HEADER_SIZE: usize = 64;
pub const SECTION_ENTRY_SIZE: usize = 128;
pub const SECTION_ALIGN: u64 = 2 << 20;
/// BASALTMF section holding the Qwen3-VL vision tower + merger projector weights.
pub const VISION_SECTION: &str = "vision/mmproj";
const MAX_SECTIONS: usize = 4096;
const MAX_METADATA_SECTION_BYTES: u64 = 256 * 1024 * 1024;
const MAX_PLE_ROW_BYTES: usize = 256;

/// Env var selecting a raw NVMe-resident Qwen4 PLE n-gram table file streamed on demand
/// (rows read straight from the file, never loaded into VRAM or anonymous RAM).
pub const ENV_QWEN4_PLE_NVME_FILE: &str = "BARBATOS_QWEN4_PLE_NVME_FILE";
/// Env var sizing the optional in-RAM direct-mapped row cache for the NVMe PLE table (MiB).
pub const ENV_QWEN4_PLE_NVME_CACHE_MIB: &str = "BARBATOS_QWEN4_PLE_NVME_CACHE_MIB";

mod meta_qwen4;
mod ple_nvme;
mod vision;

pub use ple_nvme::PleNvmeReader;
use vision::derive_vision_tower;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone)]
pub struct SectionEntry {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

impl SectionEntry {
    pub fn sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.sha256 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

fn read_section_verified_file(
    file: &File,
    sec: &SectionEntry,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    if sec.bytes > max_bytes {
        bail!(
            "section '{}' size {} exceeds limit {} bytes",
            sec.name,
            sec.bytes,
            max_bytes
        );
    }
    let len = usize::try_from(sec.bytes)
        .map_err(|_| anyhow!("section '{}' size {} overflows usize", sec.name, sec.bytes))?;
    let mut buf = vec![0u8; len];
    file_read_exact_at(file, &mut buf, sec.offset)
        .with_context(|| format!("reading section '{}' ({len} bytes at {})", sec.name, sec.offset))?;
    let digest: [u8; 32] = Sha256::digest(&buf).into();
    if digest != sec.sha256 {
        bail!(
            "SHA-256 verification failed for BASALTMF section '{}' (expected {})",
            sec.name,
            sec.sha256_hex()
        );
    }
    Ok(buf)
}
pub struct BasaltContainer {
    path: PathBuf,
    file: File,
    file_bytes: u64,
    sections: BTreeMap<String, SectionEntry>,
    geometry: LoopModelGeometry,
    qwen4_geometry: Option<Qwen4ModelGeometry>,
    deepseek41_geometry: Option<DeepSeek41ModelGeometry>,
    engram_table: Option<EngramTableSpec>,
    dspark_spec: Option<DsparkSpec>,
    tensors: BTreeMap<String, TensorSpec>,
    dense_i8_tensors: BTreeMap<String, DenseI8TensorSpec>,
    experts: Vec<ExpertLayerSpec>,
    expert_blobs: Vec<Vec<ExpertBlobDesc>>,
    rsi_patch_tag: Option<String>,
    ple_mmap: Option<Arc<MmapRegion>>,
    ple_ram: Arc<OnceLock<AnonRegion>>,
    /// NVMe-backed PLE table reader (`BARBATOS_QWEN4_PLE_NVME_FILE`); when set, PLE rows are
    /// streamed from this file instead of the pack's `ple` section or GPU VRAM.
    ple_nvme: Option<Arc<PleNvmeReader>>,
    token_embd_mmap: Option<MmapRegion>,
    vision: Option<VisionTowerSpec>,
    vision_tensors: BTreeMap<String, TensorSpec>,
    vision_mmap: Option<MmapRegion>,
    ple_prewarm_stop: Arc<AtomicBool>,
    ple_ram_started: AtomicBool,
}

impl Drop for BasaltContainer {
    fn drop(&mut self) {
        self.ple_prewarm_stop.store(true, Ordering::Relaxed);
    }
}

impl BasaltContainer {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let actual_len = file.metadata()?.len();
        if actual_len < HEADER_SIZE as u64 {
            bail!(
                "BASALTMF file {} is too small ({actual_len} B < {HEADER_SIZE} B header)",
                path.display()
            );
        }

        let mut hdr = [0u8; HEADER_SIZE];
        file_read_exact_at(&file, &mut hdr, 0)
            .context("reading BASALTMF 64-byte header")?;

        if &hdr[0..8] != BASALTMF_MAGIC {
            bail!("invalid magic in {} (expected BASALTMF)", path.display());
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != BASALTMF_VERSION {
            bail!("unsupported BASALTMF version {version} (expected {BASALTMF_VERSION})");
        }
        let n_sections = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if n_sections > MAX_SECTIONS {
            bail!("BASALTMF n_sections {n_sections} exceeds limit {MAX_SECTIONS}");
        }
        let file_bytes = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if file_bytes != actual_len {
            bail!(
                "truncated or mismatched BASALTMF file {}: header says {file_bytes} B, disk has {actual_len} B",
                path.display()
            );
        }
        let toc_bytes = (n_sections as u64)
            .checked_mul(SECTION_ENTRY_SIZE as u64)
            .ok_or_else(|| anyhow!("BASALTMF TOC byte length overflow"))?;
        let toc_end = (HEADER_SIZE as u64)
            .checked_add(toc_bytes)
            .ok_or_else(|| anyhow!("BASALTMF TOC end offset overflow"))?;
        if toc_end > actual_len {
            bail!(
                "BASALTMF TOC end ({toc_end} B) exceeds file size ({actual_len} B)"
            );
        }

        let mut sections = BTreeMap::new();
        let mut occupied_ranges: Vec<(u64, u64, String)> = Vec::with_capacity(n_sections);
        for i in 0..n_sections {
            let mut ent = [0u8; SECTION_ENTRY_SIZE];
            let pos = (HEADER_SIZE as u64)
                .checked_add((i as u64) * (SECTION_ENTRY_SIZE as u64))
                .ok_or_else(|| anyhow!("BASALTMF TOC entry offset overflow"))?;
            file_read_exact_at(&file, &mut ent, pos)?;
            let nul = ent[..64].iter().position(|&b| b == 0).unwrap_or(64);
            let name = String::from_utf8(ent[..nul].to_vec())
                .with_context(|| format!("invalid UTF-8 in section {i} name"))?;
            if name.is_empty() {
                bail!("BASALTMF section {i} has empty name");
            }
            if sections.contains_key(&name) {
                bail!("duplicate BASALTMF section '{name}'");
            }
            let offset = u64::from_le_bytes(ent[64..72].try_into().unwrap());
            let bytes = u64::from_le_bytes(ent[72..80].try_into().unwrap());
            if offset % SECTION_ALIGN != 0 {
                bail!("section '{name}' offset {offset} is not 2 MiB aligned");
            }
            if offset < toc_end {
                bail!(
                    "section '{name}' offset {offset} overlaps header/TOC (ends at {toc_end})"
                );
            }
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| anyhow!("section '{name}' offset+bytes overflow"))?;
            if end > actual_len {
                bail!("section '{name}' exceeds file size ({end} > {actual_len})");
            }
            if bytes > 0 {
                occupied_ranges.push((offset, end, name.clone()));
            }
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&ent[80..112]);
            sections.insert(
                name.clone(),
                SectionEntry {
                    name,
                    offset,
                    bytes,
                    sha256,
                },
            );
        }
        occupied_ranges.sort_by_key(|(start, _, _)| *start);
        for pair in occupied_ranges.windows(2) {
            let (s0, e0, n0) = &pair[0];
            let (s1, _e1, n1) = &pair[1];
            if *e0 > *s1 {
                bail!(
                    "overlapping BASALTMF sections '{n0}' ({s0}..{e0}) and '{n1}' (starts at {s1})"
                );
            }
        }

        let meta_sec = sections
            .get("meta")
            .ok_or_else(|| anyhow!("missing 'meta' section"))?;
        let meta_buf = read_section_verified_file(&file, meta_sec, MAX_METADATA_SECTION_BYTES)?;
        let meta: Value = serde_json::from_slice(&meta_buf).context("parsing meta JSON")?;

        let arch_str = meta
            .get("arch")
            .and_then(|v| v.as_str())
            .or_else(|| {
                meta.get("gguf_kv")
                    .and_then(|kv| kv.get("general.architecture"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("unknown");
        if arch_str != "qwen4_moe" && arch_str != "qwen4exp" && arch_str != "deepseek41" {
            bail!(
                "unsupported pack architecture '{arch_str}' (expected 'qwen4_moe', 'qwen4exp', or 'deepseek41')"
            );
        }

        let kv = meta
            .get("gguf_kv")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("meta missing gguf_kv"))?;

        let (geometry, qwen4_geometry, deepseek41_geometry, engram_table, dspark_spec, n_layers) =
            if arch_str == "deepseek41" {
                let engram = crate::dsv41::parse_engram(&meta, kv, &sections)?;
                let dg = crate::dsv41::parse_geometry(&meta, kv, &engram)?;
                let n_layers = dg.n_layers;
                let n_vocab = dg.n_vocab;
                let swa_pattern: Vec<bool> = dg
                    .compress_ratios
                    .iter()
                    .map(|&r| r == 0)
                    .collect();
                let (visits, num_full_visits, num_swa_visits) =
                    LoopModelGeometry::build_visits(n_layers, n_layers, n_layers, 1, &swa_pattern);
                // `full_kv_bytes_per_token_fp8()` is misleading for DeepSeek-V4.1:
                // every layer owns a window ring and only four layers own compressed
                // caches. The DSv4.1 executor uses `DeepSeek41ModelGeometry` helpers
                // instead of this compatibility geometry's KV accounting.
                let compat_geom = LoopModelGeometry {
                    arch: ModelArch::DeepSeek41,
                    model_name: dg.model_name.clone(),
                    n_layers,
                    n_embd: dg.n_embd,
                    n_vocab,
                    unpadded_vocab: n_vocab,
                    n_head: dg.n_head,
                    n_head_kv: dg.n_head_kv,
                    head_dim: dg.head_dim,
                    sliding_window: dg.sliding_window,
                    swa_pattern,
                    rel_len: 0,
                    rel_extent: 0,
                    conv_len: 0,
                    attn_res_block_size: 0,
                    qk_clip: 0.0,
                    rel_clip: 0.0,
                    log_floor: 0.0,
                    log_alpha: 0.0,
                    rms_eps: dg.rms_eps,
                    n_expert: dg.n_expert,
                    n_expert_used: dg.n_expert_used,
                    n_ff_exp: dg.n_ff_exp,
                    expert_scale: dg.routed_scaling_factor,
                    gate_softcap: dg.swiglu_limit,
                    up_softcap: dg.swiglu_limit,
                    logit_softcap: 0.0,
                    loop_start: n_layers,
                    loop_end: n_layers,
                    loop_passes: 1,
                    gate_rank: 0,
                    context_length: dg.context_length,
                    image_token_id: kv
                        .get("deepseek41.image_token_id")
                        .and_then(|v| v.as_i64())
                        .map(|x| x as i32),
                    visits,
                    num_full_visits,
                    num_swa_visits,
                };
                let dspark = if meta.get("dspark").is_some() {
                    let layout_text = if meta
                        .get("dspark")
                        .and_then(|d| d.get("nvfp4"))
                        .is_some()
                    {
                        let layout_name = meta
                            .get("dspark")
                            .and_then(|d| d.get("nvfp4"))
                            .and_then(|n| n.get("layout"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("dspark/experts.layout");
                        let layout_sec = sections.get(layout_name).ok_or_else(|| {
                            anyhow!(
                                "meta.dspark.nvfp4 references missing layout section '{layout_name}'"
                            )
                        })?;
                        let buf = read_section_verified_file(
                            &file,
                            layout_sec,
                            MAX_METADATA_SECTION_BYTES,
                        )?;
                        Some(String::from_utf8(buf).context("decoding dspark/experts.layout")?)
                    } else {
                        None
                    };
                    crate::dsv41::parse_dspark(&meta, &sections, layout_text.as_deref())?
                } else {
                    None
                };
                (
                    compat_geom,
                    None,
                    Some(dg),
                    Some(engram),
                    dspark,
                    n_layers,
                )
            } else {
                let (geometry, qg, n_layers) =
                    meta_qwen4::parse_qwen4_meta(arch_str, &meta, kv, &sections)?;
                (geometry, Some(qg), None, None, None, n_layers)
            };

        // Parse meta.tensors with strict section bounds & checked arithmetic
        let mut tensors = BTreeMap::new();
        if let Some(tmap) = meta.get("tensors").and_then(|v| v.as_object()) {
            for (name, val) in tmap {
                let sec_name = val
                    .get("section")
                    .and_then(|v| v.as_str())
                    .unwrap_or("gguf");
                let sec = sections.get(sec_name).ok_or_else(|| {
                    anyhow!("tensor '{name}' references unknown section '{sec_name}'")
                })?;
                let rel_off = val.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                let bytes = val.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let rel_end = rel_off
                    .checked_add(bytes)
                    .ok_or_else(|| anyhow!("tensor '{name}' offset+bytes overflow"))?;
                if rel_end > sec.bytes {
                    bail!(
                        "tensor '{name}' range {rel_off}..{rel_end} exceeds section '{sec_name}' size {}",
                        sec.bytes
                    );
                }
                let file_offset = sec
                    .offset
                    .checked_add(rel_off)
                    .ok_or_else(|| anyhow!("tensor '{name}' file_offset overflow"))?;
                let type_id = val.get("type_id").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let dtype_name = val
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("UNKNOWN")
                    .to_string();
                let shape = val
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default();
                tensors.insert(
                    name.clone(),
                    TensorSpec {
                        name: name.clone(),
                        dtype_name,
                        type_id,
                        shape,
                        section: sec_name.to_string(),
                        file_offset,
                        bytes,
                    },
                );
            }
        }

        // Enumerate the optional vision tower from the `vision/mmproj` tensor
        // table (additive: packs without enumerated vision tensors load exactly
        // as before). Cross-check the merger output width against the Qwen4
        // embedding width when both are known.
        let vision_tensors: BTreeMap<String, TensorSpec> = tensors
            .iter()
            .filter(|(_, t)| t.section == VISION_SECTION)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let vision = derive_vision_tower(&sections, &vision_tensors)?;
        if let (Some(vs), Some(qg)) = (&vision, &qwen4_geometry) {
            if vs.out_dim != qg.n_embd {
                bail!(
                    "vision merger output dim {} != Qwen4 embedding length {}",
                    vs.out_dim,
                    qg.n_embd
                );
            }
        }
        let vision_mmap = vision
            .as_ref()
            .and_then(|vs| MmapRegion::map_section(&file, vs.file_offset, vs.section_bytes));

        // Parse optional `meta.dense_i8.tensors` (per-row scaled int8 projections)
        let mut dense_i8_tensors = BTreeMap::new();
        if let Some(d8_obj) = meta.get("dense_i8").and_then(|v| v.as_object()) {
            let sec_name = d8_obj
                .get("section")
                .and_then(|v| v.as_str())
                .unwrap_or("dense_i8");
            if let (Some(sec), Some(tmap)) = (
                sections.get(sec_name),
                d8_obj.get("tensors").and_then(|v| v.as_object()),
            ) {
                for (name, val) in tmap {
                    let in_dim = val.get("in").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let out_dim = val.get("out").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let codes_rel = val.get("offset").and_then(|v| v.as_u64()).unwrap_or(0);
                    let scales_rel = val
                        .get("scales_offset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let codes_bytes = (in_dim as u64)
                        .checked_mul(out_dim as u64)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' codes byte length overflow"))?;
                    let scales_bytes = (out_dim as u64)
                        .checked_mul(4)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' scales byte length overflow"))?;
                    let codes_end = codes_rel
                        .checked_add(codes_bytes)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' codes end overflow"))?;
                    let scales_end = scales_rel
                        .checked_add(scales_bytes)
                        .ok_or_else(|| anyhow!("dense_i8 '{name}' scales end overflow"))?;
                    if codes_end > sec.bytes || scales_end > sec.bytes {
                        bail!(
                            "dense_i8 '{name}' exceeds section '{sec_name}' size {}",
                            sec.bytes
                        );
                    }
                    dense_i8_tensors.insert(
                        name.clone(),
                        DenseI8TensorSpec {
                            name: name.clone(),
                            in_dim,
                            out_dim,
                            codes_file_offset: sec.offset.checked_add(codes_rel).ok_or_else(
                                || anyhow!("dense_i8 '{name}' codes file_offset overflow"),
                            )?,
                            scales_file_offset: sec.offset.checked_add(scales_rel).ok_or_else(
                                || anyhow!("dense_i8 '{name}' scales file_offset overflow"),
                            )?,
                        },
                    );
                }
            }
        }

        // Parse experts.layout (SHA-256 verified + checked section bounds)
        let exp_sec = sections
            .get("experts")
            .ok_or_else(|| anyhow!("missing 'experts' section"))?;
        let layout_sec = sections
            .get("experts.layout")
            .ok_or_else(|| anyhow!("missing 'experts.layout' section"))?;
        let layout_buf =
            read_section_verified_file(&file, layout_sec, MAX_METADATA_SECTION_BYTES)?;
        let layout_str = String::from_utf8(layout_buf).context("decoding experts.layout")?;
        let n_expert_u64 = geometry.n_expert as u64;
        let (experts, expert_blobs): (Vec<ExpertLayerSpec>, Vec<Vec<ExpertBlobDesc>>) =
            if let Some(dg) = &deepseek41_geometry {
                crate::dsv41::parse_experts_layout(&meta, &layout_str, exp_sec, dg)?
            } else {
                let mut experts = vec![None; n_layers];
                for line in layout_str.lines() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        continue;
                    }
                    let parts: Vec<&str> = t.split_whitespace().collect();
                    if parts.len() < 5 {
                        bail!("malformed experts.layout line: '{t}'");
                    }
                    let layer: usize = parts[0].parse()?;
                    let gu_type: i32 = parts[1].parse()?;
                    let d_type: i32 = parts[2].parse()?;
                    let section_offset: u64 = parts[3].parse()?;
                    let blob_bytes: u64 = parts[4].parse()?;
                    let up_type: i32 = if parts.len() >= 6 {
                        parts[5].parse()?
                    } else {
                        gu_type
                    };
                    if layer >= n_layers {
                        bail!("experts.layout layer {layer} out of range");
                    }
                    if experts[layer].is_some() {
                        bail!("duplicate layer {layer} in experts.layout");
                    }
                    let layer_bytes = n_expert_u64
                        .checked_mul(blob_bytes)
                        .ok_or_else(|| anyhow!("experts.layout layer {layer} byte span overflow"))?;
                    let sec_end = section_offset
                        .checked_add(layer_bytes)
                        .ok_or_else(|| anyhow!("experts.layout layer {layer} section end overflow"))?;
                    if sec_end > exp_sec.bytes {
                        bail!(
                            "experts.layout layer {layer} range {section_offset}..{sec_end} exceeds 'experts' section size {}",
                            exp_sec.bytes
                        );
                    }
                    let file_offset = exp_sec
                        .offset
                        .checked_add(section_offset)
                        .ok_or_else(|| anyhow!("experts.layout layer {layer} file_offset overflow"))?;
                    experts[layer] = Some(ExpertLayerSpec {
                        layer,
                        gu_type,
                        d_type,
                        up_type,
                        per_expert: false,
                        section_offset,
                        file_offset,
                        blob_bytes,
                    });
                }
                let experts: Vec<ExpertLayerSpec> = experts
                    .into_iter()
                    .enumerate()
                    .map(|(l, e)| e.ok_or_else(|| anyhow!("experts.layout missing layer {l}")))
                    .collect::<Result<_>>()?;
                (experts, Vec::new())
            };

        let rsi_patch_tag = meta
            .pointer("/rsi_patch/tag")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let ple_prewarm_stop = Arc::new(AtomicBool::new(false));
        let ple_ram = Arc::new(OnceLock::new());
        let ple_mmap = qwen4_geometry
            .as_ref()
            .and_then(|qg| qg.ple.as_ref())
            .and_then(|ple_spec| {
                let ple_bytes = ple_spec.total_rows.checked_mul(ple_spec.row_bytes as u64)?;
                Some(Arc::new(MmapRegion::map_section(&file, ple_spec.file_offset, ple_bytes)?))
            });

        let token_embd_mmap = tensors
            .get("token_embd.weight")
            .and_then(|spec| MmapRegion::map_section(&file, spec.file_offset, spec.bytes));

        // Optional NVMe-backed PLE n-gram table: `BARBATOS_QWEN4_PLE_NVME_FILE=<path>`.
        // The file is a raw row-major table (`total_rows` rows) streamed on demand so the
        // table occupies neither VRAM nor anonymous RAM.
        let ple_nvme = match std::env::var(ENV_QWEN4_PLE_NVME_FILE) {
            Ok(p) if !p.trim().is_empty() => {
                let p = p.trim().to_string();
                let ple_spec = qwen4_geometry
                    .as_ref()
                    .and_then(|qg| qg.ple.as_ref())
                    .ok_or_else(|| {
                        anyhow!(
                            "{ENV_QWEN4_PLE_NVME_FILE}={p} set, but pack has no Qwen4 PLE geometry"
                        )
                    })?;
                let reader = PleNvmeReader::open(Path::new(&p), ple_spec.total_rows, ple_spec.dim)?;
                Some(Arc::new(reader))
            }
            _ => None,
        };

        Ok(Self {
            path,
            file,
            file_bytes,
            sections,
            geometry,
            qwen4_geometry,
            deepseek41_geometry,
            engram_table,
            dspark_spec,
            tensors,
            dense_i8_tensors,
            experts,
            expert_blobs,
            rsi_patch_tag,
            ple_mmap,
            ple_ram,
            ple_nvme,
            token_embd_mmap,
            vision,
            vision_tensors,
            vision_mmap,
            ple_prewarm_stop,
            ple_ram_started: AtomicBool::new(false),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn sections(&self) -> &BTreeMap<String, SectionEntry> {
        &self.sections
    }

    /// Release OS page cache for non-PLE weight sections (`experts`, `gguf`, `vision/mmproj`)
    /// after uploading them to VRAM so the mmap'd `ple` table stays hot in host RAM.
    /// Carefully preserves the exact byte range of the PLE table even when embedded inside `"gguf"`.
    pub fn drop_weights_page_cache(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            let fd = self.file.as_raw_fd();
            // Compute protected byte range for host-resident PLE table (aligned outward to 4 KiB).
            let ple_range: Option<(u64, u64)> = self
                .qwen4_geometry
                .as_ref()
                .and_then(|qg| qg.ple.as_ref())
                .and_then(|p| {
                    let bytes = p.total_rows.checked_mul(p.row_bytes as u64)?;
                    let start = p.file_offset & !4095u64;
                    let end = p.file_offset.checked_add(bytes)?.saturating_add(4095) & !4095u64;
                    Some((start, end))
                });
            let fadvise_drop = |start: u64, end: u64| {
                if end > start && (end - start) >= (1 << 20) {
                    unsafe {
                        let _ = posix_fadvise(
                            fd,
                            start as i64,
                            (end - start) as i64,
                            POSIX_FADV_DONTNEED,
                        );
                    }
                }
            };
            for (name, sec) in &self.sections {
                if name == "ple" || sec.bytes < (1 << 20) {
                    continue;
                }
                let s0 = sec.offset;
                let s1 = sec.offset.saturating_add(sec.bytes);
                if let Some((p0, p1)) = ple_range {
                    if s1 <= p0 || s0 >= p1 {
                        fadvise_drop(s0, s1);
                    } else {
                        if s0 < p0 {
                            fadvise_drop(s0, p0);
                        }
                        if s1 > p1 {
                            fadvise_drop(p1, s1);
                        }
                    }
                } else {
                    fadvise_drop(s0, s1);
                }
            }
        }
    }

    /// Asynchronously loads the offloaded Qwen4 PLE table into anonymous host RAM (`AnonRegion`)
    /// so random per-step PLE gathers never suffer NVMe page faults or `kswapd` clean file-cache
    /// eviction under high-order allocation pressure. Called once after GPU weights finish loading.
    ///
    /// Controlled by `BARBATOS_PLE_RAM`:
    /// - `"0"` / `"false"`: disabled (stays on `ple_mmap`)
    /// - `"1"` / `"true"`: forced on
    /// - unset (default): auto-enabled on Linux when `MemAvailable >= ple_bytes + 12 GiB`
    /// Streams the raw offloaded Qwen4 PLE table (`"ple"` section) sequentially in `chunk_bytes`
    /// slices to `on_chunk(byte_offset, bytes)`, evicting each chunk from Linux page cache via
    /// `POSIX_FADV_DONTNEED` immediately after read so uploading the 10.73 GiB table straight to
    /// GPU VRAM keeps peak host RAM at ~1 chunk (~16 MiB).
    pub fn stream_ple_section_chunks<F>(
        &self,
        chunk_bytes: usize,
        mut on_chunk: F,
    ) -> Result<usize>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        let ple_spec = self
            .qwen4_geometry
            .as_ref()
            .and_then(|qg| qg.ple.as_ref())
            .ok_or_else(|| anyhow!("pack has no offloaded 'ple' section"))?;
        let ple_bytes_u64 = ple_spec
            .total_rows
            .checked_mul(ple_spec.row_bytes as u64)
            .ok_or_else(|| anyhow!("PLE table byte size overflow"))?;
        let ple_bytes = usize::try_from(ple_bytes_u64)
            .map_err(|_| anyhow!("PLE table size exceeds usize"))?;
        let end = ple_spec
            .file_offset
            .checked_add(ple_bytes_u64)
            .ok_or_else(|| anyhow!("PLE file offset overflow"))?;
        if end > self.file_bytes {
            bail!(
                "PLE section range {}..{} exceeds container size {}",
                ple_spec.file_offset,
                end,
                self.file_bytes
            );
        }
        let step = chunk_bytes.max(1024 * 1024);
        let mut buf = vec![0u8; step.min(ple_bytes.max(1))];
        let mut pos = 0usize;
        while pos < ple_bytes {
            let take = (ple_bytes - pos).min(buf.len());
            let foff = ple_spec.file_offset + pos as u64;
            file_read_exact_at(&self.file, &mut buf[..take], foff)?;
            on_chunk(pos, &buf[..take])?;
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                extern "C" {
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                const POSIX_FADV_DONTNEED: i32 = 4;
                unsafe {
                    let _ = posix_fadvise(
                        self.file.as_raw_fd(),
                        foff as i64,
                        take as i64,
                        POSIX_FADV_DONTNEED,
                    );
                }
            }
            pos += take;
        }
        Ok(ple_bytes)
    }

    /// True when the PLE table is streamed on demand from `BARBATOS_QWEN4_PLE_NVME_FILE`.
    pub fn ple_nvme_active(&self) -> bool {
        self.ple_nvme.is_some()
    }

    /// NVMe PLE table stats `(rows_read, cache_hits)` when the NVMe reader is active.
    pub fn ple_nvme_stats(&self) -> Option<(u64, u64)> {
        self.ple_nvme
            .as_ref()
            .map(|r| (r.rows_read(), r.cache_hits()))
    }

    pub fn start_ple_ram_cache(&self) {
        if self.ple_nvme.is_some() {
            // NVMe-backed table: never load the pack's PLE section into anonymous RAM.
            return;
        }
        if self.ple_ram_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(ple_spec) = self.qwen4_geometry.as_ref().and_then(|qg| qg.ple.as_ref()) else {
            return;
        };
        let Some(ple_bytes_u64) = ple_spec.total_rows.checked_mul(ple_spec.row_bytes as u64) else {
            return;
        };
        let Ok(ple_bytes) = usize::try_from(ple_bytes_u64) else {
            return;
        };
        let mode = std::env::var("BARBATOS_PLE_RAM").ok();
        let enable = match mode.as_deref() {
            Some("0") | Some("false") | Some("FALSE") => false,
            Some("1") | Some("true") | Some("TRUE") => true,
            _ => {
                if cfg!(target_os = "linux") {
                    const HEADROOM: u64 = 12 * 1024 * 1024 * 1024;
                    linux_mem_available_bytes()
                        .is_some_and(|avail| avail >= ple_bytes_u64.saturating_add(HEADROOM))
                } else {
                    false
                }
            }
        };
        if !enable {
            return;
        }
        let Ok(file_clone) = self.file.try_clone() else {
            return;
        };
        let ple_off = ple_spec.file_offset;
        let stop = Arc::clone(&self.ple_prewarm_stop);
        let ple_ram = Arc::clone(&self.ple_ram);
        let _ = std::thread::Builder::new()
            .name("barbatos-ple-ram".to_string())
            .spawn(move || {
                let t0 = std::time::Instant::now();
                let Some(mut buf) = AnonRegion::alloc(ple_bytes) else {
                    eprintln!("[ple-ram] AnonRegion::alloc({ple_bytes}) failed; staying on mmap");
                    return;
                };
                let dst = buf.as_mut_slice();
                const CHUNK: usize = 16 * 1024 * 1024;
                let mut pos = 0usize;
                while pos < ple_bytes {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let take = (ple_bytes - pos).min(CHUNK);
                    let foff = ple_off + pos as u64;
                    if let Err(e) = file_read_exact_at(&file_clone, &mut dst[pos..pos + take], foff) {
                        eprintln!("[ple-ram] read failed at +{pos}: {e}; staying on mmap");
                        return;
                    }
                    // Immediately drop the file's page-cache copy of this chunk so peak host RAM
                    // stays strictly 1x ple_bytes (10.7 GiB), never 2x!
                    #[cfg(target_os = "linux")]
                    {
                        use std::os::unix::io::AsRawFd;
                        extern "C" {
                            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                        }
                        const POSIX_FADV_DONTNEED: i32 = 4;
                        unsafe {
                            let _ = posix_fadvise(
                                file_clone.as_raw_fd(),
                                foff as i64,
                                take as i64,
                                POSIX_FADV_DONTNEED,
                            );
                        }
                    }
                    pos += take;
                }
                if !stop.load(Ordering::Relaxed) {
                    let secs = t0.elapsed().as_secs_f64();
                    let gib = ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    let _ = ple_ram.set(buf);
                    eprintln!(
                        "[ple-ram] cached {gib:.2} GiB PLE table in anonymous RAM in {secs:.2}s ({:.2} GiB/s)",
                        gib / secs.max(1e-6)
                    );
                }
            });
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// DeepSeek-V4.1 geometry when the pack is `arch = "deepseek41"`.
    pub fn deepseek41_geometry(&self) -> Option<&DeepSeek41ModelGeometry> {
        self.deepseek41_geometry.as_ref()
    }

    /// Engram table spec when the pack carries an `engram` section.
    pub fn engram_table(&self) -> Option<&EngramTableSpec> {
        self.engram_table.as_ref()
    }

    /// Optional DSpark drafter spec.
    pub fn dspark_section(&self) -> Option<&DsparkSpec> {
        self.dspark_spec.as_ref()
    }

    /// Per-expert descriptor for `experts.layout` v5/v7/v8 packs.
    pub fn expert_descriptor(&self, layer: usize, expert: usize) -> Option<&ExpertBlobDesc> {
        self.expert_blobs.get(layer).and_then(|row| row.get(expert))
    }

    /// Vision tower spec when the pack enumerates a `vision/mmproj` tower.
    pub fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        self.vision.as_ref()
    }

    /// Tensor table restricted to the `vision/mmproj` section (empty without a tower).
    pub fn vision_tensors(&self) -> &BTreeMap<String, TensorSpec> {
        &self.vision_tensors
    }

    pub fn vision_tensor(&self, name: &str) -> Option<&TensorSpec> {
        self.vision_tensors.get(name)
    }

    /// Read-only mmap over the whole `vision/mmproj` section, when mapped.
    pub fn vision_mmap(&self) -> Option<&MmapRegion> {
        self.vision_mmap.as_ref()
    }

    pub fn rsi_patch_tag(&self) -> Option<&str> {
        self.rsi_patch_tag.as_deref()
    }

    pub fn read_section(&self, name: &str) -> Result<Vec<u8>> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        let len = usize::try_from(sec.bytes)
            .map_err(|_| anyhow!("section '{name}' size {} overflows usize", sec.bytes))?;
        let mut buf = vec![0u8; len];
        file_read_exact_at(&self.file, &mut buf, sec.offset)?;
        Ok(buf)
    }

    fn read_section_verified(&self, name: &str, max_bytes: u64) -> Result<Vec<u8>> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        read_section_verified_file(&self.file, sec, max_bytes)
    }

    /// Streams a section in 8 MiB chunks and checks its SHA-256 against the container TOC.
    pub fn verify_section_sha256(&self, name: &str) -> Result<bool> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        let mut hasher = Sha256::new();
        let mut chunk = vec![0u8; 8 * 1024 * 1024];
        let mut remaining = sec.bytes;
        let mut off = sec.offset;
        while remaining > 0 {
            let take = remaining.min(chunk.len() as u64) as usize;
            file_read_exact_at(&self.file, &mut chunk[..take], off)?;
            hasher.update(&chunk[..take]);
            off += take as u64;
            remaining -= take as u64;
        }
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(digest == sec.sha256)
    }

    pub fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        file_read_exact_at(&self.file, dst, file_offset)
            .with_context(|| format!("reading {} bytes at offset {file_offset}", dst.len()))
    }

    pub fn dense_i8_tensor(&self, name: &str) -> Option<&DenseI8TensorSpec> {
        self.dense_i8_tensors.get(name)
    }

    /// Read a per-row scaled `dense_i8` tensor directly into Q8_0 SoA `[qs_all | ds_all]`.
    pub fn read_dense_i8_as_q8_0_soa(&self, name: &str) -> Result<Vec<u8>> {
        let spec = self
            .dense_i8_tensors
            .get(name)
            .ok_or_else(|| anyhow!("dense_i8 tensor '{name}' not found"))?;
        if spec.in_dim == 0 || spec.in_dim % 32 != 0 {
            bail!(
                "dense_i8 tensor '{name}' in_dim={} must be a positive multiple of 32",
                spec.in_dim
            );
        }
        let blocks_per_row = spec.in_dim / 32;
        let qs_total = spec
            .out_dim
            .checked_mul(spec.in_dim)
            .ok_or_else(|| anyhow!("dense_i8 '{name}' qs_total overflow"))?;
        let ds_total = spec
            .out_dim
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow!("dense_i8 '{name}' ds_total overflow"))?;
        let mut soa = vec![0u8; qs_total + ds_total];
        let (qs_dst, ds_dst) = soa.split_at_mut(qs_total);
        self.read_exact_at(spec.codes_file_offset, qs_dst)?;
        let mut scales_raw = vec![0u8; spec.out_dim * 4];
        self.read_exact_at(spec.scales_file_offset, &mut scales_raw)?;
        for r in 0..spec.out_dim {
            let s = f32::from_le_bytes(scales_raw[r * 4..(r + 1) * 4].try_into().unwrap());
            let d16 = f32_to_f16_bits(s).to_le_bytes();
            let row_ds = &mut ds_dst[r * blocks_per_row * 2..(r + 1) * blocks_per_row * 2];
            for b in 0..blocks_per_row {
                row_ds[b * 2] = d16[0];
                row_ds[b * 2 + 1] = d16[1];
            }
        }
        Ok(soa)
    }

    /// Host-side gather & dequantize for `token_embd.weight` (supports Q8_0 and BF16 with 0 VRAM!).
    pub fn read_token_embd_rows_f32(&self, token_ids: &[u32], dst_f32: &mut [f32]) -> Result<()> {
        let spec = self
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| anyhow!("tensor 'token_embd.weight' not found"))?;
        let h_dim = self.geometry.n_embd;
        let n_vocab = self.geometry.n_vocab;
        if dst_f32.len() != token_ids.len() * h_dim {
            bail!(
                "token_embd dst_f32 len {} != {} * {}",
                dst_f32.len(),
                token_ids.len(),
                h_dim
            );
        }
        let (row_bytes, is_q8) = match spec.type_id {
            8 => ((h_dim / 32) * 34, true),
            30 => (h_dim * 2, false),
            other => bail!("unsupported token_embd.weight type_id {other}"),
        };
        let mmap_bytes = self.token_embd_mmap.as_ref().map(|m| m.as_slice());
        let mut scratch = if mmap_bytes.is_none() {
            vec![0u8; row_bytes]
        } else {
            Vec::new()
        };
        for (i, &tid) in token_ids.iter().enumerate() {
            let t = (tid as usize).min(n_vocab.saturating_sub(1));
            let rel = t * row_bytes;
            let src: &[u8] = if let Some(mb) = mmap_bytes {
                if rel + row_bytes > mb.len() {
                    bail!("token_embd row {t} out of mmap bounds");
                }
                &mb[rel..rel + row_bytes]
            } else {
                self.read_exact_at(spec.file_offset + rel as u64, &mut scratch)?;
                &scratch
            };
            let out = &mut dst_f32[i * h_dim..(i + 1) * h_dim];
            if is_q8 {
                for b in 0..(h_dim / 32) {
                    let blk = &src[b * 34..(b + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let base = b * 32;
                    for j in 0..32 {
                        out[base + j] = (blk[2 + j] as i8) as f32 * d;
                    }
                }
            } else {
                for j in 0..h_dim {
                    let u = u16::from_le_bytes([src[j * 2], src[j * 2 + 1]]);
                    out[j] = f32::from_bits((u as u32) << 16);
                }
            }
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let m = (mant + 0x0000_1000) >> 13;
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

impl ModelPack for BasaltContainer {
    fn arch(&self) -> ModelArch {
        self.geometry.arch
    }

    fn geometry(&self) -> &LoopModelGeometry {
        &self.geometry
    }

    fn qwen4_geometry(&self) -> Option<&Qwen4ModelGeometry> {
        self.qwen4_geometry.as_ref()
    }

    fn deepseek41_geometry(&self) -> Option<&DeepSeek41ModelGeometry> {
        self.deepseek41_geometry.as_ref()
    }

    fn engram_table(&self) -> Option<&EngramTableSpec> {
        self.engram_table.as_ref()
    }

    fn dspark_section(&self) -> Option<&DsparkSpec> {
        self.dspark_spec.as_ref()
    }

    fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        self.vision.as_ref()
    }

    fn tensor_meta(&self, name: &str) -> Option<&TensorSpec> {
        self.tensors.get(name)
    }

    fn expert_layer(&self, layer: usize) -> Option<&ExpertLayerSpec> {
        self.experts.get(layer)
    }

    fn expert_descriptor(&self, layer: usize, expert: usize) -> Option<&ExpertBlobDesc> {
        self.expert_blobs.get(layer).and_then(|row| row.get(expert))
    }

    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let spec = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor '{name}' not found"))?;
        if dst.len() as u64 != spec.bytes {
            bail!(
                "tensor '{name}' buffer size {} != expected {}",
                dst.len(),
                spec.bytes
            );
        }
        self.read_exact_at(spec.file_offset, dst)
    }

    fn read_expert_blob_into(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<()> {
        if let Some(desc) = self.expert_blobs.get(layer).and_then(|row| row.get(expert)) {
            if dst.len() as u64 != desc.blob_bytes {
                bail!(
                    "expert ({layer},{expert}) buffer size {} != expected {}",
                    dst.len(),
                    desc.blob_bytes
                );
            }
            let end = desc
                .file_offset
                .checked_add(desc.blob_bytes)
                .ok_or_else(|| anyhow!("expert ({layer},{expert}) end offset overflow"))?;
            if end > self.file_bytes {
                bail!(
                    "expert ({layer},{expert}) range {}..{end} exceeds container size {}",
                    desc.file_offset,
                    self.file_bytes
                );
            }
            return self.read_exact_at(desc.file_offset, dst);
        }
        let spec = self
            .experts
            .get(layer)
            .ok_or_else(|| anyhow!("layer {layer} out of range"))?;
        if expert >= self.geometry.n_expert {
            bail!("expert {expert} out of range (n_expert={})", self.geometry.n_expert);
        }
        if dst.len() as u64 != spec.blob_bytes {
            bail!(
                "expert ({layer},{expert}) buffer size {} != expected {}",
                dst.len(),
                spec.blob_bytes
            );
        }
        let delta = (expert as u64)
            .checked_mul(spec.blob_bytes)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) offset overflow"))?;
        let off = spec
            .file_offset
            .checked_add(delta)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) file_offset overflow"))?;
        let end = off
            .checked_add(spec.blob_bytes)
            .ok_or_else(|| anyhow!("expert ({layer},{expert}) end offset overflow"))?;
        if end > self.file_bytes {
            bail!(
                "expert ({layer},{expert}) range {off}..{end} exceeds container size {}",
                self.file_bytes
            );
        }
        self.read_exact_at(off, dst)
    }

    fn read_ple_rows_q4_0(&self, row_ids: &[u64], dst_f32: &mut [f32]) -> Result<()> {
        if let Some(ref nvme) = self.ple_nvme {
            return nvme.read_rows_f32(row_ids, dst_f32);
        }
        let qg = self
            .qwen4_geometry
            .as_ref()
            .ok_or_else(|| anyhow!("not a qwen4_moe pack"))?;
        let ple = qg
            .ple
            .as_ref()
            .ok_or_else(|| anyhow!("pack has no offloaded 'ple' section"))?;
        let dim = ple.dim; // 128
        let row_bytes = ple.row_bytes; // 72 (Q4_0) or 136 (Q8_0)
        if dim == 0 || dim % 32 != 0 {
            bail!("invalid PLE dim {dim} (must be positive multiple of 32)");
        }
        let q4_row_bytes = (dim / 32)
            .checked_mul(18)
            .ok_or_else(|| anyhow!("PLE Q4_0 row bytes overflow"))?;
        let q8_row_bytes = (dim / 32)
            .checked_mul(34)
            .ok_or_else(|| anyhow!("PLE Q8_0 row bytes overflow"))?;
        let bf16_row_bytes = dim
            .checked_mul(2)
            .ok_or_else(|| anyhow!("PLE BF16 row bytes overflow"))?;
        if row_bytes == 0
            || row_bytes > MAX_PLE_ROW_BYTES
            || (row_bytes != q4_row_bytes
                && row_bytes != q8_row_bytes
                && row_bytes != bf16_row_bytes)
        {
            bail!(
                "invalid PLE row_bytes {row_bytes} (expected {q4_row_bytes} for Q4_0, {q8_row_bytes} for Q8_0, or {bf16_row_bytes} for BF16)"
            );
        }
        let is_bf16 = row_bytes == bf16_row_bytes;
        let is_q8 = row_bytes == q8_row_bytes;
        let expected_dst = row_ids
            .len()
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("PLE dst_f32 length overflow"))?;
        if dst_f32.len() != expected_dst {
            bail!(
                "PLE dst_f32 len {} != {} * {}",
                dst_f32.len(),
                row_ids.len(),
                dim
            );
        }
        let mmap_bytes = self
            .ple_ram
            .get()
            .map(|r| r.as_slice())
            .or_else(|| self.ple_mmap.as_ref().map(|m| m.as_slice()));
        let decode_slice = |rids: &[u64], out_slice: &mut [f32]| -> Result<()> {
            let mut raw = [0u8; MAX_PLE_ROW_BYTES];
            for (i, &rid) in rids.iter().enumerate() {
                if rid >= ple.total_rows {
                    bail!("PLE row_id {rid} >= total_rows {}", ple.total_rows);
                }
                #[cfg(target_arch = "x86_64")]
                if let Some(mb) = mmap_bytes {
                    if i + 8 < rids.len() {
                        let next_rid = rids[i + 8];
                        if next_rid < ple.total_rows {
                            if let Some(next_rel) = usize::try_from(next_rid)
                                .ok()
                                .and_then(|r| r.checked_mul(row_bytes))
                            {
                                if next_rel
                                    .checked_add(row_bytes)
                                    .is_some_and(|end| end <= mb.len())
                                {
                                    unsafe {
                                        core::arch::x86_64::_mm_prefetch(
                                            mb.as_ptr().add(next_rel) as *const i8,
                                            core::arch::x86_64::_MM_HINT_T0,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                let src: &[u8] = if let Some(mb) = mmap_bytes {
                    let rel = usize::try_from(rid)
                        .ok()
                        .and_then(|r| r.checked_mul(row_bytes))
                        .ok_or_else(|| anyhow!("PLE row_id {rid} offset overflow"))?;
                    let rel_end = rel
                        .checked_add(row_bytes)
                        .ok_or_else(|| anyhow!("PLE row_id {rid} end offset overflow"))?;
                    if rel_end > mb.len() {
                        bail!(
                            "PLE row_id {rid} slice {rel}..{rel_end} out of bounds for mmap len {}",
                            mb.len()
                        );
                    }
                    &mb[rel..rel_end]
                } else {
                    let row_off = rid
                        .checked_mul(row_bytes as u64)
                        .ok_or_else(|| anyhow!("PLE row_id {rid} byte offset overflow"))?;
                    let off = ple
                        .file_offset
                        .checked_add(row_off)
                        .ok_or_else(|| anyhow!("PLE file_offset overflow for row_id {rid}"))?;
                    let off_end = off
                        .checked_add(row_bytes as u64)
                        .ok_or_else(|| anyhow!("PLE read end overflow for row_id {rid}"))?;
                    if off_end > self.file_bytes {
                        bail!(
                            "PLE row_id {rid} range {off}..{off_end} exceeds container size {}",
                            self.file_bytes
                        );
                    }
                    file_read_exact_at(&self.file, &mut raw[..row_bytes], off)?;
                    &raw[..row_bytes]
                };
                let out = &mut out_slice[i * dim..(i + 1) * dim];
                if is_bf16 {
                    for j in 0..dim {
                        let bits = u16::from_le_bytes([src[j * 2], src[j * 2 + 1]]);
                        out[j] = f32::from_bits((bits as u32) << 16);
                    }
                } else if is_q8 {
                    for b in 0..(dim / 32) {
                        let blk = &src[b * 34..(b + 1) * 34];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let base = b * 32;
                        for j in 0..32 {
                            out[base + j] = (blk[2 + j] as i8) as f32 * d;
                        }
                    }
                } else {
                    for b in 0..(dim / 32) {
                        let blk = &src[b * 18..(b + 1) * 18];
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        let base = b * 32;
                        for j in 0..16 {
                            let byte = blk[2 + j];
                            let lo = ((byte & 0x0f) as i32) - 8;
                            let hi = ((byte >> 4) as i32) - 8;
                            out[base + j] = (lo as f32) * d;
                            out[base + j + 16] = (hi as f32) * d;
                        }
                    }
                }
            }
            Ok(())
        };
        if row_ids.len() >= 1024 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8);
            let chunk_rows = (row_ids.len() + n_threads - 1) / n_threads;
            let mut results: Vec<Result<()>> = Vec::with_capacity(n_threads);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                let mut out_rem = dst_f32;
                let mut idx = 0usize;
                while idx < row_ids.len() {
                    let take = (row_ids.len() - idx).min(chunk_rows);
                    let r_chunk = &row_ids[idx..idx + take];
                    let (o_chunk, o_next) = out_rem.split_at_mut(take * dim);
                    out_rem = o_next;
                    idx += take;
                    handles.push(s.spawn(move || decode_slice(r_chunk, o_chunk)));
                }
                for h in handles {
                    results.push(
                        h.join()
                            .map_err(|_| anyhow!("PLE parallel reader thread panicked"))
                            .and_then(|r| r),
                    );
                }
            });
            for r in results {
                r?;
            }
        } else {
            decode_slice(row_ids, dst_f32)?;
        }
        Ok(())
    }

    fn read_engram_rows_raw(&self, row_ids: &[u64], dst: &mut [u8]) -> Result<()> {
        let engram = self
            .engram_table
            .as_ref()
            .ok_or_else(|| anyhow!("pack has no Engram table"))?;
        let row_bytes = engram.row_bytes as usize;
        if row_bytes == 0 {
            bail!("Engram row_bytes is zero");
        }
        let expected = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow!("Engram destination size overflow"))?;
        if dst.len() != expected {
            bail!(
                "Engram dst len {} != {} rows * {row_bytes} bytes",
                dst.len(),
                row_ids.len()
            );
        }
        let total_rows = engram.total_rows();
        for (i, &rid) in row_ids.iter().enumerate() {
            if rid >= total_rows {
                bail!("Engram row id {rid} out of range (total rows {total_rows})");
            }
            let off = engram
                .file_offset
                .checked_add(
                    rid.checked_mul(row_bytes as u64)
                        .ok_or_else(|| anyhow!("Engram row offset overflow"))?,
                )
                .ok_or_else(|| anyhow!("Engram file offset overflow"))?;
            self.read_exact_at(off, &mut dst[i * row_bytes..(i + 1) * row_bytes])?;
        }
        Ok(())
    }

    fn tokenizer_assets(&self) -> Result<TokenizerAssets> {
        let read_req = |name: &str| -> Result<String> {
            let bytes = self.read_section_verified(name, MAX_METADATA_SECTION_BYTES)?;
            String::from_utf8(bytes).with_context(|| format!("invalid UTF-8 in '{name}'"))
        };
        let read_opt = |name: &str| -> Result<Option<String>> {
            if !self.sections.contains_key(name) {
                return Ok(None);
            }
            Ok(Some(read_req(name)?))
        };

        let tokenizer_json = read_req("tokenizer/tokenizer.json")?;
        let vocab_json = read_req("tokenizer/vocab.json")?;
        let merges_txt = read_req("tokenizer/merges.txt")?;
        let token_type_json = read_opt("tokenizer/token_type.json")?;
        let chat_template_jinja = read_opt("tokenizer/chat_template.jinja")?.unwrap_or_default();
        let tiktoken_model = read_opt("tokenizer/tiktoken.model")?;
        let tokenizer_config_json = read_opt("tokenizer/tokenizer_config.json")?;
        Ok(TokenizerAssets {
            tokenizer_json,
            vocab_json,
            merges_txt,
            token_type_json,
            chat_template_jinja,
            tiktoken_model,
            tokenizer_config_json,
        })
    }
}

