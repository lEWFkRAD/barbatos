//! Byte-exact reader for `BASALTMF` v2 monolithic model packs (`.basalt`).

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::traits::{
    Dflash2Geometry, ExpertLayerSpec, LoopModelGeometry, ModelArch, ModelPack, TensorSpec,
    TokenizerAssets,
};

pub const BASALTMF_MAGIC: &[u8; 8] = b"BASALTMF";
pub const BASALTMF_VERSION: u32 = 2;
pub const HEADER_SIZE: usize = 64;
pub const SECTION_ENTRY_SIZE: usize = 128;
pub const SECTION_ALIGN: u64 = 2 << 20;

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

pub struct BasaltContainer {
    path: PathBuf,
    file: File,
    file_bytes: u64,
    sections: BTreeMap<String, SectionEntry>,
    geometry: LoopModelGeometry,
    dflash2: Option<Dflash2Geometry>,
    tensors: BTreeMap<String, TensorSpec>,
    experts: Vec<ExpertLayerSpec>,
    rsi_patch_tag: Option<String>,
}

impl BasaltContainer {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let actual_len = file.metadata()?.len();

        let mut hdr = [0u8; HEADER_SIZE];
        file.read_exact_at(&mut hdr, 0)
            .context("reading BASALTMF 64-byte header")?;

        if &hdr[0..8] != BASALTMF_MAGIC {
            bail!("invalid magic in {} (expected BASALTMF)", path.display());
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != BASALTMF_VERSION {
            bail!("unsupported BASALTMF version {version} (expected {BASALTMF_VERSION})");
        }
        let n_sections = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let file_bytes = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        if file_bytes != actual_len {
            bail!(
                "truncated or mismatched BASALTMF file {}: header says {file_bytes} B, disk has {actual_len} B",
                path.display()
            );
        }

        let mut sections = BTreeMap::new();
        for i in 0..n_sections {
            let mut ent = [0u8; SECTION_ENTRY_SIZE];
            let pos = (HEADER_SIZE + i * SECTION_ENTRY_SIZE) as u64;
            file.read_exact_at(&mut ent, pos)?;
            let nul = ent[..64].iter().position(|&b| b == 0).unwrap_or(64);
            let name = String::from_utf8(ent[..nul].to_vec())
                .with_context(|| format!("invalid UTF-8 in section {i} name"))?;
            let offset = u64::from_le_bytes(ent[64..72].try_into().unwrap());
            let bytes = u64::from_le_bytes(ent[72..80].try_into().unwrap());
            if offset % SECTION_ALIGN != 0 {
                bail!("section '{name}' offset {offset} is not 2 MiB aligned");
            }
            if offset.saturating_add(bytes) > actual_len {
                bail!("section '{name}' exceeds file size");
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

        let meta_sec = sections
            .get("meta")
            .ok_or_else(|| anyhow!("missing 'meta' section"))?;
        let mut meta_buf = vec![0u8; meta_sec.bytes as usize];
        file.read_exact_at(&mut meta_buf, meta_sec.offset)?;
        let meta: Value = serde_json::from_slice(&meta_buf).context("parsing meta JSON")?;

        let arch_str = meta
            .get("arch")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if arch_str != "inkling2" {
            bail!("unsupported pack architecture '{arch_str}' (V1 expects 'inkling2')");
        }

        let kv = meta
            .get("gguf_kv")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("meta missing gguf_kv"))?;
        let get_u = |suffix: &str| -> Result<usize> {
            let key = format!("inkling2.{suffix}");
            kv.get(&key)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| anyhow!("missing gguf_kv '{key}'"))
        };
        let get_f = |suffix: &str, default: f32| -> f32 {
            let key = format!("inkling2.{suffix}");
            kv.get(&key)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .unwrap_or(default)
        };

        let n_layers = get_u("block_count")?;
        let n_embd = get_u("embedding_length")?;
        let n_head = get_u("attention.head_count")?;
        let n_head_kv = get_u("attention.head_count_kv")?;
        let head_dim = get_u("attention.key_length")?;
        let sliding_window = get_u("attention.sliding_window")?;
        let loop_start = get_u("loop.start")?;
        let loop_end = get_u("loop.end")?;
        let loop_passes = get_u("loop.count")?;
        let gate_rank = get_u("loop.gate_rank")?;
        let n_expert = get_u("expert_count")?;
        let n_expert_used = get_u("expert_used_count")?;
        let n_ff_exp = get_u("expert_feed_forward_length")?;
        let context_length = get_u("context_length")?;
        let n_vocab = get_u("vocab_size").unwrap_or(201024);
        let unpadded_vocab = kv
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(200058);

        let swa_pattern: Vec<bool> = kv
            .get("inkling2.attention.sliding_window_pattern")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("missing sliding_window_pattern"))?
            .iter()
            .map(|x| x.as_bool().unwrap_or_else(|| x.as_u64().unwrap_or(0) != 0))
            .collect();
        if swa_pattern.len() != n_layers {
            bail!(
                "sliding_window_pattern length {} != n_layers {}",
                swa_pattern.len(),
                n_layers
            );
        }

        let (visits, num_full_visits, num_swa_visits) =
            LoopModelGeometry::build_visits(n_layers, loop_start, loop_end, loop_passes, &swa_pattern);

        let model_name = meta
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Inkling 2 Mini")
            .to_string();

        let geometry = LoopModelGeometry {
            arch: ModelArch::Inkling2Loop,
            model_name,
            n_layers,
            n_embd,
            n_vocab,
            unpadded_vocab,
            n_head,
            n_head_kv,
            head_dim,
            sliding_window,
            swa_pattern,
            rel_len: get_u("attention.relative_length").unwrap_or(16),
            rel_extent: get_u("attention.relative_extent").unwrap_or(1024),
            conv_len: get_u("shortconv.l_cache").unwrap_or(4),
            attn_res_block_size: get_u("attn_res.block_size").unwrap_or(6),
            qk_clip: get_f("attention.qk_clip", 22.627417),
            rel_clip: get_f("attention.relative_clip", 8.0),
            log_floor: get_f("attention.log_scale_floor", 8192.0),
            log_alpha: get_f("attention.log_scale_alpha", 0.1),
            rms_eps: get_f("attention.layer_norm_rms_epsilon", 1e-6),
            n_expert,
            n_expert_used,
            n_ff_exp,
            expert_scale: get_f("expert_weights_scale", 8.0),
            gate_softcap: get_f("expert_gate_softcap", 4.0),
            up_softcap: get_f("expert_up_softcap", 25.0),
            logit_softcap: get_f("final_logit_softcapping", 30.0),
            loop_start,
            loop_end,
            loop_passes,
            gate_rank,
            context_length,
            image_token_id: kv
                .get("inkling2.image_token_id")
                .and_then(|v| v.as_i64())
                .map(|x| x as i32),
            visits,
            num_full_visits,
            num_swa_visits,
        };

        let dflash2 = if kv.contains_key("inkling2.dflash2.block_count") {
            Some(Dflash2Geometry {
                block_count: get_u("dflash2.block_count")?,
                block_size: get_u("dflash2.block_size").unwrap_or(8),
                head_count: get_u("dflash2.attention.head_count").unwrap_or(32),
                head_count_kv: get_u("dflash2.attention.head_count_kv").unwrap_or(8),
                head_dim: get_u("dflash2.attention.key_length").unwrap_or(128),
                feed_forward_length: get_u("dflash2.feed_forward_length").unwrap_or(6912),
                sliding_window: get_u("dflash2.sliding_window").unwrap_or(2048),
                mask_token_id: get_u("dflash2.mask_token_id").unwrap_or(200056) as u32,
                selector_rank: get_u("dflash2.selector_rank").unwrap_or(256),
                selector_top_k: get_u("dflash2.selector_top_k").unwrap_or(16),
                conv_group: get_u("dflash2.conv_group").unwrap_or(16),
                conv_kernel: get_u("dflash2.conv_kernel").unwrap_or(2),
                rope_base: get_f("dflash2.rope.freq_base", 10000.0),
                rms_eps: get_f("dflash2.attention.layer_norm_rms_epsilon", 1e-6),
                logit_softcap: get_f("dflash2.logit_softcap", 30.0),
                target_layers: kv
                    .get("inkling2.dflash2.target_layers")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| v.len() == 4)
                    .unwrap_or_else(|| vec![5, 23, 41, 48]),
            })
        } else {
            None
        };

        // Parse meta.tensors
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
                        file_offset: sec.offset + rel_off,
                        bytes,
                    },
                );
            }
        }

        // Parse experts.layout
        let exp_sec = sections
            .get("experts")
            .ok_or_else(|| anyhow!("missing 'experts' section"))?;
        let layout_sec = sections
            .get("experts.layout")
            .ok_or_else(|| anyhow!("missing 'experts.layout' section"))?;
        let mut layout_buf = vec![0u8; layout_sec.bytes as usize];
        file.read_exact_at(&mut layout_buf, layout_sec.offset)?;
        let layout_str = String::from_utf8(layout_buf).context("decoding experts.layout")?;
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
            if layer >= n_layers {
                bail!("experts.layout layer {layer} out of range");
            }
            experts[layer] = Some(ExpertLayerSpec {
                layer,
                gu_type,
                d_type,
                section_offset,
                file_offset: exp_sec.offset + section_offset,
                blob_bytes,
            });
        }
        let experts: Vec<ExpertLayerSpec> = experts
            .into_iter()
            .enumerate()
            .map(|(l, e)| e.ok_or_else(|| anyhow!("experts.layout missing layer {l}")))
            .collect::<Result<_>>()?;

        let rsi_patch_tag = meta
            .pointer("/rsi_patch/tag")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(Self {
            path,
            file,
            file_bytes,
            sections,
            geometry,
            dflash2,
            tensors,
            experts,
            rsi_patch_tag,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn sections(&self) -> &BTreeMap<String, SectionEntry> {
        &self.sections
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn rsi_patch_tag(&self) -> Option<&str> {
        self.rsi_patch_tag.as_deref()
    }

    pub fn read_section(&self, name: &str) -> Result<Vec<u8>> {
        let sec = self
            .sections
            .get(name)
            .ok_or_else(|| anyhow!("missing section '{name}'"))?;
        let mut buf = vec![0u8; sec.bytes as usize];
        self.file.read_exact_at(&mut buf, sec.offset)?;
        Ok(buf)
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
            self.file.read_exact_at(&mut chunk[..take], off)?;
            hasher.update(&chunk[..take]);
            off += take as u64;
            remaining -= take as u64;
        }
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(digest == sec.sha256)
    }

    pub fn read_exact_at(&self, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        self.file
            .read_exact_at(dst, file_offset)
            .with_context(|| format!("reading {} bytes at offset {file_offset}", dst.len()))
    }
}

impl ModelPack for BasaltContainer {
    fn arch(&self) -> ModelArch {
        self.geometry.arch
    }

    fn geometry(&self) -> &LoopModelGeometry {
        &self.geometry
    }

    fn dflash2_geometry(&self) -> Option<&Dflash2Geometry> {
        self.dflash2.as_ref()
    }

    fn tensor_meta(&self, name: &str) -> Option<&TensorSpec> {
        self.tensors.get(name)
    }

    fn expert_layer(&self, layer: usize) -> Option<&ExpertLayerSpec> {
        self.experts.get(layer)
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
        let off = spec.file_offset + (expert as u64) * spec.blob_bytes;
        self.read_exact_at(off, dst)
    }

    fn tokenizer_assets(&self) -> Result<TokenizerAssets> {
        let tokenizer_json = String::from_utf8(self.read_section("tokenizer/tokenizer.json")?)?;
        let vocab_json = String::from_utf8(self.read_section("tokenizer/vocab.json")?)?;
        let merges_txt = String::from_utf8(self.read_section("tokenizer/merges.txt")?)?;
        let token_type_json = self
            .read_section("tokenizer/token_type.json")
            .ok()
            .and_then(|b| String::from_utf8(b).ok());
        let chat_template_jinja =
            String::from_utf8(self.read_section("tokenizer/chat_template.jinja")?)?;
        Ok(TokenizerAssets {
            tokenizer_json,
            vocab_json,
            merges_txt,
            token_type_json,
            chat_template_jinja,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIVE_PACK: &str = "/home/jeffrey-watts/model-tests/basalt-inkling-20261121/models/Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt";

    #[test]
    fn open_live_inkling2_pack_and_verify_geometry() {
        if !Path::new(LIVE_PACK).exists() {
            return;
        }
        let pack = BasaltContainer::open(LIVE_PACK).expect("open live BASALTMF v2 pack");
        let g = pack.geometry();
        assert_eq!(g.n_layers, 24);
        assert_eq!(g.n_embd, 2304);
        assert_eq!(g.n_head, 24);
        assert_eq!(g.n_head_kv, 8);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.loop_start, 6);
        assert_eq!(g.loop_end, 18);
        assert_eq!(g.loop_passes, 3);
        assert_eq!(g.visits.len(), 48);
        assert_eq!(g.num_full_visits, 8);
        assert_eq!(g.num_swa_visits, 40);
        assert_eq!(g.full_kv_bytes_per_token_fp8(), 16 * 1024);

        // Verify loop anchor mapping: L11 p0/p1 -> L11 p2, L17 p0/p1 -> L17 p2
        let full_visits: Vec<_> = g.visits.iter().filter(|v| !v.is_swa).collect();
        assert_eq!(full_visits.len(), 8);
        assert_eq!(full_visits[0].layer, 5);
        assert_eq!(full_visits[0].anchor_full_visit_idx, None);
        assert_eq!(full_visits[1].layer, 11); // pass 0
        assert_eq!(full_visits[1].anchor_full_visit_idx, Some(5)); // pass 2 of L11
        assert_eq!(full_visits[2].layer, 17); // pass 0
        assert_eq!(full_visits[2].anchor_full_visit_idx, Some(6)); // pass 2 of L17
        assert_eq!(full_visits[7].layer, 23);

        // Verify NVFP4 L0-19 & Q8_0 L20-23 expert layout
        assert_eq!(pack.expert_layer(0).unwrap().gu_type, 40);
        assert_eq!(pack.expert_layer(0).unwrap().blob_bytes, 4_478_992);
        assert_eq!(pack.expert_layer(20).unwrap().gu_type, 8);
        assert_eq!(pack.expert_layer(20).unwrap().blob_bytes, 8_460_288);

        // Verify SHA-256 on metadata & tokenizer sections (fast)
        for sec in ["meta", "experts.layout", "tokenizer/chat_template.jinja", "tokenizer/tokenizer.json"] {
            assert!(pack.verify_section_sha256(sec).unwrap(), "SHA-256 mismatch on {sec}");
        }

        // Verify reading one expert blob & one dense tensor works
        let mut exp0 = vec![0u8; 4_478_992];
        pack.read_expert_blob_into(0, 0, &mut exp0).unwrap();
        let mut norm0 = vec![0u8; 2304 * 4];
        pack.read_tensor_into("blk.0.attn_norm.weight", &mut norm0).unwrap();
        assert!(pack.dflash2_geometry().is_some());
    }
}
