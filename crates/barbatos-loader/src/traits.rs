use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    Inkling2Loop,
    Qwen4Moe,
    GlmLoop,
    CustomLooped,
}

/// One logical application of a physical layer during a single token forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Visit {
    pub visit_idx: usize,
    pub layer: usize,
    pub pass: usize,
    pub is_swa: bool,
    /// For full-attention visits (`!is_swa`), the dense index in `0..num_full_visits`.
    pub full_visit_idx: Option<usize>,
    /// For looped full-attention visits (`pass < loop_passes - 1`), the `full_visit_idx` of the final pass anchor.
    pub anchor_full_visit_idx: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopModelGeometry {
    pub arch: ModelArch,
    pub model_name: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub unpadded_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub swa_pattern: Vec<bool>,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub conv_len: usize,
    pub attn_res_block_size: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub expert_scale: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub logit_softcap: f32,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub gate_rank: usize,
    pub context_length: usize,
    pub image_token_id: Option<i32>,
    pub visits: Vec<Visit>,
    pub num_full_visits: usize,
    pub num_swa_visits: usize,
}

impl LoopModelGeometry {
    /// Bytes per token across all full-attention visits in FP8 (E4M3, 1 byte/element, K+V).
    pub fn full_kv_bytes_per_token_fp8(&self) -> usize {
        self.num_full_visits * 2 * self.n_head_kv * self.head_dim
    }

    /// Fixed micro-state bytes per slot for all SWA rings + short-conv rings.
    pub fn micro_state_bytes_per_slot_fp8(&self, max_decode_rows: usize) -> usize {
        let swa_cells = self.sliding_window + max_decode_rows;
        let swa_bytes = self.num_swa_visits * swa_cells * 2 * self.n_head_kv * self.head_dim;
        // 4 conv rings per visit (k_ring[16][1024], v_ring[16][1024], a_ring[16][n_embd], m_ring[16][n_embd]) in f32
        let kv_dim = self.n_head_kv * self.head_dim;
        let conv_ring = 16usize;
        let conv_bytes = self.visits.len() * conv_ring * (2 * kv_dim + 2 * self.n_embd) * 4;
        swa_bytes + conv_bytes
    }

    pub fn build_visits(
        n_layers: usize,
        loop_start: usize,
        loop_end: usize,
        loop_passes: usize,
        swa_pattern: &[bool],
    ) -> (Vec<Visit>, usize, usize) {
        let ls = loop_start.min(n_layers);
        let le = loop_end.min(n_layers).max(ls);
        let passes = loop_passes.max(1);
        let mut raw = Vec::new();
        for l in 0..ls {
            raw.push((l, 0usize));
        }
        for p in 0..passes {
            for l in ls..le {
                raw.push((l, p));
            }
        }
        for l in le..n_layers {
            raw.push((l, 0usize));
        }

        let mut full_count = 0usize;
        let mut swa_count = 0usize;
        let mut visits = Vec::with_capacity(raw.len());
        let mut last_pass_full_idx = std::collections::HashMap::<usize, usize>::new();

        for (visit_idx, &(layer, pass)) in raw.iter().enumerate() {
            let is_swa = swa_pattern.get(layer).copied().unwrap_or(true);
            let full_visit_idx = if is_swa {
                swa_count += 1;
                None
            } else {
                let idx = full_count;
                full_count += 1;
                if layer >= ls && layer < le && pass == passes - 1 {
                    last_pass_full_idx.insert(layer, idx);
                }
                Some(idx)
            };
            visits.push(Visit {
                visit_idx,
                layer,
                pass,
                is_swa,
                full_visit_idx,
                anchor_full_visit_idx: None,
            });
        }

        for v in &mut visits {
            if !v.is_swa && v.layer >= ls && v.layer < le && v.pass < passes - 1 {
                v.anchor_full_visit_idx = last_pass_full_idx.get(&v.layer).copied();
            }
        }

        (visits, full_count, swa_count)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dflash2Geometry {
    pub block_count: usize,
    pub block_size: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub feed_forward_length: usize,
    pub sliding_window: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub conv_group: usize,
    pub conv_kernel: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub logit_softcap: f32,
    pub target_layers: Vec<usize>,
}

/// Presence/geometry of a model's NextN/MTP head, derived purely from the
/// pack's tensor manifest (no file I/O, no GPU). A pack "has an MTP head"
/// iff at least one `mtp.blk.{l}.*` layer is present; the fusion block
/// (`mtp.fc_*` + `mtp.pre_fc_norm_*`) and the output HC block
/// (`mtp.output_hc_*`) are reported separately so callers can distinguish a
/// complete head from a partial/corrupt one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpGeometry {
    /// Number of consecutive MTP layers starting at `mtp.blk.0` (1 for Qwen4).
    pub n_layers: usize,
    /// Both fusion projections and both pre-FC norms are present.
    pub has_fusion: bool,
    /// The full `mtp.output_hc_{norm,down,up}` trio is present.
    pub has_output_hc: bool,
    /// Number of layers present in the pack's `mtp/experts` section.
    pub experts_layers: usize,
}

impl MtpGeometry {
    /// A head is complete (loadable) only when every piece the runtime
    /// needs is present: layer(s), fusion block, output HC, and routed
    /// experts for every layer.
    pub fn is_complete(&self) -> bool {
        self.n_layers > 0
            && self.has_fusion
            && self.has_output_hc
            && self.experts_layers >= self.n_layers
    }
}

/// Detect MTP geometry from a set of tensor names plus the number of
/// `mtp/experts` layers. Pure function — unit-testable without a pack file.
pub fn detect_mtp_geometry<'a>(
    tensor_names: impl Iterator<Item = &'a str>,
    mtp_expert_layers: usize,
) -> Option<MtpGeometry> {
    let names: std::collections::BTreeSet<&str> = tensor_names.collect();
    let mut n_layers = 0usize;
    while names.contains(format!("mtp.blk.{n_layers}.attn_q.weight").as_str()) {
        n_layers += 1;
    }
    if n_layers == 0 {
        return None;
    }
    let has_fusion = [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    ]
    .iter()
    .all(|n| names.contains(n));
    let has_output_hc = [
        "mtp.output_hc_norm.weight",
        "mtp.output_hc_down.weight",
        "mtp.output_hc_up.weight",
    ]
    .iter()
    .all(|n| names.contains(n));
    Some(MtpGeometry {
        n_layers,
        has_fusion,
        has_output_hc,
        experts_layers: mtp_expert_layers,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype_name: String,
    pub type_id: i32,
    pub shape: Vec<u64>,
    pub section: String,
    /// Absolute byte offset within the container file.
    pub file_offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ExpertLayerSpec {
    pub layer: usize,
    pub gu_type: i32,
    pub d_type: i32,
    /// Relative byte offset inside the `experts` section.
    pub section_offset: u64,
    /// Absolute byte offset within the container file.
    pub file_offset: u64,
    /// Bytes per individual expert blob (128 experts laid out contiguously).
    pub blob_bytes: u64,
}

/// One logical visit of a Qwen4 layer under runtime `[loop_start, loop_end) x loop_passes` scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4Visit {
    pub visit_idx: usize,
    pub layer: usize,
    pub pass: usize,
    pub is_full_attn: bool,
    /// Index in `0..num_linear_visits` if GDN linear attention.
    pub linear_visit_idx: Option<usize>,
    /// Index in `0..num_full_visits` if QSA full attention.
    pub full_visit_idx: Option<usize>,
}

/// Offloaded Q4_0 or Q8_0 Per-Layer N-Gram Embedding table metadata (stored in `.basalt` `ple` or `gguf` section).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleTableSpec {
    pub section: String,
    pub file_offset: u64,
    pub total_rows: u64,
    pub dim: usize,
    pub row_bytes: usize,
    pub layer_idx: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub conv_dilation: usize,
    #[serde(default)]
    pub multipliers: Option<[i64; 3]>,
    #[serde(default)]
    pub offsets: Option<[i64; 16]>,
    #[serde(default)]
    pub vocab_sizes: Option<[i64; 16]>,
}

/// Per-row scaled int8 dense projection stored in a BASALTMF v2 `dense_i8` section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseI8TensorSpec {
    pub name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub codes_file_offset: u64,
    pub scales_file_offset: u64,
}

/// Complete architectural and runtime-loop geometry for Qwen4-35B-A3B (`arch = "qwen4_moe"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4ModelGeometry {
    pub model_name: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub context_length: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub full_pattern: Vec<bool>,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    pub ssm_key_heads: usize,
    pub ssm_val_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_conv_kernel: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub image_token_id: Option<i32>,
    // Runtime-scheduled Gen-4 loop geometry (`[16, 24) x 2, alpha=0.35, blend=exit`)
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub loop_alpha: f32,
    pub loop_blend: String,
    pub ple: Option<PleTableSpec>,
    pub visits: Vec<Qwen4Visit>,
    pub num_linear_visits: usize,
    pub num_full_visits: usize,
}

impl Qwen4ModelGeometry {
    pub fn build_visits(
        n_layers: usize,
        loop_start: usize,
        loop_end: usize,
        loop_passes: usize,
        full_pattern: &[bool],
    ) -> (Vec<Qwen4Visit>, usize, usize) {
        let mut raw = Vec::new();
        let ls = loop_start.min(n_layers);
        let le = loop_end.min(n_layers).max(ls);
        let passes = loop_passes.max(1);
        for l in 0..ls {
            raw.push((l, 0usize));
        }
        for p in 0..passes {
            for l in ls..le {
                raw.push((l, p));
            }
        }
        for l in le..n_layers {
            raw.push((l, 0usize));
        }
        let mut lin = 0usize;
        let mut full = 0usize;
        let mut visits = Vec::with_capacity(raw.len());
        for (visit_idx, &(layer, pass)) in raw.iter().enumerate() {
            let is_full_attn = full_pattern.get(layer).copied().unwrap_or(false);
            let (linear_visit_idx, full_visit_idx) = if is_full_attn {
                let idx = full;
                full += 1;
                (None, Some(idx))
            } else {
                let idx = lin;
                lin += 1;
                (Some(idx), None)
            };
            visits.push(Qwen4Visit {
                visit_idx,
                layer,
                pass,
                is_full_attn,
                linear_visit_idx,
                full_visit_idx,
            });
        }
        (visits, lin, full)
    }

    /// Bytes per token across all QSA full-attention visits in FP8 (`K + V`).
    pub fn qsa_kv_bytes_per_token_fp8(&self) -> usize {
        self.num_full_visits * 2 * self.n_head_kv * self.head_dim
    }
}

/// Vision tower (Qwen3-VL-style ViT + `qwen3vl_merger` projector) enumerated from a
/// BASALTMF `vision/mmproj` section.
///
/// Every field is derived from the `meta.tensors` shapes of the `model.visual.*`
/// tensors: the pack's `gguf_kv` carries no vision config keys besides
/// `image_token_id` (see `docs/vision-design.md` sections 3 and 5). Shapes in
/// `meta.tensors` use GGUF dimension order (fastest axis first), so a linear
/// weight stored as `[in, out]` reads `shape[0] = in_features`,
/// `shape[1] = out_features`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionTowerSpec {
    /// BASALTMF section holding the tower weights (`vision/mmproj`).
    pub section: String,
    /// Absolute byte offset of the section within the container file.
    pub file_offset: u64,
    /// Section size in bytes.
    pub section_bytes: u64,
    /// Number of enumerated `model.visual.*` tensors in the section.
    pub tensor_count: usize,
    /// ViT block count (`model.visual.blocks.{0..n_blocks}`).
    pub n_blocks: usize,
    /// ViT hidden size (1152 for Qwen4-35B-A3B).
    pub hidden_size: usize,
    /// ViT MLP intermediate size (4304).
    pub mlp_size: usize,
    /// Patch width/height in pixels (16).
    pub patch_size: usize,
    /// Temporal patch depth in frames (2); still images duplicate the frame.
    pub temporal_patch: usize,
    /// Patch input channels (3 = RGB).
    pub in_channels: usize,
    /// Learned position-embedding rows (2304 = 48x48 grid).
    pub pos_embed_len: usize,
    /// Spatial merge factor: `spatial_merge x spatial_merge` patches merge into one LLM token (2).
    pub spatial_merge: usize,
    /// Merger fc1 in-features = `hidden_size * spatial_merge^2` (4608).
    pub merger_inner: usize,
    /// Merger output width; equals the LLM embedding width on a well-formed pack (2048).
    pub out_dim: usize,
    /// dtype shared by all tower tensors (`BF16`).
    pub dtype_name: String,
}

#[derive(Debug, Clone)]
pub struct TokenizerAssets {
    pub tokenizer_json: String,
    pub vocab_json: String,
    pub merges_txt: String,
    pub token_type_json: Option<String>,
    pub chat_template_jinja: String,
    pub tiktoken_model: Option<String>,
    pub tokenizer_config_json: Option<String>,
}

pub trait ModelPack: Send + Sync {
    fn arch(&self) -> ModelArch;
    fn geometry(&self) -> &LoopModelGeometry;
    fn qwen4_geometry(&self) -> Option<&Qwen4ModelGeometry> {
        None
    }
    /// Vision tower spec when the pack enumerates a `vision/mmproj` tower; `None` otherwise.
    fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        None
    }
    fn dflash2_geometry(&self) -> Option<&Dflash2Geometry>;
    /// MTP/NextN head geometry, when the pack carries one (default: none).
    fn mtp_geometry(&self) -> Option<MtpGeometry> {
        None
    }
    fn tensor_meta(&self, name: &str) -> Option<&TensorSpec>;
    fn expert_layer(&self, layer: usize) -> Option<&ExpertLayerSpec>;
    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()>;
    fn read_expert_blob_into(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<()>;
    /// Offloaded NVMe `pread` + Q4_0 dequantization for Qwen4 PLE n-gram rows (`dst_f32.len() == row_ids.len() * 128`).
    fn read_ple_rows_q4_0(&self, _row_ids: &[u64], _dst_f32: &mut [f32]) -> Result<()> {
        anyhow::bail!("PLE n-gram table not present in this pack")
    }
    fn tokenizer_assets(&self) -> Result<TokenizerAssets>;
}

#[cfg(test)]
mod mtp_geometry_tests {
    use super::detect_mtp_geometry;

    fn full_head_names() -> Vec<String> {
        vec![
            "mtp.fc_embedding.weight".to_string(),
            "mtp.fc_hidden.weight".to_string(),
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            "mtp.pre_fc_norm_hidden.weight".to_string(),
            "mtp.output_hc_norm.weight".to_string(),
            "mtp.output_hc_down.weight".to_string(),
            "mtp.output_hc_up.weight".to_string(),
            "mtp.blk.0.attn_q.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "token_embd.weight".to_string(),
        ]
    }

    #[test]
    fn detects_complete_single_layer_head() {
        let names = full_head_names();
        let g = detect_mtp_geometry(names.iter().map(|s| s.as_str()), 1)
            .expect("head must be detected");
        assert_eq!(g.n_layers, 1);
        assert!(g.has_fusion);
        assert!(g.has_output_hc);
        assert_eq!(g.experts_layers, 1);
        assert!(g.is_complete());
    }

    #[test]
    fn no_mtp_tensors_means_no_head() {
        let names = ["blk.0.attn_q.weight", "token_embd.weight"];
        assert!(detect_mtp_geometry(names.iter().copied(), 0).is_none());
    }

    #[test]
    fn partial_head_is_detected_but_incomplete() {
        // Layer present, fusion/output_hc/experts missing.
        let names = ["mtp.blk.0.attn_q.weight"];
        let g = detect_mtp_geometry(names.iter().copied(), 0).expect("detected");
        assert_eq!(g.n_layers, 1);
        assert!(!g.has_fusion);
        assert!(!g.has_output_hc);
        assert!(!g.is_complete());
    }

    #[test]
    fn missing_experts_marks_head_incomplete() {
        let names = full_head_names();
        let g = detect_mtp_geometry(names.iter().map(|s| s.as_str()), 0)
            .expect("head must be detected");
        assert!(g.has_fusion);
        assert!(g.has_output_hc);
        assert_eq!(g.experts_layers, 0);
        assert!(!g.is_complete());
    }

    #[test]
    fn non_consecutive_layers_do_not_count() {
        // mtp.blk.1 without mtp.blk.0 is not a usable head.
        let names = ["mtp.blk.1.attn_q.weight"];
        assert!(detect_mtp_geometry(names.iter().copied(), 1).is_none());
    }
}
