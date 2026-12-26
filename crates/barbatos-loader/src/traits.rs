use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    Inkling2Loop,
    Qwen4Moe,
    GlmLoop,
    CustomLooped,
    #[serde(rename = "deepseek41")]
    DeepSeek41,
    #[serde(rename = "muse_glimmer")]
    MuseGlimmer,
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
    /// Up-projection type. Equal to `gu_type` on v5/legacy layouts; independent on v7+.
    #[serde(default)]
    pub up_type: i32,
    /// True when `experts.layout` v8 gives each expert its own offset/type triple.
    #[serde(default)]
    pub per_expert: bool,
    /// Relative byte offset inside the `experts` section.
    pub section_offset: u64,
    /// Absolute byte offset within the container file.
    pub file_offset: u64,
    /// Bytes per individual expert blob (v5/v7 uniform; first expert for v8).
    pub blob_bytes: u64,
}

/// Per-expert descriptor from `experts.layout` (v5/v7 uniform or v8 hybrid).
/// The blob is `[gate | up | down]` at `file_offset`, with the role byte sizes
/// implied by `(gate_type, up_type, down_type)` and the model geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBlobDesc {
    pub layer: usize,
    pub expert: usize,
    pub gate_type: i32,
    pub up_type: i32,
    pub down_type: i32,
    pub gate_bytes: u64,
    pub up_bytes: u64,
    pub down_bytes: u64,
    pub blob_bytes: u64,
    /// Relative byte offset inside the `experts` section.
    pub section_offset: u64,
    /// Absolute byte offset within the container file.
    pub file_offset: u64,
}

/// DeepSeek-V4.1 Engram table spec (O_DIRECT-readable `engram` section).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngramTableSpec {
    pub section: String,
    pub file_offset: u64,
    pub row_bytes: u32,
    pub row_values: u32,
    pub type_id: i32,
    pub layer_ids: Vec<usize>,
    pub rows_per_layer: Vec<u64>,
    pub n_gram: usize,
    pub n_heads: usize,
    pub pad_token_id: usize,
    /// `[layer_slot * n_gram]`
    pub mult: Vec<u64>,
    /// `[layer_slot * n_cols]` head vocab sizes / primes.
    pub primes: Vec<u64>,
    /// `[layer_slot * n_cols]` row offsets.
    pub offsets: Vec<u64>,
    /// token id -> compressed id, negative or out of range = dead.
    pub token_map: Vec<i32>,
}

impl EngramTableSpec {
    pub fn n_cols(&self) -> usize {
        self.n_gram.saturating_sub(1) * self.n_heads
    }

    pub fn total_rows(&self) -> u64 {
        self.rows_per_layer.iter().copied().sum()
    }
}

/// Optional DSpark drafter section metadata (`meta.dspark`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsparkSpec {
    pub section: String,
    pub file_offset: u64,
    pub bytes: u64,
    pub architecture: String,
    pub nvfp4: Option<DsparkNvfp4Spec>,
    pub stage_layout: Vec<DsparkExpertStageSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsparkNvfp4Spec {
    pub section: String,
    pub layout: String,
    pub type_name: String,
    pub type_id: i32,
    pub stages: Vec<usize>,
    pub n_expert: usize,
    pub blob_bytes: u64,
    pub tail: String,
    pub original_expert_bytes: u64,
    pub nvfp4_expert_bytes: u64,
    pub saved_bytes: u64,
    pub dspark_gguf_bytes: u64,
    pub kept_tensors: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DsparkExpertStageSpec {
    pub stage: usize,
    pub gate_type: i32,
    pub up_type: i32,
    pub down_type: i32,
    pub section_offset: u64,
    pub file_offset: u64,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexMode {
    /// No indexer on this layer (compress ratio 0).
    None,
    /// Score every visible compressed row, keep top-512.
    Full,
    /// As Full, plus pick candidate blocks into `cand_ids` (layer 20).
    Level1,
    /// Score only rows inside `cand_ids`' blocks, keep top-512.
    Level2,
}

/// Complete architectural geometry for DeepSeek-V4.1-Flash-1214 (`arch = "deepseek41"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSeek41ModelGeometry {
    pub model_name: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub context_length: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    /// Per layer, length `n_layers`: 0 = SWA-only, 2 = CSA, 1 = HCA.
    pub compress_ratios: Vec<u8>,
    pub sliding_window: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<u64>,
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub dspark_block_size: usize,
    pub dspark_target_layer_ids: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_expert_shared: usize,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub rms_eps: f32,
}

impl DeepSeek41ModelGeometry {
    pub fn compress_ratio(&self, layer: usize) -> u8 {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    pub fn kv_source(&self, layer: usize) -> Option<usize> {
        self.kv_source_layer_ids
            .iter()
            .copied()
            .filter(|&l| l <= layer)
            .max()
    }

    pub fn index_source(&self, layer: usize) -> Option<usize> {
        self.index_source_layer_ids
            .iter()
            .copied()
            .filter(|&l| l <= layer)
            .max()
    }

    pub fn owns_cache(&self, layer: usize) -> bool {
        self.compress_ratio(layer) != 0 && self.kv_source_layer_ids.contains(&layer)
    }

    pub fn index_mode(&self, layer: usize) -> IndexMode {
        if self.compress_ratio(layer) == 0 {
            return IndexMode::None;
        }
        if self.index_source(layer) != Some(layer) {
            return IndexMode::None;
        }
        if layer < self.candidate_source_layer_id {
            IndexMode::Full
        } else if layer == self.candidate_source_layer_id {
            IndexMode::Level1
        } else {
            IndexMode::Level2
        }
    }

    pub fn engram_slot(&self, layer: usize) -> Option<usize> {
        self.engram_layer_ids.iter().position(|&l| l == layer)
    }

    pub fn engram_n_cols(&self) -> usize {
        self.engram_max_ngram_size.saturating_sub(1) * self.engram_n_heads
    }

    pub fn engram_rows_per_token(&self) -> usize {
        self.engram_layer_ids.len() * self.engram_n_cols()
    }

    pub fn dspark_target_slot(&self, layer: usize) -> Option<usize> {
        self.dspark_target_layer_ids
            .iter()
            .position(|&l| l == layer)
    }

    /// Number of dense (non-routed-expert) parameters in one layer.
    pub fn dense_layer_params(&self, layer: usize) -> u64 {
        let h = self.n_embd as u64;
        let hd = self.head_dim as u64;
        let nh = self.n_head as u64;
        let ql = self.q_lora_rank as u64;
        let ol = self.o_lora_rank as u64;
        let og = self.o_groups as u64;
        let ff = self.n_ff_exp as u64;

        let q_a = ql * h;
        let q_b = nh * hd * ql;
        let kv = hd * h;
        // o_groups partitions the 64 heads: 8 groups x (8 heads x 512) -> 1024.
        // The grouped output projection is ol * nh * hd = 33.55M/layer, not
        // og * ol * nh * hd (which overcounts attn_output_a by 8x).
        let o_a = ol * nh * hd;
        let o_b = h * og * ol;
        let shared = (self.n_expert_shared as u64) * 3 * ff * h;
        let router = (self.n_expert as u64) * h + (self.n_expert as u64);
        let hc = 2 * (24 * 4 * h + 3 + 24);
        let norms = 2 * h + ql + hd + nh;

        let mut p = q_a + q_b + kv + o_a + o_b + shared + router + hc + norms;

        if self.owns_cache(layer) {
            let ratio = self.compress_ratio(layer) as u64;
            p += hd * h + hd;
            if ratio == 2 {
                p += hd * h;
            }
            p += (self.index_head_dim as u64) * hd + self.index_head_dim as u64;
        }
        if self.index_source(layer) == Some(layer) && self.compress_ratio(layer) != 0 {
            p += (self.index_n_heads as u64) * (self.index_head_dim as u64) * ql
                + (self.index_n_heads as u64) * h;
        }
        if self.engram_slot(layer).is_some() {
            p += (self.engram_n_cols() as u64)
                * (self.engram_head_dim as u64)
                * (self.hc_mult as u64 + 1)
                * h
                + (self.hc_mult as u64) * h;
        }
        p
    }

    pub fn dense_total_params(&self) -> u64 {
        (0..self.n_layers).map(|l| self.dense_layer_params(l)).sum()
    }

    pub fn dense_weight_bytes(&self, values_per_block: u64, bytes_per_block: u64) -> u64 {
        let p = self.dense_total_params();
        if values_per_block == 0 {
            return 0;
        }
        p.div_ceil(values_per_block) * bytes_per_block
    }

    pub fn head_params(&self) -> u64 {
        (self.n_vocab as u64) * (self.n_embd as u64)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_layers == 0 || self.n_embd == 0 || !self.n_embd.is_multiple_of(32) {
            return Err("bad n_layers/n_embd".into());
        }
        if self.compress_ratios.len() != self.n_layers {
            return Err(format!(
                "compress_ratios len {} != n_layers {}",
                self.compress_ratios.len(),
                self.n_layers
            ));
        }
        if self.n_head_kv != 1 {
            return Err("DeepSeek-V4.1 has one shared KV latent head".into());
        }
        if self.head_dim != 512 {
            return Err(format!("head_dim {} != 512", self.head_dim));
        }
        if self.index_head_dim != 128 {
            return Err(format!("index_head_dim {} != 128", self.index_head_dim));
        }
        if self.sliding_window != 128 {
            return Err(format!("sliding_window {} != 128", self.sliding_window));
        }
        for &l in &self.kv_source_layer_ids {
            if l >= self.n_layers || self.compress_ratio(l) == 0 {
                return Err(format!(
                    "kv source layer {l} has ratio 0 or is out of range"
                ));
            }
        }
        if self.engram_layer_ids.len() != self.engram_num_embeddings.len() {
            return Err("engram layer/embedding count mismatch".into());
        }
        if self.engram_max_ngram_size < 2 || self.engram_max_ngram_size > 9 {
            return Err("engram_max_ngram_size out of range".into());
        }
        for &l in &self.engram_layer_ids {
            if l >= self.n_layers {
                return Err(format!("engram layer {l} out of range"));
            }
        }
        for &l in &self.dspark_target_layer_ids {
            if l >= self.n_layers {
                return Err(format!("dspark target layer {l} out of range"));
            }
        }
        if self.dspark_target_layer_ids.is_empty()
            || self.dspark_target_layer_ids.len() > self.dspark_block_size
        {
            return Err("dspark target layer count must be 1..=dspark_block_size".into());
        }
        Ok(())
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
    /// DeepSeek-V4.1 geometry when the pack is `arch = "deepseek41"`.
    fn deepseek41_geometry(&self) -> Option<&DeepSeek41ModelGeometry> {
        None
    }
    /// Engram table spec when the pack carries an `engram` section.
    fn engram_table(&self) -> Option<&EngramTableSpec> {
        None
    }
    /// Optional DSpark drafter spec (`meta.dspark`).
    fn dspark_section(&self) -> Option<&DsparkSpec> {
        None
    }
    /// Vision tower spec when the pack enumerates a `vision/mmproj` tower; `None` otherwise.
    fn vision_tower(&self) -> Option<&VisionTowerSpec> {
        None
    }
    fn dflash2_geometry(&self) -> Option<&Dflash2Geometry>;
    fn tensor_meta(&self, name: &str) -> Option<&TensorSpec>;
    fn expert_layer(&self, layer: usize) -> Option<&ExpertLayerSpec>;
    /// Per-expert descriptor for `experts.layout` v5/v7/v8 packs.
    fn expert_descriptor(&self, _layer: usize, _expert: usize) -> Option<&ExpertBlobDesc> {
        None
    }
    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()>;
    fn read_expert_blob_into(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<()>;
    /// Offloaded NVMe `pread` + Q4_0 dequantization for Qwen4 PLE n-gram rows (`dst_f32.len() == row_ids.len() * 128`).
    fn read_ple_rows_q4_0(&self, _row_ids: &[u64], _dst_f32: &mut [f32]) -> Result<()> {
        anyhow::bail!("PLE n-gram table not present in this pack")
    }
    /// Raw row reads from the DeepSeek-V4.1 `engram` section (`dst.len() == row_ids.len() * row_bytes`).
    fn read_engram_rows_raw(&self, _row_ids: &[u64], _dst: &mut [u8]) -> Result<()> {
        anyhow::bail!("Engram table not present in this pack")
    }
    fn tokenizer_assets(&self) -> Result<TokenizerAssets>;
}
