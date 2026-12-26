//! Qwen3-Embedding loader + tokenizer (MOD-1075 real encoder).
//!
//! Loads a Hugging Face Qwen3-Embedding checkpoint directory (config.json +
//! safetensors shards + tokenizer.json) with no Python in the path:
//! - [`Qwen3EmbedConfig`] mirrors the checkpoint's config.json.
//! - [`SafetensorsSet`] is a minimal read-only safetensors shard reader
//!   (header JSON + byte ranges), driven by model.safetensors.index.json
//!   when present.
//! - [`Qwen3EmbedTokenizer`] is a byte-level BPE over tokenizer.json's vocab
//!   and added tokens, using the Qwen3 pretokenizer pattern and the shared
//!   bpe_common merge machinery. Its post-processor appends `<|endoftext|>`
//!   (id 151643) to every sequence, exactly like the reference tokenizer.json
//!   TemplateProcessing step — the embedding is pooled at that final token.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde::Deserialize;

use crate::bpe_common::{bpe_merge_spans, for_each_pretokenized_chunk, gpt2_bytes_to_unicode};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3EmbedConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
}

fn default_true() -> bool {
    true
}

impl Qwen3EmbedConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text).context("parse config.json")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        // NOTE: Qwen3 head_dim is independent of hidden_size — for the 4B,
        // q_dim = 32 heads * 128 = 4096 while hidden_size is 2560. The Q
        // projection widens and O narrows; do not assume equality.
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            bail!("num_attention_heads not divisible by num_key_value_heads");
        }
        Ok(())
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
}

// ---------------------------------------------------------------------------
// Safetensors shard reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    Bf16,
    F16,
    F32,
    I64,
}

impl StDtype {
    pub fn byte_len(&self) -> usize {
        match self {
            StDtype::Bf16 | StDtype::F16 => 2,
            StDtype::F32 => 4,
            StDtype::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StTensorInfo {
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub shard: PathBuf,
    /// Absolute byte offset of the tensor data inside the shard file.
    pub data_offset: u64,
    pub data_len: u64,
}

pub struct SafetensorsSet {
    tensors: HashMap<String, StTensorInfo>,
}

#[derive(Deserialize)]
struct StHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: (u64, u64),
}

impl SafetensorsSet {
    /// Open every shard of a checkpoint directory. Uses
    /// model.safetensors.index.json when present, else a single
    /// model.safetensors.
    pub fn open(dir: &Path) -> Result<Self> {
        let mut shard_names: Vec<String> = Vec::new();
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let text = std::fs::read_to_string(&index_path).context("read safetensors index")?;
            let v: serde_json::Value = serde_json::from_str(&text).context("parse index")?;
            let map = v
                .get("weight_map")
                .and_then(|m| m.as_object())
                .ok_or_else(|| anyhow!("index missing weight_map"))?;
            for shard in map.values() {
                if let Some(s) = shard.as_str() {
                    if !shard_names.iter().any(|x| x == s) {
                        shard_names.push(s.to_string());
                    }
                }
            }
            shard_names.sort();
        } else {
            shard_names.push("model.safetensors".to_string());
        }

        let mut tensors = HashMap::new();
        for shard_name in &shard_names {
            let shard_path = dir.join(shard_name);
            Self::read_shard_header(&shard_path, &mut tensors)
                .with_context(|| format!("read shard {shard_name}"))?;
        }
        Ok(Self { tensors })
    }

    fn read_shard_header(shard_path: &Path, out: &mut HashMap<String, StTensorInfo>) -> Result<()> {
        let mut f = File::open(shard_path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        let mut header_buf = vec![0u8; header_len as usize];
        f.read_exact(&mut header_buf)?;
        let header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&header_buf).context("parse safetensors header")?;
        let data_base = 8 + header_len;
        for (name, val) in header {
            if name == "__metadata__" {
                continue;
            }
            let entry: StHeaderEntry =
                serde_json::from_value(val).with_context(|| format!("header entry {name}"))?;
            let dtype = match entry.dtype.as_str() {
                "BF16" => StDtype::Bf16,
                "F16" => StDtype::F16,
                "F32" => StDtype::F32,
                "I64" => StDtype::I64,
                other => bail!("unsupported safetensors dtype {other} for {name}"),
            };
            let (begin, end) = entry.data_offsets;
            out.insert(
                name,
                StTensorInfo {
                    dtype,
                    shape: entry.shape,
                    shard: shard_path.to_path_buf(),
                    data_offset: data_base + begin,
                    data_len: end - begin,
                },
            );
        }
        Ok(())
    }

    pub fn info(&self, name: &str) -> Result<&StTensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor {name} not in checkpoint"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Read a tensor's raw bytes.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        let mut f = File::open(&info.shard)?;
        f.seek(SeekFrom::Start(info.data_offset))?;
        let mut buf = vec![0u8; info.data_len as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Read a BF16 tensor as raw u16 bit patterns (the layout the CUDA BF16
    /// kernels consume). Errors on any other dtype.
    pub fn read_bf16_bits(&self, name: &str) -> Result<Vec<u16>> {
        let info = self.info(name)?;
        if info.dtype != StDtype::Bf16 {
            bail!("tensor {name} is {:?}, expected BF16", info.dtype);
        }
        let bytes = self.read_bytes(name)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    /// Read a norm-weight tensor as f32. Accepts BF16 or F32 storage.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.info(name)?;
        let bytes = self.read_bytes(name)?;
        match info.dtype {
            StDtype::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            StDtype::Bf16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect()),
            other => bail!("tensor {name} dtype {other:?} not convertible to f32"),
        }
    }
}

// ---------------------------------------------------------------------------
// Weight-name map (HF Qwen3 layout)
// ---------------------------------------------------------------------------

// NOTE: the Qwen3-Embedding checkpoints ship safetensors WITHOUT the usual
// `model.` prefix (saved from the bare Qwen3Model): names are
// `embed_tokens.weight`, `layers.{i}.*`, `norm.weight`.
pub const EMBED_TOKENS: &str = "embed_tokens.weight";
pub const FINAL_NORM: &str = "norm.weight";

pub fn layer_tensor(layer: usize, leaf: &str) -> String {
    format!("layers.{layer}.{leaf}")
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

pub const QWEN3_EOS_ID: u32 = 151643; // <|endoftext|>, appended by post-processor
pub const QWEN3_PAD_ID: u32 = 151643;

pub struct Qwen3EmbedTokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    special_by_name: HashMap<String, u32>,
    pre_regex: Regex,
}

impl Qwen3EmbedTokenizer {
    /// Build from a checkpoint directory's tokenizer.json.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        Self::from_tokenizer_json(&text)
    }

    pub fn from_tokenizer_json(text: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(text).context("parse tokenizer.json")?;
        let model = root
            .get("model")
            .ok_or_else(|| anyhow!("tokenizer.json missing model"))?;
        let vocab = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow!("tokenizer.json missing model.vocab"))?;

        let (_, byte_dec) = gpt2_bytes_to_unicode();
        let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab.len());
        let mut max_id = 0u32;
        for (piece, id) in vocab {
            let id = id
                .as_u64()
                .ok_or_else(|| anyhow!("vocab id for {piece} not an integer"))?
                as u32;
            max_id = max_id.max(id);
            // Vocab pieces are byte-level Unicode-mapped strings; decode to raw bytes.
            let mut raw = Vec::with_capacity(piece.len());
            let mut ok = true;
            for ch in piece.chars() {
                match byte_dec.get(&ch) {
                    Some(&b) => raw.push(b),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                encoder.insert(raw, id);
            }
        }

        let mut special_by_name: HashMap<String, u32> = HashMap::new();
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for tok in added {
                let id = tok.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                let content = tok
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if content.is_empty() {
                    continue;
                }
                max_id = max_id.max(id);
                special_by_name.insert(content.clone(), id);
                special_tokens.push((content, id));
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); (max_id + 1) as usize];
        for (raw, id) in &encoder {
            id_to_bytes[*id as usize] = raw.clone();
        }
        for (name, id) in &special_tokens {
            id_to_bytes[*id as usize] = name.as_bytes().to_vec();
        }

        // Qwen3 pretokenizer Split pattern (the \s+(?!\S) alternative is
        // emulated by for_each_pretokenized_chunk, same as Qwen4Tokenizer).
        let pre_regex = Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+",
        )?;

        Ok(Self {
            encoder,
            id_to_bytes,
            special_by_name,
            pre_regex,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.special_by_name.get(name).copied()
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank);
            return;
        }
        let n = piece.len();
        if n == 1 {
            return;
        }
        let start: Vec<usize> = (0..n).collect();
        let mut end: Vec<usize> = (1..=n).collect();
        bpe_merge_spans(
            &start,
            &mut end,
            |(ls, _), (_, re)| {
                self.encoder
                    .get(&piece[ls..re])
                    .map(|&r| r as usize)
                    .unwrap_or(usize::MAX)
            },
            |s, e| {
                if let Some(&rank) = self.encoder.get(&piece[s..e]) {
                    out.push(rank);
                }
            },
        );
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for_each_pretokenized_chunk(&self.pre_regex, text, |piece| {
            self.byte_pair_encode(piece.as_bytes(), out);
        });
    }

    /// Encode raw text (special tokens in the input are NOT parsed; embedding
    /// inputs are plain text). Does not append EOS — see
    /// [`Self::encode_for_embedding`].
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_ordinary(text, &mut out);
        out
    }

    /// Encode exactly as the reference pipeline does: BPE tokens plus the
    /// post-processor's trailing `<|endoftext|>` (151643). The embedding is
    /// pooled at that final position.
    pub fn encode_for_embedding(&self, text: &str) -> Vec<u32> {
        let mut out = self.encode(text);
        out.push(QWEN3_EOS_ID);
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_safetensors() -> Vec<u8> {
        // One BF16 tensor "w" shape [2] values [1.0, -2.0] = bits [0x3F80, 0xC000]
        let header = r#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&0x3F80u16.to_le_bytes());
        out.extend_from_slice(&0xC000u16.to_le_bytes());
        out
    }

    #[test]
    fn safetensors_header_parse_and_read() {
        let dir = std::env::temp_dir().join(format!("q3e-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), tiny_safetensors()).unwrap();
        let set = SafetensorsSet::open(&dir).unwrap();
        let info = set.info("w").unwrap();
        assert_eq!(info.shape, vec![2]);
        assert_eq!(info.dtype, StDtype::Bf16);
        let bits = set.read_bf16_bits("w").unwrap();
        assert_eq!(bits, vec![0x3F80, 0xC000]);
        let floats = set.read_f32("w").unwrap();
        assert_eq!(floats, vec![1.0, -2.0]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Real-checkpoint check: QWEN3_EMBED_DIR=/path/to/Qwen3-Embedding-4B
    /// cargo test -p barbatos-loader real_checkpoint -- --ignored
    /// Expected ids are the HF `tokenizers` 0.22 oracle output for the same
    /// strings (tokenizer.json post-processor appends 151643).
    #[test]
    #[ignore]
    fn real_checkpoint_loads_and_tokenizes() {
        let dir = PathBuf::from(std::env::var("QWEN3_EMBED_DIR").expect("QWEN3_EMBED_DIR"));
        let cfg = Qwen3EmbedConfig::load(&dir).unwrap();
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.num_hidden_layers, 36);
        let set = SafetensorsSet::open(&dir).unwrap();
        let emb = set.info(EMBED_TOKENS).unwrap();
        assert_eq!(emb.dtype, StDtype::Bf16);
        assert_eq!(emb.shape[1], 2560);
        assert!(set.contains(&layer_tensor(35, "mlp.down_proj.weight")));
        assert!(set.contains(FINAL_NORM));
        let q0 = set
            .info(&layer_tensor(0, "self_attn.q_proj.weight"))
            .unwrap();
        assert_eq!(q0.shape, vec![4096, 2560]);
        let o0 = set
            .info(&layer_tensor(0, "self_attn.o_proj.weight"))
            .unwrap();
        assert_eq!(o0.shape, vec![2560, 4096]);

        let tk = Qwen3EmbedTokenizer::from_dir(&dir).unwrap();
        let cases: Vec<(&str, Vec<u32>)> = vec![
            ("Hello world", vec![9707, 1879, 151643]),
            (
                "The quick brown fox jumps over the lazy dog.",
                vec![
                    785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 151643,
                ],
            ),
            (
                "Rust borrow checker lifetime errors are frustrating",
                vec![49, 590, 17193, 40915, 19031, 5975, 525, 34611, 151643],
            ),
            (
                "debugging a kernel panic in the GPU scheduler",
                vec![
                    8349, 3173, 264, 10001, 21975, 304, 279, 22670, 28809, 151643,
                ],
            ),
            (
                "fn main() { let x = 42; }",
                vec![
                    8822, 1887, 368, 314, 1077, 856, 284, 220, 19, 17, 26, 335, 151643,
                ],
            ),
            (
                "12345 678.90 $1,000.50",
                vec![
                    16, 17, 18, 19, 20, 220, 21, 22, 23, 13, 24, 15, 400, 16, 11, 15, 15, 15, 13,
                    20, 15, 151643,
                ],
            ),
            (
                "Crème brûlée — café ☕ 日本語テスト",
                vec![
                    16001, 24267, 1411, 29772, 133607, 1959, 51950, 25125, 243, 75402, 21894,
                    102819, 140592, 151643,
                ],
            ),
            (
                "  multiple   spaces\tand\nnewlines\n",
                vec![220, 5248, 256, 12621, 52477, 198, 931, 7969, 198, 151643],
            ),
            (
                "supercalifragilisticexpialidocious antidisestablishmentarianism",
                vec![
                    12776, 2962, 278, 333, 4101, 321, 4532, 4580, 530, 307, 77187, 3196, 84242,
                    33400, 478, 8821, 2142, 151643,
                ],
            ),
            (
                "It's a test of contractions, we're sure they don't break.",
                vec![
                    2132, 594, 264, 1273, 315, 6027, 4020, 11, 582, 2299, 2704, 807, 1513, 944,
                    1438, 13, 151643,
                ],
            ),
            (
                "The embedding model pools the last token of the sequence.",
                vec![
                    785, 39088, 1614, 33139, 279, 1537, 3950, 315, 279, 8500, 13, 151643,
                ],
            ),
            (
                "naïve façade — coördinated piñata",
                vec![
                    3376, 37572, 586, 94872, 1021, 1959, 1062, 2956, 6498, 15479, 8938, 5653, 459,
                    151643,
                ],
            ),
        ];
        for (text, want) in cases {
            let got = tk.encode_for_embedding(text);
            assert_eq!(got, want, "tokenize {text:?}");
        }
    }

    #[test]
    fn config_validation() {
        let cfg = Qwen3EmbedConfig {
            hidden_size: 2560,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151936,
            max_position_embeddings: 40960,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: true,
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.q_dim(), 4096);
        assert_eq!(cfg.kv_dim(), 1024);
    }
}
