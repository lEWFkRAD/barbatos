//! Muse Glimmer 1.5 30B tokenizer, authoritative ATEM chat-template renderer,
//! and streaming channel-scoped reasoning/content/tool parser.
//!
//! Tokenizer: HuggingFace `tokenizer.json` (GPT-2 byte-level BPE, 200,000 base
//! vocab + 2,048 added special tokens = 202,048 total). Prompt rendering follows
//! `chat_template.jinja` (including Jinja `tojson` key sorting / HTML-safe
//! escaping, ATEM tool definitions, recipient guidance, and reasoning budgets).
//! Streaming parsing ports vLLM's `muse_glimmer_reasoning_parser.py` and
//! `muse_glimmer_tool_parser.py` channel scoping + structural-marker holdback.

use std::cell::LazyCell;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use serde_json::{Map, Value};

use crate::bpe_common::{
    bpe_merge_spans, bpe_merge_spans_until, for_each_pretokenized_chunk, gpt2_bytes_to_unicode,
    pretokenizer_regex, try_for_each_pretokenized_chunk, MAX_VOCAB_ID,
};
use crate::bpe_ids::{FoldMap, IdPairBpe};
pub use crate::encode_limit::{EncodeLimit, EncodeStop};
use crate::encode_limit::{MinTokens, LONG_PIECE_BYTES};
use crate::tokenizer::{ChatMessage, ChatTemplateOptions};
use crate::traits::TokenizerAssets;

// ---------------------------------------------------------------------------
// Verified special token names / ids (from /data/models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json)
// ---------------------------------------------------------------------------

pub const GLIMMER_BOS_NAME: &str = "<|begin_of_text|>";
pub const GLIMMER_EOS_NAME: &str = "<|end_of_text|>";
pub const GLIMMER_EOM_NAME: &str = "<|eom|>";
pub const GLIMMER_EOT_NAME: &str = "<|eot|>";
pub const GLIMMER_PAD_NAME: &str = "<|finetune_right_pad|>";
pub const GLIMMER_START_NAME: &str = "<|start|>";
pub const GLIMMER_MESSAGE_NAME: &str = "<|message|>";

pub const GLIMMER_BOS_TOKEN_ID: u32 = 200_000;
pub const GLIMMER_EOS_TOKEN_ID: u32 = 200_001;
pub const GLIMMER_EOM_TOKEN_ID: u32 = 200_007;
pub const GLIMMER_EOT_TOKEN_ID: u32 = 200_008;
pub const GLIMMER_PAD_TOKEN_ID: u32 = 200_018;
pub const GLIMMER_START_TOKEN_ID: u32 = 200_022;
pub const GLIMMER_MESSAGE_TOKEN_ID: u32 = 200_023;

/// Verified multimodal special token ids from the shipped `tokenizer.json`.
pub const GLIMMER_IMAGE_START_TOKEN_ID: u32 = 200_080;
pub const GLIMMER_IMAGE_END_TOKEN_ID: u32 = 200_081;
pub const GLIMMER_IMAGE_PLACEHOLDER_ID: u32 = 200_090;
/// `<|patch|>` (`config.json` `image_token_id`), the per-vision-row placeholder.
pub const GLIMMER_IMAGE_TOKEN_ID: u32 = 200_092;

/// Private-use sentinel marking the exact position of an extracted inline
/// image in a rendered chat prompt. The server inserts this into message
/// content when it extracts a base64 image; [`GlimmerTokenizer::encode_prompt_with_images`]
/// expands it into `[<|image_start|>, <|patch|> * N, <|image_end|>]`.
pub const GLIMMER_IMAGE_SENTINEL: &str = "\u{E000}GLIMMER_IMG\u{E001}";

pub const ATEM_FUNCTION_CALLS_OPEN: &str = "<atem:function_calls>";
pub const ATEM_FUNCTION_CALLS_CLOSE: &str = "</atem:function_calls>";
pub const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
pub const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";

pub const GLIMMER_STRUCTURAL_MARKERS: [&str; 4] =
    ["<|eom|>", "<|eot|>", "<|start|>", "<|message|>"];
const MAX_MARKER_LEN: usize = 12; // len("<|message|>")

// ---------------------------------------------------------------------------
// Reasoning effort
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
}

impl GlimmerReasoningEffort {
    /// Reasoning-strength budget from the chat template `reasoning_effort_map`.
    pub fn budget(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => bail!(
                "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."
            ),
        }
    }
}

impl Default for GlimmerReasoningEffort {
    fn default() -> Self {
        Self::XHigh
    }
}

/// Options for the authoritative Muse Glimmer chat template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlimmerTemplateOptions {
    pub reasoning_effort: GlimmerReasoningEffort,
    /// OpenAI function/namespace tool schema objects.
    pub tools: Option<Vec<Value>>,
    pub cutoff_date: String,
    pub current_date: Option<String>,
    pub add_generation_prompt: bool,
    /// When true (with `add_generation_prompt`), pre-open the `final` channel with
    /// `<|start|>assistant to=thought<|message|><|eom|><|start|>assistant to=final<|message|>`
    /// so token 0 generates directly inside `final` (no thinking tokens).
    pub no_thinking: bool,
    /// `deferred_render_mode`: `tool_name_and_description` (default) or `tool_name_only`.
    pub deferred_render_mode: String,
    /// Optional structured-output schema object (`response_format`).
    pub response_format: Option<Value>,
    /// Optional forced channel recipient (e.g., named `tool_choice` tool name).
    /// When set with `add_generation_prompt`, pre-opens `<|start|>assistant to=<name><|message|>`.
    pub forced_recipient: Option<String>,
    /// When true and `tools` are non-empty, appends an explicit tool-required directive.
    pub tool_choice_required: bool,
}

impl Default for GlimmerTemplateOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: GlimmerReasoningEffort::XHigh,
            tools: None,
            cutoff_date: "2026-02-28".to_string(),
            current_date: None,
            add_generation_prompt: false,
            no_thinking: false,
            deferred_render_mode: "tool_name_and_description".to_string(),
            response_format: None,
            forced_recipient: None,
            tool_choice_required: false,
        }
    }
}

impl GlimmerTemplateOptions {
    /// Serving default: append the `<|start|>assistant` generation prompt.
    pub fn for_serving() -> Self {
        Self {
            add_generation_prompt: true,
            ..Self::default()
        }
    }

    /// Returns the recipient pre-opened by `render_chat_prompt_ext` when
    /// `add_generation_prompt` is true, or `None` when generation begins at
    /// `<|start|>assistant` (model chooses its own recipient).
    pub fn pre_opened_recipient(&self) -> Option<String> {
        if !self.add_generation_prompt {
            return None;
        }
        if let Some(forced) = self.forced_recipient.as_deref().filter(|s| !s.is_empty()) {
            return Some(forced.to_string());
        }
        if self.no_thinking {
            let has_tools = self.tools.as_ref().is_some_and(|t| !t.is_empty());
            if !has_tools {
                return Some("user".to_string());
            }
        }
        None
    }

    pub fn from_chat_template_options(o: &ChatTemplateOptions) -> Self {
        let raw_effort = o.reasoning_effort.trim().to_ascii_lowercase();
        let no_thinking = matches!(
            raw_effort.as_str(),
            "none" | "off" | "disabled" | "false" | "0" | "no"
        );
        Self {
            reasoning_effort: GlimmerReasoningEffort::parse(&o.reasoning_effort)
                .unwrap_or_default(),
            add_generation_prompt: o.add_generation_prompt,
            no_thinking,
            ..Self::default()
        }
    }
}

/// Faithful chat message including Muse Glimmer channel fields (`recipient`, `end_turn`).
#[derive(Debug, Clone, Default)]
pub struct GlimmerChatMessage {
    pub role: String,
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<Value>>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
    pub recipient: Option<String>,
    pub end_turn: Option<bool>,
    pub render_timestamp: bool,
    pub timestamp: Option<String>,
}

impl From<&ChatMessage> for GlimmerChatMessage {
    fn from(m: &ChatMessage) -> Self {
        Self {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls: m.tool_calls.clone(),
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
            recipient: None,
            end_turn: None,
            render_timestamp: false,
            timestamp: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Escaping helpers (chat_template.jinja macros esc / esc_header / esc_attr)
// ---------------------------------------------------------------------------

pub fn glimmer_esc(value: &str) -> String {
    value
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

pub fn glimmer_esc_header(value: &str) -> String {
    glimmer_esc(value).replace('\r', " ").replace('\n', " ")
}

pub fn glimmer_esc_attr(value: &str) -> String {
    glimmer_esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn python_json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x7f => out.push(c),
            c => {
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    let v = cp - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// Python `json.dumps(obj, sort_keys=True, ensure_ascii=True)` with Jinja's
/// HTML-safe replacements (`& < > '` -> `\u0026 \u003c \u003e \u0027`).
pub fn glimmer_jinja_tojson(v: &Value) -> String {
    fn dump(v: &Value, out: &mut String) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => out.push_str(&python_json_quote(s)),
            Value::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    dump(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                for (i, key) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&python_json_quote(key));
                    out.push_str(": ");
                    dump(&map[*key], out);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    dump(v, &mut out);
    out.replace('&', "\\u0026")
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('\'', "\\u0027")
}

fn python_scalar_str(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => glimmer_jinja_tojson(other),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

pub struct GlimmerTokenizer {
    /// Base 200,000 vocab and its merge rules.
    bpe: IdPairBpe,
    /// token id -> raw bytes (for decoding)
    id_to_bytes: Vec<Vec<u8>>,
    is_special: Vec<bool>,
    /// Text of a special token -> id. The first entry counts when a text is listed twice.
    special_tokens: FoldMap<Box<[u8]>, u32>,
    /// The lengths that occur in `special_tokens`, longest first, for greedy matching.
    special_lens: Vec<usize>,
    special_by_name: HashMap<String, u32>,
    pre_regex: Regex,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eom_token_id: u32,
    pub eot_token_id: u32,
    pub pad_token_id: u32,
    pub start_token_id: u32,
    pub message_token_id: u32,
    /// Built the first time a very long piece may not fit.
    min_tokens: OnceLock<MinTokens>,
}

impl GlimmerTokenizer {
    pub fn from_assets(assets: &TokenizerAssets) -> Result<Self> {
        if assets.tokenizer_json.trim().is_empty() {
            bail!("missing tokenizer/tokenizer.json in Muse-Glimmer pack");
        }
        Self::from_tokenizer_json(&assets.tokenizer_json)
    }

    pub fn from_file(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("failed to read tokenizer file '{path}': {e}"))?;
        Self::from_tokenizer_json(&text)
    }

    pub fn from_tokenizer_json(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| anyhow!("invalid tokenizer.json: {e}"))?;
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("tokenizer.json is missing model"))?;
        if model.get("type").and_then(Value::as_str) != Some("BPE") {
            bail!(
                "tokenizer.json model.type = {:?}, expected \"BPE\"",
                model.get("type")
            );
        }
        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("tokenizer.json model.vocab is missing"))?;

        let (_, byte_decoder) = gpt2_bytes_to_unicode();

        let mut max_id = 0usize;
        let mut base_entries: Vec<(&str, u32)> = Vec::with_capacity(vocab_obj.len());
        for (piece, val) in vocab_obj {
            let id = val
                .as_u64()
                .ok_or_else(|| anyhow!("tokenizer.json vocab id for {piece:?} is not an integer"))?
                as u32;
            if id > MAX_VOCAB_ID {
                bail!("tokenizer vocab token ID {id} exceeds max allowed {MAX_VOCAB_ID}");
            }
            max_id = max_id.max(id as usize);
            base_entries.push((piece, id));
        }

        // Added tokens (2048 reserved/special slots 200000..202047).
        let mut added: Vec<(u32, String, bool)> = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(Value::as_array) {
            for a in arr {
                let id = a
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| anyhow!("tokenizer.json added_tokens entry missing id"))?
                    as u32;
                if id > MAX_VOCAB_ID {
                    bail!("tokenizer added token ID {id} exceeds max allowed {MAX_VOCAB_ID}");
                }
                let content = a
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("tokenizer.json added_tokens entry missing content"))?
                    .to_string();
                let special = a.get("special").and_then(Value::as_bool).unwrap_or(true);
                max_id = max_id.max(id as usize);
                added.push((id, content, special));
            }
        }

        let n = max_id + 1;
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); n];
        let mut is_special = vec![false; n];

        // A piece with a character outside the byte alphabet decodes as its own text and can never
        // be produced by encoding.
        let mut byte_of = [None; 512];
        for (c, b) in byte_decoder {
            byte_of[c as usize] = Some(b);
        }
        let push_raw = |raw: &mut Vec<u8>, piece: &str| {
            piece.chars().all(|c| {
                let byte = byte_of.get(c as usize).copied().flatten();
                raw.extend(byte);
                byte.is_some()
            })
        };
        let mut pieces: FoldMap<Box<[u8]>, u32> =
            FoldMap::with_capacity_and_hasher(base_entries.len(), Default::default());
        let mut id_taken = vec![false; n];
        for (piece, id) in base_entries {
            // Merge rules are stored by id, so an id must name one piece.
            if std::mem::replace(&mut id_taken[id as usize], true) {
                bail!("tokenizer.json model.vocab gives id {id} to more than one piece");
            }
            let mut raw = Vec::with_capacity(piece.len());
            if push_raw(&mut raw, piece) {
                pieces.insert(raw.as_slice().into(), id);
            } else {
                raw = piece.as_bytes().to_vec();
            }
            id_to_bytes[id as usize] = raw;
        }

        let mut special_tokens: FoldMap<Box<[u8]>, u32> = FoldMap::default();
        let mut special_by_name: HashMap<String, u32> = HashMap::with_capacity(added.len());
        for (id, content, special) in added {
            id_to_bytes[id as usize] = content.as_bytes().to_vec();
            is_special[id as usize] = special;
            if special {
                special_by_name.insert(content.clone(), id);
                special_tokens
                    .entry(content.into_bytes().into())
                    .or_insert(id);
            }
        }
        let mut special_lens: Vec<usize> = special_tokens.keys().map(|t| t.len()).collect();
        special_lens.sort_unstable_by(|a, b| b.cmp(a));
        special_lens.dedup();

        // BPE merges: array of [left, right] pairs or "left right" strings.
        let merges_val = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("tokenizer.json model.merges is missing"))?;
        let mut bpe = IdPairBpe::new(pieces, merges_val.len());
        let mut joined = Vec::new();
        for (rank, m) in merges_val.iter().enumerate() {
            let (a, b) = if let Some(pair) = m.as_array() {
                if pair.len() != 2 {
                    bail!("tokenizer.json merge {rank} is not a pair");
                }
                (
                    pair[0].as_str().unwrap_or(""),
                    pair[1].as_str().unwrap_or(""),
                )
            } else if let Some(s) = m.as_str() {
                match s.split_once(' ') {
                    Some((a, b)) => (a, b),
                    None => bail!("malformed tokenizer.json merge string: {s}"),
                }
            } else {
                bail!("malformed tokenizer.json merge at rank {rank}");
            };
            joined.clear();
            if push_raw(&mut joined, a) {
                let split = joined.len();
                if push_raw(&mut joined, b) {
                    bpe.add_merge(rank as u32, &joined, split);
                }
            }
        }

        // Pre-tokenizer regex from tokenizer.json (Rust `regex` has no lookahead;
        // `\s+(?!\S)` is emulated by `for_each_pretokenized_chunk`).
        let pre_regex = pretokenizer_regex(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+",
        )?;

        let resolve = |name: &str, fallback: u32| -> u32 {
            special_by_name.get(name).copied().unwrap_or(fallback)
        };
        let bos_token_id = resolve(GLIMMER_BOS_NAME, GLIMMER_BOS_TOKEN_ID);
        let eos_token_id = resolve(GLIMMER_EOS_NAME, GLIMMER_EOS_TOKEN_ID);
        let eom_token_id = resolve(GLIMMER_EOM_NAME, GLIMMER_EOM_TOKEN_ID);
        let eot_token_id = resolve(GLIMMER_EOT_NAME, GLIMMER_EOT_TOKEN_ID);
        let pad_token_id = resolve(GLIMMER_PAD_NAME, GLIMMER_PAD_TOKEN_ID);
        let start_token_id = resolve(GLIMMER_START_NAME, GLIMMER_START_TOKEN_ID);
        let message_token_id = resolve(GLIMMER_MESSAGE_NAME, GLIMMER_MESSAGE_TOKEN_ID);

        Ok(Self {
            bpe,
            id_to_bytes,
            is_special,
            special_tokens,
            special_lens,
            special_by_name,
            pre_regex,
            bos_token_id,
            eos_token_id,
            eom_token_id,
            eot_token_id,
            pad_token_id,
            start_token_id,
            message_token_id,
            min_tokens: OnceLock::new(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.special_by_name.get(name).copied()
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Adds nothing once `cancelled` is set; the caller checks that before it uses `out`.
    fn encode_bpe_chunk(&self, piece: &str, out: &mut Vec<u32>, cancelled: &AtomicBool) {
        if piece.is_empty() {
            return;
        }
        // Map raw UTF-8 bytes to GPT-2 printable Unicode chars.
        let mut mapped = String::with_capacity(piece.len());
        for &b in piece.as_bytes() {
            mapped.push(self.byte_encoder[b as usize]);
        }
        let n_chars = mapped.chars().count();
        if n_chars == 0 {
            return;
        }
        if let Some(&id) = self.vocab.get(&mapped) {
            out.push(id);
            return;
        }
        let mut starts: Vec<usize> = Vec::with_capacity(n_chars);
        let mut ends: Vec<usize> = Vec::with_capacity(n_chars);
        for (idx, ch) in mapped.char_indices() {
            starts.push(idx);
            ends.push(idx + ch.len_utf8());
        }
        bpe_merge_spans_until(
            &starts,
            &mut ends,
            |(ls, le), (rs, re)| {
                let mut key = String::with_capacity((le - ls) + (re - rs) + 1);
                key.push_str(&mapped[ls..le]);
                key.push('\0');
                key.push_str(&mapped[rs..re]);
                match self.merges.get(&key) {
                    Some(&rank) => {
                        let mut merged = String::with_capacity(re - ls);
                        merged.push_str(&mapped[ls..le]);
                        merged.push_str(&mapped[rs..re]);
                        if self.vocab.contains_key(&merged) {
                            rank
                        } else {
                            usize::MAX
                        }
                    }
                    None => usize::MAX,
                }
            },
            |s, e| {
                let sub = &mapped[s..e];
                if let Some(&id) = self.vocab.get(sub) {
                    out.push(id);
                } else {
                    // Fallback: emit single mapped chars (all single bytes exist).
                    for ch in sub.chars() {
                        let mut one = String::new();
                        one.push(ch);
                        if let Some(&id) = self.vocab.get(&one) {
                            out.push(id);
                        }
                    }
                }
            },
            || cancelled.load(Ordering::Relaxed),
        );
    }

    fn encode_ordinary(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        limit: &EncodeLimit,
    ) -> Result<(), EncodeStop> {
        let flow = try_for_each_pretokenized_chunk(&self.pre_regex, text, |piece| {
            if let Err(stop) = self.check_piece(piece, out.len(), limit) {
                return ControlFlow::Break(stop);
            }
            self.encode_bpe_chunk(piece, out, limit.cancelled);
            ControlFlow::Continue(())
        });
        match flow {
            ControlFlow::Break(stop) => Err(stop),
            ControlFlow::Continue(()) => Ok(()),
        }
    }

    /// Stop before `piece` when the answer is already known. Text without spaces is one piece
    /// however long it is, so a long piece that could cross the limit is first checked against
    /// the fewest tokens it can possibly become.
    fn check_piece(&self, piece: &str, have: usize, limit: &EncodeLimit) -> Result<(), EncodeStop> {
        limit.check(have)?;
        if piece.len() < LONG_PIECE_BYTES || have.saturating_add(piece.len()) < limit.max_tokens {
            return Ok(());
        }
        let room = limit.max_tokens - have;
        let fewest = self
            .min_tokens
            .get_or_init(|| MinTokens::new(self.vocab.keys(), &self.byte_encoder))
            .at_least(piece.as_bytes(), room, limit.cancelled);
        limit.check(have + fewest)
    }

    /// Encode text. When `allow_special` is true, special tokens are emitted by id.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        // Without a limit nothing can stop the encoder early.
        let _ = self.encode_into(text, allow_special, &mut out, &EncodeLimit::NONE);
        out
    }

    fn encode_into(
        &self,
        text: &str,
        allow_special: bool,
        out: &mut Vec<u32>,
        limit: &EncodeLimit,
    ) -> Result<(), EncodeStop> {
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary(text, out, limit)?;
            return limit.check(out.len());
        }
        let mut pos = 0usize;
        let mut ordinary_start = 0usize;
        while let Some(found) = text[pos..].find("<|") {
            pos += found;
            let rest = &text.as_bytes()[pos..];
            let matched = self.special_lens.iter().find_map(|&len| {
                let id = self.special_tokens.get(rest.get(..len)?)?;
                Some((len, *id))
            });
            if let Some((len, tid)) = matched {
                if ordinary_start < pos {
                    self.encode_ordinary(&text[ordinary_start..pos], out, limit)?;
                }
                out.push(tid);
                limit.check(out.len())?;
                pos += len;
                ordinary_start = pos;
            } else {
                pos += 1;
            }
        }
        if ordinary_start < text.len() {
            self.encode_ordinary(&text[ordinary_start..], out, limit)?;
        }
        limit.check(out.len())
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if skip_special && self.is_special.get(id as usize).copied().unwrap_or(false) {
                continue;
            }
            raw.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        self.encode(prompt, true)
    }

    /// [`Self::encode_prompt`] that gives up as soon as the prompt is certain to reach
    /// `limit.max_tokens`, or when `limit.cancelled` is set. A prompt below the limit always
    /// gets exactly the ids of [`Self::encode_prompt`].
    pub fn encode_prompt_limited(
        &self,
        prompt: &str,
        limit: &EncodeLimit,
    ) -> Result<Vec<u32>, EncodeStop> {
        let mut out = Vec::new();
        self.encode_into(prompt, true, &mut out, limit)?;
        Ok(out)
    }

    /// Encode a rendered prompt containing [`GLIMMER_IMAGE_SENTINEL`] markers,
    /// expanding the `i`-th marker into
    /// `[<|image_start|>, <|patch|> * image_token_counts[i], <|image_end|>]`.
    ///
    /// Hard errors (never silent partial behavior): the number of sentinels in
    /// `rendered` must equal `image_token_counts.len()`. With no sentinels and
    /// no counts this is exactly `self.encode_prompt(rendered)`.
    pub fn encode_prompt_with_images(
        &self,
        rendered: &str,
        image_token_counts: &[usize],
    ) -> Result<Vec<u32>> {
        self.encode_prompt_with_images_limited(rendered, image_token_counts, &EncodeLimit::NONE)
    }

    /// [`Self::encode_prompt_with_images`] with the early stop of
    /// [`Self::encode_prompt_limited`]; the error is then an [`EncodeStop`].
    pub fn encode_prompt_with_images_limited(
        &self,
        rendered: &str,
        image_token_counts: &[usize],
        limit: &EncodeLimit,
    ) -> Result<Vec<u32>> {
        if !rendered.contains(GLIMMER_IMAGE_SENTINEL) {
            if image_token_counts.is_empty() {
                return Ok(self.encode_prompt_limited(rendered, limit)?);
            }
            bail!(
                "encode_prompt_with_images: {} image token counts supplied but no image sentinel in prompt",
                image_token_counts.len()
            );
        }
        let spans: Vec<&str> = rendered.split(GLIMMER_IMAGE_SENTINEL).collect();
        let n_sentinels = spans.len() - 1;
        if n_sentinels != image_token_counts.len() {
            bail!(
                "encode_prompt_with_images: prompt contains {n_sentinels} image sentinels but {} image token counts were supplied",
                image_token_counts.len()
            );
        }
        let mut out = Vec::new();
        for (i, span) in spans.iter().enumerate() {
            if !span.is_empty() {
                self.encode_into(span, true, &mut out, limit)?;
            }
            if i < n_sentinels {
                out.push(GLIMMER_IMAGE_START_TOKEN_ID);
                out.extend(std::iter::repeat(GLIMMER_IMAGE_TOKEN_ID).take(image_token_counts[i]));
                out.push(GLIMMER_IMAGE_END_TOKEN_ID);
                limit.check(out.len())?;
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Chat template rendering
    // -----------------------------------------------------------------------

    fn render_content(content: Option<&str>) -> String {
        glimmer_esc(content.unwrap_or(""))
    }

    fn fn_line(
        &self,
        name: &str,
        fn_obj: &Value,
        deferred: bool,
        deferred_render_mode: &str,
    ) -> String {
        let desc_raw = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("");
        let params_val = fn_obj.get("parameters").filter(|v| !v.is_null());
        if deferred {
            let mut desc = if deferred_render_mode == "tool_name_only" {
                String::new()
            } else {
                format!("{desc_raw} ")
            };
            desc.push_str("[deferred: use tool_search to load full schema]");
            let name_json = glimmer_esc(&glimmer_jinja_tojson(&Value::String(name.to_string())));
            let desc_json =
                glimmer_esc(&glimmer_jinja_tojson(&Value::String(desc)));
            format!(
                "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"defer_loading\": true}}"
            )
        } else {
            let p: Value = params_val.cloned().unwrap_or_else(|| Value::Object(Map::new()));
            let p_str = if let Some(map) = p.as_object() {
                if map.is_empty() {
                    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                        .to_string()
                } else if !map.contains_key("additionalProperties") {
                    let mut inner = glimmer_jinja_tojson(&p);
                    if inner.ends_with('}') {
                        inner.pop();
                    }
                    format!("{inner}, \"additionalProperties\": false}}")
                } else {
                    glimmer_jinja_tojson(&p)
                }
            } else {
                glimmer_jinja_tojson(&p)
            };
            let name_json = glimmer_esc(&glimmer_jinja_tojson(&Value::String(name.to_string())));
            let desc_json = glimmer_esc(&glimmer_jinja_tojson(&Value::String(
                desc_raw.to_string(),
            )));
            let params_json = glimmer_esc(&p_str);
            format!(
                "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"parameters\": {params_json}}}"
            )
        }
    }

    fn render_tool_defs(&self, tools: &[Value], deferred_render_mode: &str) -> String {
        let mut s = String::new();
        s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
        s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
        s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
        s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
        s.push_str("Here are the functions available in JSONSchema format:\n");

        let mut meta = String::new();
        let mut fns = String::new();
        let mut loose = false;
        for tool in tools {
            let is_namespace = tool.get("type").and_then(Value::as_str) == Some("namespace");
            if is_namespace {
                let ns_deferred = tool
                    .get("defer_loading")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let mut ns_desc = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let members: &[Value] = tool
                    .get("tools")
                    .and_then(Value::as_array)
                    .map(|a| a.as_slice())
                    .unwrap_or(&[]);
                let mut flags_t = false;
                let mut flags_f = false;
                for m in members {
                    let mfn = m.get("function").unwrap_or(m);
                    let is_false = mfn
                        .get("defer_loading")
                        .map(|v| v == &Value::Bool(false))
                        .unwrap_or(false);
                    if !is_false {
                        flags_t = true;
                    }
                    if is_false {
                        flags_f = true;
                    }
                }
                if ns_deferred {
                    ns_desc = if deferred_render_mode == "tool_name_only" {
                        "[deferred: use tool_search to load descriptions and schemas]".to_string()
                    } else {
                        let prefix = if ns_desc.is_empty() {
                            String::new()
                        } else {
                            format!("{ns_desc} ")
                        };
                        format!("{prefix}[deferred: use tool_search to discover functions]")
                    };
                }
                let tool_name = tool.get("name").and_then(Value::as_str).unwrap_or("");
                meta.push_str("\n{\"name\": ");
                meta.push_str(&glimmer_esc(&glimmer_jinja_tojson(&Value::String(
                    tool_name.to_string(),
                ))));
                meta.push_str(", \"description\": ");
                meta.push_str(&glimmer_esc(&glimmer_jinja_tojson(&Value::String(
                    ns_desc,
                ))));
                if ns_deferred {
                    meta.push_str(", \"has_deferred_functions\": true}");
                } else {
                    meta.push('}');
                }
                for m in members {
                    let mfn = m.get("function").unwrap_or(m);
                    let d_is_false = mfn
                        .get("defer_loading")
                        .map(|v| v == &Value::Bool(false))
                        .unwrap_or(false);
                    let eager = flags_t && flags_f && d_is_false;
                    if !ns_deferred || eager || deferred_render_mode == "tool_name_only" {
                        let mname = mfn.get("name").and_then(Value::as_str).unwrap_or("");
                        let deferred_arg = if ns_deferred {
                            !eager
                        } else {
                            mfn.get("defer_loading").and_then(Value::as_bool).unwrap_or(false)
                        };
                        let full_name = format!("{tool_name}.{mname}");
                        fns.push_str(&self.fn_line(&full_name, mfn, deferred_arg, deferred_render_mode));
                    }
                }
            } else {
                let fn_obj = tool.get("function").unwrap_or(tool);
                if !loose {
                    meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                    loose = true;
                }
                let fname = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
                let deferred = fn_obj
                    .get("defer_loading")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                fns.push_str(&self.fn_line(fname, fn_obj, deferred, deferred_render_mode));
            }
        }
        s.push_str("// Tool metadata");
        s.push_str(&meta);
        s.push_str("\n// Function schemas");
        s.push_str(&fns);
        s.push_str("\n\n");
        s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
        s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
        s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
        s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
        s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
        s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
        s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
        s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
        s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
        s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
        s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
        s.push_str("Tool Use Constraints:\n");
        s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
        s
    }

    fn render_valid_recipients(&self, tools: Option<&[Value]>) -> String {
        let tools_active = tools.map(|t| !t.is_empty()).unwrap_or(false);
        let mut s = String::new();
        s.push_str("Use the appropriate recipient for each message:\n\n");
        let mut recipients: Vec<String> = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
        s.push_str("- \"self\": private reasoning and tool planning.\n");
        s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
        if tools_active {
            let tools = tools.unwrap();
            let mut names: Vec<String> = Vec::new();
            let mut first: Option<String> = None;
            for tool in tools {
                if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                    let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
                    names.push(format!("{name}.*"));
                } else if first.is_none() {
                    let fn_obj = tool.get("function").unwrap_or(tool);
                    let name = fn_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    first = Some(name.clone());
                    names.push(format!("[func_name] (e.g., {name})"));
                }
            }
            // unique (case-sensitive, stable), then sort by code point
            let mut seen: HashSet<String> = HashSet::new();
            let mut unique_names: Vec<String> = Vec::new();
            for n in names {
                if seen.insert(n.clone()) {
                    unique_names.push(n);
                }
            }
            unique_names.sort();
            for name in unique_names {
                recipients.push(format!("\"{}\"", glimmer_esc_header(&name)));
            }
            s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
        recipients.push("\"user\"".to_string());
        s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
        s.push_str("\n# Valid recipients: ");
        s.push_str(&recipients.join(", "));
        s.push('.');
        s
    }

    fn render_atem(&self, fn_name: &str, args: &Map<String, Value>) -> String {
        let mut out = String::new();
        out.push_str(ATEM_FUNCTION_CALLS_OPEN);
        out.push_str("\n<atem:invoke name=\"");
        out.push_str(&glimmer_esc_attr(fn_name));
        out.push_str("\">\n");
        for (k, v) in args {
            out.push_str("<atem:parameter name=\"");
            out.push_str(&glimmer_esc_attr(k));
            out.push_str("\">");
            match v {
                Value::Bool(true) => out.push_str("true"),
                Value::Bool(false) => out.push_str("false"),
                Value::Null => out.push_str("null"),
                Value::Object(_) | Value::Array(_) => {
                    out.push_str(&glimmer_esc(&glimmer_jinja_tojson(v)));
                }
                other => out.push_str(&glimmer_esc(&python_scalar_str(other))),
            }
            out.push_str("</atem:parameter>\n");
        }
        out.push_str("</atem:invoke>\n</atem:function_calls>");
        out
    }

    /// Render messages with the authoritative template (returns Err on template
    /// `raise_exception` conditions such as tool arguments not being a mapping).
    pub fn render_chat_prompt(
        &self,
        messages: &[ChatMessage],
        opts: &GlimmerTemplateOptions,
    ) -> Result<String> {
        let converted: Vec<GlimmerChatMessage> =
            messages.iter().map(GlimmerChatMessage::from).collect();
        self.render_chat_prompt_ext(&converted, opts)
    }

    pub fn render_chat_prompt_ext(
        &self,
        messages: &[GlimmerChatMessage],
        opts: &GlimmerTemplateOptions,
    ) -> Result<String> {
        let mut s = String::new();
        // `{{- bos_token -}}`
        s.push_str(GLIMMER_BOS_NAME);

        let (instructions, rest): (Option<String>, &[GlimmerChatMessage]) =
            if let Some(first) = messages.first() {
                if matches!(first.role.as_str(), "system" | "developer") {
                    let rendered = Self::render_content(first.content.as_deref())
                        .replace("Reasoning effort", "Reasoning strength")
                        .replace("Reasoning Effort", "Reasoning Strength")
                        .replace("reasoning effort", "reasoning strength")
                        .replace("REASONING EFFORT", "REASONING STRENGTH");
                    (Some(rendered), &messages[1..])
                } else {
                    (None, messages)
                }
            } else {
                (None, messages)
            };

        let mut sys_parts: Vec<String> = vec![
            "You are an open source large language model trained by Meta Superintelligence Labs"
                .to_string(),
            format!("Knowledge cutoff: {}.", opts.cutoff_date),
        ];
        if let Some(cur) = opts.current_date.as_deref() {
            if !cur.is_empty() {
                sys_parts.push(format!("Current date: {cur}."));
            }
        }
        if let Some(ref instr) = instructions {
            if !instr.is_empty() {
                sys_parts.push(instr.clone());
            }
        }
        if let Some(ref tools) = opts.tools {
            if !tools.is_empty() {
                sys_parts.push(
                    self.render_tool_defs(tools, &opts.deferred_render_mode)
                        .trim()
                        .to_string(),
                );
            }
        }
        if let Some(ref rf) = opts.response_format {
            if rf.get("type").and_then(Value::as_str) == Some("json_schema") {
                if let Some(schema) = rf.get("json_schema").and_then(|j| j.get("schema")) {
                    if schema.is_object() {
                        sys_parts.push(format!(
                            "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                            glimmer_esc(&glimmer_jinja_tojson(schema))
                        ));
                    }
                }
            }
        }
        let instr_lower = instructions
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        if !instr_lower.contains("reasoning strength:") {
            sys_parts.push(format!(
                "Reasoning strength: {}.",
                opts.reasoning_effort.budget()
            ));
        }
        let tools_slice: Option<&[Value]> = opts.tools.as_deref();
        sys_parts.push(
            self.render_valid_recipients(tools_slice)
                .trim()
                .to_string(),
        );
        if opts.tool_choice_required && tools_slice.is_some_and(|t| !t.is_empty()) {
            sys_parts.push(
                "Tool use is REQUIRED for this turn: you MUST invoke at least one provided tool via its tool recipient; do not end the turn with \"user\" without calling a tool."
                    .to_string(),
            );
        }

        s.push_str("<|start|>system<|message|>");
        s.push_str(&sys_parts.join("\n\n"));
        s.push_str("<|eot|>");

        let call_names = LazyCell::new(|| tool_call_names(messages));
        for (idx, message) in rest.iter().enumerate() {
            let role = message.role.as_str();
            let end_token = if idx + 1 < rest.len() && rest[idx + 1].role == role {
                "<|eom|>"
            } else {
                "<|eot|>"
            };
            match role {
                "system" | "developer" => {
                    s.push_str("<|start|>");
                    s.push_str(role);
                    s.push_str("<|message|>");
                    s.push_str(&Self::render_content(message.content.as_deref()));
                    s.push_str("<|eot|>");
                }
                "user" => {
                    s.push_str("<|start|>user<|message|>");
                    if message.render_timestamp {
                        if let Some(ref ts) = message.timestamp {
                            s.push('[');
                            s.push_str(&glimmer_esc_header(ts));
                            s.push_str("] ");
                        }
                    }
                    s.push_str(&Self::render_content(message.content.as_deref()));
                    s.push_str("<|eot|>");
                }
                "tool" => {
                    let tname =
                        resolve_tool_message_name(message, |id| call_names.get(id).copied())?;
                    s.push_str("<|start|>tool ");
                    s.push_str(&glimmer_esc_header(&tname));
                    s.push_str("<|message|><tool_output name=\"");
                    s.push_str(&glimmer_esc_attr(&tname));
                    s.push_str("\">\n");
                    s.push_str(&Self::render_content(message.content.as_deref()));
                    s.push_str("\n</tool_output><|eot|>");
                }
                "assistant" => {
                    let reasoning = message
                        .reasoning_content
                        .as_deref()
                        .filter(|r| !r.is_empty());
                    if let Some(reasoning) = reasoning {
                        s.push_str("<|start|>assistant to=self<|message|>");
                        s.push_str(&glimmer_esc(reasoning));
                        s.push_str("<|eom|>");
                    }
                    let body = Self::render_content(message.content.as_deref());
                    if let Some(tcs) = message.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                        if !body.is_empty() {
                            s.push_str("<|start|>assistant to=commentary<|message|>");
                            s.push_str(&body);
                            s.push_str("<|eom|>");
                        }
                        for (j, tc) in tcs.iter().enumerate() {
                            let fn_obj = tc.get("function").unwrap_or(tc);
                            let fname = fn_obj
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let args_val = fn_obj
                                .get("arguments")
                                .or_else(|| tc.get("arguments"))
                                .cloned()
                                .unwrap_or(Value::Object(Map::new()));
                            let args_obj: Map<String, Value> = match args_val {
                                Value::Object(m) => m,
                                Value::String(raw) => {
                                    let parsed: Value = serde_json::from_str(raw.trim())
                                        .map_err(|e| {
                                            anyhow!(
                                                "tool_call.function.arguments string is not valid JSON: {e}"
                                            )
                                        })?;
                                    parsed.as_object().cloned().ok_or_else(|| {
                                        anyhow!(
                                            "This chat template requires tool_call.function.arguments to be a dict (mapping)."
                                        )
                                    })?
                                }
                                _ => bail!(
                                    "This chat template requires tool_call.function.arguments to be a dict (mapping)."
                                ),
                            };
                            s.push_str("<|start|>assistant to=");
                            s.push_str(&glimmer_esc_header(fname));
                            s.push_str("<|message|>");
                            s.push_str(&self.render_atem(fname, &args_obj));
                            s.push_str(if j + 1 == tcs.len() { end_token } else { "<|eom|>" });
                        }
                    } else if !body.is_empty() || reasoning.is_none() {
                        let recipient = message.recipient.as_deref().unwrap_or("user");
                        let end_turn = if recipient == "user" {
                            true
                        } else if recipient == "self" || recipient == "commentary" {
                            false
                        } else if let Some(et) = message.end_turn {
                            et
                        } else {
                            false
                        };
                        s.push_str("<|start|>assistant to=");
                        s.push_str(&glimmer_esc_header(recipient));
                        s.push_str("<|message|>");
                        s.push_str(&body);
                        s.push_str(if end_turn { "<|eot|>" } else { "<|eom|>" });
                    }
                }
                _ => {}
            }
        }

        if opts.add_generation_prompt {
            let has_tools = opts.tools.as_ref().is_some_and(|t| !t.is_empty());
            if let Some(forced) = opts.forced_recipient.as_deref().filter(|s| !s.is_empty()) {
                if opts.no_thinking {
                    s.push_str("<|start|>assistant to=self<|message|><|eom|>");
                }
                s.push_str("<|start|>assistant to=");
                s.push_str(&glimmer_esc_header(forced));
                s.push_str("<|message|>");
            } else if opts.no_thinking {
                if has_tools {
                    // Close `to=self` empty so zero thinking tokens are generated, while leaving
                    // the next recipient open so the model can still pick `to=<tool>`,
                    // `to=commentary`, or `to=user` instead of being trapped in `to=user`.
                    s.push_str(
                        "<|start|>assistant to=self<|message|><|eom|><|start|>assistant",
                    );
                } else {
                    // Direct no-thinking prefix using Glimmer's exact recipients (`self` = private
                    // thought, `user` = final response) so token 0 generates directly in `user`.
                    s.push_str(
                        "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>",
                    );
                }
            } else {
                s.push_str("<|start|>assistant");
            }
        }
        Ok(s)
    }

    /// Render and tokenize a chat prompt (structural tokens by id).
    pub fn render_chat_tokens(
        &self,
        messages: &[ChatMessage],
        opts: &GlimmerTemplateOptions,
    ) -> Result<Vec<u32>> {
        let prompt = self.render_chat_prompt(messages, opts)?;
        Ok(self.encode_prompt(&prompt))
    }
}

/// Tool call id -> name, for tool results that come without a name. When an id repeats, the first
/// call that has a name counts.
fn tool_call_names(messages: &[GlimmerChatMessage]) -> HashMap<&str, &str> {
    let mut names = HashMap::new();
    for tc in messages
        .iter()
        .filter_map(|m| m.tool_calls.as_ref())
        .flatten()
    {
        let fn_obj = tc.get("function").unwrap_or(tc);
        if let (Some(id), Some(name)) = (
            tc.get("id").and_then(Value::as_str),
            fn_obj.get("name").and_then(Value::as_str),
        ) {
            names.entry(id).or_insert(name);
        }
    }
    names
}

fn resolve_tool_message_name<'a>(
    message: &GlimmerChatMessage,
    called: impl FnOnce(&str) -> Option<&'a str>,
) -> Result<String> {
    if let Some(name) = message.name.as_ref().filter(|n| !n.is_empty()) {
        return Ok(name.clone());
    }
    if let Some(name) = message.tool_call_id.as_deref().and_then(called) {
        return Ok(name.to_string());
    }
    bail!("tool message has no name and no matching tool_call_id")
}

// ---------------------------------------------------------------------------
// Streaming channel-scoped parser (reasoning + content + commentary + ATEM tools)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlimmerParseEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    CommentaryDelta(String),
    ToolCall {
        name: String,
        arguments_json: String,
        raw: String,
    },
}

#[derive(Debug, Clone)]
struct Segment<'a> {
    rcpt: Option<String>,
    body: &'a str,
    /// Where `body` starts in the segmented text.
    body_start: usize,
    closed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedToolCall {
    name: String,
    arguments_json: String,
    raw: String,
}

fn decode_param_value(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) => v,
        Err(_) => Value::String(raw.to_string()),
    }
}

fn trailing_partial_marker_len(text: &str) -> usize {
    let max_overlap = std::cmp::min(text.len(), MAX_MARKER_LEN - 1);
    for overlap in (1..=max_overlap).rev() {
        if !text.is_char_boundary(text.len() - overlap) {
            continue;
        }
        let suffix = &text[text.len() - overlap..];
        if GLIMMER_STRUCTURAL_MARKERS
            .iter()
            .any(|m| m.starts_with(suffix))
        {
            return overlap;
        }
    }
    0
}

/// Hold back any tail of a still-growing body that could still be framing
/// (partial structural marker or a partial ` to=recipient` header). Mirrors
/// `_trim_open_body` in muse_glimmer_reasoning_parser.py.
fn trim_open_body(body: &str, tail_header_re: &Regex) -> String {
    let mut cur = body;
    loop {
        let mut trimmed = cur;
        let partial = trailing_partial_marker_len(trimmed);
        if partial > 0 {
            trimmed = &trimmed[..trimmed.len() - partial];
        }
        if let Some(m) = tail_header_re.find(trimmed) {
            if m.end() == trimmed.len() {
                trimmed = &trimmed[..m.start()];
            }
        }
        // Trailing horizontal whitespace can be the gap before a `to=REF`
        // channel header that has not arrived yet; hold it back so an emitted
        // delta never has to shrink once the header becomes recognisable.
        while trimmed.ends_with(' ') || trimmed.ends_with('\t') {
            trimmed = &trimmed[..trimmed.len() - 1];
        }
        if trimmed.len() == cur.len() {
            return cur.to_string();
        }
        cur = trimmed;
    }
}

/// True when one of `markers` was completed by the text from byte `before` on. Every marker ends
/// in `>`, so looking back from each new `>` finds it, also when it arrived in several pieces.
fn marker_arrived(text: &str, before: usize, markers: &[&str]) -> bool {
    let bytes = text.as_bytes();
    (before..bytes.len())
        .any(|at| bytes[at] == b'>' && markers.iter().any(|m| bytes[..=at].ends_with(m.as_bytes())))
}

/// `trim_open_body(body).len()`, or `sent` when that is not more than `sent`. Reads only the
/// text that was not sent yet.
///
/// `body[..sent]` is an earlier result of the same trimming, so it does not end in ` to=...`.
/// A ` to=...` tail of the longer body can therefore start no earlier than at the last sent
/// character.
fn sendable_len(body: &str, sent: usize) -> usize {
    let last_sent = body[..sent].chars().next_back().map_or(0, char::len_utf8);
    let mut len = body.len();
    loop {
        let mut cut = len - trailing_partial_marker_len(&body[..len]);
        if cut <= sent {
            return sent;
        }
        let from = sent - last_sent;
        let space = body[from..cut]
            .char_indices()
            .rfind(|(_, c)| c.is_whitespace());
        if let Some((at, c)) = space {
            let word = &body[from + at + c.len_utf8()..cut];
            if word == "t" || word == "to" || (word.starts_with("to=") && !word.contains('<')) {
                cut = from + at;
            }
        }
        cut = body[..cut].trim_end_matches([' ', '\t']).len();
        if cut <= sent {
            return sent;
        }
        if cut == len {
            return len;
        }
        len = cut;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Reasoning,
    Content,
    Commentary,
    Tool,
}

/// What new text without a marker can still change. Decided by the last read of the whole turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tail {
    /// Not known: read the whole turn again.
    Unknown,
    /// Nothing: the text belongs to no channel until the next marker.
    Settled,
    /// It adds to the end of this channel's body and changes nothing else.
    Open {
        channel: Channel,
        /// Where the body starts in the turn.
        body_start: usize,
        /// Bytes of the body already sent as deltas. Not used for a tool channel.
        sent: usize,
    },
}

/// Result of reading the whole turn.
struct Classified {
    reasoning: String,
    content: String,
    commentary: String,
    calls: Vec<ParsedToolCall>,
    tail: Tail,
}

pub struct GlimmerStreamParser {
    text: String,
    emitted_reasoning: String,
    emitted_content: String,
    emitted_commentary: String,
    emitted_tool_calls: usize,
    /// When `Some(rcpt)`, the prompt already pre-opened `to=<rcpt><|message|>`,
    /// so raw tokens at the head of the stream belong to `<rcpt>` (`final`/`user`
    /// or a forced tool name).
    initial_recipient: Option<String>,
    tail: Tail,
    /// Bytes of answer text looked at so far; the work must not grow with the square of the turn.
    #[cfg(test)]
    bytes_read: usize,
    header_re: Regex,
    end_re: Regex,
    tail_header_re: Regex,
    invoke_re: Regex,
    name_re: Regex,
    param_re: Regex,
}

impl Default for GlimmerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GlimmerStreamParser {
    pub fn new() -> Self {
        Self::new_with_recipient(None)
    }

    /// Parser for prompts that already pre-opened `to=final<|message|>` (direct
    /// no-thinking generation): plain text streams straight to `content`.
    pub fn new_in_final() -> Self {
        Self::new_with_recipient(Some("final".to_string()))
    }

    /// Parser for prompts that optionally pre-opened `to=<recipient><|message|>`.
    pub fn new_with_recipient(initial_recipient: Option<String>) -> Self {
        Self {
            text: String::new(),
            emitted_reasoning: String::new(),
            emitted_content: String::new(),
            emitted_commentary: String::new(),
            emitted_tool_calls: 0,
            initial_recipient,
            tail: Tail::Unknown,
            #[cfg(test)]
            bytes_read: 0,
            header_re: Regex::new(
                r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>",
            )
            .expect("valid header regex"),
            end_re: Regex::new(r"<\|eom\|>|<\|eot\|>").expect("valid end regex"),
            tail_header_re: Regex::new(r"\s(?:t|to|to=[^\s<]*)$")
                .expect("valid tail header regex"),
            invoke_re: Regex::new(r"(?s)<atem:invoke\b.*?</atem:invoke>")
                .expect("valid invoke regex"),
            name_re: Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)""#)
                .expect("valid name regex"),
            param_re: Regex::new(
                r#"(?s)<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>"#,
            )
            .expect("valid param regex"),
        }
    }

    pub fn current_text(&self) -> &str {
        &self.text
    }

    fn segment<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let n = text.len();
        while pos < n {
            let Some(header) = self.header_re.find_at(text, pos) else {
                break;
            };
            let body_start = header.end();
            let endm = self.end_re.find_at(text, body_start);
            let nxt = self.header_re.find_at(text, body_start);
            let mut closed;
            let body_end;
            let next_pos;
            match (endm, nxt) {
                (Some(e), Some(nx)) if nx.start() < e.start() => {
                    body_end = nx.start();
                    closed = true; // terminated by next header
                    next_pos = nx.start();
                }
                (Some(e), _) => {
                    body_end = e.start();
                    closed = true;
                    next_pos = e.end();
                }
                (None, Some(nx)) => {
                    body_end = nx.start();
                    closed = true; // terminated by next header
                    next_pos = nx.start();
                }
                (None, None) => {
                    body_end = n;
                    closed = false;
                    next_pos = n;
                }
            }
            let mut body = &text[body_start..body_end];
            if let Some(idx) = body.find("<|start|>") {
                body = &body[..idx];
                closed = false;
            }
            out.push(Segment {
                rcpt: self
                    .header_re
                    .captures(&text[header.start()..header.end()])
                    .and_then(|c| c.name("rcpt").map(|m| m.as_str().to_string())),
                body,
                body_start,
                closed,
            });
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }
        out
    }

    fn parse_invokes_with_truncation(
        &self,
        body: &str,
        tool_rcpt: &str,
        allow_truncated: bool,
    ) -> Vec<ParsedToolCall> {
        let mut calls = Vec::new();
        let mut last_end = 0usize;
        for m in self.invoke_re.find_iter(body) {
            last_end = m.end();
            let invoke = m.as_str();
            let Some(name_cap) = self.name_re.captures(invoke) else {
                continue;
            };
            let name = name_cap.get(1).map(|x| x.as_str()).unwrap_or("").to_string();
            if name.is_empty() {
                continue;
            }
            let mut entries: Vec<(String, Value)> = Vec::new();
            for pm in self.param_re.captures_iter(invoke) {
                let key = pm.name("key").map(|x| x.as_str()).unwrap_or("");
                let value = pm.name("value").map(|x| x.as_str()).unwrap_or("");
                entries.push((key.to_string(), decode_param_value(value)));
            }
            // Preserve parameter order (Python dict insertion order).
            let mut args_json = String::from("{");
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    args_json.push(',');
                }
                args_json.push_str(
                    &serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()),
                );
                args_json.push(':');
                args_json.push_str(
                    &serde_json::to_string(v).unwrap_or_else(|_| "null".to_string()),
                );
            }
            args_json.push('}');
            calls.push(ParsedToolCall {
                name,
                arguments_json: args_json,
                raw: invoke.to_string(),
            });
        }
        if allow_truncated {
            let tail = &body[last_end..];
            let has_open_invoke = tail.contains(ATEM_INVOKE_OPEN);
            let has_open_block = calls.is_empty() && tail.contains(ATEM_FUNCTION_CALLS_OPEN);
            if has_open_invoke || has_open_block {
                let name = self
                    .name_re
                    .captures(tail)
                    .and_then(|c| c.get(1).map(|x| x.as_str().trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| tool_rcpt.trim().to_string());
                if !name.is_empty() {
                    calls.push(ParsedToolCall {
                        name,
                        // Intentionally unclosed JSON so OpenAI tool harnesses
                        // trigger their malformed/truncated-arguments recovery
                        // instead of silently stopping after a commentary line.
                        arguments_json: "{\"__barbatos_truncated_tool_call\":true".to_string(),
                        raw: tail.trim().to_string(),
                    });
                }
            }
        }
        calls
    }

    fn classify(&self, text: &str, allow_untrimmed_open: bool) -> Classified {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut commentary = String::new();
        let mut calls = Vec::new();
        let mut tail = Tail::Settled;
        let turn_len = text.len();
        // When a channel header was pre-opened in the prompt, synthesize it so
        // leading tokens are parsed under that exact recipient.
        let prefixed;
        let text = if let Some(ref rcpt) = self.initial_recipient {
            prefixed = format!("<|start|>assistant to={rcpt}<|message|>{text}");
            prefixed.as_str()
        } else {
            text
        };
        let prefix_len = text.len() - turn_len;
        for seg in self.segment(text) {
            let body = if !seg.closed && !allow_untrimmed_open {
                trim_open_body(seg.body, &self.tail_header_re)
            } else {
                seg.body.to_string()
            };
            let channel = match seg.rcpt.as_deref() {
                Some("self") => {
                    reasoning.push_str(&body);
                    Channel::Reasoning
                }
                Some("commentary") => {
                    commentary.push_str(&body);
                    Channel::Commentary
                }
                None | Some("user") | Some("final") => {
                    content.push_str(&body);
                    Channel::Content
                }
                Some(tool) => {
                    // Tool-call channel: emit only complete <atem:invoke> blocks while
                    // streaming; on finish(), surface any truncated trailing invoke so
                    // clients do not silently stop on a preceding commentary line.
                    calls.extend(self.parse_invokes_with_truncation(
                        seg.body,
                        tool,
                        allow_untrimmed_open,
                    ));
                    Channel::Tool
                }
            };
            // A body cut at a stray `<|start|>` is not closed, but new text does not reach it.
            let grows = !seg.closed && seg.body_start + seg.body.len() == text.len();
            tail = if grows {
                Tail::Open {
                    channel,
                    body_start: seg.body_start - prefix_len,
                    sent: body.len(),
                }
            } else {
                Tail::Settled
            };
        }
        Classified {
            reasoning,
            content,
            commentary,
            calls,
            tail,
        }
    }

    fn emit(&mut self, allow_untrimmed_open: bool) -> Vec<GlimmerParseEvent> {
        #[cfg(test)]
        {
            self.bytes_read += self.text.len();
        }
        let Classified {
            reasoning,
            content,
            commentary,
            calls,
            tail,
        } = self.classify(&self.text, allow_untrimmed_open);
        // Text sent earlier can turn out to be framing (a no-break space before a header). The
        // channel then sends nothing until it has caught up, which only a full read can tell.
        let in_step = match tail {
            Tail::Open { channel, .. } => match channel {
                Channel::Reasoning => reason_is_prefix(&self.emitted_reasoning, &reasoning),
                Channel::Content => reason_is_prefix(&self.emitted_content, &content),
                Channel::Commentary => reason_is_prefix(&self.emitted_commentary, &commentary),
                Channel::Tool => true,
            },
            Tail::Settled | Tail::Unknown => true,
        };
        // A final read sends the held-back tail too, so `sent` would not be a trimmed length.
        self.tail = if in_step && !allow_untrimmed_open {
            tail
        } else {
            Tail::Unknown
        };
        let mut events = Vec::new();

        if reason_is_prefix(&self.emitted_reasoning, &reasoning) {
            if reasoning.len() > self.emitted_reasoning.len() {
                events.push(GlimmerParseEvent::ReasoningDelta(
                    reasoning[self.emitted_reasoning.len()..].to_string(),
                ));
                self.emitted_reasoning = reasoning;
            }
        }
        if reason_is_prefix(&self.emitted_content, &content) {
            if content.len() > self.emitted_content.len() {
                events.push(GlimmerParseEvent::ContentDelta(
                    content[self.emitted_content.len()..].to_string(),
                ));
                self.emitted_content = content;
            }
        }
        if reason_is_prefix(&self.emitted_commentary, &commentary) {
            if commentary.len() > self.emitted_commentary.len() {
                events.push(GlimmerParseEvent::CommentaryDelta(
                    commentary[self.emitted_commentary.len()..].to_string(),
                ));
                self.emitted_commentary = commentary;
            }
        }
        if calls.len() > self.emitted_tool_calls {
            for c in &calls[self.emitted_tool_calls..] {
                events.push(GlimmerParseEvent::ToolCall {
                    name: c.name.clone(),
                    arguments_json: c.arguments_json.clone(),
                    raw: c.raw.clone(),
                });
            }
            self.emitted_tool_calls = calls.len();
        }
        events
    }

    /// Feed a newly decoded text chunk; returns zero or more deltas / tool calls.
    pub fn feed(&mut self, delta: &str) -> Vec<GlimmerParseEvent> {
        let before = self.text.len();
        self.text.push_str(delta);
        match self.feed_tail(before) {
            Some(events) => events,
            None => self.emit(false),
        }
    }

    /// Handle the text from byte `before` on without reading the turn again. `None` when that is
    /// not possible: a marker arrived, or the state of the turn is not known.
    fn feed_tail(&mut self, before: usize) -> Option<Vec<GlimmerParseEvent>> {
        if self.tail == Tail::Unknown {
            return None;
        }
        #[cfg(test)]
        {
            self.bytes_read += self.text.len() - before;
        }
        if marker_arrived(&self.text, before, &GLIMMER_STRUCTURAL_MARKERS) {
            return None;
        }
        let Tail::Open {
            channel,
            body_start,
            sent,
        } = &mut self.tail
        else {
            return Some(Vec::new());
        };
        if *channel == Channel::Tool {
            // A call is sent as soon as its invoke element is complete.
            let call_ended = marker_arrived(&self.text, before, &[ATEM_INVOKE_CLOSE]);
            return if call_ended { None } else { Some(Vec::new()) };
        }
        let body = &self.text[*body_start..];
        #[cfg(test)]
        {
            self.bytes_read += body.len() - *sent;
        }
        let len = sendable_len(body, *sent);
        if len == *sent {
            return Some(Vec::new());
        }
        let delta = body[*sent..len].to_string();
        *sent = len;
        let (emitted, event): (_, fn(String) -> GlimmerParseEvent) = match channel {
            Channel::Reasoning => (
                &mut self.emitted_reasoning,
                GlimmerParseEvent::ReasoningDelta,
            ),
            Channel::Commentary => (
                &mut self.emitted_commentary,
                GlimmerParseEvent::CommentaryDelta,
            ),
            Channel::Content | Channel::Tool => {
                (&mut self.emitted_content, GlimmerParseEvent::ContentDelta)
            }
        };
        emitted.push_str(&delta);
        Some(vec![event(delta)])
    }

    /// Finalize the stream, flushing any held-back tail of an open channel.
    pub fn finish(&mut self) -> Vec<GlimmerParseEvent> {
        self.emit(true)
    }

    /// Parse a complete (non-incremental) turn.
    pub fn parse_complete(text: &str) -> Vec<GlimmerParseEvent> {
        let mut p = Self::new();
        let mut events = p.feed(text);
        events.extend(p.finish());
        events
    }
}

/// Monotonic-prefix guard mirroring vLLM's `curr.startswith(emitted) and len >`.
fn reason_is_prefix(emitted: &str, current: &str) -> bool {
    current.starts_with(emitted)
}

/// Exact in-loop TIR continuation format for Muse Glimmer:
/// `<|start|>tool {name}<|message|><tool_output name="{name}">\n{output}\n</tool_output><|eot|><|start|>assistant`
pub fn format_tool_response(tool_name: &str, output: &str) -> String {
    format!(
        "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|><|start|>assistant",
        glimmer_esc_header(tool_name),
        glimmer_esc_attr(tool_name),
        output
    )
}

#[cfg(test)]
#[allow(clippy::collapsible_if)] // an unchanged copy
mod stream_reference;
#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod encode_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const REAL_TOKENIZER: &str = "/data/models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json";

    fn real_tok() -> Option<GlimmerTokenizer> {
        if std::path::Path::new(REAL_TOKENIZER).exists() {
            Some(GlimmerTokenizer::from_file(REAL_TOKENIZER).expect("load real tokenizer"))
        } else {
            None
        }
    }

    #[test]
    fn verified_special_token_ids() {
        let Some(tok) = real_tok() else { return };
        assert_eq!(tok.vocab_size(), 202_048);
        assert_eq!(tok.bos_token_id, 200_000);
        assert_eq!(tok.eos_token_id, 200_001);
        assert_eq!(tok.eom_token_id, 200_007);
        assert_eq!(tok.eot_token_id, 200_008);
        assert_eq!(tok.pad_token_id, 200_018);
        assert_eq!(tok.start_token_id, 200_022);
        assert_eq!(tok.message_token_id, 200_023);
        assert_eq!(tok.special_token_id("<|eom|>"), Some(200_007));
        assert_eq!(tok.special_token_id("<|eot|>"), Some(200_008));
        assert_eq!(tok.special_token_id("<|start|>"), Some(200_022));
        assert_eq!(tok.special_token_id("<|message|>"), Some(200_023));
        assert_eq!(tok.special_token_id("<|finetune_right_pad|>"), Some(200_018));
        assert_eq!(tok.special_token_id("<|image|>"), Some(200_090));
        assert_eq!(tok.special_token_id("<|video|>"), Some(200_091));
        assert_eq!(tok.special_token_id("<|patch|>"), Some(200_092));
    }

    #[test]
    fn real_tokenizer_encode_decode_roundtrip() {
        let Some(tok) = real_tok() else { return };
        for sample in [
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "Muse Glimmer 1.5 30B — NVFP4 ✓ 日本語",
            "fn main() {\n    println!(\"hi\");\n}\n",
            "  leading and   multiple   spaces\tand\ttabs",
            "def read_file(path: str, offset: int = 1) -> str:\n    return open(path).read()",
        ] {
            let ids = tok.encode(sample, false);
            assert!(!ids.is_empty(), "empty encoding for {sample:?}");
            let back = tok.decode(&ids, false);
            assert_eq!(back, sample, "round-trip mismatch for {sample:?}");
        }
        // Special tokens are emitted by id when allowed and stripped on decode.
        let ids = tok.encode("<|start|>assistant to=self<|message|>hi<|eom|>", true);
        assert!(ids.contains(&200_022));
        assert!(ids.contains(&200_023));
        assert!(ids.contains(&200_007));
        let back = tok.decode(&ids, true);
        assert!(!back.contains("<|start|>"));
        assert!(back.contains("assistant to=self"));
        assert!(back.contains("hi"));
    }

    #[test]
    fn renders_basic_prompt_matching_template_golden() {
        let Some(tok) = real_tok() else { return };
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("Hi <|evil|> <image>".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: vec![],
        }];
        let mut opts = GlimmerTemplateOptions::for_serving();
        opts.reasoning_effort = GlimmerReasoningEffort::Low;
        opts.current_date = Some("2025-01-02".into());
        let out = tok.render_chat_prompt(&messages, &opts).unwrap();
        let expected = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2025-01-02.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi < |evil|> < image><|eot|><|start|>assistant";
        assert_eq!(out, expected);
        let ids = tok.encode_prompt(&out);
        assert_eq!(ids[0], 200_000);
        assert!(ids.contains(&200_022));
        assert!(ids.contains(&200_023));
    }

    #[test]
    fn reasoning_efforts_map_to_expected_strengths() {
        let Some(tok) = real_tok() else { return };
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("hi".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: vec![],
        }];
        for (effort, budget) in [
            (GlimmerReasoningEffort::Low, 8),
            (GlimmerReasoningEffort::Medium, 32),
            (GlimmerReasoningEffort::High, 256),
            (GlimmerReasoningEffort::XHigh, 512),
        ] {
            assert_eq!(effort.budget(), budget);
            let mut opts = GlimmerTemplateOptions::for_serving();
            opts.reasoning_effort = effort;
            let out = tok.render_chat_prompt(&messages, &opts).unwrap();
            assert!(
                out.contains(&format!("Reasoning strength: {budget}.\n\n")),
                "missing strength {budget}"
            );
        }
        assert!(GlimmerReasoningEffort::parse("xhigh").is_ok());
        assert!(GlimmerReasoningEffort::parse("bogus").is_err());
    }

    #[test]
    fn renders_tools_with_matching_schema_shape() {
        let Some(tok) = real_tok() else { return };
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file <|x|>",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "p"}},
                    "required": ["path"]
                }
            }
        })];
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("read it".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: vec![],
        }];
        let mut opts = GlimmerTemplateOptions::for_serving();
        opts.reasoning_effort = GlimmerReasoningEffort::High;
        opts.tools = Some(tools);
        let out = tok.render_chat_prompt(&messages, &opts).unwrap();
        assert!(out.contains("\"description\": \"Read a file \\u003c|x|\\u003e\""));
        assert!(out.contains("\"parameters\": {\"properties\": {\"path\": {\"description\": \"p\", \"type\": \"string\"}}, \"required\": [\"path\"], \"type\": \"object\", \"additionalProperties\": false}"));
        assert!(out.contains("Reasoning strength: 256."));
        assert!(out.contains("# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., read_file)\", \"user\"."));
        assert!(out.contains("- \"tool\" or \"[tool name]\": the name of the tool to call."));
        assert!(out.ends_with("<|eot|><|start|>assistant")); // user turn + generation prompt
    }

    #[test]
    fn renders_assistant_tool_calls_and_tool_result() {
        let Some(tok) = real_tok() else { return };
        let messages = vec![
            ChatMessage {
                role: "user".into(),
                content: Some("read a".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                images: vec![],
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                reasoning_content: Some("I should read".into()),
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "a.txt", "limit": 2}
                    }
                })]),
                tool_call_id: None,
                name: None,
                images: vec![],
            },
            ChatMessage {
                role: "tool".into(),
                content: Some("hello\nworld".into()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                name: None,
                images: vec![],
            },
        ];
        let opts = GlimmerTemplateOptions::for_serving();
        let out = tok.render_chat_prompt(&messages, &opts).unwrap();
        assert!(out.contains("<|start|>assistant to=self<|message|>I should read<|eom|>"));
        assert!(out.contains("<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n"));
        assert!(out.contains("<atem:parameter name=\"limit\">2</atem:parameter>\n"));
        assert!(out.contains("<atem:parameter name=\"path\">a.txt</atem:parameter>\n"));
        assert!(out.contains("</atem:invoke>\n</atem:function_calls><|eot|>"));
        assert!(out.contains("<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nhello\nworld\n</tool_output><|eot|>"));
        // Composite tool arguments must be Jinja-escaped JSON.
        let msg = vec![ChatMessage {
            role: "assistant".into(),
            content: None,
            reasoning_content: None,
            tool_calls: Some(vec![json!({
                "function": {"name": "f", "arguments": {"items": [1, 2], "ok": true, "n": null}}
            })]),
            tool_call_id: None,
            name: None,
            images: vec![],
        }];
        let out = tok.render_chat_prompt(&msg, &GlimmerTemplateOptions::default()).unwrap();
        assert!(out.contains("<atem:parameter name=\"items\">[1, 2]</atem:parameter>"));
        assert!(out.contains("<atem:parameter name=\"ok\">true</atem:parameter>"));
        assert!(out.contains("<atem:parameter name=\"n\">null</atem:parameter>"));
    }

    #[test]
    fn stream_parser_reasoning_content_tool_and_holdback() {
        let mut p = GlimmerStreamParser::new();
        let mut events = Vec::new();
        // First message starts directly with ` to=self<|message|>` (no <|start|>assistant).
        events.extend(p.feed(" to=self<|message|>I need to look"));
        assert_eq!(
            events,
            vec![GlimmerParseEvent::ReasoningDelta("I need to look".into())]
        );
        // Holdback: partial structural marker must not leak.
        let held = p.feed(" at the file<|eo");
        assert_eq!(
            held,
            vec![GlimmerParseEvent::ReasoningDelta(" at the file".into())],
            "partial <|eom|> leaked"
        );
        // Complete the marker and open a tool channel (closed reasoning).
        events = p.feed("m|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>");
        assert!(events.iter().any(|e| matches!(e, GlimmerParseEvent::ToolCall { name, arguments_json, .. } if name == "read_file" && arguments_json == "{\"path\":\"a.txt\"}")));
        // Content channel.
        events = p.feed("<|start|>assistant to=user<|message|>Done.");
        assert_eq!(
            events,
            vec![GlimmerParseEvent::ContentDelta("Done.".into())]
        );
        // Commentary channel.
        events = p.feed("<|eom|><|start|>assistant to=commentary<|message|>working");
        assert_eq!(
            events,
            vec![GlimmerParseEvent::CommentaryDelta("working".into())]
        );
    }

    #[test]
    fn stream_parser_handles_unterminated_reasoning_and_channel_holdback() {
        let mut p = GlimmerStreamParser::new();
        // Unterminated to=self (no <|eom|>) followed directly by a tool header.
        let text = " to=self<|message|>thinking about to=read_file<|message|><atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">x</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        let mut events = Vec::new();
        for chunk in text.as_bytes().chunks(7) {
            let c = std::str::from_utf8(chunk).unwrap_or("");
            // Feed as full chunks only if valid UTF-8 boundary; test uses ASCII.
            if !c.is_empty() {
                events.extend(p.feed(c));
            }
        }
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                GlimmerParseEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "thinking about");
        let tools: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                GlimmerParseEvent::ToolCall {
                    name,
                    arguments_json,
                    ..
                } => Some((name.clone(), arguments_json.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(tools, vec![("read_file".into(), "{\"path\":\"x\"}".into())]);
    }

    #[test]
    fn stream_parser_rejects_echoed_atem_in_self_and_user_channels() {
        let atem = "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let text = format!(
            " to=self<|message|>I could emit {atem} here<|eom|><|start|>assistant to=user<|message|>example: {atem}<|eot|>"
        );
        let events = GlimmerStreamParser::parse_complete(&text);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, GlimmerParseEvent::ToolCall { .. })),
            "echoed ATEM must not become a tool call: {events:?}"
        );
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                GlimmerParseEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert!(reasoning.contains("<atem:invoke name=\"read_file\">"));
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                GlimmerParseEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert!(content.starts_with("example: "));
    }

    #[test]
    fn tool_response_continuation_exact() {
        let s = format_tool_response("read_file", "hello\nworld");
        assert_eq!(
            s,
            "<|start|>tool read_file<|message|><tool_output name=\"read_file\">\nhello\nworld\n</tool_output><|eot|><|start|>assistant"
        );
    }

    #[test]
    fn no_thinking_with_tools_keeps_recipient_open() {
        let Some(tok) = real_tok() else { return };
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some("Check disk usage".into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            name: None,
            images: Vec::new(),
        }];
        let mut opts = GlimmerTemplateOptions::for_serving();
        opts.no_thinking = true;
        opts.tools = Some(vec![json!({
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        })]);
        let prompt = tok.render_chat_prompt(&msgs, &opts).unwrap();
        assert!(
            prompt.ends_with("<|start|>assistant to=self<|message|><|eom|><|start|>assistant"),
            "no_thinking with tools must NOT force to=user; got tail: {:?}",
            &prompt[prompt.len().saturating_sub(120)..]
        );
        assert_eq!(opts.pre_opened_recipient(), None);
    }

    #[test]
    fn forced_recipient_preopens_tool_channel_and_parses() {
        let Some(tok) = real_tok() else { return };
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some("Run uptime".into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            name: None,
            images: Vec::new(),
        }];
        let mut opts = GlimmerTemplateOptions::for_serving();
        opts.no_thinking = true;
        opts.forced_recipient = Some("terminal".to_string());
        opts.tools = Some(vec![json!({
            "type": "function",
            "function": {"name": "terminal", "parameters": {"type": "object"}}
        })]);
        let prompt = tok.render_chat_prompt(&msgs, &opts).unwrap();
        assert!(
            prompt.ends_with("<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=terminal<|message|>"),
            "unexpected tail: {:?}",
            &prompt[prompt.len().saturating_sub(120)..]
        );
        assert_eq!(opts.pre_opened_recipient().as_deref(), Some("terminal"));
        let mut p = GlimmerStreamParser::new_with_recipient(opts.pre_opened_recipient());
        let mut evs = p.feed("<atem:function_calls>\n<atem:invoke name=\"terminal\">\n<atem:parameter name=\"command\">uptime</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
        evs.extend(p.finish());
        assert!(evs.iter().any(|e| matches!(e, GlimmerParseEvent::ToolCall { name, .. } if name == "terminal")));
    }

    #[test]
    fn no_thinking_renders_direct_final_prefix() {
        let Some(tok) = real_tok() else { return };
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("hi".into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            images: vec![],
        }];
        let suffix = "<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>";
        for effort in ["none", "off"] {
            let opts = GlimmerTemplateOptions::from_chat_template_options(&ChatTemplateOptions {
                reasoning_effort: effort.to_string(),
                add_generation_prompt: true,
                preserve_thinking: false,
            });
            assert!(opts.no_thinking, "effort {effort} must enable no_thinking");
            let out = tok.render_chat_prompt(&messages, &opts).unwrap();
            assert!(out.ends_with(suffix), "effort {effort}: {out:?}");
        }
        // Explicit template option used by the OpenAI server when thinking is off.
        let mut opts = GlimmerTemplateOptions::for_serving();
        opts.no_thinking = true;
        let out = tok.render_chat_prompt(&messages, &opts).unwrap();
        assert!(out.ends_with(suffix));
        // Default serving prompt keeps the ordinary generation header.
        let out = tok
            .render_chat_prompt(&messages, &GlimmerTemplateOptions::for_serving())
            .unwrap();
        assert!(out.ends_with("<|start|>assistant"));
        assert!(!out.ends_with(suffix));
    }

    #[test]
    fn stream_parser_in_final_routes_plain_text_to_content() {
        let mut p = GlimmerStreamParser::new_in_final();
        let events = p.feed("Hello final world");
        assert_eq!(
            events,
            vec![GlimmerParseEvent::ContentDelta("Hello final world".into())]
        );
        // eot ends the channel cleanly.
        let events = p.feed("<|eot|>");
        assert!(events.is_empty(), "unexpected {events:?}");
        // A later tool channel still parses as a tool call.
        let events = p.feed(
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
        );
        assert!(events.iter().any(|e| matches!(
            e,
            GlimmerParseEvent::ToolCall { name, arguments_json, .. }
                if name == "read_file" && arguments_json == "{\"path\":\"a.txt\"}"
        )), "events: {events:?}");
    }

    #[test]
    fn stream_parser_multi_param_multiline_preserved() {
        let text = " to=self<|message|>call<|eom|><|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/tmp/x.py</atem:parameter>\n<atem:parameter name=\"content\">line1\nline2\n\"quoted\"</atem:parameter>\n<atem:parameter name=\"flags\">[\"a\", \"b\"]</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let events = GlimmerStreamParser::parse_complete(text);
        let tc = events
            .iter()
            .find_map(|e| match e {
                GlimmerParseEvent::ToolCall {
                    name,
                    arguments_json,
                    ..
                } => Some((name.clone(), arguments_json.clone())),
                _ => None,
            })
            .expect("tool call");
        assert_eq!(tc.0, "write_file");
        let v: Value = serde_json::from_str(&tc.1).unwrap();
        assert_eq!(v["path"], "/tmp/x.py");
        assert_eq!(v["content"], "line1\nline2\n\"quoted\"");
        assert_eq!(v["flags"], json!(["a", "b"]));
    }

    #[test]
    fn encode_prompt_with_images_expands_sentinels_exactly() {
        let Some(tok) = real_tok() else { return };
        // No sentinel + empty counts is byte-identical to encode_prompt.
        let plain = "hello <|start|>assistant";
        assert_eq!(
            tok.encode_prompt_with_images(plain, &[]).unwrap(),
            tok.encode_prompt(plain)
        );
        // One interleaved image.
        let one = format!("pre{GLIMMER_IMAGE_SENTINEL}post");
        let mut expected = tok.encode_prompt("pre");
        expected.push(200_080);
        expected.extend(std::iter::repeat(200_092).take(3));
        expected.push(200_081);
        expected.extend(tok.encode_prompt("post"));
        assert_eq!(tok.encode_prompt_with_images(&one, &[3]).unwrap(), expected);
        assert_eq!(tok.encode_prompt_with_images(&one, &[3]).unwrap().len(), expected.len());
        // Two interleaved images.
        let two = format!("a{GLIMMER_IMAGE_SENTINEL}b{GLIMMER_IMAGE_SENTINEL}c");
        let mut expected2 = tok.encode_prompt("a");
        expected2.push(200_080);
        expected2.extend(std::iter::repeat(200_092).take(2));
        expected2.push(200_081);
        expected2.extend(tok.encode_prompt("b"));
        expected2.push(200_080);
        expected2.extend(std::iter::repeat(200_092).take(4));
        expected2.push(200_081);
        expected2.extend(tok.encode_prompt("c"));
        assert_eq!(
            tok.encode_prompt_with_images(&two, &[2, 4]).unwrap(),
            expected2
        );
        // Sentinel / count mismatches are hard errors.
        assert!(tok.encode_prompt_with_images(&two, &[2]).is_err());
        assert!(tok.encode_prompt_with_images(&one, &[]).is_err());
        assert!(tok.encode_prompt_with_images(plain, &[1]).is_err());
    }
    /// A small tokenizer in the real format, so these tests run without the model files.
    fn small_tok() -> GlimmerTokenizer {
        let (enc, _) = gpt2_bytes_to_unicode();
        let mut vocab: Map<String, Value> = Map::new();
        for (b, ch) in enc.iter().enumerate() {
            vocab.insert(ch.to_string(), Value::from(b));
        }
        let merges = ["a b", "ab c", "c a", "ab ab", "b c", "Ġ a", "abab abab"];
        for (i, m) in merges.iter().enumerate() {
            vocab.insert(m.replace(' ', ""), Value::from(256 + i));
        }
        let json = serde_json::json!({
            "model": { "type": "BPE", "vocab": vocab, "merges": merges },
            "added_tokens": [{ "id": 300, "content": "<|eot|>", "special": true }],
        });
        GlimmerTokenizer::from_tokenizer_json(&json.to_string()).unwrap()
    }

    fn limit_texts() -> Vec<String> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut letters = |n: usize| -> String {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (b'a' + (x >> 32) as u8 % 5) as char
                })
                .collect()
        };
        vec![
            letters(150_000),
            "ab".repeat(75_000),
            " ".repeat(150_000),
            "é世".repeat(30_000),
            format!(
                "hi <|eot|>{} abc\n<|eot|>{}",
                letters(90_000),
                letters(70_000)
            ),
            "ab abc, ca\n".repeat(5_000),
            "<|eot|>".repeat(3_000),
        ]
    }

    #[test]
    fn limited_encode_never_refuses_a_text_that_fits() {
        for tok in [Some(small_tok()), real_tok()].into_iter().flatten() {
            for text in limit_texts() {
                let ids = tok.encode_prompt(&text);
                let fits = tok.encode_prompt_limited(&text, &EncodeLimit::tokens(ids.len() + 1));
                assert_eq!(fits.as_ref(), Ok(&ids));
                let refused = tok.encode_prompt_limited(&text, &EncodeLimit::tokens(ids.len()));
                assert_eq!(
                    refused,
                    Err(EncodeStop::TooLong {
                        at_least: ids.len()
                    })
                );
            }
        }
    }

    #[test]
    fn limited_encode_stops_soon_after_the_limit() {
        for tok in [Some(small_tok()), real_tok()].into_iter().flatten() {
            for text in limit_texts() {
                let all = tok.encode_prompt(&text).len();
                let max_tokens = all / 10;
                match tok.encode_prompt_limited(&text, &EncodeLimit::tokens(max_tokens)) {
                    Err(EncodeStop::TooLong { at_least }) => {
                        assert!(
                            (max_tokens..max_tokens + 100).contains(&at_least),
                            "{at_least}"
                        );
                    }
                    other => panic!("{all} tokens passed a limit of {max_tokens}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn limited_encode_stops_when_cancelled() {
        let cancelled = std::sync::atomic::AtomicBool::new(true);
        let limit = EncodeLimit {
            max_tokens: usize::MAX,
            cancelled: &cancelled,
        };
        for text in limit_texts() {
            let mut out = Vec::new();
            let stopped = small_tok().encode_into(&text, true, &mut out, &limit);
            assert_eq!(stopped, Err(EncodeStop::Cancelled));
            assert!(out.len() <= 1, "{} tokens after the cancel", out.len());
        }
    }

    #[test]
    fn limited_encode_counts_image_tokens() {
        let tok = small_tok();
        let text = format!("a{GLIMMER_IMAGE_SENTINEL}b");
        let ids = tok.encode_prompt_with_images(&text, &[50]).unwrap();
        let run =
            |max| tok.encode_prompt_with_images_limited(&text, &[50], &EncodeLimit::tokens(max));
        assert_eq!(run(ids.len() + 1).unwrap(), ids);
        let stop = run(ids.len()).unwrap_err();
        assert!(
            matches!(stop.downcast_ref(), Some(EncodeStop::TooLong { .. })),
            "{stop}"
        );
    }

    #[test]
    fn stream_parser_surfaces_truncated_atem_invoke_on_finish() {
        let truncated = " to=self<|message|>Write HTML file.<|eom|><|start|>assistant to=commentary<|message|>Building the dashboard page now.<|eom|><|start|>assistant to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/tmp/dash.html</atem:parameter>\n<atem:parameter name=\"content\"><html><body><h1>Long HTML";
        let mut p = GlimmerStreamParser::new();
        let mid = p.feed(truncated);
        assert!(
            !mid.iter().any(|e| matches!(e, GlimmerParseEvent::ToolCall { .. })),
            "truncated invoke must not emit mid-stream: {mid:?}"
        );
        let fin = p.finish();
        let tc = fin.iter().find_map(|e| match e {
            GlimmerParseEvent::ToolCall {
                name,
                arguments_json,
                ..
            } => Some((name.as_str(), arguments_json.as_str())),
            _ => None,
        });
        let (name, args) = tc.expect("finish() must surface truncated tool call");
        assert_eq!(name, "write_file");
        assert!(
            serde_json::from_str::<Value>(args).is_err(),
            "truncated tool call arguments must be invalid JSON so clients retry: {args}"
        );
    }

    #[test]
    fn stream_parser_does_not_emit_truncated_call_after_complete_invoke() {
        let complete = " to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/tmp/a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let events = GlimmerStreamParser::parse_complete(complete);
        let calls: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, GlimmerParseEvent::ToolCall { .. }))
            .collect();
        assert_eq!(calls.len(), 1, "expected exactly 1 complete call: {calls:?}");
    }

    #[test]
    fn text_in_every_script_fits_the_pretokenizer_cache() {
        let assets = TokenizerAssets {
            tokenizer_json: json!({
                "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
            })
            .to_string(),
            vocab_json: String::new(),
            merges_txt: String::new(),
            token_type_json: None,
            chat_template_jinja: String::new(),
            tiktoken_model: None,
            tokenizer_config_json: None,
        };
        let tok = GlimmerTokenizer::from_assets(&assets).unwrap();
        crate::bpe_common::test_support::assert_keeps_every_state(&tok.pre_regex);
    }
}
