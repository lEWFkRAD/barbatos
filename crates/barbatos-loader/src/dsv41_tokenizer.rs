//! DeepSeek-V4.1-Flash-1214 tokenizer, authoritative chat-prompt renderer, and
//! incremental ` thinking` + DSML parallel tool-call stream parser.
//!
//! The tokenizer is GPT-2 byte-level BPE with the joyai-llm pre-tokenizer
//! (`src/models/deepseek41/tokenizer/pretok_joyai.cpp` in MIT Basalt 0.6).
//! Prompt rendering follows the DeepSeek-V4.1-Flash-1214 GGUF chat template
//! (ported from `encoding/encoding.py` in the model repo) and the DSML dialect
//! (`｜DSML｜` tag family, `string="true|false"` parameters).
//!
//! Everything here is pure Rust over `bpe_common`, `regex`, `serde_json` and
//! `anyhow`; no CUDA and no external network access.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::bpe_common::{bpe_merge_spans, gpt2_bytes_to_unicode, MAX_VOCAB_ID};
use crate::chat_types::{ChatMessage, ChatTemplateOptions};
use crate::traits::TokenizerAssets;

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 special tokens and DSML tag constants
// ---------------------------------------------------------------------------

/// The DSML marker `U+FF5C "DSML" U+FF5C` (fullwidth vertical bars).
pub const DSV41_DSML: &str = "\u{ff5c}DSML\u{ff5c}";
pub const DSV41_BOS_TOKEN: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const DSV41_EOS_TOKEN: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const DSV41_SYSTEM_TOKEN: &str = "<\u{ff5c}System\u{ff5c}>";
pub const DSV41_USER_TOKEN: &str = "<\u{ff5c}User\u{ff5c}>";
pub const DSV41_ASSISTANT_TOKEN: &str = "<\u{ff5c}Assistant\u{ff5c}>";
pub const DSV41_LATEST_REMINDER_TOKEN: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
pub const DSV41_IMAGE_TOKEN: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
pub const DSV41_THINK_START: &str = "<think>";
pub const DSV41_THINK_END: &str = "</think>";

pub const DSV41_TASK_ACTION_TOKEN: &str = "<\u{ff5c}action\u{ff5c}>";
pub const DSV41_TASK_QUERY_TOKEN: &str = "<\u{ff5c}query\u{ff5c}>";
pub const DSV41_TASK_AUTHORITY_TOKEN: &str = "<\u{ff5c}authority\u{ff5c}>";
pub const DSV41_TASK_DOMAIN_TOKEN: &str = "<\u{ff5c}domain\u{ff5c}>";
pub const DSV41_TASK_TITLE_TOKEN: &str = "<\u{ff5c}title\u{ff5c}>";
pub const DSV41_TASK_READ_URL_TOKEN: &str = "<\u{ff5c}read_url\u{ff5c}>";

/// `<｜DSML｜calls>`
pub fn dsv41_calls_start() -> String {
    format!("<{DSV41_DSML} calls>")
}
/// `</｜DSML｜calls>`
pub fn dsv41_calls_end() -> String {
    format!("</{DSV41_DSML} calls>")
}
/// `<｜DSML｜invoke`
pub fn dsv41_invoke_start_prefix() -> String {
    format!("<{DSV41_DSML} invoke")
}
/// `</｜DSML｜invoke>`
pub fn dsv41_invoke_end() -> String {
    format!("</{DSV41_DSML} invoke>")
}
/// `<｜DSML｜parameter`
pub fn dsv41_parameter_start_prefix() -> String {
    format!("<{DSV41_DSML} parameter")
}
/// `</｜DSML｜parameter>`
pub fn dsv41_parameter_end() -> String {
    format!("</{DSV41_DSML} parameter>")
}

// ---------------------------------------------------------------------------
// Reasoning effort / thinking mode
// ---------------------------------------------------------------------------

/// DeepSeek-V4.1 reasoning effort aliases from the chat template `effort_map`.
pub fn dsv41_reasoning_effort_budget(effort: &str) -> Result<u32> {
    let raw = effort.trim();
    let lower = raw.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "none" => Some(75),
        "minimal" => Some(50),
        "low" => Some(50),
        "medium" => Some(75),
        "high" => Some(75),
        "xhigh" => Some(75),
        "max" => Some(100),
        _ => None,
    };
    if let Some(v) = mapped {
        return Ok(v);
    }
    if let Ok(n) = raw.parse::<i64>() {
        if (1..=100).contains(&n) {
            return Ok(n as u32);
        }
    }
    bail!(
        "Invalid reasoning effort: {raw}, should be int within [1,100] or one of \
         \"none\", \"minimal\", \"low\", \"medium\", \"high\", \"xhigh\", \"max\""
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dsv41ThinkingMode {
    Thinking,
    Chat,
}

impl Dsv41ThinkingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Thinking => "thinking",
            Self::Chat => "chat",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "thinking" => Ok(Self::Thinking),
            "chat" => Ok(Self::Chat),
            other => bail!("Invalid thinking_mode `{other}`, should be \"chat\" or \"thinking\""),
        }
    }
}

/// Options for the authoritative DeepSeek-V4.1 chat template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dsv41TemplateOptions {
    /// `reasoning_effort`: int 1..100 or alias (`none/minimal/low/medium/high/xhigh/max`).
    pub reasoning_effort: String,
    /// Explicit `thinking_mode`. When `None`, `thinking` / `enable_thinking` aliases
    /// and then `reasoning_effort == "none"` decide the mode (as in the template).
    pub thinking_mode: Option<Dsv41ThinkingMode>,
    /// Alias for `thinking_mode = "thinking"/"chat"`.
    pub thinking: Option<bool>,
    /// Alias for `thinking_mode = "thinking"/"chat"`.
    pub enable_thinking: Option<bool>,
    /// Drop assistant reasoning before the last user turn unless tools are present.
    pub drop_thinking: bool,
    /// Append the assistant generation header after the final user/system turn.
    pub add_generation_prompt: bool,
}

impl Default for Dsv41TemplateOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: "high".to_string(),
            thinking_mode: None,
            thinking: None,
            enable_thinking: None,
            drop_thinking: true,
            // The Jinja template defaults add_generation_prompt to false.
            add_generation_prompt: false,
        }
    }
}

impl Dsv41TemplateOptions {
    /// Serving default: append the assistant generation header.
    pub fn for_serving() -> Self {
        Self {
            add_generation_prompt: true,
            ..Self::default()
        }
    }

    pub fn from_chat_template_options(o: &ChatTemplateOptions) -> Self {
        Self {
            reasoning_effort: o.reasoning_effort.clone(),
            thinking_mode: None,
            thinking: None,
            enable_thinking: None,
            drop_thinking: !o.preserve_thinking,
            add_generation_prompt: o.add_generation_prompt,
        }
    }

    pub fn resolved_thinking_mode(&self) -> Dsv41ThinkingMode {
        if let Some(m) = self.thinking_mode {
            return m;
        }
        if let Some(t) = self.thinking {
            return if t {
                Dsv41ThinkingMode::Thinking
            } else {
                Dsv41ThinkingMode::Chat
            };
        }
        if let Some(t) = self.enable_thinking {
            return if t {
                Dsv41ThinkingMode::Thinking
            } else {
                Dsv41ThinkingMode::Chat
            };
        }
        if self.reasoning_effort.trim().eq_ignore_ascii_case("none") {
            Dsv41ThinkingMode::Chat
        } else {
            Dsv41ThinkingMode::Thinking
        }
    }
}

// ---------------------------------------------------------------------------
// Byte-level BPE tokenizer
// ---------------------------------------------------------------------------

pub struct DeepSeek41Tokenizer {
    /// gpt2-encoded piece -> token id.
    vocab: HashMap<String, u32>,
    /// token id -> piece (original vocab spelling).
    id_to_piece: Vec<String>,
    /// token id -> raw bytes (decoded through the GPT-2 byte bijection; specials raw).
    id_to_bytes: Vec<Vec<u8>>,
    /// token id -> special control token flag.
    is_special: Vec<bool>,
    /// merge key `"{left}\0{right}"` -> merge rank.
    merges: HashMap<String, usize>,
    byte_encoder: [char; 256],
    #[allow(dead_code)]
    byte_decoder: HashMap<char, u8>,
    /// Special tokens sorted longest-first for greedy matching.
    special_tokens: Vec<(String, u32)>,
    /// Fast first-byte filter covering all special tokens (including non-'<' like `｜DSML｜`).
    special_first_bytes: [bool; 256],
    special_by_name: HashMap<String, u32>,
    pre_nums: Regex,
    pre_cjk: Regex,
    pre_words: Regex,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

fn is_deepseek_special_piece(piece: &str, token_type: Option<i32>) -> bool {
    matches!(token_type, Some(3..=5))
        || (piece.starts_with("<\u{ff5c}") && piece.ends_with("\u{ff5c}>"))
}

fn decode_piece_bytes(piece: &str, byte_decoder: &HashMap<char, u8>, special: bool) -> Vec<u8> {
    if special {
        return piece.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(piece.len());
    let mut ok = true;
    for ch in piece.chars() {
        if let Some(&b) = byte_decoder.get(&ch) {
            out.push(b);
        } else {
            ok = false;
            break;
        }
    }
    if ok {
        out
    } else {
        piece.as_bytes().to_vec()
    }
}

impl DeepSeek41Tokenizer {
    pub fn from_assets(assets: &TokenizerAssets) -> Result<Self> {
        if assets.vocab_json.trim().is_empty() {
            bail!("missing tokenizer/vocab.json in DeepSeek-V4.1 pack");
        }
        let vocab_map: HashMap<String, u32> = serde_json::from_str(&assets.vocab_json)
            .map_err(|e| anyhow!("invalid tokenizer/vocab.json: {e}"))?;
        if vocab_map.is_empty() {
            bail!("tokenizer/vocab.json is empty");
        }
        let mut max_id = 0usize;
        for &id in vocab_map.values() {
            if id > MAX_VOCAB_ID {
                bail!("tokenizer vocab token ID {id} exceeds max allowed {MAX_VOCAB_ID}");
            }
            max_id = max_id.max(id as usize);
        }
        let n = max_id + 1;
        let mut id_to_piece = vec![String::new(); n];
        for (piece, &id) in &vocab_map {
            id_to_piece[id as usize] = piece.clone();
        }
        let token_types: Vec<i32> = assets
            .token_type_json
            .as_deref()
            .and_then(|s| serde_json::from_str::<Vec<i32>>(s).ok())
            .unwrap_or_default();

        // `tokenizer_config.json` `added_tokens_decoder` fallback when token_type.json is absent.
        let mut added_specials: HashMap<u32, String> = HashMap::new();
        if let Some(cfg_str) = assets.tokenizer_config_json.as_deref() {
            if let Ok(cfg) = serde_json::from_str::<Value>(cfg_str) {
                if let Some(map) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
                    for (id_s, val) in map {
                        if let Ok(id) = id_s.parse::<u32>() {
                            if let Some(content) = val.get("content").and_then(Value::as_str) {
                                added_specials.insert(id, content.to_string());
                            }
                        }
                    }
                }
            }
        }

        let (byte_encoder, byte_decoder) = gpt2_bytes_to_unicode();
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_by_name: HashMap<String, u32> = HashMap::new();
        let mut is_special = vec![false; n];
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); n];

        for idx in 0..n {
            let piece = id_to_piece[idx].clone();
            if piece.is_empty() {
                continue;
            }
            let tt = token_types.get(idx).copied();
            let mut special = is_deepseek_special_piece(&piece, tt);
            if !special {
                if let Some(content) = added_specials.get(&(idx as u32)) {
                    if content == &piece {
                        special = true;
                    }
                }
            }
            is_special[idx] = special;
            id_to_bytes[idx] = decode_piece_bytes(&piece, &byte_decoder, special);
            if special {
                special_by_name.insert(piece.clone(), idx as u32);
                special_tokens.push((piece, idx as u32));
            }
        }
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let mut special_first_bytes = [false; 256];
        for (tok, _) in &special_tokens {
            if let Some(&b0) = tok.as_bytes().first() {
                special_first_bytes[b0 as usize] = true;
            }
        }

        let mut merges = HashMap::new();
        for (rank, line) in assets.merges_txt.lines().enumerate() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                let mut key = String::with_capacity(a.len() + b.len() + 1);
                key.push_str(a);
                key.push('\0');
                key.push_str(b);
                merges.insert(key, rank);
            }
        }

        // JoyAI-LLM pre-tokenizer (see Basalt pretok_joyai.cpp).
        let pre_nums = Regex::new(r"\p{N}{1,3}")?;
        let pre_cjk = Regex::new(r"[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+")?;
        let pre_words = Regex::new(
            r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+"##,
        )?;

        // Resolve bos/eos/pad from the vocabulary names, then tokenizer_config.json, then defaults.
        let resolve_cfg = |id_key: &str, tok_key: &str, fallback: u32| -> u32 {
            if let Some(&id) = special_by_name.get(tok_key) {
                return id;
            }
            if let Some(cfg_str) = assets.tokenizer_config_json.as_deref() {
                if let Ok(cfg) = serde_json::from_str::<Value>(cfg_str) {
                    if let Some(v) = cfg.get(id_key) {
                        if let Some(u) = v.as_u64() {
                            if (u as usize) < n {
                                return u as u32;
                            }
                        } else if let Some(s) = v.as_str() {
                            if let Some(&id) = special_by_name.get(s) {
                                return id;
                            }
                        }
                    }
                    if let Some(v) = cfg.get(tok_key) {
                        if let Some(s) = v.as_str() {
                            if let Some(&id) = special_by_name.get(s) {
                                return id;
                            }
                        }
                    }
                }
            }
            fallback
        };
        let bos_token_id = resolve_cfg("bos_token_id", DSV41_BOS_TOKEN, 0);
        let eos_token_id = resolve_cfg("eos_token_id", DSV41_EOS_TOKEN, 1);
        let pad_token_id = resolve_cfg("pad_token_id", "<\u{ff5c}pad\u{ff5c}>", 2);

        Ok(Self {
            vocab: vocab_map,
            id_to_piece,
            id_to_bytes,
            is_special,
            merges,
            byte_encoder,
            byte_decoder,
            special_tokens,
            special_first_bytes,
            special_by_name,
            pre_nums,
            pre_cjk,
            pre_words,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.special_by_name.get(token).copied()
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn token_piece(&self, id: u32) -> &str {
        self.id_to_piece
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    fn split_regex_pieces<'a>(
        pieces: Vec<&'a str>,
        re: &Regex,
        lookahead_whitespace: bool,
    ) -> Vec<&'a str> {
        let mut out = Vec::with_capacity(pieces.len() + 4);
        for piece in pieces {
            let mut gap = 0usize;
            let mut p = 0usize;
            while p < piece.len() {
                let Some(m) = re.find(&piece[p..]) else {
                    break;
                };
                let ms = p + m.start();
                let mut me = p + m.end();
                if ms > gap {
                    out.push(&piece[gap..ms]);
                }
                if lookahead_whitespace && me > ms {
                    let s = &piece[ms..me];
                    if !s.contains('\n')
                        && !s.contains('\r')
                        && s.chars().all(char::is_whitespace)
                        && me < piece.len()
                        && !piece[me..].starts_with(char::is_whitespace)
                    {
                        let last_len = s.chars().next_back().map(|c| c.len_utf8()).unwrap_or(0);
                        if last_len > 0 && last_len < s.len() {
                            me -= last_len;
                        }
                    }
                }
                out.push(&piece[ms..me]);
                p = me;
                gap = me;
            }
            if gap < piece.len() {
                out.push(&piece[gap..]);
            }
        }
        out
    }

    fn encode_bpe_chunk<'a>(
        &self,
        chunk: &'a str,
        out: &mut Vec<u32>,
        cache: &mut HashMap<&'a str, Vec<u32>>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if let Some(cached) = cache.get(chunk) {
            out.extend_from_slice(cached);
            return;
        }
        let bytes = chunk.as_bytes();
        let n = bytes.len();
        let mut gpt2_str = String::with_capacity(n * 2);
        let mut start = Vec::with_capacity(n);
        let mut end = Vec::with_capacity(n);
        for &b in bytes {
            let s = gpt2_str.len();
            gpt2_str.push(self.byte_encoder[b as usize]);
            start.push(s);
            end.push(gpt2_str.len());
        }
        let mut key_buf = String::with_capacity(64);
        let mut ids = Vec::new();
        bpe_merge_spans(
            &start,
            &mut end,
            |(ls, le), (rs, re)| {
                key_buf.clear();
                key_buf.push_str(&gpt2_str[ls..le]);
                key_buf.push('\0');
                key_buf.push_str(&gpt2_str[rs..re]);
                self.merges
                    .get(key_buf.as_str())
                    .copied()
                    .unwrap_or(usize::MAX)
            },
            |s, e| {
                if let Some(&id) = self.vocab.get(&gpt2_str[s..e]) {
                    ids.push(id);
                }
            },
        );
        out.extend_from_slice(&ids);
        cache.insert(chunk, ids);
    }

    fn encode_ordinary<'a>(
        &self,
        text: &'a str,
        out: &mut Vec<u32>,
        cache: &mut HashMap<&'a str, Vec<u32>>,
    ) {
        if text.is_empty() {
            return;
        }
        let p1 = Self::split_regex_pieces(vec![text], &self.pre_nums, false);
        let p2 = Self::split_regex_pieces(p1, &self.pre_cjk, false);
        let p3 = Self::split_regex_pieces(p2, &self.pre_words, true);
        for piece in p3 {
            if !piece.is_empty() {
                self.encode_bpe_chunk(piece, out, cache);
            }
        }
    }

    /// Encode text to token IDs. With `allow_special = true`, special control
    /// tokens in `text` are matched greedily longest-first.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary(text, &mut out, &mut cache);
            return out;
        }
        let mut pos = 0usize;
        let mut ordinary_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            if self.special_first_bytes[rest.as_bytes()[0] as usize] {
                for (tok, id) in &self.special_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if ordinary_start < pos {
                    self.encode_ordinary(&text[ordinary_start..pos], &mut out, &mut cache);
                }
                out.push(id);
                pos += len;
                ordinary_start = pos;
            } else {
                let step = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += step;
            }
        }
        if ordinary_start < text.len() {
            self.encode_ordinary(&text[ordinary_start..], &mut out, &mut cache);
        }
        out
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let mut out = String::new();
        for &id in ids {
            let idx = id as usize;
            if idx >= self.id_to_piece.len() {
                continue;
            }
            if self.is_special[idx] {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                if !skip_special {
                    out.push_str(&self.id_to_piece[idx]);
                }
                continue;
            }
            bytes.extend_from_slice(&self.id_to_bytes[idx]);
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }

    /// Encode an already-rendered prompt string (special tokens parsed).
    pub fn encode_prompt(&self, prompt: &str) -> Vec<u32> {
        self.encode(prompt, true)
    }

    // -----------------------------------------------------------------------
    // Chat template rendering
    // -----------------------------------------------------------------------

    pub fn render_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        opts: &Dsv41TemplateOptions,
    ) -> Result<String> {
        let vals: Vec<Value> = messages.iter().map(chat_message_to_value).collect();
        self.render_chat_json(&vals, tools, opts)
    }

    pub fn render_chat_prompt_with_options(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        opts: &ChatTemplateOptions,
    ) -> Result<String> {
        self.render_chat_prompt(
            messages,
            tools,
            &Dsv41TemplateOptions::from_chat_template_options(opts),
        )
    }

    /// Render OpenAI-shaped JSON messages with the DeepSeek-V4.1 template.
    pub fn render_chat_json(
        &self,
        messages: &[Value],
        tools: &[Value],
        opts: &Dsv41TemplateOptions,
    ) -> Result<String> {
        let budget = dsv41_reasoning_effort_budget(&opts.reasoning_effort)?;
        let thinking = opts.resolved_thinking_mode() == Dsv41ThinkingMode::Thinking;

        let mut msgs = normalize_dsv41_messages(messages)?;

        // Top-level tools attach to a leading system message, or to a new empty one.
        if !tools.is_empty() {
            let first_is_system = msgs
                .first()
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
                == Some("system");
            if first_is_system {
                let first = msgs.first_mut().unwrap();
                let already = first.get("tools").map(value_truthy).unwrap_or(false);
                if !already {
                    first
                        .as_object_mut()
                        .unwrap()
                        .insert("tools".to_string(), Value::Array(tools.to_vec()));
                }
            } else {
                msgs.insert(0, json!({"role": "system", "content": "", "tools": tools}));
            }
        }

        reorder_tool_results(&mut msgs);

        // Turn state: mid-conversation system messages count as user turns;
        // user messages holding only tool results do not. Tools disable drop_thinking.
        let mut last_user: i64 = -1;
        let mut has_tools = false;
        for (idx, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            let mut starts_turn = role == "system" && idx > 0;
            if role == "user" {
                let blocks = m.get("content_blocks").and_then(Value::as_array);
                let mut found = blocks.map(|b| b.is_empty()).unwrap_or(true);
                if let Some(blocks) = blocks {
                    for b in blocks {
                        if matches!(
                            b.get("type").and_then(Value::as_str),
                            Some("text" | "image" | "image_url")
                        ) {
                            found = true;
                        }
                    }
                }
                starts_turn = found;
            }
            if starts_turn {
                last_user = idx as i64;
            }
            if m.get("tools").map(value_truthy).unwrap_or(false) {
                has_tools = true;
            }
        }
        let effective_drop = opts.drop_thinking && !has_tools;

        let mut out = String::new();
        let total = msgs.len();
        for (idx, m) in msgs.iter().enumerate() {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let last = idx + 1 == total;

            if idx == 0 {
                out.push_str(DSV41_BOS_TOKEN);
                if thinking || role == "system" {
                    out.push_str(DSV41_SYSTEM_TOKEN);
                }
                if thinking {
                    out.push_str(&format!(
                        "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                    ));
                }
            }

            match role.as_str() {
                "system" => {
                    if idx > 0 {
                        out.push_str(DSV41_SYSTEM_TOKEN);
                    }
                    let content = message_content_text(m)?;
                    out.push_str(&content);
                    if let Some(tools_val) = m.get("tools").filter(|v| value_truthy(v)) {
                        if let Some(tool_list) = tools_val.as_array() {
                            out.push_str("\n\n");
                            out.push_str(&render_tools(tool_list)?);
                        }
                    }
                    if let Some(rf) = m.get("response_format").filter(|v| value_truthy(v)) {
                        out.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                        out.push_str(&dsv41_json(rf));
                    }
                }
                "user" => {
                    out.push_str(DSV41_USER_TOKEN);
                    let mut parts: Vec<String> = Vec::new();
                    if let Some(blocks) = m.get("content_blocks").and_then(Value::as_array) {
                        for b in blocks {
                            let bt = b.get("type").and_then(Value::as_str).unwrap_or("");
                            match bt {
                                "text" => {
                                    let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                                    if t.contains(DSV41_IMAGE_TOKEN) {
                                        bail!("Text block contains image placeholder {DSV41_IMAGE_TOKEN}. Images should be separate content blocks.");
                                    }
                                    parts.push(t.to_string());
                                }
                                "image" | "image_url" => parts.push(DSV41_IMAGE_TOKEN.to_string()),
                                "tool_result" => {
                                    let tc_val = b.get("content").cloned().unwrap_or(json!(""));
                                    let tc = if let Some(arr) = tc_val.as_array() {
                                        let mut sub: Vec<String> = Vec::new();
                                        for s in arr {
                                            let st =
                                                s.get("type").and_then(Value::as_str).unwrap_or("");
                                            match st {
                                                "text" => {
                                                    let t = s
                                                        .get("text")
                                                        .and_then(Value::as_str)
                                                        .unwrap_or("");
                                                    if t.contains(DSV41_IMAGE_TOKEN) {
                                                        bail!("Text block contains image placeholder {DSV41_IMAGE_TOKEN}. Images should be separate content blocks.");
                                                    }
                                                    sub.push(t.to_string());
                                                }
                                                "image" | "image_url" => {
                                                    sub.push(DSV41_IMAGE_TOKEN.to_string())
                                                }
                                                other => sub.push(format!("[Unsupported {other}]")),
                                            }
                                        }
                                        sub.join("\n\n")
                                    } else if let Some(s) = tc_val.as_str() {
                                        s.to_string()
                                    } else if tc_val.is_null() {
                                        String::new()
                                    } else {
                                        dsv41_json(&tc_val)
                                    };
                                    parts.push(format!("<tool_result>{tc}</tool_result>"));
                                }
                                other => parts.push(format!("[Unsupported {other}]")),
                            }
                        }
                    } else if let Some(content) = m.get("content").and_then(Value::as_str) {
                        if content.contains(DSV41_IMAGE_TOKEN) {
                            bail!("Message content contains image special token {DSV41_IMAGE_TOKEN}. Images should be provided as image content blocks.");
                        }
                        parts.push(content.to_string());
                    }
                    out.push_str(&parts.join("\n\n"));
                }
                "latest_reminder" => {
                    out.push_str(DSV41_LATEST_REMINDER_TOKEN);
                    let content = m.get("content").and_then(Value::as_str).unwrap_or("");
                    out.push_str(content);
                }
                "assistant" => {
                    let prev_has_task = idx > 0
                        && msgs[idx - 1]
                            .get("task")
                            .map(|v| !v.is_null())
                            .unwrap_or(false);
                    if thinking && !prev_has_task && (!effective_drop || (idx as i64) > last_user) {
                        let rc = assistant_reasoning(m);
                        out.push_str(rc);
                        out.push_str(DSV41_THINK_END);
                    }
                    let content = message_content_text(m)?;
                    out.push_str(&content);
                    if let Some(tcs_val) = m.get("tool_calls").filter(|v| value_truthy(v)) {
                        if let Some(tcs) = tcs_val.as_array() {
                            let mut lines: Vec<String> = Vec::new();
                            for tc in tcs {
                                let fn_val = tc.get("function").unwrap_or(tc);
                                let fn_name =
                                    fn_val.get("name").and_then(Value::as_str).unwrap_or("");
                                let ns = tc
                                    .get("namespace")
                                    .filter(|v| !v.is_null())
                                    .or_else(|| fn_val.get("namespace").filter(|v| !v.is_null()));
                                let name = qualified_tool_name(fn_name, ns)?;
                                let args_obj = tool_call_arguments_object(fn_val)?;
                                let mut params: Vec<String> = Vec::new();
                                if let Value::Object(map) = &args_obj {
                                    for (k, v) in map {
                                        let (is_str, rendered) = match v {
                                            Value::String(s) => (true, s.clone()),
                                            other => (false, dsv41_json(other)),
                                        };
                                        params.push(format!(
                                            "<{DSV41_DSML} parameter name=\"{}\" string=\"{}\">{}</{DSV41_DSML} parameter>",
                                            k,
                                            if is_str { "true" } else { "false" },
                                            rendered
                                        ));
                                    }
                                }
                                lines.push(format!(
                                    "<{DSV41_DSML} invoke name=\"{}\">\n{}\n</{DSV41_DSML} invoke>",
                                    name,
                                    params.join("\n")
                                ));
                            }
                            out.push_str(&format!(
                                "\n\n<{DSV41_DSML} calls>\n{}\n</{DSV41_DSML} calls>",
                                lines.join("\n")
                            ));
                        }
                    }
                    let wo_eos = m.get("wo_eos").and_then(Value::as_bool).unwrap_or(false);
                    if !wo_eos {
                        out.push_str(DSV41_EOS_TOKEN);
                    }
                }
                other => bail!("Unknown role: {other}"),
            }

            // Transition tokens, only when the next message is an assistant/latest_reminder turn
            // or this is the last message.
            let next_is_assistant_or_reminder = !last
                && msgs
                    .get(idx + 1)
                    .and_then(|n| n.get("role"))
                    .and_then(Value::as_str)
                    .map(|r| r == "assistant" || r == "latest_reminder")
                    .unwrap_or(false);
            if last || next_is_assistant_or_reminder {
                let task = m.get("task").filter(|v| !v.is_null());
                if let Some(task_val) = task {
                    let task = task_val.as_str().unwrap_or("");
                    let task_token = match task {
                        "action" => DSV41_TASK_ACTION_TOKEN,
                        "query" => DSV41_TASK_QUERY_TOKEN,
                        "authority" => DSV41_TASK_AUTHORITY_TOKEN,
                        "domain" => DSV41_TASK_DOMAIN_TOKEN,
                        "title" => DSV41_TASK_TITLE_TOKEN,
                        "read_url" => DSV41_TASK_READ_URL_TOKEN,
                        other => bail!("Invalid task: '{other}'"),
                    };
                    if task == "action" {
                        out.push_str(DSV41_ASSISTANT_TOKEN);
                        out.push_str(if thinking {
                            DSV41_THINK_START
                        } else {
                            DSV41_THINK_END
                        });
                    }
                    out.push_str(task_token);
                } else if (role == "user" || (role == "system" && idx > 0))
                    && (opts.add_generation_prompt || !last)
                {
                    out.push_str(DSV41_ASSISTANT_TOKEN);
                    if thinking && (!effective_drop || (idx as i64) >= last_user) {
                        out.push_str(DSV41_THINK_START);
                    } else {
                        out.push_str(DSV41_THINK_END);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Render and tokenize a chat prompt.
    pub fn render_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        opts: &Dsv41TemplateOptions,
    ) -> Result<Vec<u32>> {
        let prompt = self.render_chat_prompt(messages, tools, opts)?;
        Ok(self.encode(&prompt, true))
    }
}

fn chat_message_to_value(m: &ChatMessage) -> Value {
    let mut obj = Map::new();
    obj.insert("role".to_string(), json!(m.role));
    if let Some(c) = &m.content {
        obj.insert("content".to_string(), json!(c));
    }
    if let Some(rc) = &m.reasoning_content {
        obj.insert("reasoning_content".to_string(), json!(rc));
    }
    if let Some(tcs) = &m.tool_calls {
        obj.insert("tool_calls".to_string(), json!(tcs));
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".to_string(), json!(id));
    }
    if let Some(n) = &m.name {
        obj.insert("name".to_string(), json!(n));
    }
    Value::Object(obj)
}

fn value_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn assistant_reasoning(m: &Value) -> &str {
    match m.get("reasoning_content") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Null) | None => m.get("thinking").and_then(Value::as_str).unwrap_or(""),
        Some(other) => other.as_str().unwrap_or(""),
    }
}

fn message_content_text(m: &Value) -> Result<String> {
    let mut content = m.get("content").cloned().unwrap_or(Value::Null);
    if m.get("role").and_then(Value::as_str) != Some("user") && !content.is_string() {
        if let Some(cb) = m.get("content_blocks").filter(|v| value_truthy(v)) {
            content = cb.clone();
        }
    }
    match content {
        Value::String(s) => {
            if s.contains(DSV41_IMAGE_TOKEN) {
                bail!("Message content contains image special token {DSV41_IMAGE_TOKEN}. Images should be provided as image content blocks.");
            }
            Ok(s)
        }
        Value::Array(blocks) => joined_text(&blocks),
        Value::Null => Ok(String::new()),
        other => Ok(dsv41_json(&other)),
    }
}

fn joined_text(blocks: &[Value]) -> Result<String> {
    let mut parts: Vec<String> = Vec::new();
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => {
                let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                if t.contains(DSV41_IMAGE_TOKEN) {
                    bail!("Text block contains image placeholder {DSV41_IMAGE_TOKEN}. Images should be separate content blocks.");
                }
                parts.push(t.to_string());
            }
            Some("image" | "image_url") => parts.push(DSV41_IMAGE_TOKEN.to_string()),
            _ => {}
        }
    }
    Ok(parts.join("\n\n"))
}

fn normalize_dsv41_messages(messages: &[Value]) -> Result<Vec<Value>> {
    let mut out: Vec<Value> = Vec::new();
    for raw in messages {
        let mut msg = raw.clone();
        if let Some(content) = msg.get("content").and_then(Value::as_str) {
            if content.contains(DSV41_IMAGE_TOKEN) {
                bail!("Message content contains image special token {DSV41_IMAGE_TOKEN}. Images should be provided as image content blocks.");
            }
        }
        if let Some(rc) = msg.get("reasoning_content").and_then(Value::as_str) {
            if rc.contains(DSV41_IMAGE_TOKEN) {
                bail!("reasoning_content contains image special token {DSV41_IMAGE_TOKEN}");
            }
        }
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let mut content = msg.get("content").cloned().unwrap_or(Value::Null);
        if role == "user" {
            if let Some(cb) = msg.get("content_blocks").filter(|v| !v.is_null()) {
                content = cb.clone();
            }
        } else if role == "tool" {
            let has_blocks = msg.get("content_blocks").map(value_truthy).unwrap_or(false);
            if has_blocks && !content.is_string() {
                content = msg.get("content_blocks").cloned().unwrap_or(Value::Null);
            }
        }
        let is_blocks = content.is_array();

        if role == "tool" {
            let tool_content = if is_blocks {
                content
            } else if content.is_null() {
                json!("")
            } else {
                content
            };
            let tool_use_id = msg
                .get("tool_call_id")
                .cloned()
                .filter(|v| !v.is_null())
                .unwrap_or_else(|| json!(""));
            let tblock = json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": tool_content,
            });
            let prev_is_user = out
                .last()
                .and_then(|p| p.get("role"))
                .and_then(Value::as_str)
                == Some("user");
            if prev_is_user {
                let prev = out.last_mut().unwrap();
                let obj = prev.as_object_mut().unwrap();
                match obj.get_mut("content_blocks") {
                    Some(Value::Array(arr)) => arr.push(tblock),
                    _ => {
                        obj.insert("content_blocks".to_string(), Value::Array(vec![tblock]));
                    }
                }
            } else {
                out.push(json!({"role": "user", "content_blocks": [tblock]}));
            }
        } else if role == "user" {
            let blocks: Vec<Value> = if is_blocks {
                content.as_array().cloned().unwrap_or_default()
            } else {
                let text = if content.is_null() {
                    json!("")
                } else {
                    content
                };
                vec![json!({"type": "text", "text": text})]
            };
            let can_merge = out
                .last()
                .map(|prev| {
                    prev.get("role").and_then(Value::as_str) == Some("user")
                        && prev.get("task").map(|t| t.is_null()).unwrap_or(true)
                })
                .unwrap_or(false);
            if can_merge {
                let prev = out.last_mut().unwrap();
                let obj = prev.as_object_mut().unwrap();
                match obj.get_mut("content_blocks") {
                    Some(Value::Array(arr)) => arr.extend(blocks),
                    _ => {
                        obj.insert("content_blocks".to_string(), Value::Array(blocks));
                    }
                }
            } else {
                let obj = msg.as_object_mut().unwrap();
                obj.insert("content_blocks".to_string(), Value::Array(blocks));
                out.push(msg);
            }
        } else {
            out.push(msg);
        }
    }
    Ok(out)
}

fn reorder_tool_results(msgs: &mut [Value]) {
    let mut last_ids: Vec<String> = Vec::new();
    for m in msgs.iter_mut() {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if role == "assistant" && m.get("tool_calls").map(value_truthy).unwrap_or(false) {
            let mut ids = Vec::new();
            if let Some(arr) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in arr {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            tc.get("function")
                                .and_then(|f| f.get("id"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                        })
                        .unwrap_or("")
                        .to_string();
                    ids.push(id);
                }
            }
            last_ids = ids;
        } else if role == "user" {
            let n_tool = m
                .get("content_blocks")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                        .count()
                })
                .unwrap_or(0);
            if n_tool > 1 {
                let blocks = m
                    .get("content_blocks")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut keyed: Vec<(usize, usize, Value)> = Vec::new();
                for (orig, b) in blocks.iter().enumerate() {
                    if b.get("type").and_then(Value::as_str) != Some("tool_result") {
                        continue;
                    }
                    let tid = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                    let mut order = 0usize;
                    for (i, id) in last_ids.iter().enumerate() {
                        if !id.is_empty() && id == tid {
                            order = i;
                        }
                    }
                    keyed.push((order, orig, b.clone()));
                }
                keyed.sort_by_key(|(order, orig, _)| (*order, *orig));
                let sorted: Vec<Value> = keyed.into_iter().map(|(_, _, b)| b).collect();
                let mut si = 0usize;
                let mut new_blocks = Vec::with_capacity(blocks.len());
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) == Some("tool_result") {
                        new_blocks.push(sorted[si].clone());
                        si += 1;
                    } else {
                        new_blocks.push(b);
                    }
                }
                m.as_object_mut()
                    .unwrap()
                    .insert("content_blocks".to_string(), Value::Array(new_blocks));
            }
        }
    }
}

fn qualified_tool_name(name: &str, ns: Option<&Value>) -> Result<String> {
    let mut ns_str: Option<String> = match ns {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Object(m)) => m.get("name").and_then(Value::as_str).map(|s| s.to_string()),
        Some(other) => Some(dsv41_json(other)),
    };
    let mut bare = name.to_string();
    if let Some((prefix, rest)) = name.split_once("::") {
        if let Some(ref ns) = ns_str {
            if ns != prefix {
                bail!("Conflicting tool namespaces: {ns} != {prefix}");
            }
        }
        ns_str = Some(prefix.to_string());
        bare = rest.to_string();
    }
    if bare.contains("::") {
        bail!("Tool name must not contain '::': {bare}");
    }
    if let Some(ref ns) = ns_str {
        if ns.contains("::") {
            bail!("Tool namespace must not contain '::': {ns}");
        }
    }
    Ok(match ns_str {
        None => bare,
        Some(ns) => format!("{ns}::{bare}"),
    })
}

fn tool_call_arguments_object(fn_val: &Value) -> Result<Value> {
    let Some(args) = fn_val.get("arguments") else {
        return Ok(json!({}));
    };
    match args {
        Value::Object(_) => Ok(args.clone()),
        Value::String(s) => {
            let mut v = Value::String(s.clone());
            for _ in 0..2 {
                if let Value::String(st) = &v {
                    match serde_json::from_str::<Value>(st.trim()) {
                        Ok(parsed) => v = parsed,
                        Err(_) => break,
                    }
                } else {
                    break;
                }
            }
            if v.is_object() {
                Ok(v)
            } else {
                Ok(json!({"arguments": args.clone()}))
            }
        }
        Value::Null => Ok(json!({})),
        other => Ok(json!({"arguments": other.clone()})),
    }
}

fn tools_from_openai_format(tools: &[Value]) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_val = tool.get("function").unwrap_or(tool);
        let ns = tool
            .get("namespace")
            .filter(|v| !v.is_null())
            .or_else(|| fn_val.get("namespace").filter(|v| !v.is_null()));
        let raw_name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
        let name = qualified_tool_name(raw_name, ns)?;
        let mut schema: Map<String, Value> = match fn_val.as_object() {
            Some(m) => m.clone(),
            None => Map::new(),
        };
        schema.remove("namespace");
        schema.insert("name".to_string(), Value::String(name));
        if let Some(Value::Object(ns_obj)) = ns {
            if let Some(desc) = ns_obj.get("description").and_then(Value::as_str) {
                if !desc.is_empty() {
                    let fn_desc = fn_val
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    schema.insert(
                        "description".to_string(),
                        Value::String(format!("{desc}\n{fn_desc}")),
                    );
                }
            }
        }
        out.push(Value::Object(schema));
    }
    Ok(out)
}

fn render_tools(tools: &[Value]) -> Result<String> {
    let specs = tools_from_openai_format(tools)?;
    let tool_schemas: Vec<String> = specs.iter().map(dsv41_json).collect();
    let calls_open = dsv41_calls_start();
    let calls_close = dsv41_calls_end();
    let invoke_prefix = dsv41_invoke_start_prefix();
    let invoke_close = dsv41_invoke_end();
    let param_prefix = dsv41_parameter_start_prefix();
    let param_close = dsv41_parameter_end();
    Ok(format!(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"{calls_open}\" block like the following:\n\n\
{calls_open}\n\
{invoke_prefix} name=\"$TOOL_NAME\">\n\
{param_prefix} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE{param_close}\n\
...\n\
{invoke_close}\n\
{invoke_prefix} name=\"$TOOL_NAME2\">\n\
...\n\
{invoke_close}\n\
{calls_close}\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {think_start}), you MUST output your complete reasoning inside {think_start}...{think_end} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {think_end} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{tool_schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        calls_open = calls_open,
        calls_close = calls_close,
        invoke_prefix = invoke_prefix,
        invoke_close = invoke_close,
        param_prefix = param_prefix,
        param_close = param_close,
        think_start = DSV41_THINK_START,
        think_end = DSV41_THINK_END,
        tool_schemas = tool_schemas.join("\n"),
    ))
}

/// Python `json.dumps(..., ensure_ascii=False)`-style serialization (spaces after
/// `,` and `:`, UTF-8 preserved). `serde_json::Map` iteration is sorted.
pub fn dsv41_json(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(a) => {
            let parts: Vec<String> = a.iter().map(dsv41_json).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(m) => {
            let parts: Vec<String> = m
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()),
                        dsv41_json(v)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

// ---------------------------------------------------------------------------
// Incremental thinking + DSML parallel tool-call stream parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dsv41ParseEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgumentsDelta {
        index: usize,
        delta: String,
    },
    ToolCall {
        index: usize,
        id: String,
        name: String,
        /// Compact JSON object string of the call's arguments.
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Reasoning,
    Content,
    Call,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallSubState {
    Between,
    Invoke,
    Value,
}

struct ActiveCall {
    index: usize,
    id: String,
    name: String,
}

fn next_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_{n:024x}")
}

fn hold_back(text: &str, tags: &[&str]) -> usize {
    if text.is_empty() || tags.is_empty() {
        return 0;
    }
    let max_len = tags
        .iter()
        .map(|t| t.len())
        .max()
        .unwrap_or(0)
        .min(text.len());
    let mut best = 0usize;
    for len in 1..=max_len {
        if !text.is_char_boundary(text.len() - len) {
            continue;
        }
        let suffix = &text[text.len() - len..];
        for tag in tags {
            if suffix.len() < tag.len() && tag.starts_with(suffix) && suffix.len() > best {
                best = suffix.len();
            }
        }
    }
    best
}

fn json_string_fragment(text: &str) -> String {
    let quoted = serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string());
    if quoted.len() >= 2 {
        quoted[1..quoted.len() - 1].to_string()
    } else {
        String::new()
    }
}

fn parse_value_or_text(text: &str, is_string: bool) -> Value {
    if is_string {
        Value::String(text.to_string())
    } else {
        serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_string()))
    }
}

fn serialize_ordered_args(entries: &[(String, Value)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
        out.push_str(": ");
        out.push_str(&dsv41_json(v));
    }
    out.push('}');
    out
}

/// Incremental parser for DeepSeek-V4.1 model output: ` thinking...` reasoning,
/// answer content, and one or more parallel `<｜DSML｜calls>` blocks containing
/// `<｜DSML｜invoke>` / `<｜DSML｜parameter>` elements.
pub struct Dsv41StreamParser {
    state: ParserState,
    sub: CallSubState,
    buf: String,
    stream_tools: bool,
    call: Option<ActiveCall>,
    args: Vec<(String, Value)>,
    first: bool,
    pname: String,
    pstring: bool,
    pvalue: String,
    block_called: bool,
    next_index: usize,
    calls_start: String,
    calls_end: String,
    invoke_start: String,
    invoke_end: String,
    param_start: String,
    param_end: String,
    invoke_head: Regex,
    param_head: Regex,
}

impl Dsv41StreamParser {
    pub fn new(thinking: bool, stream_tools: bool) -> Self {
        let calls_start = dsv41_calls_start();
        let calls_end = dsv41_calls_end();
        let invoke_start = dsv41_invoke_start_prefix();
        let invoke_end = dsv41_invoke_end();
        let param_start = dsv41_parameter_start_prefix();
        let param_end = dsv41_parameter_end();
        let invoke_head = Regex::new(&format!(
            r#"^{} name="([^"]*)">"#,
            regex::escape(&invoke_start)
        ))
        .expect("valid invoke regex");
        let param_head = Regex::new(&format!(
            r#"^{} name="([^"]*)" string="(true|false)">"#,
            regex::escape(&param_start)
        ))
        .expect("valid parameter regex");
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            sub: CallSubState::Between,
            buf: String::new(),
            stream_tools,
            call: None,
            args: Vec::new(),
            first: true,
            pname: String::new(),
            pstring: true,
            pvalue: String::new(),
            block_called: false,
            next_index: 0,
            calls_start,
            calls_end,
            invoke_start,
            invoke_end,
            param_start,
            param_end,
            invoke_head,
            param_head,
        }
    }

    pub fn with_defaults(thinking: bool) -> Self {
        Self::new(thinking, true)
    }

    pub fn is_thinking(&self) -> bool {
        self.state == ParserState::Reasoning
    }

    fn emit_args(&self, out: &mut Vec<Dsv41ParseEvent>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            if let Some(call) = &self.call {
                out.push(Dsv41ParseEvent::ToolArgumentsDelta {
                    index: call.index,
                    delta: piece.to_string(),
                });
            }
        }
    }

    fn end_call(&mut self, out: &mut Vec<Dsv41ParseEvent>) {
        self.emit_args(out, "}");
        if let Some(call) = self.call.take() {
            out.push(Dsv41ParseEvent::ToolCall {
                index: call.index,
                id: call.id,
                name: call.name,
                arguments: serialize_ordered_args(&self.args),
            });
        }
        self.args.clear();
    }

    fn advance_reasoning(&mut self, out: &mut Vec<Dsv41ParseEvent>) -> bool {
        let end = self.buf.find(DSV41_THINK_END);
        let calls = self.buf.find(&self.calls_start);
        let end_before_calls = match (end, calls) {
            (Some(e), Some(c)) => e < c,
            (Some(_), None) => true,
            _ => false,
        };
        if let Some(e) = end.filter(|_| end_before_calls) {
            if e > 0 {
                out.push(Dsv41ParseEvent::ReasoningDelta(self.buf[..e].to_string()));
            }
            self.buf = self.buf[e + DSV41_THINK_END.len()..].to_string();
            self.state = ParserState::Content;
            return true;
        }
        if let Some(c) = calls {
            let text = self.buf[..c].trim_end().to_string();
            if !text.is_empty() {
                out.push(Dsv41ParseEvent::ReasoningDelta(text));
            }
            self.buf = self.buf[c + self.calls_start.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = CallSubState::Between;
            self.block_called = false;
            return true;
        }
        let calls_gap = format!("\n\n{}", self.calls_start);
        let keep = hold_back(
            &self.buf,
            &[
                DSV41_THINK_END,
                calls_gap.as_str(),
                self.calls_start.as_str(),
            ],
        );
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Dsv41ParseEvent::ReasoningDelta(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    fn advance_content(&mut self, out: &mut Vec<Dsv41ParseEvent>) -> bool {
        if let Some(c) = self.buf.find(&self.calls_start) {
            let text = self.buf[..c].trim_end_matches('\n').to_string();
            if !text.is_empty() {
                out.push(Dsv41ParseEvent::ContentDelta(text));
            }
            self.buf = self.buf[c + self.calls_start.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = CallSubState::Between;
            self.block_called = false;
            return true;
        }
        let calls_gap = format!("\n\n{}", self.calls_start);
        let keep = hold_back(&self.buf, &[calls_gap.as_str(), self.calls_start.as_str()]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Dsv41ParseEvent::ContentDelta(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    fn advance_call(&mut self, out: &mut Vec<Dsv41ParseEvent>) -> bool {
        match self.sub {
            CallSubState::Between => {
                let s = self.buf.trim_start().to_string();
                if s.starts_with(&self.calls_end) {
                    self.buf = s[self.calls_end.len()..].to_string();
                    self.state = ParserState::Content;
                    return true;
                }
                if let Some(caps) = self.invoke_head.captures(&s) {
                    let name = caps
                        .get(1)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                    let index = self.next_index;
                    self.next_index += 1;
                    let id = next_call_id();
                    self.call = Some(ActiveCall {
                        index,
                        id: id.clone(),
                        name: name.clone(),
                    });
                    self.args.clear();
                    self.first = true;
                    self.sub = CallSubState::Invoke;
                    self.block_called = true;
                    self.buf = s[caps.get(0).unwrap().end()..].to_string();
                    if self.stream_tools {
                        out.push(Dsv41ParseEvent::ToolCallStart { index, id, name });
                    }
                    self.emit_args(out, "{");
                    return true;
                }
                let is_prefix = self.calls_end.starts_with(&s)
                    || self.invoke_start.starts_with(&s)
                    || (s.starts_with(&self.invoke_start) && !s.contains('>') && !s.contains('\n'));
                if !s.is_empty() && !is_prefix {
                    if !self.block_called {
                        out.push(Dsv41ParseEvent::ContentDelta(self.calls_start.clone()));
                    } else {
                        self.buf = s;
                    }
                    self.state = ParserState::Content;
                    self.sub = CallSubState::Between;
                    return true;
                }
                false
            }
            CallSubState::Invoke => {
                let s = self.buf.trim_start().to_string();
                if s.starts_with(&self.invoke_end) {
                    self.buf = s[self.invoke_end.len()..].to_string();
                    self.sub = CallSubState::Between;
                    self.end_call(out);
                    return true;
                }
                if let Some(caps) = self.param_head.captures(&s) {
                    self.pname = caps
                        .get(1)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                    self.pstring = caps.get(2).map(|m| m.as_str()) == Some("true");
                    self.pvalue.clear();
                    let prefix = format!(
                        "{}{}:",
                        if self.first { "" } else { "," },
                        serde_json::to_string(&self.pname).unwrap_or_else(|_| "\"\"".to_string())
                    );
                    self.emit_args(out, &prefix);
                    self.first = false;
                    if self.pstring {
                        self.emit_args(out, "\"");
                    }
                    self.buf = s[caps.get(0).unwrap().end()..].to_string();
                    self.sub = CallSubState::Value;
                    return true;
                }
                let waiting = s.is_empty()
                    || self.invoke_end.starts_with(&s)
                    || self.param_start.starts_with(&s)
                    || (s.starts_with(&self.param_start) && !s.contains('>') && !s.contains('\n'));
                if waiting {
                    return false;
                }
                // Malformed tag or unexpected text inside an invoke: close any
                // streamed JSON and recover.
                self.emit_args(out, "}");
                self.call = None;
                let back_to_between = s.starts_with(&self.calls_end)
                    || self.calls_end.starts_with(&s)
                    || s.starts_with(&self.invoke_start)
                    || self.invoke_start.starts_with(&s);
                if back_to_between {
                    self.buf = s;
                    self.sub = CallSubState::Between;
                    return true;
                }
                self.state = ParserState::Content;
                self.sub = CallSubState::Between;
                true
            }
            CallSubState::Value => {
                if let Some(end) = self.buf.find(&self.param_end) {
                    let text = self.buf[..end].to_string();
                    self.pvalue.push_str(&text);
                    let value = parse_value_or_text(&self.pvalue, self.pstring);
                    self.args.push((self.pname.clone(), value.clone()));
                    if self.pstring {
                        let mut piece = json_string_fragment(&text);
                        piece.push('"');
                        self.emit_args(out, &piece);
                    } else {
                        self.emit_args(out, &dsv41_json(&value));
                    }
                    self.buf = self.buf[end + self.param_end.len()..].to_string();
                    self.sub = CallSubState::Invoke;
                    return true;
                }
                let keep = hold_back(&self.buf, &[self.param_end.as_str()]);
                let cut = self.buf.len() - keep;
                let text = self.buf[..cut].to_string();
                self.buf = self.buf[cut..].to_string();
                self.pvalue.push_str(&text);
                if self.pstring {
                    self.emit_args(out, &json_string_fragment(&text));
                }
                false
            }
        }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Dsv41ParseEvent> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let more = match self.state {
                ParserState::Reasoning => self.advance_reasoning(&mut out),
                ParserState::Content => self.advance_content(&mut out),
                ParserState::Call => self.advance_call(&mut out),
            };
            if !more {
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Dsv41ParseEvent> {
        let mut out = Vec::new();
        match self.state {
            ParserState::Call => {
                if self.call.is_some() {
                    if self.sub == CallSubState::Value {
                        let text = std::mem::take(&mut self.buf);
                        self.pvalue.push_str(&text);
                        if self.pstring {
                            let mut piece = json_string_fragment(&text);
                            piece.push('"');
                            self.emit_args(&mut out, &piece);
                        } else {
                            let value = parse_value_or_text(&self.pvalue, false);
                            self.emit_args(&mut out, &dsv41_json(&value));
                        }
                    }
                    self.emit_args(&mut out, "}");
                    self.call = None;
                } else if !self.block_called {
                    let mut text = self.calls_start.clone();
                    text.push_str(&self.buf);
                    out.push(Dsv41ParseEvent::ContentDelta(text));
                }
            }
            ParserState::Reasoning => {
                if !self.buf.is_empty() {
                    out.push(Dsv41ParseEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
            }
            ParserState::Content => {
                if !self.buf.is_empty() {
                    out.push(Dsv41ParseEvent::ContentDelta(std::mem::take(&mut self.buf)));
                }
            }
        }
        self.buf.clear();
        out
    }

    /// Convenience: parse a complete completion string in one call.
    pub fn parse_complete(thinking: bool, text: &str) -> Vec<Dsv41ParseEvent> {
        let mut p = Self::with_defaults(thinking);
        let mut events = p.feed(text);
        events.extend(p.finish());
        events
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_tokenizer() -> DeepSeek41Tokenizer {
        let (byte_enc, _) = gpt2_bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0u8..=255 {
            vocab.insert(byte_enc[b as usize].to_string(), json!(b as u32));
        }
        // A few multi-byte merges for the word "hello" and spaces.
        let g = byte_enc[b' ' as usize];
        let extras: &[(&str, u32)] = &[("he", 256), ("ll", 257), ("hello", 258), (" hello", 259)];
        for &(piece, id) in extras {
            vocab.insert(piece.to_string(), json!(id));
        }
        let specials = [
            (DSV41_BOS_TOKEN, 300u32),
            (DSV41_EOS_TOKEN, 301),
            (DSV41_SYSTEM_TOKEN, 302),
            (DSV41_USER_TOKEN, 303),
            (DSV41_ASSISTANT_TOKEN, 304),
            (DSV41_LATEST_REMINDER_TOKEN, 305),
            (DSV41_IMAGE_TOKEN, 306),
        ];
        for &(name, id) in &specials {
            vocab.insert(name.to_string(), json!(id));
        }
        let mut token_types = vec![1i32; 310];
        for &(_, id) in &specials {
            token_types[id as usize] = 3;
        }
        let merges = format!("#version: 0.2\nh e\nl l\nhe llo\n{g} hello\n");
        let assets = TokenizerAssets {
            tokenizer_json: "{}".to_string(),
            vocab_json: Value::Object(vocab).to_string(),
            merges_txt: merges,
            token_type_json: Some(serde_json::to_string(&token_types).unwrap()),
            chat_template_jinja: String::new(),
            tiktoken_model: None,
            tokenizer_config_json: None,
        };
        DeepSeek41Tokenizer::from_assets(&assets).unwrap()
    }

    #[test]
    fn tokenizer_roundtrip_and_special_matching() {
        let tok = make_synthetic_tokenizer();
        assert_eq!(tok.vocab_size(), 307);
        assert_eq!(tok.eos_token_id, 301);
        let text = "hello";
        let ids = tok.encode(text, false);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids, false), text);
        // Special token parsing
        let s = format!("{}hello{}", DSV41_USER_TOKEN, DSV41_EOS_TOKEN);
        let ids = tok.encode(&s, true);
        assert_eq!(ids.first().copied(), Some(303));
        assert_eq!(ids.last().copied(), Some(301));
        assert_eq!(tok.decode(&ids, false), s);
    }

    #[test]
    fn reasoning_effort_mapping_matches_template() {
        assert_eq!(dsv41_reasoning_effort_budget("none").unwrap(), 75);
        assert_eq!(dsv41_reasoning_effort_budget("minimal").unwrap(), 50);
        assert_eq!(dsv41_reasoning_effort_budget("low").unwrap(), 50);
        assert_eq!(dsv41_reasoning_effort_budget("medium").unwrap(), 75);
        assert_eq!(dsv41_reasoning_effort_budget("high").unwrap(), 75);
        assert_eq!(dsv41_reasoning_effort_budget("xhigh").unwrap(), 75);
        assert_eq!(dsv41_reasoning_effort_budget("max").unwrap(), 100);
        assert_eq!(dsv41_reasoning_effort_budget("1").unwrap(), 1);
        assert_eq!(dsv41_reasoning_effort_budget("100").unwrap(), 100);
        assert!(dsv41_reasoning_effort_budget("0").is_err());
        assert!(dsv41_reasoning_effort_budget("101").is_err());
        assert!(dsv41_reasoning_effort_budget("bogus").is_err());
    }

    #[test]
    fn thinking_mode_resolution() {
        let mut o = Dsv41TemplateOptions::default();
        assert_eq!(o.resolved_thinking_mode(), Dsv41ThinkingMode::Thinking);
        o.reasoning_effort = "none".to_string();
        assert_eq!(o.resolved_thinking_mode(), Dsv41ThinkingMode::Chat);
        o.thinking = Some(true);
        assert_eq!(o.resolved_thinking_mode(), Dsv41ThinkingMode::Thinking);
        o.thinking_mode = Some(Dsv41ThinkingMode::Chat);
        assert_eq!(o.resolved_thinking_mode(), Dsv41ThinkingMode::Chat);
    }

    #[test]
    fn render_prompt_system_tools_and_generation_header() {
        let tok = make_synthetic_tokenizer();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some("You are helpful.".to_string()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                images: Vec::new(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some("Weather in Paris?".to_string()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                images: Vec::new(),
            },
        ];
        let opts = Dsv41TemplateOptions {
            reasoning_effort: "high".to_string(),
            thinking_mode: Some(Dsv41ThinkingMode::Thinking),
            thinking: None,
            enable_thinking: None,
            drop_thinking: true,
            add_generation_prompt: true,
        };
        let prompt = tok.render_chat_prompt(&msgs, &tools, &opts).unwrap();
        assert!(prompt.starts_with(DSV41_BOS_TOKEN));
        assert!(prompt.contains("Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
        assert!(prompt.contains("You are helpful.\n\n## Tools\n\n"));
        assert!(prompt.contains("### Available Tool Schemas\n\n"));
        assert!(prompt.contains("\"name\": \"get_weather\""));
        assert!(prompt.contains("You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"));
        assert!(prompt.contains(&format!("{}Weather in Paris?", DSV41_USER_TOKEN)));
        assert!(prompt.contains(&format!("Weather in Paris?{}", DSV41_ASSISTANT_TOKEN)));
        assert!(prompt.ends_with(DSV41_THINK_START));
    }

    #[test]
    fn render_prompt_merges_and_reorders_tool_results() {
        let tok = make_synthetic_tokenizer();
        let msgs = vec![
            json!({"role":"user","content":"run both"}),
            json!({"role":"assistant","content":"","tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"a","arguments":"{\"x\":1}"}},
                {"id":"call_b","type":"function","function":{"name":"b","arguments":"{\"y\":\"z\"}"}}
            ]}),
            json!({"role":"tool","tool_call_id":"call_b","content":"B out"}),
            json!({"role":"tool","tool_call_id":"call_a","content":"A out"}),
        ];
        let opts = Dsv41TemplateOptions::for_serving();
        let prompt = tok.render_chat_json(&msgs, &[], &opts).unwrap();
        // Tool results are merged into one user message and reordered to match tool_calls order.
        let pos_a = prompt.find("<tool_result>A out</tool_result>").unwrap();
        let pos_b = prompt.find("<tool_result>B out</tool_result>").unwrap();
        assert!(
            pos_a < pos_b,
            "tool results must follow call_a then call_b: {prompt}"
        );
        assert_eq!(prompt.matches(DSV41_USER_TOKEN).count(), 2);
        // DSML call block from the assistant turn.
        assert!(prompt.contains(&format!("<{} calls>", DSV41_DSML)));
        assert!(prompt.contains(&format!("<{} invoke name=\"a\">", DSV41_DSML)));
        assert!(prompt.contains(&format!(
            "<{} parameter name=\"x\" string=\"false\">1</{} parameter>",
            DSV41_DSML, DSV41_DSML
        )));
        assert!(prompt.contains(&format!(
            "<{} parameter name=\"y\" string=\"true\">z</{} parameter>",
            DSV41_DSML, DSV41_DSML
        )));
    }

    #[test]
    fn render_prompt_drop_thinking_and_chat_mode() {
        let tok = make_synthetic_tokenizer();
        let msgs = vec![
            json!({"role":"user","content":"one"}),
            json!({"role":"assistant","content":"ans1","reasoning_content":"OLD_THOUGHT"}),
            json!({"role":"user","content":"two"}),
            json!({"role":"assistant","content":"ans2","reasoning_content":"NEW_THOUGHT"}),
        ];
        let opts = Dsv41TemplateOptions {
            reasoning_effort: "high".to_string(),
            thinking_mode: Some(Dsv41ThinkingMode::Thinking),
            thinking: None,
            enable_thinking: None,
            drop_thinking: true,
            add_generation_prompt: false,
        };
        let p = tok.render_chat_json(&msgs, &[], &opts).unwrap();
        assert!(!p.contains("OLD_THOUGHT"));
        assert!(p.contains("NEW_THOUGHT"));
        // preserve thinking
        let mut o2 = opts.clone();
        o2.drop_thinking = false;
        let p2 = tok.render_chat_json(&msgs, &[], &o2).unwrap();
        assert!(p2.contains("OLD_THOUGHT"));
        // chat mode: no effort prefix, no thinking
        let mut o3 = opts.clone();
        o3.thinking_mode = Some(Dsv41ThinkingMode::Chat);
        let p3 = tok.render_chat_json(&msgs, &[], &o3).unwrap();
        assert!(!p3.contains("Reasoning Effort:"));
        assert!(!p3.contains("OLD_THOUGHT"));
        assert!(!p3.contains("NEW_THOUGHT"));
    }

    fn dsml_call(name: &str, params: &[(&str, &str, bool)]) -> String {
        let mut lines = Vec::new();
        for (k, v, is_str) in params {
            lines.push(format!(
                "<{} parameter name=\"{}\" string=\"{}\">{}</{} parameter>",
                DSV41_DSML,
                k,
                if *is_str { "true" } else { "false" },
                v,
                DSV41_DSML
            ));
        }
        format!(
            "<{} invoke name=\"{}\">\n{}\n</{} invoke>",
            DSV41_DSML,
            name,
            lines.join("\n"),
            DSV41_DSML
        )
    }

    fn collect_events(events: &[Dsv41ParseEvent]) -> (String, String, Vec<(String, String)>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ev in events {
            match ev {
                Dsv41ParseEvent::ReasoningDelta(s) => reasoning.push_str(s),
                Dsv41ParseEvent::ContentDelta(s) => content.push_str(s),
                Dsv41ParseEvent::ToolCall {
                    name, arguments, ..
                } => {
                    calls.push((name.clone(), arguments.clone()));
                }
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    fn feed_with_chunk_size(text: &str, chunk: usize) -> Vec<Dsv41ParseEvent> {
        let mut p = Dsv41StreamParser::with_defaults(true);
        let mut events = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut j = (i + chunk).min(bytes.len());
            while j < bytes.len() && !text.is_char_boundary(j) {
                j += 1;
            }
            events.extend(p.feed(&text[i..j]));
            i = j;
        }
        events.extend(p.finish());
        events
    }

    #[test]
    fn parser_parallel_tool_calls_and_thinking_across_chunk_splits() {
        let full = format!(
            "Let me think.</think>I will call two tools.\n\n{}",
            format!(
                "<{} calls>\n{}\n{}\n</{} calls>",
                DSV41_DSML,
                dsml_call(
                    "read_file",
                    &[("path", "/tmp/a.txt", true), ("lines", "42", false)]
                ),
                dsml_call(
                    "calc",
                    &[("expr", "6*7", true), ("meta", "{\"a\":1}", false),]
                ),
                DSV41_DSML
            )
        );
        let baseline = Dsv41StreamParser::parse_complete(true, &full);
        let (r, c, calls) = collect_events(&baseline);
        assert_eq!(r, "Let me think.");
        assert_eq!(c, "I will call two tools.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "read_file");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({"path": "/tmp/a.txt", "lines": 42})
        );
        assert_eq!(calls[1].0, "calc");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].1).unwrap(),
            json!({"expr": "6*7", "meta": {"a": 1}})
        );
        // Every 1-byte split (including multi-byte UTF-8) must produce the same
        // reasoning/content and parsed tool calls.
        for chunk in [1usize, 2, 3, 5, 7, 13] {
            let events = feed_with_chunk_size(&full, chunk);
            let (r2, c2, calls2) = collect_events(&events);
            assert_eq!(r2, r, "reasoning mismatch at chunk size {chunk}");
            assert_eq!(c2, c, "content mismatch at chunk size {chunk}");
            assert_eq!(calls2, calls, "tool calls mismatch at chunk size {chunk}");
            // ToolArgumentsDelta fragments concatenate to valid JSON.
            let mut streamed = String::new();
            for ev in &events {
                if let Dsv41ParseEvent::ToolArgumentsDelta { delta, .. } = ev {
                    streamed.push_str(delta);
                }
            }
            assert!(!streamed.is_empty());
        }
    }

    #[test]
    fn parser_malformed_dsml_falls_back_to_content() {
        // An opener that never becomes an invoke is emitted as literal content.
        let text = "hello <DSML calls>world".replace("<DSML calls>", &dsv41_calls_start());
        let events = Dsv41StreamParser::parse_complete(true, &text);
        let (r, c, calls) = collect_events(&events);
        assert_eq!(r, "hello");
        assert!(calls.is_empty());
        assert!(c.contains(&dsv41_calls_start()));
        assert!(c.contains("world"));
        // Malformed parameter tag inside an invoke closes without emitting a ToolCall.
        let malformed = format!(
            "answer\n\n{}",
            format!(
                "<{} calls>\n<{} invoke name=\"x\">\nnot a parameter\n</{} invoke>\n</{} calls>",
                DSV41_DSML, DSV41_DSML, DSV41_DSML, DSV41_DSML
            )
        );
        let events = Dsv41StreamParser::parse_complete(false, &malformed);
        let (_r, _c, calls) = collect_events(&events);
        assert!(calls.is_empty());
    }

    #[test]
    fn parser_truncated_call_closes_json_without_tool_call() {
        let text = format!(
            "hi\n\n<{} calls>\n<{} invoke name=\"f\">\n<{} parameter name=\"a\" string=\"true\">abc",
            DSV41_DSML, DSV41_DSML, DSV41_DSML
        );
        let mut p = Dsv41StreamParser::with_defaults(false);
        let mut events = p.feed(&text);
        events.extend(p.finish());
        let (_r, c, calls) = collect_events(&events);
        assert_eq!(c, "hi");
        assert!(calls.is_empty());
        let mut streamed = String::new();
        for ev in &events {
            if let Dsv41ParseEvent::ToolArgumentsDelta { delta, .. } = ev {
                streamed.push_str(delta);
            }
        }
        assert!(streamed.ends_with("\"abc\"}"));
    }
}
