//! Native Qwen4 Tiktoken BPE tokenizer (`tiktoken.model` + 276 special/reserved slots = 248,320 vocab)
//! and Qwen4 ChatML / `<think>` / XML tool-call template renderer.
//!
//! Zero external crate dependencies beyond `regex`, `serde_json`, and `anyhow`.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use serde_json::Value;

use crate::tokenizer::{ChatMessage, ChatTemplateOptions};
use crate::traits::TokenizerAssets;

pub struct Qwen4Tokenizer {
    /// Raw byte sequence -> rank (0..248043)
    encoder: HashMap<Vec<u8>, u32>,
    /// Token ID (0..248319) -> raw UTF-8/byte payload (for fast decoding & Byte-Trie KL-Barycenter!)
    id_to_bytes: Vec<Vec<u8>>,
    /// Special tokens sorted longest-first for greedy matching
    special_tokens: Vec<(String, u32)>,
    special_by_name: HashMap<String, u32>,
    /// Pre-tokenizer regex (matching `tokenization_qwen4.py` pat_str; `\s+(?!\S)` handled in post-split)
    pre_regex: Regex,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub im_start_id: u32,
    pub im_end_id: u32,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4 + 1);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            _ => bail!("invalid base64 byte {b}"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

impl Qwen4Tokenizer {
    pub fn from_assets(assets: &TokenizerAssets) -> Result<Self> {
        let tiktoken_src = assets
            .tiktoken_model
            .as_deref()
            .ok_or_else(|| anyhow!("missing tokenizer/tiktoken.model in Qwen4 pack"))?;
        let mut encoder = HashMap::with_capacity(250_000);
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(248_320);

        for line in tiktoken_src.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (b64, rank_str) = line
                .split_once(' ')
                .ok_or_else(|| anyhow!("malformed tiktoken.model line: {line}"))?;
            let rank: u32 = rank_str.parse()?;
            let raw = decode_base64(b64)?;
            let idx = rank as usize;
            if id_to_bytes.len() <= idx {
                id_to_bytes.resize(idx + 1, Vec::new());
            }
            id_to_bytes[idx] = raw.clone();
            encoder.insert(raw, rank);
        }
        let num_base = id_to_bytes.len();
        let final_vocab = num_base + 276;
        id_to_bytes.resize(final_vocab, Vec::new());

        // Parse known special tokens from tokenizer_config.json (`added_tokens_decoder`)
        let mut known_specials: HashMap<u32, String> = HashMap::new();
        if let Some(ref cfg_str) = assets.tokenizer_config_json {
            if let Ok(cfg) = serde_json::from_str::<Value>(cfg_str) {
                if let Some(map) = cfg.get("added_tokens_decoder").and_then(|v| v.as_object()) {
                    for (id_s, val) in map {
                        if let Ok(id) = id_s.parse::<u32>() {
                            if let Some(content) = val.get("content").and_then(|v| v.as_str()) {
                                known_specials.insert(id, content.to_string());
                            }
                        }
                    }
                }
            }
        }

        let mut special_tokens = Vec::with_capacity(276);
        let mut special_by_name = HashMap::with_capacity(276);
        for tid in (num_base as u32)..(final_vocab as u32) {
            let name = known_specials
                .remove(&tid)
                .unwrap_or_else(|| format!("<|reserved_token_{tid}|>"));
            id_to_bytes[tid as usize] = name.as_bytes().to_vec();
            special_by_name.insert(name.clone(), tid);
            special_tokens.push((name, tid));
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // Exact Qwen4 pat_str without lookahead (`\s+(?!\S)` is applied cleanly in `pretokenize_piece`).
        let pre_regex = Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+",
        )?;

        let eos_token_id = special_by_name
            .get("<|im_end|>")
            .copied()
            .unwrap_or(248046);
        let bos_token_id = special_by_name
            .get("<|endoftext|>")
            .copied()
            .unwrap_or(248044);
        let im_start_id = special_by_name
            .get("<|im_start|>")
            .copied()
            .unwrap_or(248045);
        let im_end_id = eos_token_id;
        let think_start_id = special_by_name.get("<think>").copied();
        let think_end_id = special_by_name.get("</think>").copied();

        Ok(Self {
            encoder,
            id_to_bytes,
            special_tokens,
            special_by_name,
            pre_regex,
            bos_token_id,
            eos_token_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.special_by_name.get(name).copied()
    }

    /// Raw byte representation of token `id` (zero-copy, used by UTF-8 Byte-Trie KL-Barycenter!).
    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Byte-pair merge matching tiktoken's exact lowest-rank greedy algorithm.
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if let Some(&rank) = self.encoder.get(piece) {
            out.push(rank);
            return;
        }
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank);
            }
            return;
        }
        // Parts store `(start_byte_index, merge_rank_with_next_part)` (identical to tiktoken Rust core).
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            let r = if i + 2 <= piece.len() {
                self.encoder
                    .get(&piece[i..i + 2])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, r));
        }
        parts.push((piece.len(), u32::MAX));

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for i in 0..parts.len().saturating_sub(2) {
                let r = parts[i].1;
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            // Merge `min_idx` with `min_idx + 1` by removing `min_idx + 1`.
            parts.remove(min_idx + 1);
            // Update rank at `min_idx`
            if min_idx + 2 < parts.len() {
                let slice = &piece[parts[min_idx].0..parts[min_idx + 2].0];
                parts[min_idx].1 = self.encoder.get(slice).copied().unwrap_or(u32::MAX);
            } else {
                parts[min_idx].1 = u32::MAX;
            }
            // Update rank at `min_idx - 1`
            if min_idx > 0 {
                let slice = &piece[parts[min_idx - 1].0..parts[min_idx + 1].0];
                parts[min_idx - 1].1 = self.encoder.get(slice).copied().unwrap_or(u32::MAX);
            }
        }

        for i in 0..parts.len().saturating_sub(1) {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push(rank);
            }
        }
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.pre_regex.find_iter(text) {
            let s = m.as_str();
            let end = m.end();
            // Emulate `\s+(?!\S)` exact tiktoken lookahead when a multi-char whitespace run
            // precedes a non-whitespace character (split off the last whitespace char for the next token).
            let bytes = s.as_bytes();
            if bytes.len() > 1
                && bytes.iter().all(|b| b.is_ascii_whitespace())
                && !bytes.contains(&b'\n')
                && !bytes.contains(&b'\r')
                && end < text.len()
                && !text[end..].starts_with(char::is_whitespace)
            {
                self.byte_pair_encode(&bytes[..bytes.len() - 1], out);
                self.byte_pair_encode(&bytes[bytes.len() - 1..], out);
            } else {
                self.byte_pair_encode(bytes, out);
            }
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special || self.special_tokens.is_empty() {
            self.encode_ordinary(text, &mut out);
            return out;
        }
        let mut pos = 0usize;
        let mut ordinary_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            if rest.as_bytes()[0] == b'<' {
                for (tok, tid) in &self.special_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *tid));
                        break;
                    }
                }
            }
            if let Some((len, tid)) = matched {
                if ordinary_start < pos {
                    self.encode_ordinary(&text[ordinary_start..pos], &mut out);
                }
                out.push(tid);
                pos += len;
                ordinary_start = pos;
            } else {
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if ordinary_start < text.len() {
            self.encode_ordinary(&text[ordinary_start..], &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Render OpenAI-format messages in Qwen4 ChatML format (`<|im_start|>role\n...<|im_end|>\n`).
    pub fn render_chat_prompt(
        &self,
        messages: &[ChatMessage],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut s = String::new();
        for msg in messages {
            s.push_str("<|im_start|>");
            s.push_str(&msg.role);
            s.push('\n');
            if opts.preserve_thinking {
                if let Some(ref rc) = msg.reasoning_content {
                    if !rc.is_empty() {
                        s.push_str("<think>\n");
                        s.push_str(rc);
                        s.push_str("\n</think>\n");
                    }
                }
            }
            if let Some(ref content) = msg.content {
                s.push_str(content);
            }
            if msg.role == "assistant" {
                if let Some(ref tcs) = msg.tool_calls {
                    for tc in tcs {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let fn_name = fn_obj
                            .get("name")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("")
                            .trim();
                        if fn_name.is_empty() {
                            continue;
                        }
                        if !s.ends_with('\n') {
                            s.push('\n');
                        }
                        s.push_str("<tool_call>\n<function=");
                        s.push_str(fn_name);
                        s.push_str(">\n");
                        let args_obj = match fn_obj.get("arguments").or_else(|| fn_obj.get("args")) {
                            Some(serde_json::Value::Object(m)) => Some(m.clone()),
                            Some(serde_json::Value::String(raw)) => {
                                serde_json::from_str::<serde_json::Value>(raw.trim())
                                    .ok()
                                    .and_then(|v| v.as_object().cloned())
                            }
                            _ => None,
                        };
                        if let Some(map) = args_obj {
                            for (k, v) in map {
                                s.push_str("<parameter=");
                                s.push_str(&k);
                                s.push_str(">\n");
                                match v {
                                    serde_json::Value::String(sv) => s.push_str(&sv),
                                    other => {
                                        if let Ok(js) = serde_json::to_string(&other) {
                                            s.push_str(&js);
                                        }
                                    }
                                }
                                s.push_str("\n</parameter>\n");
                            }
                        }
                        s.push_str("</function>\n</tool_call>");
                    }
                }
            }
            s.push_str("<|im_end|>\n");
        }
        if opts.add_generation_prompt {
            s.push_str("<|im_start|>assistant\n");
            if opts.reasoning_effort != "none" {
                s.push_str("<think>\n");
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn qwen4_tiktoken_matches_bf16_assets() {
        let dir = Path::new("/home/jeffrey-watts/models/Qwen4-35B-A3B");
        if !dir.join("tiktoken.model").exists() {
            return;
        }
        let assets = TokenizerAssets {
            tokenizer_json: String::new(),
            vocab_json: String::new(),
            merges_txt: String::new(),
            token_type_json: None,
            chat_template_jinja: String::new(),
            tiktoken_model: Some(std::fs::read_to_string(dir.join("tiktoken.model")).unwrap()),
            tokenizer_config_json: Some(
                std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap(),
            ),
        };
        let tok = Qwen4Tokenizer::from_assets(&assets).unwrap();
        assert_eq!(tok.vocab_size(), 248_320);
        let prompt = "<|im_start|>user\nCompute 987654 * 424701.<|im_end|>\n<|im_start|>assistant\n";
        let ids = tok.encode(prompt, true);
        assert!(ids.len() > 5);
        assert_eq!(ids[0], tok.im_start_id);
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, prompt);
    }
}
