//! GPT-2 byte-level BPE tokenizer and Inkling 2 chat template renderer.

use std::collections::{BTreeMap, HashMap};

use anyhow::{anyhow, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::traits::TokenizerAssets;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ChatTemplateOptions {
    pub reasoning_effort: String,
    pub add_generation_prompt: bool,
    pub preserve_thinking: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: "high".to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        }
    }
}

pub struct InklingTokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    special_tokens: Vec<(String, u32)>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pre_regex: Regex,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

fn gpt2_bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in 33u32..=126 {
        bs.push(b);
    }
    for b in 161u32..=172 {
        bs.push(b);
    }
    for b in 174u32..=255 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

impl InklingTokenizer {
    pub fn from_assets(assets: &TokenizerAssets) -> Result<Self> {
        let cfg: Value = serde_json::from_str(&assets.tokenizer_json)?;
        let eos_token_id = cfg
            .pointer("/special_ids/tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(200006) as u32;
        let pad_token_id = cfg
            .pointer("/special_ids/tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(199999) as u32;

        let vocab_map: HashMap<String, u32> = serde_json::from_str(&assets.vocab_json)?;
        let max_id = vocab_map.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (piece, &id) in &vocab_map {
            id_to_piece[id as usize] = piece.clone();
        }

        // Token types: in llama.cpp/GGUF, type 3 = CONTROL (special tokens)
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if let Some(ref tt_json) = assets.token_type_json {
            if let Ok(types) = serde_json::from_str::<Vec<i32>>(tt_json) {
                for (id, &ty) in types.iter().enumerate() {
                    if ty == 3 {
                        if let Some(piece) = id_to_piece.get(id) {
                            if !piece.is_empty() {
                                special_tokens.push((piece.clone(), id as u32));
                            }
                        }
                    }
                }
            }
        }
        // Longest match first for greedy special-token splitting
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        for (rank, line) in assets.merges_txt.lines().enumerate() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        // Standard GPT-4o pre-tokenizer compatible with Rust `regex` (without lookahead)
        let pre_regex = Regex::new(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+",
        )?;

        let (byte_encoder, byte_decoder) = gpt2_bytes_to_unicode();

        Ok(Self {
            vocab: vocab_map,
            id_to_piece,
            special_tokens,
            merges,
            byte_encoder,
            byte_decoder,
            pre_regex,
            eos_token_id,
            pad_token_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Raw UTF-8/byte sequence for token `id` (used by UTF-8 Byte-Trie KL-Barycenter).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.id_to_piece.get(id as usize) else {
            return Vec::new();
        };
        if piece.starts_with("<|") && piece.ends_with("|>") {
            return piece.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            }
        }
        out
    }

    /// Encodes text into token IDs, preserving control/special tokens verbatim when `parse_special` is true.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        if !parse_special || self.special_tokens.is_empty() {
            self.encode_ordinary(text, &mut out, &mut cache);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Fast scan: jump directly to the next `<|` instead of scanning the entire string N_special times!
            let mut search_from = 0usize;
            let mut matched: Option<(usize, usize, u32)> = None;
            while let Some(rel) = rest[search_from..].find("<|") {
                let pos = search_from + rel;
                let tail = &rest[pos..];
                for (tok, id) in &self.special_tokens {
                    if tail.starts_with(tok.as_str()) {
                        matched = Some((pos, tok.len(), *id));
                        break;
                    }
                }
                if matched.is_some() {
                    break;
                }
                search_from = pos + 2;
            }
            match matched {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out, &mut cache);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out, &mut cache);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary<'a>(&self, text: &'a str, out: &mut Vec<u32>, cache: &mut HashMap<&'a str, Vec<u32>>) {
        for m in self.pre_regex.find_iter(text) {
            let chunk = m.as_str();
            if let Some(cached) = cache.get(chunk) {
                out.extend_from_slice(cached);
                continue;
            }
            let mut symbols: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize].to_string())
                .collect();

            while symbols.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }

            let mut ids = Vec::with_capacity(symbols.len());
            for sym in symbols {
                if let Some(&id) = self.vocab.get(&sym) {
                    ids.push(id);
                }
            }
            out.extend_from_slice(&ids);
            cache.insert(chunk, ids);
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let mut out = String::new();
        for &id in ids {
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            let is_special = piece.starts_with("<|") && piece.ends_with("|>");
            if is_special {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                if !skip_special {
                    out.push_str(piece);
                }
                continue;
            }
            for ch in piece.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                }
            }
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }

    /// Renders messages + tool declarations in Inkling 2's native prompt wire format.
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[Value],
        opts: &ChatTemplateOptions,
    ) -> Result<String> {
        let effort_num: f64 = match opts.reasoning_effort.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "disabled" | "false" | "" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" | "med" => 0.7,
            "high" | "on" => 0.9,
            "xhigh" | "max" => 0.99,
            other => other
                .parse::<f64>()
                .map_err(|_| anyhow!("unknown reasoning_effort: {other}"))?,
        };
        let effort_str = if effort_num == 0.0 {
            "0".to_string()
        } else {
            format!("{effort_num}")
        };

        let mut out = String::new();
        if !tools.is_empty() {
            let mut specs = Vec::with_capacity(tools.len());
            for t in tools {
                let fn_obj = t.get("function").unwrap_or(t);
                let mut m = BTreeMap::new();
                m.insert(
                    "description",
                    fn_obj
                        .get("description")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                m.insert(
                    "name",
                    fn_obj
                        .get("name")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                m.insert(
                    "parameters",
                    fn_obj
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({})),
                );
                m.insert(
                    "type",
                    t.get("type")
                        .cloned()
                        .unwrap_or_else(|| Value::String("function".to_string())),
                );
                specs.push(m);
            }
            out.push_str("<|message_system|>tool_declare<|content_xml|>");
            out.push_str(&serde_json::to_string(&specs)?);
            out.push_str("<|end_message|>");
        }

        let mut effort_emitted = false;
        let last_user_idx = messages
            .iter()
            .rposition(|m| m.role == "user")
            .unwrap_or(0);
        let mut last_assistant_calls: Vec<String> = Vec::new();
        let mut tool_pos_idx = 0usize;

        for (idx, msg) in messages.iter().enumerate() {
            if !effort_emitted && msg.role != "system" {
                out.push_str(&format!(
                    "<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"
                ));
                effort_emitted = true;
            }
            match msg.role.as_str() {
                "system" => {
                    last_assistant_calls.clear();
                    tool_pos_idx = 0;
                    out.push_str("<|message_system|><|content_text|>");
                    if let Some(ref text) = msg.content {
                        out.push_str(text);
                    }
                    out.push_str("<|end_message|>");
                }
                "user" => {
                    last_assistant_calls.clear();
                    tool_pos_idx = 0;
                    out.push_str("<|message_user|><|content_text|>");
                    if let Some(ref text) = msg.content {
                        out.push_str(text);
                    }
                    out.push_str("<|end_message|>");
                }
                "tool" => {
                    let resolved_name = msg
                        .name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .or_else(|| {
                            let tid = msg.tool_call_id.as_deref().map(str::trim).filter(|s| !s.is_empty())?;
                            messages.iter().rev().find_map(|prev| {
                                if prev.role != "assistant" {
                                    return None;
                                }
                                prev.tool_calls.as_ref()?.iter().find_map(|tc| {
                                    let id_match = tc.get("id").and_then(Value::as_str) == Some(tid);
                                    if !id_match {
                                        return None;
                                    }
                                    tc.get("function")
                                        .unwrap_or(tc)
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .map(str::to_string)
                                })
                            })
                        })
                        .or_else(|| last_assistant_calls.get(tool_pos_idx).cloned())
                        .unwrap_or_default();
                    tool_pos_idx += 1;

                    out.push_str("<|message_tool|>");
                    out.push_str(&resolved_name);
                    out.push_str("<|content_text|>");
                    if let Some(ref text) = msg.content {
                        out.push_str(text);
                    }
                    out.push_str("<|end_message|>");
                }
                "assistant" => {
                    let rtok = match msg.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        Some(n) => format!("<|message_model|>{n}"),
                        None => "<|message_model|>".to_string(),
                    };
                    let has_reasoning = msg
                        .reasoning_content
                        .as_deref()
                        .is_some_and(|rc| !rc.is_empty() && (opts.preserve_thinking || idx > last_user_idx));
                    let has_tool_calls = msg.tool_calls.as_ref().is_some_and(|tcs| !tcs.is_empty());

                    if has_reasoning {
                        if let Some(ref rc) = msg.reasoning_content {
                            out.push_str(&rtok);
                            out.push_str("<|content_thinking|>");
                            out.push_str(rc);
                            out.push_str("<|end_message|>");
                        }
                    }

                    if let Some(ref text) = msg.content {
                        if !text.is_empty() || (!has_tool_calls && !has_reasoning) {
                            out.push_str(&rtok);
                            out.push_str("<|content_text|>");
                            out.push_str(text);
                            out.push_str("<|end_message|>");
                        }
                    } else if !has_tool_calls && !has_reasoning {
                        out.push_str(&rtok);
                        out.push_str("<|content_text|><|end_message|>");
                    }

                    last_assistant_calls.clear();
                    tool_pos_idx = 0;
                    if let Some(ref tcs) = msg.tool_calls {
                        for tc in tcs {
                            let fn_obj = tc.get("function").unwrap_or(tc);
                            let fn_name = fn_obj
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .trim();
                            last_assistant_calls.push(fn_name.to_string());
                            let args_val = match fn_obj.get("arguments").or_else(|| fn_obj.get("args")) {
                                Some(Value::Object(map)) => Value::Object(map.clone()),
                                Some(Value::String(s)) => serde_json::from_str::<Value>(s.trim())
                                    .ok()
                                    .filter(|v| v.is_object())
                                    .unwrap_or_else(|| serde_json::json!({})),
                                _ => serde_json::json!({}),
                            };
                            out.push_str("<|message_model|>");
                            out.push_str(fn_name);
                            out.push_str("<|content_invoke_tool_json|>{\"name\":");
                            out.push_str(&serde_json::to_string(fn_name)?);
                            out.push_str(",\"args\":");
                            out.push_str(&serde_json::to_string(&args_val)?);
                            out.push_str("}<|end_message|>");
                        }
                    }
                    out.push_str("<|content_model_end_sampling|>");
                }
                other => return Err(anyhow!("unknown role '{other}'")),
            }
        }

        if !effort_emitted {
            out.push_str(&format!(
                "<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"
            ));
        }

        // Inkling 2's native Jinja template adds no generation prompt: the model opens its own
        // `<|message_model|><|content_thinking|>`, `<|content_text|>`, and
        // `NAME<|content_invoke_tool_json|>` blocks and terminates with `<|content_model_end_sampling|>`.
        let _ = opts.add_generation_prompt;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basalt_mf::BasaltContainer;
    use crate::traits::ModelPack;
    use std::path::Path;

    const LIVE_PACK: &str = "/home/jeffrey-watts/model-tests/basalt-inkling-20261121/models/Inkling-2-Mini-Uncensored-Onyx-RSI-v7-TIR-s5-DFlash2-NVFP4-q8coda.basalt";

    #[test]
    fn roundtrip_inkling2_tokenizer_on_live_pack() {
        if !Path::new(LIVE_PACK).exists() {
            return;
        }
        let pack = BasaltContainer::open(LIVE_PACK).unwrap();
        let assets = pack.tokenizer_assets().unwrap();
        let tok = InklingTokenizer::from_assets(&assets).unwrap();
        assert_eq!(tok.vocab_size(), 200058);
        assert_eq!(tok.eos_token_id, 200006);

        let prompt = tok
            .render_chat(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: Some("Hello Inkling 2! What is 2 + 2?".to_string()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                }],
                &[],
                &ChatTemplateOptions::default(),
            )
            .unwrap();

        let ids = tok.encode(&prompt, true);
        assert!(ids.len() > 8 && ids.len() < 64, "unexpected token count {}", ids.len());
        let decoded = tok.decode(&ids, false);
        assert_eq!(decoded, prompt);

        // Verify byte-for-byte parity with Basalt's inkling2_golden.json tool-call conversation
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["c", "f"]}
                    },
                    "required": ["city"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage {
                role: "user".to_string(),
                content: Some("Weather in Paris?".to_string()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                reasoning_content: Some("Use the tool.".to_string()),
                tool_calls: Some(vec![serde_json::json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Paris\",\"unit\":\"c\"}"
                    }
                })]),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: Some("18 C, sunny".to_string()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
                name: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some("Thanks".to_string()),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let rendered_tools = tok
            .render_chat(
                &msgs,
                &tools,
                &ChatTemplateOptions {
                    reasoning_effort: "high".to_string(),
                    add_generation_prompt: true,
                    preserve_thinking: true,
                },
            )
            .unwrap();
        let expected_golden = concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            "[{\"description\":\"Weather for a city\",\"name\":\"get_weather\",",
            "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"},",
            "\"unit\":{\"enum\":[\"c\",\"f\"],\"type\":\"string\"}},",
            "\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]",
            "<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>Weather in Paris?<|end_message|>",
            "<|message_model|><|content_thinking|>Use the tool.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}",
            "<|end_message|><|content_model_end_sampling|>",
            "<|message_tool|>get_weather<|content_text|>18 C, sunny<|end_message|>",
            "<|message_user|><|content_text|>Thanks<|end_message|>"
        );
        assert_eq!(rendered_tools, expected_golden);
        // Verify all special tokens encode cleanly without falling back to BPE literal text
        let tool_ids = tok.encode(&rendered_tools, true);
        assert_eq!(tok.decode(&tool_ids, false), expected_golden);
        assert!(tool_ids.contains(&tok.special_token_id("<|content_thinking|>").unwrap()));
        assert!(tool_ids.contains(&tok.special_token_id("<|content_invoke_tool_json|>").unwrap()));
        assert!(tool_ids.contains(&tok.special_token_id("<|content_model_end_sampling|>").unwrap()));
    }
}
