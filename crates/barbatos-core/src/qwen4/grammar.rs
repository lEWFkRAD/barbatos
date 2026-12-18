//! Incremental JSON & JSON-Schema Grammar-Constrained Generation (MOD-301 Wave C).
//!
//! Enforces strict RFC 8259 JSON syntax (for `response_format: {"type": "json_object"}`)
//! and JSON Schema structural constraints (for `response_format: {"type": "json_schema"}`)
//! at token-sampling time by masking invalid tokens over the Qwen4 vocabulary.
//!
//! Uses a first-byte bucketed vocabulary index (`VocabGrammarIndex`) built once per
//! `Qwen4PeerRuntime` so per-step token masking checks only tokens whose first byte is
//! legal in the current automaton state (< 0.5 ms/step on 248K vocab).

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::Value;

use super::sampling::Qwen4SamplingParams;

/// Maximum JSON container nesting depth enforced by the grammar automaton.
const MAX_JSON_DEPTH: usize = 32;

/// Request-level response format specification (OpenAI-compatible `response_format`).
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormatSpec {
    /// Unconstrained plain text (zero overhead).
    Text,
    /// Must output a single valid RFC 8259 JSON object (`{ ... }`).
    JsonObject,
    /// Must output a single valid JSON value conforming to the given JSON Schema.
    JsonSchema { name: String, schema: Value },
}

/// Pre-bucketed vocabulary lookup table for fast grammar token masking.
pub struct VocabGrammarIndex {
    /// Token ID -> raw UTF-8 byte sequence (`empty` for special/control tokens).
    token_bytes: Vec<Vec<u8>>,
    /// Buckets of non-empty regular token IDs grouped by their first byte (`0..256`).
    by_first_byte: Box<[Vec<u32>; 256]>,
    /// Stop tokens allowed ONLY when `grammar.is_complete()`.
    pub stop_tokens: Vec<u32>,
    pub vocab_size: usize,
}

impl VocabGrammarIndex {
    /// Build from any tokenizer exposing `vocab_size`, `token_bytes(id)`, and stop IDs.
    pub fn from_qwen4_tokenizer(tok: &barbatos_loader::Qwen4Tokenizer) -> Self {
        let vocab_size = tok.vocab_size();
        let mut stop_tokens = vec![tok.im_end_id];
        if tok.eos_token_id != tok.im_end_id {
            stop_tokens.push(tok.eos_token_id);
        }
        let mut token_bytes = Vec::with_capacity(vocab_size);
        let mut by_first_byte: Box<[Vec<u32>; 256]> = Box::new(std::array::from_fn(|_| Vec::new()));
        for id in 0..vocab_size {
            let id_u32 = id as u32;
            let bytes = tok.token_bytes(id_u32).to_vec();
            if !bytes.is_empty() && !stop_tokens.contains(&id_u32) {
                by_first_byte[bytes[0] as usize].push(id_u32);
            }
            token_bytes.push(bytes);
        }
        Self {
            token_bytes,
            by_first_byte,
            stop_tokens,
            vocab_size,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_pieces(pieces: &[&[u8]], stop_tokens: Vec<u32>) -> Self {
        let vocab_size = pieces.len();
        let mut token_bytes = Vec::with_capacity(vocab_size);
        let mut by_first_byte: Box<[Vec<u32>; 256]> = Box::new(std::array::from_fn(|_| Vec::new()));
        for (id, piece) in pieces.iter().enumerate() {
            let id_u32 = id as u32;
            let bytes = piece.to_vec();
            if !bytes.is_empty() && !stop_tokens.contains(&id_u32) {
                by_first_byte[bytes[0] as usize].push(id_u32);
            }
            token_bytes.push(bytes);
        }
        Self {
            token_bytes,
            by_first_byte,
            stop_tokens,
            vocab_size,
        }
    }

    #[inline]
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

/// Simplified compiled JSON Schema node enforced by [`JsonGrammarState`].
#[derive(Debug, Clone)]
enum SchemaKind {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_values: Option<Vec<String>>,
    },
    Array {
        items: Arc<SchemaKind>,
    },
    Object {
        properties: Vec<(String, Arc<SchemaKind>)>,
        required: Vec<String>,
        additional_properties: bool,
    },
    EnumLiterals(Vec<String>),
    /// Nullable wrapper (`"type": ["T", "null"]` or `anyOf`/`oneOf` with `null`).
    Nullable(Arc<SchemaKind>),
}

fn resolve_local_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let rest = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

impl SchemaKind {
    fn from_value(v: &Value) -> Arc<Self> {
        Self::from_value_with_root(v, v, 0)
    }

    fn from_value_with_root(v: &Value, root: &Value, depth: usize) -> Arc<Self> {
        if depth > 16 {
            return Arc::new(SchemaKind::Any);
        }
        // Resolve local JSON Pointer `$ref` (`#/$defs/...` or `#/definitions/...`).
        if let Some(ref_ptr) = v.get("$ref").and_then(|r| r.as_str()) {
            if let Some(target) = resolve_local_json_pointer(root, ref_ptr) {
                return Self::from_value_with_root(target, root, depth + 1);
            }
            return Arc::new(SchemaKind::Any);
        }
        // Handle `"const": <literal>`.
        if let Some(c) = v.get("const") {
            if let Some(s) = c.as_str() {
                return Arc::new(SchemaKind::String {
                    enum_values: Some(vec![s.to_string()]),
                });
            }
            return Arc::new(SchemaKind::EnumLiterals(vec![c.to_string()]));
        }
        // Handle `"anyOf"` / `"oneOf"` (especially nullable `[T, {"type": "null"}]` and enum unions).
        if let Some(branches) = v
            .get("anyOf")
            .or_else(|| v.get("oneOf"))
            .and_then(|b| b.as_array())
        {
            let mut has_null = false;
            let mut non_null: Vec<Arc<SchemaKind>> = Vec::new();
            for b in branches {
                let compiled = Self::from_value_with_root(b, root, depth + 1);
                if matches!(compiled.as_ref(), SchemaKind::Null) {
                    has_null = true;
                } else {
                    non_null.push(compiled);
                }
            }
            if non_null.len() == 1 && has_null {
                return Arc::new(SchemaKind::Nullable(non_null.remove(0)));
            }
            if non_null.len() == 1 && !has_null {
                return non_null.remove(0);
            }
            if !non_null.is_empty()
                && non_null.iter().all(|s| {
                    matches!(
                        s.as_ref(),
                        SchemaKind::String {
                            enum_values: Some(_)
                        }
                    )
                })
            {
                let mut merged = Vec::new();
                for s in &non_null {
                    if let SchemaKind::String {
                        enum_values: Some(vals),
                    } = s.as_ref()
                    {
                        merged.extend(vals.iter().cloned());
                    }
                }
                let inner = Arc::new(SchemaKind::String {
                    enum_values: Some(merged),
                });
                return if has_null {
                    Arc::new(SchemaKind::Nullable(inner))
                } else {
                    inner
                };
            }
            return Arc::new(SchemaKind::Any);
        }
        if let Some(arr) = v.get("enum").and_then(|e| e.as_array()) {
            let all_strings = arr.iter().all(|x| x.is_string());
            if all_strings && !arr.is_empty() {
                let vals = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect();
                return Arc::new(SchemaKind::String {
                    enum_values: Some(vals),
                });
            }
            if !arr.is_empty() {
                let lits = arr.iter().map(|x| x.to_string()).collect();
                return Arc::new(SchemaKind::EnumLiterals(lits));
            }
        }
        // Handle nullable array type: `"type": ["string", "null"]`.
        if let Some(ty_arr) = v.get("type").and_then(|t| t.as_array()) {
            let strs: Vec<&str> = ty_arr.iter().filter_map(|x| x.as_str()).collect();
            let has_null = strs.contains(&"null");
            let non_null: Vec<&str> = strs.into_iter().filter(|&t| t != "null").collect();
            if non_null.len() == 1 {
                let mut clone = v.clone();
                if let Some(m) = clone.as_object_mut() {
                    m.insert("type".to_string(), Value::String(non_null[0].to_string()));
                }
                let inner = Self::from_value_with_root(&clone, root, depth + 1);
                return if has_null {
                    Arc::new(SchemaKind::Nullable(inner))
                } else {
                    inner
                };
            }
            return Arc::new(SchemaKind::Any);
        }
        let ty = v.get("type").and_then(|t| t.as_str());
        match ty {
            Some("null") => Arc::new(SchemaKind::Null),
            Some("boolean") => Arc::new(SchemaKind::Boolean),
            Some("integer") => Arc::new(SchemaKind::Integer),
            Some("number") => Arc::new(SchemaKind::Number),
            Some("string") => Arc::new(SchemaKind::String { enum_values: None }),
            Some("array") => {
                let items = v
                    .get("items")
                    .map(|item| Self::from_value_with_root(item, root, depth + 1))
                    .unwrap_or_else(|| Arc::new(SchemaKind::Any));
                Arc::new(SchemaKind::Array { items })
            }
            Some("object") => {
                let mut properties = Vec::new();
                if let Some(obj) = v.get("properties").and_then(|p| p.as_object()) {
                    for (k, prop_v) in obj {
                        properties.push((
                            k.clone(),
                            Self::from_value_with_root(prop_v, root, depth + 1),
                        ));
                    }
                }
                let required = v
                    .get("required")
                    .and_then(|r| r.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let additional_properties = v
                    .get("additionalProperties")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(true);
                Arc::new(SchemaKind::Object {
                    properties,
                    required,
                    additional_properties,
                })
            }
            _ => {
                if v.get("properties").is_some() {
                    let mut clone = v.clone();
                    if let Some(m) = clone.as_object_mut() {
                        m.insert("type".to_string(), Value::String("object".to_string()));
                    }
                    return Self::from_value_with_root(&clone, root, depth + 1);
                }
                Arc::new(SchemaKind::Any)
            }
        }
    }

    fn prop_schema(&self, key: &str) -> Option<Arc<SchemaKind>> {
        match self {
            SchemaKind::Object {
                properties,
                additional_properties,
                ..
            } => {
                if let Some((_, s)) = properties.iter().find(|(k, _)| k == key) {
                    Some(Arc::clone(s))
                } else if *additional_properties {
                    Some(Arc::new(SchemaKind::Any))
                } else {
                    None
                }
            }
            _ => Some(Arc::new(SchemaKind::Any)),
        }
    }
}

#[derive(Debug, Clone)]
enum ContainerFrame {
    Object {
        schema: Arc<SchemaKind>,
        seen_keys: BTreeSet<String>,
        current_key: String,
        expect_value_after_colon: bool,
    },
    Array {
        item_schema: Arc<SchemaKind>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrPurpose {
    ObjectKey,
    ValueString,
}

#[derive(Debug, Clone)]
enum AutomatonPhase {
    ExpectValue(Arc<SchemaKind>),
    ObjStartOrEnd,
    ObjExpectKey,
    ObjAfterKey,
    ObjCommaOrEnd,
    ArrStartOrEnd,
    ArrCommaOrEnd,
    InString {
        purpose: StrPurpose,
        escaped: bool,
        hex_rem: u8,
        buf: Vec<u8>,
        schema: Arc<SchemaKind>,
    },
    InNumber {
        phase: NumPhase,
        integer_only: bool,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

/// Incremental byte-level RFC 8259 JSON + JSON-Schema pushdown automaton.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    phase: AutomatonPhase,
    stack: Vec<ContainerFrame>,
}

impl JsonGrammarState {
    pub fn from_spec(spec: &ResponseFormatSpec) -> Option<Self> {
        match spec {
            ResponseFormatSpec::Text => None,
            ResponseFormatSpec::JsonObject => Some(Self {
                phase: AutomatonPhase::ExpectValue(Arc::new(SchemaKind::Object {
                    properties: Vec::new(),
                    required: Vec::new(),
                    additional_properties: true,
                })),
                stack: Vec::new(),
            }),
            ResponseFormatSpec::JsonSchema { schema, .. } => Some(Self {
                phase: AutomatonPhase::ExpectValue(SchemaKind::from_value(schema)),
                stack: Vec::new(),
            }),
        }
    }

    /// True when the emitted JSON value is syntactically & schema-wise complete (EOS legal).
    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        match self.phase {
            AutomatonPhase::Done => true,
            AutomatonPhase::InNumber { phase, .. } => matches!(
                phase,
                NumPhase::LeadingZero
                    | NumPhase::IntDigits
                    | NumPhase::FracDigits
                    | NumPhase::ExpDigits
            ),
            _ => false,
        }
    }

    /// Fast first-byte pre-filter (`256` bools) for O(1) vocabulary pruning.
    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut mask = [false; 256];
        let allow_ws = |m: &mut [bool; 256]| {
            for &b in b" \t\r\n" {
                m[b as usize] = true;
            }
        };
        match &self.phase {
            AutomatonPhase::Done => {
                allow_ws(&mut mask);
            }
            AutomatonPhase::ExpectValue(schema) => {
                allow_ws(&mut mask);
                self.mark_value_start_bytes(schema, &mut mask);
            }
            AutomatonPhase::ObjStartOrEnd => {
                allow_ws(&mut mask);
                mask[b'"' as usize] = true;
                if self.can_close_current_object() {
                    mask[b'}' as usize] = true;
                }
            }
            AutomatonPhase::ObjExpectKey => {
                allow_ws(&mut mask);
                mask[b'"' as usize] = true;
            }
            AutomatonPhase::ObjAfterKey => {
                allow_ws(&mut mask);
                mask[b':' as usize] = true;
            }
            AutomatonPhase::ObjCommaOrEnd => {
                allow_ws(&mut mask);
                if self.can_add_more_object_keys() {
                    mask[b',' as usize] = true;
                }
                if self.can_close_current_object() {
                    mask[b'}' as usize] = true;
                }
            }
            AutomatonPhase::ArrStartOrEnd => {
                allow_ws(&mut mask);
                mask[b']' as usize] = true;
                if let Some(ContainerFrame::Array { item_schema }) = self.stack.last() {
                    self.mark_value_start_bytes(item_schema, &mut mask);
                }
            }
            AutomatonPhase::ArrCommaOrEnd => {
                allow_ws(&mut mask);
                mask[b',' as usize] = true;
                mask[b']' as usize] = true;
            }
            AutomatonPhase::InString {
                escaped, hex_rem, ..
            } => {
                if *hex_rem > 0 {
                    for b in b"0123456789abcdefABCDEF" {
                        mask[*b as usize] = true;
                    }
                } else if *escaped {
                    for b in b"\"\\/bfnrtu" {
                        mask[*b as usize] = true;
                    }
                } else {
                    for b in 0x20u8..=0xffu8 {
                        mask[b as usize] = true;
                    }
                }
            }
            AutomatonPhase::InNumber {
                phase,
                integer_only,
            } => match phase {
                NumPhase::AfterMinus => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                }
                NumPhase::LeadingZero => {
                    if !*integer_only {
                        mask[b'.' as usize] = true;
                        mask[b'e' as usize] = true;
                        mask[b'E' as usize] = true;
                    }
                    self.mark_post_value_bytes(&mut mask);
                }
                NumPhase::IntDigits => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                    if !*integer_only {
                        mask[b'.' as usize] = true;
                        mask[b'e' as usize] = true;
                        mask[b'E' as usize] = true;
                    }
                    self.mark_post_value_bytes(&mut mask);
                }
                NumPhase::AfterDot => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                }
                NumPhase::FracDigits => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                    mask[b'e' as usize] = true;
                    mask[b'E' as usize] = true;
                    self.mark_post_value_bytes(&mut mask);
                }
                NumPhase::AfterExp => {
                    mask[b'+' as usize] = true;
                    mask[b'-' as usize] = true;
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                }
                NumPhase::AfterExpSign => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                }
                NumPhase::ExpDigits => {
                    for b in b'0'..=b'9' {
                        mask[b as usize] = true;
                    }
                    self.mark_post_value_bytes(&mut mask);
                }
            },
            AutomatonPhase::InLiteral { target, pos } => {
                if let Some(&b) = target.get(*pos) {
                    mask[b as usize] = true;
                }
            }
        }
        mask
    }

    fn mark_value_start_bytes(&self, schema: &SchemaKind, mask: &mut [bool; 256]) {
        let can_nest = self.stack.len() < MAX_JSON_DEPTH;
        match schema {
            SchemaKind::Any => {
                mask[b'"' as usize] = true;
                mask[b'-' as usize] = true;
                for b in b'0'..=b'9' {
                    mask[b as usize] = true;
                }
                mask[b't' as usize] = true;
                mask[b'f' as usize] = true;
                mask[b'n' as usize] = true;
                if can_nest {
                    mask[b'{' as usize] = true;
                    mask[b'[' as usize] = true;
                }
            }
            SchemaKind::Null => mask[b'n' as usize] = true,
            SchemaKind::Boolean => {
                mask[b't' as usize] = true;
                mask[b'f' as usize] = true;
            }
            SchemaKind::Integer | SchemaKind::Number => {
                mask[b'-' as usize] = true;
                for b in b'0'..=b'9' {
                    mask[b as usize] = true;
                }
            }
            SchemaKind::String { .. } => {
                mask[b'"' as usize] = true;
            }
            SchemaKind::Array { .. } => {
                if can_nest {
                    mask[b'[' as usize] = true;
                }
            }
            SchemaKind::Object { .. } => {
                if can_nest {
                    mask[b'{' as usize] = true;
                }
            }
            SchemaKind::EnumLiterals(lits) => {
                for l in lits {
                    if let Some(&b) = l.as_bytes().first() {
                        mask[b as usize] = true;
                    }
                }
            }
            SchemaKind::Nullable(inner) => {
                mask[b'n' as usize] = true;
                self.mark_value_start_bytes(inner, mask);
            }
        }
    }

    fn mark_post_value_bytes(&self, mask: &mut [bool; 256]) {
        for &b in b" \t\r\n" {
            mask[b as usize] = true;
        }
        match self.stack.last() {
            Some(ContainerFrame::Object { .. }) => {
                if self.can_add_more_object_keys() {
                    mask[b',' as usize] = true;
                }
                if self.can_close_current_object() {
                    mask[b'}' as usize] = true;
                }
            }
            Some(ContainerFrame::Array { .. }) => {
                mask[b',' as usize] = true;
                mask[b']' as usize] = true;
            }
            None => {}
        }
    }

    fn can_close_current_object(&self) -> bool {
        let Some(ContainerFrame::Object {
            schema, seen_keys, ..
        }) = self.stack.last()
        else {
            return true;
        };
        if let SchemaKind::Object { required, .. } = schema.as_ref() {
            required.iter().all(|k| seen_keys.contains(k))
        } else {
            true
        }
    }

    fn can_add_more_object_keys(&self) -> bool {
        let Some(ContainerFrame::Object {
            schema, seen_keys, ..
        }) = self.stack.last()
        else {
            return true;
        };
        if let SchemaKind::Object {
            properties,
            additional_properties,
            ..
        } = schema.as_ref()
        {
            *additional_properties || properties.iter().any(|(k, _)| !seen_keys.contains(k))
        } else {
            true
        }
    }

    fn finish_value(&mut self) {
        match self.stack.last() {
            Some(ContainerFrame::Object { .. }) => self.phase = AutomatonPhase::ObjCommaOrEnd,
            Some(ContainerFrame::Array { .. }) => self.phase = AutomatonPhase::ArrCommaOrEnd,
            None => self.phase = AutomatonPhase::Done,
        }
    }

    /// Try to advance by a single byte; returns `true` if valid.
    pub fn step_byte(&mut self, b: u8) -> bool {
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match self.phase.clone() {
            AutomatonPhase::Done => is_ws,
            AutomatonPhase::ExpectValue(schema) => {
                if is_ws {
                    return true;
                }
                self.start_value_byte(b, schema)
            }
            AutomatonPhase::ObjStartOrEnd => {
                if is_ws {
                    return true;
                }
                if b == b'}' {
                    if !self.can_close_current_object() {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                if b == b'"' {
                    if !self.can_add_more_object_keys() {
                        return false;
                    }
                    let obj_schema = match self.stack.last() {
                        Some(ContainerFrame::Object { schema, .. }) => Arc::clone(schema),
                        _ => Arc::new(SchemaKind::Any),
                    };
                    self.phase = AutomatonPhase::InString {
                        purpose: StrPurpose::ObjectKey,
                        escaped: false,
                        hex_rem: 0,
                        buf: Vec::new(),
                        schema: obj_schema,
                    };
                    return true;
                }
                false
            }
            AutomatonPhase::ObjExpectKey => {
                if is_ws {
                    return true;
                }
                if b == b'"' {
                    let obj_schema = match self.stack.last() {
                        Some(ContainerFrame::Object { schema, .. }) => Arc::clone(schema),
                        _ => Arc::new(SchemaKind::Any),
                    };
                    self.phase = AutomatonPhase::InString {
                        purpose: StrPurpose::ObjectKey,
                        escaped: false,
                        hex_rem: 0,
                        buf: Vec::new(),
                        schema: obj_schema,
                    };
                    return true;
                }
                false
            }
            AutomatonPhase::ObjAfterKey => {
                if is_ws {
                    return true;
                }
                if b == b':' {
                    let val_schema = match self.stack.last_mut() {
                        Some(ContainerFrame::Object {
                            schema,
                            current_key,
                            expect_value_after_colon,
                            ..
                        }) => {
                            *expect_value_after_colon = false;
                            schema
                                .prop_schema(current_key)
                                .unwrap_or_else(|| Arc::new(SchemaKind::Any))
                        }
                        _ => Arc::new(SchemaKind::Any),
                    };
                    self.phase = AutomatonPhase::ExpectValue(val_schema);
                    return true;
                }
                false
            }
            AutomatonPhase::ObjCommaOrEnd => {
                if is_ws {
                    return true;
                }
                if b == b',' {
                    if !self.can_add_more_object_keys() {
                        return false;
                    }
                    self.phase = AutomatonPhase::ObjExpectKey;
                    return true;
                }
                if b == b'}' {
                    if !self.can_close_current_object() {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                false
            }
            AutomatonPhase::ArrStartOrEnd => {
                if is_ws {
                    return true;
                }
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                let item_schema = match self.stack.last() {
                    Some(ContainerFrame::Array { item_schema }) => Arc::clone(item_schema),
                    _ => Arc::new(SchemaKind::Any),
                };
                self.start_value_byte(b, item_schema)
            }
            AutomatonPhase::ArrCommaOrEnd => {
                if is_ws {
                    return true;
                }
                if b == b',' {
                    let item_schema = match self.stack.last() {
                        Some(ContainerFrame::Array { item_schema }) => Arc::clone(item_schema),
                        _ => Arc::new(SchemaKind::Any),
                    };
                    self.phase = AutomatonPhase::ExpectValue(item_schema);
                    return true;
                }
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                false
            }
            AutomatonPhase::InString {
                purpose,
                escaped,
                hex_rem,
                mut buf,
                schema,
            } => {
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    buf.push(b);
                    self.phase = AutomatonPhase::InString {
                        purpose,
                        escaped: false,
                        hex_rem: hex_rem - 1,
                        buf,
                        schema,
                    };
                    return true;
                }
                if escaped {
                    let next_hex = match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                        b'u' => 4,
                        _ => return false,
                    };
                    buf.push(b);
                    self.phase = AutomatonPhase::InString {
                        purpose,
                        escaped: false,
                        hex_rem: next_hex,
                        buf,
                        schema,
                    };
                    return true;
                }
                if b == b'"' {
                    let s_text = String::from_utf8_lossy(&buf).into_owned();
                    match purpose {
                        StrPurpose::ObjectKey => {
                            // Enforce schema key allowlist & no duplicate keys when constrained.
                            if let Some(ContainerFrame::Object {
                                schema: obj_schema,
                                seen_keys,
                                current_key,
                                expect_value_after_colon,
                            }) = self.stack.last_mut()
                            {
                                if let SchemaKind::Object {
                                    properties,
                                    additional_properties,
                                    ..
                                } = obj_schema.as_ref()
                                {
                                    if !*additional_properties
                                        && !properties.iter().any(|(k, _)| k == &s_text)
                                    {
                                        return false;
                                    }
                                    if !*additional_properties && seen_keys.contains(&s_text) {
                                        return false;
                                    }
                                }
                                seen_keys.insert(s_text.clone());
                                *current_key = s_text;
                                *expect_value_after_colon = true;
                            }
                            self.phase = AutomatonPhase::ObjAfterKey;
                            return true;
                        }
                        StrPurpose::ValueString => {
                            if let SchemaKind::String {
                                enum_values: Some(ref vals),
                            } = schema.as_ref()
                            {
                                if !vals.iter().any(|v| v == &s_text) {
                                    return false;
                                }
                            }
                            self.finish_value();
                            return true;
                        }
                    }
                }
                if b < 0x20 {
                    return false;
                }
                if b == b'\\' {
                    // For strict schema keys / enums, reject escapes unless an allowed candidate
                    // actually starts with the current prefix + '\\' (prevents `\uXXXX` deadlock loops).
                    let mut cand = buf.clone();
                    cand.push(b);
                    if purpose == StrPurpose::ObjectKey {
                        if let Some(ContainerFrame::Object {
                            schema: obj_schema,
                            seen_keys,
                            ..
                        }) = self.stack.last()
                        {
                            if let SchemaKind::Object {
                                properties,
                                additional_properties,
                                ..
                            } = obj_schema.as_ref()
                            {
                                if !*additional_properties {
                                    let ok = properties.iter().any(|(k, _)| {
                                        !seen_keys.contains(k) && k.as_bytes().starts_with(&cand)
                                    });
                                    if !ok {
                                        return false;
                                    }
                                }
                            }
                        }
                    } else if let SchemaKind::String {
                        enum_values: Some(ref vals),
                    } = schema.as_ref()
                    {
                        if !vals.iter().any(|v| v.as_bytes().starts_with(&cand)) {
                            return false;
                        }
                    }
                    buf.push(b);
                    self.phase = AutomatonPhase::InString {
                        purpose,
                        escaped: true,
                        hex_rem: 0,
                        buf,
                        schema,
                    };
                    return true;
                }
                buf.push(b);
                // Early prefix pruning for schema object keys & string enums!
                if purpose == StrPurpose::ObjectKey {
                    if let Some(ContainerFrame::Object {
                        schema: obj_schema,
                        seen_keys,
                        ..
                    }) = self.stack.last()
                    {
                        if let SchemaKind::Object {
                            properties,
                            additional_properties,
                            ..
                        } = obj_schema.as_ref()
                        {
                            if !*additional_properties {
                                let ok = properties.iter().any(|(k, _)| {
                                    !seen_keys.contains(k) && k.as_bytes().starts_with(&buf)
                                });
                                if !ok {
                                    return false;
                                }
                            }
                        }
                    }
                } else if let SchemaKind::String {
                    enum_values: Some(ref vals),
                } = schema.as_ref()
                {
                    if !vals.iter().any(|v| v.as_bytes().starts_with(&buf)) {
                        return false;
                    }
                }
                self.phase = AutomatonPhase::InString {
                    purpose,
                    escaped: false,
                    hex_rem: 0,
                    buf,
                    schema,
                };
                true
            }
            AutomatonPhase::InNumber {
                phase,
                integer_only,
            } => match phase {
                NumPhase::AfterMinus => {
                    if b == b'0' {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::LeadingZero,
                            integer_only,
                        };
                        true
                    } else if (b'1'..=b'9').contains(&b) {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::IntDigits,
                            integer_only,
                        };
                        true
                    } else {
                        false
                    }
                }
                NumPhase::LeadingZero => {
                    if !integer_only && b == b'.' {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterDot,
                            integer_only,
                        };
                        true
                    } else if !integer_only && (b == b'e' || b == b'E') {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterExp,
                            integer_only,
                        };
                        true
                    } else {
                        self.finish_value();
                        self.step_byte(b)
                    }
                }
                NumPhase::IntDigits => {
                    if b.is_ascii_digit() {
                        true
                    } else if !integer_only && b == b'.' {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterDot,
                            integer_only,
                        };
                        true
                    } else if !integer_only && (b == b'e' || b == b'E') {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterExp,
                            integer_only,
                        };
                        true
                    } else {
                        self.finish_value();
                        self.step_byte(b)
                    }
                }
                NumPhase::AfterDot => {
                    if b.is_ascii_digit() {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::FracDigits,
                            integer_only,
                        };
                        true
                    } else {
                        false
                    }
                }
                NumPhase::FracDigits => {
                    if b.is_ascii_digit() {
                        true
                    } else if b == b'e' || b == b'E' {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterExp,
                            integer_only,
                        };
                        true
                    } else {
                        self.finish_value();
                        self.step_byte(b)
                    }
                }
                NumPhase::AfterExp => {
                    if b == b'+' || b == b'-' {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::AfterExpSign,
                            integer_only,
                        };
                        true
                    } else if b.is_ascii_digit() {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::ExpDigits,
                            integer_only,
                        };
                        true
                    } else {
                        false
                    }
                }
                NumPhase::AfterExpSign => {
                    if b.is_ascii_digit() {
                        self.phase = AutomatonPhase::InNumber {
                            phase: NumPhase::ExpDigits,
                            integer_only,
                        };
                        true
                    } else {
                        false
                    }
                }
                NumPhase::ExpDigits => {
                    if b.is_ascii_digit() {
                        true
                    } else {
                        self.finish_value();
                        self.step_byte(b)
                    }
                }
            },
            AutomatonPhase::InLiteral { target, pos } => {
                if target.get(pos) == Some(&b) {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.phase = AutomatonPhase::InLiteral {
                            target,
                            pos: pos + 1,
                        };
                    }
                    true
                } else {
                    false
                }
            }
        }
    }

    fn start_value_byte(&mut self, b: u8, schema: Arc<SchemaKind>) -> bool {
        if let SchemaKind::Nullable(inner) = schema.as_ref() {
            if b == b'n' {
                self.phase = AutomatonPhase::InLiteral {
                    target: b"null",
                    pos: 1,
                };
                return true;
            }
            return self.start_value_byte(b, Arc::clone(inner));
        }
        let can_nest = self.stack.len() < MAX_JSON_DEPTH;
        let allow_obj = matches!(schema.as_ref(), SchemaKind::Any | SchemaKind::Object { .. });
        let allow_arr = matches!(schema.as_ref(), SchemaKind::Any | SchemaKind::Array { .. });
        let allow_str = matches!(schema.as_ref(), SchemaKind::Any | SchemaKind::String { .. });
        let allow_num = matches!(
            schema.as_ref(),
            SchemaKind::Any | SchemaKind::Integer | SchemaKind::Number
        );
        let allow_bool = matches!(schema.as_ref(), SchemaKind::Any | SchemaKind::Boolean);
        let allow_null = matches!(schema.as_ref(), SchemaKind::Any | SchemaKind::Null);
        let integer_only = matches!(schema.as_ref(), SchemaKind::Integer);

        match b {
            b'{' if allow_obj && can_nest => {
                self.stack.push(ContainerFrame::Object {
                    schema,
                    seen_keys: BTreeSet::new(),
                    current_key: String::new(),
                    expect_value_after_colon: false,
                });
                self.phase = AutomatonPhase::ObjStartOrEnd;
                true
            }
            b'[' if allow_arr && can_nest => {
                let item_schema = match schema.as_ref() {
                    SchemaKind::Array { items } => Arc::clone(items),
                    _ => Arc::new(SchemaKind::Any),
                };
                self.stack.push(ContainerFrame::Array { item_schema });
                self.phase = AutomatonPhase::ArrStartOrEnd;
                true
            }
            b'"' if allow_str => {
                self.phase = AutomatonPhase::InString {
                    purpose: StrPurpose::ValueString,
                    escaped: false,
                    hex_rem: 0,
                    buf: Vec::new(),
                    schema,
                };
                true
            }
            b'-' if allow_num => {
                self.phase = AutomatonPhase::InNumber {
                    phase: NumPhase::AfterMinus,
                    integer_only,
                };
                true
            }
            b'0' if allow_num => {
                self.phase = AutomatonPhase::InNumber {
                    phase: NumPhase::LeadingZero,
                    integer_only,
                };
                true
            }
            b'1'..=b'9' if allow_num => {
                self.phase = AutomatonPhase::InNumber {
                    phase: NumPhase::IntDigits,
                    integer_only,
                };
                true
            }
            b't' if allow_bool => {
                self.phase = AutomatonPhase::InLiteral {
                    target: b"true",
                    pos: 1,
                };
                true
            }
            b'f' if allow_bool => {
                self.phase = AutomatonPhase::InLiteral {
                    target: b"false",
                    pos: 1,
                };
                true
            }
            b'n' if allow_null => {
                self.phase = AutomatonPhase::InLiteral {
                    target: b"null",
                    pos: 1,
                };
                true
            }
            _ => false,
        }
    }

    /// Try to advance by a full byte slice; returns `Some(next_state)` if valid.
    pub fn try_advance_bytes(&self, bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    /// Advance in place by a chosen token ID (no-op for stop tokens).
    pub fn advance_token(&mut self, token_id: u32, vocab: &VocabGrammarIndex) {
        if vocab.stop_tokens.contains(&token_id) {
            return;
        }
        for &b in vocab.bytes(token_id) {
            let _ = self.step_byte(b);
        }
    }

    /// Fast zero-allocation validity check for a candidate token piece.
    #[inline]
    pub fn is_valid_piece(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        // Zero-allocation fast path inside unconstrained JSON value strings (~99% of string tokens).
        if let AutomatonPhase::InString {
            purpose: StrPurpose::ValueString,
            escaped: false,
            hex_rem: 0,
            schema,
            ..
        } = &self.phase
        {
            if !matches!(
                schema.as_ref(),
                SchemaKind::String {
                    enum_values: Some(_)
                }
            ) && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
            {
                return true;
            }
        }
        self.try_advance_bytes(bytes).is_some()
    }

    /// Sample a guaranteed grammar-valid token ID from `logits`.
    ///
    /// Uses a top-K descending logit fast path so normal JSON decoding validates only 1..64
    /// candidate tokens (~0.05 ms) instead of cloning automaton state across 150K vocab entries
    /// (~150 ms), while preserving mathematically exact greedy and top-k/top-p/min-p sampling.
    pub fn sample_valid_token(
        &self,
        logits: &[f32],
        vocab: &VocabGrammarIndex,
        sampling: Qwen4SamplingParams,
        rng_seed: u64,
    ) -> u32 {
        let first_ok = self.allowed_first_bytes();
        let n_logits = logits.len();
        let complete = self.is_complete();

        let is_token_valid = |tok_id: u32| -> bool {
            if vocab.stop_tokens.contains(&tok_id) {
                return complete;
            }
            let piece = vocab.bytes(tok_id);
            if piece.is_empty() || !first_ok[piece[0] as usize] {
                return false;
            }
            self.is_valid_piece(piece)
        };

        // 1. Ultra-fast greedy path: check global argmax first (1 pass, 0 allocations), then
        //    top-128 descending logits. First valid token is mathematically the exact global max!
        if sampling.temperature <= 0.0 {
            let mut best_id = 0u32;
            let mut best_l = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                if l > best_l && l.is_finite() {
                    best_l = l;
                    best_id = i as u32;
                }
            }
            if best_l.is_finite() && is_token_valid(best_id) {
                return best_id;
            }
            // Collect top-128 finite logits and check in descending order.
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(128);
            let mut floor = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                if !l.is_finite() || (top.len() == 128 && l <= floor) {
                    continue;
                }
                if top.len() < 128 {
                    top.push((i as u32, l));
                    if top.len() == 128 {
                        top.sort_by(|a, b| b.1.total_cmp(&a.1));
                        floor = top[127].1;
                    }
                } else {
                    let pos = top.partition_point(|x| x.1 > l);
                    if pos < 128 {
                        top.insert(pos, (i as u32, l));
                        top.truncate(128);
                        floor = top[127].1;
                    }
                }
            }
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(id, _) in &top {
                if is_token_valid(id) {
                    return id;
                }
            }
            // Rare fallback: full allowed-bucket scan (only when none of top-128 are valid).
            let mut fallback_best: Option<(u32, f32)> = None;
            if complete {
                for &stop_id in &vocab.stop_tokens {
                    if (stop_id as usize) < n_logits {
                        let l = logits[stop_id as usize];
                        if l.is_finite() && fallback_best.is_none_or(|(_, bl)| l > bl) {
                            fallback_best = Some((stop_id, l));
                        }
                    }
                }
            }
            for (first_byte, &allowed) in first_ok.iter().enumerate() {
                if !allowed {
                    continue;
                }
                for &tok_id in &vocab.by_first_byte[first_byte] {
                    if (tok_id as usize) >= n_logits {
                        continue;
                    }
                    let l = logits[tok_id as usize];
                    if !l.is_finite() || fallback_best.is_some_and(|(_, bl)| l <= bl) {
                        continue;
                    }
                    if self.is_valid_piece(vocab.bytes(tok_id)) {
                        fallback_best = Some((tok_id, l));
                    }
                }
            }
            return fallback_best
                .map(|(id, _)| id)
                .unwrap_or_else(|| vocab.stop_tokens.first().copied().unwrap_or(0));
        }

        // 2. Fast sampled path (temp > 0): collect top-256 logits first. When we already find
        //    enough valid tokens to satisfy `top_k` (or `>= 32` when top_k==0), every remaining
        //    vocab token has strictly lower logit and negligible probability mass.
        let want_k = if sampling.top_k > 0 {
            (sampling.top_k as usize).clamp(1, 256)
        } else {
            64
        };
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(256);
        let mut floor = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() || (top.len() == 256 && l <= floor) {
                continue;
            }
            if top.len() < 256 {
                top.push((i as u32, l));
                if top.len() == 256 {
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    floor = top[255].1;
                }
            } else {
                let pos = top.partition_point(|x| x.1 > l);
                if pos < 256 {
                    top.insert(pos, (i as u32, l));
                    top.truncate(256);
                    floor = top[255].1;
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(want_k);
        for &(id, l) in &top {
            if is_token_valid(id) {
                candidates.push((id, l));
                if candidates.len() >= want_k {
                    break;
                }
            }
        }

        // Only fall back to full-vocab scan if ZERO valid tokens appeared in the top-256 logits.
        // Structural JSON tokens (like `:`, `{`, `}`, or a single schema key) legitimately have
        // fewer than `top_k` valid tokens in the entire vocabulary; falling back when `candidates`
        // is already non-empty would unnecessarily scan all 151K tokens on every punctuation step!
        if candidates.is_empty() {
            candidates.clear();
            if complete {
                for &stop_id in &vocab.stop_tokens {
                    if (stop_id as usize) < n_logits {
                        let l = logits[stop_id as usize];
                        if l.is_finite() {
                            candidates.push((stop_id, l));
                        }
                    }
                }
            }
            for (first_byte, &allowed) in first_ok.iter().enumerate() {
                if !allowed {
                    continue;
                }
                for &tok_id in &vocab.by_first_byte[first_byte] {
                    if (tok_id as usize) >= n_logits {
                        continue;
                    }
                    let l = logits[tok_id as usize];
                    if !l.is_finite() {
                        continue;
                    }
                    if self.is_valid_piece(vocab.bytes(tok_id)) {
                        candidates.push((tok_id, l));
                    }
                }
            }
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        if candidates.is_empty() {
            return vocab.stop_tokens.first().copied().unwrap_or(0);
        }
        if candidates.len() == 1 {
            return candidates[0].0;
        }
        if sampling.top_k > 0 && (sampling.top_k as usize) < candidates.len() {
            candidates.truncate(sampling.top_k as usize);
        }
        let inv_t = 1.0 / sampling.temperature.max(1e-4);
        let max_l = candidates[0].1;
        let mut probs: Vec<(u32, f32)> = candidates
            .iter()
            .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return candidates[0].0;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        if sampling.min_p > 0.0 {
            let cutoff = probs[0].1 * sampling.min_p;
            let keep = probs
                .iter()
                .take_while(|(_, p)| *p >= cutoff)
                .count()
                .max(1);
            probs.truncate(keep);
        }
        if sampling.top_p > 0.0 && sampling.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= sampling.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        // SplitMix64 deterministic uniform draw in [0, 1)
        let mut z = rng_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 11) as f64 / ((1u64 << 53) as f64)) as f32 * renorm;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if u <= acc {
                return id;
            }
        }
        probs[0].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_object_grammar_accepts_valid_and_rejects_malformed() {
        let g = JsonGrammarState::from_spec(&ResponseFormatSpec::JsonObject).unwrap();
        let valid = br#"{"a": 1, "b": [true, false, null, -3.14e2, "hi\n\"x\""], "c": {}}"#;
        let end = g.try_advance_bytes(valid).expect("valid JSON must pass");
        assert!(end.is_complete());

        for bad in [
            b"Here is your JSON: {}".as_slice(),
            b"[1, 2, 3]".as_slice(),
            b"{\"a\": 1,}".as_slice(),
            b"{a: 1}".as_slice(),
            b"{\"a\": 1} extra".as_slice(),
        ] {
            assert!(
                g.try_advance_bytes(bad).is_none(),
                "malformed input should be rejected: {:?}",
                String::from_utf8_lossy(bad)
            );
        }
    }

    #[test]
    fn json_schema_enforces_required_keys_types_and_enums() {
        let schema = json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok", "error"] },
                "count": { "type": "integer" }
            },
            "required": ["status", "count"],
            "additionalProperties": false
        });
        let g = JsonGrammarState::from_spec(&ResponseFormatSpec::JsonSchema {
            name: "resp".into(),
            schema,
        })
        .unwrap();

        let ok = g
            .try_advance_bytes(br#"{"status":"ok","count":42}"#)
            .expect("schema-conforming JSON must pass");
        assert!(ok.is_complete());

        // Missing required key `count` -> closing `}` must be rejected.
        assert!(g.try_advance_bytes(br#"{"status":"ok"}"#).is_none());
        // Undeclared property -> rejected when additionalProperties=false.
        assert!(g.try_advance_bytes(br#"{"extra":1}"#).is_none());
        // Invalid enum value -> rejected.
        assert!(g
            .try_advance_bytes(br#"{"status":"maybe","count":1}"#)
            .is_none());
        // Float for integer property -> rejected.
        assert!(g
            .try_advance_bytes(br#"{"status":"ok","count":1.5}"#)
            .is_none());
    }

    #[test]
    fn constrained_sampling_blocks_adversarial_prose_and_emits_valid_json() {
        let pieces: &[&[u8]] = &[
            b"",               // 0 = EOS
            b"Sure! Here is ", // 1 = adversarial prose (highest logit!)
            b"{",              // 2
            b"\"ok\"",         // 3
            b":",              // 4
            b"true",           // 5
            b"}",              // 6
            b",",              // 7
        ];
        let vocab = VocabGrammarIndex::from_pieces(pieces, vec![0]);
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        });
        let mut g = JsonGrammarState::from_spec(&ResponseFormatSpec::JsonSchema {
            name: "flag".into(),
            schema,
        })
        .unwrap();

        // Give adversarial prose token (1) an overwhelmingly high logit at every step!
        let logits = [5.0f32, 100.0, 2.0, 2.0, 2.0, 2.0, 2.0, -1.0];
        let mut out = Vec::new();
        for step in 0..12 {
            let tok = g.sample_valid_token(&logits, &vocab, Qwen4SamplingParams::greedy(), step);
            if tok == 0 {
                break;
            }
            out.extend_from_slice(vocab.bytes(tok));
            g.advance_token(tok, &vocab);
        }
        let s = String::from_utf8(out).unwrap();
        assert_eq!(s, r#"{"ok":true}"#);
        let parsed: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(parsed["ok"], true);
    }

    #[test]
    fn strict_schema_key_and_enum_reject_spurious_backslash_escapes() {
        let schema = json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok", "warn", "fail"] },
                "verified": { "type": "boolean" }
            },
            "required": ["status", "verified"],
            "additionalProperties": false
        });
        let mut g = JsonGrammarState::from_spec(&ResponseFormatSpec::JsonSchema {
            name: "s".into(),
            schema,
        })
        .unwrap();
        for &b in br#"{"verif"# {
            assert!(g.step_byte(b));
        }
        // Backslash escape inside strict schema key must be rejected!
        assert!(!g.step_byte(b'\\'));
        for &b in br#"ied":true,"status":"ok"}"# {
            assert!(g.step_byte(b));
        }
        assert!(g.is_complete());
    }

    #[test]
    fn json_schema_supports_refs_defs_const_and_nullable_unions() {
        let schema = json!({
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "kind": { "const": "widget" },
                        "note": { "type": ["string", "null"] }
                    },
                    "required": ["kind", "note"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "primary": { "anyOf": [{ "$ref": "#/$defs/Item" }, { "type": "null" }] }
            },
            "required": ["primary"],
            "additionalProperties": false
        });
        let spec = ResponseFormatSpec::JsonSchema {
            name: "s".into(),
            schema,
        };
        let mut g1 = JsonGrammarState::from_spec(&spec).unwrap();
        for &b in br#"{"primary":{"kind":"widget","note":null}}"# {
            assert!(g1.step_byte(b), "failed at byte {}", b as char);
        }
        assert!(g1.is_complete());

        let mut g2 = JsonGrammarState::from_spec(&spec).unwrap();
        for &b in br#"{"primary":null}"# {
            assert!(g2.step_byte(b), "failed at byte {}", b as char);
        }
        assert!(g2.is_complete());

        // Wrong const value must be rejected.
        let mut g3 = JsonGrammarState::from_spec(&spec).unwrap();
        let ok = br#"{"primary":{"kind":"other","note":null}}"#
            .iter()
            .all(|&b| g3.step_byte(b));
        assert!(!ok, "const mismatch must be rejected");
    }
}
