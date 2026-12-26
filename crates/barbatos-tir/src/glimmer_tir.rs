//! ATEM tool-call parsing and channel-scoped streaming detection for Muse Glimmer 1.5.
//!
//! Mirrors the `_decode_value` / ATEM regex contract from vLLM's
//! `muse_glimmer_tool_parser.py` and feeds Barbatos's existing `TirSessionFsm`
//! with completed tool calls from tool-addressed `<|start|>assistant to=<tool>`
//! messages. ATEM markup echoed inside `to=self`, `to=user`, `to=commentary`,
//! or unframed text is never treated as a tool call.

use std::collections::HashMap;

use regex::Regex;
use serde_json::{Map, Value};

use crate::fsm::ToolCall;

pub const ATEM_FUNCTION_CALLS_OPEN: &str = "<atem:function_calls>";
pub const ATEM_FUNCTION_CALLS_CLOSE: &str = "</atem:function_calls>";
pub const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
pub const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
pub const ATEM_PARAMETER_OPEN: &str = "<atem:parameter";
pub const ATEM_PARAMETER_CLOSE: &str = "</atem:parameter>";

pub const GLIMMER_EOM: &str = "<|eom|>";
pub const GLIMMER_EOT: &str = "<|eot|>";
pub const GLIMMER_START: &str = "<|start|>";
pub const GLIMMER_MESSAGE: &str = "<|message|>";

/// JSON-decode an ATEM parameter value when possible, else keep the raw string
/// verbatim. Exact port of `_decode_value` (`x-parser: json`, `allow_non_json`).
pub fn decode_parameter_value(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) => v,
        Err(_) => Value::String(raw.to_string()),
    }
}

/// Declared JSON-Schema types for tool parameters: tool name -> parameter
/// name -> declared `type` (e.g. `"string"`, `"integer"`). Built from the
/// same tool definitions the model was shown (see
/// [`tool_param_types`]); the ATEM parser consults it before coercing.
pub type ToolParamTypes = HashMap<String, HashMap<String, String>>;

/// Extract declared parameter types from OpenAI-style tool definitions
/// (`{"type":"function","function":{"name":...,"parameters":{...}}}` or the
/// bare `{"name":...,"parameters":...}` form). A parameter whose schema type
/// is an array (e.g. `["string","null"]`) records its first non-`"null"`
/// entry. Tools or parameters without a readable string type are skipped,
/// which preserves the legacy schema-blind behavior for them.
pub fn tool_param_types(tools: &[Value]) -> ToolParamTypes {
    let mut out: ToolParamTypes = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(props) = func
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        let entry = out.entry(name.to_string()).or_default();
        for (param, schema) in props {
            let ty = match schema.get("type") {
                Some(Value::String(t)) => Some(t.clone()),
                Some(Value::Array(ts)) => ts
                    .iter()
                    .filter_map(Value::as_str)
                    .find(|t| *t != "null")
                    .map(str::to_string),
                _ => None,
            };
            if let Some(ty) = ty {
                entry.insert(param.clone(), ty);
            }
        }
    }
    out
}

/// Schema-aware variant of [`decode_parameter_value`]: when the parameter is
/// declared `string`, the raw text is the value, verbatim — `"90210"` stays
/// the string `"90210"`, `"true"` stays `"true"`, and a JSON-looking string
/// (e.g. the contents of a `package.json`) is never re-parsed into an object.
/// Any other (or unknown) declared type keeps the legacy JSON-decode
/// behavior, which already agrees with the declared type for well-formed
/// model output.
pub fn decode_parameter_value_typed(raw: &str, declared: Option<&str>) -> Value {
    if declared == Some("string") {
        return Value::String(raw.to_string());
    }
    decode_parameter_value(raw)
}

struct AtemRegexes {
    invoke: Regex,
    name: Regex,
    param: Regex,
}

impl AtemRegexes {
    fn new() -> Self {
        Self {
            invoke: Regex::new(r"(?s)<atem:invoke\b.*?</atem:invoke>")
                .expect("valid ATEM invoke regex"),
            name: Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)""#)
                .expect("valid ATEM name regex"),
            param: Regex::new(
                r#"(?s)<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>"#,
            )
            .expect("valid ATEM parameter regex"),
        }
    }

    fn parse_invokes(&self, text: &str) -> Vec<ToolCall> {
        self.parse_invokes_typed(text, &ToolParamTypes::new())
    }

    fn parse_invokes_typed(&self, text: &str, types: &ToolParamTypes) -> Vec<ToolCall> {
        let mut out = Vec::new();
        for m in self.invoke.find_iter(text) {
            let raw = m.as_str();
            let Some(name_cap) = self.name.captures(raw) else {
                continue;
            };
            let name = name_cap
                .get(1)
                .map(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let mut args = Map::new();
            for pm in self.param.captures_iter(raw) {
                let key = pm.name("key").map(|x| x.as_str()).unwrap_or("");
                let value = pm.name("value").map(|x| x.as_str()).unwrap_or("");
                if key.is_empty() {
                    continue;
                }
                let declared = types
                    .get(&name)
                    .and_then(|params| params.get(key))
                    .map(String::as_str);
                args.insert(
                    key.to_string(),
                    decode_parameter_value_typed(value, declared),
                );
            }
            out.push(ToolCall {
                name,
                arguments: Value::Object(args),
                raw_payload: raw.to_string(),
            });
        }
        out
    }
}

/// Extract every complete `<atem:invoke>...</atem:invoke>` block from `text`
/// into [`crate::fsm::ToolCall`]s. Parameter values are JSON-decoded when valid
/// JSON and preserved as raw strings otherwise.
pub fn parse_atem_tool_calls(text: &str) -> Vec<ToolCall> {
    AtemRegexes::new().parse_invokes(text)
}

/// Parse a single parameter value (public helper mirroring `_decode_value`).
pub fn parse_atem_parameter_value(raw: &str) -> Value {
    decode_parameter_value(raw)
}

/// Extract complete invokes from one tool-channel body.
/// Like [`parse_atem_tool_calls`], but parameters declared `string` in
/// `types` are kept as raw strings instead of being JSON-coerced.
pub fn parse_atem_tool_calls_typed(text: &str, types: &ToolParamTypes) -> Vec<ToolCall> {
    AtemRegexes::new().parse_invokes_typed(text, types)
}

pub fn parse_atem_body(body: &str) -> Vec<ToolCall> {
    AtemRegexes::new().parse_invokes(body)
}

/// True when `body` contains at least one complete `<atem:invoke>` element.
pub fn has_complete_atem_invoke(text: &str) -> bool {
    let re = AtemRegexes::new();
    re.name.is_match(text) && re.invoke.is_match(text)
}

// ---------------------------------------------------------------------------
// Channel-scoped streaming detector
// ---------------------------------------------------------------------------

struct Seg<'a> {
    rcpt: Option<String>,
    body: &'a str,
    complete: bool,
}

/// The markers that can end a message. A call is reported only when its message has ended.
const MESSAGE_ENDS: [&str; 3] = [GLIMMER_EOM, GLIMMER_EOT, GLIMMER_MESSAGE];

/// True when one of `markers` was completed by the text from byte `before` on. Every marker ends
/// in `>`, so looking back from each new `>` finds it, also when it arrived in several pieces.
fn marker_arrived(text: &str, before: usize, markers: &[&str]) -> bool {
    let bytes = text.as_bytes();
    (before..bytes.len())
        .any(|at| bytes[at] == b'>' && markers.iter().any(|m| bytes[..=at].ends_with(m.as_bytes())))
}

/// Streaming detector for Muse Glimmer tool calls.
///
/// Feed decoded text chunks; returns complete tool calls from tool-addressed
/// messages (`to=<tool><|message|>...<|eom|>`), including parallel calls spread
/// across consecutive `<|eom|>` messages. Channel-scoped: `to=self`,
/// `to=user`, `to=commentary`, and unframed text never trigger a tool call.
pub struct GlimmerTirDetector {
    text: String,
    emitted_calls: usize,
    /// Bytes of answer text looked at so far; the work must not grow with the square of the turn.
    #[cfg(test)]
    bytes_read: usize,
    header_re: Regex,
    end_re: Regex,
    atem: AtemRegexes,
    param_types: ToolParamTypes,
}

impl Default for GlimmerTirDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl GlimmerTirDetector {
    pub fn new() -> Self {
        Self {
            text: String::new(),
            emitted_calls: 0,
            #[cfg(test)]
            bytes_read: 0,
            header_re: Regex::new(
                r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>",
            )
            .expect("valid header regex"),
            end_re: Regex::new(r"<\|eom\|>|<\|eot\|>").expect("valid end regex"),
            atem: AtemRegexes::new(),
            param_types: ToolParamTypes::new(),
        }
    }

    /// Supply the declared parameter types for the tools in this session
    /// (from [`tool_param_types`] over the rendered tool definitions).
    /// Parameters declared `string` are then kept verbatim instead of being
    /// JSON-coerced during ATEM parsing.
    pub fn set_param_types(&mut self, types: ToolParamTypes) {
        self.param_types = types;
    }

    pub fn reset(&mut self) {
        self.text.clear();
        self.emitted_calls = 0;
    }

    pub fn current_text(&self) -> &str {
        &self.text
    }

    fn segment<'a>(&self, text: &'a str) -> Vec<Seg<'a>> {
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
            let mut complete;
            let body_end;
            let next_pos;
            match (endm, nxt) {
                (Some(e), Some(nx)) if nx.start() < e.start() => {
                    body_end = nx.start();
                    complete = true;
                    next_pos = nx.start();
                }
                (Some(e), _) => {
                    body_end = e.start();
                    complete = true;
                    next_pos = e.end();
                }
                (None, Some(nx)) => {
                    body_end = nx.start();
                    complete = true;
                    next_pos = nx.start();
                }
                (None, None) => {
                    body_end = n;
                    complete = false;
                    next_pos = n;
                }
            }
            let mut body = &text[body_start..body_end];
            if let Some(idx) = body.find(GLIMMER_START) {
                body = &body[..idx];
                complete = false;
            }
            out.push(Seg {
                rcpt: self
                    .header_re
                    .captures(&text[header.start()..header.end()])
                    .and_then(|c| c.name("rcpt").map(|m| m.as_str().to_string())),
                body,
                complete,
            });
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }
        out
    }

    fn is_tool_recipient(rcpt: Option<&str>) -> bool {
        match rcpt {
            Some(r) => !matches!(r, "self" | "user" | "commentary"),
            None => false,
        }
    }

    fn collect(&self, include_open: bool) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        for seg in self.segment(&self.text) {
            if !Self::is_tool_recipient(seg.rcpt.as_deref()) {
                continue;
            }
            if !seg.complete && !include_open {
                continue;
            }
            calls.extend(self.atem.parse_invokes_typed(seg.body, &self.param_types));
        }
        calls
    }

    fn emit(&mut self, include_open: bool) -> Vec<ToolCall> {
        #[cfg(test)]
        {
            self.bytes_read += self.text.len();
        }
        let calls = self.collect(include_open);
        if calls.len() > self.emitted_calls {
            let new_calls = calls[self.emitted_calls..].to_vec();
            self.emitted_calls = calls.len();
            new_calls
        } else {
            Vec::new()
        }
    }

    /// Feed decoded text; returns newly completed tool calls (once each).
    pub fn feed(&mut self, chunk: &str) -> Vec<ToolCall> {
        let before = self.text.len();
        self.text.push_str(chunk);
        #[cfg(test)]
        {
            self.bytes_read += chunk.len();
        }
        // Until a message ends, new text cannot complete a call: do not read the turn again.
        if !marker_arrived(&self.text, before, &MESSAGE_ENDS) {
            return Vec::new();
        }
        self.emit(false)
    }

    /// Flush at end-of-stream, including a final tool message that never saw `<|eom|>`.
    pub fn flush(&mut self) -> Vec<ToolCall> {
        self.emit(true)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call_body(invoke: &str) -> String {
        format!("<atem:function_calls>\n{invoke}\n</atem:function_calls>")
    }

    #[test]
    fn decodes_scalar_list_object_and_preserves_raw_strings() {
        assert_eq!(decode_parameter_value("true"), json!(true));
        assert_eq!(decode_parameter_value("false"), json!(false));
        assert_eq!(decode_parameter_value("null"), json!(null));
        assert_eq!(decode_parameter_value("42"), json!(42));
        assert_eq!(decode_parameter_value("-3.5"), json!(-3.5));
        assert_eq!(decode_parameter_value("hello"), json!("hello"));
        assert_eq!(decode_parameter_value("[\"a\", 1]"), json!(["a", 1]));
        assert_eq!(
            decode_parameter_value("{\"b\": 2, \"a\": 1}"),
            json!({"a": 1, "b": 2})
        );
        assert_eq!(
            decode_parameter_value("line1\nline2\n\"quoted\""),
            json!("line1\nline2\n\"quoted\"")
        );
        // Numeric-looking strings with leading zeros are not valid JSON -> raw.
        assert_eq!(decode_parameter_value("007"), json!("007"));
    }

    #[test]
    fn parses_multi_param_multiline_invoke_verbatim() {
        let text = call_body(
            "<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/tmp/out.txt</atem:parameter>\n<atem:parameter name=\"content\">first line\nsecond line\n\"quoted\" text\n</atem:parameter>\n<atem:parameter name=\"flags\">[\"a\", \"b\"]</atem:parameter>\n<atem:parameter name=\"meta\">{\"z\": 1, \"a\": true}</atem:parameter>\n</atem:invoke>",
        );
        let calls = parse_atem_tool_calls(&text);
        assert_eq!(calls.len(), 1);
        let c = &calls[0];
        assert_eq!(c.name, "write_file");
        assert_eq!(c.arguments["path"], json!("/tmp/out.txt"));
        assert_eq!(
            c.arguments["content"],
            json!("first line\nsecond line\n\"quoted\" text\n")
        );
        assert_eq!(c.arguments["flags"], json!(["a", "b"]));
        assert_eq!(c.arguments["meta"], json!({"a": true, "z": 1}));
        assert!(c
            .raw_payload
            .starts_with("<atem:invoke name=\"write_file\">"));
        assert!(c.raw_payload.ends_with("</atem:invoke>"));
    }

    #[test]
    fn parses_multiple_invokes_and_malformed_rejected_cleanly() {
        let text = call_body(
            "<atem:invoke name=\"a\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>\n<atem:invoke name=\"b\"><atem:parameter name=\"y\">two</atem:parameter></atem:invoke>",
        );
        let calls = parse_atem_tool_calls(&text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[0].arguments["x"], json!(1));
        assert_eq!(calls[1].name, "b");
        assert_eq!(calls[1].arguments["y"], json!("two"));

        // Unclosed invoke: no complete block -> no calls, no panic.
        assert!(
            parse_atem_tool_calls("<atem:invoke name=\"a\"><atem:parameter name=\"x\">1")
                .is_empty()
        );
        // Missing name attribute: skipped.
        assert!(parse_atem_tool_calls(
            "<atem:invoke><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>"
        )
        .is_empty());
        // Unclosed parameter is ignored; invoke still complete with remaining params.
        let calls = parse_atem_tool_calls(
            "<atem:invoke name=\"a\"><atem:parameter name=\"bad\">oops</atem:invoke>",
        );
        assert_eq!(calls.len(), 1);
        assert!(calls[0].arguments.as_object().unwrap().is_empty());
        // Empty/garbage text.
        assert!(parse_atem_tool_calls("").is_empty());
        assert!(parse_atem_tool_calls("<atem:function_calls></atem:function_calls>").is_empty());
    }

    #[test]
    fn detector_parses_tool_channel_and_ignores_channel_echoes() {
        let atem = call_body(
            "<atem:invoke name=\"read_file\"><atem:parameter name=\"path\">x.txt</atem:parameter></atem:invoke>",
        );
        let turn = format!(
            " to=self<|message|>I will call {atem}<|eom|><|start|>assistant to=user<|message|>here is an example {atem}<|eom|><|start|>assistant to=commentary<|message|>{atem}<|eom|><|start|>assistant to=read_file<|message|>{atem}<|eom|>"
        );
        let mut det = GlimmerTirDetector::new();
        let calls = det.feed(&turn);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, json!({"path": "x.txt"}));
        // No duplicates on repeat feed.
        assert!(det.feed("").is_empty());
    }

    #[test]
    fn detector_streams_byte_chunks_and_multiple_parallel_messages() {
        let c1 = call_body(
            "<atem:invoke name=\"search_files\"><atem:parameter name=\"pattern\">TODO</atem:parameter></atem:invoke>",
        );
        let c2 = call_body(
            "<atem:invoke name=\"terminal\"><atem:parameter name=\"command\">ls -la</atem:parameter></atem:invoke>",
        );
        let turn = format!(
            " to=self<|message|>plan<|eom|><|start|>assistant to=search_files<|message|>{c1}<|eom|><|start|>assistant to=terminal<|message|>{c2}<|eom|>"
        );
        let mut det = GlimmerTirDetector::new();
        let mut got = Vec::new();
        for chunk in turn.as_bytes().chunks(5) {
            let s = std::str::from_utf8(chunk).unwrap();
            got.extend(det.feed(s));
        }
        let names: Vec<String> = got.iter().map(|c| c.name.clone()).collect();
        assert_eq!(
            names,
            vec!["search_files".to_string(), "terminal".to_string()]
        );
        assert_eq!(got[0].arguments, json!({"pattern": "TODO"}));
        assert_eq!(got[1].arguments, json!({"command": "ls -la"}));
    }

    #[test]
    fn detector_waits_for_complete_tool_message_then_flushes() {
        let atem = call_body(
            "<atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a</atem:parameter></atem:invoke>",
        );
        let mut det = GlimmerTirDetector::new();
        // Open tool message: invoke complete but no <|eom|> yet -> wait.
        assert!(det
            .feed(&format!("<|start|>assistant to=read_file<|message|>{atem}"))
            .is_empty());
        let calls = det.feed("<|eom|>");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        // If stream ends without eom, flush still yields the complete invoke.
        let mut det2 = GlimmerTirDetector::new();
        assert!(det2
            .feed(&format!("<|start|>assistant to=read_file<|message|>{atem}"))
            .is_empty());
        let flushed = det2.flush();
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].name, "read_file");
    }

    #[test]
    fn detector_handles_unterminated_reasoning_and_frameless_echo() {
        let atem = call_body(
            "<atem:invoke name=\"read_file\"><atem:parameter name=\"path\">z</atem:parameter></atem:invoke>",
        );
        let mut det = GlimmerTirDetector::new();
        // Unterminated to=self followed directly by tool header.
        let calls = det.feed(&format!(
            " to=self<|message|>thinking about {atem} to=read_file<|message|>{atem}<|eot|>"
        ));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"path": "z"}));

        // No channel header at all -> never treated as a tool call.
        let mut det = GlimmerTirDetector::new();
        assert!(det.feed(atem.as_str()).is_empty());
        assert!(det.flush().is_empty());
        // Reset clears state.
        det.reset();
        assert!(det.current_text().is_empty());
    }

    /// The detector as it was: every piece reads the whole turn again.
    fn feed_by_full_read(det: &mut GlimmerTirDetector, piece: &str) -> Vec<ToolCall> {
        det.text.push_str(piece);
        det.emit(false)
    }

    fn next_random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as usize
    }

    fn random_turn(seed: &mut u64) -> String {
        const PARTS: [&str; 34] = [
            "<|start|>assistant", "<|start|>", " to=self", " to=user", " to=read_file", " to=calc",
            "<|message|>", "<|message|>", "<|message|>", "<|eom|>", "<|eot|>", "<|", "|>", "<|sta",
            "rt|>", "<|eo", "m|>", ">", " ", "\n", "to=a", "hi", "日本", "👩‍💻",
            "<atem:function_calls>", "<atem:invoke name=\"read_file\">", "<atem:invoke>",
            "<atem:parameter name=\"path\">", "</atem:parameter>", "</atem:invoke>",
            "</atem:invoke", "<atem:invoke name=\"calc\"></atem:invoke>", "</atem:function_calls>",
            "<|start|>assistant to=read_file<|message|><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">ä b</atem:parameter></atem:invoke><|eom|>",
        ];
        (0..2 + next_random(seed) % 40)
            .map(|_| PARTS[next_random(seed) % PARTS.len()])
            .collect()
    }

    fn compare_with_full_read(turns: usize) {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut found = 0;
        for _ in 0..turns {
            let turn = random_turn(&mut seed);
            let chars: Vec<char> = turn.chars().collect();
            let mut old = GlimmerTirDetector::new();
            let mut new = GlimmerTirDetector::new();
            let mut at = 0;
            while at < chars.len() {
                // Zero characters is an empty piece.
                let n = (next_random(&mut seed) % 10).min(chars.len() - at);
                let piece: String = chars[at..at + n].iter().collect();
                at += n;
                let (a, b) = (feed_by_full_read(&mut old, &piece), new.feed(&piece));
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "{turn:?} at {at}");
                found += a.len();
                if next_random(&mut seed).is_multiple_of(50) {
                    // The stream can end, or be flushed, at any place.
                    let (a, b) = (old.flush(), new.flush());
                    assert_eq!(
                        format!("{a:?}"),
                        format!("{b:?}"),
                        "{turn:?} flushed at {at}"
                    );
                    found += a.len();
                }
            }
            assert_eq!(
                format!("{:?}", old.flush()),
                format!("{:?}", new.flush()),
                "{turn:?}"
            );
        }
        assert!(found > turns / 2, "only {found} calls in {turns} turns");
    }

    #[test]
    fn detector_reports_the_same_calls_as_a_full_read_of_every_piece() {
        compare_with_full_read(600);
    }

    /// Same with many more turns. Run it with `--release -- --ignored`.
    #[test]
    #[ignore = "long; the short version always runs"]
    fn detector_reports_the_same_calls_as_a_full_read_of_every_piece_long() {
        compare_with_full_read(200_000);
    }

    #[test]
    fn string_declared_parameters_are_never_json_coerced() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "send_package",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "zip": { "type": "string" },
                        "fragile": { "type": "string" },
                        "manifest": { "type": "string" },
                        "count": { "type": "integer" }
                    }
                }
            }
        })];
        let types = tool_param_types(&tools);
        let text = "<atem:function_calls><atem:invoke name=\"send_package\">".to_string()
            + "<atem:parameter name=\"zip\">90210</atem:parameter>"
            + "<atem:parameter name=\"fragile\">true</atem:parameter>"
            + "<atem:parameter name=\"manifest\">{\"name\": \"widget\"}</atem:parameter>"
            + "<atem:parameter name=\"count\">3</atem:parameter>"
            + "</atem:invoke></atem:function_calls>";
        let calls = parse_atem_tool_calls_typed(&text, &types);
        assert_eq!(calls.len(), 1);
        let args = &calls[0].arguments;
        assert_eq!(args["zip"], Value::String("90210".to_string()));
        assert_eq!(args["fragile"], Value::String("true".to_string()));
        assert_eq!(
            args["manifest"],
            Value::String("{\"name\": \"widget\"}".to_string())
        );
        assert_eq!(args["count"], serde_json::json!(3));
        // Without schema knowledge the legacy coercion still applies.
        let blind = parse_atem_tool_calls(&text);
        assert_eq!(blind[0].arguments["zip"], serde_json::json!(90210));
        assert_eq!(blind[0].arguments["fragile"], serde_json::json!(true));
    }

    #[test]
    fn detector_applies_param_types_from_feed() {
        let mut det = GlimmerTirDetector::new();
        let tools = vec![serde_json::json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": { "zip": { "type": ["string", "null"] } }
            }
        })];
        det.set_param_types(tool_param_types(&tools));
        let calls = det.feed(
            "<|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"zip\">90210</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments["zip"],
            Value::String("90210".to_string())
        );
    }
    #[test]
    fn detector_work_grows_with_the_turn_and_not_with_its_square() {
        let read_for = |kib: usize| {
            let mut det = GlimmerTirDetector::new();
            assert!(det.feed(" to=self<|message|>plan<|eom|>").is_empty());
            assert!(det
                .feed("<|start|>assistant to=write_file<|message|><atem:invoke name=\"write_file\"><atem:parameter name=\"content\">")
                .is_empty());
            for _ in 0..kib * 256 {
                assert!(det.feed("a>ü").is_empty());
            }
            assert_eq!(det.feed("</atem:parameter></atem:invoke><|eot|>").len(), 1);
            det.bytes_read
        };
        let (small, large) = (read_for(16), read_for(64));
        assert!(
            large < small * 5,
            "{small} bytes read for 16 KiB, {large} for 64 KiB"
        );
        assert!(
            large < 4 * 64 * 1024,
            "{large} bytes read for a 64 KiB call"
        );
    }
}
