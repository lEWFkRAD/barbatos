//! ATEM tool-call parsing and channel-scoped streaming detection for Muse Glimmer 1.5.
//!
//! Mirrors the `_decode_value` / ATEM regex contract from vLLM's
//! `muse_glimmer_tool_parser.py` and feeds Barbatos's existing `TirSessionFsm`
//! with completed tool calls from tool-addressed `<|start|>assistant to=<tool>`
//! messages. ATEM markup echoed inside `to=self`, `to=user`, `to=commentary`,
//! or unframed text is never treated as a tool call.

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
                args.insert(key.to_string(), decode_parameter_value(value));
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

/// Streaming detector for Muse Glimmer tool calls.
///
/// Feed decoded text chunks; returns complete tool calls from tool-addressed
/// messages (`to=<tool><|message|>...<|eom|>`), including parallel calls spread
/// across consecutive `<|eom|>` messages. Channel-scoped: `to=self`,
/// `to=user`, `to=commentary`, and unframed text never trigger a tool call.
pub struct GlimmerTirDetector {
    text: String,
    emitted_calls: usize,
    header_re: Regex,
    end_re: Regex,
    atem: AtemRegexes,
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
            header_re: Regex::new(
                r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>",
            )
            .expect("valid header regex"),
            end_re: Regex::new(r"<\|eom\|>|<\|eot\|>").expect("valid end regex"),
            atem: AtemRegexes::new(),
        }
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
            calls.extend(self.atem.parse_invokes(seg.body));
        }
        calls
    }

    fn emit(&mut self, include_open: bool) -> Vec<ToolCall> {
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
        if !chunk.is_empty() {
            self.text.push_str(chunk);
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
        assert!(c.raw_payload.starts_with("<atem:invoke name=\"write_file\">"));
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
        assert!(parse_atem_tool_calls("<atem:invoke name=\"a\"><atem:parameter name=\"x\">1").is_empty());
        // Missing name attribute: skipped.
        assert!(parse_atem_tool_calls("<atem:invoke><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>").is_empty());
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
        assert_eq!(names, vec!["search_files".to_string(), "terminal".to_string()]);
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
}
