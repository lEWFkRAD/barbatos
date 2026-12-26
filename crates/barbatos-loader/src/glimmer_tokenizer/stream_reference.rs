//! The stream parser as it was before it stopped re-reading the whole turn for every piece.
//! Kept unchanged, for tests only: `stream_tests` compares the parser in use with it at every step.
//! Only `restart` is new.

use super::{
    GlimmerParseEvent, ATEM_FUNCTION_CALLS_OPEN, ATEM_INVOKE_OPEN, GLIMMER_STRUCTURAL_MARKERS,
    MAX_MARKER_LEN,
};
use regex::Regex;
use serde_json::Value;

#[derive(Debug, Clone)]
struct Segment<'a> {
    rcpt: Option<String>,
    body: &'a str,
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

pub(super) struct ReferenceParser {
    text: String,
    emitted_reasoning: String,
    emitted_content: String,
    emitted_commentary: String,
    emitted_tool_calls: usize,
    /// When `Some(rcpt)`, the prompt already pre-opened `to=<rcpt><|message|>`,
    /// so raw tokens at the head of the stream belong to `<rcpt>` (`final`/`user`
    /// or a forced tool name).
    initial_recipient: Option<String>,
    header_re: Regex,
    end_re: Regex,
    tail_header_re: Regex,
    invoke_re: Regex,
    name_re: Regex,
    param_re: Regex,
}

impl ReferenceParser {
    /// Back to an empty turn. Building the regexes again for each test turn is slow.
    pub(super) fn restart(&mut self, initial_recipient: Option<String>) {
        self.text.clear();
        self.emitted_reasoning.clear();
        self.emitted_content.clear();
        self.emitted_commentary.clear();
        self.emitted_tool_calls = 0;
        self.initial_recipient = initial_recipient;
    }

    /// Parser for prompts that optionally pre-opened `to=<recipient><|message|>`.
    pub(super) fn new_with_recipient(initial_recipient: Option<String>) -> Self {
        Self {
            text: String::new(),
            emitted_reasoning: String::new(),
            emitted_content: String::new(),
            emitted_commentary: String::new(),
            emitted_tool_calls: 0,
            initial_recipient,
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
            let name = name_cap
                .get(1)
                .map(|x| x.as_str())
                .unwrap_or("")
                .to_string();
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
                args_json
                    .push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                args_json.push(':');
                args_json
                    .push_str(&serde_json::to_string(v).unwrap_or_else(|_| "null".to_string()));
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

    fn classify(
        &self,
        text: &str,
        allow_untrimmed_open: bool,
    ) -> (String, String, String, Vec<ParsedToolCall>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut commentary = String::new();
        let mut calls = Vec::new();
        // When a channel header was pre-opened in the prompt, synthesize it so
        // leading tokens are parsed under that exact recipient.
        let prefixed;
        let text = if let Some(ref rcpt) = self.initial_recipient {
            prefixed = format!("<|start|>assistant to={rcpt}<|message|>{text}");
            prefixed.as_str()
        } else {
            text
        };
        for seg in self.segment(text) {
            let body = if !seg.closed && !allow_untrimmed_open {
                trim_open_body(seg.body, &self.tail_header_re)
            } else {
                seg.body.to_string()
            };
            match seg.rcpt.as_deref() {
                Some("self") => reasoning.push_str(&body),
                Some("commentary") => commentary.push_str(&body),
                None | Some("user") | Some("final") => content.push_str(&body),
                Some(tool) => {
                    // Tool-call channel: emit only complete <atem:invoke> blocks while
                    // streaming; on finish(), surface any truncated trailing invoke so
                    // clients do not silently stop on a preceding commentary line.
                    calls.extend(self.parse_invokes_with_truncation(
                        seg.body,
                        tool,
                        allow_untrimmed_open,
                    ));
                }
            }
        }
        (reasoning, content, commentary, calls)
    }

    fn emit(&mut self, allow_untrimmed_open: bool) -> Vec<GlimmerParseEvent> {
        let (reasoning, content, commentary, calls) =
            self.classify(&self.text, allow_untrimmed_open);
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
    pub(super) fn feed(&mut self, delta: &str) -> Vec<GlimmerParseEvent> {
        if !delta.is_empty() {
            self.text.push_str(delta);
        }
        self.emit(false)
    }

    /// Finalize the stream, flushing any held-back tail of an open channel.
    pub(super) fn finish(&mut self) -> Vec<GlimmerParseEvent> {
        self.emit(true)
    }
}

/// Monotonic-prefix guard mirroring vLLM's `curr.startswith(emitted) and len >`.
fn reason_is_prefix(emitted: &str, current: &str) -> bool {
    current.starts_with(emitted)
}
