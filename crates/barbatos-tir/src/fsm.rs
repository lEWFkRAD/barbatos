//! Native In-Loop Tool-Integrated Reasoning (TIR) Finite-State Machine.
//!
//! Responsibilities:
//! - Streaming tool-call trigger detection for Inkling-2 `<|content_tool_call|>...<|end_message|>`,
//!   `<|content_invoke_tool_json|>...<|end_message|>`, and standalone JSON tool calls.
//! - Dispatch routing per tool call: `InterceptTier0`, `InterceptTier1`, `InterceptTier1Calc`,
//!   `ForkThink(tasks)`, `RefusedTier1`, or `PassThroughToOuter`.
//! - Hop history tracking, failure-streak detection, automatic KV rollback (`min_tokens_burned: 32`,
//!   excluding `sandbox_test` and `sandbox_shell`), and deep-turn KV folding (`>= 4` hops AND
//!   older hops `>= 1200` tokens).
//! - Modesty-compatible inline SSE telemetry formatting matching `TirEventParser` in `modesty-core`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::batch::{default_max_batch_size, parse_tool_batch_json, TirBatchJournalEntry};
use crate::security::{
    build_cua_inspect_params, classify_readonly_terminal, classify_readonly_terminal_chain,
    is_denied_sensitive_path, is_denied_sensitive_path_in_cwd, is_readonly_execute_code,
};
use crate::tier0::extract_calc_arg;
use crate::worker_client::DEFAULT_WORKER_TIMEOUT;

/// Inkling-2 special tokens recognized by the streaming tool-call detector.
pub const TAG_CONTENT_TOOL_CALL: &str = "<|content_tool_call|>";
pub const TAG_CONTENT_TOOL_BATCH: &str = "<|content_tool_batch|>";
pub const TAG_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TAG_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const TAG_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const TAG_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const TAG_CONTENT_THOUGHT_LEGACY: &str = "<|content_thought|>";
pub const TAG_MESSAGE_MODEL: &str = "<|message_model|>";
pub const TAG_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const TAG_CONTENT_TEXT: &str = "<|content_text|>";
pub const TAG_END_MESSAGE: &str = "<|end_message|>";
pub const TAG_END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// Tier-0 stateless/public tool names.
pub const TIER0_TOOL_NAMES: &[&str] = &["python_calc", "calc", "ctx_grep", "ctx_lines", "ctx_info"];

/// Tier-1 host-local native kernel syscalls.
pub const TIER1_KERNEL_NAMES: &[&str] = &[
    "fs_inspect",
    "kb_recall",
    "sys_probe",
    "cua_inspect",
    "sight_pointer",
    "sight_read_region",
    "fork_think",
    "motor_consult",
    "motor_delegate",
    "sandbox_patch",
    "sandbox_test",
    "sandbox_diff",
    "sandbox_shell",
];

/// Read-only Tier-1 syscall that returns image pixels instead of text. Kept out of
/// [`TIER1_KERNEL_NAMES`] because only backends that can splice vision rows into a live
/// turn may intercept it (see [`TirSessionConfig::view_image_enabled`]).
pub const VIEW_IMAGE_TOOL_NAME: &str = "view_image";

/// Subset of Tier-1 kernel syscalls that mutate state or execute arbitrary code;
/// refused when `TirSessionConfig::readonly_only` is set (`X-Barbatos-Tir-Policy: readonly`).
pub const TIER1_MUTATING_NAMES: &[&str] = &["sandbox_patch", "sandbox_test", "sandbox_shell"];

/// Outer harness (Hermes/Modesty) tools eligible for transparent strictly-read-only interception.
pub const INTERCEPT_CANDIDATE_TOOLS: &[&str] = &[
    "read_file",
    "search_files",
    "skill_view",
    "skills_list",
    "session_search",
    "hindsight_recall",
    "memory",
    "terminal",
    "execute_code",
];

/// TIR operating mode for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TirMode {
    #[default]
    Off,
    Kernel,
    Intercept,
    Both,
    KernelMerge,
}

impl TirMode {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "0" => Some(Self::Off),
            "kernel" => Some(Self::Kernel),
            "intercept" => Some(Self::Intercept),
            "both" => Some(Self::Both),
            "kernel_merge" | "kernel-merge" => Some(Self::KernelMerge),
            _ => None,
        }
    }

    pub fn kernel_enabled(self) -> bool {
        matches!(self, Self::Kernel | Self::Both | Self::KernelMerge)
    }

    pub fn intercept_enabled(self) -> bool {
        matches!(self, Self::Intercept | Self::Both | Self::KernelMerge)
    }
}

/// Parsed tool call extracted from the model's generated stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    pub raw_payload: String,
}

/// Dispatch decision emitted by `TirSessionFsm` for a single tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TirDispatchDecision {
    InterceptTier0 {
        tool_name: String,
        arguments: Value,
        summary: String,
    },
    InterceptTier1 {
        tool_name: String,
        worker_method: String,
        worker_params: Value,
        summary: String,
    },
    InterceptTier1Calc {
        tool_name: String,
        code: String,
        summary: String,
    },
    ForkThink {
        tasks: Vec<String>,
        max_tokens: usize,
        summary: String,
    },
    /// Dual-Motor Level 1 peer consultation (short second-opinion from Looped Qwen4 / peer motor).
    MotorConsult {
        query: String,
        budget_tokens: usize,
        summary: String,
    },
    /// Dual-Motor Level 1 heavy delegation (deep symbolic/math solve by Looped Qwen4 / peer motor).
    MotorDelegate {
        subproblem: String,
        budget_tokens: usize,
        summary: String,
    },
    /// Prompt-injected / unauthorized Tier-1 kernel syscall — refused before dispatch.
    RefusedTier1 { tool_name: String, reason: String },
    /// Mutating tool call, unknown outer tool, or unauthorized caller — pass straight to Modesty.
    PassThroughToOuter { call: ToolCall, reason: String },
}

/// KV cache maintenance action triggered by the FSM after recording a TIR pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvAction {
    None,
    Rollback {
        min_tokens_burned: usize,
        tokens_reclaimed: usize,
        tool_name: String,
        rollback_index: usize,
        tombstone_block: String,
        telemetry_marker: String,
    },
    Fold {
        hops_compressed: usize,
        older_tokens: usize,
        digest_tokens: usize,
        tokens_saved: usize,
        digest_block: String,
        telemetry_marker: String,
    },
}

/// Result of a single executed tool call within a TIR pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassOutcome {
    pub tool_name: String,
    pub summary: String,
    pub output: String,
    pub latency_ms: f64,
    pub is_tier0: bool,
    pub is_error: bool,
    /// Base64 image bytes returned by `view_image`. Never part of `output`, so pixels cannot
    /// leak into telemetry markers, hop history, or logs.
    #[serde(skip)]
    pub image_b64: Option<std::sync::Arc<str>>,
}

impl PassOutcome {
    pub fn failed(&self) -> bool {
        self.is_error
    }
}

/// Recorded hop entry in the session's TIR hop history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HopRecord {
    pub hop_index: usize,
    pub tool_names: Vec<String>,
    pub summary: String,
    pub output_preview: String,
    pub tokens_burned: usize,
    pub all_failed: bool,
    pub latency_ms: f64,
    pub was_rollback: bool,
}

/// Configuration for `TirSessionFsm`.
/// Read configurable per-branch `fork_think` token ceiling from `BARBATOS_FORK_MAX_TOKENS`
/// (default 2048, clamped 128..=16384).
pub fn default_max_fork_tokens() -> usize {
    std::env::var("BARBATOS_FORK_MAX_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(128, 16_384))
        .unwrap_or(2048)
}

#[derive(Debug, Clone)]
pub struct TirSessionConfig {
    pub mode: TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    /// Roots that read-only outer-tool interception is allowed to touch. When empty,
    /// `BARBATOS_TIR_ALLOWED_ROOTS` (`:`-separated) or `$HOME` is used, matching
    /// `tir_policy.TirPolicy`'s default root. Calls resolving outside these roots are
    /// passed through to the outer harness instead of being intercepted.
    pub allowed_roots: Vec<PathBuf>,
    pub client_tool_names: HashSet<String>,
    pub calc_enabled: bool,
    pub kv_rollback_enabled: bool,
    pub kv_fold_enabled: bool,
    pub rollback_min_tokens: usize,
    pub max_rollbacks: usize,
    pub fold_min_hops: usize,
    pub fold_min_older_tokens: usize,
    pub fold_keep_recent_hops: usize,
    pub max_folds: usize,
    pub max_fork_tasks: usize,
    pub max_fork_tokens: usize,
    pub fork_enabled: bool,
    pub fork_depth: usize,
    /// Inter-motor call depth (0 = external driver; >=1 = callee inside bipartite depth-1 DAG -> blocks nested peer calls!).
    pub call_depth: u8,
    pub max_tir_calls: usize,
    /// When true (`X-Barbatos-Tir-Policy: readonly`), refuse mutating / code-exec
    /// Tier-1 syscalls (`sandbox_patch`, `sandbox_test`, `sandbox_shell`) while
    /// still permitting read-only Tier-0 and Tier-1 introspection tools.
    pub readonly_only: bool,
    /// Hard maximum number of tool calls accepted in a single parallel TIR batch (default 8).
    pub max_batch_size: usize,
    /// Individual per-call timeout applied inside a parallel TIR batch (default 2.5s).
    pub per_call_timeout: Duration,
    /// Intercept `view_image` (default false: backend cannot continue a turn with new images).
    pub view_image_enabled: bool,
}

impl Default for TirSessionConfig {
    fn default() -> Self {
        Self {
            mode: TirMode::Off,
            tier1_authorized: false,
            cwd: None,
            allowed_roots: Vec::new(),
            client_tool_names: HashSet::new(),
            calc_enabled: true,
            kv_rollback_enabled: true,
            kv_fold_enabled: true,
            rollback_min_tokens: 32,
            max_rollbacks: 4,
            fold_min_hops: 4,
            fold_min_older_tokens: 1200,
            fold_keep_recent_hops: 2,
            max_folds: 2,
            max_fork_tasks: 6,
            max_fork_tokens: default_max_fork_tokens(),
            fork_enabled: true,
            fork_depth: 0,
            call_depth: 0,
            max_tir_calls: 24,
            readonly_only: false,
            max_batch_size: default_max_batch_size(),
            per_call_timeout: DEFAULT_WORKER_TIMEOUT,
            view_image_enabled: false,
        }
    }
}

impl TirSessionConfig {
    pub fn kernel_enabled(&self) -> bool {
        self.tier1_authorized && self.mode.kernel_enabled()
    }

    pub fn intercept_enabled(&self) -> bool {
        self.tier1_authorized && self.mode.intercept_enabled()
    }

    pub fn fork_allowed(&self) -> bool {
        self.kernel_enabled() && self.fork_enabled && self.fork_depth < 1
    }
}

// ---------------------------------------------------------------------------
// Streaming Tool-Call Detector
// ---------------------------------------------------------------------------

/// Maximum buffered bytes allowed for a single streaming tool call payload (64 KiB).
const MAX_CALL_BUF_BYTES: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq)]
enum DetectorState {
    Idle,
    /// Inside `<|content_tool_call|>...<|end_message|>` or `<|content_invoke_tool_json|>...<|end_message|>`.
    InTaggedCall {
        header_name: Option<String>,
        overflowed: bool,
    },
    /// Accumulating a standalone JSON object `{ ... }` that looks like a tool call.
    InBareJson {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
}

/// Incremental streaming detector for Inkling-2 tool calls and standalone JSON tool calls.
///
/// Handles arbitrary chunk splitting (including mid-tag splits like `"<|content_"` + `"tool_call|>"`).
#[derive(Debug, Clone)]
pub struct ToolCallDetector {
    state: DetectorState,
    buf: String,
    call_buf: String,
}

impl Default for ToolCallDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallDetector {
    pub fn new() -> Self {
        Self {
            state: DetectorState::Idle,
            buf: String::new(),
            call_buf: String::new(),
        }
    }

    pub fn reset(&mut self) {
        self.state = DetectorState::Idle;
        self.buf.clear();
        self.call_buf.clear();
    }

    /// Feed a newly decoded text chunk and return any complete `ToolCall`s triggered.
    pub fn feed(&mut self, chunk: &str) -> Vec<ToolCall> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.buf.push_str(chunk);

        loop {
            match self.state.clone() {
                DetectorState::Idle => {
                    if !self.step_idle(&mut out) {
                        break;
                    }
                }
                DetectorState::InTaggedCall {
                    header_name,
                    overflowed,
                } => {
                    if !self.step_tagged_call(header_name, overflowed, &mut out) {
                        break;
                    }
                }
                DetectorState::InBareJson {
                    depth,
                    in_string,
                    escaped,
                } => {
                    if !self.step_bare_json(depth, in_string, escaped, &mut out) {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flush any pending buffered call at end-of-stream.
    pub fn flush(&mut self) -> Vec<ToolCall> {
        let mut out = Vec::new();
        match self.state.clone() {
            DetectorState::InTaggedCall {
                header_name,
                overflowed,
            } => {
                if !overflowed && self.call_buf.len() + self.buf.len() <= MAX_CALL_BUF_BYTES {
                    self.call_buf.push_str(&self.buf);
                    if let Some(tc) =
                        parse_tool_call_payload(header_name.as_deref(), &self.call_buf)
                    {
                        out.push(tc);
                    }
                }
                self.buf.clear();
                self.call_buf.clear();
                self.state = DetectorState::Idle;
            }
            DetectorState::InBareJson { .. } => {
                self.call_buf.push_str(&self.buf);
                self.buf.clear();
                if let Some(tc) = parse_bare_json_tool_call(&self.call_buf) {
                    out.push(tc);
                }
                self.call_buf.clear();
                self.state = DetectorState::Idle;
            }
            DetectorState::Idle => {
                let rem = std::mem::take(&mut self.buf);
                if let Some(tc) = parse_bare_json_tool_call(rem.trim()) {
                    out.push(tc);
                }
            }
        }
        out
    }

    fn step_idle(&mut self, _out: &mut Vec<ToolCall>) -> bool {
        // Find the earliest trigger in `self.buf`:
        // 1. `<|content_tool_call|>`
        // 2. `<|content_invoke_tool_json|>` (optionally preceded by `<|message_model|>NAME`)
        // 3. Bare `{` starting a JSON tool call object
        let pos_tool_call = self.buf.find(TAG_CONTENT_TOOL_CALL);
        let pos_invoke_json = self.buf.find(TAG_CONTENT_INVOKE_TOOL_JSON);
        let json_scan = scan_potential_json_tool_start(&self.buf);
        let pos_brace = match json_scan {
            JsonStartScan::Found(p) => Some(p),
            JsonStartScan::Pending(_) | JsonStartScan::None => None,
        };

        let earliest_tag = match (pos_tool_call, pos_invoke_json) {
            (Some(a), Some(b)) => Some((a.min(b), a <= b)),
            (Some(a), None) => Some((a, true)),
            (None, Some(b)) => Some((b, false)),
            (None, None) => None,
        };

        // Prefer tag if it precedes any bare `{`
        if let Some((tag_pos, is_content_tool_call)) = earliest_tag {
            if pos_brace.is_none_or(|b| tag_pos <= b) {
                let tag = if is_content_tool_call {
                    TAG_CONTENT_TOOL_CALL
                } else {
                    TAG_CONTENT_INVOKE_TOOL_JSON
                };
                let prefix = &self.buf[..tag_pos];
                let header_name = extract_header_tool_name(prefix);
                let after = tag_pos + tag.len();
                self.buf.drain(..after);
                self.call_buf.clear();
                self.state = DetectorState::InTaggedCall {
                    header_name,
                    overflowed: false,
                };
                return true;
            }
        }

        if let Some(bpos) = pos_brace {
            // Check if a partial Inkling-2 tag might still be arriving before/at the end if no complete tag yet
            self.buf.drain(..bpos);
            self.call_buf.clear();
            self.state = DetectorState::InBareJson {
                depth: 0,
                in_string: false,
                escaped: false,
            };
            return true;
        }

        // Keep only a suffix that could be a prefix of one of our tags, `<|message_model|>name`,
        // or a partial bare-JSON tool-call prefix like `{"na`.
        let keep = hold_back_len(
            &self.buf,
            &[
                TAG_CONTENT_TOOL_CALL,
                TAG_CONTENT_INVOKE_TOOL_JSON,
                TAG_MESSAGE_MODEL,
            ],
        );
        // Also retain `<|message_model|>short_name` in case `<|content_invoke_tool_json|>` arrives in next chunk
        let keep_with_header = if let Some(hpos) = self.buf.rfind(TAG_MESSAGE_MODEL) {
            let tail = &self.buf[hpos..];
            if tail.len() <= 96 && !tail.contains(TAG_END_MESSAGE) && !tail.contains('\n') {
                tail.len()
            } else {
                keep
            }
        } else {
            keep
        };
        let keep_json = match json_scan {
            JsonStartScan::Pending(pending_pos) => self.buf.len().saturating_sub(pending_pos),
            _ => 0,
        };
        let keep_total = keep_with_header.max(keep_json);

        if self.buf.len() > keep_total {
            let mut drop_len = self.buf.len() - keep_total;
            while drop_len > 0 && !self.buf.is_char_boundary(drop_len) {
                drop_len -= 1;
            }
            self.buf.drain(..drop_len);
        }
        false
    }

    fn step_tagged_call(
        &mut self,
        header_name: Option<String>,
        overflowed: bool,
        out: &mut Vec<ToolCall>,
    ) -> bool {
        if let Some(end_pos) = self.buf.find(TAG_END_MESSAGE) {
            if !overflowed && self.call_buf.len() + end_pos <= MAX_CALL_BUF_BYTES {
                self.call_buf.push_str(&self.buf[..end_pos]);
                if let Some(tc) = parse_tool_call_payload(header_name.as_deref(), &self.call_buf) {
                    out.push(tc);
                }
            }
            self.buf.drain(..end_pos + TAG_END_MESSAGE.len());
            self.call_buf.clear();
            self.state = DetectorState::Idle;
            return !self.buf.is_empty();
        }

        // Hold back partial `<|end_message|>` suffix
        let keep = hold_back_len(&self.buf, &[TAG_END_MESSAGE]);
        if self.buf.len() > keep {
            let mut move_len = self.buf.len() - keep;
            while move_len > 0 && !self.buf.is_char_boundary(move_len) {
                move_len -= 1;
            }
            if overflowed || self.call_buf.len() + move_len > MAX_CALL_BUF_BYTES {
                self.call_buf.clear();
                self.buf.drain(..move_len);
                self.state = DetectorState::InTaggedCall {
                    header_name,
                    overflowed: true,
                };
            } else {
                self.call_buf.push_str(&self.buf[..move_len]);
                self.buf.drain(..move_len);
            }
        }
        false
    }

    fn step_bare_json(
        &mut self,
        mut depth: usize,
        mut in_string: bool,
        mut escaped: bool,
        out: &mut Vec<ToolCall>,
    ) -> bool {
        let mut consumed = 0usize;
        let mut finished = false;
        for (idx, ch) in self.buf.char_indices() {
            consumed = idx + ch.len_utf8();
            self.call_buf.push(ch);
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        finished = true;
                        break;
                    }
                }
                _ => {}
            }
            if self.call_buf.len() > MAX_CALL_BUF_BYTES {
                // Guard against unbounded malformed JSON
                self.buf.drain(..consumed);
                self.call_buf.clear();
                self.state = DetectorState::Idle;
                return !self.buf.is_empty();
            }
        }

        self.buf.drain(..consumed);
        if finished {
            if let Some(tc) = parse_bare_json_tool_call(&self.call_buf) {
                out.push(tc);
            }
            self.call_buf.clear();
            self.state = DetectorState::Idle;
            return !self.buf.is_empty();
        }

        self.state = DetectorState::InBareJson {
            depth,
            in_string,
            escaped,
        };
        false
    }
}

fn hold_back_len(buf: &str, needles: &[&str]) -> usize {
    let mut best = 0usize;
    for &needle in needles {
        let max_k = buf.len().min(needle.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if buf.is_char_boundary(buf.len() - k)
                && needle.is_char_boundary(k)
                && buf.ends_with(&needle[..k])
            {
                if k > best {
                    best = k;
                }
                break;
            }
        }
    }
    best
}

fn extract_header_tool_name(prefix: &str) -> Option<String> {
    let hpos = prefix.rfind(TAG_MESSAGE_MODEL)?;
    let candidate = prefix[hpos + TAG_MESSAGE_MODEL.len()..].trim();
    if !candidate.is_empty()
        && candidate.len() <= 64
        && candidate
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Some(candidate.to_string())
    } else {
        None
    }
}

enum JsonStartScan {
    Found(usize),
    Pending(usize),
    None,
}

fn scan_potential_json_tool_start(buf: &str) -> JsonStartScan {
    let mut search_from = 0usize;
    while let Some(rel) = buf[search_from..].find('{') {
        let pos = search_from + rel;
        let tail = &buf[pos..];
        // Heuristic: only capture bare JSON when it looks like a tool-call envelope (`"name"` or `"tool"`).
        // Hold back if the buffer ends inside a partial key prefix like `{`, `{"`, or `{"na`.
        let prefix_after_brace = tail[1..].trim_start();
        if prefix_after_brace.starts_with("\"name\"")
            || prefix_after_brace.starts_with("\"tool\"")
            || prefix_after_brace.starts_with("\"args\"")
            || prefix_after_brace.starts_with("\"arguments\"")
        {
            return JsonStartScan::Found(pos);
        }
        if tail.len() <= 64
            && ("\"name\"".starts_with(prefix_after_brace)
                || "\"tool\"".starts_with(prefix_after_brace)
                || "\"args\"".starts_with(prefix_after_brace)
                || "\"arguments\"".starts_with(prefix_after_brace))
        {
            return JsonStartScan::Pending(pos);
        }
        search_from = pos + 1;
    }
    JsonStartScan::None
}

fn parse_tool_call_payload(header_name: Option<&str>, raw: &str) -> Option<ToolCall> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Case 1: Full JSON object inside the tag
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(obj) = val.as_object() {
            let name = obj
                .get("name")
                .or_else(|| obj.get("tool"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| header_name.map(String::from))?;

            let arguments = if let Some(args) = obj.get("arguments").or_else(|| obj.get("args")) {
                parse_args_value(args)
            } else {
                // If header provided name and JSON body IS the arguments object directly
                if obj.contains_key("name") || obj.contains_key("tool") {
                    json!({})
                } else {
                    val.clone()
                }
            };
            return Some(ToolCall {
                name,
                arguments,
                raw_payload: trimmed.to_string(),
            });
        }
    }

    // Case 2: `tool_name\n{...json...}` or `tool_name {...json...}`
    if let Some(brace) = trimmed.find('{') {
        let lead = trimmed[..brace].trim();
        let json_part = trimmed[brace..].trim();
        if !lead.is_empty()
            && lead
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            if let Ok(args_val) = serde_json::from_str::<Value>(json_part) {
                return Some(ToolCall {
                    name: lead.to_string(),
                    arguments: parse_args_value(&args_val),
                    raw_payload: trimmed.to_string(),
                });
            }
        }
    }

    None
}

fn parse_bare_json_tool_call(raw: &str) -> Option<ToolCall> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let obj = val.as_object()?;
    let name = obj
        .get("name")
        .or_else(|| obj.get("tool"))
        .and_then(Value::as_str)?
        .trim();
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return None;
    }
    // Require `arguments` or `args` key so ordinary JSON objects with a `"name"` field are NOT false-triggered.
    let args_raw = obj.get("arguments").or_else(|| obj.get("args"))?;
    Some(ToolCall {
        name: name.to_string(),
        arguments: parse_args_value(args_raw),
        raw_payload: trimmed.to_string(),
    })
}

fn parse_args_value(val: &Value) -> Value {
    if val.is_object() {
        return val.clone();
    }
    if let Some(s) = val.as_str() {
        if let Ok(parsed) = serde_json::from_str::<Value>(s.trim()) {
            if parsed.is_object() {
                return parsed;
            }
        }
    }
    json!({})
}

// ---------------------------------------------------------------------------
// Native In-Loop TIR Session FSM
// ---------------------------------------------------------------------------

/// Stateful per-turn TIR Finite-State Machine.
#[derive(Debug, Clone)]
pub struct TirSessionFsm {
    config: TirSessionConfig,
    detector: ToolCallDetector,
    hops: Vec<HopRecord>,
    total_calls: usize,
    failure_streak: usize,
    rollback_count: usize,
    fold_count: usize,
    batch_seq: usize,
    batch_journal: Vec<TirBatchJournalEntry>,
}

impl TirSessionFsm {
    pub fn new(config: TirSessionConfig) -> Self {
        Self {
            config,
            detector: ToolCallDetector::new(),
            hops: Vec::new(),
            total_calls: 0,
            failure_streak: 0,
            rollback_count: 0,
            fold_count: 0,
            batch_seq: 0,
            batch_journal: Vec::new(),
        }
    }

    pub fn next_batch_id(&mut self) -> String {
        self.batch_seq += 1;
        format!("b{}", self.batch_seq)
    }

    pub fn record_batch_journal(&mut self, entry: TirBatchJournalEntry) {
        self.batch_journal.push(entry);
    }

    pub fn batch_journal(&self) -> &[TirBatchJournalEntry] {
        &self.batch_journal
    }

    pub fn max_batch_size(&self) -> usize {
        self.config
            .max_batch_size
            .clamp(1, crate::batch::HARD_MAX_BATCH_SIZE)
    }

    pub fn per_call_timeout(&self) -> Duration {
        if self.config.per_call_timeout.is_zero() {
            DEFAULT_WORKER_TIMEOUT
        } else {
            self.config.per_call_timeout
        }
    }

    /// Effective allowed-root set for read-only outer-tool interception.
    /// Explicit config roots win; otherwise `BARBATOS_TIR_ALLOWED_ROOTS` (`:`-separated),
    /// otherwise `$HOME` (matching the Python worker's `TirPolicy` default).
    pub fn effective_allowed_roots(&self) -> Vec<PathBuf> {
        if !self.config.allowed_roots.is_empty() {
            return self
                .config
                .allowed_roots
                .iter()
                .map(|p| resolve_path_best_effort(p, None))
                .collect();
        }
        if let Ok(raw) = std::env::var("BARBATOS_TIR_ALLOWED_ROOTS") {
            let roots: Vec<PathBuf> = raw
                .split(':')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| resolve_path_best_effort(Path::new(s), None))
                .collect();
            if !roots.is_empty() {
                return roots;
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return vec![resolve_path_best_effort(Path::new(trimmed), None)];
            }
        }
        Vec::new()
    }

    pub fn config(&self) -> &TirSessionConfig {
        &self.config
    }

    pub fn hops(&self) -> &[HopRecord] {
        &self.hops
    }

    pub fn total_calls(&self) -> usize {
        self.total_calls
    }

    pub fn remaining_tir_budget(&self) -> usize {
        self.config.max_tir_calls.saturating_sub(self.total_calls)
    }

    pub fn failure_streak(&self) -> usize {
        self.failure_streak
    }

    pub fn rollback_count(&self) -> usize {
        self.rollback_count
    }

    pub fn fold_count(&self) -> usize {
        self.fold_count
    }

    pub fn calls_remaining(&self) -> usize {
        self.config.max_tir_calls.saturating_sub(self.total_calls)
    }

    /// Feed a streaming text chunk from generation; returns dispatch decisions for any completed tool calls.
    pub fn feed_stream(&mut self, chunk: &str) -> Vec<TirDispatchDecision> {
        self.detector
            .feed(chunk)
            .into_iter()
            .map(|c| self.decide(&c))
            .collect()
    }

    /// Flush the streaming detector at end-of-turn.
    pub fn flush_stream(&mut self) -> Vec<TirDispatchDecision> {
        self.detector
            .flush()
            .into_iter()
            .map(|c| self.decide(&c))
            .collect()
    }

    /// Reset only the streaming parser (used when resuming KV decode after injecting a tool result).
    pub fn reset_stream_detector(&mut self) {
        self.detector.reset();
    }

    /// Classify a single completed `ToolCall` into a `TirDispatchDecision`.
    pub fn decide(&self, call: &ToolCall) -> TirDispatchDecision {
        let name = call.name.as_str();
        let client_owned = self.config.client_tool_names.contains(name);
        let budget_exhausted = self.total_calls >= self.config.max_tir_calls;

        // 1. Tier-0 stateless/public calculators & context helpers (safe for remote callers)
        if self.config.calc_enabled && TIER0_TOOL_NAMES.contains(&name) && !client_owned {
            if budget_exhausted {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            let arg_preview = extract_calc_arg(&call.arguments)
                .replace('\n', "; ")
                .chars()
                .take(100)
                .collect::<String>();
            let summary = if arg_preview.is_empty() {
                format!("{name}()")
            } else {
                format!("{name}: {arg_preview}")
            };
            return TirDispatchDecision::InterceptTier0 {
                tool_name: call.name.clone(),
                arguments: call.arguments.clone(),
                summary,
            };
        }

        // 2. Tier-1 native kernel syscalls (fs_inspect, kb_recall, sys_probe, cua_inspect, fork_think, sandbox_*)
        let is_view_image = name == VIEW_IMAGE_TOOL_NAME && self.config.view_image_enabled;
        if (TIER1_KERNEL_NAMES.contains(&name) || is_view_image) && !client_owned {
            if !self.config.kernel_enabled() {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason:
                        "Tier-1 kernel tool refused: caller is not authorized for local Tier-1 TIR"
                            .to_string(),
                };
            }
            if budget_exhausted {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            if self.config.readonly_only && TIER1_MUTATING_NAMES.contains(&name) {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "Tier-1 mutating tool '{name}' refused under X-Barbatos-Tir-Policy: readonly"
                    ),
                };
            }
            if name == "motor_consult" || name == "motor_delegate" {
                if self.config.call_depth >= 1 {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "nested inter-motor calls are disabled (bipartite depth-1 DAG)"
                            .to_string(),
                    };
                }
                let text = call
                    .arguments
                    .get("query")
                    .or_else(|| call.arguments.get("subproblem"))
                    .or_else(|| call.arguments.get("task"))
                    .or_else(|| call.arguments.get("prompt"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                if text.is_empty() {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: format!(
                            "{name} requires a non-empty 'query', 'subproblem', or 'task' string"
                        ),
                    };
                }
                let default_budget = if name == "motor_consult" { 256 } else { 768 };
                let budget_tokens = call
                    .arguments
                    .get("budget_tokens")
                    .or_else(|| call.arguments.get("max_tokens"))
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(32, 1536))
                    .unwrap_or(default_budget);
                let preview: String = text.chars().take(48).collect();
                let summary = format!("{name}({budget_tokens} tok): {preview}");
                if name == "motor_consult" {
                    return TirDispatchDecision::MotorConsult {
                        query: text,
                        budget_tokens,
                        summary,
                    };
                } else {
                    return TirDispatchDecision::MotorDelegate {
                        subproblem: text,
                        budget_tokens,
                        summary,
                    };
                }
            }
            if name == "fork_think" {
                if !self.config.fork_enabled {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "fork_think is currently disabled on this model; reason directly or use parallel read-only tools (fs_inspect, read_file, sys_probe)".to_string(),
                    };
                }
                if !self.config.fork_allowed() {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "nested fork_think is disabled inside child lanes".to_string(),
                    };
                }
                let tasks: Vec<String> = call
                    .arguments
                    .get("tasks")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .take(self.config.max_fork_tasks)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                if tasks.is_empty() {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "fork_think requires a non-empty list of 'tasks' strings"
                            .to_string(),
                    };
                }
                let default_toks = 1024usize.min(self.config.max_fork_tokens.max(64));
                let max_tokens = call
                    .arguments
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(64, self.config.max_fork_tokens.max(64)))
                    .unwrap_or(default_toks);
                let summary = format!("fork_think({} parallel lanes)", tasks.len());
                return TirDispatchDecision::ForkThink {
                    tasks,
                    max_tokens,
                    summary,
                };
            }

            if name == "cua_inspect" {
                let params = match build_cua_inspect_params(&call.arguments) {
                    Ok(p) => p,
                    Err(reason) => {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                };
                let cua_tool = params["tool"].as_str().unwrap_or("").to_string();
                return TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "cua_inspect".to_string(),
                    worker_params: params,
                    summary: format!("cua_inspect({cua_tool})"),
                };
            }

            if name == "sight_pointer" {
                let params = match build_sight_pointer_params(&call.arguments) {
                    Ok(p) => p,
                    Err(reason) => {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                };
                return TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "sight_pointer".to_string(),
                    worker_params: params,
                    summary: "sight_pointer()".to_string(),
                };
            }

            if name == "sight_read_region" {
                let params = match build_sight_read_region_params(&call.arguments) {
                    Ok(p) => p,
                    Err(reason) => {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                };
                return TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "sight_read_region".to_string(),
                    worker_params: params,
                    summary: "sight_read_region()".to_string(),
                };
            }

            let mut params = call.arguments.clone();
            if !params.is_object() {
                params = json!({});
            }
            if let (Some(cwd), Some(obj)) = (self.config.cwd.as_deref(), params.as_object_mut()) {
                obj.entry("cwd".to_string())
                    .or_insert_with(|| Value::String(cwd.to_string()));
            }
            if name == "fs_inspect" {
                let effective_cwd = params
                    .get("cwd")
                    .and_then(Value::as_str)
                    .or(self.config.cwd.as_deref());
                if let Some(c) = effective_cwd {
                    if is_denied_sensitive_path(c) {
                        let reason = if is_kernel_virtual_fs_path(c, None) {
                            format!(
                                "fs_inspect refused: sensitive cwd is denied. {SYS_PROC_NON_RETRY_HINT}"
                            )
                        } else {
                            "fs_inspect refused: sensitive cwd is denied".to_string()
                        };
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                    if is_kernel_virtual_fs_path(c, None)
                        && !path_within_allowed_roots(c, None, &self.effective_allowed_roots())
                    {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason: format!(
                                "fs_inspect refused: kernel/device cwd '{c}' is outside workspace roots. {SYS_PROC_NON_RETRY_HINT}"
                            ),
                        };
                    }
                }
                if let Some(p) = params
                    .get("path")
                    .or_else(|| params.get("file_path"))
                    .or_else(|| params.get("target"))
                    .and_then(Value::as_str)
                {
                    if is_denied_sensitive_path_in_cwd(p, effective_cwd) {
                        let reason = if is_kernel_virtual_fs_path(p, effective_cwd) {
                            format!(
                                "fs_inspect refused: sensitive path '{p}' is denied. {SYS_PROC_NON_RETRY_HINT}"
                            )
                        } else {
                            format!("fs_inspect refused: sensitive path '{p}' is denied")
                        };
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                    if is_kernel_virtual_fs_path(p, effective_cwd)
                        && !path_within_allowed_roots(
                            p,
                            effective_cwd,
                            &self.effective_allowed_roots(),
                        )
                    {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason: format!(
                                "fs_inspect refused: kernel/device path '{p}' is outside workspace roots. {SYS_PROC_NON_RETRY_HINT}"
                            ),
                        };
                    }
                }
                // A model-supplied `paths` list gets the same sensitive-path refusal as `path`.
                if let Some(paths) = params.get("paths") {
                    let all_ok = paths.as_array().is_some_and(|list| {
                        list.iter().all(|item| {
                            item.as_str().is_some_and(|p| {
                                !p.trim().is_empty()
                                    && !is_denied_sensitive_path_in_cwd(p, effective_cwd)
                            })
                        })
                    });
                    if !all_ok {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason: "fs_inspect refused: a path in 'paths' is denied or malformed"
                                .to_string(),
                        };
                    }
                }
            }
            let op = params
                .get("op")
                .or_else(|| params.get("source"))
                .or_else(|| params.get("probe"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let target = params
                .get("path")
                .or_else(|| params.get("query"))
                .or_else(|| params.get("name"))
                .or_else(|| params.get("target"))
                .or_else(|| params.get("command"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let target_short: String = target.chars().take(60).collect();
            let summary = if !op.is_empty() {
                format!("{name}({op} {target_short})").trim().to_string()
            } else {
                format!("{name}({target_short})")
            };

            return TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: call.name.clone(),
                worker_params: params,
                summary,
            };
        }

        // 3. Tier-1 transparent read-only interception of outer harness tools
        //    ONLY when authorized, within budget, & intercept enabled; mutating calls ALWAYS pass through!
        if self.config.intercept_enabled() && INTERCEPT_CANDIDATE_TOOLS.contains(&name) {
            if budget_exhausted {
                return TirDispatchDecision::PassThroughToOuter {
                    call: call.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            let allowed_roots = self.effective_allowed_roots();
            if let Some(decision) =
                plan_readonly_intercept(call, self.config.cwd.as_deref(), &allowed_roots)
            {
                return decision;
            }
            return TirDispatchDecision::PassThroughToOuter {
                call: call.clone(),
                reason: "mutating or non-read-only call passed through to outer harness"
                    .to_string(),
            };
        }

        TirDispatchDecision::PassThroughToOuter {
            call: call.clone(),
            reason: if !self.config.tier1_authorized {
                "unauthorized for Tier-1 interception".to_string()
            } else {
                "outer harness tool".to_string()
            },
        }
    }

    /// Like [`Self::decide`], but expands compound strictly read-only `terminal` chains
    /// (`cmd1; echo ---; cmd2` or `cd dir && cmd1 && cmd2`, up to 4 commands) into multiple
    /// parallel-eligible [`TirDispatchDecision::InterceptTier1`] decisions when all segments are
    /// provably read-only and fit within remaining TIR call budget.
    pub fn decide_many(&self, call: &ToolCall) -> Vec<TirDispatchDecision> {
        let name = call.name.trim();
        if name == "terminal" && self.config.intercept_enabled() {
            let budget_left = self.config.max_tir_calls.saturating_sub(self.total_calls);
            if budget_left > 0 {
                if let Some(args) = call.arguments.as_object() {
                    if let Some(cmd) = args.get("command").and_then(Value::as_str) {
                        let cmd_cwd = args
                            .get("workdir")
                            .or_else(|| args.get("cwd"))
                            .and_then(Value::as_str)
                            .or(self.config.cwd.as_deref());
                        if let Some(chain) = classify_readonly_terminal_chain(cmd, cmd_cwd) {
                            let allowed_roots = self.effective_allowed_roots();
                            let all_in_roots = chain.iter().all(|(_, rpc)| {
                                worker_params_within_allowed_roots(
                                    &rpc.params,
                                    cmd_cwd,
                                    &allowed_roots,
                                )
                            });
                            if chain.len() <= budget_left && all_in_roots {
                                return chain
                                    .into_iter()
                                    .map(|(seg, rpc)| {
                                        let seg_short: String =
                                            seg.trim().chars().take(60).collect();
                                        TirDispatchDecision::InterceptTier1 {
                                            tool_name: call.name.clone(),
                                            worker_method: rpc.method,
                                            worker_params: rpc.params,
                                            summary: format!("terminal[RO]({seg_short})"),
                                        }
                                    })
                                    .collect();
                            }
                        }
                    }
                }
            }
        }
        vec![self.decide(call)]
    }

    /// Record the results of a TIR pass (1 or more tool calls executed in the same speculative hop)
    /// and determine whether KV rollback or deep-turn KV folding should be applied.
    pub fn record_pass(&mut self, outcomes: &[PassOutcome], tokens_burned: usize) -> KvAction {
        if outcomes.is_empty() {
            return KvAction::None;
        }
        self.total_calls += outcomes.len();

        let all_failed = outcomes.iter().all(PassOutcome::failed);
        if all_failed {
            self.failure_streak += 1;
        } else {
            self.failure_streak = 0;
        }

        let contains_excluded_sandbox = outcomes
            .iter()
            .any(|o| matches!(o.tool_name.as_str(), "sandbox_test" | "sandbox_shell"));

        // Automatic Live KV Rollback:
        // All calls in this pass failed, none are sandbox_test/sandbox_shell,
        // and the failed speculative branch burned >= rollback_min_tokens (default 32).
        let should_rollback = self.config.kv_rollback_enabled
            && self.rollback_count < self.config.max_rollbacks
            && all_failed
            && !contains_excluded_sandbox
            && tokens_burned >= self.config.rollback_min_tokens;

        if should_rollback {
            self.rollback_count += 1;
            let primary_tool = outcomes[0].tool_name.clone();
            let tombstone_blocks: Vec<String> = outcomes
                .iter()
                .map(|o| {
                    let err_preview: String = o.output.replace('\n', " ").chars().take(220).collect();
                    let extra_hint = if o.tool_name == "fs_inspect"
                        && (has_sys_or_proc_segment(&o.summary) || has_sys_or_proc_segment(&o.output))
                    {
                        format!(" {SYS_PROC_NON_RETRY_HINT}")
                    } else {
                        String::new()
                    };
                    format_inkling2_tool_result(
                        &o.tool_name,
                        &format!(
                            "[KV-ROLLBACK] Previous attempt ({}) failed: {}. Rewound {} failed tokens; try a different approach.{extra_hint}",
                            o.summary, err_preview, tokens_burned
                        ),
                    )
                })
                .collect();
            let tombstone_block = tombstone_blocks.join("");
            let tombstone_est_tokens = estimate_tokens(&tombstone_block);
            let telemetry_marker =
                format_rollback_marker(tokens_burned, &primary_tool, self.rollback_count);

            let hop_index = self.hops.len() + 1;
            self.hops.push(HopRecord {
                hop_index,
                tool_names: outcomes.iter().map(|o| o.tool_name.clone()).collect(),
                summary: format!("rollback({primary_tool})"),
                output_preview: outcomes[0]
                    .output
                    .replace('\n', " ")
                    .chars()
                    .take(140)
                    .collect(),
                tokens_burned: tombstone_est_tokens,
                all_failed: true,
                latency_ms: outcomes.iter().map(|o| o.latency_ms).sum(),
                was_rollback: true,
            });

            return KvAction::Rollback {
                min_tokens_burned: self.config.rollback_min_tokens,
                tokens_reclaimed: tokens_burned,
                tool_name: primary_tool,
                rollback_index: self.rollback_count,
                tombstone_block,
                telemetry_marker,
            };
        }

        // Normal hop record
        let hop_summary = outcomes
            .iter()
            .map(|o| {
                let sm: String = o.summary.chars().take(45).collect();
                format!("{}:{sm}", o.tool_name)
            })
            .collect::<Vec<_>>()
            .join("; ");
        let hop_preview = outcomes
            .iter()
            .map(|o| {
                o.output
                    .replace('\n', " ")
                    .chars()
                    .take(140)
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("; ");
        let hop_index = self.hops.len() + 1;
        self.hops.push(HopRecord {
            hop_index,
            tool_names: outcomes.iter().map(|o| o.tool_name.clone()).collect(),
            summary: hop_summary,
            output_preview: hop_preview,
            tokens_burned,
            all_failed,
            latency_ms: outcomes.iter().map(|o| o.latency_ms).sum(),
            was_rollback: false,
        });

        // Deep-turn In-KV Context Folding:
        // >= 4 hops AND older hops (excluding most recent 2) total >= 1200 tokens.
        if self.config.kv_fold_enabled
            && self.fold_count < self.config.max_folds
            && self.hops.len() >= self.config.fold_min_hops
            && self.hops.len() > self.config.fold_keep_recent_hops
        {
            let split_at = self.hops.len() - self.config.fold_keep_recent_hops;
            let older = &self.hops[..split_at];
            let older_tokens: usize = older.iter().map(|h| h.tokens_burned).sum();

            if older_tokens >= self.config.fold_min_older_tokens {
                let fold_lines: Vec<String> = older
                    .iter()
                    .enumerate()
                    .map(|(idx, h)| {
                        format!("- Hop {} ({}): {}", idx + 1, h.summary, h.output_preview)
                    })
                    .collect();
                let hops_compressed = older.len();
                let fold_body = format!(
                    "[KV-FOLDED {} earlier TIR hops ({} tok -> compact digest); most recent {} hops kept verbatim]\n{}",
                    hops_compressed,
                    older_tokens,
                    self.config.fold_keep_recent_hops,
                    fold_lines.join("\n")
                );
                let digest_block = format_inkling2_tool_result("tir_kv_fold", &fold_body);
                let digest_tokens = estimate_tokens(&digest_block);

                if digest_tokens + 32 < older_tokens {
                    let tokens_saved = older_tokens - digest_tokens;
                    let telemetry_marker = format_fold_marker(
                        hops_compressed,
                        older_tokens,
                        digest_tokens,
                        tokens_saved,
                    );

                    // Replace older hops with a single compact folded hop + recent verbatim hops,
                    // re-indexing `hop_index` sequentially (1, 2, 3, ...).
                    let recent = self.hops[split_at..].to_vec();
                    let mut new_hops = Vec::with_capacity(1 + recent.len());
                    new_hops.push(HopRecord {
                        hop_index: 1,
                        tool_names: vec!["tir_kv_fold".to_string()],
                        summary: format!("folded({hops_compressed} hops)"),
                        output_preview: fold_body.replace('\n', " ").chars().take(140).collect(),
                        tokens_burned: digest_tokens,
                        all_failed: false,
                        latency_ms: 0.0,
                        was_rollback: false,
                    });
                    for (idx, mut hop) in recent.into_iter().enumerate() {
                        hop.hop_index = idx + 2;
                        new_hops.push(hop);
                    }
                    self.hops = new_hops;
                    self.fold_count += 1;

                    return KvAction::Fold {
                        hops_compressed,
                        older_tokens,
                        digest_tokens,
                        tokens_saved,
                        digest_block,
                        telemetry_marker,
                    };
                }
            }
        }

        KvAction::None
    }
}

const SYS_PROC_NON_RETRY_HINT: &str =
    "Do not retry fs_inspect on /sys/ or /proc/ paths; use `terminal` (e.g., `cat`/`head`) or `sys_probe` instead.";

fn has_sys_or_proc_segment(text: &str) -> bool {
    let t = text.trim();
    t == "/sys"
        || t == "/proc"
        || t.starts_with("/sys/")
        || t.starts_with("/proc/")
        || t.contains(" /sys/")
        || t.contains(" /proc/")
        || t.contains("(/sys/")
        || t.contains("(/proc/")
}

fn is_kernel_virtual_fs_path(raw: &str, cwd: Option<&str>) -> bool {
    let trimmed = raw.trim();
    if trimmed == "/sys"
        || trimmed == "/proc"
        || trimmed.starts_with("/sys/")
        || trimmed.starts_with("/proc/")
    {
        return true;
    }
    let resolved = resolve_path_best_effort(Path::new(trimmed), cwd);
    let s = resolved.to_string_lossy();
    s == "/sys" || s == "/proc" || s.starts_with("/sys/") || s.starts_with("/proc/")
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Resolve a path against an optional cwd, canonicalizing the deepest existing ancestor so
/// symlinks (`/tmp` -> `/private/tmp`, `~/link -> /etc`) cannot escape the allowed roots.
fn resolve_path_best_effort(path: &Path, cwd: Option<&str>) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(c) = cwd.map(str::trim).filter(|c| !c.is_empty()) {
        Path::new(c).join(path)
    } else {
        path.to_path_buf()
    };
    let lexical = normalize_lexical(&absolute);
    let mut probe = lexical.clone();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(canon) = std::fs::canonicalize(&probe) {
            let mut out = canon;
            for part in suffix.iter().rev() {
                out.push(part);
            }
            return out;
        }
        let Some(name) = probe.file_name().map(|n| n.to_os_string()) else {
            break;
        };
        suffix.push(name);
        if !probe.pop() {
            break;
        }
    }
    lexical
}

fn validate_bounded_coord(key: &str, v: &Value, max_abs: f64) -> Result<(), String> {
    let Some(n) = v.as_f64() else {
        return Err(format!("sight parameter '{key}' must be a finite number"));
    };
    if !n.is_finite() || n < 0.0 || n > max_abs {
        return Err(format!(
            "sight parameter '{key}'={n} is out of allowed bounds [0, {max_abs}]"
        ));
    }
    Ok(())
}

fn build_sight_pointer_params(arguments: &Value) -> Result<Value, String> {
    let Some(obj) = arguments.as_object() else {
        if arguments.is_null() {
            return Ok(json!({}));
        }
        return Err("sight_pointer arguments must be a JSON object".to_string());
    };
    const ALLOWED: &[&str] = &[
        "display",
        "screen",
        "monitor",
        "window",
        "include_window",
        "max_chars",
    ];
    let mut out = serde_json::Map::new();
    for (k, v) in obj {
        if !ALLOWED.contains(&k.as_str()) {
            return Err(format!("sight_pointer unexpected argument '{k}'"));
        }
        if k == "max_chars" {
            let n = v
                .as_u64()
                .ok_or_else(|| "sight_pointer max_chars must be an integer".to_string())?;
            out.insert(k.clone(), json!(n.clamp(64, 65_536)));
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(out))
}

fn build_sight_read_region_params(arguments: &Value) -> Result<Value, String> {
    let Some(obj) = arguments.as_object() else {
        if arguments.is_null() {
            return Ok(json!({}));
        }
        return Err("sight_read_region arguments must be a JSON object".to_string());
    };
    const ALLOWED: &[&str] = &[
        "x",
        "y",
        "width",
        "height",
        "w",
        "h",
        "x1",
        "y1",
        "x2",
        "y2",
        "region",
        "display",
        "screen",
        "monitor",
        "window",
        "ocr",
        "scale",
        "format",
        "max_chars",
    ];
    let mut out = serde_json::Map::new();
    for (k, v) in obj {
        if !ALLOWED.contains(&k.as_str()) {
            return Err(format!("sight_read_region unexpected argument '{k}'"));
        }
        match k.as_str() {
            "x" | "y" | "width" | "height" | "w" | "h" | "x1" | "y1" | "x2" | "y2" => {
                validate_bounded_coord(k, v, 32_768.0)?;
                out.insert(k.clone(), v.clone());
            }
            "max_chars" => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| "sight_read_region max_chars must be an integer".to_string())?;
                out.insert(k.clone(), json!(n.clamp(64, 65_536)));
            }
            "scale" => {
                validate_bounded_coord(k, v, 8.0)?;
                out.insert(k.clone(), v.clone());
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(Value::Object(out))
}

/// The folder a leading `~` stands for in a model-supplied path or working folder.
///
/// The worker expands `~` to its own home. That is `$HOME` whenever the worker runs on this
/// machine, which is the case if `$HOME` and the allowed roots overlap. When they do not, the
/// roots describe another machine (a remote worker), and its first root is taken as its home;
/// if that guess is wrong the worker's own path jail still refuses the call.
fn tilde_home(allowed_roots: &[PathBuf]) -> Option<PathBuf> {
    let env_home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| resolve_path_best_effort(Path::new(&h), None));
    if let Some(home) = &env_home {
        if allowed_roots
            .iter()
            .any(|root| home.starts_with(root) || root.starts_with(home))
        {
            return env_home;
        }
    }
    allowed_roots.first().cloned().or(env_home)
}

/// Expand a leading `~` or `~/`. `None` for `~name` (another user's home), which is never
/// inside the allowed roots, and for `~` when no home is known.
fn expand_tilde(raw: &str, home: Option<&Path>) -> Option<PathBuf> {
    if !raw.starts_with('~') {
        return Some(PathBuf::from(raw));
    }
    let home = home?;
    if raw == "~" {
        return Some(home.to_path_buf());
    }
    let rest = raw.strip_prefix("~/")?;
    Some(home.join(rest.trim_start_matches('/')))
}

fn path_within_allowed_roots(raw: &str, cwd: Option<&str>, allowed_roots: &[PathBuf]) -> bool {
    if allowed_roots.is_empty() {
        return false;
    }
    // Without this a `~/dir` working folder (`cd ~/dir && ls`) was resolved as a relative
    // path named "~", fell outside every root, and sent the whole call to the outer harness.
    let home = tilde_home(allowed_roots);
    let Some(path) = expand_tilde(raw.trim(), home.as_deref()) else {
        return false;
    };
    let cwd_expanded = match cwd.map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => match expand_tilde(c, home.as_deref()) {
            Some(p) => Some(p.to_string_lossy().into_owned()),
            None => return false,
        },
        None => None,
    };
    let candidate = resolve_path_best_effort(&path, cwd_expanded.as_deref());
    allowed_roots
        .iter()
        .any(|root| candidate == *root || candidate.starts_with(root))
}

/// Check every path-bearing field (`path`, `target`, `repo`, `cwd`) of a worker RPC against
/// the configured allowed roots so out-of-root reads pass through to the outer harness.
fn worker_params_within_allowed_roots(
    params: &Value,
    default_cwd: Option<&str>,
    allowed_roots: &[PathBuf],
) -> bool {
    if allowed_roots.is_empty() {
        return false;
    }
    let cwd = params
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(default_cwd);
    if let Some(c) = cwd {
        if !path_within_allowed_roots(c, None, allowed_roots) {
            return false;
        }
    }
    for key in ["path", "file_path", "target", "repo"] {
        if let Some(raw) = params.get(key).and_then(Value::as_str) {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed == "." {
                continue;
            }
            if !path_within_allowed_roots(trimmed, cwd, allowed_roots) {
                return false;
            }
        }
    }
    // Multi-path `grep`: every named path must sit inside the roots, and a malformed
    // `paths` value is never intercepted.
    if let Some(paths) = params.get("paths") {
        let Some(list) = paths.as_array() else {
            return false;
        };
        for item in list {
            let Some(raw) = item.as_str() else {
                return false;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() || !path_within_allowed_roots(trimmed, cwd, allowed_roots) {
                return false;
            }
        }
    }
    true
}

fn plan_readonly_intercept(
    call: &ToolCall,
    cwd: Option<&str>,
    allowed_roots: &[PathBuf],
) -> Option<TirDispatchDecision> {
    let args = call.arguments.as_object()?;
    let name = call.name.as_str();

    match name {
        "read_file" => {
            let path = args
                .get("path")
                .or_else(|| args.get("file_path"))
                .or_else(|| args.get("target"))
                .and_then(Value::as_str)?;
            if is_denied_sensitive_path_in_cwd(path, cwd) {
                return None;
            }
            if !path_within_allowed_roots(path, cwd, allowed_roots) {
                return None;
            }
            let offset = args
                .get("offset")
                .or_else(|| args.get("start_line"))
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1);
            let limit = args.get("limit").and_then(Value::as_u64);
            let end_line = args
                .get("end_line")
                .and_then(Value::as_u64)
                .or_else(|| limit.map(|l| offset.saturating_add(l.saturating_sub(1))));
            let mut params = json!({
                "op": "read_lines",
                "path": path,
                "start_line": offset,
            });
            if let Some(end) = end_line {
                params["end_line"] = json!(end);
            }
            if let Some(c) = cwd {
                params["cwd"] = json!(c);
            }
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "fs_inspect".to_string(),
                worker_params: params,
                summary: format!("read_file({path})"),
            })
        }
        "search_files" => {
            let pattern = args
                .get("pattern")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str);
            let path = args
                .get("path")
                .or_else(|| args.get("directory"))
                .and_then(Value::as_str)
                .or(cwd)
                .unwrap_or(".");
            if is_denied_sensitive_path_in_cwd(path, cwd) {
                return None;
            }
            if !path_within_allowed_roots(path, cwd, allowed_roots) {
                return None;
            }
            let target_kind = args
                .get("target")
                .and_then(Value::as_str)
                .unwrap_or("content")
                .to_ascii_lowercase();
            let glob = args
                .get("glob")
                .or_else(|| args.get("file_glob"))
                .and_then(Value::as_str);

            if target_kind == "files" || (glob.is_some() && pattern.is_none()) {
                let g = glob.or(pattern).unwrap_or("*");
                let mut params = json!({ "op": "find", "path": path, "glob": g });
                if let Some(c) = cwd {
                    params["cwd"] = json!(c);
                }
                return Some(TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "fs_inspect".to_string(),
                    worker_params: params,
                    summary: format!("search_files(find {g})"),
                });
            }
            let pat = pattern?;
            let mut params = json!({
                "op": "rg",
                "path": path,
                "pattern": pat,
                "ignore_case": args.get("ignore_case").and_then(Value::as_bool).unwrap_or(false),
            });
            if let Some(g) = glob {
                params["glob"] = json!(g);
            }
            if let Some(c) = cwd {
                params["cwd"] = json!(c);
            }
            let pat_short: String = pat.chars().take(40).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "fs_inspect".to_string(),
                worker_params: params,
                summary: format!("search_files(rg {pat_short})"),
            })
        }
        "skill_view" => {
            let sname = args
                .get("name")
                .or_else(|| args.get("skill"))
                .or_else(|| args.get("skill_name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "skills", "name": sname }),
                summary: format!("skill_view({sname})"),
            })
        }
        "skills_list" => Some(TirDispatchDecision::InterceptTier1 {
            tool_name: call.name.clone(),
            worker_method: "kb_recall".to_string(),
            worker_params: json!({ "source": "skills" }),
            summary: "skills_list()".to_string(),
        }),
        "hindsight_recall" => {
            let q = args
                .get("query")
                .or_else(|| args.get("q"))
                .or_else(|| args.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6);
            let mut params = json!({ "source": "hindsight", "query": q, "limit": limit });
            if let Some(bank) = args.get("bank").and_then(Value::as_str) {
                params["bank"] = json!(bank);
            }
            let q_short: String = q.chars().take(50).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: params,
                summary: format!("hindsight_recall({q_short})"),
            })
        }
        "session_search" => {
            let q = args
                .get("query")
                .or_else(|| args.get("q"))
                .or_else(|| args.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6);
            let q_short: String = q.chars().take(50).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "sessions", "query": q, "limit": limit }),
                summary: format!("session_search({q_short})"),
            })
        }
        "memory" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("read")
                .trim()
                .to_ascii_lowercase();
            // Mutations (write/add/delete/update/clear) ALWAYS pass through to Modesty!
            if !matches!(action.as_str(), "read" | "get" | "list" | "search" | "view") {
                return None;
            }
            let q = args
                .get("query")
                .or_else(|| args.get("key"))
                .or_else(|| args.get("target"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let q_short: String = q.chars().take(40).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "memories", "query": q }),
                summary: format!("memory({action} {q_short})"),
            })
        }
        "terminal" => {
            let cmd = args.get("command").and_then(Value::as_str)?;
            let cmd_cwd = args
                .get("workdir")
                .or_else(|| args.get("cwd"))
                .and_then(Value::as_str)
                .or(cwd);
            let rpc = classify_readonly_terminal(cmd, cmd_cwd)?;
            if !worker_params_within_allowed_roots(&rpc.params, cmd_cwd, allowed_roots) {
                return None;
            }
            let cmd_short: String = cmd.trim().chars().take(60).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: rpc.method,
                worker_params: rpc.params,
                summary: format!("terminal[RO]({cmd_short})"),
            })
        }
        "execute_code" => {
            let code = args
                .get("code")
                .or_else(|| args.get("script"))
                .and_then(Value::as_str)?
                .trim();
            if code.is_empty() || !is_readonly_execute_code(code) {
                return None;
            }
            let first_line: String = code.lines().next().unwrap_or("").chars().take(60).collect();
            Some(TirDispatchDecision::InterceptTier1Calc {
                tool_name: call.name.clone(),
                code: code.to_string(),
                summary: format!("execute_code[RO]({first_line})"),
            })
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Modesty-compatible inline SSE telemetry & Inkling-2 wire formatters
// ---------------------------------------------------------------------------

/// Format a native Inkling-2 `<|message_tool|>` continuation block for seamless KV injection.
pub fn format_inkling2_tool_result(tool_name: &str, output: &str) -> String {
    format!("{TAG_MESSAGE_TOOL}{tool_name}{TAG_CONTENT_TEXT}{output}{TAG_END_MESSAGE}")
}

/// Format an inline SSE `reasoning_content` hop marker compatible with Modesty's `TirEventParser`:
/// - Tier 0: `\n[<tool>] <summary> => <preview> (<ms>ms)\n`
/// - Tier 1: `\n[tir:<tool>] <summary> => <preview> (<ms>ms)\n`
pub fn format_hop_marker(
    tool: &str,
    summary: &str,
    output: &str,
    latency_ms: f64,
    is_tier0: bool,
) -> String {
    let clean_summary = sanitize_inline(summary, 120).replace("=>", "->");
    let clean_summary = if clean_summary.is_empty() {
        "call".to_string()
    } else {
        clean_summary
    };
    let clean_out = sanitize_inline(output, 240);
    let clean_out = if clean_out.is_empty() {
        "(no output)".to_string()
    } else {
        clean_out
    };
    let tag = if is_tier0 {
        format!("[{tool}]")
    } else {
        format!("[tir:{tool}]")
    };
    format!("\n{tag} {clean_summary} => {clean_out} ({latency_ms:.1}ms)\n")
}

/// Format an inline SSE batch header line matching Modesty's `TirEventParser` (MOD-76 wire contract):
/// `\n[tir:batch:<batch_id> count=<N> parallel=<P> serialized=<S> wall=<W>ms]\n`
pub fn format_batch_header_marker(
    batch_id: &str,
    count: usize,
    parallel: usize,
    serialized: usize,
    wall_ms: f64,
) -> String {
    format!(
        "\n[tir:batch:{batch_id} count={count} parallel={parallel} serialized={serialized} wall={wall_ms:.1}ms]\n"
    )
}

/// Format an inline SSE per-call batch hop marker matching Modesty's `TirEventParser` (MOD-76):
/// - Tier 0: `[<tool> batch=<id> idx=<I> call=<cid> mode=<m>] <summary> => <preview> (<ms>ms)\n`
/// - Tier 1: `[tir:<tool> batch=<id> idx=<I> call=<cid> mode=<m>] <summary> => <preview> (<ms>ms)\n`
#[allow(clippy::too_many_arguments)]
pub fn format_batch_hop_marker(
    tool: &str,
    batch_id: &str,
    batch_index: usize,
    call_id: &str,
    execution_mode: &str,
    summary: &str,
    output: &str,
    latency_ms: f64,
    is_tier0: bool,
) -> String {
    let clean_summary = sanitize_inline(summary, 120).replace("=>", "->");
    let clean_summary = if clean_summary.is_empty() {
        "call".to_string()
    } else {
        clean_summary
    };
    let clean_out = sanitize_inline(output, 240);
    let clean_out = if clean_out.is_empty() {
        "(no output)".to_string()
    } else {
        clean_out
    };
    let prefix = if is_tier0 {
        tool.to_string()
    } else {
        format!("tir:{tool}")
    };
    format!(
        "[{prefix} batch={batch_id} idx={batch_index} call={call_id} mode={execution_mode}] {clean_summary} => {clean_out} ({latency_ms:.1}ms)\n"
    )
}

/// Format an inline SSE KV rollback marker matching Modesty's `TirEventParser`:
/// `\n[tir:kv-rollback] reclaimed <N> failed tokens after <tool> error (rollback #<K>)\n`
pub fn format_rollback_marker(
    tokens_reclaimed: usize,
    tool: &str,
    rollback_index: usize,
) -> String {
    format!(
        "\n[tir:kv-rollback] reclaimed {tokens_reclaimed} failed tokens after {tool} error (rollback #{rollback_index})\n"
    )
}

/// Format an inline SSE KV fold marker matching Modesty's `TirEventParser`:
/// `\n[tir:kv-fold] compressed <H> older TIR hops (<older> -> <digest> tok, saved <S> tok)\n`
pub fn format_fold_marker(
    hops_compressed: usize,
    older_tokens: usize,
    digest_tokens: usize,
    tokens_saved: usize,
) -> String {
    format!(
        "\n[tir:kv-fold] compressed {hops_compressed} older TIR hops ({older_tokens} -> {digest_tokens} tok, saved {tokens_saved} tok)\n"
    )
}

fn sanitize_inline(s: &str, max_chars: usize) -> String {
    s.replace(['\r', '\n'], " ")
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

// ---------------------------------------------------------------------------
// Inkling-2 Native Block Stream Parser (Basalt-parity zero-leak streaming FSM)
// ---------------------------------------------------------------------------

/// Events emitted incrementally by `Inkling2StreamParser`.
#[derive(Debug, Clone, PartialEq)]
pub enum Inkling2StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Inkling2ParseState {
    /// Outside any `<|message_model|>...<|end_message|>` block.
    Between,
    /// Immediately after `<|message_model|>`; classifying the block type or tool name.
    AfterHeader,
    /// Inside `<|content_thinking|>...<|end_message|>`.
    Reasoning,
    /// Inside `<|content_text|>...<|end_message|>`.
    Content,
    /// Reading `NAME` between `<|message_model|>` and `<|content_invoke_tool_json|>`.
    Name,
    /// Reading JSON payload after `<|content_invoke_tool_json|>` or `<|content_tool_call|>`.
    Call {
        header_name: Option<String>,
        overflowed: bool,
    },
    /// Reading JSON array payload after `<|content_tool_batch|>`.
    BatchCall { overflowed: bool },
}

/// Incremental zero-leak parser for Inkling-2's native block wire format:
///
/// - `<|message_model|><|content_thinking|>...<|end_message|>` -> `Reasoning`
/// - `<|message_model|><|content_text|>...<|end_message|>` -> `Content`
/// - `<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>` -> `ToolCall`
/// - Legacy `<|content_tool_call|>...<|end_message|>` -> `ToolCall`
///
/// Holds back partial markers across arbitrary byte/token chunk boundaries so structural
/// tags, tool names, and JSON payloads never leak into `Content`.
#[derive(Debug, Clone)]
pub struct Inkling2StreamParser {
    state: Inkling2ParseState,
    buf: String,
    call_buf: String,
}

impl Default for Inkling2StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl Inkling2StreamParser {
    pub fn new() -> Self {
        Self {
            state: Inkling2ParseState::Between,
            buf: String::new(),
            call_buf: String::new(),
        }
    }

    pub fn reset(&mut self) {
        self.state = Inkling2ParseState::Between;
        self.buf.clear();
        self.call_buf.clear();
    }

    pub fn in_thought(&self) -> bool {
        self.state == Inkling2ParseState::Reasoning
    }

    pub fn in_tool_call(&self) -> bool {
        matches!(
            self.state,
            Inkling2ParseState::Name
                | Inkling2ParseState::Call { .. }
                | Inkling2ParseState::BatchCall { .. }
        )
    }

    /// Feed a newly decoded UTF-8 piece (which may contain special tokens or partial markers).
    pub fn feed(&mut self, delta: &str) -> Vec<Inkling2StreamEvent> {
        let mut out = Vec::new();
        if delta.is_empty() {
            return out;
        }
        self.buf.push_str(delta);
        while self.step(&mut out) {}
        out
    }

    /// Flush any buffered text/tool call at end-of-turn (`<|content_model_end_sampling|>` or `max_tokens`).
    pub fn finish(&mut self) -> Vec<Inkling2StreamEvent> {
        let mut out = Vec::new();
        // Run any complete transitions first
        while self.step(&mut out) {}

        let state = std::mem::replace(&mut self.state, Inkling2ParseState::Between);
        let rem = std::mem::take(&mut self.buf);
        let mut call_rem = std::mem::take(&mut self.call_buf);

        match state {
            Inkling2ParseState::Call {
                header_name,
                overflowed,
            } => {
                let rem_clean = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                if !overflowed && call_rem.len() + rem_clean.len() <= MAX_CALL_BUF_BYTES {
                    call_rem.push_str(&rem_clean);
                    // If complete valid JSON arrived without trailing `<|end_message|>`, emit it;
                    // if truncated mid-JSON (e.g. max_tokens), drop it cleanly without leaking raw JSON.
                    if let Some(tc) = parse_tool_call_payload(header_name.as_deref(), &call_rem) {
                        out.push(Inkling2StreamEvent::ToolCall(tc));
                    }
                }
            }
            Inkling2ParseState::BatchCall { overflowed } => {
                let rem_clean = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                if !overflowed && call_rem.len() + rem_clean.len() <= MAX_CALL_BUF_BYTES {
                    call_rem.push_str(&rem_clean);
                    if let Some(calls) =
                        parse_tool_batch_json(&call_rem, crate::batch::HARD_MAX_BATCH_SIZE)
                    {
                        for tc in calls {
                            out.push(Inkling2StreamEvent::ToolCall(tc));
                        }
                    }
                }
            }
            Inkling2ParseState::Name => {
                let cleaned = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                let clean = strip_trailing_partial_marker(&cleaned);
                if !clean.trim().is_empty() {
                    out.push(Inkling2StreamEvent::Content(clean.to_string()));
                }
            }
            Inkling2ParseState::Reasoning => {
                let cleaned = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                let clean = strip_trailing_partial_marker(&cleaned);
                if !clean.is_empty() {
                    out.push(Inkling2StreamEvent::Reasoning(clean.to_string()));
                }
            }
            Inkling2ParseState::Content => {
                let cleaned = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                let clean = strip_trailing_partial_marker(&cleaned);
                if !clean.is_empty() {
                    out.push(Inkling2StreamEvent::Content(clean.to_string()));
                }
            }
            Inkling2ParseState::Between | Inkling2ParseState::AfterHeader => {
                let cleaned = rem
                    .replace(TAG_END_SAMPLING, "")
                    .replace(TAG_END_MESSAGE, "");
                let trimmed = cleaned.strip_prefix(TAG_MESSAGE_MODEL).unwrap_or(&cleaned);
                let clean = strip_trailing_partial_marker(trimmed);
                if !clean.is_empty() {
                    out.push(Inkling2StreamEvent::Content(clean.to_string()));
                }
            }
        }
        out
    }

    fn step(&mut self, out: &mut Vec<Inkling2StreamEvent>) -> bool {
        match self.state.clone() {
            Inkling2ParseState::Between => self.step_between(out),
            Inkling2ParseState::AfterHeader => self.step_after_header(),
            Inkling2ParseState::Reasoning => self.step_text(out, true),
            Inkling2ParseState::Content => self.step_text(out, false),
            Inkling2ParseState::Name => self.step_name(out),
            Inkling2ParseState::Call {
                header_name,
                overflowed,
            } => self.step_call(header_name, overflowed, out),
            Inkling2ParseState::BatchCall { overflowed } => self.step_batch_call(overflowed, out),
        }
    }

    fn step_between(&mut self, out: &mut Vec<Inkling2StreamEvent>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        // Ignore stray end-of-turn / end-message tokens between blocks
        for skip_tag in [TAG_END_MESSAGE, TAG_END_SAMPLING] {
            if self.buf.starts_with(skip_tag) {
                self.buf.drain(..skip_tag.len());
                return !self.buf.is_empty();
            }
        }
        if self.buf.starts_with(TAG_MESSAGE_MODEL) {
            self.buf.drain(..TAG_MESSAGE_MODEL.len());
            self.state = Inkling2ParseState::AfterHeader;
            return !self.buf.is_empty();
        }
        // Check if buf is currently a strict prefix of a structural tag
        let between_tags = [
            TAG_MESSAGE_MODEL,
            TAG_CONTENT_INVOKE_TOOL_JSON,
            TAG_CONTENT_TOOL_CALL,
            TAG_CONTENT_TOOL_BATCH,
            TAG_END_MESSAGE,
            TAG_END_SAMPLING,
        ];
        if between_tags
            .iter()
            .any(|t| t.starts_with(self.buf.as_str()))
        {
            return false;
        }

        // Find earliest structural marker anywhere in `self.buf`
        let pos_hdr = self.buf.find(TAG_MESSAGE_MODEL);
        let pos_inv = self.buf.find(TAG_CONTENT_INVOKE_TOOL_JSON);
        let pos_leg = self.buf.find(TAG_CONTENT_TOOL_CALL);
        let pos_bat = self.buf.find(TAG_CONTENT_TOOL_BATCH);
        let pos_end_msg = self.buf.find(TAG_END_MESSAGE);
        let pos_end_samp = self.buf.find(TAG_END_SAMPLING);
        let earliest = [
            pos_hdr.map(|p| (p, 0u8)),
            pos_inv.map(|p| (p, 1u8)),
            pos_leg.map(|p| (p, 2u8)),
            pos_end_msg.map(|p| (p, 3u8)),
            pos_end_samp.map(|p| (p, 4u8)),
            pos_bat.map(|p| (p, 5u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, _)| p);

        if let Some((pos, kind)) = earliest {
            match kind {
                0 => {
                    if pos > 0 {
                        let stray = self.buf[..pos].to_string();
                        out.push(Inkling2StreamEvent::Content(stray));
                    }
                    self.buf.drain(..pos + TAG_MESSAGE_MODEL.len());
                    self.state = Inkling2ParseState::AfterHeader;
                    return true;
                }
                1 => {
                    // Defensive fallback: `<|content_invoke_tool_json|>` without preceding `<|message_model|>`
                    let (before, header_name) = split_trailing_tool_ident(&self.buf[..pos]);
                    if !before.is_empty() {
                        out.push(Inkling2StreamEvent::Content(before.to_string()));
                    }
                    self.buf.drain(..pos + TAG_CONTENT_INVOKE_TOOL_JSON.len());
                    self.call_buf.clear();
                    self.state = Inkling2ParseState::Call {
                        header_name,
                        overflowed: false,
                    };
                    return true;
                }
                2 => {
                    if pos > 0 {
                        let stray = self.buf[..pos].to_string();
                        out.push(Inkling2StreamEvent::Content(stray));
                    }
                    self.buf.drain(..pos + TAG_CONTENT_TOOL_CALL.len());
                    self.call_buf.clear();
                    self.state = Inkling2ParseState::Call {
                        header_name: None,
                        overflowed: false,
                    };
                    return true;
                }
                5 => {
                    if pos > 0 {
                        let stray = self.buf[..pos].to_string();
                        out.push(Inkling2StreamEvent::Content(stray));
                    }
                    self.buf.drain(..pos + TAG_CONTENT_TOOL_BATCH.len());
                    self.call_buf.clear();
                    self.state = Inkling2ParseState::BatchCall { overflowed: false };
                    return true;
                }
                3 => {
                    if pos > 0 {
                        let stray = self.buf[..pos].to_string();
                        out.push(Inkling2StreamEvent::Content(stray));
                    }
                    self.buf.drain(..pos + TAG_END_MESSAGE.len());
                    return !self.buf.is_empty();
                }
                _ => {
                    if pos > 0 {
                        let stray = self.buf[..pos].to_string();
                        out.push(Inkling2StreamEvent::Content(stray));
                    }
                    self.buf.drain(..pos + TAG_END_SAMPLING.len());
                    return !self.buf.is_empty();
                }
            }
        }

        // If the buffer looks like a short bare tool name (no whitespace, <= 64 chars) and we haven't
        // seen a header yet, hold it briefly only if a `<|` partial suffix is present; otherwise
        // match Basalt `_between`: emit stray non-header text while holding back partial tags.
        let keep = hold_back_len(&self.buf, &between_tags);
        if self.buf.len() > keep {
            let mut emit_len = self.buf.len() - keep;
            while emit_len > 0 && !self.buf.is_char_boundary(emit_len) {
                emit_len -= 1;
            }
            if emit_len > 0 {
                let text = self.buf[..emit_len].to_string();
                self.buf.drain(..emit_len);
                out.push(Inkling2StreamEvent::Content(text));
            }
        }
        false
    }

    fn step_after_header(&mut self) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let open_tags: [(&str, Inkling2ParseState); 8] = [
            (TAG_CONTENT_THINKING, Inkling2ParseState::Reasoning),
            (TAG_CONTENT_THOUGHT_LEGACY, Inkling2ParseState::Reasoning),
            (TAG_CONTENT_TEXT, Inkling2ParseState::Content),
            (TAG_CONTENT_TOOL_ERROR, Inkling2ParseState::Content),
            (TAG_CONTENT_INVOKE_TOOL_TEXT, Inkling2ParseState::Content),
            (
                TAG_CONTENT_INVOKE_TOOL_JSON,
                Inkling2ParseState::Call {
                    header_name: None,
                    overflowed: false,
                },
            ),
            (
                TAG_CONTENT_TOOL_CALL,
                Inkling2ParseState::Call {
                    header_name: None,
                    overflowed: false,
                },
            ),
            (
                TAG_CONTENT_TOOL_BATCH,
                Inkling2ParseState::BatchCall { overflowed: false },
            ),
        ];
        for (tag, next_state) in &open_tags {
            if self.buf.starts_with(tag) {
                self.buf.drain(..tag.len());
                self.call_buf.clear();
                self.state = next_state.clone();
                return !self.buf.is_empty();
            }
            if tag.starts_with(self.buf.as_str()) {
                return false;
            }
        }
        if self.buf.starts_with(TAG_END_MESSAGE) {
            self.buf.drain(..TAG_END_MESSAGE.len());
            self.state = Inkling2ParseState::Between;
            return !self.buf.is_empty();
        }
        if self.buf.starts_with(TAG_END_SAMPLING) {
            self.buf.drain(..TAG_END_SAMPLING.len());
            self.state = Inkling2ParseState::Between;
            return !self.buf.is_empty();
        }
        if TAG_END_MESSAGE.starts_with(self.buf.as_str())
            || TAG_END_SAMPLING.starts_with(self.buf.as_str())
        {
            return false;
        }
        if self.buf.starts_with("<|") {
            // Unknown special tag after `<|message_model|>`: treat as content (matches Basalt)
            self.state = Inkling2ParseState::Content;
            return true;
        }
        // Otherwise this is `NAME<|content_invoke_tool_json|>...`
        self.state = Inkling2ParseState::Name;
        true
    }

    fn step_text(&mut self, out: &mut Vec<Inkling2StreamEvent>, is_reasoning: bool) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let pos_end = self.buf.find(TAG_END_MESSAGE);
        let pos_inv = self.buf.find(TAG_CONTENT_INVOKE_TOOL_JSON);
        let pos_leg = self.buf.find(TAG_CONTENT_TOOL_CALL);
        let pos_hdr = self.buf.find(TAG_MESSAGE_MODEL);
        let pos_samp = self.buf.find(TAG_END_SAMPLING);

        let earliest = [
            pos_end.map(|p| (p, 0u8)),
            pos_inv.map(|p| (p, 1u8)),
            pos_leg.map(|p| (p, 2u8)),
            pos_hdr.map(|p| (p, 3u8)),
            pos_samp.map(|p| (p, 4u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, _)| p);

        let emit = |out: &mut Vec<Inkling2StreamEvent>, s: String| {
            if !s.is_empty() {
                if is_reasoning {
                    out.push(Inkling2StreamEvent::Reasoning(s));
                } else {
                    out.push(Inkling2StreamEvent::Content(s));
                }
            }
        };

        if let Some((pos, kind)) = earliest {
            match kind {
                0 => {
                    emit(out, self.buf[..pos].to_string());
                    self.buf.drain(..pos + TAG_END_MESSAGE.len());
                    self.state = Inkling2ParseState::Between;
                    return !self.buf.is_empty();
                }
                1 => {
                    let (before, header_name) = split_trailing_tool_ident(&self.buf[..pos]);
                    emit(out, before.to_string());
                    self.buf.drain(..pos + TAG_CONTENT_INVOKE_TOOL_JSON.len());
                    self.call_buf.clear();
                    self.state = Inkling2ParseState::Call {
                        header_name,
                        overflowed: false,
                    };
                    return true;
                }
                2 => {
                    emit(out, self.buf[..pos].to_string());
                    self.buf.drain(..pos + TAG_CONTENT_TOOL_CALL.len());
                    self.call_buf.clear();
                    self.state = Inkling2ParseState::Call {
                        header_name: None,
                        overflowed: false,
                    };
                    return true;
                }
                3 => {
                    // Model opened a new `<|message_model|>` block without `<|end_message|>`
                    emit(out, self.buf[..pos].to_string());
                    self.buf.drain(..pos + TAG_MESSAGE_MODEL.len());
                    self.state = Inkling2ParseState::AfterHeader;
                    return !self.buf.is_empty();
                }
                _ => {
                    // Drain `<|content_model_end_sampling|>` cleanly without leaking it
                    emit(out, self.buf[..pos].to_string());
                    self.buf.drain(..pos + TAG_END_SAMPLING.len());
                    self.state = Inkling2ParseState::Between;
                    return !self.buf.is_empty();
                }
            }
        }

        let keep = hold_back_len(
            &self.buf,
            &[
                TAG_END_MESSAGE,
                TAG_CONTENT_INVOKE_TOOL_JSON,
                TAG_CONTENT_TOOL_CALL,
                TAG_MESSAGE_MODEL,
                TAG_END_SAMPLING,
            ],
        );
        if self.buf.len() > keep {
            let mut emit_len = self.buf.len() - keep;
            while emit_len > 0 && !self.buf.is_char_boundary(emit_len) {
                emit_len -= 1;
            }
            if emit_len > 0 {
                let text = self.buf[..emit_len].to_string();
                self.buf.drain(..emit_len);
                emit(out, text);
            }
        }
        false
    }

    fn step_name(&mut self, out: &mut Vec<Inkling2StreamEvent>) -> bool {
        if let Some(at) = self.buf.find(TAG_CONTENT_INVOKE_TOOL_JSON) {
            let name = self.buf[..at].trim().to_string();
            let header_name = if name.is_empty() { None } else { Some(name) };
            self.buf.drain(..at + TAG_CONTENT_INVOKE_TOOL_JSON.len());
            self.call_buf.clear();
            self.state = Inkling2ParseState::Call {
                header_name,
                overflowed: false,
            };
            return !self.buf.is_empty();
        }
        if let Some(at) = self.buf.find(TAG_CONTENT_TOOL_CALL) {
            let name = self.buf[..at].trim().to_string();
            let header_name = if name.is_empty() { None } else { Some(name) };
            self.buf.drain(..at + TAG_CONTENT_TOOL_CALL.len());
            self.call_buf.clear();
            self.state = Inkling2ParseState::Call {
                header_name,
                overflowed: false,
            };
            return !self.buf.is_empty();
        }
        if let Some(end) = self.buf.find(TAG_END_MESSAGE) {
            // A name with no call marker: emit as content (matches Basalt `_name`)
            let text = self.buf[..end].to_string();
            self.buf.drain(..end + TAG_END_MESSAGE.len());
            if !text.is_empty() {
                out.push(Inkling2StreamEvent::Content(text));
            }
            self.state = Inkling2ParseState::Between;
            return !self.buf.is_empty();
        }
        if let Some(end) = self.buf.find(TAG_END_SAMPLING) {
            let text = self.buf[..end].to_string();
            self.buf.drain(..end + TAG_END_SAMPLING.len());
            if !text.is_empty() {
                out.push(Inkling2StreamEvent::Content(text));
            }
            self.state = Inkling2ParseState::Between;
            return !self.buf.is_empty();
        }
        // Defensive cap: if a block after `<|message_model|>` contains newlines or > 128 bytes
        // without `<|content_invoke_tool_json|>`, it's not a tool name — fall back to Content.
        if self.buf.len() > 128 || self.buf.contains('\n') {
            self.state = Inkling2ParseState::Content;
            return true;
        }
        false
    }

    fn step_call(
        &mut self,
        header_name: Option<String>,
        overflowed: bool,
        out: &mut Vec<Inkling2StreamEvent>,
    ) -> bool {
        let pos_end = self.buf.find(TAG_END_MESSAGE);
        let pos_hdr = self.buf.find(TAG_MESSAGE_MODEL);
        let pos_samp = self.buf.find(TAG_END_SAMPLING);
        let earliest = [
            pos_end.map(|p| (p, 0u8)),
            pos_hdr.map(|p| (p, 1u8)),
            pos_samp.map(|p| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, _)| p);

        if let Some((pos, kind)) = earliest {
            if !overflowed && self.call_buf.len() + pos <= MAX_CALL_BUF_BYTES {
                self.call_buf.push_str(&self.buf[..pos]);
                if let Some(tc) = parse_tool_call_payload(header_name.as_deref(), &self.call_buf) {
                    out.push(Inkling2StreamEvent::ToolCall(tc));
                }
            }
            let (tag_len, next_state) = match kind {
                0 => (TAG_END_MESSAGE.len(), Inkling2ParseState::Between),
                1 => (TAG_MESSAGE_MODEL.len(), Inkling2ParseState::AfterHeader),
                _ => (TAG_END_SAMPLING.len(), Inkling2ParseState::Between),
            };
            self.buf.drain(..pos + tag_len);
            self.call_buf.clear();
            self.state = next_state;
            return !self.buf.is_empty();
        }

        let keep = hold_back_len(
            &self.buf,
            &[TAG_END_MESSAGE, TAG_MESSAGE_MODEL, TAG_END_SAMPLING],
        );
        if self.buf.len() > keep {
            let mut move_len = self.buf.len() - keep;
            while move_len > 0 && !self.buf.is_char_boundary(move_len) {
                move_len -= 1;
            }
            if overflowed || self.call_buf.len() + move_len > MAX_CALL_BUF_BYTES {
                self.call_buf.clear();
                self.buf.drain(..move_len);
                self.state = Inkling2ParseState::Call {
                    header_name,
                    overflowed: true,
                };
            } else {
                self.call_buf.push_str(&self.buf[..move_len]);
                self.buf.drain(..move_len);
            }
        }
        false
    }

    fn step_batch_call(&mut self, overflowed: bool, out: &mut Vec<Inkling2StreamEvent>) -> bool {
        let pos_end = self.buf.find(TAG_END_MESSAGE);
        let pos_hdr = self.buf.find(TAG_MESSAGE_MODEL);
        let pos_samp = self.buf.find(TAG_END_SAMPLING);
        let earliest = [
            pos_end.map(|p| (p, 0u8)),
            pos_hdr.map(|p| (p, 1u8)),
            pos_samp.map(|p| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, _)| p);

        if let Some((pos, kind)) = earliest {
            if !overflowed && self.call_buf.len() + pos <= MAX_CALL_BUF_BYTES {
                self.call_buf.push_str(&self.buf[..pos]);
                if let Some(calls) =
                    parse_tool_batch_json(&self.call_buf, crate::batch::HARD_MAX_BATCH_SIZE)
                {
                    for tc in calls {
                        out.push(Inkling2StreamEvent::ToolCall(tc));
                    }
                }
            }
            let (tag_len, next_state) = match kind {
                0 => (TAG_END_MESSAGE.len(), Inkling2ParseState::Between),
                1 => (TAG_MESSAGE_MODEL.len(), Inkling2ParseState::AfterHeader),
                _ => (TAG_END_SAMPLING.len(), Inkling2ParseState::Between),
            };
            self.buf.drain(..pos + tag_len);
            self.call_buf.clear();
            self.state = next_state;
            return !self.buf.is_empty();
        }

        let keep = hold_back_len(
            &self.buf,
            &[TAG_END_MESSAGE, TAG_MESSAGE_MODEL, TAG_END_SAMPLING],
        );
        if self.buf.len() > keep {
            let mut move_len = self.buf.len() - keep;
            while move_len > 0 && !self.buf.is_char_boundary(move_len) {
                move_len -= 1;
            }
            if overflowed || self.call_buf.len() + move_len > MAX_CALL_BUF_BYTES {
                self.call_buf.clear();
                self.buf.drain(..move_len);
                self.state = Inkling2ParseState::BatchCall { overflowed: true };
            } else {
                self.call_buf.push_str(&self.buf[..move_len]);
                self.buf.drain(..move_len);
            }
        }
        false
    }
}

pub(crate) fn split_trailing_tool_ident(prefix: &str) -> (&str, Option<String>) {
    let trimmed_end = prefix.trim_end();
    let ident_start = trimmed_end
        .char_indices()
        .rfind(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let candidate = &trimmed_end[ident_start..];
    if !candidate.is_empty() && candidate.len() <= 64 {
        (&prefix[..ident_start], Some(candidate.to_string()))
    } else {
        (prefix, None)
    }
}

fn strip_trailing_partial_marker(s: &str) -> &str {
    let keep = hold_back_len(
        s,
        &[
            TAG_MESSAGE_MODEL,
            TAG_CONTENT_THINKING,
            TAG_CONTENT_THOUGHT_LEGACY,
            TAG_CONTENT_TEXT,
            TAG_CONTENT_INVOKE_TOOL_JSON,
            TAG_CONTENT_TOOL_CALL,
            TAG_END_MESSAGE,
            TAG_END_SAMPLING,
        ],
    );
    if keep > 0 && s.is_char_boundary(s.len() - keep) {
        &s[..s.len() - keep]
    } else {
        s
    }
}

#[cfg(test)]
mod inkling2_stream_parser_tests {
    use super::*;

    fn collect_all(raw: &str, chunk_size: usize) -> (String, String, Vec<ToolCall>) {
        let mut p = Inkling2StreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut j = (i + chunk_size).min(bytes.len());
            while j < bytes.len() && !raw.is_char_boundary(j) {
                j += 1;
            }
            for ev in p.feed(&raw[i..j]) {
                match ev {
                    Inkling2StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                    Inkling2StreamEvent::Content(s) => content.push_str(&s),
                    Inkling2StreamEvent::ToolCall(tc) => calls.push(tc),
                }
            }
            i = j;
        }
        for ev in p.finish() {
            match ev {
                Inkling2StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                Inkling2StreamEvent::Content(s) => content.push_str(&s),
                Inkling2StreamEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        (reasoning, content, calls)
    }

    #[test]
    fn parses_native_tool_call_across_all_chunk_sizes_without_leaking_content() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Need to inspect config.<|end_message|>",
            "<|message_model|>read_file<|content_invoke_tool_json|>",
            r#"{"name":"read_file","args":{"path":"/home/jeffrey-watts/.modesty/config.toml"}}"#,
            "<|end_message|>"
        );
        for step in [1usize, 2, 3, 5, 7, 13, 64, raw.len()] {
            let (r, c, calls) = collect_all(raw, step);
            assert_eq!(r, "Need to inspect config.", "chunk={step}");
            assert_eq!(c, "", "content leaked with chunk={step}: {c:?}");
            assert_eq!(calls.len(), 1, "chunk={step}");
            assert_eq!(calls[0].name, "read_file");
            assert_eq!(
                calls[0].arguments,
                json!({"path": "/home/jeffrey-watts/.modesty/config.toml"})
            );
        }
    }

    #[test]
    fn parses_narration_plus_parallel_tool_calls_in_single_turn() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Plan: read both files.<|end_message|>",
            "<|message_model|><|content_text|>I'll inspect both files now.<|end_message|>",
            "<|message_model|>read_file<|content_invoke_tool_json|>",
            r#"{"name":"read_file","args":{"path":"/tmp/a.txt"}}"#,
            "<|end_message|>",
            "<|message_model|>read_file<|content_invoke_tool_json|>",
            r#"{"name":"read_file","args":{"path":"/tmp/b.txt"}}"#,
            "<|end_message|>"
        );
        for step in [1usize, 4, 11, raw.len()] {
            let (r, c, calls) = collect_all(raw, step);
            assert_eq!(r, "Plan: read both files.");
            assert_eq!(c, "I'll inspect both files now.");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].arguments, json!({"path": "/tmp/a.txt"}));
            assert_eq!(calls[1].arguments, json!({"path": "/tmp/b.txt"}));
        }
    }

    #[test]
    fn handles_missing_header_and_truncated_call_without_leaking_markers() {
        // Missing `<|message_model|>` before `read_file<|content_invoke_tool_json|>`
        let raw_no_hdr = concat!(
            "read_file<|content_invoke_tool_json|>",
            r#"{"name":"read_file","args":{"path":"/etc/hosts"}}"#,
            "<|end_message|>"
        );
        let (_, c, calls) = collect_all(raw_no_hdr, raw_no_hdr.len());
        assert_eq!(c, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, json!({"path": "/etc/hosts"}));

        // Truncated JSON at max_tokens must not leak raw JSON or markers into content
        let truncated = concat!(
            "<|message_model|>read_file<|content_invoke_tool_json|>",
            r#"{"name":"read_file","args":{"path":"/unterminated"#
        );
        let (_, c2, calls2) = collect_all(truncated, 3);
        assert_eq!(c2, "");
        assert!(calls2.is_empty());
    }
}

#[cfg(test)]
mod readonly_policy_tests {
    use super::*;

    #[test]
    fn readonly_policy_blocks_mutating_tier1_and_allows_readonly() {
        let fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            readonly_only: true,
            ..TirSessionConfig::default()
        });
        for blocked in ["sandbox_patch", "sandbox_shell", "sandbox_test"] {
            let call = ToolCall {
                name: blocked.into(),
                arguments: json!({"cmd": "ls"}),
                raw_payload: "{}".into(),
            };
            let dec = fsm.decide(&call);
            assert!(
                matches!(dec, TirDispatchDecision::RefusedTier1 { .. }),
                "{blocked} should be refused in readonly mode, got {dec:?}"
            );
        }
        // Read-only Tier-1 and Tier-0 tools still pass.
        let ro_call = ToolCall {
            name: "fs_inspect".into(),
            arguments: json!({"op": "list", "path": "."}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            fsm.decide(&ro_call),
            TirDispatchDecision::InterceptTier1 { .. }
        ));
        let fork_call = ToolCall {
            name: "fork_think".into(),
            arguments: json!({"tasks": ["option A", "option B"]}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            fsm.decide(&fork_call),
            TirDispatchDecision::ForkThink { .. }
        ));
    }

    #[test]
    fn allowed_root_precheck_passes_out_of_root_reads_and_sight_tools_dispatch() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/jeffrey-watts".to_string());
        let root = PathBuf::from(&home);
        let fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            cwd: Some(root.join("project").to_string_lossy().into_owned()),
            allowed_roots: vec![root],
            ..TirSessionConfig::default()
        });

        // Out-of-root reads pass through instead of being intercepted and POLICY_DENIED.
        for path in ["/etc/hosts", "/etc/hostname", "/usr/share/doc"] {
            let dec = fsm.decide(&ToolCall {
                name: "read_file".into(),
                arguments: json!({"path": path}),
                raw_payload: String::new(),
            });
            assert!(
                matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
                "read_file({path}) must pass through, got {dec:?}"
            );
        }
        let dec = fsm.decide(&ToolCall {
            name: "search_files".into(),
            arguments: json!({"pattern": "root", "path": "/etc"}),
            raw_payload: String::new(),
        });
        assert!(matches!(
            dec,
            TirDispatchDecision::PassThroughToOuter { .. }
        ));
        let dec = fsm.decide(&ToolCall {
            name: "terminal".into(),
            arguments: json!({"command": "cat /etc/hostname"}),
            raw_payload: String::new(),
        });
        assert!(
            matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
            "out-of-root terminal must pass through, got {dec:?}"
        );

        // In-root relative read is still intercepted.
        let dec = fsm.decide(&ToolCall {
            name: "read_file".into(),
            arguments: json!({"path": "Cargo.toml"}),
            raw_payload: String::new(),
        });
        assert!(matches!(dec, TirDispatchDecision::InterceptTier1 { .. }));
        let dec = fsm.decide(&ToolCall {
            name: "terminal".into(),
            arguments: json!({"command": "cat Cargo.toml"}),
            raw_payload: String::new(),
        });
        assert!(matches!(dec, TirDispatchDecision::InterceptTier1 { .. }));

        // sight_* tools are now native Tier-1 syscalls.
        for tool in ["sight_pointer", "sight_read_region"] {
            let dec = fsm.decide(&ToolCall {
                name: tool.into(),
                arguments: json!({}),
                raw_payload: String::new(),
            });
            assert!(
                matches!(
                    dec,
                    TirDispatchDecision::InterceptTier1 { ref worker_method, .. }
                        if worker_method == tool
                ),
                "{tool} must dispatch to the worker, got {dec:?}"
            );
        }
    }

    #[test]
    fn motor_consult_and_delegate_enforce_depth1_bipartite_dag() {
        let mut cfg = TirSessionConfig {
            mode: TirMode::Kernel,
            tier1_authorized: true,
            readonly_only: true,
            ..Default::default()
        };
        let fsm = TirSessionFsm::new(cfg.clone());
        let c = ToolCall {
            name: "motor_consult".into(),
            arguments: json!({"query": "Verify 987654 * 424701", "budget_tokens": 128}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            fsm.decide(&c),
            TirDispatchDecision::MotorConsult {
                budget_tokens: 128,
                ..
            }
        ));

        cfg.call_depth = 1;
        let callee_fsm = TirSessionFsm::new(cfg);
        let d = ToolCall {
            name: "motor_delegate".into(),
            arguments: json!({"subproblem": "recursive"}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            callee_fsm.decide(&d),
            TirDispatchDecision::RefusedTier1 { .. }
        ));
    }

    #[test]
    fn fs_inspect_on_sys_or_proc_surfaces_non_retry_terminal_or_sys_probe_hint() {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/home/jeffrey-watts".to_string());
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            cwd: Some(home.clone()),
            allowed_roots: vec![PathBuf::from(&home)],
            ..Default::default()
        });

        for path in [
            "/sys/class/input/event6/device/inhibited",
            "/proc/cpuinfo",
            "/proc/self/environ",
        ] {
            let dec = fsm.decide(&ToolCall {
                name: "fs_inspect".into(),
                arguments: json!({"op": "read_lines", "path": path}),
                raw_payload: String::new(),
            });
            match dec {
                TirDispatchDecision::RefusedTier1 { tool_name, reason } => {
                    assert_eq!(tool_name, "fs_inspect");
                    assert!(
                        reason.contains("Do not retry fs_inspect")
                            && reason.contains("terminal")
                            && reason.contains("sys_probe"),
                        "expected non-retry hint for {path}, got: {reason}"
                    );
                }
                other => panic!("expected RefusedTier1 for {path}, got {other:?}"),
            }
        }

        // Rollback on an fs_inspect error referencing /sys/ also surfaces the non-retry hint.
        let act = fsm.record_pass(
            &[PassOutcome {
                tool_name: "fs_inspect".into(),
                summary: "fs_inspect(read_lines /sys/class/input/event6/device/inhibited)".into(),
                output: "POLICY_DENIED: path outside allowed roots".into(),
                latency_ms: 1.0,
                is_tier0: false,
                is_error: true,
                image_b64: None,
            }],
            48,
        );
        match act {
            KvAction::Rollback {
                tombstone_block, ..
            } => {
                assert!(tombstone_block.contains("Do not retry fs_inspect"));
                assert!(tombstone_block.contains("terminal"));
                assert!(tombstone_block.contains("sys_probe"));
            }
            other => panic!("expected KvAction::Rollback, got {other:?}"),
        }
    }

    fn tilde_test_fsm(root: PathBuf, cwd: Option<&str>) -> TirSessionFsm {
        TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            cwd: cwd.map(String::from),
            allowed_roots: vec![root],
            ..TirSessionConfig::default()
        })
    }

    fn tilde_decide(fsm: &TirSessionFsm, name: &str, arguments: Value) -> TirDispatchDecision {
        fsm.decide(&ToolCall {
            name: name.into(),
            arguments,
            raw_payload: String::new(),
        })
    }

    #[test]
    fn tilde_working_folder_is_inside_the_home_root() {
        let home = PathBuf::from(std::env::var("HOME").expect("HOME is set for tests"));
        for cwd in [None, Some(home.to_str().unwrap())] {
            let fsm = tilde_test_fsm(home.clone(), cwd);
            for command in [
                "cd ~/some-project && ls",
                "cd ~/some-project && git status --short",
                "cd ~ && ls",
                "cd ~/some-project && sed -n '1,5p' README.md",
                "ls ~/some-project",
            ] {
                let dec = tilde_decide(&fsm, "terminal", json!({ "command": command }));
                assert!(
                    matches!(dec, TirDispatchDecision::InterceptTier1 { .. }),
                    "{command:?} with cwd {cwd:?} must be taken in-loop, got {dec:?}"
                );
            }
            let dec = tilde_decide(&fsm, "read_file", json!({ "path": "~/some-project/a.txt" }));
            assert!(
                matches!(dec, TirDispatchDecision::InterceptTier1 { .. }),
                "{dec:?}"
            );
        }
    }

    #[test]
    fn tilde_cannot_be_used_to_leave_the_roots() {
        let home = PathBuf::from(std::env::var("HOME").expect("HOME is set for tests"));
        let fsm = tilde_test_fsm(home.clone(), Some(home.to_str().unwrap()));
        for command in [
            "cd ~/.. && ls",
            "cd ~/../.. && cat etc/hostname",
            "cat ~/../../etc/hostname",
            "cat ~root/notes.txt",
            "cd ~/project && cat ../../../etc/hostname",
        ] {
            let dec = tilde_decide(&fsm, "terminal", json!({ "command": command }));
            assert!(
                matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
                "{command:?} must go to the outer harness, got {dec:?}"
            );
        }
        let dec = tilde_decide(&fsm, "read_file", json!({ "path": "~root/notes.txt" }));
        assert!(
            matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
            "{dec:?}"
        );
        // A sub-folder root: `~` itself is above it.
        let fsm = tilde_test_fsm(home.join("only-this"), None);
        let dec = tilde_decide(&fsm, "terminal", json!({ "command": "cd ~/other && ls" }));
        assert!(
            matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
            "{dec:?}"
        );
        let dec = tilde_decide(
            &fsm,
            "terminal",
            json!({ "command": "cd ~/only-this/a && ls" }),
        );
        assert!(
            matches!(dec, TirDispatchDecision::InterceptTier1 { .. }),
            "{dec:?}"
        );
    }

    #[test]
    fn tilde_means_the_first_root_when_the_roots_are_another_machine() {
        // A root that does not overlap this machine's $HOME: the worker lives elsewhere.
        let root = PathBuf::from("/srv/tir-tilde-test/remote-home");
        let fsm = tilde_test_fsm(root.clone(), Some("/srv/tir-tilde-test/remote-home"));
        for command in ["cd ~/proj && ls", "ls ~/proj", "cd ~ && git status"] {
            let dec = tilde_decide(&fsm, "terminal", json!({ "command": command }));
            assert!(
                matches!(dec, TirDispatchDecision::InterceptTier1 { .. }),
                "{command:?} must be taken in-loop, got {dec:?}"
            );
        }
        let home = std::env::var("HOME").expect("HOME is set for tests");
        for command in [
            format!("cd {home} && ls"),
            "cd ~/../other-home && ls".to_string(),
            "cat ~/../../../etc/hostname".to_string(),
        ] {
            let dec = tilde_decide(&fsm, "terminal", json!({ "command": command }));
            assert!(
                matches!(dec, TirDispatchDecision::PassThroughToOuter { .. }),
                "{command:?} must go to the outer harness, got {dec:?}"
            );
        }
    }
}
