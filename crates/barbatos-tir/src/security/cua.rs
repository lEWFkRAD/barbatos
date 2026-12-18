//! Read-only CUA inspection allowlist and payload sanitizer (matches `tir_policy.py` / `tir_worker.py`).

use serde_json::{json, Value};

/// Strictly read-only CUA inspection tools permitted through the `cua_inspect`
/// Tier-1 TIR syscall. Mirrors `TirWorker.ALLOWED_CUA_READ_TOOLS` in
/// `kernel/serve/tir_worker.py`; any mutating or unknown CUA tool is refused.
pub const CUA_INSPECT_READONLY_TOOLS: &[&str] = &[
    "get_screen_size",
    "list_windows",
    "list_apps",
    "get_window_state",
    "get_cursor_position",
    "verify_state",
    "parse_visual_regions",
];

/// Default output character budget for `cua_inspect` when `max_chars` is omitted/invalid.
pub const CUA_INSPECT_DEFAULT_MAX_CHARS: usize = 8000;

/// Hard upper bound on caller-supplied `cua_inspect.max_chars`.
pub const CUA_INSPECT_MAX_CHARS_LIMIT: usize = 64_000;

/// Returns true iff `tool` is an allowlisted strictly read-only CUA inspection tool.
pub fn is_allowed_cua_inspect_tool(tool: &str) -> bool {
    CUA_INSPECT_READONLY_TOOLS.contains(&tool)
}

/// Parse and sanitize `cua_inspect` arguments into the worker RPC payload shape:
/// `{ "tool": <allowlisted read-only tool>, "args": <JSON object>, "max_chars": <clamped int> }`.
///
/// Unknown keys are dropped; empty or non-allowlisted `tool`, and non-object `args`,
/// are rejected so a caller can never smuggle a mutating CUA action into the worker.
pub fn build_cua_inspect_params(params: &Value) -> std::result::Result<Value, String> {
    let tool = params
        .get("tool")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if tool.is_empty() {
        return Err(format!(
            "cua_inspect requires a non-empty 'tool' (allowed: {})",
            CUA_INSPECT_READONLY_TOOLS.join(", ")
        ));
    }
    if !is_allowed_cua_inspect_tool(tool) {
        return Err(format!(
            "cua_inspect tool '{tool}' is not an allowlisted read-only CUA tool (allowed: {})",
            CUA_INSPECT_READONLY_TOOLS.join(", ")
        ));
    }
    let args = match params.get("args") {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(obj)) => Value::Object(obj.clone()),
        Some(_) => return Err("cua_inspect 'args' must be a JSON object".to_string()),
    };
    let max_chars = params
        .get("max_chars")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|n| *n > 0)
        .unwrap_or(CUA_INSPECT_DEFAULT_MAX_CHARS)
        .min(CUA_INSPECT_MAX_CHARS_LIMIT);
    Ok(json!({
        "tool": tool,
        "args": args,
        "max_chars": max_chars,
    }))
}
