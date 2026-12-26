//! OpenAI-compatible `/v1/chat/completions` request parsing, validation, and dispatch.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use barbatos_core::qwen4::ResponseFormatSpec;
use barbatos_core::{
    ChatTurnRequest, EngineEvent, LoopScheduleMode, Qwen4SamplingParams, Qwen4TirOptions,
    TurnPriority,
};
use barbatos_tir::{AuthDecision, TirMode};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::multimodal::{downgrade_vision_messages, normalize_messages, FlexibleChatMessage};

use super::auth::extract_auth_header_pairs;
use super::gpu_temp::bg_max_temp_c;
use super::probe::{load_probe_weights, run_decision_probe};
use super::sse::build_sse_stream;
use super::{
    attach_basalt_session_header, extract_basalt_session, openai_error, AppState, ServerBackend,
};

pub(super) const MAX_COMPLETION_TOKENS_LIMIT: usize = 131_072;
const DEFAULT_MAX_COMPLETION_TOKENS: usize = 16_384;
/// Maximum JSON request body accepted by `/v1/chat/completions` (32 MiB, for full-size Modesty multimodal photos).
pub(crate) const MAX_CHAT_BODY_BYTES: usize = 32 * 1024 * 1024;

pub(super) fn resolve_max_tokens(requested: Option<usize>) -> usize {
    requested
        .unwrap_or(DEFAULT_MAX_COMPLETION_TOKENS)
        .min(MAX_COMPLETION_TOKENS_LIMIT)
}

pub(super) fn parse_turn_priority(headers: &HeaderMap) -> TurnPriority {
    match headers
        .get("x-barbatos-priority")
        .or_else(|| headers.get("x-kiln-priority"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("background") | Some("bg") | Some("low") => TurnPriority::Background,
        _ => TurnPriority::Interactive,
    }
}

pub(super) fn parse_tir_readonly(headers: &HeaderMap) -> bool {
    matches!(
        headers
            .get("x-barbatos-tir-policy")
            .or_else(|| headers.get("x-kiln-tir-policy"))
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("readonly") | Some("read_only") | Some("read-only")
    )
}

/// Resolve an optional per-request loop-pass override (`1..=3`) for Motor B (Qwen4-35B-A3B).
///
/// Precedence:
/// 1. Explicit JSON body `loop_passes` / `passes` (`1..=3`)
/// 2. Explicit HTTP header `x-barbatos-loop-passes` (`1..=3`) or `x-barbatos-loop-mode` (`pass1`/`t1`/`fast`/`base`, `pass2`/`t2`, `pass3`/`t3`)
/// 3. Model alias suffix (`qwen4-35b-a3b-fast`, `qwen4-fast`, `qwen4-t1`, `qwen4-base` -> `1`; `*-t2` -> `2`; `*-t3` -> `3`)
/// 4. `None` -> server default (`passes=3` looped Open-Channel v4, or `BARBATOS_QWEN4_DEFAULT_PASSES` if set).
pub(super) fn resolve_qwen4_passes_override(
    model_lc: &str,
    body_passes: Option<usize>,
    headers: &HeaderMap,
) -> Option<usize> {
    if let Some(p) = body_passes {
        return Some(p.clamp(1, 3));
    }
    if let Some(p) = headers
        .get("x-barbatos-loop-passes")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        return Some(p.clamp(1, 3));
    }
    if let Some(mode) = headers
        .get("x-barbatos-loop-mode")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
    {
        match mode.as_str() {
            "pass1" | "t1" | "fast" | "base" | "1" => return Some(1),
            "pass2" | "t2" | "2" => return Some(2),
            "pass3" | "t3" | "loop" | "3" => return Some(3),
            _ => {}
        }
    }
    if model_lc.contains("-fast")
        || model_lc.ends_with("fast")
        || model_lc.contains("-t1")
        || model_lc.contains("-pass1")
        || model_lc.contains("-base")
    {
        Some(1)
    } else if model_lc.contains("-t2") || model_lc.contains("-pass2") {
        Some(2)
    } else if model_lc.contains("-t3") || model_lc.contains("-pass3") {
        Some(3)
    } else {
        None
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub(super) include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        let v = match self {
            StopParam::Single(s) => vec![s],
            StopParam::Multiple(v) => v,
        };
        v.into_iter().filter(|s| !s.is_empty()).take(16).collect()
    }
}

fn qwen4_default_temperature() -> f32 {
    static DEF_TEMP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_TEMP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_DEFAULT_TEMP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|t| t.is_finite() && *t >= 0.0)
            .unwrap_or(0.7)
    })
}

fn qwen4_default_tool_temperature() -> f32 {
    static DEF_TOOL_TEMP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_TOOL_TEMP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_TOOL_TEMP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|t| t.is_finite() && *t >= 0.0)
            .unwrap_or(0.35)
    })
}

fn qwen4_default_presence_penalty() -> f32 {
    static DEF_PP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_PP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_DEFAULT_PRESENCE_PENALTY")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|p| p.is_finite() && *p >= -2.0 && *p <= 2.0)
            .unwrap_or(0.5)
    })
}

fn qwen4_default_tool_presence_penalty() -> f32 {
    static DEF_TOOL_PP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_TOOL_PP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_TOOL_PRESENCE_PENALTY")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|p| p.is_finite() && *p >= -2.0 && *p <= 2.0)
            .unwrap_or(0.15)
    })
}

fn qwen4_default_frequency_penalty() -> f32 {
    static DEF_FP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_FP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_DEFAULT_FREQUENCY_PENALTY")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|p| p.is_finite() && *p >= -2.0 && *p <= 2.0)
            .unwrap_or(0.05)
    })
}

fn qwen4_default_tool_frequency_penalty() -> f32 {
    static DEF_TOOL_FP: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *DEF_TOOL_FP.get_or_init(|| {
        std::env::var("BARBATOS_QWEN4_TOOL_FREQUENCY_PENALTY")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|p| p.is_finite() && *p >= -2.0 && *p <= 2.0)
            .unwrap_or(0.03)
    })
}

#[inline]
pub(super) fn resolve_qwen4_frequency_penalty(
    req_frequency_penalty: Option<f32>,
    q_temp: f32,
    has_tools: bool,
) -> f32 {
    req_frequency_penalty.unwrap_or_else(|| {
        if q_temp <= 0.0 {
            0.0
        } else if has_tools {
            qwen4_default_tool_frequency_penalty()
        } else {
            qwen4_default_frequency_penalty()
        }
    })
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionReq {
    #[serde(default)]
    pub(super) model: Option<String>,
    pub(super) messages: Vec<FlexibleChatMessage>,
    #[serde(default)]
    pub(super) tools: Option<Vec<Value>>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) stream_options: Option<StreamOptions>,
    #[serde(default, alias = "max_completion_tokens")]
    pub(super) max_tokens: Option<usize>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    #[serde(default)]
    pub(super) top_p: Option<f32>,
    #[serde(default)]
    pub(super) top_k: Option<i32>,
    #[serde(default)]
    pub(super) min_p: Option<f32>,
    #[serde(default)]
    pub(super) presence_penalty: Option<f32>,
    #[serde(default)]
    pub(super) frequency_penalty: Option<f32>,
    #[serde(default, alias = "repeat_penalty")]
    pub(super) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(super) seed: Option<u64>,
    #[serde(default)]
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(super) reasoning_budget_tokens: Option<usize>,
    #[serde(default)]
    pub(super) reasoning_budget: Option<Value>,
    #[serde(default, alias = "passes")]
    pub(super) loop_passes: Option<usize>,
    #[serde(default)]
    pub(super) logprobs: Option<bool>,
    #[serde(default)]
    pub(super) top_logprobs: Option<usize>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
}

fn apply_tool_choice(
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    tools: &mut Vec<Value>,
) -> std::result::Result<Option<String>, (&'static str, String)> {
    let mut hints: Vec<String> = Vec::new();
    if let Some(choice) = tool_choice {
        if let Some(s) = choice.as_str() {
            match s.trim() {
                "none" => {
                    tools.clear();
                }
                "auto" => {}
                "required" => {
                    if tools.is_empty() {
                        return Err((
                            "invalid_tool_choice",
                            "tool_choice='required' requires a non-empty `tools` array".to_string(),
                        ));
                    }
                    hints.push(
                        "Tool-calling requirement: you MUST invoke at least one of the provided tools in this turn instead of answering without a tool call.".to_string(),
                    );
                }
                other => {
                    return Err((
                        "invalid_tool_choice",
                        format!("unsupported tool_choice '{other}' (expected 'none', 'auto', 'required', or function selector)"),
                    ));
                }
            }
        } else if let Some(obj) = choice.as_object() {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            let fn_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|n| !n.is_empty());
            if ty != "function" || fn_name.is_none() {
                return Err((
                    "invalid_tool_choice",
                    "object tool_choice must have {\"type\":\"function\",\"function\":{\"name\":\"...\"}}"
                        .to_string(),
                ));
            }
            let target_name = fn_name.unwrap();
            let matched: Vec<Value> = tools
                .iter()
                .filter(|t| {
                    t.get("function")
                        .unwrap_or(t)
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        == Some(target_name)
                })
                .cloned()
                .collect();
            if matched.is_empty() {
                return Err((
                    "invalid_tool_choice",
                    format!("tool_choice requested unknown function '{target_name}'"),
                ));
            }
            *tools = matched;
            hints.push(format!(
                "Tool-calling requirement: you MUST call the function `{target_name}` in this turn."
            ));
        } else {
            return Err((
                "invalid_tool_choice",
                "tool_choice must be a string or function selector object".to_string(),
            ));
        }
    }
    if parallel_tool_calls == Some(false) && !tools.is_empty() {
        hints.push("Call at most ONE tool per turn (parallel_tool_calls=false).".to_string());
    }
    if hints.is_empty() {
        Ok(None)
    } else {
        Ok(Some(hints.join("\n")))
    }
}

fn parse_response_format(
    val: Option<&Value>,
) -> std::result::Result<Option<ResponseFormatSpec>, (&'static str, String)> {
    let Some(v) = val else {
        return Ok(None);
    };
    let Some(ty) = v.get("type").and_then(|t| t.as_str()) else {
        return Err((
            "invalid_response_format",
            "response_format.type must be a string".to_string(),
        ));
    };
    match ty {
        "text" => Ok(Some(ResponseFormatSpec::Text)),
        "json_object" => Ok(Some(ResponseFormatSpec::JsonObject)),
        "json_schema" => {
            let js = v.get("json_schema").ok_or_else(|| {
                (
                    "invalid_response_format",
                    "response_format.json_schema is required for type=json_schema".to_string(),
                )
            })?;
            let name = js
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("response")
                .to_string();
            let schema = js.get("schema").cloned().ok_or_else(|| {
                (
                    "invalid_response_format",
                    "response_format.json_schema.schema is required".to_string(),
                )
            })?;
            Ok(Some(ResponseFormatSpec::JsonSchema { name, schema }))
        }
        other => Err((
            "invalid_response_format",
            format!(
                "unsupported response_format.type '{other}' (expected text, json_object, or json_schema)"
            ),
        )),
    }
}

pub(super) fn validate_chat_request(
    req: &ChatCompletionReq,
) -> std::result::Result<(), (&'static str, String)> {
    if req.messages.is_empty() {
        return Err(("empty_messages", "messages must not be empty".to_string()));
    }
    parse_response_format(req.response_format.as_ref())?;
    if let Some(temp) = req.temperature {
        if !temp.is_finite() || temp < 0.0 {
            return Err((
                "invalid_temperature",
                "temperature must be a finite number >= 0.0".to_string(),
            ));
        }
    }
    if let Some(top_p) = req.top_p {
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err((
                "invalid_top_p",
                "top_p must be a finite number in (0.0, 1.0]".to_string(),
            ));
        }
    }
    if let Some(min_p) = req.min_p {
        if !min_p.is_finite() || min_p < 0.0 || min_p > 1.0 {
            return Err((
                "invalid_min_p",
                "min_p must be a finite number in [0.0, 1.0]".to_string(),
            ));
        }
    }
    if let Some(top_k) = req.top_k {
        if top_k < 0 {
            return Err(("invalid_top_k", "top_k must be >= 0".to_string()));
        }
    }
    if let Some(pp) = req.presence_penalty {
        if !pp.is_finite() || pp < -2.0 || pp > 2.0 {
            return Err((
                "invalid_presence_penalty",
                "presence_penalty must be a finite number in [-2.0, 2.0]".to_string(),
            ));
        }
    }
    if let Some(fp) = req.frequency_penalty {
        if !fp.is_finite() || fp < -2.0 || fp > 2.0 {
            return Err((
                "invalid_frequency_penalty",
                "frequency_penalty must be a finite number in [-2.0, 2.0]".to_string(),
            ));
        }
    }
    if let Some(rp) = req.repetition_penalty {
        if !rp.is_finite() || rp <= 0.0 || rp > 4.0 {
            return Err((
                "invalid_repetition_penalty",
                "repetition_penalty must be a finite number in (0.0, 4.0]".to_string(),
            ));
        }
    }
    if let Some(max_tokens) = req.max_tokens {
        if max_tokens == 0 || max_tokens > MAX_COMPLETION_TOKENS_LIMIT {
            return Err((
                "invalid_max_tokens",
                format!("max_tokens must be between 1 and {MAX_COMPLETION_TOKENS_LIMIT}"),
            ));
        }
    }
    if let Some(k) = req.top_logprobs {
        if k > 64 {
            return Err((
                "invalid_top_logprobs",
                "top_logprobs must be between 0 and 64".to_string(),
            ));
        }
    }
    Ok(())
}

// Internal terminal reasons never enter assistant deltas.
fn generation_failure(e: &anyhow::Error) -> EngineEvent {
    let reason = if e.is::<barbatos_core::qwen4::generate::ContextOverflow>() {
        "context_length_exceeded"
    } else {
        "error"
    };
    EngineEvent::Done {
        finish_reason: reason.into(),
    }
}

pub(super) fn failure_response(reason: &str) -> Option<(StatusCode, Json<Value>)> {
    Some(match reason {
        "context_length_exceeded" => openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            reason,
            "Prompt exceeds the maximum context length",
        ),
        "error" => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "generation_error",
            "Generation failed",
        ),
        _ => return None,
    })
}

pub(super) async fn first_event(
    rx: &mut mpsc::UnboundedReceiver<EngineEvent>,
) -> std::result::Result<EngineEvent, (StatusCode, Json<Value>)> {
    let ev = rx
        .recv()
        .await
        .ok_or_else(|| failure_response("error").unwrap())?;
    if let EngineEvent::Done { finish_reason } = &ev {
        if let Some(err) = failure_response(finish_reason) {
            return Err(err);
        }
    }
    Ok(ev)
}

pub(super) async fn chat_completions(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    body: std::result::Result<Json<ChatCompletionReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(mut req) = match body {
        Ok(v) => v,
        Err(e) => {
            let status = e.status();
            if status == StatusCode::UNPROCESSABLE_ENTITY || status == StatusCode::BAD_REQUEST {
                let image = e.body_text().to_ascii_lowercase().contains("image");
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    if image {
                        "invalid_image"
                    } else {
                        "invalid_request"
                    },
                    if image {
                        "Invalid image input"
                    } else {
                        "Invalid chat request"
                    },
                )
                .into_response();
            }
            return e.into_response();
        }
    };
    if let Err((code, msg)) = validate_chat_request(&req) {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg)
            .into_response();
    }

    let (tier1_authorized, tir_mode, cwd, scope) = match extract_auth_header_pairs(&headers) {
        Ok(pairs) => match st.backend.security_gate().authorize(Some(peer.ip()), pairs) {
            AuthDecision::Authorized {
                requested_mode,
                cwd,
                scope,
                ..
            } => (
                true,
                requested_mode.unwrap_or(TirMode::KernelMerge),
                cwd,
                scope,
            ),
            AuthDecision::Denied { .. } => (false, TirMode::Off, None, "guest".to_string()),
        },
        Err(reason) => {
            tracing::warn!(peer = %peer, reason, "denying Tier-1 auth due to invalid security header");
            (false, TirMode::Off, None, "guest".to_string())
        }
    };

    let is_stream = req.stream.unwrap_or(false);
    // ---- JEPA-style decision gate (opt-in per request via x-barbatos-decision-gate) ----
    // shadow  = score the prompt and log the predicted action, behavior unchanged
    // enforce = when the probe says "answer directly", drop tools and thinking for this turn
    // Gated behind control auth when a security gate is configured (unless explicitly allowed
    // via BARBATOS_ALLOW_PUBLIC_DECISION_GATE=1) to prevent unauthenticated GPU probe DoS.
    if let Some(mode) = headers
        .get("x-barbatos-decision-gate")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|m| m == "shadow" || m == "enforce")
    {
        let allow_public_gate =
            std::env::var("BARBATOS_ALLOW_PUBLIC_DECISION_GATE").as_deref() == Ok("1");
        if st.backend.security_gate().is_configured() && !tier1_authorized && !allow_public_gate {
            tracing::warn!(peer = %peer, mode = %mode, "denying unauthenticated x-barbatos-decision-gate");
            return openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "decision_gate_auth_required",
                "x-barbatos-decision-gate requires kernel control authentication",
            )
            .into_response();
        }
        match (st.backend.qwen4_peer(), load_probe_weights()) {
            (Some(qp), Some(pw)) => {
                if let Some((p_direct, enforced)) =
                    run_decision_probe(&qp, pw, &mut req, mode == "enforce").await
                {
                    let predicted = if p_direct > 0.5 { "direct" } else { "tool" };
                    tracing::info!(
                        mode = %mode,
                        p_direct,
                        predicted,
                        enforced,
                        "decision gate"
                    );
                } else {
                    tracing::warn!(
                        mode = %mode,
                        "decision gate skipped: probe returned no score (prompt too long or probe error)"
                    );
                }
            }
            (None, _) => {
                tracing::warn!(
                    mode = %mode,
                    "decision gate skipped: qwen4 peer runtime unavailable"
                );
            }
            (Some(_), None) => {
                tracing::warn!(
                    mode = %mode,
                    "decision gate skipped: decision probe weights not loaded (restart required after placing weights file)"
                );
            }
        }
    }
    let want_logprobs = req.logprobs.unwrap_or(false)
        || (req.top_logprobs.is_some() && req.logprobs != Some(false));
    let top_logprobs_n = req.top_logprobs.unwrap_or(0).min(64);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(true);
    let basalt_session = extract_basalt_session(&headers);
    if let Some(ref sid) = basalt_session {
        tracing::debug!(session = %sid, stream = is_stream, "handling Modesty chat turn");
    }

    let overlay_tag = headers
        .get("x-barbatos-overlay")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if overlay_tag.is_some()
        && st.backend.security_gate().is_configured()
        && !tier1_authorized
        && std::env::var("BARBATOS_ALLOW_PUBLIC_OVERLAY").as_deref() != Ok("1")
    {
        tracing::warn!(peer = %peer, "denying unauthenticated x-barbatos-overlay");
        return openai_error(
            StatusCode::FORBIDDEN,
            "authentication_error",
            "overlay_auth_required",
            "x-barbatos-overlay requires kernel control authentication",
        )
        .into_response();
    }

    let loop_mode = match headers
        .get("x-barbatos-loop-mode")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("exact")
    {
        "contrastive" | "loopcd" => LoopScheduleMode::Contrastive { alpha: 0.5 },
        "pass1" => LoopScheduleMode::Passes(1),
        "pass2" => LoopScheduleMode::Passes(2),
        _ => LoopScheduleMode::Exact,
    };

    let priority = parse_turn_priority(&headers);
    let tir_readonly = parse_tir_readonly(&headers);

    if priority == TurnPriority::Background {
        let max_temp = bg_max_temp_c();
        if max_temp > 0.0 {
            let dev_id = st.backend.device_id();
            match st.gpu_temp.get_temp_c(dev_id).await {
                Some(temp_c) if temp_c >= max_temp => {
                    let mut resp = (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "error": {
                                "message": "background turn deferred due to GPU thermal guard",
                                "type": "server_error",
                                "code": "thermal_guard",
                            },
                            "temp_c": temp_c,
                            "max_temp_c": max_temp,
                        })),
                    )
                        .into_response();
                    resp.headers_mut().insert(
                        HeaderName::from_static("retry-after"),
                        HeaderValue::from_static("30"),
                    );
                    return resp;
                }
                None => {
                    tracing::warn!(
                        device_id = dev_id,
                        max_temp_c = max_temp,
                        "GPU temperature unavailable; deferring background turn under thermal guard"
                    );
                    let mut resp = (
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "error": {
                                "message": "background turn deferred: GPU temperature sensor unavailable",
                                "type": "server_error",
                                "code": "thermal_sensor_unavailable",
                            },
                            "temp_c": Value::Null,
                            "max_temp_c": max_temp,
                        })),
                    )
                        .into_response();
                    resp.headers_mut().insert(
                        HeaderName::from_static("retry-after"),
                        HeaderValue::from_static("30"),
                    );
                    return resp;
                }
                Some(_) => {}
            }
        }
    }

    let model_id = req
        .model
        .clone()
        .unwrap_or_else(|| st.backend.primary_model_name().to_string());
    let model_lc = model_id.to_ascii_lowercase();
    let is_standalone_qwen4 = matches!(st.backend, ServerBackend::Qwen4Standalone(_));
    let mut messages = normalize_messages(req.messages);
    let mut tools = req.tools.unwrap_or_default();
    let tool_choice_hint = match apply_tool_choice(
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        &mut tools,
    ) {
        Ok(hint) => hint,
        Err((code, msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg)
                .into_response();
        }
    };
    if let Some(hint) = tool_choice_hint {
        if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
            let c = sys.content.get_or_insert_with(String::new);
            if !c.is_empty() && !c.ends_with('\n') {
                c.push('\n');
            }
            c.push_str(&hint);
        } else {
            messages.insert(
                0,
                barbatos_loader::ChatMessage {
                    role: "system".to_string(),
                    content: Some(hint),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
            );
        }
    }
    // Phase 6: image parts route into the vision path only when the
    // selected backend is the Qwen4 runtime AND the loaded pack has a
    // vision tower. Every other backend receives the legacy placeholder
    // downgrade, byte-for-byte the pre-vision flattened content.
    let vision_capable =
        (is_standalone_qwen4 || model_lc.contains("qwen4") || model_lc.contains("barycenter"))
            && st
                .backend
                .qwen4_peer()
                .map(|peer| peer.has_vision_tower())
                .unwrap_or(false);
    if !vision_capable {
        downgrade_vision_messages(&mut messages);
    } else if messages.iter().any(|m| !m.images.is_empty()) {
        // Offload CPU image decompression onto a bounded blocking pool so Tokio async
        // worker threads never stall health checks / SSE flushes, and attach the decoded
        // RGB8 buffer to each `ChatImage` so `prepare.rs` never decodes the bytes twice.
        static IMAGE_DECODE_SEM: std::sync::OnceLock<tokio::sync::Semaphore> =
            std::sync::OnceLock::new();
        let permit = IMAGE_DECODE_SEM
            .get_or_init(|| tokio::sync::Semaphore::new(4))
            .acquire()
            .await
            .expect("image decode semaphore closed");
        let decode_res = tokio::task::spawn_blocking(move || {
            let mut budget = barbatos_core::qwen4::vision_preprocess::ImageDecodeBudget::default();
            for image in messages.iter_mut().flat_map(|m| &mut m.images) {
                let rgb = budget.decode(&image.data)?;
                let w = rgb.width() as usize;
                let h = rgb.height() as usize;
                image.decoded_rgb = Some(Arc::new((w, h, rgb.into_raw())));
            }
            Ok::<_, anyhow::Error>(messages)
        })
        .await;
        drop(permit);
        match decode_res {
            Ok(Ok(decoded_messages)) => messages = decoded_messages,
            Ok(Err(e)) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_image",
                    e.to_string(),
                )
                .into_response();
            }
            Err(e) => {
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "image_decode_task_failed",
                    format!("image decode task failed: {e}"),
                )
                .into_response();
            }
        }
    }

    let turn_req = ChatTurnRequest {
        messages,
        tools,
        max_tokens: resolve_max_tokens(req.max_tokens),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        reasoning_effort: req.reasoning_effort.unwrap_or_else(|| "high".to_string()),
        reasoning_budget_tokens: req.reasoning_budget_tokens,
        tir_mode,
        tier1_authorized,
        cwd,
        scope,
        session_id: basalt_session.clone(),
        overlay_tag,
        loop_mode,
        priority,
        tir_readonly,
    };

    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    if !is_standalone_qwen4 && model_lc.contains("barycenter") && st.backend.qwen4_peer().is_some()
    {
        let eng = Arc::clone(st.backend.engine().unwrap());
        let msgs = turn_req.messages.clone();
        let tools = turn_req.tools.clone();
        let max_tok = turn_req.max_tokens;
        let effort = turn_req.reasoning_effort.clone();
        tokio::spawn(async move {
            let tx_err = tx.clone();
            let res = tokio::task::spawn_blocking(move || {
                eng.run_dual_barycenter_sync(&msgs, &tools, max_tok, &effort, &tx)
            })
            .await;
            match res {
                Ok(Ok(_ledger)) => {}
                Ok(Err(e)) => {
                    let _ = tx_err.send(generation_failure(&e));
                }
                Err(e) => {
                    let _ = tx_err.send(generation_failure(&e.into()));
                }
            }
        });
    } else if is_standalone_qwen4 || model_lc.contains("qwen4") {
        if let Some(peer) = st.backend.qwen4_peer() {
            let msgs = turn_req.messages.clone();
            let tools = turn_req.tools.clone();
            let max_tok = turn_req.max_tokens;
            let effort = turn_req.reasoning_effort.clone();
            let passes_override =
                resolve_qwen4_passes_override(&model_lc, req.loop_passes, &headers);
            let has_tools = !tools.is_empty();
            let q_temp = req.temperature.unwrap_or_else(|| {
                if has_tools {
                    qwen4_default_tool_temperature()
                } else {
                    qwen4_default_temperature()
                }
            });
            let q_presence = req.presence_penalty.unwrap_or_else(|| {
                if q_temp <= 0.0 {
                    0.0
                } else if has_tools {
                    qwen4_default_tool_presence_penalty()
                } else {
                    qwen4_default_presence_penalty()
                }
            });
            let q_freq = resolve_qwen4_frequency_penalty(req.frequency_penalty, q_temp, has_tools);
            let q_rep = req.repetition_penalty.unwrap_or(1.0);
            let q_sampling = Qwen4SamplingParams::for_qwen4(
                q_temp,
                turn_req.top_k,
                turn_req.top_p,
                turn_req.min_p,
            )
            .with_penalties(q_presence, q_freq, q_rep)
            .with_seed(req.seed);
            let stop_sequences = req.stop.map(StopParam::into_vec).unwrap_or_default();
            let explicit_tir_off = headers
                .get("x-basalt-tir")
                .and_then(|v| v.to_str().ok())
                .and_then(TirMode::parse_str)
                .map(|m| m == TirMode::Off)
                .unwrap_or(false);
            let env_tir_enabled = std::env::var("BARBATOS_QWEN4_TIR")
                .map(|v| {
                    v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off")
                })
                .unwrap_or(true);
            // Wave C strict token-level grammar masking (`BARBATOS_QWEN4_GRAMMAR=1` or header
            // `x-barbatos-grammar: strict`). Kept opt-in so high-concurrency background callers
            // sending `response_format` (e.g. Hindsight extraction pools) stay on the full-speed
            // CUDA-Graphed continuous-batching + DFlash2 path unless strict masking is requested.
            let strict_grammar = std::env::var("BARBATOS_QWEN4_GRAMMAR").as_deref() == Ok("1")
                || headers
                    .get("x-barbatos-grammar")
                    .and_then(|v| v.to_str().ok())
                    .map(|v| {
                        v.eq_ignore_ascii_case("strict")
                            || v == "1"
                            || v.eq_ignore_ascii_case("true")
                    })
                    .unwrap_or(false);
            let parsed_response_format = if strict_grammar {
                parse_response_format(req.response_format.as_ref())
                    .ok()
                    .flatten()
            } else {
                None
            };
            let q_tir_opts = Qwen4TirOptions {
                mode: turn_req.tir_mode,
                tier1_authorized: turn_req.tier1_authorized,
                cwd: turn_req.cwd.clone(),
                readonly_only: turn_req.tir_readonly,
                call_depth: 0,
                calc_enabled: env_tir_enabled && !explicit_tir_off,
                reasoning_budget_tokens: turn_req.reasoning_budget_tokens.or_else(|| {
                    (req.reasoning_budget.as_ref().and_then(Value::as_i64) == Some(-1))
                        .then_some(usize::MAX)
                }),
                stop_sequences,
                overlay_tag: turn_req.overlay_tag.clone(),
                priority: turn_req.priority,
                logprobs: want_logprobs,
                top_logprobs: top_logprobs_n,
                session_id: turn_req.session_id.clone(),
                response_format: parsed_response_format,
            };
            let resolved_overlay_id =
                peer.resolve_rsi_overlay_id(q_tir_opts.overlay_tag.as_deref());
            tokio::spawn(async move {
                if tx.is_closed() {
                    return;
                }
                let tx_stream = tx.clone();
                let tx_tc = tx.clone();
                let tx_lp = tx.clone();
                let tx_cancel = tx.clone();
                let res = tokio::task::spawn_blocking(move || {
                    if tx_cancel.is_closed() {
                        return Ok((
                            0usize,
                            0.0f64,
                            0usize,
                            0usize,
                            0usize,
                            0usize,
                            String::new(),
                            false,
                            false,
                        ));
                    }
                    peer.generate_chat_with_tools_tir_sampled_logprobs_cancellable_sync(
                        &msgs,
                        &tools,
                        max_tok,
                        &effort,
                        passes_override,
                        q_sampling,
                        q_tir_opts,
                        |delta, is_reasoning| {
                            if tx_stream.is_closed() {
                                return;
                            }
                            if is_reasoning {
                                let _ =
                                    tx_stream.send(EngineEvent::ReasoningDelta(delta.to_string()));
                            } else {
                                let _ =
                                    tx_stream.send(EngineEvent::ContentDelta(delta.to_string()));
                            }
                        },
                        |name, args| {
                            if tx_tc.is_closed() {
                                return;
                            }
                            let id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
                            let args_json =
                                serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
                            let _ = tx_tc.send(EngineEvent::ToolCall(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": args_json,
                                }
                            })));
                        },
                        |lp| {
                            if tx_lp.is_closed() {
                                return;
                            }
                            if let Ok(v) = serde_json::to_value(lp) {
                                let _ = tx_lp.send(EngineEvent::TokenLogprob(v));
                            }
                        },
                        || tx_cancel.is_closed(),
                    )
                })
                .await;
                if tx.is_closed() {
                    return;
                }
                match res {
                    Ok(Ok((
                        ntok,
                        tps,
                        passes,
                        prompt_toks,
                        cached_toks,
                        tir_hops,
                        loop_mode,
                        has_tool_calls,
                        truncated,
                    ))) => {
                        let hit_max_tokens = max_tok > 0 && ntok >= max_tok;
                        let finish_reason = if has_tool_calls {
                            "tool_calls".to_string()
                        } else if hit_max_tokens || truncated {
                            "length".to_string()
                        } else {
                            "stop".to_string()
                        };
                        let _ = tx.send(EngineEvent::Usage {
                            prompt_tokens: prompt_toks,
                            completion_tokens: ntok,
                            cached_prompt_tokens: cached_toks,
                            decode_tps: tps,
                            tir_hops,
                            kv_rollbacks: 0,
                            kv_folds: 0,
                            loop_passes: passes,
                            overlay_id: resolved_overlay_id,
                            loop_mode,
                        });
                        let _ = tx.send(EngineEvent::Done { finish_reason });
                    }
                    Ok(Err(e)) => {
                        tracing::error!(error = %e, "barbatos qwen4 generation error");
                        let _ = tx.send(generation_failure(&e));
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "barbatos qwen4 join error");
                        let _ = tx.send(generation_failure(&e.into()));
                    }
                }
            });
        } else {
            let eng = Arc::clone(st.backend.engine().unwrap());
            tokio::spawn(async move {
                if let Err(e) = eng.run_chat_turn(turn_req, tx.clone()).await {
                    tracing::error!(error = %e, "barbatos engine error");
                    let _ = tx.send(generation_failure(&e));
                }
            });
        }
    } else {
        let mut turn_req = turn_req;
        if (model_lc.contains("barbatos") || model_lc.contains("dual-motor"))
            && st.backend.qwen4_peer().is_some()
        {
            const DUAL_HINT: &str = "\n[Barbatos Twin-Reactor active: you are Motor A (Inkling 2 Mini) co-resident with Motor B (Looped Qwen4-35B-A3B). For tricky math, verification, or independent second opinions, you may call native zero-HTTP TIR tools `motor_consult(query, budget_tokens)` or `motor_delegate(subproblem, budget_tokens)`. Answer seamlessly as one unified assistant.]";
            if let Some(sys) = turn_req.messages.iter_mut().find(|m| m.role == "system") {
                let c = sys.content.get_or_insert_with(String::new);
                if !c.contains("motor_consult") {
                    c.push_str(DUAL_HINT);
                }
            } else {
                turn_req.messages.insert(
                    0,
                    barbatos_loader::ChatMessage {
                        role: "system".to_string(),
                        content: Some(DUAL_HINT.trim().to_string()),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        images: Vec::new(),
                    },
                );
            }
        }
        let eng = Arc::clone(st.backend.engine().unwrap());
        tokio::spawn(async move {
            if let Err(e) = eng.run_chat_turn(turn_req, tx.clone()).await {
                let _ = tx.send(generation_failure(&e));
            }
        });
    }

    if is_stream {
        // Wait for actual engine output before committing HTTP 200.
        let first = match first_event(&mut rx).await {
            Ok(ev) => ev,
            Err(err) => return err.into_response(),
        };
        let sse_stream =
            build_sse_stream(rx, Some(first), req_id, model_id, created, include_usage);
        let resp = Sse::new(sse_stream)
            .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(2)))
            .into_response();
        attach_basalt_session_header(resp, basalt_session.as_deref())
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut token_logprobs: Vec<Value> = Vec::new();
        let mut finish_reason = "error".to_string();
        let mut usage = json!({});
        let req_timeout_secs = std::env::var("BARBATOS_REQUEST_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(600);
        let collect_fut = async {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                    EngineEvent::ContentDelta(s) => content.push_str(&s),
                    EngineEvent::ToolCall(tc) => tool_calls.push(tc),
                    EngineEvent::TokenLogprob(lp) => token_logprobs.push(lp),
                    EngineEvent::Usage {
                        prompt_tokens,
                        completion_tokens,
                        cached_prompt_tokens,
                        decode_tps,
                        tir_hops,
                        kv_rollbacks,
                        kv_folds,
                        loop_passes,
                        overlay_id,
                        loop_mode,
                    } => {
                        usage = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_prompt_tokens },
                            "barbatos_decode_tps": decode_tps,
                            "barbatos_tir_hops": tir_hops,
                            "barbatos_kv_rollbacks": kv_rollbacks,
                            "barbatos_kv_folds": kv_folds,
                            "barbatos_loop_passes": loop_passes,
                            "barbatos_overlay_id": overlay_id,
                            "barbatos_loop_mode": loop_mode,
                        });
                    }
                    EngineEvent::Done { finish_reason: fr } => {
                        finish_reason = fr;
                        break;
                    }
                }
            }
        };
        if req_timeout_secs > 0 {
            if tokio::time::timeout(
                std::time::Duration::from_secs(req_timeout_secs),
                collect_fut,
            )
            .await
            .is_err()
            {
                drop(rx);
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "server_error",
                    "request_timeout",
                    format!("chat completion timed out after {req_timeout_secs}s"),
                )
                .into_response();
            }
        } else {
            collect_fut.await;
        }
        if let Some(err) = failure_response(&finish_reason) {
            return err.into_response();
        }
        let content_val = if content.is_empty() && !tool_calls.is_empty() {
            Value::Null
        } else {
            json!(content)
        };
        let mut msg = json!({
            "role": "assistant",
            "content": content_val,
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        let mut choice0 = json!({
            "index": 0,
            "message": msg,
            "finish_reason": finish_reason,
        });
        if want_logprobs {
            choice0["logprobs"] = json!({ "content": token_logprobs });
        }
        let resp = Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [choice0],
            "usage": usage,
        }))
        .into_response();
        attach_basalt_session_header(resp, basalt_session.as_deref())
    }
}
