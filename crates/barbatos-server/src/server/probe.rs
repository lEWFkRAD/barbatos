//! JEPA-style decision probe and `/v1/hidden` diagnostic endpoint.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use barbatos_core::Qwen4PeerRuntime;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::multimodal::{normalize_messages, FlexibleChatMessage};

use super::auth::require_control_auth;
use super::chat::ChatCompletionReq;
use super::{openai_error, AppState};

#[derive(Debug, Deserialize)]
pub(super) struct ProbeWeights {
    pub(super) dim: usize,
    pub(super) w: Vec<f32>,
    pub(super) b: f32,
    pub(super) mu: Vec<f32>,
    pub(super) sd: Vec<f32>,
}

pub(super) fn load_probe_weights() -> Option<&'static ProbeWeights> {
    static W: std::sync::OnceLock<Option<ProbeWeights>> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let path = std::env::var("BARBATOS_DECISION_PROBE_FILE").unwrap_or_else(|_| {
            format!(
                "{}/.config/barbatos/decision_probe.json",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let raw = std::fs::read_to_string(&path).ok()?;
        let pw: ProbeWeights = serde_json::from_str(&raw).ok()?;
        if pw.w.len() != pw.dim || pw.mu.len() != pw.dim || pw.sd.len() != pw.dim {
            tracing::warn!(
                path = %path,
                dim = pw.dim,
                w_len = pw.w.len(),
                mu_len = pw.mu.len(),
                sd_len = pw.sd.len(),
                "decision probe weights rejected: dimension mismatch"
            );
            return None;
        }
        if !pw.b.is_finite()
            || pw.w.iter().any(|x| !x.is_finite())
            || pw.mu.iter().any(|x| !x.is_finite())
            || pw.sd.iter().any(|x| !x.is_finite() || x.abs() < 1e-12)
        {
            tracing::warn!(
                path = %path,
                "decision probe weights rejected: non-finite value or near-zero sd"
            );
            return None;
        }
        tracing::info!(path = %path, dim = pw.dim, "decision probe weights loaded");
        Some(pw)
    })
    .as_ref()
}

pub(super) fn score_probe(pw: &ProbeWeights, h: &[f32]) -> Option<f32> {
    if h.len() != pw.dim {
        return None;
    }
    let mut z = 0.0f32;
    for i in 0..pw.dim {
        let sd = pw.sd[i];
        if !sd.is_finite() || sd.abs() < 1e-12 {
            return None;
        }
        z += ((h[i] - pw.mu[i]) / sd) * pw.w[i];
    }
    z += pw.b;
    if !z.is_finite() {
        return None;
    }
    Some(1.0 / (1.0 + (-z).exp()))
}

fn decision_probe_tools_block(tools: &[Value]) -> String {
    let mut blk = String::from(
        "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        blk.push_str(&t.to_string());
        blk.push('\n');
    }
    blk.push_str("</tools>\n");
    blk
}

fn decision_probe_max_tokens(max_ctx: usize) -> usize {
    let default_cap = 16_384usize;
    let configured = std::env::var("BARBATOS_DECISION_PROBE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_cap);
    configured.min(max_ctx.saturating_sub(64))
}

/// Score the prompt with the decision probe. Returns `(p_direct, enforced)`.
/// When `enforce` is true and the probe predicts a direct answer while tools are
/// present, tools and thinking are stripped from this request.
pub(super) async fn run_decision_probe(
    qp: &Arc<Qwen4PeerRuntime>,
    pw: &'static ProbeWeights,
    req: &mut ChatCompletionReq,
    enforce: bool,
) -> Option<(f32, bool)> {
    let mut msgs = normalize_messages(req.messages.clone());
    // Decision probe operates on text only; downgrade any image parts so `render_chat_tokens`
    // never errors on un-preprocessed `token_count == 0` images.
    crate::multimodal::downgrade_vision_messages(&mut msgs);
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    if let Some(tools) = req.tools.as_ref().filter(|t| !t.is_empty()) {
        let blk = decision_probe_tools_block(tools);
        if let Some(sys) = msgs.iter_mut().find(|m| m.role == "system") {
            let c = sys.content.get_or_insert_with(String::new);
            if !c.contains("<tools>") {
                if !c.is_empty() && !c.ends_with('\n') {
                    c.push('\n');
                }
                c.push_str(&blk);
            }
        } else {
            msgs.insert(
                0,
                barbatos_loader::ChatMessage {
                    role: "system".to_string(),
                    content: Some(format!("You are Barbatos Qwen4-35B-A3B.\n{blk}")),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
            );
        }
    }
    let opts = barbatos_loader::ChatTemplateOptions {
        reasoning_effort: "none".to_string(),
        add_generation_prompt: true,
        preserve_thinking: false,
    };
    // Injection-safe token renderer (encodes user/tool text with allow_special = false).
    let ids = qp.tokenizer.render_chat_tokens(&msgs, &opts).ok()?;
    let max_probe_toks = decision_probe_max_tokens(qp.max_ctx);
    if ids.is_empty() || ids.len() > max_probe_toks {
        return None;
    }
    let qp2 = Arc::clone(qp);
    let summary = tokio::task::spawn_blocking(move || qp2.probe_hidden_tokens(&ids, 1))
        .await
        .ok()?
        .ok()?;
    let p_direct = score_probe(pw, summary.hidden_state.as_ref()?)?;
    let mut enforced = false;
    if enforce && p_direct > 0.5 && has_tools {
        req.tools = None;
        req.reasoning_effort = Some("none".to_string());
        enforced = true;
    }
    Some((p_direct, enforced))
}

/// Request body for `POST /v1/hidden`.
#[derive(Debug, Default, Deserialize)]
pub(super) struct HiddenProbeReq {
    /// Raw prompt text, encoded as-is (use this to send an exact rendered prompt).
    #[serde(default)]
    prompt: Option<String>,
    /// Alternative to `prompt`: chat messages rendered with the Qwen4 chat template.
    #[serde(default)]
    messages: Option<Vec<FlexibleChatMessage>>,
    /// Top-k next-token distribution to return (1..=64, default 8).
    #[serde(default)]
    k: Option<usize>,
    /// Include the hidden-state vector in the response (default true).
    #[serde(default)]
    include_hidden: Option<bool>,
    /// Reasoning effort used when rendering `messages` ("none" disables thinking).
    #[serde(default)]
    reasoning_effort: Option<String>,
}

/// Diagnostic endpoint: one forward pass over the prompt on a fresh temporary slot,
/// returning the next-token top-k and the final pre-lm_head hidden state at the last
/// token. Control-plane auth required. Does not touch warm chat lanes or keep KV.
pub(super) async fn hidden_probe(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    Json(req): Json<HiddenProbeReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    let Some(qp) = st.backend.qwen4_peer() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "qwen4_not_loaded",
            "Qwen4-35B-A3B runtime is not loaded",
        ));
    };
    let tokens = if let Some(p) = req.prompt.as_ref().filter(|p| !p.trim().is_empty()) {
        qp.tokenizer.encode(p, true)
    } else if let Some(msgs) = req.messages.as_ref().filter(|m| !m.is_empty()) {
        let mut msgs = normalize_messages(msgs.clone());
        crate::multimodal::downgrade_vision_messages(&mut msgs);
        let opts = barbatos_loader::ChatTemplateOptions {
            reasoning_effort: req
                .reasoning_effort
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        qp.tokenizer.render_chat_tokens(&msgs, &opts).map_err(|e| {
            openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "render_failed",
                format!("failed to render chat messages: {e}"),
            )
        })?
    } else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_prompt",
            "provide either `prompt` (raw text) or `messages` (chat turns)",
        ));
    };
    if tokens.is_empty() {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_prompt",
            "prompt tokenized to zero tokens",
        ));
    }
    let limit = qp.max_ctx.saturating_sub(64);
    if tokens.len() > limit {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt_too_long",
            format!(
                "prompt is {} tokens; the probe limit is {} tokens",
                tokens.len(),
                limit
            ),
        ));
    }
    let k = req.k.unwrap_or(8).clamp(1, 64);
    let include_hidden = req.include_hidden.unwrap_or(true);
    let prompt_tokens = tokens.len();
    let probe_ids = tokens.clone();
    let qp_for_probe = Arc::clone(&qp);
    let t0 = Instant::now();
    let summary =
        tokio::task::spawn_blocking(move || qp_for_probe.probe_hidden_tokens(&probe_ids, k))
            .await
            .map_err(|e| {
                tracing::error!(error = %e, "hidden_probe blocking task failed");
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "hidden probe task failed",
                )
            })?
            .map_err(|e| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "probe_failed",
                    e.to_string(),
                )
            })?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let top: Vec<Value> = summary
        .token_ids
        .iter()
        .zip(summary.probs.iter())
        .map(|(&id, &p)| {
            json!({
                "id": id,
                "token": String::from_utf8_lossy(qp.tokenizer.token_bytes(id)).to_string(),
                "prob": p,
            })
        })
        .collect();
    let mut out = json!({
        "object": "hidden_probe",
        "prompt_tokens": prompt_tokens,
        "prefill_ms": prefill_ms,
        "entropy": summary.entropy,
        "margin": summary.margin,
        "top": top,
    });
    if include_hidden {
        if let Some(h) = summary.hidden_state.as_ref() {
            out["hidden_dim"] = json!(h.len());
            out["hidden"] = json!(h);
        }
    }
    Ok(Json(out))
}
