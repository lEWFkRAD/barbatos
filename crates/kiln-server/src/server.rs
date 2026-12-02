//! Drop-in Modesty `:8010` / staging `:8012` Axum HTTP/SSE inference server + live KV/RSI control plane.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use kiln_core::{ChatTurnRequest, EngineEvent, KilnEngine, LoopScheduleMode};
use kiln_loader::ChatMessage;
use kiln_rsi::OverlayId;
use kiln_tir::{AuthDecision, TirMode};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<KilnEngine>,
}

pub fn build_router(engine: Arc<KilnEngine>) -> Router {
    let state = AppState { engine };
    Router::new()
        // Modesty & OpenAI drop-in endpoints
        .route("/v1/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        // Native Kiln KV & Live RSI control plane (strictly loopback + HMAC gated)
        .route("/v1/kv/telemetry", get(kv_telemetry))
        .route("/v1/rsi/overlays", get(list_overlays))
        .route("/v1/rsi/overlays/load", post(load_overlay))
        .route("/v1/rsi/overlays/rollback", post(rollback_overlay))
        .route("/v1/rsi/overlays/:id/promote", post(promote_overlay))
        .route("/v1/rsi/overlays/:id", delete(unload_overlay))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn serve(engine: Arc<KilnEngine>, bind: &str) -> Result<()> {
    let addr: SocketAddr = bind.parse()?;
    let app = build_router(engine);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("kiln serving OpenAI/Modesty SSE + TIR + Live RSI on http://{addr}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

fn header_pairs(headers: &HeaderMap) -> Vec<(&str, &str)> {
    headers
        .iter()
        .filter_map(|(k, v)| v.to_str().ok().map(|vs| (k.as_str(), vs)))
        .collect()
}

fn require_control_auth(
    engine: &KilnEngine,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> std::result::Result<(), (StatusCode, Json<Value>)> {
    // If no kernel token file is configured, still require strict loopback with zero proxy headers!
    let pairs = header_pairs(headers);
    if !engine.security_gate.is_configured() {
        let ip = peer.map(|p| p.ip());
        let is_lb = ip.map(kiln_tir::is_strict_loopback).unwrap_or(false);
        let has_fwd = pairs.iter().any(|(k, _)| kiln_tir::is_forwarding_header(k));
        if is_lb && !has_fwd {
            return Ok(());
        }
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "control endpoints require strict loopback"})),
        ));
    }
    match engine.security_gate.authorize(peer.map(|p| p.ip()), pairs) {
        AuthDecision::Authorized { .. } => Ok(()),
        AuthDecision::Denied { reason } => Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": format!("control auth denied: {reason:?}")})),
        )),
    }
}

async fn health(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "engine": "kiln",
        "model": st.engine.model_name,
    }))
}

async fn status(State(st): State<AppState>) -> Json<Value> {
    let (used_mib, total_mib) = st.engine.gpu_vram_mib();
    let kv = st.engine.kv_telemetry();
    let overlays = st.engine.overlays();
    Json(json!({
        "loaded": true,
        "engine": "kiln",
        "model": st.engine.model_name,
        "cache_max_tokens": st.engine.max_context_tokens,
        "ctx": st.engine.max_context_tokens,
        "vram_used_mib": used_mib,
        "vram_total_mib": total_mib,
        "temp_c": 0.0,
        "machine": {
            "gpu": {
                "name": st.engine.gpu_info.name,
                "sm": format!("{}.{}", st.engine.gpu_info.compute_major, st.engine.gpu_info.compute_minor),
                "used_mib": used_mib,
                "total_mib": total_mib,
                "temp_c": 0.0,
            }
        },
        "kiln": {
            "dflash2_loaded": st.engine.dflash2_loaded(),
            "tir_worker_configured": st.engine.worker_client.is_some(),
            "kv": kv,
            "overlays": overlays,
        }
    }))
}

async fn models(State(st): State<AppState>) -> Json<Value> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.engine.model_name,
            "object": "model",
            "created": now,
            "owned_by": "kiln",
            "max_model_len": st.engine.max_context_tokens,
        }]
    }))
}

async fn kv_telemetry(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    Ok(Json(json!({
        "kv": st.engine.kv_telemetry(),
        "gpu_vram_mib": st.engine.gpu_vram_mib(),
    })))
}

async fn list_overlays(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    Ok(Json(json!({ "overlays": st.engine.overlays() })))
}

#[derive(Debug, Deserialize)]
struct LoadOverlayReq {
    path: PathBuf,
}

async fn load_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    Json(body): Json<LoadOverlayReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    match st.engine.load_rsi_overlay(&body.path) {
        Ok(info) => Ok(Json(json!({ "ok": true, "overlay": info }))),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )),
    }
}

async fn promote_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    match st.engine.promote_rsi_overlay(OverlayId(id)) {
        Ok(()) => Ok(Json(json!({ "ok": true, "promoted": id }))),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )),
    }
}

async fn rollback_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    st.engine.rollback_rsi_to_base();
    Ok(Json(json!({ "ok": true, "active_overlay": 0 })))
}

async fn unload_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    match st.engine.unload_rsi_overlay(OverlayId(id)) {
        Ok(()) => Ok(Json(json!({ "ok": true, "unloaded": id }))),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )),
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning_budget_tokens: Option<usize>,
}

async fn chat_completions(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let pairs = header_pairs(&headers);
    let auth = st.engine.security_gate.authorize(Some(peer.ip()), pairs);
    let (tier1_authorized, tir_mode, cwd, scope) = match auth {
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
    };

    let overlay_tag = headers
        .get("x-kiln-overlay")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let loop_mode = match headers
        .get("x-kiln-loop-mode")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("exact")
    {
        "contrastive" | "loopcd" => LoopScheduleMode::Contrastive { alpha: 0.5 },
        "pass1" => LoopScheduleMode::Passes(1),
        "pass2" => LoopScheduleMode::Passes(2),
        _ => LoopScheduleMode::Exact,
    };

    let turn_req = ChatTurnRequest {
        messages: req.messages,
        tools: req.tools,
        max_tokens: req.max_tokens.unwrap_or(512).min(8192),
        temperature: req.temperature.unwrap_or(0.0),
        reasoning_effort: req.reasoning_effort.unwrap_or_else(|| "high".to_string()),
        reasoning_budget_tokens: req.reasoning_budget_tokens,
        tir_mode,
        tier1_authorized,
        cwd,
        scope,
        overlay_tag,
        loop_mode,
    };

    let model_id = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let eng = Arc::clone(&st.engine);
    tokio::spawn(async move {
        if let Err(e) = eng.run_chat_turn(turn_req, tx.clone()).await {
            let _ = tx.send(EngineEvent::ContentDelta(format!("\n[kiln error: {e}]")));
            let _ = tx.send(EngineEvent::Done {
                finish_reason: "error".to_string(),
            });
        }
    });

    if req.stream {
        let sse_stream = build_sse_stream(rx, req_id, model_id, created);
        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut usage = json!({});
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                EngineEvent::ContentDelta(s) => content.push_str(&s),
                EngineEvent::ToolCall(tc) => tool_calls.push(tc),
                EngineEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    cached_prompt_tokens,
                    decode_tps,
                    tir_hops,
                    kv_rollbacks,
                    kv_folds,
                } => {
                    usage = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_prompt_tokens },
                        "kiln_decode_tps": decode_tps,
                        "kiln_tir_hops": tir_hops,
                        "kiln_kv_rollbacks": kv_rollbacks,
                        "kiln_kv_folds": kv_folds,
                    });
                }
                EngineEvent::Done { finish_reason: fr } => {
                    finish_reason = fr;
                    break;
                }
            }
        }
        let mut msg = json!({
            "role": "assistant",
            "content": content,
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }))
        .into_response()
    }
}

fn build_sse_stream(
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    req_id: String,
    model_id: String,
    created: u64,
) -> impl Stream<Item = std::result::Result<Event, Infallible>> {
    stream::unfold((rx, false), move |(mut rx, finished)| {
        let req_id = req_id.clone();
        let model_id = model_id.clone();
        async move {
            if finished {
                return None;
            }
            match rx.recv().await {
                Some(EngineEvent::ReasoningDelta(text)) => {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": text },
                            "finish_reason": Value::Null
                        }]
                    });
                    Some((Ok(Event::default().data(payload.to_string())), (rx, false)))
                }
                Some(EngineEvent::ContentDelta(text)) => {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": text },
                            "finish_reason": Value::Null
                        }]
                    });
                    Some((Ok(Event::default().data(payload.to_string())), (rx, false)))
                }
                Some(EngineEvent::ToolCall(tc)) => {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": { "tool_calls": [tc] },
                            "finish_reason": Value::Null
                        }]
                    });
                    Some((Ok(Event::default().data(payload.to_string())), (rx, false)))
                }
                Some(EngineEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    cached_prompt_tokens,
                    decode_tps,
                    tir_hops,
                    kv_rollbacks,
                    kv_folds,
                }) => {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_prompt_tokens },
                            "kiln_decode_tps": decode_tps,
                            "kiln_tir_hops": tir_hops,
                            "kiln_kv_rollbacks": kv_rollbacks,
                            "kiln_kv_folds": kv_folds,
                        }
                    });
                    Some((Ok(Event::default().data(payload.to_string())), (rx, false)))
                }
                Some(EngineEvent::Done { finish_reason }) => {
                    let payload = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }]
                    });
                    Some((Ok(Event::default().data(payload.to_string())), (rx, true)))
                }
                None => Some((Ok(Event::default().data("[DONE]")), (rx, true))),
            }
        }
    })
}
