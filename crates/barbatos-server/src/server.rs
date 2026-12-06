//! Drop-in Modesty `:8010` / staging `:8012` Axum HTTP/SSE inference server + live KV/RSI control plane.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use barbatos_core::{
    BarbatosEngine, ChatTurnRequest, EngineEvent, LoopScheduleMode, Qwen4SamplingParams,
    TurnPriority,
};
use barbatos_rsi::OverlayId;
use barbatos_tir::{AuthDecision, TirMode};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use crate::multimodal::{normalize_messages, FlexibleChatMessage};

const GPU_TEMP_CACHE_TTL: Duration = Duration::from_secs(5);
const GPU_TEMP_QUERY_TIMEOUT: Duration = Duration::from_secs(1);
const HEADER_BASALT_SESSION: &str = "x-basalt-session";
const DEFAULT_BG_MAX_TEMP_C: f64 = 82.0;

fn bg_max_temp_c() -> f64 {
    std::env::var("BARBATOS_BG_MAX_TEMP_C")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_BG_MAX_TEMP_C)
}

fn parse_turn_priority(headers: &HeaderMap) -> TurnPriority {
    match headers
        .get("x-barbatos-priority")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("background") | Some("bg") | Some("low") => TurnPriority::Background,
        _ => TurnPriority::Interactive,
    }
}

fn parse_tir_readonly(headers: &HeaderMap) -> bool {
    matches!(
        headers
            .get("x-barbatos-tir-policy")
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
fn resolve_qwen4_passes_override(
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

#[derive(Clone, Default)]
pub struct GpuTempCache {
    inner: Arc<Mutex<Option<(Instant, f64)>>>,
}

impl GpuTempCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return cached GPU temperature in Celsius (5s TTL), querying `nvidia-smi` on miss and
    /// falling back to `0.0` if unavailable.
    pub async fn get_temp_c(&self, device_id: i32) -> f64 {
        {
            let guard = self.inner.lock().await;
            if let Some((ts, temp_c)) = *guard {
                if ts.elapsed() < GPU_TEMP_CACHE_TTL {
                    return temp_c;
                }
            }
        }

        let measured = query_gpu_temp_c(device_id).await;
        let mut guard = self.inner.lock().await;
        *guard = Some((Instant::now(), measured));
        measured
    }
}

async fn query_gpu_temp_c(device_id: i32) -> f64 {
    let idx = device_id.max(0).to_string();
    let fut = tokio::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            &idx,
        ])
        .output();

    match tokio::time::timeout(GPU_TEMP_QUERY_TIMEOUT, fut).await {
        Ok(Ok(output)) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_nvidia_smi_temp(&stdout)
        }
        _ => 0.0,
    }
}

fn parse_nvidia_smi_temp(stdout: &str) -> f64 {
    stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .and_then(|line| line.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0)
}

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<BarbatosEngine>,
    pub gpu_temp: GpuTempCache,
}

pub fn build_router(engine: Arc<BarbatosEngine>) -> Router {
    let state = AppState {
        engine,
        gpu_temp: GpuTempCache::new(),
    };
    Router::new()
        // Modesty & OpenAI drop-in endpoints
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        // Native Barbatos KV & Live RSI control plane (strictly loopback + HMAC gated)
        .route("/v1/kv/telemetry", get(kv_telemetry))
        .route("/v1/rsi/overlays", get(list_overlays))
        .route("/v1/rsi/overlays/load", post(load_overlay))
        .route("/v1/rsi/overlays/rollback", post(rollback_overlay))
        .route("/v1/rsi/overlays/:id/promote", post(promote_overlay))
        .route("/v1/rsi/overlays/:id/pin", post(pin_overlay).delete(unpin_overlay))
        .route("/v1/rsi/overlays/:id", delete(unload_overlay))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub async fn serve(engine: Arc<BarbatosEngine>, bind: &str) -> Result<()> {
    let addr: SocketAddr = bind.parse()?;
    let app = build_router(engine);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("barbatos serving OpenAI/Modesty SSE + TIR + Live RSI on http://{addr}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                sigterm.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            println!("barbatos received SIGINT, shutting down gracefully...");
        }
        _ = terminate => {
            println!("barbatos received SIGTERM, shutting down gracefully...");
        }
    }
}

fn header_pairs(headers: &HeaderMap) -> Vec<(&str, &str)> {
    headers
        .iter()
        .filter_map(|(k, v)| v.to_str().ok().map(|vs| (k.as_str(), vs)))
        .collect()
}

fn extract_basalt_session(headers: &HeaderMap) -> Option<String> {
    headers
        .get(HEADER_BASALT_SESSION)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn attach_basalt_session_header(mut resp: Response, session: Option<&str>) -> Response {
    if let Some(sid) = session {
        if let Ok(val) = HeaderValue::from_str(sid) {
            resp.headers_mut()
                .insert(HeaderName::from_static(HEADER_BASALT_SESSION), val);
        }
    }
    resp
}

fn require_control_auth(
    engine: &BarbatosEngine,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> std::result::Result<(), (StatusCode, Json<Value>)> {
    // If no kernel token file is configured, still require strict loopback with zero proxy headers!
    let pairs = header_pairs(headers);
    if !engine.security_gate.is_configured() {
        let ip = peer.map(|p| p.ip());
        let is_lb = ip.map(barbatos_tir::is_strict_loopback).unwrap_or(false);
        let has_fwd = pairs.iter().any(|(k, _)| barbatos_tir::is_forwarding_header(k));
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
        "engine": "barbatos",
        "model": st.engine.model_name,
    }))
}

async fn status(State(st): State<AppState>) -> Json<Value> {
    let (used_mib, total_mib) = st.engine.gpu_vram_mib();
    let kv = st.engine.kv_telemetry();
    let overlays = st.engine.overlays();
    let temp_c = st.gpu_temp.get_temp_c(st.engine.gpu_info.device_id).await;
    Json(json!({
        "loaded": true,
        "engine": "barbatos",
        "model": st.engine.model_name,
        "cache_max_tokens": st.engine.max_context_tokens,
        "ctx": st.engine.max_context_tokens,
        "vram_used_mib": used_mib,
        "vram_total_mib": total_mib,
        "temp_c": temp_c,
        "machine": {
            "gpu": {
                "name": st.engine.gpu_info.name,
                "sm": format!("{}.{}", st.engine.gpu_info.compute_major, st.engine.gpu_info.compute_minor),
                "used_mib": used_mib,
                "total_mib": total_mib,
                "temp_c": temp_c,
            }
        },
        "barbatos": {
            "model_sha256": st.engine.model_sha256,
            "loop_config": st.engine.loop_config_desc,
            "quantization": st.engine.quantization_desc,
            "default_loop_mode": "exact",
            "kv_compaction": if st.engine.auto_residual_compact { "res2" } else { "fp8" },
            "bg_max_temp_c": bg_max_temp_c(),
            "dflash2_loaded": st.engine.dflash2_loaded(),
            "tir_worker_configured": st.engine.worker_client.is_some(),
            "dual_motor": st.engine.qwen4_peer().map(|p| {
                let (caps, reps) = p.graph_stats();
                let df2 = p.dflash2_stats();
                let (df_steps, df_acc, df_caps, df_reps) = df2.unwrap_or((0, 0, 0, 0));
                let df_al = if df_steps > 0 {
                    ((df_acc as f64 / df_steps as f64) * 100.0).round() / 100.0
                } else {
                    0.0
                };
                let (cb_steps, cb_toks) = p.continuous_batch_stats();
                json!({
                    "enabled": true,
                    "peer_model": p.model_name,
                    "peer_sha256": p.pack_sha256,
                    "qwen4_slots": p.num_slots(),
                    "qwen4_chat_lanes": p.num_chat_lanes(),
                    "qwen4_max_ctx": p.max_ctx(),
                    "qwen4_default_passes": p.default_loop_passes(),
                    "qwen4_max_passes": p.max_loop_passes(),
                    "qwen4_graph_captures": caps,
                    "qwen4_graph_replays": reps,
                    "qwen4_continuous_batch_steps": cb_steps,
                    "qwen4_continuous_batch_tokens": cb_toks,
                    "qwen4_dflash2_loaded": df2.is_some(),
                    "qwen4_dflash2_steps": df_steps,
                    "qwen4_dflash2_accepted_tokens": df_acc,
                    "qwen4_dflash2_mean_accept_len": df_al,
                    "qwen4_dflash2_graph_captures": df_caps,
                    "qwen4_dflash2_graph_replays": df_reps,
                    "platos_key_loaded": p.platos_key_loaded(),
                })
            }).unwrap_or_else(|| json!({"enabled": false})),
            "kv": kv,
            "overlays": overlays,
            "perf": st.engine.engine_perf_stats(),
        }
    }))
}

async fn models(State(st): State<AppState>) -> Json<Value> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut data = vec![json!({
        "id": st.engine.model_name,
        "object": "model",
        "created": now,
        "owned_by": "barbatos",
        "max_model_len": st.engine.max_context_tokens,
    })];
    if let Some(peer) = st.engine.qwen4_peer() {
        let peer_ctx = peer.max_ctx();
        let dual_ctx = st.engine.max_context_tokens.min(peer_ctx);
        data.push(json!({
            "id": "qwen4-35b-a3b",
            "object": "model",
            "created": now,
            "owned_by": "barbatos-qwen4",
            "max_model_len": peer_ctx,
            "pack_name": peer.model_name,
            "loop_passes": peer.default_loop_passes(),
        }));
        if peer.default_loop_passes() > 1 {
            data.push(json!({
                "id": "qwen4-35b-a3b-fast",
                "object": "model",
                "created": now,
                "owned_by": "barbatos-qwen4-fast",
                "max_model_len": peer_ctx,
                "pack_name": peer.model_name,
                "loop_passes": 1,
            }));
        }
        data.push(json!({
            "id": "barbatos",
            "object": "model",
            "created": now,
            "owned_by": "barbatos-twin-reactor",
            "max_model_len": dual_ctx,
            "motors": [st.engine.model_name, peer.model_name],
        }));
        data.push(json!({
            "id": "barbatos-barycenter",
            "object": "model",
            "created": now,
            "owned_by": "barbatos-evoi-barycenter",
            "max_model_len": dual_ctx,
            "motors": [st.engine.model_name, peer.model_name],
        }));
        data.push(json!({
            "id": "dual-motor",
            "object": "model",
            "created": now,
            "owned_by": "barbatos-twin-reactor",
            "max_model_len": dual_ctx,
            "motors": [st.engine.model_name, peer.model_name],
        }));
        data.push(json!({
            "id": "dual-barycenter",
            "object": "model",
            "created": now,
            "owned_by": "barbatos-evoi-barycenter",
            "max_model_len": dual_ctx,
            "motors": [st.engine.model_name, peer.model_name],
        }));
    }
    Json(json!({
        "object": "list",
        "data": data,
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

#[derive(Debug, Deserialize)]
struct OverlayPinReq {
    holder: String,
}

async fn pin_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    match st.engine.pin_rsi_overlay(OverlayId(id), &body.holder) {
        Ok(()) => Ok(Json(json!({ "ok": true, "pinned": id, "holder": body.holder }))),
        Err(e) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )),
    }
}

async fn unpin_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let removed = st.engine.unpin_rsi_overlay(OverlayId(id), &body.holder);
    Ok(Json(json!({ "ok": true, "unpinned": id, "holder": body.holder, "removed": removed })))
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
    messages: Vec<FlexibleChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning_budget_tokens: Option<usize>,
    #[serde(default, alias = "passes")]
    loop_passes: Option<usize>,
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

    let is_stream = req.stream.unwrap_or(false);
    let basalt_session = extract_basalt_session(&headers);
    if let Some(ref sid) = basalt_session {
        tracing::debug!(session = %sid, stream = is_stream, "handling Modesty chat turn");
    }

    let overlay_tag = headers
        .get("x-barbatos-overlay")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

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
            let temp_c = st.gpu_temp.get_temp_c(st.engine.gpu_info.device_id).await;
            if temp_c >= max_temp {
                let mut resp = (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "error": "background turn deferred due to GPU thermal guard",
                        "temp_c": temp_c,
                        "max_temp_c": max_temp,
                    })),
                )
                    .into_response();
                resp.headers_mut()
                    .insert(HeaderName::from_static("retry-after"), HeaderValue::from_static("30"));
                return resp;
            }
        }
    }

    let messages = normalize_messages(req.messages);

    let turn_req = ChatTurnRequest {
        messages,
        tools: req.tools.unwrap_or_default(),
        max_tokens: req.max_tokens.unwrap_or(512).min(65536),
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

    let model_id = req.model.unwrap_or_else(|| st.engine.model_name.clone());
    let req_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let model_lc = model_id.to_ascii_lowercase();
    if model_lc.contains("barycenter") && st.engine.qwen4_peer().is_some() {
        let eng = Arc::clone(&st.engine);
        let msgs = turn_req.messages.clone();
        let max_tok = turn_req.max_tokens;
        let effort = turn_req.reasoning_effort.clone();
        tokio::spawn(async move {
            let tx_err = tx.clone();
            let res = tokio::task::spawn_blocking(move || {
                eng.run_dual_barycenter_sync(&msgs, max_tok, &effort, &tx)
            })
            .await;
            match res {
                Ok(Ok(_ledger)) => {}
                Ok(Err(e)) => {
                    let _ = tx_err.send(EngineEvent::ContentDelta(format!("\n[barbatos dual-barycenter error: {e}]")));
                    let _ = tx_err.send(EngineEvent::Done {
                        finish_reason: "error".to_string(),
                    });
                }
                Err(e) => {
                    let _ = tx_err.send(EngineEvent::ContentDelta(format!("\n[barbatos join error: {e}]")));
                    let _ = tx_err.send(EngineEvent::Done {
                        finish_reason: "error".to_string(),
                    });
                }
            }
        });
    } else if model_lc.contains("qwen4") {
        if let Some(peer) = st.engine.qwen4_peer() {
            let msgs = turn_req.messages.clone();
            let tools = turn_req.tools.clone();
            let max_tok = turn_req.max_tokens;
            let effort = turn_req.reasoning_effort.clone();
            let passes_override =
                resolve_qwen4_passes_override(&model_lc, req.loop_passes, &headers);
            let q_sampling = Qwen4SamplingParams::for_qwen4(
                turn_req.temperature,
                turn_req.top_k,
                turn_req.top_p,
                turn_req.min_p,
            );
            tokio::spawn(async move {
                let tx_stream = tx.clone();
                let tx_tc = tx.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let mut tc_seq = 0usize;
                    peer.generate_chat_with_tools_sampled_sync(
                        &msgs,
                        &tools,
                        max_tok,
                        &effort,
                        passes_override,
                        q_sampling,
                        |delta, is_reasoning| {
                            if is_reasoning {
                                let _ = tx_stream.send(EngineEvent::ReasoningDelta(delta.to_string()));
                            } else {
                                let _ = tx_stream.send(EngineEvent::ContentDelta(delta.to_string()));
                            }
                        },
                        |name, args| {
                            tc_seq += 1;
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
                    )
                })
                .await;
                match res {
                    Ok(Ok((ntok, tps, passes, prompt_toks, cached_toks, tir_hops, loop_mode, has_tool_calls))) => {
                        let _ = tx.send(EngineEvent::Usage {
                            prompt_tokens: prompt_toks,
                            completion_tokens: ntok,
                            cached_prompt_tokens: cached_toks,
                            decode_tps: tps,
                            tir_hops,
                            kv_rollbacks: 0,
                            kv_folds: 0,
                            loop_passes: passes,
                            overlay_id: 0,
                            loop_mode,
                        });
                        let _ = tx.send(EngineEvent::Done {
                            finish_reason: if has_tool_calls {
                                "tool_calls".to_string()
                            } else {
                                "stop".to_string()
                            },
                        });
                    }
                    Ok(Err(e)) => {
                        let _ = tx.send(EngineEvent::ContentDelta(format!("\n[barbatos qwen4 error: {e}]")));
                        let _ = tx.send(EngineEvent::Done {
                            finish_reason: "error".to_string(),
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(EngineEvent::ContentDelta(format!("\n[barbatos join error: {e}]")));
                        let _ = tx.send(EngineEvent::Done {
                            finish_reason: "error".to_string(),
                        });
                    }
                }
            });
        } else {
            let eng = Arc::clone(&st.engine);
            tokio::spawn(async move {
                if let Err(e) = eng.run_chat_turn(turn_req, tx.clone()).await {
                    let _ = tx.send(EngineEvent::ContentDelta(format!("\n[barbatos error: {e}]")));
                    let _ = tx.send(EngineEvent::Done {
                        finish_reason: "error".to_string(),
                    });
                }
            });
        }
    } else {
        let mut turn_req = turn_req;
        if (model_lc.contains("barbatos") || model_lc.contains("dual-motor")) && st.engine.qwen4_peer().is_some() {
            const DUAL_HINT: &str = "\n[Barbatos Twin-Reactor active: you are Motor A (Inkling 2 Mini) co-resident with Motor B (Looped Qwen4-35B-A3B). For tricky math, verification, or independent second opinions, you may call native zero-HTTP TIR tools `motor_consult(prompt, max_tokens)` or `motor_delegate(task, max_tokens)`. Answer seamlessly as one unified assistant.]";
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
                    },
                );
            }
        }
        let eng = Arc::clone(&st.engine);
        tokio::spawn(async move {
            if let Err(e) = eng.run_chat_turn(turn_req, tx.clone()).await {
                let _ = tx.send(EngineEvent::ContentDelta(format!("\n[barbatos error: {e}]")));
                let _ = tx.send(EngineEvent::Done {
                    finish_reason: "error".to_string(),
                });
            }
        });
    }

    if is_stream {
        let sse_stream = build_sse_stream(rx, req_id, model_id, created);
        let resp = Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_basalt_session_header(resp, basalt_session.as_deref())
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
        let resp = Json(json!({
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
        .into_response();
        attach_basalt_session_header(resp, basalt_session.as_deref())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SseStreamState {
    Streaming,
    EmitDoneSentinel,
    Closed,
}

fn build_sse_stream(
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    req_id: String,
    model_id: String,
    created: u64,
) -> impl Stream<Item = std::result::Result<Event, Infallible>> {
    stream::unfold(
        (rx, SseStreamState::Streaming, 0usize),
        move |(mut rx, state, mut next_tc_idx)| {
            let req_id = req_id.clone();
            let model_id = model_id.clone();
            async move {
                match state {
                    SseStreamState::Closed => None,
                    SseStreamState::EmitDoneSentinel => Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, SseStreamState::Closed, next_tc_idx),
                    )),
                    SseStreamState::Streaming => match rx.recv().await {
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
                            Some((
                                Ok(Event::default().data(payload.to_string())),
                                (rx, SseStreamState::Streaming, next_tc_idx),
                            ))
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
                            Some((
                                Ok(Event::default().data(payload.to_string())),
                                (rx, SseStreamState::Streaming, next_tc_idx),
                            ))
                        }
                        Some(EngineEvent::ToolCall(mut tc)) => {
                            if let Some(obj) = tc.as_object_mut() {
                                obj.entry("index".to_string()).or_insert_with(|| json!(next_tc_idx));
                            }
                            next_tc_idx += 1;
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
                            Some((
                                Ok(Event::default().data(payload.to_string())),
                                (rx, SseStreamState::Streaming, next_tc_idx),
                            ))
                        }
                        Some(EngineEvent::Usage {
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
                                    "barbatos_decode_tps": decode_tps,
                                    "barbatos_tir_hops": tir_hops,
                                    "barbatos_kv_rollbacks": kv_rollbacks,
                                    "barbatos_kv_folds": kv_folds,
                                    "barbatos_loop_passes": loop_passes,
                                    "barbatos_overlay_id": overlay_id,
                                    "barbatos_loop_mode": loop_mode,
                                }
                            });
                            Some((
                                Ok(Event::default().data(payload.to_string())),
                                (rx, SseStreamState::Streaming, next_tc_idx),
                            ))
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
                            Some((
                                Ok(Event::default().data(payload.to_string())),
                                (rx, SseStreamState::EmitDoneSentinel, next_tc_idx),
                            ))
                        }
                        None => Some((
                            Ok(Event::default().data("[DONE]")),
                            (rx, SseStreamState::Closed, next_tc_idx),
                        )),
                    },
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    async fn collect_sse_data_frames(rx: mpsc::UnboundedReceiver<EngineEvent>) -> Vec<String> {
        let sse = Sse::new(build_sse_stream(
            rx,
            "chatcmpl-test123".to_string(),
            "Inkling 2 Mini".to_string(),
            1_700_000_000,
        ));
        let resp = sse.into_response();
        let mut body_stream = resp.into_body().into_data_stream();
        let mut raw = Vec::new();
        while let Some(chunk) = body_stream.next().await {
            raw.extend_from_slice(&chunk.expect("sse chunk"));
        }
        let wire = String::from_utf8(raw).expect("valid utf-8 sse wire");
        wire.lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|rest| rest.trim().to_string())
            .collect()
    }

    #[tokio::test]
    async fn sse_emits_reasoning_content_usage_finish_reason_and_done_in_order() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ReasoningDelta("Thinking step 1.".to_string()))
            .unwrap();
        tx.send(EngineEvent::ContentDelta("Answer is 42.".to_string()))
            .unwrap();
        tx.send(EngineEvent::ToolCall(json!({
            "id": "call_calc",
            "type": "function",
            "function": { "name": "python_calc", "arguments": "{\"code\":\"6*7\"}" }
        })))
        .unwrap();
        tx.send(EngineEvent::Usage {
            prompt_tokens: 120,
            completion_tokens: 34,
            cached_prompt_tokens: 64,
            decode_tps: 145.2,
            tir_hops: 1,
            kv_rollbacks: 0,
            kv_folds: 0,
            loop_passes: 270,
            overlay_id: 2,
            loop_mode: "exact".to_string(),
        })
        .unwrap();
        tx.send(EngineEvent::Done {
            finish_reason: "stop".to_string(),
        })
        .unwrap();
        drop(tx);

        let frames = collect_sse_data_frames(rx).await;
        assert_eq!(
            frames.len(),
            6,
            "expected 5 JSON chunks + final [DONE], got: {frames:?}"
        );

        let f0: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(f0["choices"][0]["delta"]["reasoning_content"], "Thinking step 1.");
        assert!(f0["choices"][0]["finish_reason"].is_null());

        let f1: Value = serde_json::from_str(&frames[1]).unwrap();
        assert_eq!(f1["choices"][0]["delta"]["content"], "Answer is 42.");
        assert!(f1["choices"][0]["finish_reason"].is_null());

        let f2: Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(f2["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(
            f2["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "python_calc"
        );

        let f3: Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(f3["choices"], json!([]));
        assert_eq!(f3["usage"]["prompt_tokens"], 120);
        assert_eq!(f3["usage"]["completion_tokens"], 34);
        assert_eq!(f3["usage"]["total_tokens"], 154);
        assert_eq!(f3["usage"]["prompt_tokens_details"]["cached_tokens"], 64);

        let f4: Value = serde_json::from_str(&frames[4]).unwrap();
        assert_eq!(f4["choices"][0]["delta"], json!({}));
        assert_eq!(f4["choices"][0]["finish_reason"], "stop");

        assert_eq!(frames[5], "[DONE]");
    }

    #[tokio::test]
    async fn sse_emits_done_even_if_channel_closes_early() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ContentDelta("partial".to_string()))
            .unwrap();
        drop(tx);

        let frames = collect_sse_data_frames(rx).await;
        assert_eq!(frames.len(), 2);
        let f0: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(f0["choices"][0]["delta"]["content"], "partial");
        assert_eq!(frames[1], "[DONE]");
    }

    #[test]
    fn parses_modesty_multimodal_chat_completion_request() {
        let req: ChatCompletionReq = serde_json::from_value(json!({
            "model": "Inkling 2 Mini",
            "messages": [
                { "role": "system", "content": "You are Modesty." },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Inspect this screenshot." },
                        { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,/9j/4AAQ" } }
                    ]
                }
            ],
            "stream": true,
            "stream_options": { "include_usage": true },
            "reasoning_effort": "medium",
            "reasoning_budget": true,
            "reasoning_budget_tokens": 2048
        }))
        .expect("Modesty multimodal ChatCompletionReq must deserialize cleanly");

        assert_eq!(req.stream, Some(true));
        assert_eq!(req.reasoning_effort.as_deref(), Some("medium"));
        assert_eq!(req.reasoning_budget_tokens, Some(2048));
        let norm = normalize_messages(req.messages);
        assert_eq!(norm.len(), 2);
        assert_eq!(norm[0].content.as_deref(), Some("You are Modesty."));
        let user_text = norm[1].content.as_deref().unwrap();
        assert!(user_text.contains("Inspect this screenshot."));
        assert!(user_text.contains("[image: image/jpeg]"));

        // Verify OpenAI Python SDK 2.54 payloads with explicit `null` tools/stream and max_completion_tokens
        let sdk_req: ChatCompletionReq = serde_json::from_value(json!({
            "model": "inkling2-mini",
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": null,
            "stream": null,
            "max_completion_tokens": 1024
        }))
        .expect("OpenAI SDK null fields must not trigger 422");
        assert!(sdk_req.tools.is_none());
        assert!(sdk_req.stream.is_none());
        assert_eq!(sdk_req.max_tokens, Some(1024));
    }

    #[test]
    fn basalt_session_header_extract_and_passthrough() {
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            HeaderName::from_static("x-basalt-session"),
            HeaderValue::from_static("sess-modesty-42"),
        );
        let sid = extract_basalt_session(&hdrs);
        assert_eq!(sid.as_deref(), Some("sess-modesty-42"));

        let resp = attach_basalt_session_header(StatusCode::OK.into_response(), sid.as_deref());
        assert_eq!(
            resp.headers()
                .get("x-basalt-session")
                .and_then(|v| v.to_str().ok()),
            Some("sess-modesty-42")
        );
    }

    #[test]
    fn parses_nvidia_smi_temperature_with_safe_fallback() {
        assert_eq!(parse_nvidia_smi_temp("57\n"), 57.0);
        assert_eq!(parse_nvidia_smi_temp("  63.5 \n70\n"), 63.5);
        assert_eq!(parse_nvidia_smi_temp(""), 0.0);
        assert_eq!(parse_nvidia_smi_temp("[N/A]\n"), 0.0);
        assert_eq!(parse_nvidia_smi_temp("-5\n"), 0.0);
    }

    #[test]
    fn parses_barbatos_job_priority_and_readonly_tir_headers() {
        let mut hdrs = HeaderMap::new();
        assert_eq!(parse_turn_priority(&hdrs), TurnPriority::Interactive);
        assert!(!parse_tir_readonly(&hdrs));

        hdrs.insert(
            HeaderName::from_static("x-barbatos-priority"),
            HeaderValue::from_static("background"),
        );
        hdrs.insert(
            HeaderName::from_static("x-barbatos-tir-policy"),
            HeaderValue::from_static("readonly"),
        );
        assert_eq!(parse_turn_priority(&hdrs), TurnPriority::Background);
        assert!(parse_tir_readonly(&hdrs));
    }

    #[test]
    fn resolves_qwen4_fast_passes_override_from_model_body_and_headers() {
        let empty = HeaderMap::new();
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b", None, &empty), None);
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b-fast", None, &empty), Some(1));
        assert_eq!(resolve_qwen4_passes_override("qwen4-fast", None, &empty), Some(1));
        assert_eq!(resolve_qwen4_passes_override("qwen4-t1", None, &empty), Some(1));
        assert_eq!(resolve_qwen4_passes_override("qwen4-base", None, &empty), Some(1));
        assert_eq!(resolve_qwen4_passes_override("qwen4-t2", None, &empty), Some(2));
        assert_eq!(resolve_qwen4_passes_override("qwen4-t3", None, &empty), Some(3));

        // Body takes precedence over headers and model alias, clamped to 1..=3
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            HeaderName::from_static("x-barbatos-loop-passes"),
            HeaderValue::from_static("2"),
        );
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b-fast", None, &hdrs), Some(2));
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b-fast", Some(3), &hdrs), Some(3));
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b", Some(0), &empty), Some(1));
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b", Some(9), &empty), Some(3));

        let mut mode_hdrs = HeaderMap::new();
        mode_hdrs.insert(
            HeaderName::from_static("x-barbatos-loop-mode"),
            HeaderValue::from_static("pass1"),
        );
        assert_eq!(resolve_qwen4_passes_override("qwen4-35b-a3b", None, &mode_hdrs), Some(1));

        // Verify JSON body deserialization for both `loop_passes` and `passes` alias
        let req1: ChatCompletionReq = serde_json::from_value(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{ "role": "user", "content": "hi" }],
            "loop_passes": 1
        }))
        .unwrap();
        assert_eq!(req1.loop_passes, Some(1));

        let req2: ChatCompletionReq = serde_json::from_value(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{ "role": "user", "content": "hi" }],
            "passes": 1
        }))
        .unwrap();
        assert_eq!(req2.loop_passes, Some(1));
    }
}
