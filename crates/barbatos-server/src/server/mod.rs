//! Drop-in Modesty `:8010` / staging `:8012` Axum HTTP/SSE inference server + live KV/RSI control plane.

mod auth;
mod chat;
mod gpu_temp;
mod overlays;
mod probe;
mod sse;
mod status;
#[cfg(test)]
mod tests;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::header::{HeaderName, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use crate::embeddings::{build_response, EmbeddingsLane, EmbeddingsRequest};
use barbatos_core::{BarbatosEngine, Qwen4PeerRuntime};
use barbatos_cuda_sys::GpuInfo;
use barbatos_tir::TirSecurityGate;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower_http::cors::{AllowOrigin, CorsLayer};

pub use gpu_temp::GpuTempCache;

pub(crate) use auth::require_control_auth;
use chat::chat_completions;
pub(crate) use chat::MAX_CHAT_BODY_BYTES;
use overlays::{
    list_overlays, load_overlay, pin_overlay, promote_overlay, rollback_overlay, unload_overlay,
    unpin_overlay,
};
use probe::hidden_probe;
use status::{exposed_model_count, health, kv_dump, kv_slots, kv_telemetry, models, status};

pub(super) const HEADER_BASALT_SESSION: &str = "x-basalt-session";

pub(crate) fn configured_cors_layer() -> Option<CorsLayer> {
    let raw = std::env::var("BARBATOS_CORS_ORIGINS").ok()?;
    let mut saw_wildcard = false;
    let origins: Vec<HeaderValue> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|s| {
            if s == "*" {
                saw_wildcard = true;
                return None;
            }
            match HeaderValue::from_str(s) {
                Ok(v) => Some(v),
                Err(_) => {
                    tracing::warn!(origin = %s, "ignoring invalid origin in BARBATOS_CORS_ORIGINS");
                    None
                }
            }
        })
        .collect();
    if saw_wildcard {
        tracing::warn!("wildcard '*' in BARBATOS_CORS_ORIGINS is disallowed and ignored");
    }
    if origins.is_empty() {
        return None;
    }
    Some(
        CorsLayer::new()
            .allow_origin(AllowOrigin::list(origins))
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            .allow_headers([
                CONTENT_TYPE,
                AUTHORIZATION,
                HeaderName::from_static(HEADER_BASALT_SESSION),
            ]),
    )
}

pub struct StandaloneQwen4State {
    pub qwen4: Arc<Qwen4PeerRuntime>,
    pub gpu_info: GpuInfo,
    pub security_gate: Arc<TirSecurityGate>,
}

impl StandaloneQwen4State {
    pub fn gpu_vram_mib(&self) -> (f64, f64) {
        if let Ok((free, total)) = barbatos_cuda_sys::mem_info(self.gpu_info.device_id) {
            let used = total.saturating_sub(free);
            return (
                used as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
            );
        }
        (
            0.0,
            self.gpu_info.total_vram_bytes as f64 / (1024.0 * 1024.0),
        )
    }
}

#[derive(Clone)]
pub enum ServerBackend {
    Engine(Arc<BarbatosEngine>),
    Qwen4Standalone(Arc<StandaloneQwen4State>),
}

impl ServerBackend {
    pub(super) fn security_gate(&self) -> &TirSecurityGate {
        match self {
            ServerBackend::Engine(e) => &e.security_gate,
            ServerBackend::Qwen4Standalone(q) => &q.security_gate,
        }
    }

    pub(super) fn device_id(&self) -> i32 {
        match self {
            ServerBackend::Engine(e) => e.gpu_info.device_id,
            ServerBackend::Qwen4Standalone(q) => q.gpu_info.device_id,
        }
    }

    pub(super) fn primary_model_name(&self) -> &str {
        match self {
            ServerBackend::Engine(e) => &e.model_name,
            ServerBackend::Qwen4Standalone(_) => "qwen4-35b-a3b",
        }
    }

    pub(super) fn qwen4_peer(&self) -> Option<Arc<Qwen4PeerRuntime>> {
        match self {
            ServerBackend::Engine(e) => e.qwen4_peer(),
            ServerBackend::Qwen4Standalone(q) => Some(Arc::clone(&q.qwen4)),
        }
    }

    pub(super) fn engine(&self) -> Option<&Arc<BarbatosEngine>> {
        match self {
            ServerBackend::Engine(e) => Some(e),
            ServerBackend::Qwen4Standalone(_) => None,
        }
    }

    pub(super) fn exposed_model_count(&self) -> usize {
        match self {
            ServerBackend::Engine(e) => exposed_model_count(e),
            ServerBackend::Qwen4Standalone(q) => 1 + usize::from(q.qwen4.default_loop_passes() > 1),
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub backend: ServerBackend,
    pub gpu_temp: GpuTempCache,
    /// Auxiliary encode-only lane (MOD-1075); independent of the generation backend.
    pub embeddings: Arc<EmbeddingsLane>,
}

fn build_router_with_backend(backend: ServerBackend) -> Router {
    let state = AppState {
        backend,
        gpu_temp: GpuTempCache::new(),
        embeddings: Arc::new(EmbeddingsLane::from_env()),
    };

    let mut inference_routes = Router::new()
        // Modesty & OpenAI drop-in endpoints (optional explicit CORS allowlist via BARBATOS_CORS_ORIGINS)
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(DefaultBodyLimit::max(MAX_CHAT_BODY_BYTES)),
        )
        .route(
            "/v1/embeddings",
            post(embeddings).layer(DefaultBodyLimit::max(MAX_CHAT_BODY_BYTES)),
        );
    if let Some(cors) = configured_cors_layer() {
        inference_routes = inference_routes.layer(cors);
    }

    // Native Barbatos status, KV & Live RSI control plane — NEVER receives permissive CORS
    let control_routes = Router::new()
        .route("/v1/status", get(status))
        .route("/v1/kv/telemetry", get(kv_telemetry))
        .route("/v1/kv/slots", get(kv_slots))
        .route("/v1/kv/dump", get(kv_dump))
        .route(
            "/v1/hidden",
            post(hidden_probe).layer(DefaultBodyLimit::max(MAX_CHAT_BODY_BYTES)),
        )
        .route("/v1/rsi/overlays", get(list_overlays))
        .route("/v1/rsi/overlays/load", post(load_overlay))
        .route("/v1/rsi/overlays/rollback", post(rollback_overlay))
        .route("/v1/rsi/overlays/:id/promote", post(promote_overlay))
        .route(
            "/v1/rsi/overlays/:id/pin",
            post(pin_overlay).delete(unpin_overlay),
        )
        .route("/v1/rsi/overlays/:id", delete(unload_overlay));

    inference_routes.merge(control_routes).with_state(state)
}

pub fn build_router(engine: Arc<BarbatosEngine>) -> Router {
    build_router_with_backend(ServerBackend::Engine(engine))
}

pub fn build_router_qwen4_standalone(state: Arc<StandaloneQwen4State>) -> Router {
    build_router_with_backend(ServerBackend::Qwen4Standalone(state))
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

pub async fn serve_qwen4_standalone(state: Arc<StandaloneQwen4State>, bind: &str) -> Result<()> {
    let addr: SocketAddr = bind.parse()?;
    let app = build_router_qwen4_standalone(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("barbatos serving Standalone Qwen4-35B-A3B OpenAI/SSE + TIR on http://{addr}");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;
    Ok(())
}

pub(crate) async fn shutdown_signal() {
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

/// OpenAI-compatible `POST /v1/embeddings` (MOD-1075).
/// Encode-only auxiliary lane: no generation, no KV-slot use.
async fn embeddings(
    State(st): State<AppState>,
    Json(req): Json<EmbeddingsRequest>,
) -> Result<Json<crate::embeddings::EmbeddingsResponse>, (StatusCode, Json<Value>)> {
    let lane = &st.embeddings;
    if !lane.config.enabled {
        return Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "embeddings_disabled",
            "embeddings lane is disabled (BARBATOS_EMBEDDINGS_ENABLED=false)",
        ));
    }
    if let Some(fmt) = req.encoding_format.as_deref() {
        if fmt != "float" {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_encoding_format",
                format!("encoding_format must be \"float\", got {fmt:?}"),
            ));
        }
    }
    let inputs = match req.inputs() {
        Ok(i) => i,
        Err(m) => {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_input",
                m,
            ))
        }
    };
    if inputs.len() > lane.config.max_inputs {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "too_many_inputs",
            format!(
                "{} inputs exceeds max {} per request",
                inputs.len(),
                lane.config.max_inputs
            ),
        ));
    }
    // Blocking-task encode: CPU-bound hashing must not stall SSE streams.
    let lane_clone = Arc::clone(lane);
    let resp = tokio::task::spawn_blocking(move || build_response(&lane_clone, &inputs, req.dimensions))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"message": e.to_string(), "type": "server_error", "code": "embeddings_panic"}})),
            )
        })?;
    match resp {
        Ok(r) => Ok(Json(r)),
        Err(m) => Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_dimensions",
            m,
        )),
    }
}

pub(crate) fn openai_error(
    status: StatusCode,
    err_type: &'static str,
    code: &str,
    message: impl Into<String>,
) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "code": code,
            }
        })),
    )
}

/// Current Unix timestamp in seconds (shared by all model servers).
pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Build one OpenAI-compatible `chat.completion.chunk` JSON frame.
pub(crate) fn sse_chunk_json(
    req_id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> String {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }]
    })
    .to_string()
}

/// Build an OpenAI-compatible usage-only SSE chunk (`choices: []`).
pub(crate) fn sse_usage_chunk_json(
    req_id: &str,
    created: u64,
    model: &str,
    usage: Value,
) -> String {
    json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    })
    .to_string()
}

/// Wrap a channel of pre-framed SSE data payloads in an axum `Sse` response.
pub(crate) fn sse_stream_response(rx: mpsc::UnboundedReceiver<String>) -> Response {
    let stream = stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|payload| (Ok::<Event, Infallible>(Event::default().data(payload)), rx))
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

/// Minimal shared health payload for architecture-specific servers.
pub(crate) fn health_ok_json(ok: bool, arch: &str, model: &str, extra: Value) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("ok".to_string(), json!(ok));
    obj.insert("arch".to_string(), json!(arch));
    obj.insert("model".to_string(), json!(model));
    if let Value::Object(extra) = extra {
        obj.extend(extra);
    }
    Value::Object(obj)
}

pub(super) fn extract_basalt_session(headers: &HeaderMap) -> Option<String> {
    headers
        .get(HEADER_BASALT_SESSION)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub(super) fn attach_basalt_session_header(mut resp: Response, session: Option<&str>) -> Response {
    if let Some(sid) = session {
        if let Ok(val) = HeaderValue::from_str(sid) {
            resp.headers_mut()
                .insert(HeaderName::from_static(HEADER_BASALT_SESSION), val);
        }
    }
    resp
}

pub(super) fn require_engine(
    st: &AppState,
) -> std::result::Result<Arc<BarbatosEngine>, (StatusCode, Json<Value>)> {
    st.backend.engine().cloned().ok_or_else(|| {
        openai_error(
            StatusCode::NOT_IMPLEMENTED,
            "invalid_request_error",
            "standalone_qwen4_unsupported",
            "endpoint is unavailable in standalone Qwen4 mode",
        )
    })
}
