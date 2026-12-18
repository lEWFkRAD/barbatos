//! Drop-in Modesty `:8010` / staging `:8012` Axum HTTP/SSE inference server + live KV/RSI control plane.

use std::convert::Infallible;
use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Path, State};
use axum::http::header::{HeaderName, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use barbatos_core::qwen4::ResponseFormatSpec;
use barbatos_core::{
    BarbatosEngine, ChatTurnRequest, EngineEvent, LoopScheduleMode, Qwen4PeerRuntime,
    Qwen4SamplingParams, Qwen4TirOptions, TurnPriority,
};
use barbatos_cuda_sys::GpuInfo;
use barbatos_rsi::OverlayId;
use barbatos_tir::{AuthDecision, TirMode, TirSecurityGate};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};
use tower_http::cors::{AllowOrigin, CorsLayer};
use uuid::Uuid;

use crate::multimodal::{downgrade_vision_messages, normalize_messages, FlexibleChatMessage};

const GPU_TEMP_CACHE_TTL: Duration = Duration::from_secs(5);
const GPU_TEMP_QUERY_TIMEOUT: Duration = Duration::from_secs(1);
const HEADER_BASALT_SESSION: &str = "x-basalt-session";
const DEFAULT_BG_MAX_TEMP_C: f64 = 82.0;
const MAX_COMPLETION_TOKENS_LIMIT: usize = 131_072;
const DEFAULT_MAX_COMPLETION_TOKENS: usize = 16_384;
/// Maximum JSON request body accepted by `/v1/chat/completions` (32 MiB, for full-size Modesty multimodal photos).
const MAX_CHAT_BODY_BYTES: usize = 32 * 1024 * 1024;

fn resolve_max_tokens(requested: Option<usize>) -> usize {
    requested
        .unwrap_or(DEFAULT_MAX_COMPLETION_TOKENS)
        .min(MAX_COMPLETION_TOKENS_LIMIT)
}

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
        .or_else(|| headers.get("x-kiln-priority"))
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

#[derive(Clone, Copy)]
struct GpuTempState {
    last_probe: Instant,
    last_known_temp_c: Option<f64>,
}

#[derive(Clone, Default)]
pub struct GpuTempCache {
    inner: Arc<Mutex<Option<GpuTempState>>>,
}

impl GpuTempCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return cached GPU temperature in Celsius (5s TTL), coalescing concurrent `nvidia-smi`
    /// probes under an async mutex. On probe error/timeout, retains the last known reading
    /// (or returns `None` if no reading was ever obtained) instead of silently reporting `0.0`°C.
    pub async fn get_temp_c(&self, device_id: i32) -> Option<f64> {
        let mut guard = self.inner.lock().await;
        if let Some(st) = *guard {
            if st.last_probe.elapsed() < GPU_TEMP_CACHE_TTL {
                return st.last_known_temp_c;
            }
        }

        let measured = query_gpu_temp_c(device_id).await;
        let resolved = match measured {
            Some(temp) => Some(temp),
            None => {
                let prev = guard.and_then(|s| s.last_known_temp_c);
                if let Some(t) = prev {
                    tracing::warn!(
                        device_id,
                        retained_temp_c = t,
                        "GPU temperature probe failed; retaining last known temperature"
                    );
                } else {
                    tracing::warn!(
                        device_id,
                        "GPU temperature probe failed with no prior reading"
                    );
                }
                prev
            }
        };
        *guard = Some(GpuTempState {
            last_probe: Instant::now(),
            last_known_temp_c: resolved,
        });
        resolved
    }
}

async fn query_gpu_temp_c(device_id: i32) -> Option<f64> {
    let idx = device_id.max(0).to_string();
    let mut cmd = tokio::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits",
        "-i",
        &idx,
    ])
    .kill_on_drop(true)
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::null());

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, device_id, "failed to spawn nvidia-smi");
            return None;
        }
    };

    match tokio::time::timeout(GPU_TEMP_QUERY_TIMEOUT, child.wait_with_output()).await {
        Ok(Ok(output)) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_nvidia_smi_temp(&stdout)
        }
        Ok(Ok(output)) => {
            tracing::warn!(status = ?output.status, device_id, "nvidia-smi returned non-zero status");
            None
        }
        Ok(Err(e)) => {
            tracing::warn!(error = %e, device_id, "nvidia-smi wait_with_output error");
            None
        }
        Err(_) => {
            tracing::warn!(device_id, "nvidia-smi probe timed out; child killed");
            None
        }
    }
}

fn parse_nvidia_smi_temp(stdout: &str) -> Option<f64> {
    stdout
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .and_then(|line| line.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn configured_cors_layer() -> Option<CorsLayer> {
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
    fn security_gate(&self) -> &TirSecurityGate {
        match self {
            ServerBackend::Engine(e) => &e.security_gate,
            ServerBackend::Qwen4Standalone(q) => &q.security_gate,
        }
    }

    fn device_id(&self) -> i32 {
        match self {
            ServerBackend::Engine(e) => e.gpu_info.device_id,
            ServerBackend::Qwen4Standalone(q) => q.gpu_info.device_id,
        }
    }

    fn primary_model_name(&self) -> &str {
        match self {
            ServerBackend::Engine(e) => &e.model_name,
            ServerBackend::Qwen4Standalone(_) => "qwen4-35b-a3b",
        }
    }

    fn qwen4_peer(&self) -> Option<Arc<Qwen4PeerRuntime>> {
        match self {
            ServerBackend::Engine(e) => e.qwen4_peer(),
            ServerBackend::Qwen4Standalone(q) => Some(Arc::clone(&q.qwen4)),
        }
    }

    fn engine(&self) -> Option<&Arc<BarbatosEngine>> {
        match self {
            ServerBackend::Engine(e) => Some(e),
            ServerBackend::Qwen4Standalone(_) => None,
        }
    }

    fn exposed_model_count(&self) -> usize {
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
}

fn build_router_with_backend(backend: ServerBackend) -> Router {
    let state = AppState {
        backend,
        gpu_temp: GpuTempCache::new(),
    };

    let mut inference_routes = Router::new()
        // Modesty & OpenAI drop-in endpoints (optional explicit CORS allowlist via BARBATOS_CORS_ORIGINS)
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(DefaultBodyLimit::max(MAX_CHAT_BODY_BYTES)),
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

fn openai_error(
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

fn is_security_relevant_header(norm: &str) -> bool {
    norm == "host"
        || norm == "origin"
        || norm == "sec-fetch-site"
        || norm.starts_with("x-basalt-")
        || barbatos_tir::is_forwarding_header(norm)
}

/// Extract header pairs for security/auth evaluation.
/// Never silently drops non-UTF-8 security-relevant headers: fails closed immediately if any
/// `host`, `origin`, `sec-fetch-site`, `x-basalt-*`, or forwarding header (after `_` -> `-`)
/// has a non-UTF-8 value.
fn extract_auth_header_pairs(
    headers: &HeaderMap,
) -> std::result::Result<Vec<(&str, &str)>, &'static str> {
    let mut pairs = Vec::with_capacity(headers.len());
    for (k, v) in headers.iter() {
        let raw_name = k.as_str();
        let norm = raw_name.trim().to_ascii_lowercase().replace('_', "-");
        match v.to_str() {
            Ok(vs) => pairs.push((raw_name, vs)),
            Err(_) => {
                if is_security_relevant_header(&norm) {
                    return Err("non-utf8 security-relevant header");
                }
            }
        }
    }
    Ok(pairs)
}

fn is_strict_loopback_host(raw: &str) -> bool {
    let v = raw.trim().to_ascii_lowercase();
    if v.is_empty() {
        return false;
    }
    let host = if let Some(rest) = v.strip_prefix('[') {
        match rest.split_once(']') {
            Some((addr, after)) => {
                if !after.is_empty() {
                    match after.strip_prefix(':') {
                        Some(port)
                            if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
                        _ => return false,
                    }
                }
                addr
            }
            None => return false,
        }
    } else if v.matches(':').count() == 1 {
        let Some((h, port)) = v.split_once(':') else {
            return false;
        };
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        v.as_str()
    };

    let host = host.trim_end_matches('.');
    if host == "localhost" {
        return true;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return barbatos_tir::is_strict_loopback(ip);
    }
    if let Ok(v6) = host.parse::<Ipv6Addr>() {
        return barbatos_tir::is_strict_loopback(IpAddr::V6(v6));
    }
    false
}

fn allow_unauth_loopback_control() -> bool {
    matches!(
        std::env::var("BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("TRUE") | Some("yes")
    )
}

fn check_unauth_loopback_request(
    peer: Option<SocketAddr>,
    pairs: &[(&str, &str)],
) -> std::result::Result<(), &'static str> {
    let is_lb = peer
        .map(|p| barbatos_tir::is_strict_loopback(p.ip()))
        .unwrap_or(false);
    if !is_lb {
        return Err("non-loopback peer");
    }

    let mut host_headers: Vec<&str> = Vec::new();
    for &(k, v) in pairs {
        let norm = k.trim().to_ascii_lowercase().replace('_', "-");
        if barbatos_tir::is_forwarding_header(&norm) {
            return Err("forwarding header present");
        }
        if norm == "origin" {
            return Err("browser origin header present");
        }
        if norm == "sec-fetch-site" && !v.trim().eq_ignore_ascii_case("none") {
            return Err("cross-site sec-fetch-site header");
        }
        if norm == "host" {
            host_headers.push(v.trim());
        }
    }

    if !host_headers.is_empty()
        && (host_headers.len() != 1 || !is_strict_loopback_host(host_headers[0]))
    {
        return Err("invalid or non-loopback host header");
    }

    Ok(())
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
    security_gate: &TirSecurityGate,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> std::result::Result<(), (StatusCode, Json<Value>)> {
    let pairs = match extract_auth_header_pairs(headers) {
        Ok(p) => p,
        Err(reason) => {
            tracing::warn!(peer = ?peer, reason, "control auth denied: invalid header");
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "invalid_header",
                "control auth denied: invalid security header",
            ));
        }
    };

    if !security_gate.is_configured() {
        if !allow_unauth_loopback_control() {
            tracing::warn!(
                peer = ?peer,
                "control auth denied: kernel token not configured (set --tir-kernel-token-file or BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL=1)"
            );
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "control_auth_unconfigured",
                "control endpoints require a configured kernel token",
            ));
        }
        if let Err(reason) = check_unauth_loopback_request(peer, &pairs) {
            tracing::warn!(peer = ?peer, reason, "unauthenticated loopback control request denied");
            return Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                "control_auth_denied",
                format!("control auth denied: {reason}"),
            ));
        }
        tracing::warn!(
            peer = ?peer,
            "allowing unauthenticated loopback control request via BARBATOS_ALLOW_UNAUTH_LOOPBACK_CONTROL=1"
        );
        return Ok(());
    }

    match security_gate.authorize(peer.map(|p| p.ip()), pairs) {
        AuthDecision::Authorized { .. } => Ok(()),
        AuthDecision::Denied { reason } => {
            tracing::warn!(peer = ?peer, reason = reason.as_str(), "control auth denied");
            Err(openai_error(
                StatusCode::FORBIDDEN,
                "authentication_error",
                reason.as_str(),
                format!("control auth denied: {}", reason.as_str()),
            ))
        }
    }
}

fn require_engine(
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

fn qwen4_runtime_status_json(p: &Qwen4PeerRuntime) -> Value {
    let (caps, reps) = p.graph_stats();
    let df2 = p.dflash2_stats();
    let df2_by_batch = p.dflash2_batch_stats().unwrap_or_default().to_json_value();
    let (df_steps, df_acc, df_caps, df_reps) = df2.unwrap_or((0, 0, 0, 0));
    let df_al = if df_steps > 0 {
        ((df_acc as f64 / df_steps as f64) * 100.0).round() / 100.0
    } else {
        0.0
    };
    let (cb_steps, cb_toks) = p.continuous_batch_stats();
    let (pb_steps, pb_prefill_toks) = p.piggyback_stats();
    let (pool_entries, pool_hits, pool_saved_tokens) = p.prefix_pool_stats();
    let (
        tok_read,
        tok_prefill_eval,
        tok_cached,
        tok_gen,
        completed_turns,
        last_decode_tps,
        last_prefill_tps,
        uptime_secs,
    ) = p.live_token_telemetry();
    let slots_summary = p.aggregate_slots_summary();
    let mut out = json!({
        "enabled": true,
        "peer_model": p.model_name,
        "peer_sha256": p.pack_sha256,
        "qwen4_slots": p.num_slots(),
        "qwen4_chat_lanes": p.num_chat_lanes(),
        "qwen4_active_turns": p.active_turns_count(),
        "qwen4_interactive_turns": p.interactive_turns_count(),
        "qwen4_prefilling_turns": p.prefilling_turns_count(),
        "qwen4_decoding_turns": p.decoding_turns_count(),
        "tokens_read_total": tok_read,
        "tokens_prefill_eval_total": tok_prefill_eval,
        "tokens_cached_total": tok_cached,
        "tokens_generated_total": tok_gen,
        "completed_turns_total": completed_turns,
        "last_decode_tps": last_decode_tps,
        "last_prefill_tps": last_prefill_tps,
        "uptime_secs": uptime_secs,
        "slots_summary": slots_summary,
        "neural_pulse": p.neural_pulse_snapshot(),
        "qwen4_df2_max_batch": p.df2_max_batch(),
        "qwen4_max_ctx": p.max_ctx(),
        "qwen4_default_passes": p.default_loop_passes(),
        "qwen4_max_passes": p.max_loop_passes(),
        "qwen4_graph_captures": caps,
        "qwen4_graph_replays": reps,
        "qwen4_continuous_batch_steps": cb_steps,
        "qwen4_continuous_batch_tokens": cb_toks,
        "qwen4_piggyback_steps": pb_steps,
        "qwen4_piggyback_prefill_tokens": pb_prefill_toks,
        "spec_method": p.spec_method().as_str(),
        "qwen4_dflash2_loaded": df2.is_some(),
        "qwen4_dflash2_steps": df_steps,
        "qwen4_dflash2_accepted_tokens": df_acc,
        "qwen4_dflash2_mean_accept_len": df_al,
        "qwen4_dflash2_graph_captures": df_caps,
        "qwen4_dflash2_graph_replays": df_reps,
        "qwen4_dflash2_by_batch": df2_by_batch,
        "platos_key_loaded": p.platos_key_loaded(),
        "qwen4_spec_flags": p.spec_flags_snapshot(),
    });
    if let Some(obj) = out.as_object_mut() {
        obj.insert("qwen4_prefix_pool_entries".to_string(), json!(pool_entries));
        obj.insert("qwen4_prefix_pool_hits".to_string(), json!(pool_hits));
        obj.insert(
            "qwen4_prefix_pool_saved_tokens".to_string(),
            json!(pool_saved_tokens),
        );
    }
    out
}

fn exposed_model_count(engine: &BarbatosEngine) -> usize {
    if let Some(peer) = engine.qwen4_peer() {
        // primary + qwen4 + optional qwen4-fast + 4 dual/barycenter aliases
        1 + 1 + usize::from(peer.default_loop_passes() > 1) + 4
    } else {
        1
    }
}

async fn health(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "engine": "barbatos",
        "model": st.backend.primary_model_name(),
        "standalone_qwen4": matches!(st.backend, ServerBackend::Qwen4Standalone(_)),
        "build_git_sha": env!("BARBATOS_BUILD_GIT_SHA"),
        "build_commit_at": env!("BARBATOS_BUILD_COMMIT_AT"),
    }))
}

async fn status(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> Json<Value> {
    if require_control_auth(st.backend.security_gate(), Some(peer), &headers).is_err() {
        return Json(json!({
            "status": "ok",
            "ok": true,
            "loaded": true,
            "engine": "barbatos",
            "model": st.backend.primary_model_name(),
            "models": st.backend.exposed_model_count(),
        }));
    }

    match &st.backend {
        ServerBackend::Qwen4Standalone(q) => {
            let q_clone = Arc::clone(q);
            let snap = tokio::task::spawn_blocking(move || q_clone.gpu_vram_mib()).await;
            let temp_c = st.gpu_temp.get_temp_c(q.gpu_info.device_id).await;
            let Ok((used_mib, total_mib)) = snap else {
                return Json(json!({
                    "status": "degraded",
                    "ok": false,
                    "loaded": true,
                    "engine": "barbatos",
                    "model": st.backend.primary_model_name(),
                    "models": st.backend.exposed_model_count(),
                }));
            };
            let mut q_json = qwen4_runtime_status_json(&q.qwen4);
            // Only on the existing authorized standalone status branch, never on dashboards.
            if let Some(rows) = q.qwen4.idle_graph_probe() {
                q_json["qwen4_graph_probe"] = rows;
            }
            let (cb_steps, cb_toks) = q.qwen4.continuous_batch_stats();
            let (df_steps, df_acc, _, _) = q.qwen4.dflash2_stats().unwrap_or((0, 0, 0, 0));
            return Json(json!({
                "status": "ok",
                "ok": true,
                "loaded": true,
                "engine": "barbatos",
                "standalone_qwen4": true,
                "model": "qwen4-35b-a3b",
                "pack_name": q.qwen4.model_name,
                "models": st.backend.exposed_model_count(),
                "cache_max_tokens": q.qwen4.max_ctx(),
                "ctx": q.qwen4.max_ctx(),
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "temp_c": temp_c,
                "machine": {
                    "gpu": {
                        "name": q.gpu_info.name,
                        "sm": format!("{}.{}", q.gpu_info.compute_major, q.gpu_info.compute_minor),
                        "used_mib": used_mib,
                        "total_mib": total_mib,
                        "temp_c": temp_c,
                    }
                },
                "barbatos": {
                    "standalone_qwen4": true,
                    "model_sha256": q.qwen4.pack_sha256,
                    "bg_max_temp_c": bg_max_temp_c(),
                    "spec_method": q.qwen4.spec_method().as_str(),
                    "dflash2_loaded": q.qwen4.dflash2_stats().is_some(),
                    "tir_worker_configured": q.qwen4.tir_worker_configured(),
                    "dual_motor": q_json,
                    "perf": {
                        "dflash2_blocks": df_steps,
                        "dflash2_accepted_tokens": df_acc,
                        "continuous_batch_steps": cb_steps,
                        "continuous_batch_tokens": cb_toks,
                    }
                }
            }));
        }
        ServerBackend::Engine(engine) => {
            let eng = Arc::clone(engine);
            let snap = tokio::task::spawn_blocking(move || {
                let (used_mib, total_mib) = eng.gpu_vram_mib();
                let kv = eng.kv_telemetry();
                let overlays = eng.overlays();
                let perf = eng.engine_perf_stats();
                (used_mib, total_mib, kv, overlays, perf)
            })
            .await;

            let temp_c = st.gpu_temp.get_temp_c(engine.gpu_info.device_id).await;
            let Ok((used_mib, total_mib, kv, overlays, perf)) = snap else {
                return Json(json!({
                    "status": "degraded",
                    "ok": false,
                    "loaded": true,
                    "engine": "barbatos",
                    "model": engine.model_name,
                    "models": exposed_model_count(engine),
                }));
            };

            let dual_motor_json = engine
                .qwen4_peer()
                .map(|p| qwen4_runtime_status_json(&p))
                .unwrap_or_else(|| json!({"enabled": false}));

            Json(json!({
                "status": "ok",
                "ok": true,
                "loaded": true,
                "engine": "barbatos",
                "model": engine.model_name,
                "models": exposed_model_count(engine),
                "cache_max_tokens": engine.max_context_tokens,
                "ctx": engine.max_context_tokens,
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "temp_c": temp_c,
                "machine": {
                    "gpu": {
                        "name": engine.gpu_info.name,
                        "sm": format!("{}.{}", engine.gpu_info.compute_major, engine.gpu_info.compute_minor),
                        "used_mib": used_mib,
                        "total_mib": total_mib,
                        "temp_c": temp_c,
                    }
                },
                "barbatos": {
                    "model_sha256": engine.model_sha256,
                    "loop_config": engine.loop_config_desc,
                    "quantization": engine.quantization_desc,
                    "default_loop_mode": "exact",
                    "kv_compaction": if engine.auto_residual_compact { "res2" } else { "fp8" },
                    "bg_max_temp_c": bg_max_temp_c(),
                    "spec_method": if engine.dflash2_loaded() { "dflash2" } else { "none" },
                    "dflash2_loaded": engine.dflash2_loaded(),
                    "tir_worker_configured": engine.worker_client.is_some(),
                    "dual_motor": dual_motor_json,
                    "kv": kv,
                    "overlays": overlays,
                    "perf": perf,
                }
            }))
        }
    }
}

async fn models(State(st): State<AppState>) -> Json<Value> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut data = Vec::new();
    match &st.backend {
        ServerBackend::Qwen4Standalone(q) => {
            let peer = &q.qwen4;
            let peer_ctx = peer.max_ctx();
            data.push(json!({
                "id": "qwen4-35b-a3b",
                "object": "model",
                "created": now,
                "owned_by": "barbatos-qwen4",
                "max_model_len": peer_ctx,
                "pack_name": peer.model_name,
                "loop_passes": peer.default_loop_passes(),
                "chat_lanes": peer.num_chat_lanes(),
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
                    "chat_lanes": peer.num_chat_lanes(),
                }));
            }
        }
        ServerBackend::Engine(engine) => {
            data.push(json!({
                "id": engine.model_name,
                "object": "model",
                "created": now,
                "owned_by": "barbatos",
                "max_model_len": engine.max_context_tokens,
            }));
            if let Some(peer) = engine.qwen4_peer() {
                let peer_ctx = peer.max_ctx();
                let dual_ctx = engine.max_context_tokens.min(peer_ctx);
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
                    "motors": [engine.model_name, peer.model_name],
                }));
                data.push(json!({
                    "id": "barbatos-barycenter",
                    "object": "model",
                    "created": now,
                    "owned_by": "barbatos-evoi-barycenter",
                    "max_model_len": dual_ctx,
                    "motors": [engine.model_name, peer.model_name],
                }));
                data.push(json!({
                    "id": "dual-motor",
                    "object": "model",
                    "created": now,
                    "owned_by": "barbatos-twin-reactor",
                    "max_model_len": dual_ctx,
                    "motors": [engine.model_name, peer.model_name],
                }));
                data.push(json!({
                    "id": "dual-barycenter",
                    "object": "model",
                    "created": now,
                    "owned_by": "barbatos-evoi-barycenter",
                    "max_model_len": dual_ctx,
                    "motors": [engine.model_name, peer.model_name],
                }));
            }
        }
    }
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

fn validate_overlay_path(raw: &FsPath) -> std::result::Result<PathBuf, &'static str> {
    let raw_str = raw.to_string_lossy();
    if raw_str.trim().is_empty() || raw_str.contains('\0') {
        return Err("overlay path must be non-empty");
    }
    if barbatos_tir::is_denied_sensitive_path(&raw_str) {
        return Err("overlay path is denied by sensitive-path policy");
    }

    let canon = std::fs::canonicalize(raw)
        .map_err(|_| "overlay path does not exist or cannot be resolved")?;
    let canon_str = canon.to_string_lossy();
    if barbatos_tir::is_denied_sensitive_path(&canon_str) {
        return Err("overlay path resolves to a denied sensitive path");
    }

    let meta = std::fs::metadata(&canon).map_err(|_| "overlay path metadata unavailable")?;
    if !meta.is_file() {
        return Err("overlay path must reference a regular file");
    }

    if let Ok(root_env) = std::env::var("BARBATOS_OVERLAY_ROOT") {
        let trimmed = root_env.trim();
        if !trimmed.is_empty() {
            let root_canon = std::fs::canonicalize(trimmed)
                .map_err(|_| "configured BARBATOS_OVERLAY_ROOT cannot be resolved")?;
            if !canon.starts_with(&root_canon) {
                return Err("overlay path is outside BARBATOS_OVERLAY_ROOT");
            }
            return Ok(canon);
        }
    }

    let mut allowed_roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        if let Ok(p) = std::fs::canonicalize(home) {
            allowed_roots.push(p);
        }
    }
    if let Ok(p) = std::fs::canonicalize(std::env::temp_dir()) {
        allowed_roots.push(p);
    }
    if let Ok(p) = std::fs::canonicalize("/tmp") {
        if !allowed_roots.contains(&p) {
            allowed_roots.push(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Ok(p) = std::fs::canonicalize(cwd) {
            if !allowed_roots.contains(&p) {
                allowed_roots.push(p);
            }
        }
    }

    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err("overlay path is outside allowed directories");
    }
    Ok(canon)
}

async fn kv_telemetry(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    match &st.backend {
        ServerBackend::Qwen4Standalone(q) => {
            let q_clone = Arc::clone(q);
            let vram = tokio::task::spawn_blocking(move || q_clone.gpu_vram_mib())
                .await
                .map_err(|e| {
                    tracing::error!(error = %e, "kv_telemetry blocking task failed");
                    openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "internal_error",
                        "failed to query KV telemetry",
                    )
                })?;
            Ok(Json(json!({
                "standalone_qwen4": true,
                "qwen4": qwen4_runtime_status_json(&q.qwen4),
                "gpu_vram_mib": vram,
            })))
        }
        ServerBackend::Engine(engine) => {
            let eng = Arc::clone(engine);
            let (kv, vram) =
                tokio::task::spawn_blocking(move || (eng.kv_telemetry(), eng.gpu_vram_mib()))
                    .await
                    .map_err(|e| {
                        tracing::error!(error = %e, "kv_telemetry blocking task failed");
                        openai_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "server_error",
                            "internal_error",
                            "failed to query KV telemetry",
                        )
                    })?;
            Ok(Json(json!({
                "kv": kv,
                "gpu_vram_mib": vram,
            })))
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct KvDumpQuery {
    #[serde(default)]
    slot: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    include_gdn: Option<bool>,
}

async fn kv_slots(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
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
    let slots = qp.list_kv_slots();
    Ok(Json(json!({ "slots": slots })))
}

async fn kv_dump(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<KvDumpQuery>,
    State(st): State<AppState>,
) -> std::result::Result<Response, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    let Some(qp) = st.backend.qwen4_peer() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "qwen4_not_loaded",
            "Qwen4-35B-A3B runtime is not loaded",
        ));
    };
    let max_tokens = q.max_tokens.unwrap_or(8192).clamp(1, 32768);
    let include_gdn = q.include_gdn.unwrap_or(false);
    let slot_idx = q.slot;
    let bytes = tokio::task::spawn_blocking(move || {
        qp.dump_slot_kv_binary(slot_idx, max_tokens, include_gdn)
    })
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "kv_dump blocking task failed");
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            "failed to dump KV cache",
        )
    })?
    .map_err(|e| {
        openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "kv_dump_failed",
            e.to_string(),
        )
    })?;
    let mut resp = bytes.into_response();
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    Ok(resp)
}

// ---- JEPA-style decision probe: linear head on the last-token hidden state ----

#[derive(Debug, Deserialize)]
struct ProbeWeights {
    dim: usize,
    w: Vec<f32>,
    b: f32,
    mu: Vec<f32>,
    sd: Vec<f32>,
}

fn load_probe_weights() -> Option<&'static ProbeWeights> {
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

fn score_probe(pw: &ProbeWeights, h: &[f32]) -> Option<f32> {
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

/// Score the prompt with the decision probe. Returns `(p_direct, enforced)`.
/// When `enforce` is true and the probe predicts a direct answer while tools are
/// present, tools and thinking are stripped from this request.
async fn run_decision_probe(
    qp: &Arc<Qwen4PeerRuntime>,
    pw: &'static ProbeWeights,
    req: &mut ChatCompletionReq,
    enforce: bool,
) -> Option<(f32, bool)> {
    let mut msgs = normalize_messages(req.messages.clone());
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
    let text = qp.tokenizer.render_chat_prompt(&msgs, &opts);
    let ids = qp.tokenizer.encode(&text, true);
    if ids.is_empty() || ids.len() > qp.max_ctx.saturating_sub(64) {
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
struct HiddenProbeReq {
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
async fn hidden_probe(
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
    let text = if let Some(p) = req.prompt.as_ref().filter(|p| !p.trim().is_empty()) {
        p.clone()
    } else if let Some(msgs) = req.messages.as_ref().filter(|m| !m.is_empty()) {
        let msgs = normalize_messages(msgs.clone());
        let opts = barbatos_loader::ChatTemplateOptions {
            reasoning_effort: req
                .reasoning_effort
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        qp.tokenizer.render_chat_prompt(&msgs, &opts)
    } else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "missing_prompt",
            "provide either `prompt` (raw text) or `messages` (chat turns)",
        ));
    };
    let tokens = qp.tokenizer.encode(&text, true);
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

#[derive(Debug, Default, Deserialize)]
struct OverlayTargetQuery {
    #[serde(default)]
    model: Option<String>,
}

fn targets_qwen4_overlay(st: &AppState, model: Option<&str>) -> bool {
    if matches!(st.backend, ServerBackend::Qwen4Standalone(_)) {
        return true;
    }
    model
        .map(|m| m.trim().to_ascii_lowercase().contains("qwen4"))
        .unwrap_or(false)
}

async fn list_overlays(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    let qwen4_overlays = st
        .backend
        .qwen4_peer()
        .map(|p| p.list_rsi_overlays())
        .unwrap_or_default();
    if let Some(eng) = st.backend.engine() {
        let eng = Arc::clone(eng);
        let overlays = tokio::task::spawn_blocking(move || eng.overlays())
            .await
            .map_err(|e| {
                tracing::error!(error = %e, "list_overlays blocking task failed");
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "failed to list RSI overlays",
                )
            })?;
        Ok(Json(
            json!({ "overlays": overlays, "qwen4_overlays": qwen4_overlays }),
        ))
    } else {
        Ok(Json(
            json!({ "overlays": qwen4_overlays, "qwen4_overlays": qwen4_overlays }),
        ))
    }
}

#[derive(Debug, Deserialize)]
struct LoadOverlayReq {
    path: PathBuf,
    #[serde(default)]
    model: Option<String>,
}

async fn load_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    Json(body): Json<LoadOverlayReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    let raw_path = body.path;
    let explicit_qwen4 = targets_qwen4_overlay(&st, body.model.as_deref());
    let qwen4_peer = st.backend.qwen4_peer();
    let engine = st.backend.engine().map(Arc::clone);
    let res = tokio::task::spawn_blocking(move || {
        let canon = validate_overlay_path(&raw_path)
            .map_err(|msg| (StatusCode::BAD_REQUEST, "invalid_overlay_path", msg))?;
        let use_qwen4 = explicit_qwen4 || barbatos_rsi::is_barbrsi2_file(&canon);
        if use_qwen4 {
            let Some(peer) = qwen4_peer else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "qwen4_not_loaded",
                    "Qwen4-35B-A3B peer runtime is not loaded",
                ));
            };
            let info = peer.load_rsi_overlay(&canon).map_err(|e| {
                tracing::warn!(error = %e, path = %canon.display(), "failed to load Qwen4 BARBRSI2 overlay");
                (
                    StatusCode::BAD_REQUEST,
                    "overlay_load_failed",
                    "failed to load Qwen4 RSI overlay bundle",
                )
            })?;
            return Ok((info, "qwen4-35b-a3b"));
        }
        let Some(eng) = engine else {
            return Err((
                StatusCode::BAD_REQUEST,
                "engine_not_loaded",
                "Motor A engine is not loaded",
            ));
        };
        let info = eng.load_rsi_overlay(&canon).map_err(|e| {
            tracing::warn!(error = %e, path = %canon.display(), "failed to load RSI overlay");
            (
                StatusCode::BAD_REQUEST,
                "overlay_load_failed",
                "failed to load RSI overlay bundle",
            )
        })?;
        Ok((info, "inkling2-mini"))
    })
    .await
    .map_err(|e| {
        tracing::error!(error = %e, "load_overlay blocking task failed");
        openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            "internal error loading RSI overlay",
        )
    })?;

    match res {
        Ok((info, target_model)) => Ok(Json(
            json!({ "ok": true, "model": target_model, "overlay": info }),
        )),
        Err((status, code, msg)) => Err(openai_error(status, "invalid_request_error", code, msg)),
    }
}

async fn promote_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    axum::extract::Query(q): axum::extract::Query<OverlayTargetQuery>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    if targets_qwen4_overlay(&st, q.model.as_deref()) {
        let Some(qp) = st.backend.qwen4_peer() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "qwen4_not_loaded",
                "Qwen4-35B-A3B runtime is not loaded",
            ));
        };
        let res = tokio::task::spawn_blocking(move || qp.promote_rsi_overlay(OverlayId(id)))
            .await
            .map_err(|_| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "internal error promoting Qwen4 RSI overlay",
                )
            })?;
        return match res {
            Ok(()) => Ok(Json(
                json!({ "ok": true, "model": "qwen4-35b-a3b", "promoted": id }),
            )),
            Err(e) => {
                tracing::warn!(error = %e, id, "promote Qwen4 overlay failed");
                Err(openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "overlay_promote_failed",
                    "failed to promote Qwen4 RSI overlay",
                ))
            }
        };
    }
    let eng = require_engine(&st)?;
    let res = tokio::task::spawn_blocking(move || eng.promote_rsi_overlay(OverlayId(id)))
        .await
        .map_err(|e| {
            tracing::error!(error = %e, id, "promote_overlay blocking task failed");
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                "internal error promoting RSI overlay",
            )
        })?;
    match res {
        Ok(()) => Ok(Json(json!({ "ok": true, "promoted": id }))),
        Err(e) => {
            tracing::warn!(error = %e, id, "promote_overlay failed");
            Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "overlay_promote_failed",
                "failed to promote RSI overlay",
            ))
        }
    }
}

async fn rollback_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<OverlayTargetQuery>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    if targets_qwen4_overlay(&st, q.model.as_deref()) {
        if let Some(qp) = st.backend.qwen4_peer() {
            qp.rollback_rsi_to_base();
        }
        return Ok(Json(
            json!({ "ok": true, "model": "qwen4-35b-a3b", "active_overlay": 0 }),
        ));
    }
    let eng = require_engine(&st)?;
    tokio::task::spawn_blocking(move || eng.rollback_rsi_to_base())
        .await
        .map_err(|e| {
            tracing::error!(error = %e, "rollback_overlay blocking task failed");
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                "internal error rolling back RSI overlay",
            )
        })?;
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
    axum::extract::Query(q): axum::extract::Query<OverlayTargetQuery>,
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    if targets_qwen4_overlay(&st, q.model.as_deref()) {
        let Some(qp) = st.backend.qwen4_peer() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "qwen4_not_loaded",
                "Qwen4-35B-A3B runtime is not loaded",
            ));
        };
        let holder = body.holder.clone();
        let res = tokio::task::spawn_blocking(move || qp.pin_rsi_overlay(OverlayId(id), &holder))
            .await
            .map_err(|_| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "internal error pinning Qwen4 RSI overlay",
                )
            })?;
        return match res {
            Ok(()) => Ok(Json(
                json!({ "ok": true, "model": "qwen4-35b-a3b", "pinned": id, "holder": body.holder }),
            )),
            Err(e) => {
                tracing::warn!(error = %e, id, "pin Qwen4 overlay failed");
                Err(openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "overlay_pin_failed",
                    "failed to pin Qwen4 RSI overlay",
                ))
            }
        };
    }
    let eng = require_engine(&st)?;
    let holder = body.holder.clone();
    let res = tokio::task::spawn_blocking(move || eng.pin_rsi_overlay(OverlayId(id), &holder))
        .await
        .map_err(|e| {
            tracing::error!(error = %e, id, "pin_overlay blocking task failed");
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                "internal error pinning RSI overlay",
            )
        })?;
    match res {
        Ok(()) => Ok(Json(
            json!({ "ok": true, "pinned": id, "holder": body.holder }),
        )),
        Err(e) => {
            tracing::warn!(error = %e, id, "pin_overlay failed");
            Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "overlay_pin_failed",
                "failed to pin RSI overlay",
            ))
        }
    }
}

async fn unpin_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    axum::extract::Query(q): axum::extract::Query<OverlayTargetQuery>,
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    if targets_qwen4_overlay(&st, q.model.as_deref()) {
        let Some(qp) = st.backend.qwen4_peer() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "qwen4_not_loaded",
                "Qwen4-35B-A3B runtime is not loaded",
            ));
        };
        let holder = body.holder.clone();
        let removed =
            tokio::task::spawn_blocking(move || qp.unpin_rsi_overlay(OverlayId(id), &holder))
                .await
                .map_err(|_| {
                    openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "internal_error",
                        "internal error unpinning Qwen4 RSI overlay",
                    )
                })?;
        return Ok(Json(
            json!({ "ok": true, "model": "qwen4-35b-a3b", "unpinned": id, "holder": body.holder, "removed": removed }),
        ));
    }
    let eng = require_engine(&st)?;
    let holder = body.holder.clone();
    let removed =
        tokio::task::spawn_blocking(move || eng.unpin_rsi_overlay(OverlayId(id), &holder))
            .await
            .map_err(|e| {
                tracing::error!(error = %e, id, "unpin_overlay blocking task failed");
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "internal error unpinning RSI overlay",
                )
            })?;
    Ok(Json(
        json!({ "ok": true, "unpinned": id, "holder": body.holder, "removed": removed }),
    ))
}

async fn unload_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    axum::extract::Query(q): axum::extract::Query<OverlayTargetQuery>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(st.backend.security_gate(), Some(peer), &headers)?;
    if targets_qwen4_overlay(&st, q.model.as_deref()) {
        let Some(qp) = st.backend.qwen4_peer() else {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "qwen4_not_loaded",
                "Qwen4-35B-A3B runtime is not loaded",
            ));
        };
        let res = tokio::task::spawn_blocking(move || qp.unload_rsi_overlay(OverlayId(id)))
            .await
            .map_err(|_| {
                openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "internal_error",
                    "internal error unloading Qwen4 RSI overlay",
                )
            })?;
        return match res {
            Ok(()) => Ok(Json(
                json!({ "ok": true, "model": "qwen4-35b-a3b", "unloaded": id }),
            )),
            Err(e) => {
                tracing::warn!(error = %e, id, "unload Qwen4 overlay failed");
                Err(openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "overlay_unload_failed",
                    "failed to unload Qwen4 RSI overlay",
                ))
            }
        };
    }
    let eng = require_engine(&st)?;
    let res = tokio::task::spawn_blocking(move || eng.unload_rsi_overlay(OverlayId(id)))
        .await
        .map_err(|e| {
            tracing::error!(error = %e, id, "unload_overlay blocking task failed");
            openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
                "internal error unloading RSI overlay",
            )
        })?;
    match res {
        Ok(()) => Ok(Json(json!({ "ok": true, "unloaded": id }))),
        Err(e) => {
            tracing::warn!(error = %e, id, "unload_overlay failed");
            Err(openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "overlay_unload_failed",
                "failed to unload RSI overlay",
            ))
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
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
fn resolve_qwen4_frequency_penalty(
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
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<FlexibleChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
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
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default, alias = "repeat_penalty")]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning_budget_tokens: Option<usize>,
    #[serde(default)]
    reasoning_budget: Option<Value>,
    #[serde(default, alias = "passes")]
    loop_passes: Option<usize>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    response_format: Option<Value>,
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
                ("invalid_response_format", "response_format.json_schema is required for type=json_schema".to_string())
            })?;
            let name = js
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("response")
                .to_string();
            let schema = js.get("schema").cloned().ok_or_else(|| {
                ("invalid_response_format", "response_format.json_schema.schema is required".to_string())
            })?;
            Ok(Some(ResponseFormatSpec::JsonSchema { name, schema }))
        }
        other => Err((
            "invalid_response_format",
            format!("unsupported response_format.type '{other}' (expected text, json_object, or json_schema)"),
        )),
    }
}

fn validate_chat_request(
    req: &ChatCompletionReq,
) -> std::result::Result<(), (&'static str, String)> {
    if req.messages.is_empty() {
        return Err(("empty_messages", "messages must not be empty".to_string()));
    }
    if let Err(e) = parse_response_format(req.response_format.as_ref()) {
        return Err(e);
    }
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
fn failure_response(reason: &str) -> Option<(StatusCode, Json<Value>)> {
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
async fn first_event(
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

async fn chat_completions(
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
    if let Some(mode) = headers
        .get("x-barbatos-decision-gate")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|m| m == "shadow" || m == "enforce")
    {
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
    let mut budget = barbatos_core::qwen4::vision_preprocess::ImageDecodeBudget::default();
    for image in messages.iter().flat_map(|m| &m.images) {
        if let Err(e) = budget.decode(&image.data) {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_image",
                &e.to_string(),
            )
            .into_response();
        }
    }
    if !vision_capable {
        downgrade_vision_messages(&mut messages);
    }

    let turn_req = ChatTurnRequest {
        messages,
        tools: req.tools.unwrap_or_default(),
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
                            overlay_id: 0,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SseStreamState {
    Streaming,
    EmitUsageThenDone,
    EmitDoneSentinel,
    Closed,
}

struct SseFoldState {
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    first: Option<EngineEvent>,
    state: SseStreamState,
    next_tc_idx: usize,
    emitted_role: bool,
    include_usage: bool,
    pending_usage: Option<Value>,
}

fn build_sse_stream(
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    first: Option<EngineEvent>,
    req_id: String,
    model_id: String,
    created: u64,
    include_usage: bool,
) -> impl Stream<Item = std::result::Result<Event, Infallible>> {
    let init = SseFoldState {
        rx,
        first,
        state: SseStreamState::Streaming,
        next_tc_idx: 0,
        emitted_role: false,
        include_usage,
        pending_usage: None,
    };
    stream::unfold(init, move |mut st| {
        let req_id = req_id.clone();
        let model_id = model_id.clone();
        async move {
            match st.state {
                SseStreamState::Closed => None,
                SseStreamState::EmitDoneSentinel => {
                    st.state = SseStreamState::Closed;
                    Some((Ok(Event::default().data("[DONE]")), st))
                }
                SseStreamState::EmitUsageThenDone => {
                    if let Some(usage) = st.pending_usage.take() {
                        let payload = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": usage,
                        });
                        st.state = SseStreamState::EmitDoneSentinel;
                        Some((Ok(Event::default().data(payload.to_string())), st))
                    } else {
                        st.state = SseStreamState::Closed;
                        Some((Ok(Event::default().data("[DONE]")), st))
                    }
                }
                SseStreamState::Streaming => loop {
                    let ev = match st.first.take() {
                        Some(ev) => ev,
                        None => st.rx.recv().await.unwrap_or_else(|| EngineEvent::Done {
                            finish_reason: "error".into(),
                        }),
                    };
                    match ev {
                        EngineEvent::ReasoningDelta(text) => {
                            let delta = if !st.emitted_role {
                                st.emitted_role = true;
                                json!({ "role": "assistant", "reasoning_content": text })
                            } else {
                                json!({ "reasoning_content": text })
                            };
                            let payload = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": Value::Null
                                }]
                            });
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
                        EngineEvent::ContentDelta(text) => {
                            let delta = if !st.emitted_role {
                                st.emitted_role = true;
                                json!({ "role": "assistant", "content": text })
                            } else {
                                json!({ "content": text })
                            };
                            let payload = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": Value::Null
                                }]
                            });
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
                        EngineEvent::ToolCall(mut tc) => {
                            if let Some(obj) = tc.as_object_mut() {
                                obj.entry("index".to_string())
                                    .or_insert_with(|| json!(st.next_tc_idx));
                            }
                            st.next_tc_idx += 1;
                            let delta = if !st.emitted_role {
                                st.emitted_role = true;
                                json!({ "role": "assistant", "tool_calls": [tc] })
                            } else {
                                json!({ "tool_calls": [tc] })
                            };
                            let payload = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": Value::Null
                                }]
                            });
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
                        EngineEvent::TokenLogprob(lp) => {
                            let payload = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "logprobs": { "content": [lp] },
                                    "finish_reason": Value::Null
                                }]
                            });
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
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
                            if st.include_usage {
                                st.pending_usage = Some(json!({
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
                                }));
                            }
                        }
                        EngineEvent::Done { finish_reason } => {
                            if let Some((_, Json(payload))) = failure_response(&finish_reason) {
                                st.state = SseStreamState::EmitDoneSentinel;
                                return Some((Ok(Event::default().data(payload.to_string())), st));
                            }
                            let delta = if !st.emitted_role {
                                st.emitted_role = true;
                                json!({ "role": "assistant" })
                            } else {
                                json!({})
                            };
                            let payload = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": finish_reason
                                }]
                            });
                            st.state = if st.include_usage && st.pending_usage.is_some() {
                                SseStreamState::EmitUsageThenDone
                            } else {
                                SseStreamState::EmitDoneSentinel
                            };
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
                    }
                },
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    async fn collect_sse_data_frames_opts(
        rx: mpsc::UnboundedReceiver<EngineEvent>,
        include_usage: bool,
    ) -> Vec<String> {
        let sse = Sse::new(build_sse_stream(
            rx,
            None,
            "chatcmpl-test123".to_string(),
            "Inkling 2 Mini".to_string(),
            1_700_000_000,
            include_usage,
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

    async fn collect_sse_data_frames(rx: mpsc::UnboundedReceiver<EngineEvent>) -> Vec<String> {
        collect_sse_data_frames_opts(rx, true).await
    }

    #[tokio::test]
    async fn sse_emits_role_deltas_finish_reason_then_usage_and_done_in_openai_order() {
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
        assert_eq!(f0["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            f0["choices"][0]["delta"]["reasoning_content"],
            "Thinking step 1."
        );
        assert!(f0["choices"][0]["finish_reason"].is_null());

        let f1: Value = serde_json::from_str(&frames[1]).unwrap();
        assert!(f1["choices"][0]["delta"].get("role").is_none());
        assert_eq!(f1["choices"][0]["delta"]["content"], "Answer is 42.");
        assert!(f1["choices"][0]["finish_reason"].is_null());

        let f2: Value = serde_json::from_str(&frames[2]).unwrap();
        assert_eq!(f2["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(
            f2["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "python_calc"
        );

        // OpenAI SSE spec: finish_reason chunk MUST precede Usage chunk
        let f3: Value = serde_json::from_str(&frames[3]).unwrap();
        assert_eq!(f3["choices"][0]["delta"], json!({}));
        assert_eq!(f3["choices"][0]["finish_reason"], "stop");

        let f4: Value = serde_json::from_str(&frames[4]).unwrap();
        assert_eq!(f4["choices"], json!([]));
        assert_eq!(f4["usage"]["prompt_tokens"], 120);
        assert_eq!(f4["usage"]["completion_tokens"], 34);
        assert_eq!(f4["usage"]["total_tokens"], 154);
        assert_eq!(f4["usage"]["prompt_tokens_details"]["cached_tokens"], 64);
        assert_eq!(f4["usage"]["barbatos_tir_hops"], 1);
        assert_eq!(f4["usage"]["barbatos_loop_passes"], 270);
        assert!(f4["usage"].get("kiln_loop_passes").is_none());

        assert_eq!(frames[5], "[DONE]");
    }

    #[tokio::test]
    async fn sse_respects_include_usage_false() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ContentDelta("ok".to_string()))
            .unwrap();
        tx.send(EngineEvent::Usage {
            prompt_tokens: 10,
            completion_tokens: 1,
            cached_prompt_tokens: 0,
            decode_tps: 100.0,
            tir_hops: 0,
            kv_rollbacks: 0,
            kv_folds: 0,
            loop_passes: 1,
            overlay_id: 0,
            loop_mode: "exact".to_string(),
        })
        .unwrap();
        tx.send(EngineEvent::Done {
            finish_reason: "stop".to_string(),
        })
        .unwrap();
        drop(tx);

        let frames = collect_sse_data_frames_opts(rx, false).await;
        assert_eq!(frames.len(), 3);
        let f0: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(f0["choices"][0]["delta"]["role"], "assistant");
        let f1: Value = serde_json::from_str(&frames[1]).unwrap();
        assert_eq!(f1["choices"][0]["finish_reason"], "stop");
        assert_eq!(frames[2], "[DONE]");
    }

    #[tokio::test]
    async fn sse_emits_done_even_if_channel_closes_early() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ContentDelta("partial".to_string()))
            .unwrap();
        drop(tx);

        let frames = collect_sse_data_frames(rx).await;
        assert_eq!(frames.len(), 3);
        let f0: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(f0["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(f0["choices"][0]["delta"]["content"], "partial");
        assert!(frames[1].contains("generation_error"));
        assert_eq!(frames[2], "[DONE]");
    }
    #[tokio::test]
    async fn overflow_before_and_after_headers() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        for _ in 0..2 {
            tx.send(EngineEvent::Done {
                finish_reason: "context_length_exceeded".into(),
            })
            .unwrap();
        }
        let Err((status, Json(body))) = first_event(&mut rx).await else {
            panic!()
        };
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        let frames = collect_sse_data_frames(rx).await;
        assert_eq!(frames, vec![body.to_string(), "[DONE]".to_string()]);
    }
    #[test]
    fn nonstream_failure_is_not_a_completion() {
        let (status, Json(body)) = failure_response("error").unwrap();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(body.get("choices").is_none());
        assert_eq!(body["error"]["type"], "server_error");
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
        let mut norm = normalize_messages(req.messages);
        assert_eq!(norm.len(), 2);
        assert_eq!(norm[0].content.as_deref(), Some("You are Modesty."));
        // Phase 6: the inline JPEG (real JPEG magic bytes) is carried
        // as image bytes with a vision sentinel in the content, not
        // flattened to placeholder text.
        assert_eq!(norm[1].images.len(), 1);
        let user_text = norm[1].content.as_deref().unwrap();
        assert!(user_text.contains("Inspect this screenshot."));
        assert!(user_text.contains(&barbatos_loader::vision_image_sentinel(0)));
        assert!(!user_text.contains("[image: image/jpeg]"));
        // The downgrade every non-vision backend receives restores the
        // exact legacy placeholder form.
        downgrade_vision_messages(&mut norm);
        assert!(norm[1].images.is_empty());
        let user_text = norm[1].content.as_deref().unwrap();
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
        assert_eq!(parse_nvidia_smi_temp("57\n"), Some(57.0));
        assert_eq!(parse_nvidia_smi_temp("  63.5 \n70\n"), Some(63.5));
        assert_eq!(parse_nvidia_smi_temp(""), None);
        assert_eq!(parse_nvidia_smi_temp("[N/A]\n"), None);
        assert_eq!(parse_nvidia_smi_temp("-5\n"), None);
    }

    #[test]
    fn non_utf8_security_header_fails_closed() {
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            HeaderName::from_static("x-forwarded-for"),
            HeaderValue::from_bytes(&[0xff, 0xfe]).unwrap(),
        );
        assert!(extract_auth_header_pairs(&hdrs).is_err());

        let mut hdrs2 = HeaderMap::new();
        hdrs2.insert(
            HeaderName::from_static("x_forwarded_for"),
            HeaderValue::from_bytes(&[0xff]).unwrap(),
        );
        assert!(extract_auth_header_pairs(&hdrs2).is_err());

        let mut hdrs3 = HeaderMap::new();
        hdrs3.insert(
            HeaderName::from_static("origin"),
            HeaderValue::from_bytes(&[0x80]).unwrap(),
        );
        assert!(extract_auth_header_pairs(&hdrs3).is_err());

        let mut hdrs4 = HeaderMap::new();
        hdrs4.insert(
            HeaderName::from_static("x-custom-binary"),
            HeaderValue::from_bytes(&[0x80]).unwrap(),
        );
        assert!(extract_auth_header_pairs(&hdrs4).is_ok());
    }

    #[test]
    fn validates_chat_completion_sampling_and_messages() {
        let empty_req: ChatCompletionReq = serde_json::from_value(json!({
            "messages": []
        }))
        .unwrap();
        assert!(validate_chat_request(&empty_req).is_err());

        let bad_temp: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "temperature": -0.1
        }))
        .unwrap();
        assert!(validate_chat_request(&bad_temp).is_err());

        let bad_top_p: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "top_p": 0.0
        }))
        .unwrap();
        assert!(validate_chat_request(&bad_top_p).is_err());

        let bad_min_p: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "min_p": 1.5
        }))
        .unwrap();
        assert!(validate_chat_request(&bad_min_p).is_err());

        let bad_top_k: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "top_k": -1
        }))
        .unwrap();
        assert!(validate_chat_request(&bad_top_k).is_err());

        let bad_max: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 0
        }))
        .unwrap();
        assert!(validate_chat_request(&bad_max).is_err());

        let good: ChatCompletionReq = serde_json::from_value(json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "temperature": 0.7,
            "top_p": 0.95,
            "min_p": 0.05,
            "top_k": 40,
            "max_tokens": 2048
        }))
        .unwrap();
        assert!(validate_chat_request(&good).is_ok());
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
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b", None, &empty),
            None
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b-fast", None, &empty),
            Some(1)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-fast", None, &empty),
            Some(1)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-t1", None, &empty),
            Some(1)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-base", None, &empty),
            Some(1)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-t2", None, &empty),
            Some(2)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-t3", None, &empty),
            Some(3)
        );

        // Body takes precedence over headers and model alias, clamped to 1..=3
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            HeaderName::from_static("x-barbatos-loop-passes"),
            HeaderValue::from_static("2"),
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b-fast", None, &hdrs),
            Some(2)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b-fast", Some(3), &hdrs),
            Some(3)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b", Some(0), &empty),
            Some(1)
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b", Some(9), &empty),
            Some(3)
        );

        let mut mode_hdrs = HeaderMap::new();
        mode_hdrs.insert(
            HeaderName::from_static("x-barbatos-loop-mode"),
            HeaderValue::from_static("pass1"),
        );
        assert_eq!(
            resolve_qwen4_passes_override("qwen4-35b-a3b", None, &mode_hdrs),
            Some(1)
        );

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

    #[test]
    fn resolves_default_and_explicit_max_tokens_and_body_limit() {
        assert_eq!(resolve_max_tokens(None), 16_384);
        assert_eq!(resolve_max_tokens(Some(64)), 64);
        assert_eq!(resolve_max_tokens(Some(8192)), 8192);
        assert_eq!(
            resolve_max_tokens(Some(999_999)),
            MAX_COMPLETION_TOKENS_LIMIT
        );
        assert_eq!(MAX_CHAT_BODY_BYTES, 32 * 1024 * 1024);
    }

    #[test]
    fn validates_logprobs_and_top_logprobs_bounds() {
        let ok_req: ChatCompletionReq = serde_json::from_value(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{ "role": "user", "content": "hi" }],
            "logprobs": true,
            "top_logprobs": 20
        }))
        .unwrap();
        assert!(validate_chat_request(&ok_req).is_ok());

        let bad_req: ChatCompletionReq = serde_json::from_value(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{ "role": "user", "content": "hi" }],
            "logprobs": true,
            "top_logprobs": 65
        }))
        .unwrap();
        let err = validate_chat_request(&bad_req).unwrap_err();
        assert_eq!(err.0, "invalid_top_logprobs");
    }

    #[tokio::test]
    async fn sse_emits_token_logprob_chunks() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ContentDelta("B".to_string())).unwrap();
        tx.send(EngineEvent::TokenLogprob(json!({
            "token": "B",
            "logprob": -0.1,
            "bytes": [66],
            "top_logprobs": [{ "token": "B", "logprob": -0.1, "bytes": [66] }],
            "entropy": 0.25,
            "margin": 0.8
        })))
        .unwrap();
        tx.send(EngineEvent::Done {
            finish_reason: "stop".to_string(),
        })
        .unwrap();
        drop(tx);

        let frames = collect_sse_data_frames_opts(rx, false).await;
        assert_eq!(frames.len(), 4);
        let lp_frame: Value = serde_json::from_str(&frames[1]).unwrap();
        assert_eq!(
            lp_frame["choices"][0]["logprobs"]["content"][0]["token"],
            "B"
        );
        assert_eq!(
            lp_frame["choices"][0]["logprobs"]["content"][0]["bytes"],
            json!([66])
        );
    }

    #[test]
    fn image_request_reaches_the_splice_contract() {
        use barbatos_core::qwen4::vision::Qwen4VisionConfig;
        use barbatos_core::qwen4::vision_preprocess::Qwen4ImagePreprocessor;
        use barbatos_core::qwen4::vision_splice::{validate_vision_splice, Qwen4VisionEmbeddings};
        use barbatos_loader::VisionTowerSpec;

        // A real 1x1 PNG as an OpenAI-style image content part.
        let req: ChatCompletionReq = serde_json::from_value(json!({
            "model": "qwen4-35b-a3b",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "What is in this image?" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII=" } }
                ]
            }]
        }))
        .expect("image chat request must deserialize");
        let norm = normalize_messages(req.messages);
        assert_eq!(norm.len(), 1);
        let msg = &norm[0];
        assert_eq!(msg.images.len(), 1, "image bytes carried, not flattened");

        // Preprocess with the production tower geometry: the computed
        // merged token count is what the renderer will emit as
        // image_pad tokens.
        let spec = VisionTowerSpec {
            section: "vision/mmproj".to_string(),
            file_offset: 0,
            section_bytes: 893_575_168,
            tensor_count: 333,
            n_blocks: 27,
            hidden_size: 1152,
            mlp_size: 4304,
            patch_size: 16,
            temporal_patch: 2,
            in_channels: 3,
            pos_embed_len: 2304,
            spatial_merge: 2,
            merger_inner: 4608,
            out_dim: 2048,
            dtype_name: "BF16".to_string(),
        };
        let cfg = Qwen4VisionConfig::from_spec(&spec).expect("vision config from spec");
        let pre = Qwen4ImagePreprocessor::from_vision_config(&cfg);
        let pimg = pre
            .preprocess_image_bytes(&msg.images[0].data)
            .expect("1x1 PNG preprocesses");
        let count = pimg.num_image_tokens(cfg.spatial_merge);
        assert!(count > 0);

        // The exact stream shape the renderer emits for this message,
        // with dummy post-merger rows of the tower's output width:
        // the splice contract accepts exactly `count` rows...
        const IMG: u32 = 999;
        let mut tokens = vec![1u32, 2, 3];
        tokens.extend(std::iter::repeat_n(IMG, count));
        tokens.push(4);
        let rows = vec![0.0f32; count * cfg.out_dim];
        let emb = Qwen4VisionEmbeddings::new(rows, cfg.out_dim).unwrap();
        let n = validate_vision_splice(&tokens, Some(IMG), cfg.out_dim, Some(&emb))
            .expect("splice contract accepts the rendered stream");
        assert_eq!(n, count);
        // ...and rejects a stream whose embeddings do not line up
        // (the Phase 4 hard-error rule).
        let rows = vec![0.0f32; (count + 1) * cfg.out_dim];
        let emb = Qwen4VisionEmbeddings::new(rows, cfg.out_dim).unwrap();
        assert!(validate_vision_splice(&tokens, Some(IMG), cfg.out_dim, Some(&emb)).is_err());
    }

    #[test]
    fn dflash2_by_batch_status_json_schema() {
        let mut stats = barbatos_core::Qwen4Dflash2BatchStats::default();
        stats.record_lane(1, 5);
        stats.record_lane(4, 3);
        stats.record_lane(8, 2);
        stats.record_lane(12, 2);
        stats.record_lane(16, 1);
        stats.record_lane(24, 2);
        let v = stats.to_json_value();
        for key in ["b1", "b2_6", "b7_8", "b9_12", "b13_16", "b17_24"] {
            assert!(v.get(key).is_some(), "missing bucket {key}");
            assert!(v[key].get("steps").and_then(|x| x.as_u64()).is_some());
            assert!(v[key].get("accepted").and_then(|x| x.as_u64()).is_some());
            assert!(v[key]
                .get("mean_accept_len")
                .and_then(|x| x.as_f64())
                .is_some());
        }
        assert_eq!(
            v["b1"],
            json!({"steps": 1, "accepted": 5, "mean_accept_len": 5.0})
        );
        assert_eq!(
            v["b2_6"],
            json!({"steps": 1, "accepted": 3, "mean_accept_len": 3.0})
        );
        assert_eq!(
            v["b7_8"],
            json!({"steps": 1, "accepted": 2, "mean_accept_len": 2.0})
        );
        assert_eq!(
            v["b9_12"],
            json!({"steps": 1, "accepted": 2, "mean_accept_len": 2.0})
        );
        assert_eq!(
            v["b13_16"],
            json!({"steps": 1, "accepted": 1, "mean_accept_len": 1.0})
        );
        assert_eq!(
            v["b17_24"],
            json!({"steps": 1, "accepted": 2, "mean_accept_len": 2.0})
        );
    }

    #[test]
    fn qwen4_frequency_penalty_defaults_and_overrides() {
        // Greedy stays strictly unpenalized unless caller explicitly passes a penalty.
        assert_eq!(resolve_qwen4_frequency_penalty(None, 0.0, false), 0.0);
        assert_eq!(resolve_qwen4_frequency_penalty(None, 0.0, true), 0.0);
        // Sampled chat and tool calls receive light anti-loop frequency penalty defaults.
        assert!((resolve_qwen4_frequency_penalty(None, 0.7, false) - 0.05).abs() < 1e-6);
        assert!((resolve_qwen4_frequency_penalty(None, 0.35, true) - 0.03).abs() < 1e-6);
        // Caller-supplied frequency_penalty always wins (including explicit 0.0).
        assert_eq!(resolve_qwen4_frequency_penalty(Some(0.0), 0.7, false), 0.0);
        assert!((resolve_qwen4_frequency_penalty(Some(0.25), 0.0, true) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn decision_probe_rejects_zero_or_nonfinite_sd() {
        let valid = ProbeWeights {
            dim: 2,
            w: vec![1.0, -1.0],
            b: 0.0,
            mu: vec![0.0, 0.0],
            sd: vec![1.0, 2.0],
        };
        let p = score_probe(&valid, &[1.0, 0.0]).expect("valid probe scores");
        assert!(p > 0.5 && p < 1.0);

        let zero_sd = ProbeWeights {
            dim: 2,
            w: vec![1.0, -1.0],
            b: 0.0,
            mu: vec![0.0, 0.0],
            sd: vec![0.0, 1.0],
        };
        assert!(score_probe(&zero_sd, &[1.0, 0.0]).is_none());

        let nan_sd = ProbeWeights {
            dim: 2,
            w: vec![1.0, -1.0],
            b: 0.0,
            mu: vec![0.0, 0.0],
            sd: vec![f32::NAN, 1.0],
        };
        assert!(score_probe(&nan_sd, &[1.0, 0.0]).is_none());
    }
}
