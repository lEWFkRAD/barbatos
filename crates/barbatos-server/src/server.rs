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
use tower_http::cors::{AllowOrigin, CorsLayer};
use uuid::Uuid;

use crate::multimodal::{normalize_messages, FlexibleChatMessage};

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
        .route("/v1/rsi/overlays", get(list_overlays))
        .route("/v1/rsi/overlays/load", post(load_overlay))
        .route("/v1/rsi/overlays/rollback", post(rollback_overlay))
        .route("/v1/rsi/overlays/:id/promote", post(promote_overlay))
        .route("/v1/rsi/overlays/:id/pin", post(pin_overlay).delete(unpin_overlay))
        .route("/v1/rsi/overlays/:id", delete(unload_overlay));

    inference_routes.merge(control_routes).with_state(state)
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
fn extract_auth_header_pairs(headers: &HeaderMap) -> std::result::Result<Vec<(&str, &str)>, &'static str> {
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
                        Some(port) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {}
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
    engine: &BarbatosEngine,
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

    if !engine.security_gate.is_configured() {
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

    match engine.security_gate.authorize(peer.map(|p| p.ip()), pairs) {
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
        "model": st.engine.model_name,
    }))
}

async fn status(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> Json<Value> {
    if require_control_auth(&st.engine, Some(peer), &headers).is_err() {
        return Json(json!({
            "status": "ok",
            "ok": true,
            "loaded": true,
            "engine": "barbatos",
            "model": st.engine.model_name,
            "models": exposed_model_count(&st.engine),
        }));
    }

    let eng = Arc::clone(&st.engine);
    let snap = tokio::task::spawn_blocking(move || {
        let (used_mib, total_mib) = eng.gpu_vram_mib();
        let kv = eng.kv_telemetry();
        let overlays = eng.overlays();
        let perf = eng.engine_perf_stats();
        (used_mib, total_mib, kv, overlays, perf)
    })
    .await;

    let temp_c = st.gpu_temp.get_temp_c(st.engine.gpu_info.device_id).await;
    let Ok((used_mib, total_mib, kv, overlays, perf)) = snap else {
        return Json(json!({
            "status": "degraded",
            "ok": false,
            "loaded": true,
            "engine": "barbatos",
            "model": st.engine.model_name,
            "models": exposed_model_count(&st.engine),
        }));
    };

    let dual_motor_json = st
        .engine
        .qwen4_peer()
        .map(|p| {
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
                "qwen4_active_turns": p.active_turns_count(),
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
        })
        .unwrap_or_else(|| json!({"enabled": false}));

    Json(json!({
        "status": "ok",
        "ok": true,
        "loaded": true,
        "engine": "barbatos",
        "model": st.engine.model_name,
        "models": exposed_model_count(&st.engine),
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
            "dual_motor": dual_motor_json,
            "kv": kv,
            "overlays": overlays,
            "perf": perf,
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
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
    let (kv, vram) = tokio::task::spawn_blocking(move || (eng.kv_telemetry(), eng.gpu_vram_mib()))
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

async fn list_overlays(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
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
    Ok(Json(json!({ "overlays": overlays })))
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
    let eng = Arc::clone(&st.engine);
    let raw_path = body.path;
    let res = tokio::task::spawn_blocking(move || {
        let canon = validate_overlay_path(&raw_path)
            .map_err(|msg| (StatusCode::BAD_REQUEST, "invalid_overlay_path", msg))?;
        eng.load_rsi_overlay(&canon).map_err(|e| {
            tracing::warn!(error = %e, path = %canon.display(), "failed to load RSI overlay");
            (
                StatusCode::BAD_REQUEST,
                "overlay_load_failed",
                "failed to load RSI overlay bundle",
            )
        })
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
        Ok(info) => Ok(Json(json!({ "ok": true, "overlay": info }))),
        Err((status, code, msg)) => Err(openai_error(status, "invalid_request_error", code, msg)),
    }
}

async fn promote_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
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
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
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
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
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
        Ok(()) => Ok(Json(json!({ "ok": true, "pinned": id, "holder": body.holder }))),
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
    State(st): State<AppState>,
    Json(body): Json<OverlayPinReq>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
    let holder = body.holder.clone();
    let removed = tokio::task::spawn_blocking(move || eng.unpin_rsi_overlay(OverlayId(id), &holder))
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
    Ok(Json(json!({ "ok": true, "unpinned": id, "holder": body.holder, "removed": removed })))
}

async fn unload_overlay(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Path(id): Path<u32>,
    State(st): State<AppState>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    require_control_auth(&st.engine, Some(peer), &headers)?;
    let eng = Arc::clone(&st.engine);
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
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning_budget_tokens: Option<usize>,
    #[serde(default, alias = "passes")]
    loop_passes: Option<usize>,
}

fn validate_chat_request(req: &ChatCompletionReq) -> std::result::Result<(), (&'static str, String)> {
    if req.messages.is_empty() {
        return Err(("empty_messages", "messages must not be empty".to_string()));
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
    if let Some(max_tokens) = req.max_tokens {
        if max_tokens == 0 || max_tokens > MAX_COMPLETION_TOKENS_LIMIT {
            return Err((
                "invalid_max_tokens",
                format!("max_tokens must be between 1 and {MAX_COMPLETION_TOKENS_LIMIT}"),
            ));
        }
    }
    Ok(())
}

async fn chat_completions(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<AppState>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    if let Err((code, msg)) = validate_chat_request(&req) {
        return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", code, msg)
            .into_response();
    }

    let (tier1_authorized, tir_mode, cwd, scope) = match extract_auth_header_pairs(&headers) {
        Ok(pairs) => match st.engine.security_gate.authorize(Some(peer.ip()), pairs) {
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
            match st.gpu_temp.get_temp_c(st.engine.gpu_info.device_id).await {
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
                        device_id = st.engine.gpu_info.device_id,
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

    let messages = normalize_messages(req.messages);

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
                if tx.is_closed() {
                    return;
                }
                let tx_stream = tx.clone();
                let tx_tc = tx.clone();
                let tx_cancel = tx.clone();
                let res = tokio::task::spawn_blocking(move || {
                    if tx_cancel.is_closed() {
                        return Ok((0usize, 0.0f64, 0usize, 0usize, 0usize, 0usize, String::new(), false));
                    }
                    peer.generate_chat_with_tools_sampled_cancellable_sync(
                        &msgs,
                        &tools,
                        max_tok,
                        &effort,
                        passes_override,
                        q_sampling,
                        |delta, is_reasoning| {
                            if tx_stream.is_closed() {
                                return;
                            }
                            if is_reasoning {
                                let _ = tx_stream.send(EngineEvent::ReasoningDelta(delta.to_string()));
                            } else {
                                let _ = tx_stream.send(EngineEvent::ContentDelta(delta.to_string()));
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
                        || tx_cancel.is_closed(),
                    )
                })
                .await;
                if tx.is_closed() {
                    return;
                }
                match res {
                    Ok(Ok((ntok, tps, passes, prompt_toks, cached_toks, tir_hops, loop_mode, has_tool_calls))) => {
                        let hit_max_tokens = max_tok > 0 && ntok >= max_tok;
                        let finish_reason = if has_tool_calls {
                            "tool_calls".to_string()
                        } else if hit_max_tokens {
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
        let sse_stream = build_sse_stream(rx, req_id, model_id, created, include_usage);
        let resp = Sse::new(sse_stream)
            .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(2)))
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
    EmitUsageThenDone,
    EmitDoneSentinel,
    Closed,
}

struct SseFoldState {
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    state: SseStreamState,
    next_tc_idx: usize,
    emitted_role: bool,
    include_usage: bool,
    pending_usage: Option<Value>,
}

fn build_sse_stream(
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    req_id: String,
    model_id: String,
    created: u64,
    include_usage: bool,
) -> impl Stream<Item = std::result::Result<Event, Infallible>> {
    let init = SseFoldState {
        rx,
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
                SseStreamState::Streaming => {
                    while let Some(ev) = st.rx.recv().await {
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
                    }

                    if st.include_usage {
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
                            return Some((Ok(Event::default().data(payload.to_string())), st));
                        }
                    }
                    st.state = SseStreamState::Closed;
                    Some((Ok(Event::default().data("[DONE]")), st))
                }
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
        assert_eq!(f0["choices"][0]["delta"]["reasoning_content"], "Thinking step 1.");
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

        assert_eq!(frames[5], "[DONE]");
    }

    #[tokio::test]
    async fn sse_respects_include_usage_false() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(EngineEvent::ContentDelta("ok".to_string())).unwrap();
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
        assert_eq!(frames.len(), 2);
        let f0: Value = serde_json::from_str(&frames[0]).unwrap();
        assert_eq!(f0["choices"][0]["delta"]["role"], "assistant");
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

    #[test]
    fn resolves_default_and_explicit_max_tokens_and_body_limit() {
        assert_eq!(resolve_max_tokens(None), 16_384);
        assert_eq!(resolve_max_tokens(Some(64)), 64);
        assert_eq!(resolve_max_tokens(Some(8192)), 8192);
        assert_eq!(resolve_max_tokens(Some(999_999)), MAX_COMPLETION_TOKENS_LIMIT);
        assert_eq!(MAX_CHAT_BODY_BYTES, 32 * 1024 * 1024);
    }
}
