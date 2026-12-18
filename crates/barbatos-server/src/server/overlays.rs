//! Live RSI overlay management endpoints (`/v1/rsi/overlays/*`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::Json;
use barbatos_rsi::OverlayId;
use serde::Deserialize;
use serde_json::{json, Value};

use super::auth::{require_control_auth, validate_overlay_path};
use super::{openai_error, require_engine, AppState, ServerBackend};

#[derive(Debug, Default, Deserialize)]
pub(super) struct OverlayTargetQuery {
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

pub(super) async fn list_overlays(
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
pub(super) struct LoadOverlayReq {
    path: PathBuf,
    #[serde(default)]
    model: Option<String>,
}

pub(super) async fn load_overlay(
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

pub(super) async fn promote_overlay(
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

pub(super) async fn rollback_overlay(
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
pub(super) struct OverlayPinReq {
    holder: String,
}

pub(super) async fn pin_overlay(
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

pub(super) async fn unpin_overlay(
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

pub(super) async fn unload_overlay(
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
