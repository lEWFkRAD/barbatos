//! Health, status, models, and KV telemetry/inspection endpoints.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, State};
use axum::http::header::{HeaderValue, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use barbatos_core::{BarbatosEngine, Qwen4PeerRuntime};
use serde::Deserialize;
use serde_json::{json, Value};

use super::auth::require_control_auth;
use super::gpu_temp::bg_max_temp_c;
use super::{openai_error, AppState, ServerBackend};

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

pub(super) fn exposed_model_count(engine: &BarbatosEngine) -> usize {
    if let Some(peer) = engine.qwen4_peer() {
        // primary + qwen4 + optional qwen4-fast + 4 dual/barycenter aliases
        1 + 1 + usize::from(peer.default_loop_passes() > 1) + 4
    } else {
        1
    }
}

pub(super) async fn health(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "ok": true,
        "engine": "barbatos",
        "model": st.backend.primary_model_name(),
        "standalone_qwen4": matches!(st.backend, ServerBackend::Qwen4Standalone(_)),
        "build_git_sha": env!("BARBATOS_BUILD_GIT_SHA"),
        "build_commit_at": env!("BARBATOS_BUILD_COMMIT_AT"),
    }))
}

pub(super) async fn status(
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
            Json(json!({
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
            }))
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

pub(super) async fn models(State(st): State<AppState>) -> Json<Value> {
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
    if st.embeddings.config.enabled {
        data.push(json!({
            "id": st.embeddings.config.model_id,
            "object": "model",
            "created": now,
            "owned_by": "barbatos-embeddings",
            "embedding_dimensions": st.embeddings.dims(),
        }));
    }
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

pub(super) async fn kv_telemetry(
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
pub(super) struct KvDumpQuery {
    #[serde(default)]
    slot: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    include_gdn: Option<bool>,
}

pub(super) async fn kv_slots(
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

pub(super) async fn kv_dump(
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
