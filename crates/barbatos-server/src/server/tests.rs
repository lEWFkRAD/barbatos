use axum::http::header::{HeaderName, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::Sse;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use barbatos_core::{EngineEvent, TurnPriority};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::multimodal::{downgrade_vision_messages, normalize_messages};

use super::auth::extract_auth_header_pairs;
use super::chat::{
    failure_response, first_event, parse_tir_readonly, parse_turn_priority, resolve_max_tokens,
    resolve_qwen4_frequency_penalty, resolve_qwen4_passes_override, validate_chat_request,
    ChatCompletionReq, MAX_CHAT_BODY_BYTES, MAX_COMPLETION_TOKENS_LIMIT,
};
use super::gpu_temp::parse_nvidia_smi_temp;
use super::probe::{score_probe, ProbeWeights};
use super::sse::build_sse_stream;
use super::{attach_basalt_session_header, extract_basalt_session, serve_app};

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

/// TCP_NODELAY as set on this process's own end of the connection from `client`.
#[cfg(unix)]
fn accepted_socket_nodelay(client: std::net::SocketAddr) -> Option<bool> {
    use std::os::fd::FromRawFd;
    let fds: Vec<i32> = std::fs::read_dir("/dev/fd")
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    fds.into_iter().find_map(|fd| {
        // SAFETY: only getpeername and getsockopt are called, which fail cleanly on anything that
        // is not a connected TCP socket. ManuallyDrop leaves the descriptor to its owner.
        let sock = std::mem::ManuallyDrop::new(unsafe { std::net::TcpStream::from_raw_fd(fd) });
        (sock.peer_addr().ok()? == client).then(|| sock.nodelay().unwrap())
    })
}

#[cfg(unix)]
#[tokio::test]
async fn every_accepted_connection_sends_small_writes_at_once() {
    let app = Router::new().route("/", get(|| async { "ok" }));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(serve_app(listener, app, std::future::pending()));
    let mut open = Vec::new();
    for _ in 0..3 {
        let mut client = TcpStream::connect(addr).await.unwrap();
        client
            .write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            .await
            .unwrap();
        // The first answer byte proves that the server has set this connection up.
        client.read_u8().await.unwrap();
        assert_eq!(
            accepted_socket_nodelay(client.local_addr().unwrap()),
            Some(true)
        );
        open.push(client);
    }
    server.abort();
}

#[tokio::test]
async fn shutdown_lets_an_open_stream_finish_and_closes_idle_connections() {
    let (tx, rx) = mpsc::unbounded_channel::<&'static str>();
    let rx = std::sync::Arc::new(std::sync::Mutex::new(Some(rx)));
    let app = Router::new().route("/idle", get(|| async { "ok" })).route(
        "/stream",
        get(move || async move {
            let rx = rx.lock().unwrap().take().unwrap();
            axum::body::Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async {
                let piece = rx.recv().await?;
                Some((Ok::<_, std::io::Error>(piece), rx))
            }))
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_app(listener, app, async {
        let _ = stopped.await;
    }));

    let mut idle = TcpStream::connect(addr).await.unwrap();
    idle.write_all(b"GET /idle HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    idle.read_u8().await.unwrap();
    let mut busy = TcpStream::connect(addr).await.unwrap();
    busy.write_all(b"GET /stream HTTP/1.1\r\nHost: x\r\n\r\n")
        .await
        .unwrap();
    tx.send("first piece").unwrap();
    let mut answer = Vec::new();
    while !answer.ends_with(b"first piece\r\n") {
        answer.push(busy.read_u8().await.unwrap());
    }

    stop.send(()).unwrap();
    // The idle connection ends at once, which also proves that the shutdown has begun.
    idle.read_to_end(&mut Vec::new()).await.unwrap();
    assert!(!server.is_finished());
    tx.send("last piece").unwrap();
    drop(tx);
    busy.read_to_end(&mut answer).await.unwrap();
    assert!(answer.ends_with(b"last piece\r\n0\r\n\r\n"));
    server.await.unwrap().unwrap();
}
