//! OpenAI-compatible Server-Sent Events (SSE) stream encoder for chat completions.

use std::convert::Infallible;

use axum::response::sse::Event;
use axum::Json;
use barbatos_core::EngineEvent;
use futures_util::stream::{self, Stream};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::chat::failure_response;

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

pub(super) fn build_sse_stream(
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
