//! Shared session/turn request types between the server and Qwen4 runtime.

use barbatos_loader::ChatMessage;
use barbatos_tir::TirMode;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnPriority {
    #[default]
    Interactive,
    Background,
}

#[derive(Debug, Clone)]
pub struct ChatTurnRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Value>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub reasoning_effort: String,
    pub reasoning_budget_tokens: Option<usize>,
    pub tir_mode: TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    pub scope: String,
    pub session_id: Option<String>,
    pub overlay_tag: Option<String>,
    pub priority: TurnPriority,
    pub tir_readonly: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EngineEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall(Value),
    TokenLogprob(Value),
    Usage {
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prompt_tokens: usize,
        decode_tps: f64,
        tir_hops: usize,
        kv_rollbacks: usize,
        kv_folds: usize,
        loop_passes: usize,
        overlay_id: u32,
        loop_mode: String,
    },
    Done {
        finish_reason: String,
    },
}
