//! Native In-Loop TIR FSM, triple-locked security gate, Tier-0 engine, and `0600` Unix-socket
//! Tier-1 worker client for Barbatos.

pub mod batch;
pub mod fsm;
pub mod glimmer_tir;
pub mod security;
pub mod tier0;
pub mod worker_client;

pub use batch::{
    build_batch_telemetry_block, canonical_dedup_key, canonical_json, default_max_batch_size,
    execute_single_kernel_decision, execute_tir_batch, is_decision_parallel_eligible,
    parse_tool_batch_json, plan_tir_batch_waves, BatchCallResult, BatchExecMode, TirBatchExecution,
    TirBatchJournalCall, TirBatchJournalEntry, TirBatchWave, DEFAULT_MAX_BATCH_SIZE,
    HARD_MAX_BATCH_SIZE, READONLY_WORKER_METHODS,
};
pub use fsm::{
    format_batch_header_marker, format_batch_hop_marker, format_fold_marker, format_hop_marker,
    format_inkling2_tool_result, format_rollback_marker, HopRecord, Inkling2StreamEvent,
    Inkling2StreamParser, KvAction, PassOutcome, TirDispatchDecision, TirMode, TirSessionConfig,
    TirSessionFsm, ToolCall, ToolCallDetector, INTERCEPT_CANDIDATE_TOOLS,
    TAG_CONTENT_INVOKE_TOOL_JSON, TAG_CONTENT_TEXT, TAG_CONTENT_THINKING, TAG_CONTENT_TOOL_BATCH,
    TAG_CONTENT_TOOL_CALL, TAG_END_MESSAGE, TAG_END_SAMPLING, TAG_MESSAGE_MODEL, TAG_MESSAGE_TOOL,
    TIER0_TOOL_NAMES, TIER1_KERNEL_NAMES, VIEW_IMAGE_TOOL_NAME,
};
pub use security::{
    build_cua_inspect_params, classify_readonly_terminal, classify_readonly_terminal_chain,
    is_allowed_cua_inspect_tool, is_denied_sensitive_path, is_denied_sensitive_path_in_cwd,
    is_forwarding_header, is_readonly_execute_code, is_strict_loopback, redact_secrets,
    validate_python_code, AuthDecision, AuthDenyReason, ReadOnlyRpc, TirSecurityGate,
    CUA_INSPECT_DEFAULT_MAX_CHARS, CUA_INSPECT_MAX_CHARS_LIMIT, CUA_INSPECT_READONLY_TOOLS,
};
pub use tier0::{
    extract_calc_arg, CtxInfo, Tier0Engine, Tier0Result, DEFAULT_PYTHON_CALC_TIMEOUT,
    DEFAULT_TIER0_MAX_OUTPUT_CHARS,
};
pub use worker_client::{
    TirWorkerClient, TirWorkerConfig, WorkerResponse, WorkerTransport, DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_RPC_LINE_BYTES, DEFAULT_WORKER_TIMEOUT,
};


#[cfg(test)]
mod tests;
