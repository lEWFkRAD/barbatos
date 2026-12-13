//! Parallel TIR tool-call batch planner, deduplicator, concurrent executor, and
//! Modesty-compatible batch telemetry/journal formatter (MOD-76 Part A).
//!
//! Guarantees:
//! - Only strictly read-only, independent calls (`Tier-0`, read-only `Tier-1` worker RPCs,
//!   read-only `execute_code`) execute concurrently.
//! - Mutating calls (`sandbox_patch`, `sandbox_test`, `sandbox_shell`), GPU/peer calls
//!   (`fork_think`, `motor_consult`, `motor_delegate`), and unknown methods serialize strictly
//!   in emitted call order (ordered-wave prefix-split policy).
//! - Identical read-only calls inside a parallel wave execute ONCE and fan results out to
//!   all duplicate slots (mutating calls are never deduplicated).
//! - Per-call timeouts apply individually inside `JoinSet`; one failing or timed-out call
//!   never cancels or corrupts siblings.
//! - Results, injections, and telemetry markers are ALWAYS emitted in original call order
//!   regardless of completion order.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::task::JoinSet;

use crate::fsm::{
    format_batch_header_marker, format_batch_hop_marker, format_hop_marker,
    format_inkling2_tool_result, PassOutcome, TirDispatchDecision, ToolCall,
};
use crate::tier0::Tier0Engine;
use crate::worker_client::{TirWorkerClient, DEFAULT_WORKER_TIMEOUT};

/// Default maximum number of tool calls accepted in a single parallel TIR batch.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 8;

/// Hard upper bound on configurable batch size.
pub const HARD_MAX_BATCH_SIZE: usize = 32;

/// Read-only Tier-1 worker RPC methods eligible for concurrent batch execution.
pub const READONLY_WORKER_METHODS: &[&str] = &[
    "fs_inspect",
    "kb_recall",
    "sys_probe",
    "sandbox_diff",
    "ws_read",
    "ws_stat",
];

/// Read configurable max batch size from `BARBATOS_TIR_MAX_BATCH_SIZE` (default 8, clamped 1..=32).
pub fn default_max_batch_size() -> usize {
    std::env::var("BARBATOS_TIR_MAX_BATCH_SIZE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, HARD_MAX_BATCH_SIZE))
        .unwrap_or(DEFAULT_MAX_BATCH_SIZE)
}

/// Execution mode recorded per call in the batch journal and SSE telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExecMode {
    Parallel,
    Serialized,
}

impl BatchExecMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::Serialized => "serialized",
        }
    }
}

/// Ordered execution wave planned from a batch of `TirDispatchDecision`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TirBatchWave {
    /// Consecutive read-only, independent calls eligible for concurrent execution.
    Parallel(Vec<usize>),
    /// Side-effecting or GPU/peer call that runs strictly alone in emitted call order.
    Serial(usize),
}

/// Per-call result within an executed TIR batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchCallResult {
    pub batch_id: String,
    pub batch_index: usize,
    pub call_id: String,
    pub execution_mode: BatchExecMode,
    pub deduped: bool,
    pub outcome: PassOutcome,
}

/// Compact per-call journal entry for observability and concurrency proof.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TirBatchJournalCall {
    pub index: usize,
    pub call_id: String,
    pub tool_name: String,
    pub execution_mode: BatchExecMode,
    pub deduped: bool,
    pub latency_ms: f64,
    pub is_error: bool,
}

/// Structured batch journal entry recorded per executed batch in `TirSessionFsm`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TirBatchJournalEntry {
    pub batch_id: String,
    pub total_calls: usize,
    pub parallel_count: usize,
    pub serialized_count: usize,
    pub deduped_count: usize,
    pub wall_ms: f64,
    pub sum_call_ms: f64,
    pub failed_count: usize,
    pub calls: Vec<TirBatchJournalCall>,
}

/// Full result of executing a TIR batch.
#[derive(Debug, Clone)]
pub struct TirBatchExecution {
    pub batch_id: String,
    pub entries: Vec<BatchCallResult>,
    pub wall_ms: f64,
    pub sum_call_ms: f64,
    pub parallel_count: usize,
    pub serialized_count: usize,
    pub deduped_count: usize,
    pub telemetry_block: String,
    pub journal_entry: TirBatchJournalEntry,
}

impl TirBatchExecution {
    /// Extract `PassOutcome`s in original call order for `TirSessionFsm::record_pass`.
    pub fn pass_outcomes(&self) -> Vec<PassOutcome> {
        self.entries.iter().map(|e| e.outcome.clone()).collect()
    }

    /// Format Inkling-2 `<|message_tool|>` injection payload in exact call order.
    pub fn format_inkling2_injection(&self) -> String {
        let mut out = String::new();
        for entry in &self.entries {
            out.push_str(&format_inkling2_tool_result(
                &entry.outcome.tool_name,
                &entry.outcome.output,
            ));
        }
        out
    }

    /// Qwen4 has no rollback here. Keep the actual evidence and add one hint
    /// on the third identical failed batch, never on changed inputs or success.
    pub fn record_qwen4_batch(&self, fsm: &mut crate::TirSessionFsm) -> String {
        let outcomes = self.pass_outcomes();
        let _ = fsm.record_pass(&outcomes, 0);
        let mut body = self.format_qwen4_injection();
        if !outcomes.is_empty()
            && fsm.repeat_failure_streak() == 2
            && !outcomes.iter().any(|o| matches!(o.tool_name.as_str(), "sandbox_test" | "sandbox_shell"))
        {
            body.push_str("\n[Same failure three times. Respect any denial. Use existing evidence or report what is missing.]");
        }
        body
    }

    /// Format Qwen4 tool-response body in exact call order.
    /// Single-call batches return the exact raw output (100% backwards-compatible).
    /// Multi-call batches wrap each slot clearly in call order with its call id and tool name.
    pub fn format_qwen4_injection(&self) -> String {
        if self.entries.len() == 1 {
            return self.entries[0].outcome.output.clone();
        }
        let mut out = String::new();
        for (i, entry) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&format!(
                "<tool_response call_id=\"{}\" tool=\"{}\">\n{}\n</tool_response>",
                entry.call_id, entry.outcome.tool_name, entry.outcome.output
            ));
        }
        out
    }
}

/// Returns true iff a `TirDispatchDecision` is strictly read-only and independent,
/// making it safe to execute concurrently with other eligible siblings in a parallel wave.
pub fn is_decision_parallel_eligible(dec: &TirDispatchDecision) -> bool {
    match dec {
        TirDispatchDecision::InterceptTier0 { .. } => true,
        TirDispatchDecision::InterceptTier1Calc { .. } => true,
        TirDispatchDecision::InterceptTier1 { worker_method, .. } => {
            READONLY_WORKER_METHODS.contains(&worker_method.as_str())
        }
        TirDispatchDecision::RefusedTier1 { .. } => true,
        TirDispatchDecision::ForkThink { .. }
        | TirDispatchDecision::MotorConsult { .. }
        | TirDispatchDecision::MotorDelegate { .. }
        | TirDispatchDecision::PassThroughToOuter { .. } => false,
    }
}

/// Partition an ordered list of TIR dispatch decisions into ordered execution waves
/// (prefix-split / ordered-wave policy):
/// - Consecutive parallel-eligible read-only calls group into `TirBatchWave::Parallel`.
/// - Every mutating / side-effecting / GPU-peer call becomes a `TirBatchWave::Serial`
///   barrier so it never runs concurrently with siblings, and overlapping write paths
///   always execute strictly sequentially in emitted call order.
pub fn plan_tir_batch_waves(decisions: &[TirDispatchDecision]) -> Vec<TirBatchWave> {
    let mut waves = Vec::new();
    let mut parallel_run: Vec<usize> = Vec::new();

    for (idx, dec) in decisions.iter().enumerate() {
        if is_decision_parallel_eligible(dec) {
            parallel_run.push(idx);
        } else {
            if !parallel_run.is_empty() {
                waves.push(TirBatchWave::Parallel(std::mem::take(&mut parallel_run)));
            }
            waves.push(TirBatchWave::Serial(idx));
        }
    }
    if !parallel_run.is_empty() {
        waves.push(TirBatchWave::Parallel(parallel_run));
    }
    waves
}

/// Canonicalize a JSON value with recursively sorted object keys for deterministic dedup keys.
pub fn canonical_json(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", items.join(","))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let pairs: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    let ks = serde_json::to_string(k).unwrap_or_default();
                    format!("{ks}:{}", canonical_json(&map[k]))
                })
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
    }
}

/// Compute a canonical dedup key for read-only batch-eligible decisions.
/// Returns `None` for mutating or non-deduplicable calls.
pub fn canonical_dedup_key(dec: &TirDispatchDecision) -> Option<String> {
    if !is_decision_parallel_eligible(dec) {
        return None;
    }
    match dec {
        TirDispatchDecision::InterceptTier0 {
            tool_name,
            arguments,
            ..
        } => {
            let norm_name = if tool_name == "calc" {
                "python_calc"
            } else {
                tool_name.as_str()
            };
            Some(format!("t0:{norm_name}:{}", canonical_json(arguments)))
        }
        TirDispatchDecision::InterceptTier1Calc { code, .. } => {
            Some(format!("t1calc:{}", code.trim()))
        }
        TirDispatchDecision::InterceptTier1 {
            worker_method,
            worker_params,
            ..
        } => Some(format!(
            "t1:{worker_method}:{}",
            canonical_json(worker_params)
        )),
        TirDispatchDecision::RefusedTier1 { tool_name, reason } => {
            Some(format!("refused:{tool_name}:{reason}"))
        }
        _ => None,
    }
}

/// Bounded canonical call identity derived from a decision's ACTUAL arguments.
///
/// Repeat-failure detection must never claim "identical failure" for two calls whose
/// arguments differ, even when the error text is byte-identical (generic worker or
/// denial errors do not embed the inputs). The identity is the canonical JSON of the
/// decision's real inputs, capped at a fixed length with an FNV-1a digest of the
/// full canonical form appended when truncated, so huge arguments stay bounded
/// without collapsing distinct inputs.
///
/// Returns `None` when the decision carries no argument identity at all, so callers
/// fail closed (no repeat claim) rather than guess.
pub fn bounded_call_identity(dec: &TirDispatchDecision) -> Option<String> {
    let raw = match dec {
        TirDispatchDecision::InterceptTier0 {
            tool_name,
            arguments,
            ..
        } => format!("{}::{}", tool_name, canonical_json(arguments)),
        TirDispatchDecision::InterceptTier1 {
            tool_name,
            worker_method,
            worker_params,
            ..
        } => format!(
            "{}::{}::{}",
            tool_name,
            worker_method,
            canonical_json(worker_params)
        ),
        TirDispatchDecision::InterceptTier1Calc { tool_name, code, .. } => {
            format!("{}::calc::{}", tool_name, code)
        }
        TirDispatchDecision::RefusedTier1 { tool_name, reason } => {
            format!("{}::refused::{}", tool_name, reason)
        }
        TirDispatchDecision::ForkThink {
            tasks,
            max_tokens,
            ..
        } => {
            let tasks_value: Value = tasks
                .iter()
                .map(|t| Value::String(t.clone()))
                .collect();
            format!("fork_think::{}::{}", canonical_json(&tasks_value), max_tokens)
        }
        TirDispatchDecision::MotorConsult {
            query,
            budget_tokens,
            ..
        } => format!("motor_consult::{}::{}", query, budget_tokens),
        TirDispatchDecision::MotorDelegate {
            subproblem,
            budget_tokens,
            ..
        } => format!("motor_delegate::{}::{}", subproblem, budget_tokens),
        TirDispatchDecision::PassThroughToOuter { call, reason } => {
            format!("{}::{}::{}", call.name, reason, canonical_json(&call.arguments))
        }
    };
    Some(bound_identity_string(&raw))
}

/// Cap a canonical identity string at a fixed bound; when truncated, append an
/// FNV-1a digest of the FULL string so distinct long inputs sharing a prefix stay
/// distinct while the stored identity stays bounded.
fn bound_identity_string(raw: &str) -> String {
    const CAP: usize = 192;
    if raw.len() <= CAP {
        return raw.to_string();
    }
    let mut end = CAP;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in raw.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{}#{:016x}", &raw[..end], h)
}

/// Parse an Inkling-2 `<|content_tool_batch|>` JSON payload into a bounded list of `ToolCall`s.
/// Accepts either a JSON array `[ { "name": ..., "args": ... }, ... ]` or an object
/// `{ "calls": [ ... ] }`. Malformed JSON returns `None` cleanly (never panics).
pub fn parse_tool_batch_json(raw: &str, max_batch_size: usize) -> Option<Vec<ToolCall>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let arr = match &val {
        Value::Array(a) => a.as_slice(),
        Value::Object(m) => m.get("calls").and_then(|c| c.as_array())?.as_slice(),
        _ => return None,
    };
    if arr.is_empty() {
        return None;
    }
    let cap = max_batch_size.clamp(1, HARD_MAX_BATCH_SIZE);
    let mut calls = Vec::with_capacity(arr.len().min(cap));
    for item in arr.iter().take(cap) {
        let obj = item.as_object()?;
        let name = obj
            .get("name")
            .or_else(|| obj.get("tool"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let args = obj
            .get("args")
            .or_else(|| obj.get("arguments"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let arguments = match args {
            Value::Object(_) => args,
            Value::String(s) => serde_json::from_str::<Value>(&s)
                .ok()
                .filter(|v| v.is_object())
                .unwrap_or_else(|| json!({ "raw": s })),
            Value::Null => json!({}),
            other => json!({ "value": other }),
        };
        calls.push(ToolCall {
            name,
            arguments,
            raw_payload: item.to_string(),
        });
    }
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

/// Execute a single Tier-0 or Tier-1 decision asynchronously with an explicit per-call timeout.
/// Does NOT handle GPU/peer-specific decisions (`ForkThink`, `MotorConsult`, `MotorDelegate`),
/// which return a clean error here unless handled by the caller's serial executor.
pub async fn execute_single_kernel_decision(
    dec: TirDispatchDecision,
    tier0: Arc<Tier0Engine>,
    worker_client: Option<Arc<TirWorkerClient>>,
    per_call_timeout: Duration,
) -> PassOutcome {
    let t0 = Instant::now();
    let timeout = if per_call_timeout.is_zero() {
        DEFAULT_WORKER_TIMEOUT
    } else {
        per_call_timeout
    };

    // Bounded call identity from the decision's ACTUAL arguments, computed before
    // the match consumes `dec`; carried on the outcome so repeat-failure detection can
    // distinguish changed inputs that fail with an identical generic error.
    let call_identity = bounded_call_identity(&dec);
    let (tool_name, summary, output, is_tier0, is_error) = match dec {
        TirDispatchDecision::InterceptTier0 {
            tool_name,
            arguments,
            summary,
        } => {
            let fut = tier0.execute(&tool_name, &arguments);
            match tokio::time::timeout(timeout, fut).await {
                Ok(res) => (tool_name, summary, res.output, true, !res.ok),
                Err(_) => (
                    tool_name.clone(),
                    summary,
                    format!(
                        "ERROR: TIR call '{tool_name}' timed out after {:.2}s",
                        timeout.as_secs_f64()
                    ),
                    true,
                    true,
                ),
            }
        }
        TirDispatchDecision::InterceptTier1 {
            tool_name,
            worker_method,
            worker_params,
            summary,
        } => {
            let (out, err) = if let Some(wc) = worker_client {
                match wc
                    .call_with_timeout(&worker_method, worker_params, timeout)
                    .await
                {
                    Ok(r) => (r.output, !r.ok),
                    Err(e) => (format!("ERROR: tir_worker: {e}"), true),
                }
            } else {
                ("ERROR: tir_worker socket not configured".to_string(), true)
            };
            (tool_name, summary, out, false, err)
        }
        TirDispatchDecision::InterceptTier1Calc {
            tool_name,
            code,
            summary,
        } => {
            let args = json!({ "code": code });
            let fut = tier0.execute("python_calc", &args);
            match tokio::time::timeout(timeout, fut).await {
                Ok(res) => (tool_name, summary, res.output, false, !res.ok),
                Err(_) => (
                    tool_name.clone(),
                    summary,
                    format!(
                        "ERROR: TIR call '{tool_name}' timed out after {:.2}s",
                        timeout.as_secs_f64()
                    ),
                    false,
                    true,
                ),
            }
        }
        TirDispatchDecision::RefusedTier1 { tool_name, reason } => (
            tool_name,
            "refused".to_string(),
            format!("POLICY_DENIED: {reason}"),
            false,
            true,
        ),
        TirDispatchDecision::ForkThink { summary, .. } => (
            "fork_think".to_string(),
            summary,
            "ERROR: fork_think is not supported on this lane; reason step-by-step directly."
                .to_string(),
            false,
            true,
        ),
        TirDispatchDecision::MotorConsult { summary, .. } => (
            "motor_consult".to_string(),
            summary,
            "ERROR: motor_consult is unavailable on this lane.".to_string(),
            false,
            true,
        ),
        TirDispatchDecision::MotorDelegate { summary, .. } => (
            "motor_delegate".to_string(),
            summary,
            "ERROR: motor_delegate is unavailable on this lane.".to_string(),
            false,
            true,
        ),
        TirDispatchDecision::PassThroughToOuter { call, .. } => (
            call.name,
            "passthrough".to_string(),
            String::new(),
            false,
            false,
        ),
    };

    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    PassOutcome {
        tool_name,
        summary,
        output,
        latency_ms: ms,
        is_tier0,
        is_error,
        call_identity,
    }
}

/// Execute a batch of `TirDispatchDecision`s using ordered-wave concurrency, within-wave dedup
/// of identical read-only calls, individual per-call timeouts, and deterministic original-order
/// output + Modesty-compatible telemetry formatting.
pub async fn execute_tir_batch(
    decisions: Vec<TirDispatchDecision>,
    tier0: Arc<Tier0Engine>,
    worker_client: Option<Arc<TirWorkerClient>>,
    batch_id: String,
    per_call_timeout: Duration,
) -> TirBatchExecution {
    let t_batch = Instant::now();
    let total = decisions.len();
    let waves = plan_tir_batch_waves(&decisions);
    let mut slots: Vec<Option<BatchCallResult>> = vec![None; total];
    let mut parallel_count = 0usize;
    let mut serialized_count = 0usize;
    let mut deduped_count = 0usize;

    // Move decisions into Option slots so each wave can take ownership cleanly.
    let mut dec_slots: Vec<Option<TirDispatchDecision>> =
        decisions.into_iter().map(Some).collect();

    for wave in waves {
        match wave {
            TirBatchWave::Serial(idx) => {
                let dec = dec_slots[idx].take().expect("decision slot");
                let outcome = execute_single_kernel_decision(
                    dec,
                    Arc::clone(&tier0),
                    worker_client.clone(),
                    per_call_timeout,
                )
                .await;
                serialized_count += 1;
                slots[idx] = Some(BatchCallResult {
                    batch_id: batch_id.clone(),
                    batch_index: idx,
                    call_id: format!("{batch_id}-{idx}"),
                    execution_mode: BatchExecMode::Serialized,
                    deduped: false,
                    outcome,
                });
            }
            TirBatchWave::Parallel(indices) => {
                let wave_is_parallel = indices.len() >= 2;
                let mode = if wave_is_parallel {
                    BatchExecMode::Parallel
                } else {
                    BatchExecMode::Serialized
                };

                // Deduplicate identical read-only calls within this parallel wave:
                // execute the first occurrence (leader) once and fan out to duplicates.
                let mut key_to_leader: HashMap<String, usize> = HashMap::new();
                let mut leaders: Vec<(usize, TirDispatchDecision)> = Vec::new();
                // Map leader_idx -> list of (dup_slot_idx, orig_tool_name, orig_summary)
                let mut followers: HashMap<usize, Vec<(usize, String, String)>> = HashMap::new();

                for idx in indices {
                    let dec = dec_slots[idx].take().expect("decision slot");
                    if let Some(key) = canonical_dedup_key(&dec) {
                        if let Some(&leader_idx) = key_to_leader.get(&key) {
                            let (tname, tsum) = decision_name_and_summary(&dec);
                            followers
                                .entry(leader_idx)
                                .or_default()
                                .push((idx, tname, tsum));
                            deduped_count += 1;
                            continue;
                        }
                        key_to_leader.insert(key, idx);
                    }
                    leaders.push((idx, dec));
                }

                // Execute all unique leaders concurrently via JoinSet (per-call timeout isolated).
                let leader_meta: Vec<(usize, String, String, bool, Option<String>)> = leaders
                    .iter()
                    .map(|(idx, dec)| {
                        let (tool, summary) = decision_name_and_summary(dec);
                        let is_t0 = matches!(
                            dec,
                            TirDispatchDecision::InterceptTier0 { .. }
                                | TirDispatchDecision::InterceptTier1Calc { .. }
                        );
                        let identity = bounded_call_identity(dec);
                        (*idx, tool, summary, is_t0, identity)
                    })
                    .collect();
                let mut leader_outcomes: HashMap<usize, PassOutcome> =
                    HashMap::with_capacity(leaders.len());
                if leaders.len() == 1 {
                    let (idx, dec) = leaders.into_iter().next().unwrap();
                    let out = execute_single_kernel_decision(
                        dec,
                        Arc::clone(&tier0),
                        worker_client.clone(),
                        per_call_timeout,
                    )
                    .await;
                    leader_outcomes.insert(idx, out);
                } else {
                    let mut set = JoinSet::new();
                    for (idx, dec) in leaders {
                        let t0_c = Arc::clone(&tier0);
                        let wc_c = worker_client.clone();
                        set.spawn(async move {
                            let out =
                                execute_single_kernel_decision(dec, t0_c, wc_c, per_call_timeout)
                                    .await;
                            (idx, out)
                        });
                    }
                    while let Some(joined) = set.join_next().await {
                        match joined {
                            Ok((idx, out)) => {
                                leader_outcomes.insert(idx, out);
                            }
                            Err(e) => {
                                tracing::error!(error = %e, batch_id = %batch_id, "TIR batch worker task failed");
                            }
                        }
                    }
                }
                // Guarantee 1:1 call-slot alignment even if a spawned JoinSet task panicked or aborted.
                for (leader_idx, tool_name, summary, is_tier0, call_identity) in leader_meta {
                    leader_outcomes.entry(leader_idx).or_insert_with(|| PassOutcome {
                        tool_name,
                        summary,
                        output: "ERROR: internal TIR batch task aborted".to_string(),
                        latency_ms: 0.0,
                        is_tier0,
                        is_error: true,
                        call_identity,
                    });
                }

                // Populate leader slots and fan out to duplicate slots.
                for (leader_idx, outcome) in leader_outcomes {
                    if let Some(dups) = followers.remove(&leader_idx) {
                        for (dup_idx, dup_tool, dup_summary) in dups {
                            let dup_out = PassOutcome {
                                tool_name: dup_tool,
                                summary: format!("{dup_summary} [dedup]"),
                                output: outcome.output.clone(),
                                latency_ms: 0.0,
                                is_tier0: outcome.is_tier0,
                                is_error: outcome.is_error,
                                // Dedup is keyed on the canonical argument identity, so a
                                // duplicate's call identity is the leader's by construction.
                                call_identity: outcome.call_identity.clone(),
                            };
                            if mode == BatchExecMode::Parallel {
                                parallel_count += 1;
                            } else {
                                serialized_count += 1;
                            }
                            slots[dup_idx] = Some(BatchCallResult {
                                batch_id: batch_id.clone(),
                                batch_index: dup_idx,
                                call_id: format!("{batch_id}-{dup_idx}"),
                                execution_mode: mode,
                                deduped: true,
                                outcome: dup_out,
                            });
                        }
                    }
                    if mode == BatchExecMode::Parallel {
                        parallel_count += 1;
                    } else {
                        serialized_count += 1;
                    }
                    slots[leader_idx] = Some(BatchCallResult {
                        batch_id: batch_id.clone(),
                        batch_index: leader_idx,
                        call_id: format!("{batch_id}-{leader_idx}"),
                        execution_mode: mode,
                        deduped: false,
                        outcome,
                    });
                }
            }
        }
    }

    let wall_ms = t_batch.elapsed().as_secs_f64() * 1000.0;
    let entries: Vec<BatchCallResult> = slots.into_iter().flatten().collect();
    let sum_call_ms: f64 = entries.iter().map(|e| e.outcome.latency_ms).sum();
    let failed_count = entries.iter().filter(|e| e.outcome.is_error).count();

    let telemetry_block = build_batch_telemetry_block(
        &batch_id,
        &entries,
        parallel_count,
        serialized_count,
        wall_ms,
    );

    let journal_entry = TirBatchJournalEntry {
        batch_id: batch_id.clone(),
        total_calls: entries.len(),
        parallel_count,
        serialized_count,
        deduped_count,
        wall_ms,
        sum_call_ms,
        failed_count,
        calls: entries
            .iter()
            .map(|e| TirBatchJournalCall {
                index: e.batch_index,
                call_id: e.call_id.clone(),
                tool_name: e.outcome.tool_name.clone(),
                execution_mode: e.execution_mode,
                deduped: e.deduped,
                latency_ms: e.outcome.latency_ms,
                is_error: e.outcome.is_error,
            })
            .collect(),
    };

    if entries.len() >= 2 {
        tracing::info!(
            batch_id = %journal_entry.batch_id,
            total_calls = journal_entry.total_calls,
            parallel = journal_entry.parallel_count,
            serialized = journal_entry.serialized_count,
            deduped = journal_entry.deduped_count,
            wall_ms = format_args!("{:.2}", journal_entry.wall_ms),
            sum_call_ms = format_args!("{:.2}", journal_entry.sum_call_ms),
            failed = journal_entry.failed_count,
            "TIR parallel batch completed"
        );
    }

    TirBatchExecution {
        batch_id,
        entries,
        wall_ms,
        sum_call_ms,
        parallel_count,
        serialized_count,
        deduped_count,
        telemetry_block,
        journal_entry,
    }
}

/// Build Modesty-compatible inline SSE telemetry for an executed TIR batch.
/// - Single-call batches emit the exact legacy `[tir:<tool>] ...` / `[<tool>] ...` marker.
/// - Multi-call batches (2+ calls) emit the Modesty MOD-76 wire contract:
///   `[tir:batch:<id> count=<N> parallel=<P> serialized=<S> wall=<W>ms]`
///   followed by one per-call line in original call order.
pub fn build_batch_telemetry_block(
    batch_id: &str,
    entries: &[BatchCallResult],
    parallel_count: usize,
    serialized_count: usize,
    wall_ms: f64,
) -> String {
    if entries.len() == 1 {
        let e = &entries[0];
        return format_hop_marker(
            &e.outcome.tool_name,
            &e.outcome.summary,
            &e.outcome.output,
            e.outcome.latency_ms,
            e.outcome.is_tier0,
        );
    }
    let mut out = format_batch_header_marker(
        batch_id,
        entries.len(),
        parallel_count,
        serialized_count,
        wall_ms,
    );
    for e in entries {
        out.push_str(&format_batch_hop_marker(
            &e.outcome.tool_name,
            batch_id,
            e.batch_index,
            &e.call_id,
            e.execution_mode.as_str(),
            &e.outcome.summary,
            &e.outcome.output,
            e.outcome.latency_ms,
            e.outcome.is_tier0,
        ));
    }
    out
}

pub fn decision_name_and_summary(dec: &TirDispatchDecision) -> (String, String) {
    match dec {
        TirDispatchDecision::InterceptTier0 {
            tool_name, summary, ..
        }
        | TirDispatchDecision::InterceptTier1 {
            tool_name, summary, ..
        }
        | TirDispatchDecision::InterceptTier1Calc {
            tool_name, summary, ..
        } => (tool_name.clone(), summary.clone()),
        TirDispatchDecision::RefusedTier1 { tool_name, .. } => {
            (tool_name.clone(), "refused".to_string())
        }
        TirDispatchDecision::ForkThink { summary, .. } => {
            ("fork_think".to_string(), summary.clone())
        }
        TirDispatchDecision::MotorConsult { summary, .. } => {
            ("motor_consult".to_string(), summary.clone())
        }
        TirDispatchDecision::MotorDelegate { summary, .. } => {
            ("motor_delegate".to_string(), summary.clone())
        }
        TirDispatchDecision::PassThroughToOuter { call, .. } => {
            (call.name.clone(), "passthrough".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fsm::{
        Inkling2StreamEvent, Inkling2StreamParser, KvAction, TirMode, TirSessionConfig,
        TirSessionFsm, TAG_CONTENT_TOOL_BATCH, TAG_END_MESSAGE, TAG_MESSAGE_MODEL,
    };
    use crate::worker_client::TirWorkerConfig;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixListener;

    fn temp_sock_path(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = if cfg!(target_os = "macos") {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let short_tag: String = tag.chars().take(10).collect();
        base.join(format!("btir-{short_tag}-{}-{n}.sock", nanos % 1_000_000))
    }

    /// Spawn a concurrent mock Unix-socket `tir_worker` that handles each accepted connection
    /// in its own Tokio task (mirroring `tir_worker.py`'s multi-threaded `TirUnixServer`).
    async fn spawn_concurrent_mock_worker<F>(sock: PathBuf, handler: F) -> Arc<TirWorkerClient>
    where
        F: Fn(String, Value) -> (bool, String, u64) + Send + Sync + 'static,
    {
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).expect("bind mock worker socket");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let handler = Arc::new(handler);
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let h = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    loop {
                        line.clear();
                        match reader.read_line(&mut line).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => {
                                let req: Value =
                                    serde_json::from_str(line.trim()).unwrap_or_else(|_| json!({}));
                                let method = req["method"].as_str().unwrap_or("").to_string();
                                let params = req["params"].clone();
                                let (ok, out, delay_ms) = h(method, params);
                                if delay_ms > 0 {
                                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                                }
                                let resp = if ok {
                                    json!({"ok": true, "output": out, "ms": delay_ms as f64})
                                } else {
                                    json!({"ok": false, "error": out, "ms": delay_ms as f64})
                                };
                                let mut bytes = serde_json::to_vec(&resp).unwrap();
                                bytes.push(b'\n');
                                if reader.get_mut().write_all(&bytes).await.is_err() {
                                    break;
                                }
                                let _ = reader.get_mut().flush().await;
                            }
                        }
                    }
                });
            }
        });
        Arc::new(TirWorkerClient::new(
            TirWorkerConfig::new(sock).with_max_pool_size(8),
        ))
    }

    #[test]
    fn wave_planner_splits_readonly_prefix_and_serializes_writes_and_shell() {
        let decs = vec![
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"op": "read_lines", "path": "a.rs"}),
                summary: "read a.rs".into(),
            },
            TirDispatchDecision::InterceptTier0 {
                tool_name: "ctx_grep".into(),
                arguments: json!({"pattern": "foo"}),
                summary: "grep foo".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "sandbox_patch".into(),
                worker_method: "sandbox_patch".into(),
                worker_params: json!({"file_path": "a.rs", "old_text": "x", "new_text": "y"}),
                summary: "patch a.rs".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "sandbox_patch".into(),
                worker_method: "sandbox_patch".into(),
                worker_params: json!({"file_path": "a.rs", "old_text": "y", "new_text": "z"}),
                summary: "patch2 a.rs".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"op": "read_lines", "path": "a.rs"}),
                summary: "read a.rs after patch".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "sandbox_shell".into(),
                worker_method: "sandbox_shell".into(),
                worker_params: json!({"cmd": "pytest"}),
                summary: "shell pytest".into(),
            },
        ];

        assert_eq!(
            plan_tir_batch_waves(&decs),
            vec![
                TirBatchWave::Parallel(vec![0, 1]),
                TirBatchWave::Serial(2),
                TirBatchWave::Serial(3),
                TirBatchWave::Parallel(vec![4]),
                TirBatchWave::Serial(5),
            ]
        );
    }

    #[test]
    fn inkling2_batch_parser_handles_valid_capped_and_malformed_batches() {
        let mut p = Inkling2StreamParser::new();
        let payload = format!(
            "{TAG_MESSAGE_MODEL}{TAG_CONTENT_TOOL_BATCH}[{{\"name\":\"fs_inspect\",\"args\":{{\"op\":\"ls\"}}}},{{\"name\":\"read_file\",\"args\":{{\"path\":\"a.rs\"}}}},{{\"name\":\"read_file\",\"args\":{{\"path\":\"b.rs\"}}}}]{TAG_END_MESSAGE}"
        );
        // Feed 3 bytes at a time to test arbitrary chunk boundaries.
        let mut events = Vec::new();
        for chunk in payload.as_bytes().chunks(3) {
            events.extend(p.feed(std::str::from_utf8(chunk).unwrap()));
        }
        events.extend(p.finish());
        let calls: Vec<&ToolCall> = events
            .iter()
            .filter_map(|e| match e {
                Inkling2StreamEvent::ToolCall(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "fs_inspect");
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[2].name, "read_file");

        // Cap enforcement: parse_tool_batch_json respects max_batch_size.
        let capped = parse_tool_batch_json(
            r#"[{"name":"a","args":{}},{"name":"b","args":{}},{"name":"c","args":{}}]"#,
            2,
        )
        .unwrap();
        assert_eq!(capped.len(), 2);

        // Malformed batch JSON must return None cleanly, never crash or leak.
        assert!(parse_tool_batch_json("{not valid json", 8).is_none());
        assert!(parse_tool_batch_json("[]", 8).is_none());
        let mut p2 = Inkling2StreamParser::new();
        let malformed = format!("{TAG_MESSAGE_MODEL}{TAG_CONTENT_TOOL_BATCH}[broken{{json{TAG_END_MESSAGE}");
        let mut evs2 = p2.feed(&malformed);
        evs2.extend(p2.finish());
        assert!(evs2.is_empty(), "malformed batch must drop cleanly without leaking");
    }

    #[tokio::test]
    async fn parallel_batch_runs_concurrently_preserves_call_order_and_dedups() {
        let sock = temp_sock_path("conc-dedup");
        let rpc_calls = Arc::new(AtomicUsize::new(0));
        let rpc_calls_bg = Arc::clone(&rpc_calls);

        let wc = spawn_concurrent_mock_worker(sock.clone(), move |_method, params| {
            rpc_calls_bg.fetch_add(1, Ordering::SeqCst);
            let path = params["path"].as_str().unwrap_or("");
            match path {
                "slow.rs" => (true, "CONTENT-SLOW".into(), 110),
                "mid.rs" => (true, "CONTENT-MID".into(), 55),
                "fast.rs" => (true, "CONTENT-FAST".into(), 15),
                _ => (false, format!("missing: {path}"), 20),
            }
        })
        .await;

        let tier0 = Arc::new(Tier0Engine::new(String::new()));
        // 4 calls: slow, mid, fast, AND an identical duplicate of mid with reordered JSON keys!
        let decisions = vec![
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"op": "read_lines", "path": "slow.rs"}),
                summary: "read slow.rs".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"op": "read_lines", "path": "mid.rs"}),
                summary: "read mid.rs".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"op": "read_lines", "path": "fast.rs"}),
                summary: "read fast.rs".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "mid.rs", "op": "read_lines"}),
                summary: "read mid.rs dup".into(),
            },
        ];

        let exec = execute_tir_batch(
            decisions,
            tier0,
            Some(wc),
            "b1".into(),
            Duration::from_secs(2),
        )
        .await;

        let _ = std::fs::remove_file(&sock);

        // Dedup: 4 slots, but only 3 unique RPCs hit the worker!
        assert_eq!(rpc_calls.load(Ordering::SeqCst), 3);
        assert_eq!(exec.entries.len(), 4);
        assert_eq!(exec.deduped_count, 1);
        assert_eq!(exec.parallel_count, 4);
        assert_eq!(exec.serialized_count, 0);

        // Concurrency proof: wall time must beat sequential sum (110 + 55 + 15 = 180ms).
        assert!(
            exec.wall_ms < exec.sum_call_ms,
            "wall_ms ({:.1}) must be below sum_call_ms ({:.1})",
            exec.wall_ms,
            exec.sum_call_ms
        );
        assert!(
            exec.wall_ms < 175.0,
            "expected concurrent execution near ~110ms, got {:.1}ms",
            exec.wall_ms
        );

        // Strict original call order preserved despite inverted completion order!
        assert_eq!(exec.entries[0].outcome.output, "CONTENT-SLOW");
        assert_eq!(exec.entries[1].outcome.output, "CONTENT-MID");
        assert_eq!(exec.entries[2].outcome.output, "CONTENT-FAST");
        assert_eq!(exec.entries[3].outcome.output, "CONTENT-MID");
        assert!(exec.entries[3].deduped);

        // Telemetry matches Modesty MOD-76 wire contract.
        assert!(exec.telemetry_block.contains("[tir:batch:b1 count=4 parallel=4 serialized=0"));
        assert!(exec.telemetry_block.contains("[tir:read_file batch=b1 idx=0 call=b1-0 mode=parallel]"));
        assert!(exec.telemetry_block.contains("[tir:read_file batch=b1 idx=3 call=b1-3 mode=parallel]"));
    }

    #[tokio::test]
    async fn failure_and_timeout_isolation_preserves_siblings_and_zero_rollbacks() {
        let sock = temp_sock_path("iso-timeout");
        let wc = spawn_concurrent_mock_worker(sock.clone(), move |_method, params| {
            let path = params["path"].as_str().unwrap_or("");
            match path {
                "ok1.rs" => (true, "OK-1".into(), 15),
                "hang.rs" => (true, "TOO-LATE".into(), 400), // exceeds 90ms per-call timeout
                "bad.rs" => (false, "ENOENT: bad.rs".into(), 10),
                "ok2.rs" => (true, "OK-2".into(), 20),
                _ => (false, "unknown".into(), 5),
            }
        })
        .await;

        let tier0 = Arc::new(Tier0Engine::new(String::new()));
        let decisions = vec![
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "ok1.rs"}),
                summary: "ok1".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "hang.rs"}),
                summary: "hang".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "bad.rs"}),
                summary: "bad".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "ok2.rs"}),
                summary: "ok2".into(),
            },
        ];

        let exec = execute_tir_batch(
            decisions,
            tier0,
            Some(wc),
            "b2".into(),
            Duration::from_millis(90),
        )
        .await;
        let _ = std::fs::remove_file(&sock);

        // One timed-out call must NOT hang the whole batch past its per-call timeout.
        assert!(exec.wall_ms < 250.0, "batch hung on slow call: {:.1}ms", exec.wall_ms);
        assert!(!exec.entries[0].outcome.is_error);
        assert_eq!(exec.entries[0].outcome.output, "OK-1");
        assert!(exec.entries[1].outcome.is_error);
        assert!(exec.entries[1].outcome.output.contains("timed out"));
        assert!(exec.entries[2].outcome.is_error);
        assert!(exec.entries[2].outcome.output.contains("ENOENT"));
        assert!(!exec.entries[3].outcome.is_error);
        assert_eq!(exec.entries[3].outcome.output, "OK-2");

        // Rollback accounting: partial failure in parallel read batch must NOT trigger KV rollback!
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            kv_rollback_enabled: true,
            rollback_min_tokens: 1,
            ..Default::default()
        });
        let kv_act = fsm.record_pass(&exec.pass_outcomes(), 128);
        assert_eq!(kv_act, crate::fsm::KvAction::None);
        assert_eq!(fsm.rollback_count(), 0);
    }

    #[tokio::test]
    async fn mixed_batch_serializes_write_with_no_concurrent_siblings() {
        let sock = temp_sock_path("mixed-serial");
        let in_flight = Arc::new(AtomicUsize::new(0));
        let write_saw_sibling = Arc::new(AtomicUsize::new(0));
        let inf_bg = Arc::clone(&in_flight);
        let ws_bg = Arc::clone(&write_saw_sibling);

        let wc = spawn_concurrent_mock_worker(sock.clone(), move |method, _params| {
            let cur = inf_bg.fetch_add(1, Ordering::SeqCst) + 1;
            if method == "sandbox_patch" && cur > 1 {
                ws_bg.fetch_add(1, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_millis(25));
            inf_bg.fetch_sub(1, Ordering::SeqCst);
            (true, format!("ok:{method}"), 0)
        })
        .await;

        let tier0 = Arc::new(Tier0Engine::new(String::new()));
        let decisions = vec![
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "a.rs"}),
                summary: "r1".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "b.rs"}),
                summary: "r2".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "sandbox_patch".into(),
                worker_method: "sandbox_patch".into(),
                worker_params: json!({"file_path": "a.rs", "old_text": "1", "new_text": "2"}),
                summary: "w1".into(),
            },
            TirDispatchDecision::InterceptTier1 {
                tool_name: "read_file".into(),
                worker_method: "fs_inspect".into(),
                worker_params: json!({"path": "a.rs"}),
                summary: "r3".into(),
            },
        ];

        let exec = execute_tir_batch(
            decisions,
            tier0,
            Some(wc),
            "b3".into(),
            Duration::from_secs(2),
        )
        .await;
        let _ = std::fs::remove_file(&sock);

        assert_eq!(
            write_saw_sibling.load(Ordering::SeqCst),
            0,
            "sandbox_patch must NEVER run concurrently with any sibling"
        );
        assert_eq!(exec.entries[0].execution_mode, BatchExecMode::Parallel);
        assert_eq!(exec.entries[1].execution_mode, BatchExecMode::Parallel);
        assert_eq!(exec.entries[2].execution_mode, BatchExecMode::Serialized);
        assert_eq!(exec.entries[3].execution_mode, BatchExecMode::Serialized);
    }

    #[tokio::test]
    async fn planted_fixture_parallel_batch_beats_sequential_baseline() {
        let sock = temp_sock_path("planted-fixture");
        let dir = std::env::temp_dir().join(format!(
            "barbatos-planted-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let files = [
            ("alpha.txt", "KEY_ALPHA=101"),
            ("beta.txt", "KEY_BETA=202"),
            ("gamma.txt", "KEY_GAMMA=303"),
            ("delta.txt", "KEY_DELTA=404"),
        ];
        for (name, body) in &files {
            std::fs::write(dir.join(name), body).unwrap();
        }

        let dir_bg = dir.clone();
        let wc = spawn_concurrent_mock_worker(sock.clone(), move |_method, params| {
            let p = params["path"].as_str().unwrap_or("");
            let content = std::fs::read_to_string(dir_bg.join(p)).unwrap_or_default();
            // Simulate realistic per-call worker + filesystem latency (30ms).
            (true, content, 30)
        })
        .await;

        let make_decs = || -> Vec<TirDispatchDecision> {
            files
                .iter()
                .map(|(name, _)| TirDispatchDecision::InterceptTier1 {
                    tool_name: "read_file".into(),
                    worker_method: "fs_inspect".into(),
                    worker_params: json!({"op": "read_lines", "path": name}),
                    summary: format!("read {name}"),
                })
                .collect()
        };

        let tier0 = Arc::new(Tier0Engine::new(String::new()));

        // Sequential baseline: 4 separate 1-call hops.
        let t_seq = Instant::now();
        for (i, dec) in make_decs().into_iter().enumerate() {
            let _ = execute_tir_batch(
                vec![dec],
                Arc::clone(&tier0),
                Some(Arc::clone(&wc)),
                format!("seq{i}"),
                Duration::from_secs(2),
            )
            .await;
        }
        let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;

        // Parallel batch: all 4 in one TIR step under one batch_id.
        let par = execute_tir_batch(
            make_decs(),
            tier0,
            Some(wc),
            "b1".into(),
            Duration::from_secs(2),
        )
        .await;

        let _ = std::fs::remove_file(&sock);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(par.entries.len(), 4);
        assert_eq!(par.entries[0].outcome.output, "KEY_ALPHA=101");
        assert_eq!(par.entries[1].outcome.output, "KEY_BETA=202");
        assert_eq!(par.entries[2].outcome.output, "KEY_GAMMA=303");
        assert_eq!(par.entries[3].outcome.output, "KEY_DELTA=404");
        assert_eq!(par.journal_entry.batch_id, "b1");
        assert_eq!(par.journal_entry.parallel_count, 4);
        assert_eq!(par.journal_entry.failed_count, 0);
        assert!(
            par.wall_ms < seq_ms * 0.6,
            "parallel batch ({:.1}ms) must beat sequential baseline ({:.1}ms)",
            par.wall_ms,
            seq_ms
        );
    }

    /// Live-path composition test: `TirSessionFsm::decide` -> `execute_tir_batch` ->
    /// `pass_outcomes` -> `record_pass`, exactly as `runtime.rs` and the Qwen4 TIR runner wire
    /// it. The mock worker returns the SAME generic error for every path, so the only
    /// difference between the negative-control calls is their ACTUAL arguments: changed
    /// inputs must never be claimed as an identical repeat (no false "do not retry this
    /// exact call" advice), while the same call repeated must still escalate at the cap.
    #[tokio::test]
    async fn live_path_repeat_failure_requires_identical_call_identity_not_error_text() {
        let mut qwen = TirSessionFsm::new(TirSessionConfig::default());
        let sock = temp_sock_path("repeat-identity");
        let wc = spawn_concurrent_mock_worker(sock.clone(), |_method, _params| {
            (false, "ERROR: permission denied".to_string(), 1)
        })
        .await;
        let tier0 = Arc::new(Tier0Engine::new(String::new()));
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            kv_rollback_enabled: true,
            rollback_min_tokens: 1,
            // Six rollbacks are exercised below (3 negative-control + 3
            // positive-control passes); the default budget of 4 would starve the
            // positive control before it reaches the escalation cap.
            max_rollbacks: 8,
            ..Default::default()
        });
        let call = |path: &str| ToolCall {
            name: "fs_inspect".to_string(),
            arguments: json!({"op": "read_lines", "path": path}),
            raw_payload: String::new(),
        };

        // Negative control: three DIFFERENT inputs failing with an IDENTICAL generic
        // error must never be claimed as a repeat — the repeat streak stays 0 and the
        // tombstone never escalates, so no false "do not retry this exact call" advice
        // is emitted for changed inputs.
        for (i, path) in ["/nope-a", "/nope-b", "/nope-c"].iter().enumerate() {
            let dec = fsm.decide(&call(path));
            let exec = execute_tir_batch(
                vec![dec],
                Arc::clone(&tier0),
                Some(Arc::clone(&wc)),
                format!("b-neg-{i}"),
                Duration::from_secs(2),
            )
            .await;
            let outcomes = exec.pass_outcomes();
            assert!(
                outcomes[0].call_identity.is_some(),
                "live dispatch path must carry bounded call identity from actual args"
            );
            assert!(outcomes[0].output.contains("permission denied"));
            assert_eq!(exec.record_qwen4_batch(&mut qwen), exec.format_qwen4_injection());
            match fsm.record_pass(&outcomes, 64) {
                KvAction::Rollback { tombstone_block, .. } => {
                    assert!(tombstone_block.contains("Previous attempt"));
                    assert!(
                        !tombstone_block.contains("REPEATED FAILURE"),
                        "changed inputs with an identical generic error must not escalate"
                    );
                }
                other => panic!("expected rollback, got {other:?}"),
            }
            assert_eq!(fsm.repeat_failure_streak(), 0);
        }
        let _ = std::fs::remove_file(&sock);

        // Positive control: the SAME call (same actual arguments) repeated must still
        // escalate at the cap with the explicit directive.
        for i in 0..3 {
            let dec = fsm.decide(&call("/nope-a"));
            let exec = execute_tir_batch(
                vec![dec],
                Arc::clone(&tier0),
                Some(Arc::clone(&wc)),
                format!("b-pos-{i}"),
                Duration::from_secs(2),
            )
            .await;
            let body = exec.record_qwen4_batch(&mut qwen);
            assert!(body.starts_with(&exec.format_qwen4_injection()));
            assert_eq!(body.contains("Same failure three times"), i == 2);
            if i == 2 {
                assert_eq!(exec.record_qwen4_batch(&mut qwen), exec.format_qwen4_injection());
            }
            let outcomes = exec.pass_outcomes();
            match fsm.record_pass(&outcomes, 64) {
                KvAction::Rollback { tombstone_block, .. } => {
                    if i == 2 {
                        assert!(tombstone_block.contains("REPEATED FAILURE (3 identical failures in a row)"));
                        assert!(tombstone_block.contains("Do not retry this exact call"));
                    } else {
                        assert!(!tombstone_block.contains("REPEATED FAILURE"));
                    }
                }
                other => panic!("expected rollback, got {other:?}"),
            }
        }
        assert_eq!(fsm.repeat_failure_streak(), 2);
    }

    /// Live-path denial preservation: `decide()` under the readonly X-Barbatos-Tir-Policy
    /// refuses mutating calls before dispatch; the RefusedTier1 outcome carries bounded
    /// call identity from the ACTUAL tool + reason, so repeated denials of the SAME call
    /// escalate while a DIFFERENT mutating tool is never conflated with them.
    #[tokio::test]
    async fn live_path_repeated_identical_denials_escalate_but_different_tools_do_not() {
        let tier0 = Arc::new(Tier0Engine::new(String::new()));
        let mut fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            readonly_only: true,
            kv_rollback_enabled: true,
            rollback_min_tokens: 1,
            max_rollbacks: 8,
            ..Default::default()
        });
        let call = |name: &str| ToolCall {
            name: name.to_string(),
            arguments: json!({"path": "/tmp/x.py"}),
            raw_payload: String::new(),
        };
        // Three identical sandbox_patch denials -> escalation at the cap.
        for i in 0..3 {
            let dec = fsm.decide(&call("sandbox_patch"));
            let exec = execute_tir_batch(
                vec![dec],
                Arc::clone(&tier0),
                None,
                format!("b-deny-{i}"),
                Duration::from_secs(2),
            )
            .await;
            let outcomes = exec.pass_outcomes();
            assert!(outcomes[0].call_identity.is_some());
            assert!(outcomes[0].output.contains("POLICY_DENIED"));
            match fsm.record_pass(&outcomes, 64) {
                KvAction::Rollback { tombstone_block, .. } => {
                    if i == 2 {
                        assert!(tombstone_block.contains("REPEATED FAILURE (3 identical failures in a row)"));
                    } else {
                        assert!(!tombstone_block.contains("REPEATED FAILURE"));
                    }
                }
                other => panic!("expected rollback, got {other:?}"),
            }
        }
        assert_eq!(fsm.repeat_failure_streak(), 2);
        // A DIFFERENT tool denied by its own reason must not be conflated with the first
        // tool's repeats: the repeat streak resets. (motor_consult with no query is
        // refused before dispatch and is NOT in the sandbox_test/sandbox_shell rollback
        // exclusion list, so its denial still rolls back.)
        let dec = fsm.decide(&call("motor_consult"));
        let exec = execute_tir_batch(
            vec![dec],
            Arc::clone(&tier0),
            None,
            "b-deny-other".to_string(),
            Duration::from_secs(2),
        )
        .await;
        match fsm.record_pass(&exec.pass_outcomes(), 64) {
            KvAction::Rollback { tombstone_block, .. } => {
                assert!(tombstone_block.contains("POLICY_DENIED"));
                assert!(!tombstone_block.contains("REPEATED FAILURE"));
            }
            other => panic!("expected rollback, got {other:?}"),
        }
        assert_eq!(fsm.repeat_failure_streak(), 0);
    }
}
