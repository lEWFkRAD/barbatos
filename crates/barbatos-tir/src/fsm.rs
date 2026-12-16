//! Native In-Loop Tool-Integrated Reasoning (TIR) Finite-State Machine.
//!
//! Responsibilities:
//! - Tool-call trigger detection for `<|content_tool_call|>...<|end_message|>` stamps.
//! - Dispatch routing per tool call: `InterceptTier0`, `InterceptTier1`, `InterceptTier1Calc`,
//!   `ForkThink(tasks)`, `RefusedTier1`, or `PassThroughToOuter`.
//! - Hop history tracking, failure-streak detection, automatic KV rollback (`min_tokens_burned: 32`,
//!   excluding `sandbox_test` and `sandbox_shell`), and deep-turn KV folding (`>= 4` hops AND
//!   older hops `>= 1200` tokens).
//! - Modesty-compatible inline SSE telemetry formatting matching `TirEventParser` in `modesty-core`.

use std::collections::HashSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::batch::{default_max_batch_size, TirBatchJournalEntry};
use crate::security::{
    build_cua_inspect_params, classify_readonly_terminal, classify_readonly_terminal_chain,
    is_denied_sensitive_path, is_denied_sensitive_path_in_cwd, is_readonly_execute_code,
};
use crate::tier0::extract_calc_arg;
use crate::worker_client::DEFAULT_WORKER_TIMEOUT;

/// Structural special tokens recognized by the TIR wire helpers.
pub const TAG_CONTENT_TOOL_CALL: &str = "<|content_tool_call|>";
pub const TAG_CONTENT_TOOL_BATCH: &str = "<|content_tool_batch|>";
pub const TAG_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TAG_CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const TAG_CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const TAG_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const TAG_CONTENT_THOUGHT_LEGACY: &str = "<|content_thought|>";
pub const TAG_MESSAGE_MODEL: &str = "<|message_model|>";
pub const TAG_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const TAG_CONTENT_TEXT: &str = "<|content_text|>";
pub const TAG_END_MESSAGE: &str = "<|end_message|>";
pub const TAG_END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// Tier-0 stateless/public tool names.
pub const TIER0_TOOL_NAMES: &[&str] = &[
    "python_calc",
    "calc",
    "ctx_grep",
    "ctx_lines",
    "ctx_info",
];

/// Tier-1 host-local native kernel syscalls.
pub const TIER1_KERNEL_NAMES: &[&str] = &[
    "fs_inspect",
    "kb_recall",
    "sys_probe",
    "cua_inspect",
    "fork_think",
    "sandbox_patch",
    "sandbox_test",
    "sandbox_diff",
    "sandbox_shell",
];

/// Subset of Tier-1 kernel syscalls that mutate state or execute arbitrary code;
/// refused when `TirSessionConfig::readonly_only` is set (`X-Barbatos-Tir-Policy: readonly`).
pub const TIER1_MUTATING_NAMES: &[&str] = &[
    "sandbox_patch",
    "sandbox_test",
    "sandbox_shell",
];

/// Outer harness (Hermes/Modesty) tools eligible for transparent strictly-read-only interception.
pub const INTERCEPT_CANDIDATE_TOOLS: &[&str] = &[
    "read_file",
    "search_files",
    "skill_view",
    "skills_list",
    "session_search",
    "hindsight_recall",
    "memory",
    "terminal",
    "execute_code",
];

/// TIR operating mode for a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TirMode {
    #[default]
    Off,
    Kernel,
    Intercept,
    Both,
    KernelMerge,
}

impl TirMode {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "0" => Some(Self::Off),
            "kernel" => Some(Self::Kernel),
            "intercept" => Some(Self::Intercept),
            "both" => Some(Self::Both),
            "kernel_merge" | "kernel-merge" => Some(Self::KernelMerge),
            _ => None,
        }
    }

    pub fn kernel_enabled(self) -> bool {
        matches!(self, Self::Kernel | Self::Both | Self::KernelMerge)
    }

    pub fn intercept_enabled(self) -> bool {
        matches!(self, Self::Intercept | Self::Both | Self::KernelMerge)
    }
}

/// Parsed tool call extracted from the model's generated stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    pub raw_payload: String,
}

/// Dispatch decision emitted by `TirSessionFsm` for a single tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TirDispatchDecision {
    InterceptTier0 {
        tool_name: String,
        arguments: Value,
        summary: String,
    },
    InterceptTier1 {
        tool_name: String,
        worker_method: String,
        worker_params: Value,
        summary: String,
    },
    InterceptTier1Calc {
        tool_name: String,
        code: String,
        summary: String,
    },
    ForkThink {
        tasks: Vec<String>,
        max_tokens: usize,
        summary: String,
    },
    /// Prompt-injected / unauthorized Tier-1 kernel syscall — refused before dispatch.
    RefusedTier1 {
        tool_name: String,
        reason: String,
    },
    /// Mutating tool call, unknown outer tool, or unauthorized caller — pass straight to Modesty.
    PassThroughToOuter {
        call: ToolCall,
        reason: String,
    },
}

/// KV cache maintenance action triggered by the FSM after recording a TIR pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvAction {
    None,
    Rollback {
        min_tokens_burned: usize,
        tokens_reclaimed: usize,
        tool_name: String,
        rollback_index: usize,
        tombstone_block: String,
        telemetry_marker: String,
    },
    Fold {
        hops_compressed: usize,
        older_tokens: usize,
        digest_tokens: usize,
        tokens_saved: usize,
        digest_block: String,
        telemetry_marker: String,
    },
}

/// Result of a single executed tool call within a TIR pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassOutcome {
    pub tool_name: String,
    pub summary: String,
    pub output: String,
    pub latency_ms: f64,
    pub is_tier0: bool,
    pub is_error: bool,
}

impl PassOutcome {
    pub fn failed(&self) -> bool {
        self.is_error
    }
}

/// Recorded hop entry in the session's TIR hop history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HopRecord {
    pub hop_index: usize,
    pub tool_names: Vec<String>,
    pub summary: String,
    pub output_preview: String,
    pub tokens_burned: usize,
    pub all_failed: bool,
    pub latency_ms: f64,
    pub was_rollback: bool,
}

/// Configuration for `TirSessionFsm`.
/// Read configurable per-branch `fork_think` token ceiling from `BARBATOS_FORK_MAX_TOKENS`
/// (default 2048, clamped 128..=16384).
pub fn default_max_fork_tokens() -> usize {
    std::env::var("BARBATOS_FORK_MAX_TOKENS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(128, 16_384))
        .unwrap_or(2048)
}

#[derive(Debug, Clone)]
pub struct TirSessionConfig {
    pub mode: TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    pub client_tool_names: HashSet<String>,
    pub calc_enabled: bool,
    pub kv_rollback_enabled: bool,
    pub kv_fold_enabled: bool,
    pub rollback_min_tokens: usize,
    pub max_rollbacks: usize,
    pub fold_min_hops: usize,
    pub fold_min_older_tokens: usize,
    pub fold_keep_recent_hops: usize,
    pub max_folds: usize,
    pub max_fork_tasks: usize,
    pub max_fork_tokens: usize,
    pub fork_enabled: bool,
    pub fork_depth: usize,
    /// Inter-motor call depth (0 = external driver; >=1 = callee inside bipartite depth-1 DAG -> blocks nested peer calls!).
    pub call_depth: u8,
    pub max_tir_calls: usize,
    /// When true (`X-Barbatos-Tir-Policy: readonly`), refuse mutating / code-exec
    /// Tier-1 syscalls (`sandbox_patch`, `sandbox_test`, `sandbox_shell`) while
    /// still permitting read-only Tier-0 and Tier-1 introspection tools.
    pub readonly_only: bool,
    /// Hard maximum number of tool calls accepted in a single parallel TIR batch (default 8).
    pub max_batch_size: usize,
    /// Individual per-call timeout applied inside a parallel TIR batch (default 2.5s).
    pub per_call_timeout: Duration,
}

impl Default for TirSessionConfig {
    fn default() -> Self {
        Self {
            mode: TirMode::Off,
            tier1_authorized: false,
            cwd: None,
            client_tool_names: HashSet::new(),
            calc_enabled: true,
            kv_rollback_enabled: true,
            kv_fold_enabled: true,
            rollback_min_tokens: 32,
            max_rollbacks: 4,
            fold_min_hops: 4,
            fold_min_older_tokens: 1200,
            fold_keep_recent_hops: 2,
            max_folds: 2,
            max_fork_tasks: 6,
            max_fork_tokens: default_max_fork_tokens(),
            fork_enabled: true,
            fork_depth: 0,
            call_depth: 0,
            max_tir_calls: 24,
            readonly_only: false,
            max_batch_size: default_max_batch_size(),
            per_call_timeout: DEFAULT_WORKER_TIMEOUT,
        }
    }
}

impl TirSessionConfig {
    pub fn kernel_enabled(&self) -> bool {
        self.tier1_authorized && self.mode.kernel_enabled()
    }

    pub fn intercept_enabled(&self) -> bool {
        self.tier1_authorized && self.mode.intercept_enabled()
    }

    pub fn fork_allowed(&self) -> bool {
        self.kernel_enabled() && self.fork_enabled && self.fork_depth < 1
    }
}

// ---------------------------------------------------------------------------
// Native In-Loop TIR Session FSM
// ---------------------------------------------------------------------------

/// Stateful per-turn TIR Finite-State Machine.
#[derive(Debug, Clone)]
pub struct TirSessionFsm {
    config: TirSessionConfig,
    hops: Vec<HopRecord>,
    total_calls: usize,
    failure_streak: usize,
    rollback_count: usize,
    fold_count: usize,
    batch_seq: usize,
    batch_journal: Vec<TirBatchJournalEntry>,
}

impl TirSessionFsm {
    pub fn new(config: TirSessionConfig) -> Self {
        Self {
            config,
            hops: Vec::new(),
            total_calls: 0,
            failure_streak: 0,
            rollback_count: 0,
            fold_count: 0,
            batch_seq: 0,
            batch_journal: Vec::new(),
        }
    }

    pub fn next_batch_id(&mut self) -> String {
        self.batch_seq += 1;
        format!("b{}", self.batch_seq)
    }

    pub fn record_batch_journal(&mut self, entry: TirBatchJournalEntry) {
        self.batch_journal.push(entry);
    }

    pub fn batch_journal(&self) -> &[TirBatchJournalEntry] {
        &self.batch_journal
    }

    pub fn max_batch_size(&self) -> usize {
        self.config
            .max_batch_size
            .clamp(1, crate::batch::HARD_MAX_BATCH_SIZE)
    }

    pub fn per_call_timeout(&self) -> Duration {
        if self.config.per_call_timeout.is_zero() {
            DEFAULT_WORKER_TIMEOUT
        } else {
            self.config.per_call_timeout
        }
    }

    pub fn config(&self) -> &TirSessionConfig {
        &self.config
    }

    pub fn hops(&self) -> &[HopRecord] {
        &self.hops
    }

    pub fn total_calls(&self) -> usize {
        self.total_calls
    }

    pub fn remaining_tir_budget(&self) -> usize {
        self.config.max_tir_calls.saturating_sub(self.total_calls)
    }

    pub fn failure_streak(&self) -> usize {
        self.failure_streak
    }

    pub fn rollback_count(&self) -> usize {
        self.rollback_count
    }

    pub fn fold_count(&self) -> usize {
        self.fold_count
    }

    pub fn calls_remaining(&self) -> usize {
        self.config.max_tir_calls.saturating_sub(self.total_calls)
    }

    /// Classify a single completed `ToolCall` into a `TirDispatchDecision`.
    pub fn decide(&self, call: &ToolCall) -> TirDispatchDecision {
        let name = call.name.as_str();
        let client_owned = self.config.client_tool_names.contains(name);
        let budget_exhausted = self.total_calls >= self.config.max_tir_calls;

        // 1. Tier-0 stateless/public calculators & context helpers (safe for remote callers)
        if self.config.calc_enabled && TIER0_TOOL_NAMES.contains(&name) && !client_owned {
            if budget_exhausted {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            let arg_preview = extract_calc_arg(&call.arguments)
                .replace('\n', "; ")
                .chars()
                .take(100)
                .collect::<String>();
            let summary = if arg_preview.is_empty() {
                format!("{name}()")
            } else {
                format!("{name}: {arg_preview}")
            };
            return TirDispatchDecision::InterceptTier0 {
                tool_name: call.name.clone(),
                arguments: call.arguments.clone(),
                summary,
            };
        }

        // 2. Tier-1 native kernel syscalls (fs_inspect, kb_recall, sys_probe, cua_inspect, fork_think, sandbox_*)
        if TIER1_KERNEL_NAMES.contains(&name) && !client_owned {
            if !self.config.kernel_enabled() {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: "Tier-1 kernel tool refused: caller is not authorized for local Tier-1 TIR"
                        .to_string(),
                };
            }
            if budget_exhausted {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            if self.config.readonly_only && TIER1_MUTATING_NAMES.contains(&name) {
                return TirDispatchDecision::RefusedTier1 {
                    tool_name: call.name.clone(),
                    reason: format!(
                        "Tier-1 mutating tool '{name}' refused under X-Barbatos-Tir-Policy: readonly"
                    ),
                };
            }
            if name == "fork_think" {
                if !self.config.fork_enabled {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "fork_think is currently disabled on this model; reason directly or use parallel read-only tools (fs_inspect, read_file, sys_probe)".to_string(),
                    };
                }
                if !self.config.fork_allowed() {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "nested fork_think is disabled inside child lanes".to_string(),
                    };
                }
                let tasks: Vec<String> = call
                    .arguments
                    .get("tasks")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .take(self.config.max_fork_tasks)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default();
                if tasks.is_empty() {
                    return TirDispatchDecision::RefusedTier1 {
                        tool_name: call.name.clone(),
                        reason: "fork_think requires a non-empty list of 'tasks' strings"
                            .to_string(),
                    };
                }
                let default_toks = 1024usize.min(self.config.max_fork_tokens.max(64));
                let max_tokens = call
                    .arguments
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .map(|v| (v as usize).clamp(64, self.config.max_fork_tokens.max(64)))
                    .unwrap_or(default_toks);
                let summary = format!("fork_think({} parallel lanes)", tasks.len());
                return TirDispatchDecision::ForkThink {
                    tasks,
                    max_tokens,
                    summary,
                };
            }

            if name == "cua_inspect" {
                let params = match build_cua_inspect_params(&call.arguments) {
                    Ok(p) => p,
                    Err(reason) => {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason,
                        };
                    }
                };
                let cua_tool = params["tool"].as_str().unwrap_or("").to_string();
                return TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "cua_inspect".to_string(),
                    worker_params: params,
                    summary: format!("cua_inspect({cua_tool})"),
                };
            }

            let mut params = call.arguments.clone();
            if !params.is_object() {
                params = json!({});
            }
            if let (Some(cwd), Some(obj)) = (self.config.cwd.as_deref(), params.as_object_mut()) {
                obj.entry("cwd".to_string())
                    .or_insert_with(|| Value::String(cwd.to_string()));
            }
            if name == "fs_inspect" {
                let effective_cwd = params
                    .get("cwd")
                    .and_then(Value::as_str)
                    .or(self.config.cwd.as_deref());
                if let Some(c) = effective_cwd {
                    if is_denied_sensitive_path(c) {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason: "fs_inspect refused: sensitive cwd is denied".to_string(),
                        };
                    }
                }
                if let Some(p) = params
                    .get("path")
                    .or_else(|| params.get("file_path"))
                    .or_else(|| params.get("target"))
                    .and_then(Value::as_str)
                {
                    if is_denied_sensitive_path_in_cwd(p, effective_cwd) {
                        return TirDispatchDecision::RefusedTier1 {
                            tool_name: call.name.clone(),
                            reason: format!("fs_inspect refused: sensitive path '{p}' is denied"),
                        };
                    }
                }
            }
            let op = params
                .get("op")
                .or_else(|| params.get("source"))
                .or_else(|| params.get("probe"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let target = params
                .get("path")
                .or_else(|| params.get("query"))
                .or_else(|| params.get("name"))
                .or_else(|| params.get("target"))
                .or_else(|| params.get("command"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let target_short: String = target.chars().take(60).collect();
            let summary = if !op.is_empty() {
                format!("{name}({op} {target_short})").trim().to_string()
            } else {
                format!("{name}({target_short})")
            };

            return TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: call.name.clone(),
                worker_params: params,
                summary,
            };
        }

        // 3. Tier-1 transparent read-only interception of outer harness tools
        //    ONLY when authorized, within budget, & intercept enabled; mutating calls ALWAYS pass through!
        if self.config.intercept_enabled() && INTERCEPT_CANDIDATE_TOOLS.contains(&name) {
            if budget_exhausted {
                return TirDispatchDecision::PassThroughToOuter {
                    call: call.clone(),
                    reason: format!(
                        "TIR call budget exhausted ({}/{})",
                        self.total_calls, self.config.max_tir_calls
                    ),
                };
            }
            if let Some(decision) =
                plan_readonly_intercept(call, self.config.cwd.as_deref())
            {
                return decision;
            }
            return TirDispatchDecision::PassThroughToOuter {
                call: call.clone(),
                reason: "mutating or non-read-only call passed through to outer harness".to_string(),
            };
        }

        TirDispatchDecision::PassThroughToOuter {
            call: call.clone(),
            reason: if !self.config.tier1_authorized {
                "unauthorized for Tier-1 interception".to_string()
            } else {
                "outer harness tool".to_string()
            },
        }
    }

    /// Like [`Self::decide`], but expands compound strictly read-only `terminal` chains
    /// (`cmd1; echo ---; cmd2` or `cd dir && cmd1 && cmd2`, up to 4 commands) into multiple
    /// parallel-eligible [`TirDispatchDecision::InterceptTier1`] decisions when all segments are
    /// provably read-only and fit within remaining TIR call budget.
    pub fn decide_many(&self, call: &ToolCall) -> Vec<TirDispatchDecision> {
        let name = call.name.trim();
        if name == "terminal" && self.config.intercept_enabled() {
            let budget_left = self.config.max_tir_calls.saturating_sub(self.total_calls);
            if budget_left > 0 {
                if let Some(args) = call.arguments.as_object() {
                    if let Some(cmd) = args.get("command").and_then(Value::as_str) {
                        let cmd_cwd = args
                            .get("workdir")
                            .or_else(|| args.get("cwd"))
                            .and_then(Value::as_str)
                            .or(self.config.cwd.as_deref());
                        if let Some(chain) = classify_readonly_terminal_chain(cmd, cmd_cwd) {
                            if chain.len() <= budget_left {
                                return chain
                                    .into_iter()
                                    .map(|(seg, rpc)| {
                                        let seg_short: String =
                                            seg.trim().chars().take(60).collect();
                                        TirDispatchDecision::InterceptTier1 {
                                            tool_name: call.name.clone(),
                                            worker_method: rpc.method,
                                            worker_params: rpc.params,
                                            summary: format!("terminal[RO]({seg_short})"),
                                        }
                                    })
                                    .collect();
                            }
                        }
                    }
                }
            }
        }
        vec![self.decide(call)]
    }

    /// Record the results of a TIR pass (1 or more tool calls executed in the same speculative hop)
    /// and determine whether KV rollback or deep-turn KV folding should be applied.
    pub fn record_pass(&mut self, outcomes: &[PassOutcome], tokens_burned: usize) -> KvAction {
        if outcomes.is_empty() {
            return KvAction::None;
        }
        self.total_calls += outcomes.len();

        let all_failed = outcomes.iter().all(PassOutcome::failed);
        if all_failed {
            self.failure_streak += 1;
        } else {
            self.failure_streak = 0;
        }

        let contains_excluded_sandbox = outcomes
            .iter()
            .any(|o| matches!(o.tool_name.as_str(), "sandbox_test" | "sandbox_shell"));

        // Automatic Live KV Rollback:
        // All calls in this pass failed, none are sandbox_test/sandbox_shell,
        // and the failed speculative branch burned >= rollback_min_tokens (default 32).
        let should_rollback = self.config.kv_rollback_enabled
            && self.rollback_count < self.config.max_rollbacks
            && all_failed
            && !contains_excluded_sandbox
            && tokens_burned >= self.config.rollback_min_tokens;

        if should_rollback {
            self.rollback_count += 1;
            let primary_tool = outcomes[0].tool_name.clone();
            let tombstone_blocks: Vec<String> = outcomes
                .iter()
                .map(|o| {
                    let err_preview: String = o.output.replace('\n', " ").chars().take(220).collect();
                    format_tool_result_block(
                        &o.tool_name,
                        &format!(
                            "[KV-ROLLBACK] Previous attempt ({}) failed: {}. Rewound {} failed tokens; try a different approach.",
                            o.summary, err_preview, tokens_burned
                        ),
                    )
                })
                .collect();
            let tombstone_block = tombstone_blocks.join("");
            let tombstone_est_tokens = estimate_tokens(&tombstone_block);
            let telemetry_marker =
                format_rollback_marker(tokens_burned, &primary_tool, self.rollback_count);

            let hop_index = self.hops.len() + 1;
            self.hops.push(HopRecord {
                hop_index,
                tool_names: outcomes.iter().map(|o| o.tool_name.clone()).collect(),
                summary: format!("rollback({primary_tool})"),
                output_preview: outcomes[0]
                    .output
                    .replace('\n', " ")
                    .chars()
                    .take(140)
                    .collect(),
                tokens_burned: tombstone_est_tokens,
                all_failed: true,
                latency_ms: outcomes.iter().map(|o| o.latency_ms).sum(),
                was_rollback: true,
            });

            return KvAction::Rollback {
                min_tokens_burned: self.config.rollback_min_tokens,
                tokens_reclaimed: tokens_burned,
                tool_name: primary_tool,
                rollback_index: self.rollback_count,
                tombstone_block,
                telemetry_marker,
            };
        }

        // Normal hop record
        let hop_summary = outcomes
            .iter()
            .map(|o| {
                let sm: String = o.summary.chars().take(45).collect();
                format!("{}:{sm}", o.tool_name)
            })
            .collect::<Vec<_>>()
            .join("; ");
        let hop_preview = outcomes
            .iter()
            .map(|o| o.output.replace('\n', " ").chars().take(140).collect::<String>())
            .collect::<Vec<_>>()
            .join("; ");
        let hop_index = self.hops.len() + 1;
        self.hops.push(HopRecord {
            hop_index,
            tool_names: outcomes.iter().map(|o| o.tool_name.clone()).collect(),
            summary: hop_summary,
            output_preview: hop_preview,
            tokens_burned,
            all_failed,
            latency_ms: outcomes.iter().map(|o| o.latency_ms).sum(),
            was_rollback: false,
        });

        // Deep-turn In-KV Context Folding:
        // >= 4 hops AND older hops (excluding most recent 2) total >= 1200 tokens.
        if self.config.kv_fold_enabled
            && self.fold_count < self.config.max_folds
            && self.hops.len() >= self.config.fold_min_hops
            && self.hops.len() > self.config.fold_keep_recent_hops
        {
            let split_at = self.hops.len() - self.config.fold_keep_recent_hops;
            let older = &self.hops[..split_at];
            let older_tokens: usize = older.iter().map(|h| h.tokens_burned).sum();

            if older_tokens >= self.config.fold_min_older_tokens {
                let fold_lines: Vec<String> = older
                    .iter()
                    .enumerate()
                    .map(|(idx, h)| format!("- Hop {} ({}): {}", idx + 1, h.summary, h.output_preview))
                    .collect();
                let hops_compressed = older.len();
                let fold_body = format!(
                    "[KV-FOLDED {} earlier TIR hops ({} tok -> compact digest); most recent {} hops kept verbatim]\n{}",
                    hops_compressed,
                    older_tokens,
                    self.config.fold_keep_recent_hops,
                    fold_lines.join("\n")
                );
                let digest_block = format_tool_result_block("tir_kv_fold", &fold_body);
                let digest_tokens = estimate_tokens(&digest_block);

                if digest_tokens + 32 < older_tokens {
                    let tokens_saved = older_tokens - digest_tokens;
                    let telemetry_marker = format_fold_marker(
                        hops_compressed,
                        older_tokens,
                        digest_tokens,
                        tokens_saved,
                    );

                    // Replace older hops with a single compact folded hop + recent verbatim hops,
                    // re-indexing `hop_index` sequentially (1, 2, 3, ...).
                    let recent = self.hops[split_at..].to_vec();
                    let mut new_hops = Vec::with_capacity(1 + recent.len());
                    new_hops.push(HopRecord {
                        hop_index: 1,
                        tool_names: vec!["tir_kv_fold".to_string()],
                        summary: format!("folded({hops_compressed} hops)"),
                        output_preview: fold_body.replace('\n', " ").chars().take(140).collect(),
                        tokens_burned: digest_tokens,
                        all_failed: false,
                        latency_ms: 0.0,
                        was_rollback: false,
                    });
                    for (idx, mut hop) in recent.into_iter().enumerate() {
                        hop.hop_index = idx + 2;
                        new_hops.push(hop);
                    }
                    self.hops = new_hops;
                    self.fold_count += 1;

                    return KvAction::Fold {
                        hops_compressed,
                        older_tokens,
                        digest_tokens,
                        tokens_saved,
                        digest_block,
                        telemetry_marker,
                    };
                }
            }
        }

        KvAction::None
    }
}

fn plan_readonly_intercept(call: &ToolCall, cwd: Option<&str>) -> Option<TirDispatchDecision> {
    let args = call.arguments.as_object()?;
    let name = call.name.as_str();

    match name {
        "read_file" => {
            let path = args
                .get("path")
                .or_else(|| args.get("file_path"))
                .or_else(|| args.get("target"))
                .and_then(Value::as_str)?;
            if is_denied_sensitive_path_in_cwd(path, cwd) {
                return None;
            }
            let offset = args
                .get("offset")
                .or_else(|| args.get("start_line"))
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .max(1);
            let limit = args.get("limit").and_then(Value::as_u64);
            let end_line = args
                .get("end_line")
                .and_then(Value::as_u64)
                .or_else(|| limit.map(|l| offset.saturating_add(l.saturating_sub(1))));
            let mut params = json!({
                "op": "read_lines",
                "path": path,
                "start_line": offset,
            });
            if let Some(end) = end_line {
                params["end_line"] = json!(end);
            }
            if let Some(c) = cwd {
                params["cwd"] = json!(c);
            }
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "fs_inspect".to_string(),
                worker_params: params,
                summary: format!("read_file({path})"),
            })
        }
        "search_files" => {
            let pattern = args
                .get("pattern")
                .or_else(|| args.get("query"))
                .and_then(Value::as_str);
            let path = args
                .get("path")
                .or_else(|| args.get("directory"))
                .and_then(Value::as_str)
                .or(cwd)
                .unwrap_or(".");
            if is_denied_sensitive_path_in_cwd(path, cwd) {
                return None;
            }
            let target_kind = args
                .get("target")
                .and_then(Value::as_str)
                .unwrap_or("content")
                .to_ascii_lowercase();
            let glob = args
                .get("glob")
                .or_else(|| args.get("file_glob"))
                .and_then(Value::as_str);

            if target_kind == "files" || (glob.is_some() && pattern.is_none()) {
                let g = glob.or(pattern).unwrap_or("*");
                let mut params = json!({ "op": "find", "path": path, "glob": g });
                if let Some(c) = cwd {
                    params["cwd"] = json!(c);
                }
                return Some(TirDispatchDecision::InterceptTier1 {
                    tool_name: call.name.clone(),
                    worker_method: "fs_inspect".to_string(),
                    worker_params: params,
                    summary: format!("search_files(find {g})"),
                });
            }
            let pat = pattern?;
            let mut params = json!({
                "op": "rg",
                "path": path,
                "pattern": pat,
                "ignore_case": args.get("ignore_case").and_then(Value::as_bool).unwrap_or(false),
            });
            if let Some(g) = glob {
                params["glob"] = json!(g);
            }
            if let Some(c) = cwd {
                params["cwd"] = json!(c);
            }
            let pat_short: String = pat.chars().take(40).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "fs_inspect".to_string(),
                worker_params: params,
                summary: format!("search_files(rg {pat_short})"),
            })
        }
        "skill_view" => {
            let sname = args
                .get("name")
                .or_else(|| args.get("skill"))
                .or_else(|| args.get("skill_name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "skills", "name": sname }),
                summary: format!("skill_view({sname})"),
            })
        }
        "skills_list" => Some(TirDispatchDecision::InterceptTier1 {
            tool_name: call.name.clone(),
            worker_method: "kb_recall".to_string(),
            worker_params: json!({ "source": "skills" }),
            summary: "skills_list()".to_string(),
        }),
        "hindsight_recall" => {
            let q = args
                .get("query")
                .or_else(|| args.get("q"))
                .or_else(|| args.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6);
            let mut params = json!({ "source": "hindsight", "query": q, "limit": limit });
            if let Some(bank) = args.get("bank").and_then(Value::as_str) {
                params["bank"] = json!(bank);
            }
            let q_short: String = q.chars().take(50).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: params,
                summary: format!("hindsight_recall({q_short})"),
            })
        }
        "session_search" => {
            let q = args
                .get("query")
                .or_else(|| args.get("q"))
                .or_else(|| args.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6);
            let q_short: String = q.chars().take(50).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "sessions", "query": q, "limit": limit }),
                summary: format!("session_search({q_short})"),
            })
        }
        "memory" => {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("read")
                .trim()
                .to_ascii_lowercase();
            // Mutations (write/add/delete/update/clear) ALWAYS pass through to Modesty!
            if !matches!(action.as_str(), "read" | "get" | "list" | "search" | "view") {
                return None;
            }
            let q = args
                .get("query")
                .or_else(|| args.get("key"))
                .or_else(|| args.get("target"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let q_short: String = q.chars().take(40).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: "kb_recall".to_string(),
                worker_params: json!({ "source": "memories", "query": q }),
                summary: format!("memory({action} {q_short})"),
            })
        }
        "terminal" => {
            let cmd = args.get("command").and_then(Value::as_str)?;
            let cmd_cwd = args
                .get("workdir")
                .or_else(|| args.get("cwd"))
                .and_then(Value::as_str)
                .or(cwd);
            let rpc = classify_readonly_terminal(cmd, cmd_cwd)?;
            let cmd_short: String = cmd.trim().chars().take(60).collect();
            Some(TirDispatchDecision::InterceptTier1 {
                tool_name: call.name.clone(),
                worker_method: rpc.method,
                worker_params: rpc.params,
                summary: format!("terminal[RO]({cmd_short})"),
            })
        }
        "execute_code" => {
            let code = args
                .get("code")
                .or_else(|| args.get("script"))
                .and_then(Value::as_str)?
                .trim();
            if code.is_empty() || !is_readonly_execute_code(code) {
                return None;
            }
            let first_line: String = code.lines().next().unwrap_or("").chars().take(60).collect();
            Some(TirDispatchDecision::InterceptTier1Calc {
                tool_name: call.name.clone(),
                code: code.to_string(),
                summary: format!("execute_code[RO]({first_line})"),
            })
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Modesty-compatible inline SSE telemetry & tool-result formatters
// ---------------------------------------------------------------------------

/// Format a tool result continuation block used for KV rollback/fold tombstones.
fn format_tool_result_block(tool_name: &str, output: &str) -> String {
    format!("{TAG_MESSAGE_TOOL}{tool_name}{TAG_CONTENT_TEXT}{output}{TAG_END_MESSAGE}")
}

/// Format an inline SSE `reasoning_content` hop marker compatible with Modesty's `TirEventParser`:
/// - Tier 0: `\n[<tool>] <summary> => <preview> (<ms>ms)\n`
/// - Tier 1: `\n[tir:<tool>] <summary> => <preview> (<ms>ms)\n`
pub fn format_hop_marker(
    tool: &str,
    summary: &str,
    output: &str,
    latency_ms: f64,
    is_tier0: bool,
) -> String {
    let clean_summary = sanitize_inline(summary, 120).replace("=>", "->");
    let clean_summary = if clean_summary.is_empty() {
        "call".to_string()
    } else {
        clean_summary
    };
    let clean_out = sanitize_inline(output, 240);
    let clean_out = if clean_out.is_empty() {
        "(no output)".to_string()
    } else {
        clean_out
    };
    let tag = if is_tier0 {
        format!("[{tool}]")
    } else {
        format!("[tir:{tool}]")
    };
    format!("\n{tag} {clean_summary} => {clean_out} ({latency_ms:.1}ms)\n")
}

/// Format an inline SSE batch header line matching Modesty's `TirEventParser` (MOD-76 wire contract):
/// `\n[tir:batch:<batch_id> count=<N> parallel=<P> serialized=<S> wall=<W>ms]\n`
pub fn format_batch_header_marker(
    batch_id: &str,
    count: usize,
    parallel: usize,
    serialized: usize,
    wall_ms: f64,
) -> String {
    format!(
        "\n[tir:batch:{batch_id} count={count} parallel={parallel} serialized={serialized} wall={wall_ms:.1}ms]\n"
    )
}

/// Format an inline SSE per-call batch hop marker matching Modesty's `TirEventParser` (MOD-76):
/// - Tier 0: `[<tool> batch=<id> idx=<I> call=<cid> mode=<m>] <summary> => <preview> (<ms>ms)\n`
/// - Tier 1: `[tir:<tool> batch=<id> idx=<I> call=<cid> mode=<m>] <summary> => <preview> (<ms>ms)\n`
#[allow(clippy::too_many_arguments)]
pub fn format_batch_hop_marker(
    tool: &str,
    batch_id: &str,
    batch_index: usize,
    call_id: &str,
    execution_mode: &str,
    summary: &str,
    output: &str,
    latency_ms: f64,
    is_tier0: bool,
) -> String {
    let clean_summary = sanitize_inline(summary, 120).replace("=>", "->");
    let clean_summary = if clean_summary.is_empty() {
        "call".to_string()
    } else {
        clean_summary
    };
    let clean_out = sanitize_inline(output, 240);
    let clean_out = if clean_out.is_empty() {
        "(no output)".to_string()
    } else {
        clean_out
    };
    let prefix = if is_tier0 {
        tool.to_string()
    } else {
        format!("tir:{tool}")
    };
    format!(
        "[{prefix} batch={batch_id} idx={batch_index} call={call_id} mode={execution_mode}] {clean_summary} => {clean_out} ({latency_ms:.1}ms)\n"
    )
}

/// Format an inline SSE KV rollback marker matching Modesty's `TirEventParser`:
/// `\n[tir:kv-rollback] reclaimed <N> failed tokens after <tool> error (rollback #<K>)\n`
pub fn format_rollback_marker(
    tokens_reclaimed: usize,
    tool: &str,
    rollback_index: usize,
) -> String {
    format!(
        "\n[tir:kv-rollback] reclaimed {tokens_reclaimed} failed tokens after {tool} error (rollback #{rollback_index})\n"
    )
}

/// Format an inline SSE KV fold marker matching Modesty's `TirEventParser`:
/// `\n[tir:kv-fold] compressed <H> older TIR hops (<older> -> <digest> tok, saved <S> tok)\n`
pub fn format_fold_marker(
    hops_compressed: usize,
    older_tokens: usize,
    digest_tokens: usize,
    tokens_saved: usize,
) -> String {
    format!(
        "\n[tir:kv-fold] compressed {hops_compressed} older TIR hops ({older_tokens} -> {digest_tokens} tok, saved {tokens_saved} tok)\n"
    )
}

fn sanitize_inline(s: &str, max_chars: usize) -> String {
    s.replace(['\r', '\n'], " ")
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

#[cfg(test)]
mod readonly_policy_tests {
    use super::*;

    #[test]
    fn readonly_policy_blocks_mutating_tier1_and_allows_readonly() {
        let fsm = TirSessionFsm::new(TirSessionConfig {
            mode: TirMode::KernelMerge,
            tier1_authorized: true,
            readonly_only: true,
            ..TirSessionConfig::default()
        });
        for blocked in ["sandbox_patch", "sandbox_shell", "sandbox_test"] {
            let call = ToolCall {
                name: blocked.into(),
                arguments: json!({"cmd": "ls"}),
                raw_payload: "{}".into(),
            };
            let dec = fsm.decide(&call);
            assert!(
                matches!(dec, TirDispatchDecision::RefusedTier1 { .. }),
                "{blocked} should be refused in readonly mode, got {dec:?}"
            );
        }
        // Read-only Tier-1 and Tier-0 tools still pass.
        let ro_call = ToolCall {
            name: "fs_inspect".into(),
            arguments: json!({"op": "list", "path": "."}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            fsm.decide(&ro_call),
            TirDispatchDecision::InterceptTier1 { .. }
        ));
        let fork_call = ToolCall {
            name: "fork_think".into(),
            arguments: json!({"tasks": ["option A", "option B"]}),
            raw_payload: "{}".into(),
        };
        assert!(matches!(
            fsm.decide(&fork_call),
            TirDispatchDecision::ForkThink { .. }
        ));
    }
}
