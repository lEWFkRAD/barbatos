//! Qwen4 Tool-Integrated Reasoning (TIR) runner, `fork_think` branch executor, and XML/JSON tool parsers.

use std::sync::Arc;

use anyhow::{bail, Result};

use super::loop_guard::decode_utf8_incremental;
use super::runtime::Qwen4PeerRuntime;
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu};

/// Whether `fork_think` is enabled for Qwen4 turns (`BARBATOS_QWEN4_FORK_THINK=1|true|on`).
/// Defaults to `false` to prevent ungrounded child-branch hallucinations.
pub fn qwen4_fork_think_enabled() -> bool {
    super::runtime_config::fork_think_from_env()
}

/// Per-request TIR configuration for Qwen4 (Tier-0 + Tier-1 kernel syscalls + read-only outer tool interception).
#[derive(Debug, Clone)]
pub struct Qwen4TirOptions {
    pub mode: barbatos_tir::TirMode,
    pub tier1_authorized: bool,
    pub cwd: Option<String>,
    pub readonly_only: bool,
    pub call_depth: u8,
    /// When false (e.g. explicit `X-Basalt-TIR: off` or `BARBATOS_QWEN4_TIR=0`), disables Tier-0 tools too.
    pub calc_enabled: bool,
    /// Optional thinking token budget before forcing `</think>\n` transition into final answer.
    pub reasoning_budget_tokens: Option<usize>,
    /// Optional OpenAI `stop` sequences that cleanly end generation when matched in emitted text.
    pub stop_sequences: Vec<String>,
    /// Optional live `BARBRSI2` surgical MoE overlay tag (`X-Barbatos-Overlay: <tag>`).
    pub overlay_tag: Option<String>,
    /// Turn scheduling priority (`X-Barbatos-Priority` / `X-Kiln-Priority`).
    pub priority: crate::TurnPriority,
    /// Emit OpenAI-compatible per-token logprobs (`choices[0].logprobs.content`).
    pub logprobs: bool,
    /// Number of top alternative token logprobs per generated token (`0..=64`).
    pub top_logprobs: usize,
    /// Optional client session ID (`X-Basalt-Session`) for slot/session observability.
    pub session_id: Option<String>,
    /// Optional grammar-constrained response format (`json_object` / `json_schema`, MOD-301 Wave C).
    pub response_format: Option<super::ResponseFormatSpec>,
}

impl Default for Qwen4TirOptions {
    fn default() -> Self {
        let env_enabled = super::runtime_config::tir_enabled_from_env();
        Self {
            mode: barbatos_tir::TirMode::Off,
            tier1_authorized: false,
            cwd: None,
            readonly_only: false,
            call_depth: 0,
            calc_enabled: env_enabled,
            reasoning_budget_tokens: None,
            stop_sequences: Vec::new(),
            overlay_tag: None,
            priority: crate::TurnPriority::Interactive,
            logprobs: false,
            top_logprobs: 0,
            session_id: None,
            response_format: None,
        }
    }
}

/// Build a compact, verified snapshot of the session workspace layout for `fork_think` branches.
///
/// Fork branches inherit the parent's hot KV state but are instructed not to call tools, so any
/// structural claim they make about the repo (crate names, directory layout, symbol locations)
/// is otherwise pure inference from the parent context and drifts into plausible hallucinations.
/// This snapshot is read live from disk once per fork call and injected into every branch prompt
/// so branches can ground or explicitly disclaim structural claims. Returns `None` when no cwd
/// is configured or the directory is unreadable, in which case branch prompts stay unchanged.
fn fork_branch_workspace_facts(cwd: Option<&str>) -> Option<String> {
    const FACTS_CHAR_BUDGET: usize = 2_500;
    let dir = cwd?.trim();
    if dir.is_empty() {
        return None;
    }
    let mut top_level: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| !name.starts_with('.') && name != "target" && name != "node_modules")
        .collect();
    if top_level.is_empty() {
        return None;
    }
    top_level.sort();
    let mut lines = vec![format!(
        "Verified workspace root ({dir}) top-level entries: {}",
        top_level.join(", ")
    )];
    // Expand one level into `crates/` when present so Rust workspaces expose their real crate
    // names verbatim; that is exactly the fact fork branches kept getting wrong.
    if let Ok(crate_entries) = std::fs::read_dir(std::path::Path::new(dir).join("crates")) {
        let mut crate_names: Vec<String> = crate_entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| !name.starts_with('.'))
            .collect();
        if !crate_names.is_empty() {
            crate_names.sort();
            lines.push(format!(
                "Verified crates under {dir}/crates: {}",
                crate_names.join(", ")
            ));
        }
    }
    let facts = lines.join("\n");
    if facts.chars().count() > FACTS_CHAR_BUDGET {
        let truncated: String = facts.chars().take(FACTS_CHAR_BUDGET).collect();
        return Some(format!("{truncated}…[truncated]"));
    }
    Some(facts)
}

/// Approximate token count for a TIR text payload (~4 chars/token) used when an exact
/// tokenizer count is not threaded from the decode loop.
fn estimate_tir_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

/// Estimate speculative tokens burned generating a batch's tool calls from the serialized
/// decision payload (tool names + arguments).
fn estimate_tir_batch_tokens(decisions: &[barbatos_tir::TirDispatchDecision]) -> usize {
    serde_json::to_string(decisions)
        .map(|s| estimate_tir_tokens(&s))
        .unwrap_or(0)
}

impl Qwen4PeerRuntime {
    /// When `closing_is_im_end` is true, `closing_tok` is already `<|im_end|>` so we avoid emitting a duplicate `<|im_end|>`.
    pub(super) fn encode_tir_continuation_ids(
        &self,
        closing_tok: u32,
        closing_is_im_end: bool,
        tool_out: &str,
        thinking_disabled: bool,
    ) -> Vec<u32> {
        let mut delta_ids = Vec::with_capacity(64 + tool_out.len() / 3);
        delta_ids.push(closing_tok);
        let prefix = if closing_is_im_end {
            "\n<|im_start|>tool\n"
        } else {
            "<|im_end|>\n<|im_start|>tool\n"
        };
        delta_ids.extend(self.tokenizer.encode(prefix, true));
        delta_ids.extend(self.tokenizer.encode(tool_out, false));
        let suffix = if !thinking_disabled {
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
        } else {
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        };
        delta_ids.extend(self.tokenizer.encode(suffix, true));
        delta_ids
    }

    /// Execute a batch of 1+ TIR dispatch decisions (concurrently for eligible read-only calls,
    /// serialized for mutating/non-eligible calls, with within-wave dedup and per-call timeouts)
    /// while temporarily pausing this lane's `decoding_turns` count so sibling C=2..12 lanes never
    /// stall waiting on tool I/O.
    pub(super) fn execute_qwen4_tir_batch(
        &self,
        decisions: Vec<barbatos_tir::TirDispatchDecision>,
        tier0: &Arc<barbatos_tir::Tier0Engine>,
        worker_client: Option<&Arc<barbatos_tir::TirWorkerClient>>,
        tir_fsm: &mut barbatos_tir::TirSessionFsm,
    ) -> (String, String, usize) {
        let batch_id = tir_fsm.next_batch_id();
        let per_call_timeout = tir_fsm.per_call_timeout();
        // Estimate the speculative tokens burned generating this batch's tool calls from the
        // serialized decision payload so KV rollback/folding thresholds see real magnitudes
        // (previously hardcoded `0`, which made both paths dead on Qwen4).
        let tokens_burned = estimate_tir_batch_tokens(&decisions);
        let t0_arc = Arc::clone(tier0);
        let wc_opt = worker_client.cloned();

        let exec = match tokio::runtime::Handle::try_current() {
            Ok(handle) => handle.block_on(barbatos_tir::execute_tir_batch(
                decisions,
                t0_arc,
                wc_opt,
                batch_id,
                per_call_timeout,
            )),
            Err(_) => {
                // Fallback for synchronous unit-test callers outside an active Tokio runtime.
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("build temp tokio runtime for TIR batch");
                rt.block_on(barbatos_tir::execute_tir_batch(
                    decisions,
                    t0_arc,
                    wc_opt,
                    batch_id,
                    per_call_timeout,
                ))
            }
        };

        let call_count = exec.entries.len();
        let outcomes = exec.pass_outcomes();
        let _ = tir_fsm.record_pass(&outcomes, tokens_burned);
        tir_fsm.record_batch_journal(exec.journal_entry.clone());
        let injection = exec.format_qwen4_injection();
        (exec.telemetry_block, injection, call_count)
    }

    /// Execute a `TirDispatchDecision::ForkThink` call by deep-cloning the parent slot's live
    /// GPU KV + GDN SSM state into up to 4 free sibling slots (non-blocking `try_lock`, zero
    /// extra VRAM) and decoding all branches **simultaneously in lockstep** via `submit_batch_step`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_qwen4_fork_think<C: Fn() -> bool>(
        &self,
        parent_slot: &mut Qwen4SlotStateGpu,
        parent_slot_idx: usize,
        boundary_tok: u32,
        boundary_already_im_end: bool,
        tasks: &[String],
        max_tokens: usize,
        summary: &str,
        passes_override: Option<usize>,
        active_passes: usize,
        sampling: Qwen4SamplingParams,
        tir_fsm: &mut barbatos_tir::TirSessionFsm,
        is_cancelled: &C,
    ) -> (String, String, usize) {
        let t0 = std::time::Instant::now();
        let max_tasks = tir_fsm.config().max_fork_tasks.clamp(1, 6);
        let tasks: Vec<String> = tasks
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .take(max_tasks)
            .collect();
        if tasks.is_empty() {
            let out = "ERROR: fork_think requires at least 1 non-empty task string".to_string();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let marker = barbatos_tir::format_hop_marker("fork_think", summary, &out, ms, false);
            return (marker, out, 1);
        }

        // Honor configured per-branch ceiling (`BARBATOS_FORK_MAX_TOKENS`, default 2048; default call budget 1024).
        let max_fork_cap = tir_fsm.config().max_fork_tokens.max(2048);
        let branch_budget = max_tokens.clamp(64, max_fork_cap);

        // Ground every branch with a live, verified snapshot of the workspace layout. Branches
        // inherit the parent's hot KV but get no tool access, so structural claims (crate names,
        // directory layout) would otherwise be inferred from parent context alone and drift into
        // plausible hallucinations. Computed once per fork call; `None` when cwd is unset.
        let workspace_facts = fork_branch_workspace_facts(tir_fsm.config().cwd.as_deref());

        // Hard-ban `<tool_call>` / `</tool_call>` special tokens inside child branches so
        // branches inheriting the parent's tool-calling KV cache cannot emit a tool call and
        // immediately halt on `<|im_end|>` with zero analysis.
        let mut banned_toks: Vec<u32> = Vec::with_capacity(2);
        if let Some(id) = self.tokenizer.special_token_id("<tool_call>") {
            banned_toks.push(id);
        }
        if let Some(id) = self.tokenizer.special_token_id("</tool_call>") {
            banned_toks.push(id);
        }
        let branch_sampling = sampling.with_banned_tokens(&banned_toks);

        // Acquire up to `tasks.len()` free sibling slots strictly via `try_lock()` in canonical
        // slot index order so concurrent chats calling `fork_think` can NEVER deadlock or stall
        // active user lanes.
        let mut free_slots: Vec<(usize, parking_lot::MutexGuard<'_, Qwen4SlotStateGpu>)> =
            Vec::with_capacity(tasks.len());
        for (idx, slot_mutex) in self.slots.iter().enumerate() {
            if idx == parent_slot_idx {
                continue;
            }
            if let Some(g) = slot_mutex.try_lock() {
                free_slots.push((idx, g));
                if free_slots.len() >= tasks.len() {
                    break;
                }
            }
        }

        if free_slots.is_empty() {
            let out = "fork_think deferred: all sibling GPU lanes are currently serving active chats; reason through the branches directly.".to_string();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let marker = barbatos_tir::format_hop_marker("fork_think", summary, &out, ms, false);
            let outcome = barbatos_tir::PassOutcome {
                tool_name: "fork_think".to_string(),
                summary: summary.to_string(),
                output: out.clone(),
                latency_ms: ms,
                is_tier0: false,
                is_error: true,
                image_b64: None,
            };
            let tokens_burned = estimate_tir_tokens(&format!("{summary}\n{}", tasks.join("\n")));
            let _ = tir_fsm.record_pass(&[outcome], tokens_burned);
            return (marker, out, 1);
        }

        // RAII cleanup guard: resets every acquired sibling slot (unmapping VMM pages, clearing
        // stale `session_id`/`is_background`/`last_used_unix`, and zeroing `slot_pos_hints`) on
        // normal exit, cancellation, or panic so `fork_think` never leaks sibling VMM pages.
        struct ForkSiblingSlotsGuard<'a> {
            runtime: &'a Qwen4PeerRuntime,
            slots: Vec<(usize, parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>)>,
        }
        impl Drop for ForkSiblingSlotsGuard<'_> {
            fn drop(&mut self) {
                let exec = self.runtime.exec.lock();
                for (idx, child_guard) in &mut self.slots {
                    let _ = child_guard.reset_for_reclaim(&exec.stream);
                    if let Some(hint) = self.runtime.slot_pos_hints.get(*idx) {
                        hint.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        let mut free_slots = ForkSiblingSlotsGuard {
            runtime: self,
            slots: free_slots,
        };

        struct ChildDecodeGuard<'a> {
            decoding_turns: &'a std::sync::atomic::AtomicUsize,
            batch_cv: &'a std::sync::Condvar,
        }
        impl Drop for ChildDecodeGuard<'_> {
            fn drop(&mut self) {
                self.decoding_turns
                    .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                self.batch_cv.notify_all();
            }
        }

        let is_stop = |tok: u32| -> bool {
            tok == self.tokenizer.eos_token_id
                || tok == self.tokenizer.im_end_id
                || tok == self.tokenizer.bos_token_id
        };
        let mut branch_outputs: Vec<(usize, String, String)> = Vec::with_capacity(tasks.len());
        let width = free_slots.slots.len();
        let mut parallel_waves = 0usize;

        for (wave_idx, chunk) in tasks.chunks(width).enumerate() {
            if is_cancelled() {
                break;
            }
            parallel_waves += 1;
            let wave_k = chunk.len();
            let base_idx = wave_idx * width;

            // Phase 1: Clone parent's hot GPU KV + GDN SSM state into all `wave_k` child slots
            // (~0.06ms D2D memcpy each, zero extra VRAM) and prefill each branch's short task suffix.
            let mut first_toks: Vec<Result<u32>> = Vec::with_capacity(wave_k);
            {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                for (local_i, task) in chunk.iter().enumerate() {
                    let child_slot = &mut *free_slots.slots[local_i].1;
                    let branch_id = base_idx + local_i;
                    let mut suffix_ids = Vec::with_capacity(1024);
                    if !boundary_already_im_end {
                        suffix_ids.push(boundary_tok);
                        suffix_ids.extend(self.tokenizer.encode("<|im_end|>\n", true));
                    } else {
                        suffix_ids.push(self.tokenizer.im_end_id);
                        suffix_ids.extend(self.tokenizer.encode("\n", true));
                    }
                    // Inject the verified workspace snapshot so structural claims are grounded
                    // or explicitly disclaimed; branches get no tool access of their own.
                    let grounding = match &workspace_facts {
                        Some(facts) => format!(
                            " Verified workspace facts (read from disk at fork time): {facts}. Ground any structural claims in these facts; if a claim about file or directory layout is not covered above, label it UNVERIFIED rather than asserting it."
                        ),
                        None => String::new(),
                    };
                    suffix_ids.extend(self.tokenizer.encode(
                        &format!(
                            "<|im_start|>user\n[Parallel Thought Branch {branch_id} — analyze ONLY this sub-task and write a concise, direct conclusion without calling tools.]{grounding}\n"
                        ),
                        true,
                    ));
                    suffix_ids.extend(self.tokenizer.encode(task, false));
                    suffix_ids.extend(self.tokenizer.encode(
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        true,
                    ));
                    if parent_slot.pos + suffix_ids.len() + branch_budget > child_slot.max_ctx {
                        first_toks.push(Err(anyhow::anyhow!(
                            "fork_think branch {branch_id} exceeds max_ctx"
                        )));
                        continue;
                    }
                    let res = child_slot
                        .clone_state_from(parent_slot, &exec.stream)
                        .and_then(|()| {
                            exec.forward_tokens_sampled(child_slot, &suffix_ids, branch_sampling)
                        });
                    first_toks.push(res);
                }
                exec.loop_cfg.passes = orig_passes;
            }

            // Phase 2: Decode all `wave_k` branches SIMULTANEOUSLY in lockstep on the GPU using
            // the existing continuous-batching leader-follower coordinator (`submit_batch_step`)!
            let cancel_flag = std::sync::atomic::AtomicBool::new(false);
            let done_count = std::sync::atomic::AtomicUsize::new(0);
            let mut wave_results: Vec<String> = vec![String::new(); wave_k];

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(wave_k);
                let mut slot_iter = free_slots.slots.iter_mut();
                for (local_i, first_res) in first_toks.into_iter().enumerate() {
                    let (_, child_guard) = slot_iter.next().unwrap();
                    let child_slot: &mut Qwen4SlotStateGpu = child_guard;
                    let cancel_ref = &cancel_flag;
                    let done_ref = &done_count;
                    let handle = scope.spawn(move || {
                        let out = match first_res {
                            Err(e) => format!("[branch error: {e}]"),
                            Ok(mut tok) => {
                                self.decoding_turns
                                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                                let _dg = ChildDecodeGuard {
                                    decoding_turns: &self.decoding_turns,
                                    batch_cv: &self.batch_cv,
                                };
                                self.batch_cv.notify_all();

                                let mut utf8_buf = Vec::with_capacity(64);
                                let mut text = String::new();
                                let mut gen_toks = 0usize;
                                let mut hit_budget = false;
                                for step in 0..branch_budget {
                                    if cancel_ref.load(std::sync::atomic::Ordering::Relaxed)
                                        || is_stop(tok)
                                    {
                                        break;
                                    }
                                    child_slot.record_gen_token(tok);
                                    utf8_buf.extend_from_slice(self.tokenizer.token_bytes(tok));
                                    let _ = decode_utf8_incremental(&mut utf8_buf, &mut text);
                                    gen_toks += 1;
                                    if step + 1 == branch_budget {
                                        hit_budget = true;
                                        break;
                                    }

                                    let step_res = self.submit_batch_step(
                                        child_slot,
                                        tok,
                                        &[],
                                        0,
                                        branch_sampling,
                                        Some(active_passes),
                                        false,
                                    );
                                    match step_res {
                                        Ok(sr) => {
                                            tok = *sr
                                                .tokens
                                                .last()
                                                .unwrap_or(&self.tokenizer.eos_token_id);
                                        }
                                        Err(e) => {
                                            tracing::warn!(error = %e, "qwen4 fork_think branch decode error");
                                            break;
                                        }
                                    }
                                }
                                child_slot.prefix_tokens.clear();
                                child_slot.prefix_passes = 0;
                                let mut ans = extract_fork_branch_answer(&text);
                                if hit_budget && !is_stop(tok) && gen_toks >= branch_budget {
                                    ans.push_str(&format!(
                                        "\n[branch reached {branch_budget}-token cap]"
                                    ));
                                }
                                ans
                            }
                        };
                        done_ref.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        out
                    });
                    handles.push((local_i, handle));
                }

                // Propagate parent cancellation cleanly without requiring `C: Sync`.
                while done_count.load(std::sync::atomic::Ordering::Acquire) < wave_k {
                    if is_cancelled() {
                        cancel_flag.store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }

                for (local_i, h) in handles {
                    wave_results[local_i] =
                        h.join().unwrap_or_else(|_| "[branch panicked]".to_string());
                }
            });

            for (local_i, ans) in wave_results.into_iter().enumerate() {
                branch_outputs.push((base_idx + local_i, chunk[local_i].clone(), ans));
            }
        }

        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = format!(
            "[fork_think: {} parallel GPU branches ({} wave{}, up to {} lanes wide) completed in {:.1}ms]\n",
            branch_outputs.len(),
            parallel_waves,
            if parallel_waves == 1 { "" } else { "s" },
            width.min(tasks.len()),
            ms
        );
        for (bi, task, ans) in &branch_outputs {
            let task_preview: String = task.chars().take(100).collect();
            out.push_str(&format!("\n[branch {bi} | {task_preview}]:\n{ans}\n"));
        }

        tracing::info!(
            branches = branch_outputs.len(),
            lanes_used = width.min(tasks.len()),
            waves = parallel_waves,
            wall_ms = ms,
            "qwen4 fork_think parallel GPU batch completed"
        );

        let marker = barbatos_tir::format_hop_marker("fork_think", summary, &out, ms, false);
        let outcome = barbatos_tir::PassOutcome {
            tool_name: "fork_think".to_string(),
            summary: summary.to_string(),
            output: out.clone(),
            latency_ms: ms,
            is_tier0: false,
            is_error: false,
            image_b64: None,
        };
        let tokens_burned = estimate_tir_tokens(&out);
        let _ = tir_fsm.record_pass(&[outcome], tokens_burned);
        (marker, out, 1)
    }

    /// Unified Qwen4 TIR step executor: dispatches `ForkThink` onto true batched sibling GPU
    /// lanes (applying any pending speculative verify rollback BEFORE cloning parent state) and
    /// routes all other Tier-0 / Tier-1 decisions through `execute_qwen4_tir_batch`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_qwen4_tir_step<C: Fn() -> bool>(
        &self,
        decisions: Vec<barbatos_tir::TirDispatchDecision>,
        slot: &mut Qwen4SlotStateGpu,
        parent_slot_idx: usize,
        boundary_tok: u32,
        boundary_already_im_end: bool,
        rollback: Option<(usize, [u32; 2], &[u32])>,
        passes_override: Option<usize>,
        active_passes: usize,
        sampling: Qwen4SamplingParams,
        tier0: &Arc<barbatos_tir::Tier0Engine>,
        worker_client: Option<&Arc<barbatos_tir::TirWorkerClient>>,
        tir_fsm: &mut barbatos_tir::TirSessionFsm,
        is_cancelled: &C,
    ) -> Result<(String, String, usize, bool)> {
        if decisions.len() == 1
            && matches!(
                decisions[0],
                barbatos_tir::TirDispatchDecision::ForkThink { .. }
            )
        {
            let mut rollback_consumed = false;
            if let Some((pos0, prev_ple, keep_block)) = rollback {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                let r = exec.rollback_to_verify_step(slot, pos0, prev_ple, keep_block);
                exec.loop_cfg.passes = orig_passes;
                r?;
                rollback_consumed = true;
            }
            let barbatos_tir::TirDispatchDecision::ForkThink {
                tasks,
                max_tokens,
                summary,
            } = decisions.into_iter().next().unwrap()
            else {
                unreachable!()
            };
            let (marker, out, cnt) = self.execute_qwen4_fork_think(
                slot,
                parent_slot_idx,
                boundary_tok,
                boundary_already_im_end,
                &tasks,
                max_tokens,
                &summary,
                passes_override,
                active_passes,
                sampling,
                tir_fsm,
                is_cancelled,
            );
            return Ok((marker, out, cnt, rollback_consumed));
        }

        let (marker, out, cnt) =
            self.execute_qwen4_tir_batch(decisions, tier0, worker_client, tir_fsm);
        Ok((marker, out, cnt, false))
    }

    /// Feed a TIR continuation token slice (which may exceed `QWEN4_MAX_EXEC_ROWS` for large file reads)
    /// into the hot `slot`, optionally rolling back a speculative verify block first, and sample the next token.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_tir_delta_and_sample(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        delta_ids: &[u32],
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        rollback: Option<(usize, [u32; 2], &[u32])>,
        overlay: Option<&Arc<barbatos_rsi::DynamicOverlayHandle>>,
        is_background: bool,
    ) -> Result<u32> {
        if delta_ids.is_empty() {
            bail!("empty TIR continuation delta_ids");
        }
        let piggyback_enabled = !super::generate::qwen4_piggyback_disabled();
        let (interactive_piggyback_chunk, bg_piggyback_chunk) =
            super::generate::qwen4_piggyback_chunks();
        let target_piggy_chunk = if is_background {
            bg_piggyback_chunk
        } else {
            interactive_piggyback_chunk
        };
        let df2_tail = super::generate::qwen4_df2_prefill_tail();
        let df2_start = delta_ids.len().saturating_sub(df2_tail);
        let max_chunk = self.exec.lock().max_exec_rows();
        let max_b = self
            .num_chat_lanes()
            .clamp(1, crate::qwen4::qwen4_max_batch_decode());
        let max_piggy_rows = max_chunk.saturating_sub(max_b).max(16);
        let busy = self.active_turns.load(std::sync::atomic::Ordering::Relaxed) > 1;
        let tail_cap = if busy {
            target_piggy_chunk.min(max_piggy_rows)
        } else {
            max_chunk
        };

        // Step 1: apply optional mid-block rollback atomically before feeding any continuation tokens.
        if let Some((pos0, prev_ple, keep_block)) = rollback {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            let r = exec.rollback_to_verify_step(slot, pos0, prev_ple, keep_block);
            exec.loop_cfg.passes = orig_passes;
            r?;
        }

        // Step 2: if delta_ids exceeds one chunk, prefill all leading chunks cooperatively!
        // When sibling lanes are decoding and DFlash2 tail taps are not needed yet, piggyback
        // leading chunks onto the shared continuous-batching pass (tile-aligned to `dec_now`)
        // instead of holding `exec.lock()` exclusively and stalling concurrent interactive chats.
        let mut off = 0usize;
        while delta_ids.len() - off > tail_cap {
            let rem_lead = (delta_ids.len() - off).saturating_sub(1);
            let dec_now = self
                .decoding_turns
                .load(std::sync::atomic::Ordering::Relaxed);
            let can_piggyback = piggyback_enabled && dec_now > 0 && overlay.is_none();
            let want_df2_tail = dec_now < self.df2_max_batch;
            let can_piggy_this_chunk = can_piggyback && (!want_df2_tail || off < df2_start);
            let mut take = if can_piggy_this_chunk {
                let piggy_rem = if want_df2_tail {
                    (df2_start - off).min(rem_lead)
                } else {
                    rem_lead
                };
                super::generate::aligned_piggyback_take(
                    piggy_rem,
                    target_piggy_chunk,
                    max_piggy_rows,
                    dec_now,
                )
            } else {
                rem_lead.min(tail_cap)
            };
            take = super::generate::clip_take_before_df2_tail(
                off,
                take,
                df2_start,
                can_piggyback,
                want_df2_tail,
            )
            .min(rem_lead)
            .max(1);
            let need_df2 = (off + take > df2_start) && want_df2_tail;
            if can_piggyback && !need_df2 {
                self.submit_prefill_chunk(
                    slot,
                    &delta_ids[off..off + take],
                    passes_override,
                    is_background,
                )?;
                off += take;
                continue;
            }
            {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                let r = exec.forward_chunk_with_taps_and_overlay(
                    slot,
                    &delta_ids[off..off + take],
                    false,
                    need_df2,
                    overlay.map(|o| o.as_ref()),
                );
                exec.loop_cfg.passes = orig_passes;
                r?;
                if busy {
                    exec.stream.sync()?;
                }
            }
            off += take;
            if busy {
                std::thread::yield_now();
            }
        }

        // Step 3: forward final tail slice (<= chunk_cap <= QWEN4_MAX_EXEC_ROWS) and sample next token!
        let mut exec = self.exec.lock();
        let orig_passes = exec.loop_cfg.passes;
        if let Some(p) = passes_override {
            exec.loop_cfg.passes = p.clamp(1, self.max_passes);
        }
        let tok_next = exec.forward_tokens_sampled_with_overlay(
            slot,
            &delta_ids[off..],
            sampling,
            overlay.map(|o| o.as_ref()),
        );
        exec.loop_cfg.passes = orig_passes;
        tok_next
    }
}

/// whenever `max_batch > 1`.
pub fn qwen4_tool_batch_prompt_suffix(max_batch: usize) -> String {
    let base = concat!(
        "</tools>\n\n",
        "If you choose to call a function, use exactly this format:\n",
        "<tool_call>\n",
        "<function={function-name}>\n",
        "<parameter={parameter-name}>\n",
        "{parameter-value}\n",
        "</parameter>\n",
        "</function>\n",
        "</tool_call>"
    );
    if max_batch <= 1 {
        return base.to_string();
    }
    format!(
        concat!(
            "{base}\n\n",
            "When you need multiple independent read-only tool calls in the same step ",
            "(for example reading multiple files or running independent fs_inspect, read_file, ",
            "ctx_grep, or python_calc queries), emit all of them together in ONE step as consecutive ",
            "<tool_call>...</tool_call> blocks (or inside <tool_batch>...</tool_batch>, up to {max_batch} calls) ",
            "so they execute in parallel.\n",
            "Keep dependent calls (where a later call needs an earlier call's result) and any ",
            "mutating calls (writes, patches, tests, shell commands) sequential in separate steps."
        ),
        base = base,
        max_batch = max_batch
    )
}

/// Extract all `<tool_call>...</tool_call>` calls from a Qwen4 `<tool_batch>` or multi-call block.
pub fn parse_qwen4_tool_batch(raw: &str) -> Vec<(String, serde_json::Value)> {
    let mut out = Vec::new();
    let mut cursor = raw;
    while let Some(start) = cursor.find("<tool_call>") {
        let rest = &cursor[start + "<tool_call>".len()..];
        let Some(end) = rest.find("</tool_call>") else {
            break;
        };
        if let Some(parsed) = parse_qwen4_tool_call(&rest[..end]) {
            out.push(parsed);
        }
        cursor = &rest[end + "</tool_call>".len()..];
    }
    out
}

/// Extract concise conclusion text from a `fork_think` branch output (stripping any
/// `<think>...</think>` wrapper and any stray `<tool_call>` markup, falling back to thought
/// text if content is empty, and capping length so injected branch conclusions stay crisp).
pub fn extract_fork_branch_answer(raw: &str) -> String {
    let trimmed = raw.trim();
    let base = if let Some(idx) = trimmed.rfind("</think>") {
        let after = trimmed[idx + "</think>".len()..].trim();
        if !after.is_empty() {
            after
        } else {
            trimmed[..idx].trim_start_matches("<think>").trim()
        }
    } else {
        trimmed.trim_start_matches("<think>").trim()
    };
    // Strip any stray plain-text `<tool_call>...</tool_call>` blocks (or trailing unclosed `<tool_call>`).
    let mut stripped = String::with_capacity(base.len());
    let mut cursor = base;
    while let Some(start) = cursor.find("<tool_call>") {
        stripped.push_str(&cursor[..start]);
        let after_open = &cursor[start + "<tool_call>".len()..];
        if let Some(end) = after_open.find("</tool_call>") {
            cursor = &after_open[end + "</tool_call>".len()..];
        } else {
            cursor = "";
            break;
        }
    }
    stripped.push_str(cursor);
    let cleaned = stripped.trim();
    if cleaned.is_empty() {
        return "[empty branch output]".to_string();
    }
    let capped: String = cleaned.chars().take(8000).collect();
    if cleaned.chars().count() > 8000 {
        format!("{capped}...")
    } else {
        capped
    }
}

/// Tier-0 stateless TIR tool schemas (`(name, compact JSON schema)`).
pub fn qwen4_tier0_tool_schemas() -> &'static [(&'static str, &'static str)] {
    &[
        (
            "python_calc",
            r#"{"type":"function","function":{"name":"python_calc","description":"Execute isolated Python (math, fractions, decimal, itertools, sympy if installed) for exact arithmetic, symbolic verification, or code testing. Print your result with print(...).","parameters":{"type":"object","properties":{"code":{"type":"string","description":"Python code snippet to execute."}},"required":["code"]}}}"#,
        ),
        (
            "ctx_grep",
            r#"{"type":"function","function":{"name":"ctx_grep","description":"Regex search over the current prompt context; returns matching line numbers and text.","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"max_hits":{"type":"integer"},"ignore_case":{"type":"boolean"}},"required":["pattern"]}}}"#,
        ),
        (
            "ctx_lines",
            r#"{"type":"function","function":{"name":"ctx_lines","description":"Read 1-based inclusive line range [start, end] from the current prompt context.","parameters":{"type":"object","properties":{"start":{"type":"integer"},"end":{"type":"integer"}},"required":["start","end"]}}}"#,
        ),
        (
            "ctx_info",
            r#"{"type":"function","function":{"name":"ctx_info","description":"Return character and line counts of the current prompt context.","parameters":{"type":"object","properties":{}}}}"#,
        ),
    ]
}

/// Tier-1 host-local kernel TIR syscall schemas (`(name, is_mutating, compact JSON schema)`).
pub fn qwen4_tier1_kernel_tool_schemas() -> &'static [(&'static str, bool, &'static str)] {
    &[
        (
            "fs_inspect",
            false,
            r#"{"type":"function","function":{"name":"fs_inspect","description":"Fast read-only host filesystem inspection (ops: ls, stat, read_lines, find, rg, outline).","parameters":{"type":"object","properties":{"op":{"type":"string","enum":["ls","stat","read_lines","find","rg","outline"]},"path":{"type":"string"},"pattern":{"type":"string"},"glob":{"type":"string"},"start_line":{"type":"integer"},"end_line":{"type":"integer"},"tail_lines":{"type":"integer"},"cwd":{"type":"string"}},"required":["op"]}}}"#,
        ),
        (
            "fork_think",
            false,
            r#"{"type":"function","function":{"name":"fork_think","description":"Fork 2 to 6 independent parallel thought branches on sibling GPU lanes (sharing your live conversation KV cache) to analyze competing hypotheses, complex design tradeoffs, or multi-angle code reviews simultaneously, returning all branch conclusions.","parameters":{"type":"object","properties":{"tasks":{"type":"array","items":{"type":"string"},"description":"2 to 6 concise independent hypotheses or sub-tasks to analyze in parallel."},"max_tokens":{"type":"integer","description":"Max tokens per branch (default 1024, max 2048; configurable via BARBATOS_FORK_MAX_TOKENS)."}},"required":["tasks"]}}}"#,
        ),
        (
            "kb_recall",
            false,
            r#"{"type":"function","function":{"name":"kb_recall","description":"Fast read-only search over local Hermes memory, skills, sessions, and Hindsight knowledge base.","parameters":{"type":"object","properties":{"source":{"type":"string"},"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}}"#,
        ),
        (
            "sys_probe",
            false,
            r#"{"type":"function","function":{"name":"sys_probe","description":"Fast read-only host probe (probes: git_status, git_branch, git_show, git_log, git_diff, systemctl_status, journalctl_tail, nvidia_smi, ps, df, free, ss_listen). Set target to the repo path (git_*) or systemd unit name (systemctl_status/journalctl_tail).","parameters":{"type":"object","properties":{"probe":{"type":"string"},"target":{"type":"string"},"lines":{"type":"integer"},"cwd":{"type":"string"}},"required":["probe"]}}}"#,
        ),
        (
            "sandbox_patch",
            true,
            r#"{"type":"function","function":{"name":"sandbox_patch","description":"Apply an in-place text replacement inside an isolated copy-on-write shadow workspace without mutating the real repo. Use old_text='' to create/overwrite the file content with new_text.","parameters":{"type":"object","properties":{"repo":{"type":"string","description":"Repository root path (defaults to cwd)."},"file_path":{"type":"string","description":"File path relative to the repo root."},"old_text":{"type":"string","description":"Exact existing text to replace (omit or empty to overwrite whole file)."},"new_text":{"type":"string","description":"Replacement text."}},"required":["file_path","new_text"]}}}"#,
        ),
        (
            "sandbox_test",
            true,
            r#"{"type":"function","function":{"name":"sandbox_test","description":"Run a test runner (unittest, pytest, py_compile, beancount) inside the isolated shadow workspace.","parameters":{"type":"object","properties":{"repo":{"type":"string","description":"Repository root path."},"runner":{"type":"string","description":"Test runner (unittest, pytest, py_compile, beancount)."},"target":{"type":"string","description":"Test path/module/target token."},"timeout_s":{"type":"integer","description":"Subprocess timeout in seconds (worker caps at 10s)."}},"required":["repo","runner"]}}}"#,
        ),
        (
            "sandbox_diff",
            false,
            r#"{"type":"function","function":{"name":"sandbox_diff","description":"Show the unified diff of changes currently staged in the isolated shadow workspace.","parameters":{"type":"object","properties":{"cwd":{"type":"string"}}}}}"#,
        ),
        (
            "sandbox_shell",
            true,
            r#"{"type":"function","function":{"name":"sandbox_shell","description":"Run a bounded shell command inside the isolated shadow workspace.","parameters":{"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"}},"required":["command"]}}}"#,
        ),
    ]
}

/// Qwen4 native XML `<tools>` system specification matching `chat_template.jinja`.
pub fn qwen4_tir_system_tools_block() -> &'static str {
    concat!(
        "\n# Tools\n\n",
        "You may call one or more functions to assist with the user query.\n\n",
        "You are provided with function signatures within <tools></tools> XML tags:\n",
        "<tools>\n",
        r#"{"type":"function","function":{"name":"python_calc","description":"Execute isolated Python (math, fractions, decimal, itertools, sympy if installed) for exact arithmetic, symbolic verification, or code testing. Print your result with print(...).","parameters":{"type":"object","properties":{"code":{"type":"string","description":"Python code snippet to execute."}},"required":["code"]}}}"#,
        "\n",
        r#"{"type":"function","function":{"name":"ctx_grep","description":"Regex search over the current prompt context; returns matching line numbers and text.","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"max_hits":{"type":"integer"},"ignore_case":{"type":"boolean"}},"required":["pattern"]}}}"#,
        "\n",
        r#"{"type":"function","function":{"name":"ctx_lines","description":"Read 1-based inclusive line range [start, end] from the current prompt context.","parameters":{"type":"object","properties":{"start":{"type":"integer"},"end":{"type":"integer"}},"required":["start","end"]}}}"#,
        "\n",
        r#"{"type":"function","function":{"name":"ctx_info","description":"Return character and line counts of the current prompt context.","parameters":{"type":"object","properties":{}}}}"#,
        "\n</tools>\n\n",
        "If you choose to call a function, use exactly this format:\n",
        "<tool_call>\n",
        "<function={function-name}>\n",
        "<parameter={parameter-name}>\n",
        "{parameter-value}\n",
        "</parameter>\n",
        "</function>\n",
        "</tool_call>"
    )
}

fn parse_qwen4_xml_params(body: &str) -> serde_json::Value {
    let body = body.split("</function>").next().unwrap_or(body);
    let mut map = serde_json::Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_peq = &cursor[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_peq.find('>') else {
            break;
        };
        let key = after_peq[..p_gt].trim().to_string();
        let val_rest = &after_peq[p_gt + 1..];
        let Some(p_close) = val_rest.find("</parameter>") else {
            break;
        };
        let raw_val = val_rest[..p_close].trim();
        // Keep string-typed arguments verbatim; parse JSON numbers/bools/objects/arrays for typed keys
        let val = if matches!(
            key.as_str(),
            "code"
                | "pattern"
                | "query"
                | "command"
                | "cmd"
                | "path"
                | "file_path"
                | "content"
                | "patch"
                | "diff"
                | "expression"
                | "symbol"
                | "glob"
                | "dir"
                | "cwd"
                | "name"
                | "text"
                | "op"
                | "probe"
                | "unit"
                | "target"
                | "repo"
                | "rev"
                | "runner"
                | "source"
        ) {
            serde_json::Value::String(raw_val.to_string())
        } else {
            serde_json::from_str::<serde_json::Value>(raw_val)
                .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_string()))
        };
        map.insert(key, val);
        cursor = &val_rest[p_close + "</parameter>".len()..];
    }
    serde_json::Value::Object(map)
}

fn is_valid_qwen4_tool_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.eq_ignore_ascii_case("parameter")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
}

/// Parse either Qwen4's native XML `<function=NAME><parameter=K>V</parameter></function>` format
/// (including minor dropped-prefix variants like `NAME>\n<parameter=...` or `<NAME>\n<parameter=...`),
/// or OpenAI/Qwen JSON `{"name": ..., "arguments": {...}}` inside `<tool_call>...</tool_call>`.
pub fn parse_qwen4_tool_call(raw: &str) -> Option<(String, serde_json::Value)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // 1. Qwen4 native XML `<function=NAME>...</function>` (and `<function="NAME">` / `<function name="NAME">`)
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let fn_end = after_eq.find('>')?;
        let name = after_eq[..fn_end]
            .trim()
            .trim_matches(|c| c == '"' || c == '\'')
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        let body = &after_eq[fn_end + 1..];
        return Some((name, parse_qwen4_xml_params(body)));
    }
    if let Some(fn_start) = trimmed.find("<function ") {
        let after_fn = &trimmed[fn_start + "<function ".len()..];
        if let Some(fn_end) = after_fn.find('>') {
            let header = &after_fn[..fn_end];
            if let Some(eq) = header.find('=') {
                let attr_val = header[eq + 1..]
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'')
                    .trim();
                if is_valid_qwen4_tool_name(attr_val) {
                    let body = &after_fn[fn_end + 1..];
                    return Some((attr_val.to_string(), parse_qwen4_xml_params(body)));
                }
            }
        }
    }
    // 1b. Near-miss XML header where Qwen4 dropped `<function=` or `function=` (e.g. `search_files>\n<parameter=...`
    //     or `<search_files>\n<parameter=...</function>`). Require `<parameter=` or `</function>` or `</NAME>`
    //     in the body so ordinary prose is never misparsed as a tool call.
    if let Some(gt) = trimmed.find('>') {
        let head = trimmed[..gt].trim();
        let candidate = head.strip_prefix('<').unwrap_or(head).trim();
        let body = &trimmed[gt + 1..];
        if is_valid_qwen4_tool_name(candidate)
            && (body.contains("<parameter=")
                || body.contains("</function>")
                || body.contains(&format!("</{candidate}>")))
        {
            return Some((candidate.to_string(), parse_qwen4_xml_params(body)));
        }
    }
    // 2. JSON fallback `{"name": "...", "arguments": {...}}`
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let name = v.get("name").and_then(|s| s.as_str())?.trim().to_string();
        if name.is_empty() {
            return None;
        }
        let args = match v.get("arguments").or_else(|| v.get("args")) {
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str(s).unwrap_or_else(|_| serde_json::Value::String(s.clone()))
            }
            Some(other) => other.clone(),
            None => serde_json::json!({}),
        };
        return Some((name, args));
    }
    // 3. Name-then-JSON fallback `tool_name\n{"arg": "val"}`
    if let Some((first_line, rest)) = trimmed.split_once('\n') {
        let name = first_line.trim();
        let rest_t = rest.trim();
        if !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            && rest_t.starts_with('{')
        {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(rest_t) {
                if v.is_object() {
                    return Some((name.to_string(), v));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_native_xml_and_json_tir_tool_call_parsing_and_exec() {
        let xml = "\n<function=python_calc>\n<parameter=code>\nprint(17 * 23 + 19)\n</parameter>\n</function>\n";
        let (name, args) = parse_qwen4_tool_call(xml).expect("XML tool call must parse");
        assert_eq!(name, "python_calc");
        assert_eq!(args["code"].as_str().unwrap().trim(), "print(17 * 23 + 19)");

        let engine =
            barbatos_tir::tier0::Tier0Engine::new("line one\nsecret target=42\nline three");
        let r = engine.execute_blocking(&name, &args);
        assert!(r.ok, "python_calc failed: {}", r.output);
        assert_eq!(r.output.trim(), "410");

        let json_tc = r#"{"name": "ctx_grep", "arguments": {"pattern": "target=42"}}"#;
        let (n2, a2) = parse_qwen4_tool_call(json_tc).expect("JSON tool call must parse");
        assert_eq!(n2, "ctx_grep");
        let r2 = engine.execute_blocking(&n2, &a2);
        assert!(r2.ok && r2.output.contains("target=42"));
    }

    #[test]
    fn qwen4_tool_batch_prompt_and_batch_execution_wire_format() {
        let prompt = qwen4_tool_batch_prompt_suffix(8);
        assert!(prompt.contains("<tool_batch>"));
        assert!(prompt.contains("up to 8 calls"));
        assert!(prompt.contains("sequential in separate steps"));

        let single_prompt = qwen4_tool_batch_prompt_suffix(1);
        assert!(!single_prompt.contains("<tool_batch>"));

        let raw_batch = concat!(
            "<tool_batch>\n",
            "<tool_call>\n<function=ctx_grep>\n<parameter=pattern>\nALPHA\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=ctx_grep>\n<parameter=pattern>\nBETA\n</parameter>\n</function>\n</tool_call>\n",
            "</tool_batch>"
        );
        let calls = parse_qwen4_tool_batch(raw_batch);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "ctx_grep");
        assert_eq!(calls[0].1["pattern"], "ALPHA");
        assert_eq!(calls[1].0, "ctx_grep");
        assert_eq!(calls[1].1["pattern"], "BETA");

        let tier0 = Arc::new(barbatos_tir::tier0::Tier0Engine::new(
            "line1: ALPHA=42\nline2: BETA=99\n".to_string(),
        ));
        let fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            calc_enabled: true,
            ..Default::default()
        });
        let decisions: Vec<_> = calls
            .into_iter()
            .map(|(name, arguments)| {
                fsm.decide(&barbatos_tir::ToolCall {
                    name,
                    arguments,
                    raw_payload: String::new(),
                })
            })
            .collect();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let exec = rt.block_on(barbatos_tir::execute_tir_batch(
            decisions,
            tier0,
            None,
            "b1".to_string(),
            std::time::Duration::from_secs(5),
        ));
        assert_eq!(exec.entries.len(), 2);
        assert!(exec
            .telemetry_block
            .contains("[tir:batch:b1 count=2 parallel=2 serialized=0 wall="));
        assert!(exec
            .telemetry_block
            .contains("[ctx_grep batch=b1 idx=0 call=b1-0 mode=parallel]"));
        assert!(exec
            .telemetry_block
            .contains("[ctx_grep batch=b1 idx=1 call=b1-1 mode=parallel]"));
        let injection = exec.format_qwen4_injection();
        assert!(injection.contains("ALPHA=42"));
        assert!(injection.contains("BETA=99"));
        assert!(injection.contains("<tool_response call_id=\"b1-0\" tool=\"ctx_grep\">"));
        assert!(injection.contains("<tool_response call_id=\"b1-1\" tool=\"ctx_grep\">"));
        assert_eq!(injection.matches("</tool_response>").count(), 2);
    }

    #[test]
    fn qwen4_fork_think_schema_parsing_and_answer_extraction() {
        assert!(qwen4_tier1_kernel_tool_schemas()
            .iter()
            .any(|(name, is_mut, _)| *name == "fork_think" && !*is_mut));

        let xml = concat!(
            "<function=fork_think>\n",
            "<parameter=tasks>\n",
            r#"["Hypothesis A: lock inversion", "Hypothesis B: stale socket"]"#,
            "\n</parameter>\n",
            "<parameter=max_tokens>\n2048\n</parameter>\n",
            "</function>"
        );
        let (name, args) = parse_qwen4_tool_call(xml).expect("parse fork_think xml");
        assert_eq!(name, "fork_think");
        assert_eq!(args["max_tokens"], 2048);

        let fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: barbatos_tir::TirMode::Kernel,
            tier1_authorized: true,
            ..Default::default()
        });
        let dec = fsm.decide(&barbatos_tir::ToolCall {
            name,
            arguments: args,
            raw_payload: xml.to_string(),
        });
        match dec {
            barbatos_tir::TirDispatchDecision::ForkThink {
                tasks, max_tokens, ..
            } => {
                assert_eq!(tasks.len(), 2);
                assert_eq!(max_tokens, 2048);
            }
            other => panic!("expected ForkThink decision, got {other:?}"),
        }

        // Omitting `max_tokens` defaults to 1024.
        let dec_default = fsm.decide(&barbatos_tir::ToolCall {
            name: "fork_think".to_string(),
            arguments: serde_json::json!({"tasks": ["a", "b", "c", "d", "e", "f"]}),
            raw_payload: String::new(),
        });
        match dec_default {
            barbatos_tir::TirDispatchDecision::ForkThink {
                tasks, max_tokens, ..
            } => {
                assert_eq!(tasks.len(), 6);
                assert_eq!(max_tokens, 1024);
            }
            other => panic!("expected default ForkThink decision, got {other:?}"),
        }

        assert_eq!(
            extract_fork_branch_answer("<think>scratch</think>\nFinal conclusion"),
            "Final conclusion"
        );
        assert_eq!(
            extract_fork_branch_answer("<think>only thought</think>"),
            "only thought"
        );
        assert_eq!(extract_fork_branch_answer("   "), "[empty branch output]");
    }

    #[test]
    fn fork_branch_sampling_bans_and_answer_strips_stray_tool_calls() {
        let sp = crate::qwen4::Qwen4SamplingParams::greedy()
            .with_banned_tokens(&[151657, 151658, 151657]);
        assert!(sp.has_bans());
        assert!(sp.has_logit_modifiers());
        assert_eq!(sp.banned_len, 2);
        assert_eq!(&sp.banned_tokens[..2], &[151657, 151658]);

        let raw = "Key finding: X is faster.\n<tool_call>\n<function=read_file>\n<parameter=path>a</parameter>\n</function>\n</tool_call>\n";
        assert_eq!(extract_fork_branch_answer(raw), "Key finding: X is faster.");
        let only_tc = "<tool_call><function=read_file></function></tool_call>";
        assert_eq!(extract_fork_branch_answer(only_tc), "[empty branch output]");
    }

    #[test]
    fn fork_branch_workspace_facts_grounds_crate_names_and_handles_missing_cwd() {
        // No cwd, blank cwd, and unreadable cwd all stay prompt-neutral.
        assert!(fork_branch_workspace_facts(None).is_none());
        assert!(fork_branch_workspace_facts(Some("")).is_none());
        assert!(fork_branch_workspace_facts(Some("   ")).is_none());
        assert!(fork_branch_workspace_facts(Some("/definitely/not/a/real/dir-xyz")).is_none());

        // Build a minimal workspace on disk: top-level file, a crates/ dir with
        // two real crate names, plus entries the snapshot must exclude.
        let dir =
            std::env::temp_dir().join(format!("barbatos-fork-facts-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("crates").join("alpha-core")).unwrap();
        std::fs::create_dir_all(dir.join("crates").join("beta")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[workspace]\n").unwrap();
        std::fs::write(dir.join(".hidden"), "x").unwrap();

        let facts = fork_branch_workspace_facts(Some(dir.to_str().unwrap()))
            .expect("facts for a real workspace dir");
        assert!(facts.contains(&format!("Verified workspace root ({})", dir.display())));
        assert!(facts.contains("Cargo.toml"));
        assert!(facts.contains("crates"));
        assert!(facts.contains("alpha-core"));
        assert!(facts.contains("beta"));
        assert!(
            !facts.contains("target"),
            "target/ must be excluded: {facts}"
        );
        assert!(
            !facts.contains(".hidden"),
            "dotfiles must be excluded: {facts}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn qwen4_tier1_schemas_match_worker_and_estimate_revives_kv_rollback() {
        let schemas = qwen4_tier1_kernel_tool_schemas();
        let by_name = |n: &str| -> serde_json::Value {
            let raw = schemas
                .iter()
                .find(|(name, _, _)| *name == n)
                .map(|(_, _, s)| *s)
                .unwrap_or_else(|| panic!("missing schema for {n}"));
            serde_json::from_str(raw).expect("schema must be valid JSON")
        };
        let props = |v: &serde_json::Value| -> Vec<String> {
            v["function"]["parameters"]["properties"]
                .as_object()
                .expect("properties object")
                .keys()
                .cloned()
                .collect()
        };

        let sys = by_name("sys_probe");
        let p = props(&sys);
        assert!(p.contains(&"target".to_string()) && !p.contains(&"unit".to_string()));
        assert_eq!(
            sys["function"]["parameters"]["required"],
            serde_json::json!(["probe"])
        );

        let patch = by_name("sandbox_patch");
        let p = props(&patch);
        for k in ["repo", "file_path", "old_text", "new_text"] {
            assert!(
                p.contains(&k.to_string()),
                "sandbox_patch missing {k}: {p:?}"
            );
        }
        assert!(!p.contains(&"patch".to_string()));

        let test = by_name("sandbox_test");
        let p = props(&test);
        for k in ["repo", "runner", "target", "timeout_s"] {
            assert!(
                p.contains(&k.to_string()),
                "sandbox_test missing {k}: {p:?}"
            );
        }
        assert!(!p.contains(&"command".to_string()));

        // Estimated tokens burned for a realistic failed tool-call decision revive rollback.
        let decisions = vec![barbatos_tir::TirDispatchDecision::InterceptTier1 {
            tool_name: "fs_inspect".to_string(),
            worker_method: "fs_inspect".to_string(),
            worker_params: serde_json::json!({
                "op": "read_lines",
                "path": "/home/jeffrey-watts/project/src/very_long_module_name.rs",
                "cwd": "/home/jeffrey-watts/project"
            }),
            summary: "fs_inspect(read_lines src/very_long_module_name.rs)".to_string(),
        }];
        let tokens_burned = estimate_tir_batch_tokens(&decisions);
        assert!(tokens_burned >= 32, "unexpected estimate: {tokens_burned}");

        let mut fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: barbatos_tir::TirMode::Kernel,
            tier1_authorized: true,
            kv_rollback_enabled: true,
            rollback_min_tokens: 32,
            ..Default::default()
        });
        let outcome = barbatos_tir::PassOutcome {
            tool_name: "fs_inspect".to_string(),
            summary: "fs_inspect(read_lines missing.rs)".to_string(),
            output: "ERROR: FileNotFoundError: missing.rs".to_string(),
            latency_ms: 1.0,
            is_tier0: false,
            is_error: true,
            image_b64: None,
        };
        let act = fsm.record_pass(&[outcome], tokens_burned);
        assert!(
            matches!(act, barbatos_tir::KvAction::Rollback { tokens_reclaimed, .. } if tokens_reclaimed == tokens_burned),
            "expected rollback with estimated tokens, got {act:?}"
        );
        assert_eq!(fsm.rollback_count(), 1);
    }

    #[test]
    fn qwen4_fork_think_disabled_refuses_in_fsm() {
        let fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: barbatos_tir::TirMode::Kernel,
            tier1_authorized: true,
            fork_enabled: false,
            ..Default::default()
        });
        assert!(!fsm.config().fork_allowed());
        let dec = fsm.decide(&barbatos_tir::ToolCall {
            name: "fork_think".to_string(),
            arguments: serde_json::json!({"tasks": ["a", "b"]}),
            raw_payload: String::new(),
        });
        match dec {
            barbatos_tir::TirDispatchDecision::RefusedTier1 { tool_name, reason } => {
                assert_eq!(tool_name, "fork_think");
                assert!(
                    reason.contains("currently disabled"),
                    "unexpected reason: {reason}"
                );
            }
            other => panic!("expected RefusedTier1 when fork_enabled=false, got {other:?}"),
        }
    }

    #[test]
    fn parse_qwen4_tool_call_handles_dropped_function_prefix_and_xml_variants() {
        // Exact live failure captured in Modesty session 737e2d8d (missing `<function=`):
        let dropped_prefix = "\nsearch_files>\n<parameter=path>\n/home/jeffrey-watts/modesty/crates/modesty-desktop/src/main.rs\n</parameter>\n<parameter=pattern>\nglassWindow|glass_window\n</parameter>\n</function>\n";
        let (name, args) =
            parse_qwen4_tool_call(dropped_prefix).expect("dropped `<function=` variant must parse");
        assert_eq!(name, "search_files");
        assert_eq!(
            args["path"].as_str(),
            Some("/home/jeffrey-watts/modesty/crates/modesty-desktop/src/main.rs")
        );
        assert_eq!(args["pattern"].as_str(), Some("glassWindow|glass_window"));

        // Bare `<NAME>` tag with `<parameter=...>`
        let bare_tag = "<read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</read_file>";
        let (n2, a2) = parse_qwen4_tool_call(bare_tag).expect("bare `<NAME>` variant must parse");
        assert_eq!(n2, "read_file");
        assert_eq!(a2["path"].as_str(), Some("Cargo.toml"));
        assert_eq!(a2["limit"].as_i64(), Some(50));

        // Attribute form `<function name="terminal">` and quoted `<function="terminal">`
        let attr_form =
            "<function name=\"terminal\">\n<parameter=command>\nls -la\n</parameter>\n</function>";
        let (n3, a3) = parse_qwen4_tool_call(attr_form).expect("attribute form must parse");
        assert_eq!(n3, "terminal");
        assert_eq!(a3["command"].as_str(), Some("ls -la"));

        let quoted_eq =
            "<function=\"sys_probe\">\n<parameter=probe>\ngpu\n</parameter>\n</function>";
        let (n4, a4) = parse_qwen4_tool_call(quoted_eq).expect("quoted `<function=` must parse");
        assert_eq!(n4, "sys_probe");
        assert_eq!(a4["probe"].as_str(), Some("gpu"));

        // Plain prose containing `>` must NOT be misparsed as a tool call.
        assert!(parse_qwen4_tool_call("x > 5 means we continue").is_none());
    }
}
