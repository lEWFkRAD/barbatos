//! Auxiliary Qwen4 evaluation endpoints: EVOI `eval_topk_sync`, `/v1/hidden` `probe_hidden_tokens`,
//! and bipartite depth-1 inter-motor `handle_peer_call*`.

use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_loader::ChatMessage;

use crate::dual_motor::MotorId;

use super::super::runtime::Qwen4PeerRuntime;
use super::super::tir_runner::Qwen4TirOptions;
use super::super::{Qwen4SamplingParams, Qwen4SlotStateGpu, TopKLogitSummary};
use super::require_room;

impl Qwen4PeerRuntime {
    /// Evaluate next-token GPU Top-K ($K \le 64$) + entropy + optional hidden state on Motor B
    /// for EVOI Byte-Trie KL-Barycenter fusion! Acquires the bipartite callee permit and uses
    /// dedicated tail slot `slots[slots.len() - 1]` (or slot `0` when `slots.len() == 1`).
    pub fn eval_topk_sync(
        &self,
        tokens: &[u32],
        reset_first: bool,
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        if self.slots.is_empty() {
            bail!("Qwen4PeerRuntime has no allocated slots");
        }
        let _callee_guard = self
            .coordinator
            .acquire_callee_blocking(MotorId::Inkling, 0)?;
        let bary_idx = self.slots.len() - 1;
        let mut slot = self.slots[bary_idx].lock();
        let mut exec = self.exec.lock();
        if reset_first {
            slot.reset(&exec.stream)?;
        }
        require_room(slot.pos, tokens.len(), slot.max_ctx)?;
        exec.forward_tokens_topk(&mut slot, tokens, k, capture_hidden)
    }

    /// Diagnostic probe for decision-head experiments: run one forward pass over
    /// `tokens` on a fresh temporary slot (warm chat lanes are never touched, no
    /// KV is kept) and return the top-k next-token distribution plus the final
    /// pre-lm_head hidden state at the last token. Exposed by `POST /v1/hidden`.
    pub fn probe_hidden_tokens(&self, tokens: &[u32], k: usize) -> Result<TopKLogitSummary> {
        if tokens.is_empty() {
            bail!("probe_hidden_tokens: empty token list");
        }
        let k = k.clamp(1, 64);
        require_room(0, tokens.len(), self.max_ctx)?;
        let mut exec = self.exec.lock();
        let alloc_passes = self
            .default_passes
            .load(std::sync::atomic::Ordering::Relaxed)
            .clamp(1, self.max_passes.max(1));
        let max_ctx = (tokens.len() + 64).max(512);
        let mut slot = Qwen4SlotStateGpu::alloc_for_passes_kv(
            &exec.weights,
            max_ctx,
            alloc_passes,
            &exec.stream,
            exec.kv_quant,
        )?;
        exec.forward_tokens_topk(&mut slot, tokens, k, true)
    }

    /// Service a deadlock-free depth-1 `motor_consult` or `motor_delegate` call from Motor A!
    pub async fn handle_peer_call(
        self: &Arc<Self>,
        query: &str,
        budget_tokens: usize,
        is_delegate: bool,
    ) -> Result<String> {
        self.handle_peer_call_with_depth(query, budget_tokens, is_delegate, 0)
            .await
    }

    /// Service a depth-checked `motor_consult` or `motor_delegate` call from Motor A.
    /// Rejects any nested call (`caller_depth >= 1`) to guarantee bipartite depth-1 DAG acyclicity.
    pub async fn handle_peer_call_with_depth(
        self: &Arc<Self>,
        query: &str,
        budget_tokens: usize,
        is_delegate: bool,
        caller_depth: u8,
    ) -> Result<String> {
        if caller_depth >= 1 {
            bail!(
                "inter-motor peer call rejected: caller_depth={caller_depth} violates bipartite depth-1 DAG"
            );
        }
        if self.slots.is_empty() {
            bail!("Qwen4PeerRuntime has no allocated slots");
        }
        let _guard = self
            .coordinator
            .pause_for_peer_call(MotorId::Inkling, caller_depth)
            .await?;
        let peer = Arc::clone(self);
        let q = query.to_string();
        let passes = None; // Use active executor loop depth (T=3 when v4 adapter attached, else T=2)
        let effort = if is_delegate { "high" } else { "none" };
        let res = tokio::task::spawn_blocking(move || {
            let msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some("You are Qwen4-35B-A3B acting as a precision peer co-reasoner inside Barbatos Twin-Reactor. Be concise, mathematically exact, and verify your arithmetic.".into()),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(q),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    images: Vec::new(),
                },
            ];
            // Route inter-motor `motor_consult`/`motor_delegate` onto the dedicated tail slot
            // (`slots[n - 1]`, or slot `0` when `n == 1`) so peer calls NEVER evict warm Qwen4 chat lanes!
            let peer_slot = Some(peer.slots.len().saturating_sub(1));
            let mut full = String::new();
            peer.generate_chat_with_tools_inner(
                &msgs,
                &[],
                budget_tokens,
                effort,
                passes,
                Qwen4SamplingParams::greedy(),
                Qwen4TirOptions {
                    call_depth: caller_depth.saturating_add(1),
                    ..Qwen4TirOptions::default()
                },
                peer_slot,
                |delta, is_reasoning| {
                    if !is_reasoning {
                        full.push_str(delta);
                    }
                },
                |_name, _args| {},
                |_| {},
                || false,
            )?;
            Ok::<String, anyhow::Error>(full)
        })
        .await??;
        Ok(res)
    }
}
