//! Dual-Motor Coordinator: Deadlock-Free Bipartite Depth-1 TIR Bus, Three-Pool Token Accounting,
//! Version-Pinned Paired Journal, and Cost Ledger.
//!
//! Deadlock Freedom Proof (Bipartite Acyclicity):
//! - Each motor partitions slots into TWO disjoint semaphores:
//!     `external_slots`: client HTTP/RPC turns
//!     `callee_slots`:   inter-motor TIR `motor_consult` / `motor_delegate` turns (reserved >= 2)
//! - Every inter-motor call strictly requires `call_depth == 0` and enters the callee with `call_depth == 1`,
//!   where `motor_consult` and `motor_delegate` are masked out of the callee's TIR FSM.
//! - Wait-for edges exist ONLY from `external_slots -> callee_slots` (max path length = 1),
//!   making circular wait structurally impossible.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::coupling::{
    BarycenterCommit, ByteTrieArena, EvoiAction, EvoiConfig, EvoiDecision, EvoiState,
    HandoffPacket, HandoffResponse, PlatosKeyBridge,
};
use crate::qwen4_executor::{Qwen4Executor, Qwen4SlotStateGpu, TopKLogitSummary};
use crate::qwen4_weights::Qwen4Weights;
use barbatos_loader::{BasaltContainer, ChatMessage, ChatTemplateOptions, ModelPack, Qwen4Tokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorId {
    Inkling,
    Qwen4,
}

impl MotorId {
    pub fn peer(self) -> Self {
        match self {
            MotorId::Inkling => MotorId::Qwen4,
            MotorId::Qwen4 => MotorId::Inkling,
        }
    }
}

/// Three-pool token accounting that guarantees inter-motor calls can NEVER starve the driver's answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreePoolTokenBudget {
    pub total_max_tokens: usize,
    pub guaranteed_answer_floor: usize,
    pub max_inter_motor_tokens: usize,
    pub caller_reasoning_used: usize,
    pub inter_motor_used: usize,
    pub answer_tokens_used: usize,
}

impl ThreePoolTokenBudget {
    pub fn new(total_max_tokens: usize, guaranteed_answer_floor: usize, max_inter_motor_tokens: usize) -> Self {
        let floor = guaranteed_answer_floor.min(total_max_tokens / 2);
        let inter_cap = max_inter_motor_tokens.min(total_max_tokens.saturating_sub(floor));
        Self {
            total_max_tokens,
            guaranteed_answer_floor: floor,
            max_inter_motor_tokens: inter_cap,
            caller_reasoning_used: 0,
            inter_motor_used: 0,
            answer_tokens_used: 0,
        }
    }

    /// Maximum tokens still grantable to an inter-motor call without touching `guaranteed_answer_floor`.
    pub fn remaining_inter_motor_budget(&self) -> usize {
        let non_answer_cap = self.total_max_tokens.saturating_sub(self.guaranteed_answer_floor);
        let non_answer_used = self.caller_reasoning_used + self.inter_motor_used;
        let room_total = non_answer_cap.saturating_sub(non_answer_used);
        let room_pool = self.max_inter_motor_tokens.saturating_sub(self.inter_motor_used);
        room_total.min(room_pool)
    }

    /// Reserve up to `requested` tokens for an inter-motor call; returns granted cap (0 if exhausted).
    pub fn grant_inter_motor(&mut self, requested: usize) -> usize {
        requested.min(self.remaining_inter_motor_budget())
    }

    pub fn record_inter_motor(&mut self, tokens: usize) {
        self.inter_motor_used += tokens;
    }

    pub fn record_caller_reasoning(&mut self, tokens: usize) {
        self.caller_reasoning_used += tokens;
    }

    pub fn record_answer(&mut self, tokens: usize) {
        self.answer_tokens_used += tokens;
    }

    pub fn remaining_answer_budget(&self) -> usize {
        let used = self.caller_reasoning_used + self.inter_motor_used + self.answer_tokens_used;
        self.total_max_tokens
            .saturating_sub(used)
            .max(self.guaranteed_answer_floor.saturating_sub(self.answer_tokens_used))
    }
}

/// Transparent cost ledger reported on every Dual-Motor request & benchmark eval.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DualCostLedger {
    pub motor_a_tokens: usize,
    pub motor_a_loop_passes: usize,
    pub motor_b_tokens: usize,
    pub motor_b_loop_passes: usize,
    pub byte_barycenter_steps: usize,
    pub consult_calls: usize,
    pub delegate_calls: usize,
    pub handoff_calls: usize,
    pub platos_key_injections: usize,
}

/// Version-pinned paired journal entry written to JSONL for offline Level 3 Plato's Key training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestJournalEntry {
    pub timestamp_ms: u64,
    pub request_id: String,
    pub pack_sha256_a: String,
    pub pack_sha256_b: String,
    pub driver: MotorId,
    pub action: String,
    pub prompt_hash: u64,
    pub uncertainty: f32,
    pub topk_ids_a: Vec<u32>,
    pub topk_probs_a: Vec<f32>,
    pub topk_ids_b: Vec<u32>,
    pub topk_probs_b: Vec<f32>,
    pub hidden_a_2304: Option<Vec<f32>>,
    pub hidden_b_2048: Option<Vec<f32>>,
    pub committed_text: String,
    pub cost: DualCostLedger,
}

/// RAII pause-and-wait guard: holds the callee semaphore permit & tracks caller pause state cleanly.
pub struct DecodePauseGuard {
    pub caller: MotorId,
    pub callee: MotorId,
    pub call_depth: u8,
    _callee_permit: OwnedSemaphorePermit,
}

impl DecodePauseGuard {
    pub fn callee_depth(&self) -> u8 {
        self.call_depth + 1
    }
}

pub struct DualMotorCoordinator {
    ext_sem_a: Arc<Semaphore>,
    callee_sem_a: Arc<Semaphore>,
    ext_sem_b: Arc<Semaphore>,
    callee_sem_b: Arc<Semaphore>,
    pub pack_sha256_a: String,
    pub pack_sha256_b: String,
    pub evoi_cfg: EvoiConfig,
    pub journal_path: Option<PathBuf>,
    journal_lock: Mutex<()>,
    pub platos_key: Option<Arc<PlatosKeyBridge>>,
}

impl DualMotorCoordinator {
    pub fn new(
        ext_slots_a: usize,
        callee_slots_a: usize,
        ext_slots_b: usize,
        callee_slots_b: usize,
        pack_sha256_a: String,
        pack_sha256_b: String,
        journal_path: Option<PathBuf>,
    ) -> Self {
        Self {
            ext_sem_a: Arc::new(Semaphore::new(ext_slots_a.max(1))),
            callee_sem_a: Arc::new(Semaphore::new(callee_slots_a.max(1))),
            ext_sem_b: Arc::new(Semaphore::new(ext_slots_b.max(1))),
            callee_sem_b: Arc::new(Semaphore::new(callee_slots_b.max(1))),
            pack_sha256_a,
            pack_sha256_b,
            evoi_cfg: EvoiConfig::default(),
            journal_path,
            journal_lock: Mutex::new(()),
            platos_key: None,
        }
    }

    pub async fn acquire_external(&self, motor: MotorId) -> Result<OwnedSemaphorePermit> {
        let sem = match motor {
            MotorId::Inkling => Arc::clone(&self.ext_sem_a),
            MotorId::Qwen4 => Arc::clone(&self.ext_sem_b),
        };
        Ok(sem.acquire_owned().await?)
    }

    /// Acquire a deadlock-free depth-1 inter-motor pause-and-wait guard on `caller.peer()`.
    /// Rejects any nested call (`caller_depth >= 1`) to guarantee bipartite DAG acyclicity!
    pub async fn pause_for_peer_call(
        &self,
        caller: MotorId,
        caller_depth: u8,
    ) -> Result<DecodePauseGuard> {
        if caller_depth >= 1 {
            bail!("inter-motor call rejected: depth {caller_depth} violates bipartite depth-1 DAG");
        }
        let callee = caller.peer();
        let sem = match callee {
            MotorId::Inkling => Arc::clone(&self.callee_sem_a),
            MotorId::Qwen4 => Arc::clone(&self.callee_sem_b),
        };
        let permit = sem.acquire_owned().await?;
        Ok(DecodePauseGuard {
            caller,
            callee,
            call_depth: caller_depth,
            _callee_permit: permit,
        })
    }

    /// Run one EVOI step for the driver motor.
    pub fn evaluate_evoi(
        &self,
        state: &mut EvoiState,
        entropy: f32,
        top_k: usize,
        margin: f32,
        loop_js_div: f32,
    ) -> EvoiDecision {
        state.step(&self.evoi_cfg, entropy, top_k, margin, loop_js_div)
    }

    /// Execute `<8 µs` zero-alloc Precision-Weighted UTF-8 Byte-Trie KL-Barycenter fusion.
    pub fn fuse_byte_barycenter(
        &self,
        arena: &mut ByteTrieArena,
        top_a: &[(&[u8], f32)],
        entropy_a: f32,
        top_b: &[(&[u8], f32)],
        entropy_b: f32,
        ledger: &mut DualCostLedger,
    ) -> BarycenterCommit {
        ledger.byte_barycenter_steps += 1;
        arena.fuse(top_a, entropy_a, top_b, entropy_b, 24)
    }

    /// Record a version-pinned paired journal entry for offline Level 3 Plato's Key training.
    pub fn append_journal(&self, entry: &RequestJournalEntry) -> Result<()> {
        let Some(ref path) = self.journal_path else {
            return Ok(());
        };
        let _guard = self.journal_lock.lock();
        if let Some(parent) = Path::new(path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        serde_json::to_writer(&mut f, entry)?;
        f.write_all(b"\n")?;
        Ok(())
    }

    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// Helper to validate and execute a Level 2 pass-boundary handoff packet budget.
    pub fn prepare_handoff(
        &self,
        pkt: &HandoffPacket,
        budget: &mut ThreePoolTokenBudget,
        ledger: &mut DualCostLedger,
    ) -> Option<(usize, String)> {
        let granted = budget.grant_inter_motor(pkt.budget_tokens);
        if granted == 0 {
            return None;
        }
        ledger.handoff_calls += 1;
        let prompt = crate::coupling::LoopDivergenceProbe::render_callee_prompt(pkt);
        Some((granted, prompt))
    }

    pub fn finalize_handoff(
        &self,
        resp: &HandoffResponse,
        budget: &mut ThreePoolTokenBudget,
        ledger: &mut DualCostLedger,
    ) {
        budget.record_inter_motor(resp.tokens_used);
        ledger.motor_b_tokens += resp.tokens_used;
        ledger.motor_b_loop_passes += resp.loop_passes_used;
    }

    pub fn evoi_action_label(action: EvoiAction) -> &'static str {
        match action {
            EvoiAction::None => "none",
            EvoiAction::ByteBarycenter => "byte_barycenter",
            EvoiAction::MotorConsult => "motor_consult",
            EvoiAction::MotorDelegate => "motor_delegate",
        }
    }
}

/// Live Motor B (Looped Qwen4-35B-A3B) Peer Runtime embedded inside Barbatos Twin-Reactor.
/// Services `motor_consult`, `motor_delegate`, standalone `qwen4-35b-a3b`, and EVOI Byte-Trie fusion!
pub struct Qwen4PeerRuntime {
    pub model_name: String,
    pub pack_sha256: String,
    pub ink_sha256: String,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub coordinator: Arc<DualMotorCoordinator>,
    exec: Mutex<Qwen4Executor>,
    /// Multi-slot KV/recurrent pool (`BARBATOS_QWEN4_SLOTS`, default 2): slot 0..N-1 serve concurrent
    /// Qwen4 turns & peer calls with independent GDN/QSA KV + cached Blackwell CUDA Graphs!
    slots: Vec<Mutex<Qwen4SlotStateGpu>>,
    next_slot_rr: std::sync::atomic::AtomicUsize,
    /// Optional Level-3 GPU-resident Plato's Key Bridge (`2304 <-> 2048`, ~18 MiB BF16 VRAM)
    platos_key: Mutex<Option<crate::coupling::PlatosKeyGpu>>,
}

impl Qwen4PeerRuntime {
    pub fn load(
        pack_path: &Path,
        max_ctx: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        let pack = Arc::new(BasaltContainer::open(pack_path)?);
        let qwen_sha = pack
            .sections()
            .get("meta")
            .map(|s| s.sha256_hex())
            .unwrap_or_default();
        let tokenizer = Arc::new(Qwen4Tokenizer::from_assets(&pack.tokenizer_assets()?)?);
        let stream = barbatos_cuda_sys::CudaStream::new()?;
        let weights = Arc::new(Qwen4Weights::load(Arc::clone(&pack), &stream)?);
        let model_name = weights.geometry.model_name.clone();
        let n_slots = std::env::var("BARBATOS_QWEN4_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 4);
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(Mutex::new(Qwen4SlotStateGpu::alloc(&weights, max_ctx, &stream)?));
        }
        let exec = Qwen4Executor::new(weights)?;
        let coordinator = Arc::new(DualMotorCoordinator::new(
            10,
            2,
            4,
            2,
            ink_sha256.clone(),
            qwen_sha.clone(),
            journal_path,
        ));
        Ok(Arc::new(Self {
            model_name,
            pack_sha256: qwen_sha,
            ink_sha256,
            tokenizer,
            coordinator,
            exec: Mutex::new(exec),
            slots,
            next_slot_rr: std::sync::atomic::AtomicUsize::new(0),
            platos_key: Mutex::new(None),
        }))
    }

    /// Load and upload an Open-Channel `v4` pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`).
    pub fn attach_loop_v4_file(&self, adapter_dir: &Path) -> Result<usize> {
        let mut exec = self.exec.lock();
        let adp = Arc::new(crate::qwen4_loop_v4::Qwen4LoopAdapterV4::load(
            adapter_dir,
            &exec.stream,
        )?);
        let vram = adp.total_vram_bytes;
        exec.set_loop_v4_adapter(adp)?;
        Ok(vram)
    }

    /// Load and upload a version-pinned `.pkey` Level-3 Plato's Key Bridge (`2304 <-> 2048`) to GPU.
    pub fn attach_platos_key_file(&self, pkey_path: &Path) -> Result<usize> {
        let bridge = crate::coupling::PlatosKeyBridge::load_file(
            pkey_path,
            Some(&self.ink_sha256),
            Some(&self.pack_sha256),
        )?;
        let exec = self.exec.lock();
        let gpu = crate::coupling::PlatosKeyGpu::upload(&bridge, &exec.stream)?;
        let vram = gpu.vram_bytes();
        *self.platos_key.lock() = Some(gpu);
        Ok(vram)
    }

    pub fn platos_key_loaded(&self) -> bool {
        self.platos_key.lock().is_some()
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn graph_stats(&self) -> (u64, u64) {
        let mut caps = 0u64;
        let mut reps = 0u64;
        for s in &self.slots {
            if let Some(g) = s.try_lock() {
                caps += g.graph_captures;
                reps += g.graph_replays;
            }
        }
        (caps, reps)
    }

    /// Pick a free chat/peer slot index (preferring an unlocked slot with matching prompt prefix,
    /// else round-robin). When `n >= 2`, strictly reserves `slots[n - 1]` for `eval_topk_sync`
    /// so standalone Qwen4 chats can never clobber a live Dual-Barycenter KV state!
    fn pick_slot_idx(&self, prompt_ids: &[u32]) -> usize {
        let n = self.slots.len();
        if n <= 1 {
            return 0;
        }
        let pool = n - 1;
        // Prefer an unlocked slot in 0..pool that already holds a long shared prefix!
        let mut best_free: Option<(usize, usize)> = None;
        for i in 0..pool {
            if let Some(g) = self.slots[i].try_lock() {
                let common = g
                    .prefix_tokens
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if best_free.map(|(_, c)| common > c).unwrap_or(true) {
                    best_free = Some((i, common));
                }
            }
        }
        if let Some((idx, _)) = best_free {
            return idx;
        }
        self.next_slot_rr
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % pool
    }

    /// Run a complete greedy/low-temp generation turn on Motor B (Looped Qwen4-35B-A3B).
    /// Returns `(generated_text, tokens_generated, tok_per_sec, loop_passes_used)`.
    pub fn generate_chat_sync(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
    ) -> Result<(String, usize, f64, usize)> {
        let mut full = String::new();
        let (ntok, tps, passes, _prompt_toks) = self.generate_chat_streaming_sync(
            messages,
            max_tokens,
            reasoning_effort,
            passes_override,
            |delta, _is_reasoning| full.push_str(delta),
        )?;
        Ok((full, ntok, tps, passes))
    }

    /// Streaming generation on Motor B (Looped Qwen4-35B-A3B) with live `<think>...</think>` splitting.
    /// Calls `on_delta(text, is_reasoning)` as each token decodes.
    /// Returns `(tokens_generated, tok_per_sec, loop_passes_used, prompt_tokens)`.
    pub fn generate_chat_streaming_sync<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        mut on_delta: F,
    ) -> Result<(usize, f64, usize, usize)>
    where
        F: FnMut(&str, bool),
    {
        let opts = ChatTemplateOptions {
            reasoning_effort: reasoning_effort.to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        let rendered = self.tokenizer.render_chat_prompt(messages, &opts);
        let prompt_ids = self.tokenizer.encode(&rendered, true);
        let prompt_len = prompt_ids.len();

        let slot_idx = self.pick_slot_idx(&prompt_ids);
        let mut slot = self.slots[slot_idx].lock();
        let active_passes;
        let t0 = std::time::Instant::now();
        let mut out_ids = Vec::with_capacity(max_tokens);
        let mut next = {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, 3);
            }
            active_passes = exec.loop_cfg.passes;
            let restored = slot.try_restore_prefix_snap(&prompt_ids, active_passes, &exec.stream)?;
            let summary = if let Some(snap_pos) = restored {
                exec.forward_tokens_topk(&mut slot, &prompt_ids[snap_pos..], 8, false)?
            } else {
                slot.reset(&exec.stream)?;
                // Snapshot at 4-token-aligned end of first message (system prompt) for instant warm prefix reuse!
                let snap_pos = if prompt_ids.len() >= 128 {
                    let im_end = self.tokenizer.im_end_id;
                    prompt_ids
                        .iter()
                        .position(|&id| id == im_end)
                        .map(|i| ((i + 1) / 4) * 4)
                        .filter(|&p| p >= 64 && p + 4 < prompt_ids.len())
                } else {
                    None
                };
                if let Some(sp) = snap_pos {
                    let _ = exec.forward_tokens_topk(&mut slot, &prompt_ids[..sp], 1, false)?;
                    slot.save_prefix_snap(&prompt_ids[..sp], active_passes, &exec.stream)?;
                    exec.forward_tokens_topk(&mut slot, &prompt_ids[sp..], 8, false)?
                } else {
                    exec.forward_tokens_topk(&mut slot, &prompt_ids, 8, false)?
                }
            };
            slot.prefix_tokens = prompt_ids.clone();
            exec.loop_cfg.passes = orig_passes;
            summary.token_ids.first().copied().unwrap_or(self.tokenizer.eos_token_id)
        };
        let mut in_think = rendered.ends_with("<think>\n") || rendered.ends_with("<think>");
        let mut utf8_buf: Vec<u8> = Vec::with_capacity(64);
        let mut tag_buf = String::with_capacity(64);
        let mut step_toks = 0usize;
        while step_toks < max_tokens {
            if next == self.tokenizer.eos_token_id || next == self.tokenizer.im_end_id {
                break;
            }
            out_ids.push(next);
            step_toks += 1;

            // O(1) amortized incremental UTF-8 decode + split-<think>/</think> tag guard
            utf8_buf.extend_from_slice(self.tokenizer.token_bytes(next));
            let valid_len = match std::str::from_utf8(&utf8_buf) {
                Ok(_) => utf8_buf.len(),
                Err(e) => e.valid_up_to(),
            };
            if valid_len > 0 {
                let piece = std::str::from_utf8(&utf8_buf[..valid_len]).unwrap_or("");
                tag_buf.push_str(piece);
                utf8_buf.drain(..valid_len);

                loop {
                    let needle = if in_think { "</think>" } else { "<think>" };
                    if let Some(idx) = tag_buf.find(needle) {
                        let before = &tag_buf[..idx];
                        if !before.is_empty() {
                            on_delta(before, in_think);
                        }
                        in_think = !in_think;
                        let mut rest_start = idx + needle.len();
                        if !in_think {
                            while tag_buf[rest_start..].starts_with('\n') {
                                rest_start += 1;
                            }
                        } else if tag_buf[rest_start..].starts_with('\n') {
                            rest_start += 1;
                        }
                        tag_buf.drain(..rest_start);
                        continue;
                    }
                    // Hold back any trailing partial prefix of `needle` (e.g. "</", "</thi") so
                    // split special tags never leak to the client!
                    let mut hold = 0usize;
                    let max_prefix = (needle.len() - 1).min(tag_buf.len());
                    for k in (1..=max_prefix).rev() {
                        if tag_buf.is_char_boundary(tag_buf.len() - k)
                            && tag_buf.ends_with(&needle[..k])
                        {
                            hold = k;
                            break;
                        }
                    }
                    let emit_len = tag_buf.len() - hold;
                    if emit_len > 0 {
                        on_delta(&tag_buf[..emit_len], in_think);
                        tag_buf.drain(..emit_len);
                    }
                    break;
                }
            }

            if step_toks >= max_tokens {
                break;
            }
            // Acquire `exec` per decode step so sibling Qwen4 slots interleave cleanly without head-of-line blocking!
            next = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, 3);
                }
                let summary = exec.forward_tokens_topk(&mut slot, &[next], 8, false)?;
                exec.loop_cfg.passes = orig_passes;
                summary.token_ids.first().copied().unwrap_or(self.tokenizer.eos_token_id)
            };
        }
        if !tag_buf.is_empty() {
            on_delta(&tag_buf, in_think);
        }
        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        Ok((out_ids.len(), out_ids.len() as f64 / elapsed, active_passes, prompt_len))
    }

    /// Evaluate next-token GPU Top-K ($K \le 64$) + entropy + optional hidden state on Motor B
    /// for EVOI Byte-Trie KL-Barycenter fusion! Uses dedicated tail slot `slots.len() - 1`.
    pub fn eval_topk_sync(
        &self,
        tokens: &[u32],
        reset_first: bool,
        k: usize,
        capture_hidden: bool,
    ) -> Result<TopKLogitSummary> {
        let bary_idx = self.slots.len() - 1;
        let mut slot = self.slots[bary_idx].lock();
        let mut exec = self.exec.lock();
        if reset_first {
            slot.reset(&exec.stream)?;
        }
        exec.forward_tokens_topk(&mut slot, tokens, k, capture_hidden)
    }

    /// Service a deadlock-free depth-1 `motor_consult` or `motor_delegate` call from Motor A!
    pub async fn handle_peer_call(
        self: &Arc<Self>,
        query: &str,
        budget_tokens: usize,
        is_delegate: bool,
    ) -> Result<String> {
        let _guard = self.coordinator.pause_for_peer_call(MotorId::Inkling, 0).await?;
        let peer = Arc::clone(self);
        let q = query.to_string();
        let passes = if is_delegate { Some(2) } else { Some(2) };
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
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(q),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
            ];
            peer.generate_chat_sync(&msgs, budget_tokens, effort, passes)
        })
        .await??;
        Ok(res.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bipartite_semaphores_never_deadlock_under_16_way_bidirectional_stress() {
        let coord = Arc::new(DualMotorCoordinator::new(
            4, 2, 4, 2, "shaA".into(), "shaB".into(), None,
        ));
        let mut handles = Vec::new();
        for i in 0..16 {
            let c = Arc::clone(&coord);
            let driver = if i % 2 == 0 { MotorId::Inkling } else { MotorId::Qwen4 };
            handles.push(tokio::spawn(async move {
                let _ext = c.acquire_external(driver).await.unwrap();
                let guard = c.pause_for_peer_call(driver, 0).await.unwrap();
                assert_eq!(guard.callee_depth(), 1);
                // Nested depth-1 call MUST be rejected (prevents any cycle!)
                assert!(c.pause_for_peer_call(guard.callee, guard.callee_depth()).await.is_err());
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
                drop(guard);
            }));
        }
        for h in handles {
            h.await.unwrap();
        }
    }

    #[test]
    fn three_pool_budget_strictly_protects_answer_floor() {
        let mut b = ThreePoolTokenBudget::new(1024, 256, 512);
        b.record_caller_reasoning(600);
        // Only 1024 - 256 - 600 = 168 tokens left before answer floor
        assert_eq!(b.grant_inter_motor(300), 168);
        b.record_inter_motor(168);
        assert_eq!(b.grant_inter_motor(100), 0);
        assert_eq!(b.remaining_answer_budget(), 256);
    }
}
