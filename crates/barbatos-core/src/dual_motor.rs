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
use crate::qwen4_executor::{Qwen4Executor, Qwen4SamplingParams, Qwen4SlotStateGpu, TopKLogitSummary};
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
    #[serde(default)]
    pub reserved_inter_motor: usize,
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
            reserved_inter_motor: 0,
            answer_tokens_used: 0,
        }
    }

    /// Maximum tokens still grantable to an inter-motor call without touching `guaranteed_answer_floor`.
    pub fn remaining_inter_motor_budget(&self) -> usize {
        let non_answer_cap = self.total_max_tokens.saturating_sub(self.guaranteed_answer_floor);
        let non_answer_used = self
            .caller_reasoning_used
            .saturating_add(self.inter_motor_used)
            .saturating_add(self.reserved_inter_motor);
        let room_total = non_answer_cap.saturating_sub(non_answer_used);
        let room_pool = self
            .max_inter_motor_tokens
            .saturating_sub(self.inter_motor_used.saturating_add(self.reserved_inter_motor));
        room_total.min(room_pool)
    }

    /// Reserve up to `requested` tokens for an inter-motor call; returns granted cap (0 if exhausted).
    /// Accounts for the reservation immediately in `reserved_inter_motor` so overlapping grants
    /// cannot over-commit past `max_inter_motor_tokens` or `guaranteed_answer_floor`.
    pub fn grant_inter_motor(&mut self, requested: usize) -> usize {
        let granted = requested.min(self.remaining_inter_motor_budget());
        self.reserved_inter_motor = self.reserved_inter_motor.saturating_add(granted);
        granted
    }

    pub fn record_inter_motor(&mut self, tokens: usize) {
        self.reserved_inter_motor = self.reserved_inter_motor.saturating_sub(tokens);
        self.inter_motor_used = self.inter_motor_used.saturating_add(tokens);
    }

    /// Settle a previously granted inter-motor call by releasing `granted` from `reserved_inter_motor`
    /// and recording actual `used` tokens.
    pub fn settle_inter_motor(&mut self, granted: usize, used: usize) {
        self.reserved_inter_motor = self.reserved_inter_motor.saturating_sub(granted);
        self.inter_motor_used = self.inter_motor_used.saturating_add(used);
    }

    pub fn record_caller_reasoning(&mut self, tokens: usize) {
        let non_answer_cap = self.total_max_tokens.saturating_sub(self.guaranteed_answer_floor);
        let max_reasoning = non_answer_cap
            .saturating_sub(self.inter_motor_used)
            .saturating_sub(self.reserved_inter_motor);
        self.caller_reasoning_used = self
            .caller_reasoning_used
            .saturating_add(tokens)
            .min(max_reasoning.max(self.caller_reasoning_used));
    }

    pub fn record_answer(&mut self, tokens: usize) {
        self.answer_tokens_used = self.answer_tokens_used.saturating_add(tokens);
    }

    pub fn remaining_answer_budget(&self) -> usize {
        let used = self
            .caller_reasoning_used
            .saturating_add(self.inter_motor_used)
            .saturating_add(self.reserved_inter_motor)
            .saturating_add(self.answer_tokens_used);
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

    /// Synchronously acquire a deadlock-free depth-1 callee permit on `caller.peer()` for blocking
    /// inter-motor call sites (such as `eval_topk_sync`).
    pub fn acquire_callee_blocking(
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
        let permit = match sem.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(tokio::sync::TryAcquireError::Closed) => bail!("callee semaphore closed"),
            Err(tokio::sync::TryAcquireError::NoPermits) => {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                        tokio::task::block_in_place(|| handle.block_on(sem.acquire_owned()))?
                    } else {
                        loop {
                            match sem.clone().try_acquire_owned() {
                                Ok(p) => break p,
                                Err(tokio::sync::TryAcquireError::NoPermits) => {
                                    std::thread::sleep(std::time::Duration::from_millis(1));
                                }
                                Err(tokio::sync::TryAcquireError::Closed) => {
                                    bail!("callee semaphore closed");
                                }
                            }
                        }
                    }
                } else {
                    loop {
                        match sem.clone().try_acquire_owned() {
                            Ok(p) => break p,
                            Err(tokio::sync::TryAcquireError::NoPermits) => {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            }
                            Err(tokio::sync::TryAcquireError::Closed) => {
                                bail!("callee semaphore closed");
                            }
                        }
                    }
                }
            }
        };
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

struct Qwen4BatchReq {
    // Safety: Submitting thread holds exclusive lock on `self.slots[slot_idx]` and blocks
    // synchronously on `reply` until the leader releases `&mut Qwen4SlotStateGpu` and signals.
    slot_ptr: *mut Qwen4SlotStateGpu,
    history_ptr: *const u32,
    history_len: usize,
    token: u32,
    max_drafts: usize,
    sampling: Qwen4SamplingParams,
    passes_override: Option<usize>,
    is_background: bool,
    reply: Arc<(
        std::sync::Mutex<Option<Result<crate::qwen4_executor::Qwen4SpecStepResult, String>>>,
        std::sync::Condvar,
    )>,
}

unsafe impl Send for Qwen4BatchReq {}

/// RAII guard for a popped batch of `Qwen4BatchReq`: if the leader unwinds/panics before
/// delivering replies, every remaining follower is immediately woken with an error instead
/// of deadlocking indefinitely on its condvar.
struct BatchReplyGuard(Vec<Qwen4BatchReq>);

impl Drop for BatchReplyGuard {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            let mut r = req.reply.0.lock().unwrap_or_else(|e| e.into_inner());
            if r.is_none() {
                *r = Some(Err("qwen4 batch leader panicked".to_string()));
            }
            req.reply.1.notify_one();
        }
    }
}

/// Incrementally decode UTF-8 bytes from `buf` into `out`.
/// Valid prefixes are emitted immediately; invalid byte sequences (`error_len().is_some()`)
/// emit `'\u{FFFD}'` and drain the invalid bytes so the stream never permanently stalls;
/// incomplete trailing multi-byte sequences (`error_len().is_none()`) remain buffered for
/// subsequent tokens. Returns `true` if any bytes were appended to `out`.
fn decode_utf8_incremental(buf: &mut Vec<u8>, out: &mut String) -> bool {
    let before = out.len();
    while !buf.is_empty() {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&buf[..valid]).unwrap();
                    out.push_str(s);
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..valid + bad_len);
                } else {
                    if valid > 0 {
                        buf.drain(..valid);
                    }
                    break;
                }
            }
        }
    }
    out.len() > before
}

struct Qwen4BatchQueue {
    leader_active: bool,
    queue: std::collections::VecDeque<Qwen4BatchReq>,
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
}

impl Default for Qwen4TirOptions {
    fn default() -> Self {
        let env_enabled = std::env::var("BARBATOS_QWEN4_TIR")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
            .unwrap_or(true);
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
        }
    }
}

const QWEN4_LOOP_SINGLE_TOK_CAP: usize = 24;
const QWEN4_LOOP_WINDOW: usize = 512;
const QWEN4_LOOP_MIN_SPAN: usize = 64;
const QWEN4_LOOP_MAX_PERIOD: usize = 128;
const QWEN4_MAX_TOOL_CALL_BUF_BYTES: usize = 65_536;

fn detect_qwen4_token_cycle(ids: &[u32], min_span: usize, max_period: usize) -> usize {
    let n = ids.len();
    if n < min_span {
        return 0;
    }
    let upper = max_period.min(n / 4);
    for p in 1..=upper {
        let reps = 4.max(min_span.div_ceil(p));
        let span = p * reps;
        if n < span {
            continue;
        }
        let unit = &ids[n - p..];
        if (1..reps).all(|k| &ids[n - (k + 1) * p..n - k * p] == unit) {
            return p;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen4GuardAction {
    None,
    ForceCloseThink { reason: &'static str, detail: usize },
    StopLoop { reason: &'static str, detail: usize },
}

#[derive(Debug)]
struct Qwen4LoopGuard {
    reasoning_tokens: usize,
    total_reasoning_tokens: usize,
    budget: Option<usize>,
    per_hop_budget: Option<usize>,
    cumulative_budget: Option<usize>,
    wrapped_think: bool,
    last_in_think: bool,
    run_id: Option<u32>,
    run_n: usize,
    tail: Vec<u32>,
}

impl Qwen4LoopGuard {
    fn new(budget: Option<usize>, initial_in_think: bool) -> Self {
        let clean = budget.filter(|&b| b > 0);
        Self {
            reasoning_tokens: 0,
            total_reasoning_tokens: 0,
            budget: clean,
            per_hop_budget: clean,
            cumulative_budget: clean.map(|b| b.saturating_mul(4)),
            wrapped_think: false,
            last_in_think: initial_in_think,
            run_id: None,
            run_n: 0,
            tail: Vec::with_capacity(QWEN4_LOOP_WINDOW),
        }
    }

    fn reset_window(&mut self) {
        self.run_id = None;
        self.run_n = 0;
        self.tail.clear();
    }

    /// Reset per-hop reasoning counter and repetition window after an in-loop TIR hop returns
    /// fresh tool results so post-hop synthesis (e.g. after `fork_think` or `read_file`) does
    /// not get prematurely forced out of `<think>` by tokens spent on earlier hops, while still
    /// enforcing a cumulative turn ceiling (`4 * per_hop_budget`).
    fn reset_for_tir_hop(&mut self) {
        self.reset_window();
        self.reasoning_tokens = 0;
        self.wrapped_think = false;
        self.budget = self.per_hop_budget;
    }

    fn on_token(&mut self, tok: u32, in_think: bool, allow_wrap: bool) -> Qwen4GuardAction {
        if in_think != self.last_in_think {
            self.last_in_think = in_think;
            self.reset_window();
        }
        if in_think {
            self.reasoning_tokens += 1;
            self.total_reasoning_tokens += 1;
        }
        if self.run_id == Some(tok) {
            self.run_n += 1;
        } else {
            self.run_id = Some(tok);
            self.run_n = 1;
        }
        self.tail.push(tok);
        if self.tail.len() > QWEN4_LOOP_WINDOW {
            let drain = self.tail.len() - QWEN4_LOOP_WINDOW;
            self.tail.drain(0..drain);
        }

        let single_hit = self.run_n >= QWEN4_LOOP_SINGLE_TOK_CAP;
        let cycle_p = if !single_hit && self.tail.len() >= QWEN4_LOOP_MIN_SPAN {
            detect_qwen4_token_cycle(&self.tail, QWEN4_LOOP_MIN_SPAN, QWEN4_LOOP_MAX_PERIOD)
        } else {
            0
        };
        let hop_budget_hit = in_think
            && !self.wrapped_think
            && self.budget.map_or(false, |b| self.reasoning_tokens >= b);
        let cum_budget_hit = in_think
            && !self.wrapped_think
            && self
                .cumulative_budget
                .map_or(false, |cb| self.total_reasoning_tokens >= cb);
        let budget_hit = hop_budget_hit || cum_budget_hit;

        if single_hit || cycle_p > 0 || budget_hit {
            let (reason, detail) = if single_hit {
                ("single_token_repeat", self.run_n)
            } else if cycle_p > 0 {
                ("token_cycle", cycle_p)
            } else if cum_budget_hit && !hop_budget_hit {
                ("cumulative_reasoning_budget", self.total_reasoning_tokens)
            } else {
                ("reasoning_budget", self.reasoning_tokens)
            };
            if in_think && !self.wrapped_think {
                if !allow_wrap {
                    return Qwen4GuardAction::None;
                }
                self.wrapped_think = true;
                self.budget = None;
                self.last_in_think = false;
                self.reset_window();
                return Qwen4GuardAction::ForceCloseThink { reason, detail };
            }
            self.reset_window();
            return Qwen4GuardAction::StopLoop { reason, detail };
        }
        Qwen4GuardAction::None
    }
}

/// Live Motor B (Looped Qwen4-35B-A3B) Peer Runtime embedded inside Barbatos Twin-Reactor
/// or hosted standalone (`barbatos serve --model Qwen4-...basalt`).
/// Services `motor_consult`, `motor_delegate`, standalone `qwen4-35b-a3b`, and EVOI Byte-Trie fusion!
pub struct Qwen4PeerRuntime {
    pub model_name: String,
    pub max_ctx: usize,
    pub pack_sha256: String,
    pub ink_sha256: String,
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub coordinator: Arc<DualMotorCoordinator>,
    exec: parking_lot::FairMutex<Qwen4Executor>,
    /// Multi-slot KV/recurrent pool (`BARBATOS_QWEN4_SLOTS`, default 5 dual / 12 standalone):
    /// concurrent Qwen4 chat lanes with independent GDN/QSA KV + true continuous batching!
    slots: Vec<Mutex<Qwen4SlotStateGpu>>,
    slot_pick_mu: Mutex<()>,
    next_slot_rr: std::sync::atomic::AtomicUsize,
    active_turns: std::sync::atomic::AtomicUsize,
    interactive_turns: std::sync::atomic::AtomicUsize,
    prefilling_turns: std::sync::atomic::AtomicUsize,
    decoding_turns: std::sync::atomic::AtomicUsize,
    batch_q: std::sync::Mutex<Qwen4BatchQueue>,
    batch_cv: std::sync::Condvar,
    batch_steps: std::sync::atomic::AtomicU64,
    batch_tokens: std::sync::atomic::AtomicU64,
    /// Cached `Qwen4Executor::df2_max_batch` (`BARBATOS_DF2_MAX_BATCH`) for lock-free batch policy lookup.
    df2_max_batch: usize,
    /// Optional Level-3 GPU-resident Plato's Key Bridge (`2304 <-> 2048`, ~18 MiB BF16 VRAM)
    platos_key: Mutex<Option<crate::coupling::PlatosKeyGpu>>,
    /// Optional isolated `0600` Unix-socket Tier-1 TIR worker client (`tir_worker.py`).
    worker_client: Mutex<Option<Arc<barbatos_tir::TirWorkerClient>>>,
    /// Lock-free / non-blocking snapshot of DFlash2 telemetry so `/v1/status` never stalls on `exec.lock()`.
    dflash2_stats_cache: Mutex<Option<(u64, u64, u64, u64)>>,
    /// Active default loop passes (`1..=3`) cached lock-free for slot picking & `/v1/status`.
    default_passes: std::sync::atomic::AtomicUsize,
    /// Maximum loop passes (`1..=3`) that GPU slot & snapshot buffers were allocated for.
    max_passes: usize,
    /// When true (Dual-Motor mode), reserves `slots[n-1]` (capped at 65K ctx) for inter-motor calls.
    /// When false (standalone Qwen4 mode), ALL `n` slots are full-context chat lanes!
    reserve_peer_slot: bool,
    /// Live zero-restart `BARBRSI2` surgical MoE expert overlay registry for Qwen4-35B-A3B.
    rsi_overlays: Arc<barbatos_rsi::DynamicOverlayRegistry>,
}

impl Qwen4PeerRuntime {
    pub fn load(
        pack_path: &Path,
        max_ctx: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_with_max_passes(pack_path, max_ctx, 3, ink_sha256, journal_path)
    }

    pub fn load_with_max_passes(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_inner(pack_path, max_ctx, max_passes, ink_sha256, journal_path, true)
    }

    /// Load standalone Qwen4-35B-A3B without Motor A (Inkling): allocates ALL `BARBATOS_QWEN4_SLOTS`
    /// (default 12 in standalone mode, up to 32) at full `max_ctx` with zero reserved peer tail slot.
    pub fn load_standalone_with_max_passes(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        journal_path: Option<PathBuf>,
    ) -> Result<Arc<Self>> {
        Self::load_inner(pack_path, max_ctx, max_passes, String::new(), journal_path, false)
    }

    fn load_inner(
        pack_path: &Path,
        max_ctx: usize,
        max_passes: usize,
        ink_sha256: String,
        journal_path: Option<PathBuf>,
        reserve_peer_slot: bool,
    ) -> Result<Arc<Self>> {
        let max_passes = max_passes.clamp(1, 3);
        let pack = Arc::new(BasaltContainer::open(pack_path)?);
        let qwen_sha = pack
            .sections()
            .get("meta")
            .map(|s| s.sha256_hex())
            .unwrap_or_default();
        let tokenizer = Arc::new(Qwen4Tokenizer::from_assets(&pack.tokenizer_assets()?)?);
        let stream = barbatos_cuda_sys::CudaStream::new()?;
        let weights = Arc::new(Qwen4Weights::load(Arc::clone(&pack), &stream)?);
        let nvfp4_end = weights
            .layers
            .iter()
            .take_while(|l| l.experts_quant_type == 40)
            .count() as u16;
        let rsi_geom = barbatos_rsi::RsiGeometry {
            num_layers: weights.geometry.n_layers as u16,
            experts_per_layer: weights.geometry.n_expert as u16,
            n_embd: weights.geometry.n_embd as u32,
            n_ff_exp: weights.geometry.n_ff_exp as u32,
            nvfp4_layer_end: nvfp4_end,
        };
        let rsi_overlays = Arc::new(barbatos_rsi::DynamicOverlayRegistry::new(
            rsi_geom,
            weights.base_expert_ptrs.clone(),
        )?);
        let model_name = weights.geometry.model_name.clone();
        let default_slots = if cfg!(target_os = "macos") {
            1
        } else if reserve_peer_slot {
            5
        } else {
            12
        };
        let n_slots = std::env::var("BARBATOS_QWEN4_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_slots)
            .clamp(1, 32);
        let mut slots = Vec::with_capacity(n_slots);
        let mut chat_max_ctx = max_ctx;
        for idx in 0..n_slots {
            // In Dual-Motor mode (reserve_peer_slot && n_slots >= 2), the last slot is dedicated
            // exclusively to `eval_topk_sync` (Dual-Barycenter); capping it at 65K saves ~4.75 GiB VRAM!
            let slot_ctx = if reserve_peer_slot && n_slots >= 2 && idx == n_slots - 1 {
                max_ctx.min(65536)
            } else {
                max_ctx
            };
            let s = Qwen4SlotStateGpu::alloc_for_passes(&weights, slot_ctx, max_passes, &stream)?;
            if idx == 0 {
                chat_max_ctx = s.max_ctx;
            }
            slots.push(Mutex::new(s));
        }
        let exec = Qwen4Executor::new_with_max_passes(weights, max_passes)?;
        let init_passes = exec.loop_cfg.passes.clamp(1, max_passes);
        let df2_max_batch = exec.df2_max_batch;
        // Match `ext_slots_b` and `callee_slots_b` to actual physical slots.
        let ext_slots_b = if !reserve_peer_slot || n_slots <= 1 {
            n_slots.max(1)
        } else {
            n_slots - 1
        };
        let callee_slots_b = 1;
        let coordinator = Arc::new(DualMotorCoordinator::new(
            10,
            2,
            ext_slots_b,
            callee_slots_b,
            ink_sha256.clone(),
            qwen_sha.clone(),
            journal_path,
        ));
        Ok(Arc::new(Self {
            model_name,
            max_ctx: chat_max_ctx,
            pack_sha256: qwen_sha,
            ink_sha256,
            tokenizer,
            coordinator,
            exec: parking_lot::FairMutex::new(exec),
            slots,
            slot_pick_mu: Mutex::new(()),
            next_slot_rr: std::sync::atomic::AtomicUsize::new(0),
            active_turns: std::sync::atomic::AtomicUsize::new(0),
            interactive_turns: std::sync::atomic::AtomicUsize::new(0),
            prefilling_turns: std::sync::atomic::AtomicUsize::new(0),
            decoding_turns: std::sync::atomic::AtomicUsize::new(0),
            batch_q: std::sync::Mutex::new(Qwen4BatchQueue {
                leader_active: false,
                queue: std::collections::VecDeque::with_capacity(16),
            }),
            batch_cv: std::sync::Condvar::new(),
            batch_steps: std::sync::atomic::AtomicU64::new(0),
            batch_tokens: std::sync::atomic::AtomicU64::new(0),
            df2_max_batch,
            platos_key: Mutex::new(None),
            worker_client: Mutex::new(None),
            dflash2_stats_cache: Mutex::new(None),
            default_passes: std::sync::atomic::AtomicUsize::new(init_passes),
            max_passes,
            reserve_peer_slot,
            rsi_overlays,
        }))
    }

    /// List all mounted Qwen4 `BARBRSI2` surgical MoE expert overlays.
    pub fn list_rsi_overlays(&self) -> Vec<barbatos_rsi::OverlayInfo> {
        self.rsi_overlays.list_overlays()
    }

    /// Load and mount a live Qwen4 `BARBRSI2` bundle onto GPU without restarting Barbatos.
    pub fn load_rsi_overlay(&self, bundle_path: &Path) -> Result<barbatos_rsi::OverlayInfo> {
        let bundle = barbatos_rsi::DynamicDeltaBundle::load_binary(bundle_path)?;
        let stream = barbatos_cuda_sys::CudaStream::new()?;
        self.rsi_overlays.mount_bundle_gpu(bundle, &stream)
    }

    pub fn promote_rsi_overlay(&self, id: barbatos_rsi::OverlayId) -> Result<()> {
        self.rsi_overlays.promote(id)
    }

    pub fn rollback_rsi_to_base(&self) {
        self.rsi_overlays.rollback_to_base();
    }

    pub fn pin_rsi_overlay(&self, id: barbatos_rsi::OverlayId, holder: &str) -> Result<()> {
        self.rsi_overlays.pin(id, holder)
    }

    pub fn unpin_rsi_overlay(&self, id: barbatos_rsi::OverlayId, holder: &str) -> bool {
        self.rsi_overlays.unpin(id, holder)
    }

    pub fn unload_rsi_overlay(&self, id: barbatos_rsi::OverlayId) -> Result<()> {
        let removed = self.rsi_overlays.unload(id)?;
        if !removed {
            anyhow::bail!("unknown Qwen4 overlay id {}", id.0);
        }
        Ok(())
    }

    /// Load and upload an Open-Channel `v4` pure-recurrence loop adapter (`Looped-Qwen4-35B-A3B`).
    pub fn attach_loop_v4_file(&self, adapter_dir: &Path) -> Result<usize> {
        if self.max_passes <= 1 {
            anyhow::bail!(
                "cannot attach v4 loop adapter when Qwen4PeerRuntime was allocated with max_passes=1"
            );
        }
        let mut exec = self.exec.lock();
        let adp = Arc::new(crate::qwen4_loop_v4::Qwen4LoopAdapterV4::load(
            adapter_dir,
            &exec.stream,
        )?);
        let vram = adp.total_vram_bytes;
        exec.set_loop_v4_adapter(adp)?;
        self.default_passes.store(
            exec.loop_cfg.passes.clamp(1, 3),
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(vram)
    }

    /// Load and attach `RadixArk/Qwen4-35B-A3B-Dflash2` GPU speculative drafter onto Motor B.
    pub fn attach_dflash2_dir(&self, dir: &Path) -> Result<u64> {
        let mut exec = self.exec.lock();
        let vram = exec.attach_dflash2(dir)?;
        *self.dflash2_stats_cache.lock() = Some((0, 0, 0, 0));
        Ok(vram)
    }

    /// Return `(continuous_batch_steps, continuous_batch_tokens)` executed across multi-lane Qwen4 batches (`B >= 2`).
    pub fn continuous_batch_stats(&self) -> (u64, u64) {
        (
            self.batch_steps.load(std::sync::atomic::Ordering::Relaxed),
            self.batch_tokens.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Active `TurnPriority::Interactive` Qwen4 turns currently running.
    pub fn interactive_turns_count(&self) -> usize {
        self.interactive_turns
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Configured `df2_max_batch` (`BARBATOS_DF2_MAX_BATCH`) governing batched DFlash2 tap capture and policy cap.
    pub fn df2_max_batch(&self) -> usize {
        self.df2_max_batch
    }

    /// Adaptive `B -> n_drafts` policy cap wired to `df2_max_batch` (benchmark-tuned on Blackwell SM 12.0):
    /// - `B = 1` -> `QDF2_MAX_DRAFTS` (7 drafts / K=8)
    /// - `2 <= B <= df2_max_batch.min(QWEN4_BATCH_SPEC_MAX_B)`:
    ///   - `B = 2..=5`: 2 drafts (`K=3`, peak aggregate + per-lane tok/s across C=2..5)
    ///   - `B = 6`: 1 draft (`K=2`)
    /// - `B > df2_max_batch` -> 0 drafts (`K=1`, no tap commit overhead)
    /// Explicit `BARBATOS_QWEN4_BATCH_DRAFTS=0..3` still overrides `B >= 2` when `B <= df2_max_batch`.
    pub(crate) fn adaptive_batch_draft_cap(
        b_len: usize,
        df2_max_batch: usize,
        env_override: Option<usize>,
    ) -> usize {
        if b_len <= 1 {
            return crate::QDF2_MAX_DRAFTS;
        }
        let spec_cap = df2_max_batch.min(crate::qwen4_executor::QWEN4_BATCH_SPEC_MAX_B);
        if b_len > spec_cap {
            return 0;
        }
        if let Some(d) = env_override {
            return d.min(crate::qwen4_executor::QWEN4_BATCH_SPEC_MAX_K - 1);
        }
        match b_len {
            2..=4 => 2,
            5..=6 => 1,
            _ => 0,
        }
    }

    /// Submit one decode step from a concurrently decoding Qwen4 lane into the
    /// leader-follower continuous batching coordinator (`B = 2..=12` lanes share 1 weight pass,
    /// with Batched DFlash2 speculative decoding `K = 2..=4` up to `df2_max_batch` when all lanes are spec-ready!).
    #[allow(clippy::too_many_arguments)]
    fn submit_batch_step(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        token: u32,
        history: &[u32],
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        passes_override: Option<usize>,
        is_background: bool,
    ) -> Result<crate::qwen4_executor::Qwen4SpecStepResult> {
        let reply = Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
        let req = Qwen4BatchReq {
            slot_ptr: slot as *mut Qwen4SlotStateGpu,
            history_ptr: history.as_ptr(),
            history_len: history.len(),
            token,
            max_drafts,
            sampling,
            passes_override,
            is_background,
            reply: Arc::clone(&reply),
        };
        let is_leader = {
            let mut st = self.batch_q.lock().unwrap();
            if is_background {
                st.queue.push_back(req);
            } else {
                // Insert interactive turns ahead of queued background turns while preserving FIFO among interactives.
                let pos = st
                    .queue
                    .iter()
                    .position(|r| r.is_background)
                    .unwrap_or(st.queue.len());
                st.queue.insert(pos, req);
            }
            if !st.leader_active {
                st.leader_active = true;
                true
            } else {
                let target = self
                    .decoding_turns
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .clamp(1, self.num_chat_lanes().clamp(1, crate::qwen4_executor::QWEN4_MAX_BATCH_DECODE));
                if st.queue.len() >= target {
                    self.batch_cv.notify_all();
                }
                false
            }
        };

        if is_leader {
            struct LeaderGuard<'a> {
                rt: &'a Qwen4PeerRuntime,
                armed: bool,
            }
            impl Drop for LeaderGuard<'_> {
                fn drop(&mut self) {
                    if !self.armed {
                        return;
                    }
                    let mut st = self.rt.batch_q.lock().unwrap_or_else(|e| e.into_inner());
                    st.leader_active = false;
                    while let Some(rem) = st.queue.pop_front() {
                        let mut r = rem.reply.0.lock().unwrap_or_else(|e| e.into_inner());
                        if r.is_none() {
                            *r = Some(Err("qwen4 batch leader aborted".to_string()));
                        }
                        rem.reply.1.notify_one();
                    }
                }
            }
            let mut guard = LeaderGuard {
                rt: self,
                armed: true,
            };

            static DISABLE_BATCH_SPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_batch_spec = !*DISABLE_BATCH_SPEC.get_or_init(|| {
                std::env::var("BARBATOS_QWEN4_DISABLE_BATCH_SPEC").is_ok()
            });
            let max_b = self
                .num_chat_lanes()
                .clamp(1, crate::qwen4_executor::QWEN4_MAX_BATCH_DECODE);
            loop {
                let batch = {
                    let mut st = self.batch_q.lock().unwrap();
                    if st.queue.is_empty() {
                        st.leader_active = false;
                        guard.armed = false;
                        break;
                    }
                    // Brief burst coalescing: wake immediately once all active decoders are queued;
                    // allow up to 1ms when sibling prompts are finishing prefill or >=4 lanes are active
                    // so Linux CFS wake jitter never splits C=12 into B=11+B=1.
                    let wait_cap = if self.prefilling_turns.load(std::sync::atomic::Ordering::Relaxed) > 0
                        || self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed) >= 4
                    {
                        std::time::Duration::from_millis(1)
                    } else {
                        std::time::Duration::from_micros(250)
                    };
                    let deadline = std::time::Instant::now() + wait_cap;
                    loop {
                        let target = self
                            .decoding_turns
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .clamp(1, max_b);
                        if st.queue.len() >= target {
                            break;
                        }
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let (new_st, res) = self.batch_cv.wait_timeout(st, deadline - now).unwrap();
                        st = new_st;
                        if res.timed_out() {
                            break;
                        }
                    }
                    let Some(first) = st.queue.pop_front() else {
                        st.leader_active = false;
                        guard.armed = false;
                        break;
                    };
                    let key_passes = first.passes_override;
                    // When an interactive turn is at the head of the queue AND the queue also has
                    // background turns, let interactive turns step ahead (up to `df2_max_batch`)
                    // without dragging extra background turns into the same batch and slowing them down.
                    // At most 1 background turn piggybacks only if total batch stays <= 2, otherwise
                    // background turns run in the very next batch cycle while interactive keeps full
                    // single/small-batch DFlash2 speed!
                    let interactive_head = !first.is_background;
                    let mut b = Vec::with_capacity(max_b);
                    b.push(first);
                    let mut i = 0usize;
                    while b.len() < max_b && i < st.queue.len() {
                        if st.queue[i].passes_override == key_passes {
                            if interactive_head && st.queue[i].is_background {
                                i += 1;
                                continue;
                            }
                            b.push(st.queue.remove(i).unwrap());
                        } else {
                            i += 1;
                        }
                    }
                    // Canonical slot ordering collapses all B! arrival permutations into 1 cached CUDA Graph!
                    b.sort_by_key(|r| r.slot_ptr as usize);
                    b
                };

                // RAII guard ensures that if the leader panics while executing the popped `batch`,
                // every unfulfilled follower is immediately woken with an error instead of deadlocking.
                let mut batch_guard = BatchReplyGuard(batch);

                let key_passes = batch_guard.0[0].passes_override;
                let b_len = batch_guard.0.len();
                let toks: Vec<u32> = batch_guard.0.iter().map(|r| r.token).collect();
                let samplings: Vec<Qwen4SamplingParams> =
                    batch_guard.0.iter().map(|r| r.sampling).collect();
                // Adaptive B -> K policy wired to `df2_max_batch` (`BARBATOS_DF2_MAX_BATCH`, default 4):
                //   B=1 -> K=8 (7 drafts), B=2..=4 -> K=3 (2 drafts), B=5..=6 -> K=2 (1 draft),
                //   B > df2_max_batch -> K=1 (0 drafts, zero tap-commit overhead).
                // Override with `BARBATOS_QWEN4_BATCH_DRAFTS=0..3` to force fixed drafts for B=2..=df2_max_batch.
                static BATCH_DRAFTS_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                let env_d_override = *BATCH_DRAFTS_OVERRIDE.get_or_init(|| {
                    std::env::var("BARBATOS_QWEN4_BATCH_DRAFTS")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .map(|d| d.min(crate::qwen4_executor::QWEN4_BATCH_SPEC_MAX_K - 1))
                });
                let policy_cap = Self::adaptive_batch_draft_cap(
                    b_len,
                    self.df2_max_batch,
                    env_d_override,
                );
                let min_drafts = batch_guard
                    .0
                    .iter()
                    .map(|r| r.max_drafts)
                    .min()
                    .unwrap_or(0)
                    .min(policy_cap);
                let step_res: Result<Vec<crate::qwen4_executor::Qwen4SpecStepResult>> = {
                    let mut exec = self.exec.lock();
                    let orig_passes = exec.loop_cfg.passes;
                    if let Some(p) = key_passes {
                        exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                    }
                    // Safety: each request exclusively owns its distinct `slots[slot_idx]` mutex
                    // and history slice, and blocks synchronously on `reply` until we notify below.
                    let mut slot_refs: Vec<&mut Qwen4SlotStateGpu> = batch_guard
                        .0
                        .iter()
                        .map(|r| unsafe { &mut *r.slot_ptr })
                        .collect();
                    let histories: Vec<&[u32]> = batch_guard
                        .0
                        .iter()
                        .map(|r| unsafe { std::slice::from_raw_parts(r.history_ptr, r.history_len) })
                        .collect();
                    let r = if b_len >= 2
                        && b_len <= exec.df2_max_batch.min(crate::qwen4_executor::QWEN4_BATCH_SPEC_MAX_B)
                        && allow_batch_spec
                        && min_drafts >= 1
                        && exec.dflash2.is_some()
                    {
                        exec.speculative_batch_step_sampled(
                            &mut slot_refs,
                            &toks,
                            &histories,
                            &samplings,
                            min_drafts,
                        )
                    } else if b_len == 1
                        && batch_guard.0[0].max_drafts >= 1
                        && exec.dflash2.is_some()
                        && (!batch_guard.0[0].is_background
                            || (self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed) <= 1
                                && self.prefilling_turns.load(std::sync::atomic::Ordering::Relaxed) == 0))
                    {
                        exec.speculative_step_sampled(
                            slot_refs[0],
                            toks[0],
                            batch_guard.0[0].max_drafts.min(crate::QDF2_MAX_DRAFTS),
                            samplings[0],
                            histories[0],
                        )
                        .map(|res| vec![res])
                    } else {
                        exec.forward_batch_1tok_sampled(&mut slot_refs, &toks, &samplings)
                            .map(|out_toks| {
                                out_toks
                                    .into_iter()
                                    .enumerate()
                                    .map(|(bi, tok)| crate::qwen4_executor::Qwen4SpecStepResult {
                                        tokens: vec![tok],
                                        pos0: slot_refs[bi].pos.saturating_sub(1),
                                        prev_ple_ctx: slot_refs[bi].ple_prev_tokens,
                                        verified_block: vec![toks[bi]],
                                        n_committed: 1,
                                    })
                                    .collect()
                            })
                    };
                    drop(slot_refs);
                    exec.loop_cfg.passes = orig_passes;
                    r
                };
                if let Ok(ref res_vec) = step_res {
                    if b_len >= 2 {
                        let tot_toks: u64 = res_vec.iter().map(|r| r.tokens.len() as u64).sum();
                        self.batch_steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(tot_toks, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                match step_res {
                    Ok(out_res) => {
                        let mut out_iter = out_res.into_iter();
                        for req in batch_guard.0.drain(..) {
                            let mut r = req.reply.0.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(match out_iter.next() {
                                Some(res) => Ok(res),
                                None => Err("qwen4 batch executor returned fewer results than requests".to_string()),
                            });
                            req.reply.1.notify_one();
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for req in batch_guard.0.drain(..) {
                            let mut r = req.reply.0.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(Err(msg.clone()));
                            req.reply.1.notify_one();
                        }
                    }
                }
                drop(batch_guard);
                let mut st = self.batch_q.lock().unwrap();
                if st.queue.is_empty() {
                    st.leader_active = false;
                    guard.armed = false;
                    break;
                }
            }
        }

        let (lk, cv) = &*reply;
        let mut r = lk.lock().unwrap_or_else(|e| e.into_inner());
        while r.is_none() {
            r = cv.wait(r).unwrap_or_else(|e| e.into_inner());
        }
        r.take().unwrap().map_err(|e| anyhow::anyhow!(e))
    }

    /// Return `(total_steps, total_accepted_tokens, graph_captures, graph_replays)` if DFlash2 is attached.
    /// Uses `try_lock()` so `/v1/status` polls never block Tokio worker threads during Qwen4 prefill/decode.
    pub fn dflash2_stats(&self) -> Option<(u64, u64, u64, u64)> {
        if let Some(exec) = self.exec.try_lock() {
            let fresh = exec.dflash2.as_ref().map(|d| {
                (
                    d.total_steps,
                    d.total_accepted_tokens,
                    d.graph_captures,
                    d.graph_replays,
                )
            });
            *self.dflash2_stats_cache.lock() = fresh;
            fresh
        } else {
            *self.dflash2_stats_cache.lock()
        }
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

    /// Attach an isolated `0600` Unix-socket Tier-1 TIR worker client (`tir_worker.py`) to Qwen4.
    pub fn attach_tir_worker(&self, client: Arc<barbatos_tir::TirWorkerClient>) {
        *self.worker_client.lock() = Some(client);
    }

    pub fn tir_worker_configured(&self) -> bool {
        self.worker_client.lock().is_some()
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn num_chat_lanes(&self) -> usize {
        if !self.reserve_peer_slot || self.slots.len() <= 1 {
            self.slots.len()
        } else {
            self.slots.len() - 1
        }
    }

    pub fn active_turns_count(&self) -> usize {
        self.active_turns.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Return the default loop passes (`1..=max_passes`) active on Motor B when a request does not specify an override.
    pub fn default_loop_passes(&self) -> usize {
        self.default_passes
            .load(std::sync::atomic::Ordering::Relaxed)
            .clamp(1, self.max_passes)
    }

    /// Return the maximum loop passes (`1..=3`) supported by Motor B's allocated slot KV/GDN buffers.
    pub fn max_loop_passes(&self) -> usize {
        self.max_passes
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

    /// Atomically select AND lock a chat/peer slot (zero TOCTOU collision on burst C=4 arrivals!).
    /// Prefers an unlocked slot with matching conversation prefix AND loop passes, then an empty unlocked slot,
    /// then an unlocked background slot (so warm interactive chats stay resident), then round-robin unlocked.
    /// When `is_background` is true and `pool >= 4`, reserves the first interactive lane(s) so background
    /// bursts cannot monopolize all slots ahead of an incoming interactive chat turn.
    fn pick_and_lock_slot(
        &self,
        prompt_ids: &[u32],
        target_passes: usize,
        forced_slot: Option<usize>,
        is_background: bool,
    ) -> (usize, parking_lot::MutexGuard<'_, Qwen4SlotStateGpu>) {
        if let Some(f) = forced_slot {
            let idx = f.min(self.slots.len() - 1);
            return (idx, self.slots[idx].lock());
        }
        let n = self.slots.len();
        if n <= 1 {
            return (0, self.slots[0].lock());
        }
        let pool = self.num_chat_lanes().max(1);
        // Reserve 2 interactive-first lanes when pool >= 6 (or 1 when pool >= 4) so background
        // subagents and remote batch jobs cannot saturate every slot and block interactive chat turns.
        let bg_slot_start = if !is_background {
            0
        } else if pool >= 6 {
            2
        } else if pool >= 4 {
            1
        } else {
            0
        };
        let search_len = (pool - bg_slot_start).max(1);
        // True multi-turn conversation affinity: only treat a slot as a conversation continuation
        // when the new prompt strictly extends that slot's saved `conv_snap` (the entire prior turn).
        // Two distinct chats sharing the same system prompt or opening boilerplate words will NOT
        // falsely match and evict each other while other chat lanes are free.
        let fallback_idx = {
            let _pick_guard = self.slot_pick_mu.lock();
            let mut best_conv_match: Option<(usize, usize)> = None;
            let mut first_empty: Option<usize> = None;
            let mut first_bg_victim: Option<usize> = None;
            for i in bg_slot_start..pool {
                if let Some(g) = self.slots[i].try_lock() {
                    if g.prefix_tokens.is_empty() {
                        if first_empty.is_none() {
                            first_empty = Some(i);
                        }
                        continue;
                    }
                    if g.is_background && first_bg_victim.is_none() {
                        first_bg_victim = Some(i);
                    }
                    if g.prefix_passes != 0 && g.prefix_passes != target_passes {
                        continue;
                    }
                    if let Some(ref cs) = g.conv_snap {
                        if cs.pos > 0
                            && cs.passes == target_passes
                            && prompt_ids.len() > cs.pos
                            && prompt_ids[..cs.pos] == cs.tokens[..]
                            && best_conv_match.map(|(_, c)| cs.pos > c).unwrap_or(true)
                        {
                            best_conv_match = Some((i, cs.pos));
                        }
                    }
                }
            }
            if let Some((idx, _)) = best_conv_match {
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            if let Some(idx) = first_empty {
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            if let Some(idx) = first_bg_victim {
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            let start = bg_slot_start
                + (self
                    .next_slot_rr
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    % search_len);
            for step in 0..search_len {
                let idx = bg_slot_start + ((start - bg_slot_start + step) % search_len);
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            start
        };
        (fallback_idx, self.slots[fallback_idx].lock())
    }

    /// Run a complete greedy/low-temp generation turn on Motor B (Looped Qwen4-35B-A3B) with native in-loop TIR.
    /// Returns `(generated_text, tokens_generated, tok_per_sec, loop_passes_used)`.
    pub fn generate_chat_sync(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
    ) -> Result<(String, usize, f64, usize)> {
        let mut full = String::new();
        let (ntok, tps, passes, _prompt_toks, _tir_hops, _loop_mode) = self.generate_chat_streaming_sync(
            messages,
            max_tokens,
            reasoning_effort,
            passes_override,
            |delta, is_reasoning| {
                if !is_reasoning {
                    full.push_str(delta);
                }
            },
        )?;
        Ok((full, ntok, tps, passes))
    }

    /// Streaming generation on Motor B (Looped Qwen4-35B-A3B) with live `<think>...</think>` splitting
    /// AND native in-loop Tier-0 TIR (`python_calc`, `ctx_grep`, `ctx_lines`, `ctx_info`) over Qwen4's
    /// native `<tool_call><function=...>...</function></tool_call>` XML protocol (and JSON fallback).
    /// Calls `on_delta(text, is_reasoning)` as each token decodes.
    /// Returns `(tokens_generated, tok_per_sec, loop_passes_used, prompt_tokens, tir_hops, loop_mode)`.
    pub fn generate_chat_streaming_sync<F>(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        on_delta: F,
    ) -> Result<(usize, f64, usize, usize, usize, String)>
    where
        F: FnMut(&str, bool),
    {
        let (ntok, tps, passes, prompt_len, _cached_toks, tir_hops, loop_mode, _has_tc) = self
            .generate_chat_with_tools_sync(
                messages,
                &[],
                max_tokens,
                reasoning_effort,
                passes_override,
                on_delta,
                |_name, _args| {},
            )?;
        Ok((ntok, tps, passes, prompt_len, tir_hops, loop_mode))
    }

    /// Streaming chat generation with OpenAI `tools` support + native TIR (greedy default).
    /// Returns `(tokens_generated, decode_tok_per_sec, loop_passes_used, prompt_tokens, cached_prompt_tokens, tir_hops, loop_mode, has_tool_calls)`.
    pub fn generate_chat_with_tools_sync<F, G>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        on_delta: F,
        on_tool_call: G,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
    {
        self.generate_chat_with_tools_inner(
            messages,
            tools,
            max_tokens,
            reasoning_effort,
            passes_override,
            Qwen4SamplingParams::greedy(),
            Qwen4TirOptions::default(),
            None,
            on_delta,
            on_tool_call,
            || false,
        )
    }

    /// Streaming chat generation with OpenAI `tools`, native TIR, AND full GPU sampling (`temp/top_k/top_p/min_p`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_sampled_sync<F, G>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        on_delta: F,
        on_tool_call: G,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
    {
        self.generate_chat_with_tools_inner(
            messages,
            tools,
            max_tokens,
            reasoning_effort,
            passes_override,
            sampling,
            Qwen4TirOptions::default(),
            None,
            on_delta,
            on_tool_call,
            || false,
        )
    }

    /// Streaming chat generation with OpenAI `tools`, native Tier-0 TIR, GPU sampling,
    /// AND cooperative client-disconnect cancellation (`is_cancelled`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_sampled_cancellable_sync<F, G, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        on_delta: F,
        on_tool_call: G,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        C: Fn() -> bool,
    {
        self.generate_chat_with_tools_inner(
            messages,
            tools,
            max_tokens,
            reasoning_effort,
            passes_override,
            sampling,
            Qwen4TirOptions::default(),
            None,
            on_delta,
            on_tool_call,
            is_cancelled,
        )
    }

    /// Streaming chat generation with full Tier-0 + Tier-1 TIR (`TirSessionFsm` + `TirWorkerClient`),
    /// OpenAI `tools`, GPU sampling, and cooperative client-disconnect cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_with_tools_tir_sampled_cancellable_sync<F, G, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        tir_opts: Qwen4TirOptions,
        on_delta: F,
        on_tool_call: G,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        C: Fn() -> bool,
    {
        self.generate_chat_with_tools_inner(
            messages,
            tools,
            max_tokens,
            reasoning_effort,
            passes_override,
            sampling,
            tir_opts,
            None,
            on_delta,
            on_tool_call,
            is_cancelled,
        )
    }

    fn prefill_segment_yielding<C>(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        passes_override: Option<usize>,
        capture_tail_df2: bool,
        overlay: Option<&Arc<barbatos_rsi::DynamicOverlayHandle>>,
        is_background: bool,
        is_cancelled: &C,
    ) -> Result<bool>
    where
        C: Fn() -> bool,
    {
        const QWEN4_DF2_PREFILL_TAIL: usize = 512;
        let df2_start = if capture_tail_df2 {
            tokens.len().saturating_sub(QWEN4_DF2_PREFILL_TAIL)
        } else {
            usize::MAX
        };
        let exec_max_rows = self.exec.lock().max_exec_rows();
        let mut off = 0usize;
        while off < tokens.len() {
            if is_cancelled() {
                return Ok(true);
            }
            let interactive_busy = is_background
                && self
                    .interactive_turns
                    .load(std::sync::atomic::Ordering::Acquire)
                    > 0;
            let busy =
                interactive_busy || self.active_turns.load(std::sync::atomic::Ordering::Relaxed) > 1;
            let chunk_cap = if interactive_busy {
                256.min(exec_max_rows)
            } else if busy {
                512.min(exec_max_rows)
            } else {
                exec_max_rows
            };
            let take = (tokens.len() - off).min(chunk_cap);
            let need_df2 = off + take > df2_start;
            {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                exec.set_active_overlay(overlay.cloned());
                let res = exec.forward_chunk_with_taps(slot, &tokens[off..off + take], false, need_df2);
                exec.set_active_overlay(None);
                exec.loop_cfg.passes = orig_passes;
                res?;
                if busy && off + take < tokens.len() {
                    exec.stream.sync()?;
                }
            }
            off += take;
            if busy && off < tokens.len() {
                if interactive_busy {
                    std::thread::sleep(std::time::Duration::from_millis(8));
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Ok(false)
    }

    /// Encode an injection-safe Qwen4 TIR tool-response continuation:
    /// fixed ChatML framing uses `allow_special = true`, while untrusted `tool_out` uses `allow_special = false`.
    /// When `closing_is_im_end` is true, `closing_tok` is already `<|im_end|>` so we avoid emitting a duplicate `<|im_end|>`.
    fn encode_tir_continuation_ids(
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
    fn execute_qwen4_tir_batch(
        &self,
        decisions: Vec<barbatos_tir::TirDispatchDecision>,
        tier0: &Arc<barbatos_tir::Tier0Engine>,
        worker_client: Option<&Arc<barbatos_tir::TirWorkerClient>>,
        tir_fsm: &mut barbatos_tir::TirSessionFsm,
    ) -> (String, String, usize) {
        let batch_id = tir_fsm.next_batch_id();
        let per_call_timeout = tir_fsm.per_call_timeout();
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
        let _ = tir_fsm.record_pass(&outcomes, 0);
        tir_fsm.record_batch_journal(exec.journal_entry.clone());
        let injection = exec.format_qwen4_injection();
        (exec.telemetry_block, injection, call_count)
    }

    /// Execute a `TirDispatchDecision::ForkThink` call by deep-cloning the parent slot's live
    /// GPU KV + GDN SSM state into up to 4 free sibling slots (non-blocking `try_lock`, zero
    /// extra VRAM) and decoding all branches **simultaneously in lockstep** via `submit_batch_step`.
    #[allow(clippy::too_many_arguments)]
    fn execute_qwen4_fork_think<C: Fn() -> bool>(
        &self,
        parent_slot: &Qwen4SlotStateGpu,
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
        for idx in 0..self.slots.len() {
            if idx == parent_slot_idx {
                continue;
            }
            if let Some(g) = self.slots[idx].try_lock() {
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
            };
            let _ = tir_fsm.record_pass(&[outcome], 0);
            return (marker, out, 1);
        }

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
        let width = free_slots.len();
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
                    let child_slot = &mut *free_slots[local_i].1;
                    let branch_id = base_idx + local_i;
                    let mut suffix_ids = Vec::with_capacity(96);
                    if !boundary_already_im_end {
                        suffix_ids.push(boundary_tok);
                        suffix_ids.extend(self.tokenizer.encode("<|im_end|>\n", true));
                    } else {
                        suffix_ids.push(self.tokenizer.im_end_id);
                        suffix_ids.extend(self.tokenizer.encode("\n", true));
                    }
                    suffix_ids.extend(self.tokenizer.encode(
                        &format!(
                            "<|im_start|>user\n[Parallel Thought Branch {branch_id} — analyze ONLY this sub-task and write a concise, direct conclusion without calling tools]:\n"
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
                let mut slot_iter = free_slots.iter_mut();
                for (local_i, first_res) in first_toks.into_iter().enumerate() {
                    let (_, child_guard) = slot_iter.next().unwrap();
                    let child_slot: &mut Qwen4SlotStateGpu = &mut **child_guard;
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
                    wave_results[local_i] = h
                        .join()
                        .unwrap_or_else(|_| "[branch panicked]".to_string());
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
        };
        let _ = tir_fsm.record_pass(&[outcome], 0);
        (marker, out, 1)
    }

    /// Unified Qwen4 TIR step executor: dispatches `ForkThink` onto true batched sibling GPU
    /// lanes (applying any pending speculative verify rollback BEFORE cloning parent state) and
    /// routes all other Tier-0 / Tier-1 decisions through `execute_qwen4_tir_batch`.
    #[allow(clippy::too_many_arguments)]
    fn execute_qwen4_tir_step<C: Fn() -> bool>(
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
            && matches!(decisions[0], barbatos_tir::TirDispatchDecision::ForkThink { .. })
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
    fn prefill_tir_delta_and_sample(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        delta_ids: &[u32],
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        rollback: Option<(usize, [u32; 2], &[u32])>,
        overlay: Option<&Arc<barbatos_rsi::DynamicOverlayHandle>>,
    ) -> Result<u32> {
        if delta_ids.is_empty() {
            bail!("empty TIR continuation delta_ids");
        }
        let max_chunk = self.exec.lock().max_exec_rows();
        let busy = self.active_turns.load(std::sync::atomic::Ordering::Relaxed) > 1;
        let chunk_cap = if busy { 512.min(max_chunk) } else { max_chunk };

        // Step 1: apply optional mid-block rollback atomically before feeding any continuation tokens.
        if let Some((pos0, prev_ple, keep_block)) = rollback {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            exec.set_active_overlay(overlay.cloned());
            let r = exec.rollback_to_verify_step(slot, pos0, prev_ple, keep_block);
            exec.set_active_overlay(None);
            exec.loop_cfg.passes = orig_passes;
            r?;
        }

        // Step 2: if delta_ids exceeds one chunk, prefill all leading chunks cooperatively!
        let mut off = 0usize;
        while delta_ids.len() - off > chunk_cap {
            let take = chunk_cap;
            let need_df2 = delta_ids.len() - (off + take) <= 512;
            {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                exec.set_active_overlay(overlay.cloned());
                let r = exec.forward_chunk_with_taps(slot, &delta_ids[off..off + take], false, need_df2);
                exec.set_active_overlay(None);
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
        exec.set_active_overlay(overlay.cloned());
        let tok_next = exec.forward_tokens_sampled(slot, &delta_ids[off..], sampling);
        exec.set_active_overlay(None);
        exec.loop_cfg.passes = orig_passes;
        tok_next
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_chat_with_tools_inner<F, G, C>(
        &self,
        messages: &[ChatMessage],
        tools: &[serde_json::Value],
        max_tokens: usize,
        reasoning_effort: &str,
        passes_override: Option<usize>,
        sampling: Qwen4SamplingParams,
        tir_opts: Qwen4TirOptions,
        forced_slot: Option<usize>,
        mut on_delta: F,
        mut on_tool_call: G,
        is_cancelled: C,
    ) -> Result<(usize, f64, usize, usize, usize, usize, String, bool)>
    where
        F: FnMut(&str, bool),
        G: FnMut(String, serde_json::Value),
        C: Fn() -> bool,
    {
        struct TurnGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for TurnGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
        struct DecodePauseGuard<'a> {
            decoding_turns: &'a std::sync::atomic::AtomicUsize,
            prefilling_turns: &'a std::sync::atomic::AtomicUsize,
            batch_cv: &'a std::sync::Condvar,
        }
        impl<'a> DecodePauseGuard<'a> {
            fn pause(
                decoding_turns: &'a std::sync::atomic::AtomicUsize,
                prefilling_turns: &'a std::sync::atomic::AtomicUsize,
                batch_cv: &'a std::sync::Condvar,
            ) -> Self {
                decoding_turns.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                prefilling_turns.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                batch_cv.notify_all();
                Self {
                    decoding_turns,
                    prefilling_turns,
                    batch_cv,
                }
            }
        }
        impl Drop for DecodePauseGuard<'_> {
            fn drop(&mut self) {
                self.prefilling_turns.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                self.decoding_turns.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                self.batch_cv.notify_all();
            }
        }

        let is_background = tir_opts.priority == crate::TurnPriority::Background;
        // Background turns yield briefly when interactive turns are active so
        // desktop/phone chats keep first claim on GPU prefill & decode slots.
        if is_background {
            for _ in 0..10 {
                if is_cancelled()
                    || self
                        .interactive_turns
                        .load(std::sync::atomic::Ordering::Acquire)
                        == 0
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            if is_cancelled() {
                return Ok((0, 0.0, 1, 0, 0, 0, "cancelled".to_string(), false));
            }
        }

        self.active_turns.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _turn_guard = TurnGuard(&self.active_turns);
        let _interactive_guard = if !is_background {
            self.interactive_turns
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            Some(TurnGuard(&self.interactive_turns))
        } else {
            None
        };
        let overlay_handle = self
            .rsi_overlays
            .resolve_overlay(tir_opts.overlay_tag.as_deref())?;
        let use_overlay = overlay_handle.uid() != 0;
        let overlay_opt = use_overlay.then_some(&overlay_handle);
        let env_tir_enabled = std::env::var("BARBATOS_QWEN4_TIR")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"))
            .unwrap_or(true);
        let calc_enabled = env_tir_enabled && tir_opts.calc_enabled;
        let max_tir_hops: usize = std::env::var("BARBATOS_QWEN4_MAX_TIR_HOPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);

        let client_tool_names: std::collections::HashSet<String> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .collect();

        let kernel_enabled = tir_opts.tier1_authorized && tir_opts.mode.kernel_enabled();
        let intercept_enabled = tir_opts.tier1_authorized && tir_opts.mode.intercept_enabled();
        let any_tir_enabled = calc_enabled || kernel_enabled || intercept_enabled;
        let worker_client = self.worker_client.lock().clone();

        // Build prompt messages with Qwen4's native `<tools>...</tools>` specification injected.
        // Restrict detection strictly to `role == "system"` so user text mentioning `<tool_call>`
        // cannot disable system tool injection.
        let caller_has_tools_in_prompt = messages.iter().any(|m| {
            m.role == "system"
                && m.content
                    .as_deref()
                    .map(|c| c.contains("<tools>") || c.contains("<tool_call>"))
                    .unwrap_or(false)
        });
        let mut eff_msgs = messages.to_vec();
        let tools_block_opt: Option<String> = if !caller_has_tools_in_prompt {
            let mut tool_lines: Vec<String> = Vec::new();
            for t in tools {
                if let Ok(line) = serde_json::to_string(t) {
                    tool_lines.push(line);
                }
            }
            // Inject Tier-0 specs when Tier-0 is active and either no outer tools were passed
            // OR kernel TIR mode is active (so `both`/`kernel`/`kernel_merge` expose native TIR tools alongside outer tools).
            if calc_enabled && (tools.is_empty() || kernel_enabled) {
                for (name, schema) in qwen4_tier0_tool_schemas() {
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            // Inject Tier-1 kernel syscall specs when caller is Tier-1 authorized with kernel TIR enabled!
            if kernel_enabled {
                for (name, is_mutating, schema) in qwen4_tier1_kernel_tool_schemas() {
                    if tir_opts.readonly_only && *is_mutating {
                        continue;
                    }
                    if !client_tool_names.contains(*name) {
                        tool_lines.push((*schema).to_string());
                    }
                }
            }
            if !tool_lines.is_empty() {
                let mut blk = String::from(
                    "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                );
                for line in tool_lines {
                    blk.push_str(&line);
                    blk.push('\n');
                }
                let max_batch = barbatos_tir::default_max_batch_size();
                blk.push_str(&qwen4_tool_batch_prompt_suffix(max_batch));
                Some(blk)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(tools_block) = tools_block_opt {
            if let Some(sys) = eff_msgs.iter_mut().find(|m| m.role == "system") {
                let c = sys.content.get_or_insert_with(String::new);
                if !c.contains("<tools>") {
                    if !c.is_empty() && !c.ends_with('\n') {
                        c.push('\n');
                    }
                    c.push_str(&tools_block);
                }
            } else {
                eff_msgs.insert(
                    0,
                    ChatMessage {
                        role: "system".to_string(),
                        content: Some(format!(
                            "You are Barbatos Qwen4-35B-A3B.\n{tools_block}"
                        )),
                        reasoning_content: None,
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    },
                );
            }
        }
        let parse_tool_calls = !tools.is_empty() || caller_has_tools_in_prompt || any_tir_enabled;
        let emitted_outer_tool_calls = false;

        // Build Tier-0 prompt context + full TirSessionFsm (Tier-0 + Tier-1 kernel + read-only outer tool interception!)
        let prompt_ctx: String = messages
            .iter()
            .filter_map(|m| m.content.as_deref())
            .collect::<Vec<_>>()
            .join("\n\n");
        let tier0 = Arc::new(barbatos_tir::tier0::Tier0Engine::new(prompt_ctx));
        let mut tir_fsm = barbatos_tir::TirSessionFsm::new(barbatos_tir::TirSessionConfig {
            mode: tir_opts.mode,
            tier1_authorized: tir_opts.tier1_authorized,
            cwd: tir_opts.cwd.clone(),
            client_tool_names: client_tool_names.clone(),
            calc_enabled,
            kv_rollback_enabled: false,
            kv_fold_enabled: false,
            call_depth: tir_opts.call_depth,
            max_tir_calls: max_tir_hops,
            readonly_only: tir_opts.readonly_only,
            ..barbatos_tir::TirSessionConfig::default()
        });

        let thinking_disabled = barbatos_loader::is_qwen4_thinking_disabled(reasoning_effort);
        let opts = ChatTemplateOptions {
            reasoning_effort: reasoning_effort.to_string(),
            add_generation_prompt: true,
            preserve_thinking: false,
        };
        // Use injection-safe token renderer (encodes user/tool text with `allow_special = false`).
        let mut prompt_ids = self.tokenizer.render_chat_tokens(&eff_msgs, &opts)?;
        // Qwen4 is natively trained to open `<think>\n` at assistant turns; append an empty closed
        // `<think>\n\n</think>\n\n` block when thinking is disabled so it emits content directly!
        if thinking_disabled {
            prompt_ids.extend(self.tokenizer.encode("<think>\n\n</think>\n\n", true));
        }
        let prompt_len = prompt_ids.len();

        if is_cancelled() {
            return Ok((0, 0.0, 1, prompt_len, 0, 0, "cancelled".to_string(), false));
        }

        let target_passes = passes_override
            .map(|p| p.clamp(1, self.max_passes))
            .unwrap_or_else(|| self.default_loop_passes());
        let (parent_slot_idx, mut slot) =
            self.pick_and_lock_slot(&prompt_ids, target_passes, forced_slot, is_background);
        slot.is_background = is_background;
        self.prefilling_turns.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let prefill_guard = TurnGuard(&self.prefilling_turns);
        let active_passes;
        let loop_mode: String;
        let cached_prompt_tokens: usize;
        // Rolling 4-token-aligned conversation checkpoint anchored at the last `<|im_end|>`
        // (strictly BEFORE the ephemeral `<|im_start|>assistant\n<think>\n` suffix that gets
        // replaced once the assistant reply is added on the next turn) -> guaranteed hit every turn!
        let im_end = self.tokenizer.im_end_id;
        let conv_pos = if prompt_ids.len() >= 68 {
            let anchor = prompt_ids
                .iter()
                .rposition(|&id| id == im_end)
                .map(|i| i + 1)
                .unwrap_or_else(|| prompt_ids.len().saturating_sub(8));
            ((anchor.min(prompt_ids.len() - 1)) / 4) * 4
        } else {
            0
        };
        let restored = {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            active_passes = exec.loop_cfg.passes;
            loop_mode = if exec.loop_v4.is_some() && active_passes > 1 {
                format!("qwen4-loop-v4-t{active_passes}")
            } else if active_passes > 1 {
                format!("qwen4-loop-exit-t{active_passes}")
            } else {
                "qwen4-base-t1".to_string()
            };
            let r = if use_overlay {
                None
            } else {
                slot.try_restore_prefix_snap(&prompt_ids, active_passes, &exec.stream)?
            };
            if r.is_none() {
                slot.reset(&exec.stream)?;
            }
            exec.loop_cfg.passes = orig_passes;
            r
        };
        cached_prompt_tokens = restored.unwrap_or(0);
        let tail_start = if let Some(snap_pos) = restored {
            if conv_pos > snap_pos && conv_pos < prompt_ids.len() {
                if self.prefill_segment_yielding(&mut slot, &prompt_ids[snap_pos..conv_pos], passes_override, true, overlay_opt, is_background, &is_cancelled)? {
                    return Ok((0, 0.0, active_passes, prompt_len, cached_prompt_tokens, 0, loop_mode, false));
                }
                if !use_overlay {
                    let exec = self.exec.lock();
                    slot.save_conv_snap(&prompt_ids[..conv_pos], active_passes, &exec.stream)?;
                }
                conv_pos
            } else {
                snap_pos
            }
        } else {
            // 1) System-prompt anchor at 4-token-aligned end of message 0 (for new-chat reuse)
            let sys_pos = if prompt_ids.len() >= 128 {
                prompt_ids
                    .iter()
                    .position(|&id| id == im_end)
                    .map(|i| ((i + 1) / 4) * 4)
                    .filter(|&p| p >= 64 && p + 4 < prompt_ids.len())
            } else {
                None
            };
            let mut cur = 0usize;
            if let Some(sp) = sys_pos {
                let is_near_end = conv_pos <= sp || (conv_pos - sp) < 512;
                if self.prefill_segment_yielding(&mut slot, &prompt_ids[cur..sp], passes_override, is_near_end, overlay_opt, is_background, &is_cancelled)? {
                    return Ok((0, 0.0, active_passes, prompt_len, cached_prompt_tokens, 0, loop_mode, false));
                }
                if !use_overlay {
                    let exec = self.exec.lock();
                    slot.save_prefix_snap(&prompt_ids[..sp], active_passes, &exec.stream)?;
                }
                cur = sp;
            }
            // 2) Full-conversation prefix checkpoint right before the tail tokens
            if conv_pos > cur && conv_pos < prompt_ids.len() {
                if self.prefill_segment_yielding(&mut slot, &prompt_ids[cur..conv_pos], passes_override, true, overlay_opt, is_background, &is_cancelled)? {
                    return Ok((0, 0.0, active_passes, prompt_len, cached_prompt_tokens, 0, loop_mode, false));
                }
                if !use_overlay {
                    let exec = self.exec.lock();
                    slot.save_conv_snap(&prompt_ids[..conv_pos], active_passes, &exec.stream)?;
                }
                cur = conv_pos;
            }
            cur
        };
        if is_cancelled() {
            return Ok((0, 0.0, active_passes, prompt_len, cached_prompt_tokens, 0, loop_mode, false));
        }
        slot.reset_gen_penalty_window();
        let mut next = {
            let mut exec = self.exec.lock();
            let orig_passes = exec.loop_cfg.passes;
            if let Some(p) = passes_override {
                exec.loop_cfg.passes = p.clamp(1, self.max_passes);
            }
            exec.set_active_overlay(overlay_opt.cloned());
            let first_tok_res = if sampling.temperature > 0.0 || sampling.has_penalties() {
                exec.forward_tokens_sampled(&mut slot, &prompt_ids[tail_start..], sampling)
            } else {
                exec.forward_tokens_topk(&mut slot, &prompt_ids[tail_start..], 8, false)
                    .map(|summary| summary.token_ids.first().copied().unwrap_or(self.tokenizer.eos_token_id))
            };
            exec.set_active_overlay(None);
            let first_tok = first_tok_res?;
            if !use_overlay {
                slot.prefix_tokens = prompt_ids.clone();
                slot.prefix_passes = active_passes;
            }
            exec.loop_cfg.passes = orig_passes;
            first_tok
        };
        drop(prefill_guard);
        self.decoding_turns.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _decode_guard = TurnGuard(&self.decoding_turns);
        self.batch_cv.notify_all();
        let t_dec = std::time::Instant::now();
        struct StreamParseState {
            out_ids: Vec<u32>,
            history_ids: Vec<u32>,
            in_think: bool,
            in_tool_call: bool,
            in_tool_batch: bool,
            awaiting_batch_cont: bool,
            pending_tir_batch: Vec<barbatos_tir::TirDispatchDecision>,
            tool_call_buf: String,
            tir_hops: usize,
            utf8_buf: Vec<u8>,
            tag_buf: String,
            step_toks: usize,
            emitted_outer_tool_calls: bool,
            stop_tail: String,
            hit_stop_seq: bool,
        }
        let max_batch_size = tir_fsm.max_batch_size();
        let mut history_init = Vec::with_capacity(prompt_ids.len().min(8192) + max_tokens);
        let h_start = prompt_ids.len().saturating_sub(8192);
        history_init.extend_from_slice(&prompt_ids[h_start..]);
        let stop_sequences = tir_opts.stop_sequences;
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut ps = StreamParseState {
            out_ids: Vec::with_capacity(max_tokens),
            history_ids: history_init,
            in_think: !thinking_disabled,
            in_tool_call: false,
            in_tool_batch: false,
            awaiting_batch_cont: false,
            pending_tir_batch: Vec::new(),
            tool_call_buf: String::new(),
            tir_hops: 0,
            utf8_buf: Vec::with_capacity(64),
            tag_buf: String::with_capacity(64),
            step_toks: 0,
            emitted_outer_tool_calls,
            stop_tail: String::new(),
            hit_stop_seq: false,
        };
        let mut loop_guard = Qwen4LoopGuard::new(tir_opts.reasoning_budget_tokens, !thinking_disabled);
        let is_qwen4_stop_tok = |tok: u32| -> bool {
            tok == self.tokenizer.eos_token_id
                || tok == self.tokenizer.im_end_id
                || tok == self.tokenizer.bos_token_id
        };
        let build_think_close_ids = |last_tok: u32| -> Vec<u32> {
            let mut ids = Vec::with_capacity(6);
            ids.push(last_tok);
            ids.extend(self.tokenizer.encode("\n</think>\n\n", true));
            ids
        };
        let spec_allowed = std::env::var("BARBATOS_QWEN4_DISABLE_SPEC").is_err();

        let mut emit_and_parse = |ps: &mut StreamParseState,
                                      tok: u32,
                                      tir_fsm: &barbatos_tir::TirSessionFsm,
                                      on_delta: &mut F|
         -> Option<Vec<barbatos_tir::TirDispatchDecision>> {
            ps.out_ids.push(tok);
            ps.history_ids.push(tok);
            ps.step_toks += 1;

            // O(1) amortized incremental UTF-8 decode + `<think>` / `</think>` + `<tool_batch>` + `<tool_call>` parser
            ps.utf8_buf.extend_from_slice(self.tokenizer.token_bytes(tok));
            let mut ready_batch: Option<Vec<barbatos_tir::TirDispatchDecision>> = None;
            if decode_utf8_incremental(&mut ps.utf8_buf, &mut ps.tag_buf) {

                loop {
                    if ps.in_tool_call {
                        if let Some(idx) = ps.tag_buf.find("</tool_call>") {
                            ps.tool_call_buf.push_str(&ps.tag_buf[..idx]);
                            ps.tag_buf.drain(..idx + "</tool_call>".len());
                            ps.in_tool_call = false;
                            let raw_tc = std::mem::take(&mut ps.tool_call_buf);
                            if let Some((tname, targs)) = parse_qwen4_tool_call(&raw_tc) {
                                // Never intercept after an outer tool call has already been streamed in this turn.
                                let budget_left =
                                    max_tir_hops.saturating_sub(ps.tir_hops + ps.pending_tir_batch.len());
                                if !ps.emitted_outer_tool_calls && any_tir_enabled && budget_left > 0 {
                                    let tc = barbatos_tir::ToolCall {
                                        name: tname.clone(),
                                        arguments: targs.clone(),
                                        raw_payload: raw_tc.clone(),
                                    };
                                    let dec = tir_fsm.decide(&tc);
                                    match dec {
                                        barbatos_tir::TirDispatchDecision::PassThroughToOuter { .. } => {
                                            // If we already queued TIR calls in a batch before hitting an outer call,
                                            // append an explicit deferral response for the outer slot and flush the
                                            // TIR batch so we never mix outer + TIR in one step and never silently drop
                                            // the outer tool call.
                                            if !ps.pending_tir_batch.is_empty() {
                                                ps.pending_tir_batch.push(
                                                    barbatos_tir::TirDispatchDecision::RefusedTier1 {
                                                        tool_name: tname.clone(),
                                                        reason: "outer tool call deferred: cannot be batched in the same step as internal TIR calls; re-emit in the next step after reviewing these results".to_string(),
                                                    },
                                                );
                                                ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                                                ps.in_tool_batch = false;
                                                ps.awaiting_batch_cont = false;
                                                ps.tag_buf.clear();
                                                break;
                                            }
                                        }
                                        other => {
                                            let eligible = barbatos_tir::is_decision_parallel_eligible(&other);
                                            ps.pending_tir_batch.push(other);
                                            let hit_cap = ps.pending_tir_batch.len() >= max_batch_size
                                                || ps.tir_hops + ps.pending_tir_batch.len() >= max_tir_hops;
                                            if hit_cap || (!ps.in_tool_batch && (!eligible || max_batch_size <= 1)) {
                                                ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                                                ps.in_tool_batch = false;
                                                ps.awaiting_batch_cont = false;
                                                ps.tag_buf.clear();
                                                break;
                                            }
                                            if !ps.in_tool_batch {
                                                ps.awaiting_batch_cont = true;
                                            }
                                            continue;
                                        }
                                    }
                                }
                                if !tools.is_empty() || client_tool_names.contains(&tname) {
                                    on_tool_call(tname, targs);
                                    ps.emitted_outer_tool_calls = true;
                                    continue;
                                }
                            }
                            on_delta(&format!("<tool_call>{raw_tc}</tool_call>"), false);
                            continue;
                        }
                        let needle = "</tool_call>";
                        let mut hold = 0usize;
                        let max_p = (needle.len() - 1).min(ps.tag_buf.len());
                        for k in (1..=max_p).rev() {
                            if ps.tag_buf.is_char_boundary(ps.tag_buf.len() - k)
                                && ps.tag_buf.ends_with(&needle[..k])
                            {
                                hold = k;
                                break;
                            }
                        }
                        let take_len = ps.tag_buf.len() - hold;
                        if take_len > 0 {
                            ps.tool_call_buf.push_str(&ps.tag_buf[..take_len]);
                            ps.tag_buf.drain(..take_len);
                        }
                        if ps.tool_call_buf.len() > QWEN4_MAX_TOOL_CALL_BUF_BYTES {
                            let mut flushed = String::from("<tool_call>");
                            flushed.push_str(&ps.tool_call_buf);
                            ps.tool_call_buf.clear();
                            ps.in_tool_call = false;
                            on_delta(&flushed, ps.in_think);
                        }
                        break;
                    }

                    if ps.awaiting_batch_cont {
                        let trim_start = ps
                            .tag_buf
                            .find(|c: char| !c.is_ascii_whitespace())
                            .unwrap_or(ps.tag_buf.len());
                        if trim_start > 0 {
                            ps.tag_buf.drain(..trim_start);
                        }
                        if ps.tag_buf.is_empty() {
                            break;
                        }
                        if ps.tag_buf.starts_with("<tool_call>") {
                            ps.tag_buf.drain(.."<tool_call>".len());
                            ps.awaiting_batch_cont = false;
                            ps.in_tool_call = true;
                            ps.tool_call_buf.clear();
                            continue;
                        }
                        if "<tool_call>".starts_with(ps.tag_buf.as_str()) {
                            break;
                        }
                        // Non-tool continuation after `</tool_call>`: flush the pending TIR batch immediately.
                        ps.awaiting_batch_cont = false;
                        if !ps.pending_tir_batch.is_empty() {
                            ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                            ps.tag_buf.clear();
                            break;
                        }
                        continue;
                    }

                    if ps.in_tool_batch {
                        let p_tc = ps.tag_buf.find("<tool_call>");
                        let p_end = ps.tag_buf.find("</tool_batch>");
                        match (p_tc, p_end) {
                            (Some(ic), Some(ie)) if ic < ie => {
                                ps.tag_buf.drain(..ic + "<tool_call>".len());
                                ps.in_tool_call = true;
                                ps.tool_call_buf.clear();
                                continue;
                            }
                            (Some(ic), None) => {
                                ps.tag_buf.drain(..ic + "<tool_call>".len());
                                ps.in_tool_call = true;
                                ps.tool_call_buf.clear();
                                continue;
                            }
                            (_, Some(ie)) => {
                                ps.tag_buf.drain(..ie + "</tool_batch>".len());
                                ps.in_tool_batch = false;
                                if !ps.pending_tir_batch.is_empty() {
                                    ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                                    ps.tag_buf.clear();
                                    break;
                                }
                                continue;
                            }
                            (None, None) => {
                                // Guard against malformed/unclosed `<tool_batch>` carrying prose instead of tool calls.
                                let non_ws = ps
                                    .tag_buf
                                    .bytes()
                                    .filter(|b| !b.is_ascii_whitespace())
                                    .count();
                                if non_ws > 256 {
                                    ps.in_tool_batch = false;
                                    if !ps.pending_tir_batch.is_empty() {
                                        ready_batch = Some(std::mem::take(&mut ps.pending_tir_batch));
                                        ps.tag_buf.clear();
                                        break;
                                    }
                                    continue;
                                }
                                break;
                            }
                        }
                    }

                    let think_needle = if ps.in_think { "</think>" } else { "<think>" };
                    let tc_needle = "<tool_call>";
                    let tb_needle = "<tool_batch>";
                    let p_think = ps.tag_buf.find(think_needle);
                    let p_tc = if parse_tool_calls {
                        ps.tag_buf.find(tc_needle)
                    } else {
                        None
                    };
                    let p_tb = if parse_tool_calls {
                        ps.tag_buf.find(tb_needle)
                    } else {
                        None
                    };
                    let earliest = [
                        p_think.map(|p| (p, 0u8)),
                        p_tc.map(|p| (p, 1u8)),
                        p_tb.map(|p| (p, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(p, _)| p);

                    match earliest {
                        Some((ic, 1)) => {
                            if ic > 0 {
                                on_delta(&ps.tag_buf[..ic], ps.in_think);
                            }
                            ps.tag_buf.drain(..ic + tc_needle.len());
                            ps.in_tool_call = true;
                            ps.tool_call_buf.clear();
                            continue;
                        }
                        Some((ib, 2)) => {
                            if ib > 0 {
                                on_delta(&ps.tag_buf[..ib], ps.in_think);
                            }
                            ps.tag_buf.drain(..ib + tb_needle.len());
                            ps.in_tool_batch = true;
                            continue;
                        }
                        Some((idx, 0)) => {
                            let before = &ps.tag_buf[..idx];
                            if !before.is_empty() {
                                on_delta(before, ps.in_think);
                            }
                            ps.in_think = !ps.in_think;
                            let mut rest_start = idx + think_needle.len();
                            if !ps.in_think {
                                while ps.tag_buf[rest_start..].starts_with('\n') {
                                    rest_start += 1;
                                }
                            } else if ps.tag_buf[rest_start..].starts_with('\n') {
                                rest_start += 1;
                            }
                            ps.tag_buf.drain(..rest_start);
                            continue;
                        }
                        _ => {
                            let mut hold = 0usize;
                            for needle in [think_needle, tc_needle, tb_needle] {
                                let max_p = (needle.len() - 1).min(ps.tag_buf.len());
                                for k in (1..=max_p).rev() {
                                    if ps.tag_buf.is_char_boundary(ps.tag_buf.len() - k)
                                        && ps.tag_buf.ends_with(&needle[..k])
                                    {
                                        hold = hold.max(k);
                                        break;
                                    }
                                }
                            }
                            let emit_len = ps.tag_buf.len() - hold;
                            if emit_len > 0 {
                                let piece = &ps.tag_buf[..emit_len];
                                on_delta(piece, ps.in_think);
                                if !stop_sequences.is_empty() && !ps.in_think {
                                    ps.stop_tail.push_str(piece);
                                    let keep = max_stop_len.saturating_add(128);
                                    if ps.stop_tail.len() > keep * 2 {
                                        let mut cut = ps.stop_tail.len() - keep;
                                        while cut < ps.stop_tail.len() && !ps.stop_tail.is_char_boundary(cut) {
                                            cut += 1;
                                        }
                                        ps.stop_tail.drain(..cut);
                                    }
                                    if stop_sequences.iter().any(|s| !s.is_empty() && ps.stop_tail.contains(s.as_str())) {
                                        ps.hit_stop_seq = true;
                                    }
                                }
                                ps.tag_buf.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
            }
            ready_batch
        };

        'gen_loop: while ps.step_toks < max_tokens {
            if is_cancelled() {
                break;
            }
            if is_qwen4_stop_tok(next) {
                if !ps.pending_tir_batch.is_empty() {
                    let tir_batch = std::mem::take(&mut ps.pending_tir_batch);
                    ps.in_tool_batch = false;
                    ps.awaiting_batch_cont = false;
                    ps.tag_buf.clear();
                    let _pause = DecodePauseGuard::pause(
                        &self.decoding_turns,
                        &self.prefilling_turns,
                        &self.batch_cv,
                    );
                    let boundary_tok = self.tokenizer.im_end_id;
                    let (marker, tool_out, call_cnt, _) = self.execute_qwen4_tir_step(
                        tir_batch,
                        &mut slot,
                        parent_slot_idx,
                        boundary_tok,
                        true,
                        None,
                        passes_override,
                        active_passes,
                        sampling,
                        &tier0,
                        worker_client.as_ref(),
                        &mut tir_fsm,
                        &is_cancelled,
                    )?;
                    ps.tir_hops += call_cnt;
                    on_delta(&marker, true);
                    let delta_ids = self.encode_tir_continuation_ids(
                        boundary_tok,
                        true,
                        &tool_out,
                        thinking_disabled,
                    );
                    ps.history_ids.extend_from_slice(&delta_ids);
                    next = self.prefill_tir_delta_and_sample(
                        &mut slot,
                        &delta_ids,
                        passes_override,
                        sampling,
                        None,
                        overlay_opt,
                    )?;
                    ps.in_think = !thinking_disabled;
                    ps.utf8_buf.clear();
                    loop_guard.reset_for_tir_hop();
                    continue;
                }
                break;
            }
            slot.record_gen_token(next);
            let pending_tir = emit_and_parse(&mut ps, next, &tir_fsm, &mut on_delta);
            if ps.step_toks >= max_tokens || is_cancelled() || ps.hit_stop_seq {
                break;
            }

            // If a Tier-0 or Tier-1 TIR call/batch triggered, pause decode participation (so sibling C=2..12
            // lanes don't stall on tool I/O), execute eligible read-only calls concurrently, emit Modesty-
            // compatible batch/hop telemetry, and inject the continuation directly onto the hot slot!
            if let Some(tir_batch) = pending_tir {
                let _pause = DecodePauseGuard::pause(
                    &self.decoding_turns,
                    &self.prefilling_turns,
                    &self.batch_cv,
                );
                let (marker, tool_out, call_cnt, _) = self.execute_qwen4_tir_step(
                    tir_batch,
                    &mut slot,
                    parent_slot_idx,
                    next,
                    false,
                    None,
                    passes_override,
                    active_passes,
                    sampling,
                    &tier0,
                    worker_client.as_ref(),
                    &mut tir_fsm,
                    &is_cancelled,
                )?;
                ps.tir_hops += call_cnt;
                on_delta(&marker, true);
                let delta_ids =
                    self.encode_tir_continuation_ids(next, false, &tool_out, thinking_disabled);
                ps.history_ids.extend_from_slice(&delta_ids[1..]);
                next = self.prefill_tir_delta_and_sample(
                    &mut slot,
                    &delta_ids,
                    passes_override,
                    sampling,
                    None,
                    overlay_opt,
                )?;
                ps.in_think = !thinking_disabled;
                ps.utf8_buf.clear();
                loop_guard.reset_for_tir_hop();
                continue;
            }

            match loop_guard.on_token(next, ps.in_think, true) {
                Qwen4GuardAction::None => {}
                Qwen4GuardAction::ForceCloseThink { reason, detail } => {
                    tracing::warn!(reason, detail, step_toks = ps.step_toks, "qwen4 loop guard forcing </think> wrap-up");
                    let _pause = DecodePauseGuard::pause(
                        &self.decoding_turns,
                        &self.prefilling_turns,
                        &self.batch_cv,
                    );
                    let close_ids = build_think_close_ids(next);
                    ps.history_ids.extend_from_slice(&close_ids[1..]);
                    next = self.prefill_tir_delta_and_sample(
                        &mut slot,
                        &close_ids,
                        passes_override,
                        sampling,
                        None,
                        overlay_opt,
                    )?;
                    ps.in_think = false;
                    ps.tag_buf.clear();
                    ps.utf8_buf.clear();
                    continue;
                }
                Qwen4GuardAction::StopLoop { reason, detail } => {
                    tracing::warn!(reason, detail, step_toks = ps.step_toks, "qwen4 loop guard stopping degenerate repetition");
                    break;
                }
            }

            // Continuous Batching + Batched DFlash2 (`B=2..=6`, `K=2..=4`) when >= 2 Qwen4 lanes are active!
            // Single-lane (`C=1`): full DFlash2 Block-8 + Prompt-Lookup for BOTH greedy AND temp>0!
            let remaining = max_tokens.saturating_sub(ps.step_toks);
            let use_c_batch = !use_overlay
                && (self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed) >= 2
                    || self.active_turns.load(std::sync::atomic::Ordering::Relaxed) >= 2);
            let mut allow_mid_tir_rollback = true;
            let lookup_hist = &ps.history_ids[..ps.history_ids.len().saturating_sub(1)];
            let spec_res = if use_c_batch {
                allow_mid_tir_rollback = false;
                // Keep multi-lane batched speculation active whenever we are NOT inside or opening
                // a `<tool_call>` block: any valid `<tool_call><function=...>...</tool_call>` spans
                // >= 7 tokens while batched verify commits at most 3 tokens (K<=4), so `</tool_call>`
                // can never commit mid-block before `ps.in_tool_call` drops `max_d` to 0.
                let max_d = if spec_allowed
                    && !ps.in_tool_call
                    && !ps.in_tool_batch
                    && !ps.awaiting_batch_cont
                    && ps.pending_tir_batch.is_empty()
                    && !ps.tag_buf.contains('<')
                    && remaining >= 2
                {
                    (remaining - 1).min(crate::qwen4_executor::QWEN4_BATCH_SPEC_MAX_K - 1)
                } else {
                    0
                };
                Some(self.submit_batch_step(
                    &mut slot,
                    next,
                    lookup_hist,
                    max_d,
                    sampling,
                    Some(active_passes),
                    is_background,
                )?)
            } else {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                if let Some(p) = passes_override {
                    exec.loop_cfg.passes = p.clamp(1, self.max_passes);
                }
                exec.set_active_overlay(overlay_opt.cloned());
                // Single-lane (`C=1`): DFlash2 Block-8 + Prompt-Lookup works for BOTH greedy AND temp>0
                // via exact Greedy-Draft + Independent Target-Sample Matching (0 extra CUDA Graphs)!
                let step_res = if spec_allowed
                    && exec.dflash2.is_some()
                    && remaining >= 2
                {
                    let max_d = (remaining - 1).min(crate::QDF2_MAX_DRAFTS);
                    exec.speculative_step_sampled(&mut slot, next, max_d, sampling, lookup_hist)
                        .map(Some)
                } else {
                    exec.forward_tokens_sampled(&mut slot, &[next], sampling)
                        .map(|tok| {
                            next = tok;
                            None
                        })
                };
                exec.set_active_overlay(None);
                exec.loop_cfg.passes = orig_passes;
                step_res?
            };

            if let Some(res) = spec_res {
                let m = res.tokens.len();
                // Emit verified prefix tokens `0..m-1` (already committed into `slot`) with exact EOS & mid-block TIR rollback!
                for ti in 0..m.saturating_sub(1) {
                    let tok = res.tokens[ti];
                    if is_qwen4_stop_tok(tok) {
                        if !ps.pending_tir_batch.is_empty() {
                            let tir_batch = std::mem::take(&mut ps.pending_tir_batch);
                            ps.in_tool_batch = false;
                            ps.awaiting_batch_cont = false;
                            ps.tag_buf.clear();
                            let _pause = DecodePauseGuard::pause(
                                &self.decoding_turns,
                                &self.prefilling_turns,
                                &self.batch_cv,
                            );
                            let boundary_tok = self.tokenizer.im_end_id;
                            let keep_len = ti + 1;
                            let rollback = if allow_mid_tir_rollback && keep_len < res.n_committed {
                                Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                            } else {
                                None
                            };
                            let (marker, tool_out, call_cnt, rb_consumed) = self
                                .execute_qwen4_tir_step(
                                    tir_batch,
                                    &mut slot,
                                    parent_slot_idx,
                                    boundary_tok,
                                    true,
                                    rollback,
                                    passes_override,
                                    active_passes,
                                    sampling,
                                    &tier0,
                                    worker_client.as_ref(),
                                    &mut tir_fsm,
                                    &is_cancelled,
                                )?;
                            ps.tir_hops += call_cnt;
                            on_delta(&marker, true);
                            let delta_ids = self.encode_tir_continuation_ids(
                                boundary_tok,
                                true,
                                &tool_out,
                                thinking_disabled,
                            );
                            ps.history_ids.extend_from_slice(&delta_ids);
                            next = self.prefill_tir_delta_and_sample(
                                &mut slot,
                                &delta_ids,
                                passes_override,
                                sampling,
                                if rb_consumed { None } else { rollback },
                                overlay_opt,
                            )?;
                            ps.in_think = !thinking_disabled;
                            ps.utf8_buf.clear();
                            loop_guard.reset_for_tir_hop();
                            continue 'gen_loop;
                        }
                        break 'gen_loop;
                    }
                    slot.record_gen_token(tok);
                    let mid_tir = emit_and_parse(&mut ps, tok, &tir_fsm, &mut on_delta);
                    if ps.step_toks >= max_tokens || is_cancelled() || ps.hit_stop_seq {
                        break 'gen_loop;
                    }
                    if let Some(tir_batch) = mid_tir {
                        let _pause = DecodePauseGuard::pause(
                            &self.decoding_turns,
                            &self.prefilling_turns,
                            &self.batch_cv,
                        );
                        let keep_len = ti + 1;
                        let rollback = if allow_mid_tir_rollback && keep_len < res.n_committed {
                            Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                        } else {
                            None
                        };
                        let (marker, tool_out, call_cnt, rb_consumed) = self
                            .execute_qwen4_tir_step(
                                tir_batch,
                                &mut slot,
                                parent_slot_idx,
                                tok,
                                false,
                                rollback,
                                passes_override,
                                active_passes,
                                sampling,
                                &tier0,
                                worker_client.as_ref(),
                                &mut tir_fsm,
                                &is_cancelled,
                            )?;
                        ps.tir_hops += call_cnt;
                        on_delta(&marker, true);
                        let delta_ids = self.encode_tir_continuation_ids(
                            tok,
                            false,
                            &tool_out,
                            thinking_disabled,
                        );
                        ps.history_ids.extend_from_slice(&delta_ids[1..]);
                        next = self.prefill_tir_delta_and_sample(
                            &mut slot,
                            &delta_ids,
                            passes_override,
                            sampling,
                            if rb_consumed { None } else { rollback },
                            overlay_opt,
                        )?;
                        ps.in_think = !thinking_disabled;
                        ps.utf8_buf.clear();
                        loop_guard.reset_window();
                        continue 'gen_loop;
                    }
                    match loop_guard.on_token(tok, ps.in_think, allow_mid_tir_rollback) {
                        Qwen4GuardAction::None => {}
                        Qwen4GuardAction::ForceCloseThink { reason, detail } => {
                            tracing::warn!(reason, detail, step_toks = ps.step_toks, "qwen4 loop guard forcing </think> wrap-up (mid-spec)");
                            let _pause = DecodePauseGuard::pause(
                                &self.decoding_turns,
                                &self.prefilling_turns,
                                &self.batch_cv,
                            );
                            let close_ids = build_think_close_ids(tok);
                            ps.history_ids.extend_from_slice(&close_ids[1..]);
                            let keep_len = ti + 1;
                            let rollback = if keep_len < res.n_committed {
                                Some((res.pos0, res.prev_ple_ctx, &res.verified_block[..keep_len]))
                            } else {
                                None
                            };
                            next = self.prefill_tir_delta_and_sample(
                                &mut slot,
                                &close_ids,
                                passes_override,
                                sampling,
                                rollback,
                                overlay_opt,
                            )?;
                            ps.in_think = false;
                            ps.tag_buf.clear();
                            ps.utf8_buf.clear();
                            continue 'gen_loop;
                        }
                        Qwen4GuardAction::StopLoop { reason, detail } => {
                            tracing::warn!(reason, detail, step_toks = ps.step_toks, "qwen4 loop guard stopping degenerate repetition (mid-spec)");
                            break 'gen_loop;
                        }
                    }
                }
                next = res.tokens[m - 1];
            }
        }
        drop(emit_and_parse);
        if !ps.utf8_buf.is_empty() {
            ps.tag_buf.push_str(&String::from_utf8_lossy(&ps.utf8_buf));
            ps.utf8_buf.clear();
        }
        if !is_cancelled() {
            if ps.in_tool_call {
                // Unclosed `<tool_call>` hit max_tokens/EOS: route truncated markup to reasoning
                // instead of leaking broken `<tool_call><function=...` XML into user-visible `content`.
                let mut unclosed = String::from("<tool_call>");
                unclosed.push_str(&ps.tool_call_buf);
                unclosed.push_str(&ps.tag_buf);
                on_delta(&unclosed, true);
            } else if !ps.tag_buf.is_empty() {
                on_delta(&ps.tag_buf, ps.in_think);
            }
        }
        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
        Ok((
            ps.out_ids.len(),
            ps.out_ids.len() as f64 / elapsed,
            active_passes,
            prompt_len,
            cached_prompt_tokens,
            ps.tir_hops,
            loop_mode,
            ps.emitted_outer_tool_calls,
        ))
    }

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
        let _callee_guard = self.coordinator.acquire_callee_blocking(MotorId::Inkling, 0)?;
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
                || false,
            )?;
            Ok::<String, anyhow::Error>(full)
        })
        .await??;
        Ok(res)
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

    #[test]
    fn qwen4_native_xml_and_json_tir_tool_call_parsing_and_exec() {
        let xml = "\n<function=python_calc>\n<parameter=code>\nprint(17 * 23 + 19)\n</parameter>\n</function>\n";
        let (name, args) = parse_qwen4_tool_call(xml).expect("XML tool call must parse");
        assert_eq!(name, "python_calc");
        assert_eq!(args["code"].as_str().unwrap().trim(), "print(17 * 23 + 19)");

        let engine = barbatos_tir::tier0::Tier0Engine::new("line one\nsecret target=42\nline three");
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
    fn incremental_utf8_decoder_recovers_after_invalid_byte_0xff_and_handles_split_multibyte() {
        let mut buf = Vec::new();
        let mut out = String::new();

        // Invalid byte 0xFF followed by valid ASCII "hello" must emit U+FFFD + "hello" without stalling!
        buf.extend_from_slice(&[0xFF, b'h', b'e', b'l', b'l', b'o']);
        assert!(decode_utf8_incremental(&mut buf, &mut out));
        assert_eq!(out, "\u{FFFD}hello");
        assert!(buf.is_empty());

        // Split 4-byte emoji across two chunks must buffer the incomplete prefix and decode cleanly on completion.
        let emoji = "😀".as_bytes();
        out.clear();
        buf.extend_from_slice(&emoji[..2]);
        assert!(!decode_utf8_incremental(&mut buf, &mut out));
        assert!(out.is_empty());
        assert_eq!(buf.len(), 2);

        buf.extend_from_slice(&emoji[2..]);
        assert!(decode_utf8_incremental(&mut buf, &mut out));
        assert_eq!(out, "😀");
        assert!(buf.is_empty());
    }

    #[test]
    fn three_pool_budget_reserves_inter_motor_grants_and_caps_caller_reasoning() {
        let mut b = ThreePoolTokenBudget::new(1024, 256, 512);
        // Overlapping grants must reserve budget immediately so they cannot double-allocate!
        assert_eq!(b.grant_inter_motor(300), 300);
        assert_eq!(b.reserved_inter_motor, 300);
        assert_eq!(b.grant_inter_motor(300), 212); // max_inter_motor_tokens = 512 -> only 212 left
        assert_eq!(b.reserved_inter_motor, 512);
        assert_eq!(b.grant_inter_motor(50), 0);

        // Settle first grant with lower actual usage -> unused tokens return to pool
        b.settle_inter_motor(300, 100);
        assert_eq!(b.reserved_inter_motor, 212);
        assert_eq!(b.inter_motor_used, 100);
        assert_eq!(b.remaining_inter_motor_budget(), 200);

        // Caller reasoning must respect total_max_tokens & guaranteed_answer_floor
        b.record_caller_reasoning(10_000);
        assert!(
            b.caller_reasoning_used + b.inter_motor_used + b.reserved_inter_motor + b.guaranteed_answer_floor
                <= b.total_max_tokens
        );
        assert_eq!(b.remaining_answer_budget(), 256);
    }

    #[test]
    fn batch_reply_guard_wakes_follower_with_error_on_leader_panic() {
        let reply = Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
        let req = Qwen4BatchReq {
            slot_ptr: std::ptr::null_mut(),
            history_ptr: std::ptr::null(),
            history_len: 0,
            token: 0,
            max_drafts: 0,
            sampling: Qwen4SamplingParams::greedy(),
            passes_override: None,
            is_background: false,
            reply: Arc::clone(&reply),
        };
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = BatchReplyGuard(vec![req]);
            panic!("simulated leader panic");
        }));
        assert!(panic_res.is_err());

        let (lk, _cv) = &*reply;
        let guard = lk.lock().unwrap();
        let res = guard.as_ref().expect("guard Drop must populate reply");
        assert!(res.is_err());
        assert!(res.as_ref().unwrap_err().contains("panicked"));
    }

    #[test]
    fn adaptive_batch_draft_cap_respects_df2_max_batch_and_override() {
        // B=1 always gets full single-lane QDF2_MAX_DRAFTS regardless of df2_max_batch.
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 3, None), crate::QDF2_MAX_DRAFTS);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 5, Some(1)), crate::QDF2_MAX_DRAFTS);

        // Default Blackwell df2_max_batch=4: B=2..=4 -> 2 drafts (K=3), B>=5 -> 0.
        for b in 2..=4 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 4, None), 2);
        }
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(5, 4, None), 0);

        // df2_max_batch=6 enables K=2 at B=5..=6, still clamped above QWEN4_BATCH_SPEC_MAX_B (6).
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(5, 6, None), 1);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(6, 6, None), 1);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(7, 12, None), 0);

        // Lower df2_max_batch=3 disables speculation at B=4..6.
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 3, None), 2);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 3, None), 0);

        // Explicit env override applies only inside 2..=df2_max_batch.min(6).
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 5, Some(1)), 1);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(6, 5, Some(1)), 0);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 5, Some(0)), 0);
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
        assert!(exec.telemetry_block.contains("[tir:batch:b1 count=2 parallel=2 serialized=0 wall="));
        assert!(exec.telemetry_block.contains("[ctx_grep batch=b1 idx=0 call=b1-0 mode=parallel]"));
        assert!(exec.telemetry_block.contains("[ctx_grep batch=b1 idx=1 call=b1-1 mode=parallel]"));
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
}

/// Format the Qwen4 `# Tools` closing suffix, including `<tool_batch>` parallel batching guidance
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
            r#"{"type":"function","function":{"name":"sys_probe","description":"Fast read-only host probe (probes: git_status, git_branch, git_show, git_log, git_diff, systemctl_status, journalctl_tail, nvidia_smi, ps, df, free, ss_listen).","parameters":{"type":"object","properties":{"probe":{"type":"string"},"unit":{"type":"string"},"lines":{"type":"integer"},"cwd":{"type":"string"}},"required":["probe"]}}}"#,
        ),
        (
            "sandbox_patch",
            true,
            r#"{"type":"function","function":{"name":"sandbox_patch","description":"Apply a unified diff inside an isolated copy-on-write shadow workspace without mutating the real repo.","parameters":{"type":"object","properties":{"patch":{"type":"string"},"cwd":{"type":"string"}},"required":["patch"]}}}"#,
        ),
        (
            "sandbox_test",
            true,
            r#"{"type":"function","function":{"name":"sandbox_test","description":"Run a test command inside the isolated shadow workspace.","parameters":{"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"}},"required":["command"]}}}"#,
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

/// Parse either Qwen4's native XML `<function=NAME><parameter=K>V</parameter></function>` format
/// or OpenAI/Qwen JSON `{"name": ..., "arguments": {...}}` inside `<tool_call>...</tool_call>`.
pub fn parse_qwen4_tool_call(raw: &str) -> Option<(String, serde_json::Value)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    // 1. Qwen4 native XML `<function=NAME>...</function>`
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let fn_end = after_eq.find('>')?;
        let name = after_eq[..fn_end].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body = &after_eq[fn_end + 1..];
        let body = body.split("</function>").next().unwrap_or(body);
        let mut map = serde_json::Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_peq = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_peq.find('>') else { break; };
            let key = after_peq[..p_gt].trim().to_string();
            let val_rest = &after_peq[p_gt + 1..];
            let Some(p_close) = val_rest.find("</parameter>") else { break; };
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
        return Some((name, serde_json::Value::Object(map)));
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
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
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
mod qwen4_loop_guard_tests {
    use super::*;

    #[test]
    fn detects_sentence_cycle_in_content_and_stops() {
        let mut g = Qwen4LoopGuard::new(None, false);
        // Simulate a 38-token sentence repeated 4 times (just like the live APK loop)
        let sentence: Vec<u32> = (1000..1038).collect();
        let mut hit = None;
        for rep in 0..5 {
            for &tok in &sentence {
                let act = g.on_token(tok, false, true);
                if act != Qwen4GuardAction::None {
                    hit = Some((rep, act));
                    break;
                }
            }
            if hit.is_some() {
                break;
            }
        }
        assert_eq!(
            hit,
            Some((
                3,
                Qwen4GuardAction::StopLoop {
                    reason: "token_cycle",
                    detail: 38,
                }
            ))
        );
    }

    #[test]
    fn forces_think_close_on_budget_and_stops_on_post_wrap_loop() {
        let mut g = Qwen4LoopGuard::new(Some(10), true);
        let mut wrapped = false;
        for i in 0..10u32 {
            let act = g.on_token(200 + i, true, true);
            if matches!(act, Qwen4GuardAction::ForceCloseThink { reason: "reasoning_budget", .. }) {
                wrapped = true;
            }
        }
        assert!(wrapped);
        // After wrapping to content, 24 identical tokens trigger StopLoop
        let mut stopped = false;
        for _ in 0..30 {
            if matches!(
                g.on_token(777, false, true),
                Qwen4GuardAction::StopLoop { reason: "single_token_repeat", .. }
            ) {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
    }

    #[test]
    fn loop_guard_resets_per_hop_reasoning_on_tir_hop_while_enforcing_cumulative_cap() {
        let mut g = Qwen4LoopGuard::new(Some(10), true);
        // Spend 9 reasoning tokens on hop 1 (just under budget)
        for i in 0..9u32 {
            assert_eq!(g.on_token(100 + i, true, true), Qwen4GuardAction::None);
        }
        // TIR hop returns fresh evidence -> per-hop reasoning counter resets
        g.reset_for_tir_hop();
        // Hop 2 can think for another 9 tokens without hitting the 10-token per-hop cap
        for i in 0..9u32 {
            assert_eq!(g.on_token(200 + i, true, true), Qwen4GuardAction::None);
        }
        // Keep doing TIR hops until cumulative cap (4 * 10 = 40) fires
        let mut cum_hit = false;
        for hop in 0..4u32 {
            g.reset_for_tir_hop();
            for i in 0..9u32 {
                if matches!(
                    g.on_token(300 + hop * 20 + i, true, true),
                    Qwen4GuardAction::ForceCloseThink {
                        reason: "cumulative_reasoning_budget",
                        ..
                    }
                ) {
                    cum_hit = true;
                    break;
                }
            }
            if cum_hit {
                break;
            }
        }
        assert!(cum_hit, "cumulative reasoning ceiling must still trigger");
    }

    #[test]
    fn fork_branch_sampling_bans_and_answer_strips_stray_tool_calls() {
        let sp = crate::qwen4_executor::Qwen4SamplingParams::greedy()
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
}
