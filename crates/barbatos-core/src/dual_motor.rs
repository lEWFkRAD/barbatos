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

// Backwards-compatibility re-exports for callers importing Qwen4 serving runtime & TIR helpers from `dual_motor`.
pub use crate::qwen4::runtime::Qwen4PeerRuntime;
pub use crate::qwen4::tir_runner::{
    extract_fork_branch_answer, parse_qwen4_tool_batch, parse_qwen4_tool_call,
    qwen4_tier0_tool_schemas, qwen4_tier1_kernel_tool_schemas, qwen4_tir_system_tools_block,
    qwen4_tool_batch_prompt_suffix, Qwen4TirOptions,
};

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

}
