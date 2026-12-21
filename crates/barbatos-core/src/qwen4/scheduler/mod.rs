//! Continuous batching queue, speculative batch draft policy, turn priority accounting, and slot picking.

use std::sync::Arc;

use anyhow::Result;

use super::prefix_pool::PrefixCheckpoint;
use super::runtime::Qwen4PeerRuntime;
use super::slot::Qwen4LoopFingerprint;
use super::spec_trait::{Qwen4Drafter, SpecMethod};
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu};

/// Whether the zero-stampede dedicated batch-driver thread + async worker delta overlap
/// is enabled (default ON; set `BARBATOS_QWEN4_ASYNC_OVERLAP=0` to revert to legacy
/// caller-elected leader-follower scheduling and synchronous delta delivery).
#[inline]
pub(super) fn qwen4_async_overlap_enabled() -> bool {
    super::runtime_config::global().async_overlap
}

/// Optional microsecond cap for the batch driver's brief lock-free adaptive coalescing spin
/// immediately after dispatching a multi-lane decode step (default 80 µs, clamped 0..=500;
/// `0` disables spinning).
#[inline]
fn qwen4_coalesce_spin_us() -> u64 {
    super::runtime_config::global().coalesce_spin_us
}

/// Per-request dedicated completion primitive using `std::thread::park` / `unpark`.
/// Waking `B` completed lanes NEVER touches `batch_q` or `batch_cv` — eliminating
/// the 64-thread thundering herd completely.
pub(super) struct ReplySlot<T> {
    ready: std::sync::atomic::AtomicBool,
    val: parking_lot::Mutex<Option<std::result::Result<T, String>>>,
    waiter: std::thread::Thread,
}

impl<T> ReplySlot<T> {
    #[inline]
    pub(super) fn new_for_current_thread() -> Arc<Self> {
        Arc::new(Self {
            ready: std::sync::atomic::AtomicBool::new(false),
            val: parking_lot::Mutex::new(None),
            waiter: std::thread::current(),
        })
    }

    /// Populate the reply (if not already populated) and unpark ONLY this request's thread.
    #[inline]
    pub(super) fn complete(&self, res: std::result::Result<T, String>) {
        {
            let mut g = self.val.lock();
            if g.is_none() {
                *g = Some(res);
            }
        }
        self.ready.store(true, std::sync::atomic::Ordering::Release);
        self.waiter.unpark();
    }

    #[inline]
    pub(super) fn is_ready(&self) -> bool {
        self.ready.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub(super) fn take_ready(&self) -> Result<T> {
        let mut g = self.val.lock();
        g.take()
            .unwrap_or_else(|| Err("qwen4 reply slot ready with empty payload".to_string()))
            .map_err(|e| anyhow::anyhow!(e))
    }

    /// Block the current thread until `complete()` is called (zero `batch_q` contention).
    #[inline]
    pub(super) fn wait(&self) -> Result<T> {
        while !self.ready.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::park();
        }
        self.take_ready()
    }
}

/// Reply payload for a batched decode step: avoids per-lane `Vec` allocations on the hot
/// non-speculative `K=1` path (`B > df2_max_batch`, e.g. `B=64`).
pub(super) enum Qwen4BatchReply {
    SingleTok(u32),
    Spec(crate::qwen4::Qwen4SpecStepResult),
}

impl Qwen4BatchReply {
    #[inline]
    pub(super) fn into_spec_result(
        self,
        input_tok: u32,
        slot: &Qwen4SlotStateGpu,
    ) -> crate::qwen4::Qwen4SpecStepResult {
        match self {
            Self::Spec(sr) => sr,
            Self::SingleTok(tok) => crate::qwen4::Qwen4SpecStepResult {
                tokens: vec![tok],
                pos0: slot.pos.saturating_sub(1),
                prev_ple_ctx: slot.ple_prev_tokens,
                verified_block: vec![input_tok],
                n_committed: 1,
            },
        }
    }
}

/// Panic-safe in-flight handle for an asynchronously enqueued decode step.
///
/// The `PhantomData<(&'a mut Qwen4SlotStateGpu, &'a [u32])>` statically prevents the caller
/// from touching `slot` or `history` while the GPU batch driver holds raw pointers to them,
/// while allowing disjoint host work (e.g., `on_delta` SSE delivery) to execute concurrently
/// with GPU step `N+1`. `Drop` guarantees synchronous completion even if an overlapping
/// callback unwinds!
pub(super) struct BatchStepHandle<'a> {
    reply: Option<Arc<ReplySlot<Qwen4BatchReply>>>,
    legacy_rt: Option<&'a Qwen4PeerRuntime>,
    _borrow: std::marker::PhantomData<(&'a mut Qwen4SlotStateGpu, &'a [u32])>,
}

impl<'a> BatchStepHandle<'a> {
    #[inline]
    fn async_ready(reply: Arc<ReplySlot<Qwen4BatchReply>>) -> Self {
        Self {
            reply: Some(reply),
            legacy_rt: None,
            _borrow: std::marker::PhantomData,
        }
    }

    #[inline]
    fn legacy(rt: &'a Qwen4PeerRuntime, reply: Arc<ReplySlot<Qwen4BatchReply>>) -> Self {
        Self {
            reply: Some(reply),
            legacy_rt: Some(rt),
            _borrow: std::marker::PhantomData,
        }
    }

    /// Block until the GPU step completes and return its reply.
    #[inline]
    pub(super) fn wait(mut self) -> Result<Qwen4BatchReply> {
        let reply = self
            .reply
            .take()
            .expect("BatchStepHandle::wait called with empty reply");
        if let Some(rt) = self.legacy_rt.take() {
            rt.wait_legacy_reply(&reply)
        } else {
            reply.wait()
        }
    }
}

impl Drop for BatchStepHandle<'_> {
    fn drop(&mut self) {
        if let Some(reply) = self.reply.take() {
            if let Some(rt) = self.legacy_rt.take() {
                let _ = rt.wait_legacy_reply(&reply);
            } else {
                let _ = reply.wait();
            }
        }
    }
}

pub(super) struct Qwen4BatchReq {
    // Safety: Submitting thread holds exclusive lock on `self.slots[slot_idx]` and blocks
    // (via `BatchStepHandle` / `ReplySlot::wait`) until the batch driver releases
    // `&mut Qwen4SlotStateGpu` and signals completion.
    slot_ptr: *mut Qwen4SlotStateGpu,
    history_ptr: *const u32,
    history_len: usize,
    token: u32,
    max_drafts: usize,
    bypasses: u32,
    zero_draft_bypasses: u32,
    sampling: Qwen4SamplingParams,
    passes: usize,
    is_background: bool,
    reply: Arc<ReplySlot<Qwen4BatchReply>>,
}

unsafe impl Send for Qwen4BatchReq {}

/// RAII guard for a popped batch of `Qwen4BatchReq`: if the driver/leader unwinds/panics before
/// delivering replies, every remaining waiting thread is immediately unparked with an error
/// instead of deadlocking indefinitely.
pub(super) struct BatchReplyGuard(Vec<Qwen4BatchReq>);

impl Drop for BatchReplyGuard {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            req.reply
                .complete(Err("qwen4 batch leader panicked".to_string()));
        }
    }
}

pub(super) struct Qwen4PrefillChunkReq {
    // Safety: Submitting thread holds exclusive lock on `self.slots[slot_idx]` and blocks
    // synchronously on `reply` until the batch driver finishes and signals.
    slot_ptr: *mut Qwen4SlotStateGpu,
    tokens_ptr: *const u32,
    tokens_len: usize,
    passes: usize,
    is_background: bool,
    reply: Arc<ReplySlot<()>>,
}

unsafe impl Send for Qwen4PrefillChunkReq {}

struct PrefillReplyGuard(Option<Qwen4PrefillChunkReq>);

impl Drop for PrefillReplyGuard {
    fn drop(&mut self) {
        if let Some(req) = self.0.take() {
            req.reply
                .complete(Err("qwen4 batch leader panicked".to_string()));
        }
    }
}

pub(super) struct Qwen4BatchQueue {
    pub(super) leader_active: bool,
    pub(super) driver_active: bool,
    pub(super) driver_idle: bool,
    pub(super) driver_coalescing: bool,
    pub(super) wake_target: usize,
    pub(super) shutdown: bool,
    pub(super) queue: std::collections::VecDeque<Qwen4BatchReq>,
    pub(super) prefill_queue: std::collections::VecDeque<Qwen4PrefillChunkReq>,
    /// Cooldown steps remaining before piggybacking another background prefill onto interactive decode.
    pub(super) bg_piggy_cd: u32,
    /// Cooldown steps remaining before piggybacking another interactive prefill onto interactive decode.
    pub(super) int_piggy_cd: u32,
}

impl Qwen4BatchQueue {
    pub(super) fn new() -> Self {
        Self {
            leader_active: false,
            driver_active: false,
            driver_idle: false,
            driver_coalescing: false,
            wake_target: 0,
            shutdown: false,
            queue: std::collections::VecDeque::with_capacity(
                crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP,
            ),
            prefill_queue: std::collections::VecDeque::with_capacity(16),
            bg_piggy_cd: 0,
            int_piggy_cd: 0,
        }
    }

    pub(super) fn fail_all_queued(&mut self, msg: &str) {
        for req in self.queue.drain(..) {
            req.reply.complete(Err(msg.to_string()));
        }
        for req in self.prefill_queue.drain(..) {
            req.reply.complete(Err(msg.to_string()));
        }
    }
}

impl Qwen4PeerRuntime {
    /// Return `(continuous_batch_steps, continuous_batch_tokens)` executed across multi-lane Qwen4 batches (`B >= 2`).
    pub fn continuous_batch_stats(&self) -> (u64, u64) {
        (
            self.batch_steps.load(std::sync::atomic::Ordering::Relaxed),
            self.batch_tokens.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Return `(piggyback_steps, piggyback_prefill_tokens)` executed via mixed prefill+decode steps.
    pub fn piggyback_stats(&self) -> (u64, u64) {
        (
            self.piggyback_steps
                .load(std::sync::atomic::Ordering::Relaxed),
            self.piggyback_prefill_tokens
                .load(std::sync::atomic::Ordering::Relaxed),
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
    /// - `2 <= B <= df2_max_batch.min(qwen4_batch_spec_max_b())`:
    ///   - `B = 9..=12` (wide), or 13..=16 (wide + SPEC16): 1 draft, K=2.
    ///   - `B = 7..=8` (opt-in only): 2 drafts, K=3; overrides respect the row cap.
    ///   - `B = 2..=6`: 3 drafts (`K=4`, peak aggregate + per-lane tok/s across C=2..6 with fused 6-launch tap commit)
    /// - `B > df2_max_batch` -> 0 drafts (`K=1`, no tap commit overhead)
    ///
    /// Explicit `BARBATOS_QWEN4_BATCH_DRAFTS=0..3` still overrides `B >= 2` when `B <= df2_max_batch`.
    pub(crate) fn adaptive_batch_draft_cap(
        b_len: usize,
        df2_max_batch: usize,
        env_override: Option<usize>,
    ) -> usize {
        Self::adaptive_batch_draft_cap_for(
            b_len,
            df2_max_batch,
            env_override,
            crate::qwen4::qwen4_batch_spec_max_b(),
        )
    }

    /// Pure (env-free) variant so CPU tests can exercise the wide-mode
    /// boundaries without mutating process-global env state.
    pub(crate) fn adaptive_batch_draft_cap_for(
        b_len: usize,
        df2_max_batch: usize,
        env_override: Option<usize>,
        max_b: usize,
    ) -> usize {
        if b_len == 1 {
            return crate::QDF2_MAX_DRAFTS;
        }
        if b_len > df2_max_batch {
            return 0;
        }
        let cap = crate::qwen4::batch_draft_limit(b_len, max_b);
        env_override.unwrap_or(cap).min(cap)
    }

    /// Spawn the single dedicated background batch-driver thread for this runtime when
    /// `BARBATOS_QWEN4_ASYNC_OVERLAP` is enabled (default ON).
    ///
    /// Uses `Weak<Self>` outside active steps so `Arc<Qwen4PeerRuntime>` drops cleanly with
    /// zero reference cycles, and joins cleanly in `Qwen4PeerRuntime::drop`.
    pub(super) fn start_batch_driver_if_enabled(self: &Arc<Self>) {
        if !qwen4_async_overlap_enabled() {
            return;
        }
        {
            let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            if st.driver_active || st.shutdown {
                return;
            }
            st.driver_active = true;
        }
        let weak = Arc::downgrade(self);
        let batch_q = Arc::clone(&self.batch_q);
        let batch_cv = Arc::clone(&self.batch_cv);
        let queued_decode_len = Arc::clone(&self.queued_decode_len);
        let queued_prefill_len = Arc::clone(&self.queued_prefill_len);
        let shutdown_flag = Arc::clone(&self.batch_shutdown);
        let max_b = self
            .num_chat_lanes()
            .clamp(1, crate::qwen4::qwen4_max_batch_decode());
        let spawn_res = std::thread::Builder::new()
            .name("qwen4-batch-driver".to_string())
            .spawn(move || {
                use std::sync::atomic::Ordering::Acquire;
                let spin_us = qwen4_coalesce_spin_us();
                let mut last_decode_batch_len: usize = 0;
                loop {
                    // Brief adaptive lock-free spin right after dispatching a multi-lane decode
                    // batch so returning workers racing to re-enqueue step N+1 never pay a Linux
                    // futex sleep+wakeup round-trip on the driver thread!
                    if spin_us > 0
                        && last_decode_batch_len >= 2
                        && !shutdown_flag.load(Acquire)
                        && queued_prefill_len.load(Acquire) == 0
                    {
                        if let Some(rt_probe) = weak.upgrade() {
                            let spin_deadline = std::time::Instant::now()
                                + std::time::Duration::from_micros(spin_us);
                            loop {
                                if shutdown_flag.load(Acquire)
                                    || queued_prefill_len.load(Acquire) > 0
                                {
                                    break;
                                }
                                let dec_cur = rt_probe.decoding_turns.load(Acquire);
                                if dec_cur < 2 {
                                    break;
                                }
                                let target = dec_cur.clamp(1, max_b);
                                if queued_decode_len.load(Acquire) >= target {
                                    break;
                                }
                                if std::time::Instant::now() >= spin_deadline {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            drop(rt_probe);
                        }
                    }

                    // Park cleanly without holding a strong `Arc<Qwen4PeerRuntime>` so `Drop` fires.
                    {
                        let mut st = batch_q.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.shutdown && st.queue.is_empty() && st.prefill_queue.is_empty() {
                            st.driver_idle = true;
                            st = batch_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        st.driver_idle = false;
                        if st.shutdown {
                            st.fail_all_queued("qwen4 batch driver shutting down");
                            queued_decode_len.store(0, std::sync::atomic::Ordering::Release);
                            queued_prefill_len.store(0, std::sync::atomic::Ordering::Release);
                            st.driver_active = false;
                            break;
                        }
                    }

                    let Some(rt) = weak.upgrade() else {
                        let mut st = batch_q.lock().unwrap_or_else(|e| e.into_inner());
                        st.fail_all_queued("qwen4 runtime dropped");
                        queued_decode_len.store(0, std::sync::atomic::Ordering::Release);
                        queued_prefill_len.store(0, std::sync::atomic::Ordering::Release);
                        st.driver_active = false;
                        break;
                    };

                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        rt.execute_one_batch_step_inner(true, last_decode_batch_len)
                    }));
                    match step_res {
                        Ok(n_decoded) => {
                            last_decode_batch_len = n_decoded;
                        }
                        Err(_) => {
                            last_decode_batch_len = 0;
                            tracing::error!(
                                "qwen4-batch-driver caught panic in batch step; recovering driver loop"
                            );
                        }
                    }
                    // Release strong `Arc` before looping back to wait.
                    drop(rt);
                }
            });
        match spawn_res {
            Ok(handle) => {
                *self.batch_driver.lock() = Some(handle);
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "failed to spawn qwen4-batch-driver thread; falling back to leader-follower mode"
                );
                let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
                st.driver_active = false;
            }
        }
    }

    /// Cleanly stop and join the dedicated background batch-driver thread (called from `Drop`).
    pub(super) fn stop_batch_driver(&self) {
        self.batch_shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        {
            let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.fail_all_queued("qwen4 runtime shutting down");
            self.queued_decode_len
                .store(0, std::sync::atomic::Ordering::Release);
            self.queued_prefill_len
                .store(0, std::sync::atomic::Ordering::Release);
            self.batch_cv.notify_all();
        }
        if let Some(handle) = self.batch_driver.lock().take() {
            // Avoid self-join deadlock if `Drop` fired from the driver thread releasing the last Arc.
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    /// Enqueue one decode step into the continuous-batching coordinator and return an in-flight
    /// `BatchStepHandle` without blocking yet. When the dedicated batch driver is active, the GPU
    /// begins step `N+1` immediately while the caller overlaps disjoint host work (e.g. `on_delta`
    /// SSE delivery) before calling `handle.wait()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_batch_step_async<'a>(
        &'a self,
        slot: &'a mut Qwen4SlotStateGpu,
        token: u32,
        history: &'a [u32],
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        passes_override: Option<usize>,
        is_background: bool,
    ) -> BatchStepHandle<'a> {
        let passes = passes_override
            .unwrap_or_else(|| self.default_loop_passes())
            .clamp(1, self.max_passes);
        let reply = ReplySlot::new_for_current_thread();
        let req = Qwen4BatchReq {
            slot_ptr: slot as *mut Qwen4SlotStateGpu,
            history_ptr: history.as_ptr(),
            history_len: history.len(),
            token,
            max_drafts,
            bypasses: 0,
            zero_draft_bypasses: 0,
            sampling,
            passes,
            is_background,
            reply: Arc::clone(&reply),
        };
        let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown {
            drop(st);
            reply.complete(Err("qwen4 runtime shutting down".to_string()));
            return BatchStepHandle::async_ready(reply);
        }
        if is_background || st.queue.back().is_none_or(|r| !r.is_background) {
            // O(1) fast path for background pushes and interactive pushes when no background
            // lanes are queued ahead of the tail.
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
        let qlen = st.queue.len();
        self.queued_decode_len
            .store(qlen, std::sync::atomic::Ordering::Release);
        if st.driver_active {
            // Wake the single dedicated driver ONLY when idle or when hitting its wake_target!
            if st.driver_idle || (st.driver_coalescing && qlen >= st.wake_target) {
                self.batch_cv.notify_one();
            }
            drop(st);
            BatchStepHandle::async_ready(reply)
        } else {
            self.batch_cv.notify_all();
            drop(st);
            BatchStepHandle::legacy(self, reply)
        }
    }

    /// Synchronous helper returning `Qwen4BatchReply` directly (zero `Vec` allocations on `K=1`).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(super) fn submit_batch_step_fast(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        token: u32,
        history: &[u32],
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        passes_override: Option<usize>,
        is_background: bool,
    ) -> Result<Qwen4BatchReply> {
        self.enqueue_batch_step_async(
            slot,
            token,
            history,
            max_drafts,
            sampling,
            passes_override,
            is_background,
        )
        .wait()
    }

    /// Legacy caller-elected leader-follower wait loop (`BARBATOS_QWEN4_ASYNC_OVERLAP=0`).
    fn wait_legacy_reply<T>(&self, reply: &ReplySlot<T>) -> Result<T> {
        let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if reply.is_ready() {
                drop(st);
                return reply.take_ready();
            }
            if !st.leader_active {
                st.leader_active = true;
                drop(st);
                self.execute_one_batch_step_legacy();
                st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            } else {
                st = self.batch_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    /// Submit one decode step from a concurrently decoding Qwen4 lane into the
    /// continuous batching coordinator (`B = 1..=64` lanes share 1 weight pass,
    /// with Batched DFlash2 speculative decoding `K = 2..=4` up to `df2_max_batch` when idle of prefill,
    /// or piggyback mixed prefill+decode when a prefill chunk is queued!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_batch_step(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        token: u32,
        history: &[u32],
        max_drafts: usize,
        sampling: Qwen4SamplingParams,
        passes_override: Option<usize>,
        is_background: bool,
    ) -> Result<crate::qwen4::Qwen4SpecStepResult> {
        let reply = self
            .enqueue_batch_step_async(
                slot,
                token,
                history,
                max_drafts,
                sampling,
                passes_override,
                is_background,
            )
            .wait()?;
        Ok(reply.into_spec_result(token, slot))
    }

    /// Submit one prefill chunk into the shared continuous-batching coordinator so it piggybacks
    /// on the active decode batch in ONE unified forward pass (sharing all 40 layers of projection
    /// and NVFP4 MoE weight reads instead of alternating prefill vs decode on `self.exec.lock()`).
    pub(super) fn submit_prefill_chunk(
        &self,
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        passes_override: Option<usize>,
        is_background: bool,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let passes = passes_override
            .unwrap_or_else(|| self.default_loop_passes())
            .clamp(1, self.max_passes);
        let reply = ReplySlot::new_for_current_thread();
        let req = Qwen4PrefillChunkReq {
            slot_ptr: slot as *mut Qwen4SlotStateGpu,
            tokens_ptr: tokens.as_ptr(),
            tokens_len: tokens.len(),
            passes,
            is_background,
            reply: Arc::clone(&reply),
        };
        let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown {
            drop(st);
            return Err(anyhow::anyhow!("qwen4 runtime shutting down"));
        }
        if is_background || st.prefill_queue.back().is_none_or(|r| !r.is_background) {
            st.prefill_queue.push_back(req);
        } else {
            let pos = st
                .prefill_queue
                .iter()
                .position(|r| r.is_background)
                .unwrap_or(st.prefill_queue.len());
            st.prefill_queue.insert(pos, req);
        }
        self.queued_prefill_len
            .store(st.prefill_queue.len(), std::sync::atomic::Ordering::Release);
        if st.driver_active {
            if st.driver_idle || st.driver_coalescing {
                self.batch_cv.notify_one();
            }
            drop(st);
            reply.wait()
        } else {
            self.batch_cv.notify_all();
            drop(st);
            self.wait_legacy_reply(&reply)
        }
    }

    /// Execute EXACTLY ONE coalesced step under legacy caller-elected leader mode
    /// (`BARBATOS_QWEN4_ASYNC_OVERLAP=0`), releasing leadership via `LeaderGuard` on return/panic.
    fn execute_one_batch_step_legacy(&self) {
        struct LeaderGuard<'a> {
            rt: &'a Qwen4PeerRuntime,
        }
        impl Drop for LeaderGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.rt.batch_q.lock().unwrap_or_else(|e| e.into_inner());
                st.leader_active = false;
                self.rt.batch_cv.notify_all();
            }
        }
        let _leader_guard = LeaderGuard { rt: self };
        let _ = self.execute_one_batch_step_inner(false, 0);
    }

    /// Execute EXACTLY ONE coalesced step (Mixed piggyback, Pure decode, or Pure prefill)
    /// and return the number of decode lanes executed in this step (used by the dedicated driver
    /// as the adaptive `expected_returning` hint for step `N+1`).
    fn execute_one_batch_step_inner(&self, is_driver: bool, expected_returning: usize) -> usize {
        let allow_batch_spec = !super::runtime_config::global().disable_batch_spec;
        let max_b = self
            .num_chat_lanes()
            .clamp(1, crate::qwen4::qwen4_max_batch_decode());

        let (batch, prefill_req) = {
            let mut st = self.batch_q.lock().unwrap_or_else(|e| e.into_inner());
            if st.queue.is_empty() && st.prefill_queue.is_empty() {
                return 0;
            }
            // Mixed prefill+decode piggyback keeps the original 24-lane cap;
            // pure decode (including paced pure-DFlash2 steps when piggyback is on cooldown)
            // opens up to the latched 64-lane cap when BATCH64=1.
            let prefill_due_for_wait = !st.prefill_queue.is_empty()
                && (st.queue.iter().all(|r| r.is_background)
                    || st.prefill_queue.iter().any(|p| {
                        prefill_due_for_passes(
                            &st.prefill_queue,
                            p.passes,
                            true,
                            st.bg_piggy_cd,
                            st.int_piggy_cd,
                        )
                    }));
            let batch_cap = if prefill_due_for_wait {
                max_b.min(crate::qwen4::QWEN4_MAX_BATCH_DECODE)
            } else {
                max_b
            };
            // Adaptive burst coalescing: wake immediately once all active decoders are queued;
            // allow up to 1-2ms safety ceiling when sibling prompts are finishing prefill or
            // >=4 lanes are active so Linux CFS wake jitter never splits a full batch, while
            // tracking `wake_target` so the dedicated driver wakes on the EXACT last arrival!
            let dec_now = self
                .decoding_turns
                .load(std::sync::atomic::Ordering::Acquire);
            let pref_now = self
                .prefilling_turns
                .load(std::sync::atomic::Ordering::Relaxed);
            let wait_cap = if dec_now >= 8 {
                if expected_returning >= 8 && pref_now == 0 {
                    // Active steady-state high-B decode: all returning workers were just unparked;
                    // use a tight 1.0ms ceiling to avoid straggler ITL stalls while preventing splits.
                    std::time::Duration::from_micros(1000)
                } else {
                    std::time::Duration::from_micros(1500)
                }
            } else if pref_now > 0 || dec_now >= 4 {
                std::time::Duration::from_micros(750)
            } else {
                std::time::Duration::from_micros(250)
            };
            let target_now = if dec_now == 0 && !st.prefill_queue.is_empty() {
                0
            } else {
                dec_now.clamp(1, batch_cap)
            };
            if st.queue.len() < target_now {
                let deadline = std::time::Instant::now() + wait_cap;
                loop {
                    let dec_cur = self
                        .decoding_turns
                        .load(std::sync::atomic::Ordering::Acquire);
                    let target = if dec_cur == 0 && !st.prefill_queue.is_empty() {
                        0
                    } else {
                        dec_cur.clamp(1, batch_cap)
                    };
                    if st.queue.len() >= target || st.shutdown {
                        break;
                    }
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        break;
                    }
                    if is_driver {
                        st.driver_coalescing = true;
                        st.wake_target = target;
                    }
                    let (new_st, res) = self
                        .batch_cv
                        .wait_timeout(st, deadline - now)
                        .unwrap_or_else(|e| e.into_inner());
                    st = new_st;
                    if res.timed_out() {
                        break;
                    }
                }
                if is_driver {
                    st.driver_coalescing = false;
                }
            }
            // Optional fairness at selection only. Never detach a waiting caller.
            // Note: read once on first batch step via OnceLock.
            let rt_cfg = super::runtime_config::global();
            let limit = rt_cfg.bg_bypass_limit;
            let isolate_zero_draft = rt_cfg.isolate_zero_draft;
            let bg_defer_max_b = rt_cfg.bg_defer_max_b;
            let picked = if !st.queue.is_empty() {
                let st_ref = &mut *st;
                let prefill_queue = &st_ref.prefill_queue;
                let bg_cd_snap = st_ref.bg_piggy_cd;
                let int_cd_snap = st_ref.int_piggy_cd;
                let b = select_decode_batch_with_policy(
                    &mut st_ref.queue,
                    |passes, has_interactive| {
                        prefill_due_for_passes(
                            prefill_queue,
                            passes,
                            has_interactive,
                            bg_cd_snap,
                            int_cd_snap,
                        )
                    },
                    max_b,
                    self.df2_max_batch,
                    bg_defer_max_b,
                    limit,
                    isolate_zero_draft,
                );
                let key_passes = b[0].passes;
                let has_interactive_decode = b.iter().any(|r| !r.is_background);
                let bg_stride = rt_cfg.bg_piggyback_stride;
                let int_stride = rt_cfg.int_piggyback_stride;
                // Pace eager mixed piggyback passes so interactive decode stays in CUDA-Graphed
                // DFlash2 for `bg_stride` (default 3) consecutive steps between background prefill
                // chunks instead of dropping every single token into eager non-speculative passes!
                let pr = if b.len() <= crate::qwen4::QWEN4_MAX_BATCH_DECODE {
                    pop_paced_piggyback_prefill(
                        &mut st_ref.prefill_queue,
                        key_passes,
                        has_interactive_decode,
                        &mut st_ref.bg_piggy_cd,
                        &mut st_ref.int_piggy_cd,
                        bg_stride,
                        int_stride,
                    )
                } else {
                    // Pure-decode batch exceeded the 24-lane mixed piggyback cap (BATCH64=1 on a
                    // paced step); still advance cooldowns so the next due step clamps to 24 and pops.
                    tick_paced_piggyback_cooldowns(
                        &st_ref.prefill_queue,
                        key_passes,
                        has_interactive_decode,
                        &mut st_ref.bg_piggy_cd,
                        &mut st_ref.int_piggy_cd,
                    );
                    None
                };
                (b, pr)
            } else if let Some(pr) = st.prefill_queue.pop_front() {
                (Vec::new(), Some(pr))
            } else {
                return 0;
            };
            self.queued_decode_len
                .store(st.queue.len(), std::sync::atomic::Ordering::Release);
            self.queued_prefill_len
                .store(st.prefill_queue.len(), std::sync::atomic::Ordering::Release);
            picked
        };

        // RAII guards guarantee every popped request is unparked with an error on any panic!
        let mut batch_guard = BatchReplyGuard(batch);
        let mut prefill_guard = PrefillReplyGuard(prefill_req);

        if batch_guard.0.is_empty() {
            // Case C: pure prefill chunk (no active decoders queued).
            let Some(pr) = prefill_guard.0.take() else {
                return 0;
            };
            let prefill_res: Result<()> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = pr.passes.clamp(1, self.max_passes);
                let slot_ref = unsafe { &mut *pr.slot_ptr };
                let toks_slice =
                    unsafe { std::slice::from_raw_parts(pr.tokens_ptr, pr.tokens_len) };
                let r = exec
                    .forward_chunk_with_taps_and_overlay(slot_ref, toks_slice, false, false, None)
                    .and_then(|()| exec.stream.sync().map_err(anyhow::Error::from));
                exec.loop_cfg.passes = orig_passes;
                r
            };
            pr.reply.complete(prefill_res.map_err(|e| format!("{e:#}")));
            0
        } else if let Some(pr) = prefill_guard.0.take() {
            // Case A: PIGGYBACK MIXED PREFILL + DECODE in ONE shared forward pass!
            // When opt-in `BARBATOS_QWEN4_MIXED_SPEC=1` is enabled and all decode lanes are
            // DFlash2-ready, fuses `P` prefill + `B*K` speculative verify into the same pass.
            let key_passes = batch_guard.0[0].passes;
            let b_len = batch_guard.0.len();
            let mut toks = [0u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
            let mut samplings =
                [Qwen4SamplingParams::greedy(); crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
            let mut min_req_drafts = usize::MAX;
            for (bi, req) in batch_guard.0.iter().enumerate() {
                toks[bi] = req.token;
                samplings[bi] = req.sampling;
                min_req_drafts = min_req_drafts.min(req.max_drafts);
            }
            if b_len == 0 {
                min_req_drafts = 0;
            }
            let p_len = pr.tokens_len;
            let env_d_override = super::runtime_config::global().batch_drafts_override;
            enum MixedOut {
                SingleToks(Vec<u32>),
                Spec(Vec<crate::qwen4::Qwen4SpecStepResult>),
            }
            let mixed_res: Result<MixedOut> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = key_passes.clamp(1, self.max_passes);
                let prefill_slot = unsafe { &mut *pr.slot_ptr };
                let prefill_toks =
                    unsafe { std::slice::from_raw_parts(pr.tokens_ptr, pr.tokens_len) };
                let mut slot_refs_uninit: [std::mem::MaybeUninit<&mut Qwen4SlotStateGpu>;
                    crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP] =
                    [const { std::mem::MaybeUninit::uninit() };
                        crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                for (bi, r) in batch_guard.0.iter().enumerate() {
                    slot_refs_uninit[bi].write(unsafe { &mut *r.slot_ptr });
                }
                let slot_refs: &mut [&mut Qwen4SlotStateGpu] = unsafe {
                    std::slice::from_raw_parts_mut(slot_refs_uninit.as_mut_ptr() as *mut _, b_len)
                };
                let has_dflash2 = exec.spec_method == SpecMethod::Dflash2 && exec.dflash2.is_some();
                let all_can_draft = if let Some(ref df2_ref) = exec.dflash2 {
                    slot_refs.iter().all(|s| {
                        s.slot_uid != prefill_slot.slot_uid && df2_ref.can_draft(&s.spec, s.pos)
                    })
                } else {
                    false
                };
                let mixed_drafts = crate::qwen4::speculative::mixed_spec_draft_count(
                    crate::qwen4::qwen4_mixed_spec_enabled(),
                    b_len,
                    p_len,
                    exec.df2_max_batch,
                    crate::qwen4::qwen4_batch_spec_max_b(),
                    exec.max_exec_rows(),
                    min_req_drafts,
                    env_d_override,
                    has_dflash2,
                    all_can_draft,
                );
                let r = if mixed_drafts >= 1 {
                    let mut histories: [&[u32]; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP] =
                        [&[]; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                    for (bi, r) in batch_guard.0.iter().enumerate() {
                        histories[bi] =
                            unsafe { std::slice::from_raw_parts(r.history_ptr, r.history_len) };
                    }
                    exec.forward_mixed_prefill_spec_sampled(
                        prefill_slot,
                        prefill_toks,
                        slot_refs,
                        &toks[..b_len],
                        &histories[..b_len],
                        &samplings[..b_len],
                        mixed_drafts,
                        None,
                    )
                    .map(MixedOut::Spec)
                } else {
                    exec.forward_mixed_prefill_decode_sampled(
                        prefill_slot,
                        prefill_toks,
                        slot_refs,
                        &toks[..b_len],
                        &samplings[..b_len],
                        None,
                    )
                    .map(MixedOut::SingleToks)
                };
                if r.is_ok() {
                    self.maybe_sample_neural_pulse(slot_refs, &exec.stream);
                }
                exec.loop_cfg.passes = orig_passes;
                self.publish_exec_telemetry(&exec);
                r
            };
            match mixed_res {
                Ok(MixedOut::SingleToks(out_toks)) => {
                    pr.reply.complete(Ok(()));
                    let mut out_iter = out_toks.into_iter();
                    for req in batch_guard.0.drain(..) {
                        let res = match out_iter.next() {
                            Some(tok) => Ok(Qwen4BatchReply::SingleTok(tok)),
                            None => {
                                Err("qwen4 mixed executor returned fewer results than requests"
                                    .to_string())
                            }
                        };
                        req.reply.complete(res);
                    }
                    self.piggyback_steps
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.piggyback_prefill_tokens
                        .fetch_add(p_len as u64, std::sync::atomic::Ordering::Relaxed);
                    if b_len >= 2 {
                        self.batch_steps
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(b_len as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Ok(MixedOut::Spec(out_res)) => {
                    let tot_toks: u64 = out_res.iter().map(|r| r.tokens.len() as u64).sum();
                    pr.reply.complete(Ok(()));
                    let mut out_iter = out_res.into_iter();
                    for req in batch_guard.0.drain(..) {
                        let res = match out_iter.next() {
                            Some(sr) => Ok(Qwen4BatchReply::Spec(sr)),
                            None => {
                                Err("qwen4 mixed executor returned fewer results than requests"
                                    .to_string())
                            }
                        };
                        req.reply.complete(res);
                    }
                    self.piggyback_steps
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.piggyback_prefill_tokens
                        .fetch_add(p_len as u64, std::sync::atomic::Ordering::Relaxed);
                    if b_len >= 2 {
                        self.batch_steps
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(tot_toks, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    pr.reply.complete(Err(msg.clone()));
                    for req in batch_guard.0.drain(..) {
                        req.reply.complete(Err(msg.clone()));
                    }
                }
            }
            b_len
        } else {
            // Case B: Pure decode batch (CUDA-Graphed continuous batch or DFlash2 speculative).
            let key_passes = batch_guard.0[0].passes;
            let b_len = batch_guard.0.len();
            let mut toks = [0u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
            let mut samplings =
                [Qwen4SamplingParams::greedy(); crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
            let mut min_req_drafts = usize::MAX;
            for (bi, req) in batch_guard.0.iter().enumerate() {
                toks[bi] = req.token;
                samplings[bi] = req.sampling;
                min_req_drafts = min_req_drafts.min(req.max_drafts);
            }
            if b_len == 0 {
                min_req_drafts = 0;
            }
            let rt_cfg = super::runtime_config::global();
            let env_d_override = rt_cfg.batch_drafts_override;
            let use_learned_draft = rt_cfg.learned_draft;
            let policy_cap =
                Self::adaptive_batch_draft_cap(b_len, self.df2_max_batch, env_d_override);
            let min_drafts = min_req_drafts.min(policy_cap);
            #[allow(clippy::large_enum_variant)]
            enum BatchExecOut {
                SingleToks([u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP]),
                Spec(Vec<crate::qwen4::Qwen4SpecStepResult>),
            }
            let step_res: Result<BatchExecOut> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = key_passes.clamp(1, self.max_passes);
                let mut slot_refs_uninit: [std::mem::MaybeUninit<&mut Qwen4SlotStateGpu>;
                    crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP] =
                    [const { std::mem::MaybeUninit::uninit() };
                        crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                for (bi, r) in batch_guard.0.iter().enumerate() {
                    slot_refs_uninit[bi].write(unsafe { &mut *r.slot_ptr });
                }
                let slot_refs: &mut [&mut Qwen4SlotStateGpu] = unsafe {
                    std::slice::from_raw_parts_mut(slot_refs_uninit.as_mut_ptr() as *mut _, b_len)
                };
                let t_ctrl = if use_learned_draft {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let mut ctrl_was_probe = false;
                let mut ctrl_ran_drafts = 0usize;
                let mut ctrl_gpu_mask: Option<[bool; crate::qwen4::QWEN4_BATCH_SPEC_MAX_B_SPEC24]> =
                    None;

                let r = if b_len >= 2
                    && b_len
                        <= exec
                            .df2_max_batch
                            .min(crate::qwen4::qwen4_batch_spec_max_b())
                    && allow_batch_spec
                    && min_drafts >= 1
                    && exec.spec_method == SpecMethod::Dflash2
                    && exec.dflash2.is_some()
                {
                    let chosen_drafts = if use_learned_draft && env_d_override.is_none() {
                        let (k, is_probe) = exec.draft_controller.choose_drafts(b_len, min_drafts);
                        ctrl_was_probe = is_probe;
                        k
                    } else {
                        min_drafts
                    };
                    if chosen_drafts >= 1 {
                        let mut histories: [&[u32]; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP] =
                            [&[]; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                        for (bi, r) in batch_guard.0.iter().enumerate() {
                            histories[bi] =
                                unsafe { std::slice::from_raw_parts(r.history_ptr, r.history_len) };
                        }
                        let out = exec.speculative_batch_step_sampled(
                            slot_refs,
                            &toks[..b_len],
                            &histories[..b_len],
                            &samplings[..b_len],
                            chosen_drafts,
                        );
                        ctrl_ran_drafts = exec.last_batch_eff_drafts;
                        ctrl_gpu_mask = Some(exec.last_batch_gpu_mask);
                        out.map(BatchExecOut::Spec)
                    } else {
                        let mut out_toks = [0u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                        exec.forward_batch_1tok_sampled_into(
                            slot_refs,
                            &toks[..b_len],
                            &samplings[..b_len],
                            None,
                            &mut out_toks[..b_len],
                        )
                        .map(|()| BatchExecOut::SingleToks(out_toks))
                    }
                } else if b_len == 1
                    && batch_guard.0[0].max_drafts >= 1
                    && exec.has_active_drafter()
                    && (!batch_guard.0[0].is_background
                        || (self
                            .decoding_turns
                            .load(std::sync::atomic::Ordering::Relaxed)
                            <= 1
                            && self
                                .prefilling_turns
                                .load(std::sync::atomic::Ordering::Relaxed)
                                == 0))
                {
                    let max_d = batch_guard.0[0]
                        .max_drafts
                        .min(exec.active_max_drafts())
                        .min(crate::QDF2_MAX_DRAFTS);
                    let chosen_d = if use_learned_draft {
                        let (k, is_probe) = exec.draft_controller.choose_drafts(1, max_d);
                        ctrl_was_probe = is_probe;
                        k
                    } else {
                        max_d
                    };
                    if chosen_d >= 1 {
                        let hist0 = unsafe {
                            std::slice::from_raw_parts(
                                batch_guard.0[0].history_ptr,
                                batch_guard.0[0].history_len,
                            )
                        };
                        let out = exec.speculative_step_sampled(
                            slot_refs[0],
                            toks[0],
                            chosen_d,
                            samplings[0],
                            hist0,
                        );
                        if let Ok(ref res) = out {
                            ctrl_ran_drafts = effective_step_drafts(res);
                        }
                        out.map(|res| BatchExecOut::Spec(vec![res]))
                    } else {
                        let mut out_toks = [0u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                        exec.forward_batch_1tok_sampled_into(
                            slot_refs,
                            &toks[..b_len],
                            &samplings[..b_len],
                            None,
                            &mut out_toks[..b_len],
                        )
                        .map(|()| BatchExecOut::SingleToks(out_toks))
                    }
                } else {
                    let mut out_toks = [0u32; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                    exec.forward_batch_1tok_sampled_into(
                        slot_refs,
                        &toks[..b_len],
                        &samplings[..b_len],
                        None,
                        &mut out_toks[..b_len],
                    )
                    .map(|()| BatchExecOut::SingleToks(out_toks))
                };
                if let Some(t_c) = t_ctrl {
                    if b_len <= crate::qwen4::qwen4_batch_spec_max_b() {
                        if let Ok(ref step_out) = r {
                            let elapsed_ms = t_c.elapsed().as_secs_f64() * 1000.0;
                            let mut keep_lens = [1usize; crate::qwen4::QWEN4_MAX_BATCH_DECODE_CAP];
                            if let BatchExecOut::Spec(ref step_vec) = step_out {
                                for (bi, s) in step_vec.iter().enumerate() {
                                    keep_lens[bi] = s.n_committed;
                                }
                            }
                            let mask_slice = ctrl_gpu_mask.as_ref().map(|m| &m[..b_len]);
                            exec.draft_controller.observe_step(
                                b_len,
                                ctrl_ran_drafts,
                                &keep_lens[..b_len],
                                elapsed_ms,
                                ctrl_was_probe,
                                mask_slice,
                            );
                        }
                    }
                }
                if r.is_ok() {
                    self.maybe_sample_neural_pulse(slot_refs, &exec.stream);
                }
                exec.loop_cfg.passes = orig_passes;
                self.publish_exec_telemetry(&exec);
                r
            };
            // Dispatch all per-lane replies FIRST (zero-alloc unpark!) before updating relaxed telemetry
            // so all B workers begin decoding/re-submitting immediately!
            match step_res {
                Ok(BatchExecOut::SingleToks(out_toks)) => {
                    for (bi, req) in batch_guard.0.drain(..).enumerate() {
                        req.reply
                            .complete(Ok(Qwen4BatchReply::SingleTok(out_toks[bi])));
                    }
                    if b_len >= 2 {
                        self.batch_steps
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(b_len as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Ok(BatchExecOut::Spec(out_res)) => {
                    let tot_toks: u64 = out_res.iter().map(|r| r.tokens.len() as u64).sum();
                    let mut out_iter = out_res.into_iter();
                    for req in batch_guard.0.drain(..) {
                        let res = match out_iter.next() {
                            Some(sr) => Ok(Qwen4BatchReply::Spec(sr)),
                            None => {
                                Err("qwen4 batch executor returned fewer results than requests"
                                    .to_string())
                            }
                        };
                        req.reply.complete(res);
                    }
                    if b_len >= 2 {
                        self.batch_steps
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(tot_toks, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    for req in batch_guard.0.drain(..) {
                        req.reply.complete(Err(msg.clone()));
                    }
                }
            }
            b_len
        }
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

    /// Score an idle slot as an eviction candidate (LOWER tuple = cheaper / better victim to evict).
    ///
    /// Bucket 0: tiny (`<= 2048` tokens) or stale (`>= 600s` idle) slots — always evicted before
    /// touching any warm active conversation. Within Bucket 0, oldest idle slots go first.
    /// Bucket 1: active multi-turn conversations — scored by estimated re-prefill waste per second
    /// of recency (`effective_tokens * 1000 / (age_secs + 30)`), so hot 100K-150K sessions are
    /// strongly protected over smaller/older idle lanes.
    pub(crate) fn eviction_victim_score(
        conv_tokens: usize,
        age_secs: u64,
        prefix_hit_pos: usize,
        has_prefix_seed_elsewhere: bool,
    ) -> (u8, u64) {
        const TINY_SLOT_TOKENS: usize = 2048;
        const STALE_SLOT_SECS: u64 = 600;
        if conv_tokens <= TINY_SLOT_TOKENS || age_secs >= STALE_SLOT_SECS {
            // Tiny slots before large-but-stale slots, oldest idle first within each group.
            let stale_large_bias: u64 = if conv_tokens <= TINY_SLOT_TOKENS {
                0
            } else {
                1u64 << 40
            };
            let age_rank = (1u64 << 39).saturating_sub(age_secs.min((1u64 << 39) - 1));
            return (0, stale_large_bias | age_rank);
        }
        // Active warm slot (> 2048 tokens and used within 10 minutes).
        // If this slot holds our prefix AND no other idle slot can D2D-seed it, discount the
        // prefix tokens since reusing this slot saves prefilling them.
        let effective_tokens = if prefix_hit_pos > 0 && !has_prefix_seed_elsewhere {
            conv_tokens.saturating_sub(prefix_hit_pos)
        } else {
            conv_tokens
        };
        let cost = (effective_tokens as u64).saturating_mul(1000) / age_secs.saturating_add(30);
        (1, cost)
    }

    /// Pick and exclusively lock the best Qwen4 KV/GDN slot for an incoming turn.
    /// Interactive-first slot reservation ensures background bursts cannot monopolize all slots
    /// ahead of an incoming interactive chat turn.
    pub(super) fn pick_and_lock_slot<'a>(
        &'a self,
        prompt_ids: &[u32],
        target_passes: usize,
        forced_slot: Option<usize>,
        is_background: bool,
        session_id: Option<&str>,
    ) -> (usize, parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>) {
        if let Some(f) = forced_slot {
            let idx = f.min(self.slots.len() - 1);
            return (idx, self.slots[idx].lock());
        }
        let n = self.slots.len();
        if n <= 1 {
            return (0, self.slots[0].lock());
        }
        let pool = self.num_chat_lanes().max(1);
        // Reserve interactive-first lanes (4 when pool >= 12, 2 when pool >= 6, 1 when pool >= 4)
        // so background bursts (e.g. Hindsight fact extraction, subagents, batch jobs) cannot
        // evict warm interactive Modesty sessions or their shared system-prompt `prefix_snap`.
        let bg_slot_start = if !is_background {
            0
        } else if pool >= 12 {
            4
        } else if pool >= 6 {
            2
        } else if pool >= 4 {
            1
        } else {
            0
        };
        let search_len = (pool - bg_slot_start).max(1);
        self.maybe_reclaim_idle_vmm_slots(pool);
        let now_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // True multi-turn conversation affinity with cost-aware eviction and lock-free pooled seeding:
        // 0) Query `PrefixCheckpointPool` lock-free for the longest exact-token matching checkpoint
        //    (msg-0 `prefix_snap` OR 40K multi-turn `conv_snap`) — completely independent of whether
        //    the original slot is currently locked/generating!
        // 1) Exact `conv_snap` / `pooled_seed_snap` continuation (longest match) -> ~99% cache hit.
        // 2) Same-conversation fallback when a chat's history was edited/compacted (matches
        //    `prefix_snap` AND shares >=64 tokens beyond `prefix_snap` with `conv_snap`) ->
        //    reuses the chat's own slot so it hits `prefix_snap` without leaking slots.
        // 2.5) Same `session_id` idle slot -> reuses its own slot, upgraded from pool/sibling if longer.
        // 3) Empty slot (never evicting unrelated active chats), seeded from `PrefixCheckpointPool`
        //    or an idle sibling's `conv_snap`/`prefix_snap` via zero-copy 2 MiB VMM CoW sharing!
        // 4) Background victim (lowest eviction score), seeded from pool/sibling if strictly longer.
        // 5) Lowest-cost idle victim, seeded from pool/sibling if strictly longer.
        // 6) Only if ALL slots are currently locked/busy: round-robin blocking fallback, STILL
        //    seeded from `PrefixCheckpointPool` once unlocked if `pool_seed` beats the slot's local hit.
        const SAME_CONV_MIN_EXTRA_TOKENS: usize = 64;
        let target_loop_fp = self.active_loop_fp_for_passes(target_passes);
        let pool_seed = if !prompt_ids.is_empty() {
            self.prefix_pool
                .lookup_longest(prompt_ids, target_loop_fp, self.kv_quant)
        } else {
            None
        };
        let pool_seed_pos = pool_seed.as_ref().map(|c| c.pos).unwrap_or(0);

        enum PendingSeed<'a> {
            Pool {
                idx: usize,
                dst: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
                cp: Arc<PrefixCheckpoint>,
            },
            Sibling {
                idx: usize,
                dst: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
                src: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
                use_conv: bool,
            },
        }

        let mut pending_seed: Option<PendingSeed<'a>> = None;
        let fallback_idx = {
            let _pick_guard = self.slot_pick_mu.lock();
            let mut best_conv_match: Option<(usize, usize)> = None;
            let mut best_same_conv_fallback: Option<(usize, usize, usize)> = None;
            let mut best_session_match: Option<(usize, usize, usize)> = None;
            // Best idle sibling seed across BOTH `conv_snap` and `prefix_snap`: (slot_idx, hit_pos, use_conv)
            let mut best_sibling_seed: Option<(usize, usize, bool)> = None;
            let mut prefix_seed_count: usize = 0;
            let mut first_empty: Option<usize> = None;
            // Candidate list for cost-aware victim selection: (idx, is_bg, conv_tokens, age_secs, local_hit_pos)
            let mut idle_candidates: Vec<(usize, bool, usize, u64, usize)> =
                Vec::with_capacity(pool);

            for (i, slot_mutex) in self.slots.iter().enumerate().take(pool) {
                let eligible = i >= bg_slot_start;
                if let Some(g) = slot_mutex.try_lock() {
                    if g.prefix_tokens.is_empty() && g.pooled_seed_snap.is_none() {
                        if eligible && first_empty.is_none() {
                            first_empty = Some(i);
                        }
                        continue;
                    }
                    let pass_compatible = g.prefix_passes == 0 || g.prefix_passes == target_passes;
                    let prefix_hit_pos = if pass_compatible {
                        g.prefix_snap
                            .as_ref()
                            .filter(|ps| {
                                ps.pos > 0
                                    && ps.passes == target_passes
                                    && ps.loop_fp == target_loop_fp
                                    && prompt_ids.len() > ps.pos
                                    && ps.tokens.len() == ps.pos
                                    && prompt_ids[..ps.pos] == ps.tokens[..]
                            })
                            .map(|ps| ps.pos)
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let conv_hit_pos = if pass_compatible {
                        g.conv_snap
                            .as_ref()
                            .filter(|cs| {
                                cs.pos > 0
                                    && cs.passes == target_passes
                                    && cs.loop_fp == target_loop_fp
                                    && prompt_ids.len() > cs.pos
                                    && cs.tokens.len() == cs.pos
                                    && prompt_ids[..cs.pos] == cs.tokens[..]
                            })
                            .map(|cs| cs.pos)
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    let (pooled_sys_hit_pos, pooled_conv_hit_pos) = if pass_compatible {
                        g.pooled_seed_snap
                            .as_ref()
                            .filter(|cp| {
                                cp.matches_strict_prefix(prompt_ids, target_loop_fp, g.kv_quant)
                            })
                            .map(|cp| if cp.is_conv { (0, cp.pos) } else { (cp.pos, 0) })
                            .unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };
                    let eff_prefix_hit_pos = prefix_hit_pos.max(pooled_sys_hit_pos);
                    let eff_conv_hit_pos = conv_hit_pos.max(pooled_conv_hit_pos);
                    let slot_local_hit = eff_prefix_hit_pos.max(eff_conv_hit_pos);

                    if eff_prefix_hit_pos > 0 {
                        prefix_seed_count += 1;
                    }
                    // MOD-288: sibling seed must use effective hits (raw + pooled),
                    // not raw snaps only — a pooled-only sibling was invisible.
                    let (sib_hit, sib_use_conv) = sibling_seed_hit(
                        prefix_hit_pos,
                        conv_hit_pos,
                        pooled_sys_hit_pos,
                        pooled_conv_hit_pos,
                    );
                    if sib_hit > 0
                        && best_sibling_seed
                            .map(|(_, p, _)| sib_hit > p)
                            .unwrap_or(true)
                    {
                        best_sibling_seed = Some((i, sib_hit, sib_use_conv));
                    }
                    if !eligible {
                        continue;
                    }
                    let conv_tokens = g
                        .conv_snap
                        .as_ref()
                        .map(|cs| cs.pos)
                        .unwrap_or(0)
                        .max(g.pooled_seed_snap.as_ref().map(|cp| cp.pos).unwrap_or(0))
                        .max(g.pos);
                    let age_secs = if g.last_used_unix > 0 {
                        now_unix.saturating_sub(g.last_used_unix)
                    } else {
                        3600
                    };
                    idle_candidates.push((
                        i,
                        g.is_background,
                        conv_tokens,
                        age_secs,
                        slot_local_hit,
                    ));

                    if let Some(sid) = session_id {
                        if g.session_id.as_deref() == Some(sid) {
                            let cand = (i, slot_local_hit, conv_tokens);
                            if best_session_match
                                .map(|(_, hp, ct)| (slot_local_hit, conv_tokens) > (hp, ct))
                                .unwrap_or(true)
                            {
                                best_session_match = Some(cand);
                            }
                        }
                    }
                    if !pass_compatible {
                        continue;
                    }
                    if eff_conv_hit_pos > 0 {
                        if best_conv_match
                            .map(|(_, c)| eff_conv_hit_pos > c)
                            .unwrap_or(true)
                        {
                            best_conv_match = Some((i, eff_conv_hit_pos));
                        }
                    } else if let Some(ref cs) = g.conv_snap {
                        if cs.pos > 0
                            && cs.passes == target_passes
                            && cs.loop_fp == target_loop_fp
                            && eff_prefix_hit_pos > 0
                            && cs.pos >= eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS
                            && prompt_ids.len() >= eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS
                            && prompt_ids[eff_prefix_hit_pos
                                ..eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS]
                                == cs.tokens[eff_prefix_hit_pos
                                    ..eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS]
                        {
                            let common = eff_prefix_hit_pos
                                + SAME_CONV_MIN_EXTRA_TOKENS
                                + prompt_ids[eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS..]
                                    .iter()
                                    .zip(
                                        &cs.tokens
                                            [eff_prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS..],
                                    )
                                    .take_while(|(a, b)| a == b)
                                    .count();
                            if best_same_conv_fallback
                                .map(|(_, c, _)| common > c)
                                .unwrap_or(true)
                            {
                                best_same_conv_fallback = Some((i, common, slot_local_hit));
                            }
                        }
                    }
                }
            }

            let resolve_with_seed = |idx: usize,
                                     dst: parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
                                     dst_local_hit: usize,
                                     pending: &mut Option<PendingSeed<'a>>|
             -> Option<(
                usize,
                parking_lot::MutexGuard<'a, Qwen4SlotStateGpu>,
            )> {
                match choose_external_seed(idx, dst_local_hit, pool_seed_pos, best_sibling_seed) {
                    ExternalSeedChoice::Pool => {
                        *pending = Some(PendingSeed::Pool {
                            idx,
                            dst,
                            cp: Arc::clone(pool_seed.as_ref().unwrap()),
                        });
                        None
                    }
                    ExternalSeedChoice::Sibling { slot_idx, use_conv } => {
                        if let Some(src) = self.slots[slot_idx].try_lock() {
                            *pending = Some(PendingSeed::Sibling {
                                idx,
                                dst,
                                src,
                                use_conv,
                            });
                            None
                        } else if pool_seed_pos > dst_local_hit {
                            *pending = Some(PendingSeed::Pool {
                                idx,
                                dst,
                                cp: Arc::clone(pool_seed.as_ref().unwrap()),
                            });
                            None
                        } else {
                            Some((idx, dst))
                        }
                    }
                    ExternalSeedChoice::None => Some((idx, dst)),
                }
            };

            if let Some((idx, hit_pos)) = best_conv_match {
                if let Some(dst) = self.slots[idx].try_lock() {
                    if let Some(ready) = resolve_with_seed(idx, dst, hit_pos, &mut pending_seed) {
                        return ready;
                    }
                }
            }
            if pending_seed.is_none() {
                if let Some((idx, _, hit_pos)) = best_same_conv_fallback {
                    if let Some(dst) = self.slots[idx].try_lock() {
                        if let Some(ready) = resolve_with_seed(idx, dst, hit_pos, &mut pending_seed)
                        {
                            return ready;
                        }
                    }
                }
            }
            if pending_seed.is_none() {
                if let Some((idx, hit_pos, _)) = best_session_match {
                    if let Some(dst) = self.slots[idx].try_lock() {
                        if let Some(ready) = resolve_with_seed(idx, dst, hit_pos, &mut pending_seed)
                        {
                            return ready;
                        }
                    }
                }
            }
            if pending_seed.is_none() {
                if let Some(idx) = first_empty {
                    if let Some(dst) = self.slots[idx].try_lock() {
                        if let Some(ready) = resolve_with_seed(idx, dst, 0, &mut pending_seed) {
                            return ready;
                        }
                    }
                }
            }
            if pending_seed.is_none() {
                // Pick best background victim first (if any), else best interactive idle victim,
                // using cost-aware LRU/size scoring instead of blind round-robin.
                let pick_best = |bg_only: bool| -> Option<(usize, usize)> {
                    idle_candidates
                        .iter()
                        .filter(|c| !bg_only || c.1)
                        .min_by_key(|&&(idx, _, conv_tokens, age_secs, local_hit_pos)| {
                            let has_seed_elsewhere = (pool_seed_pos >= local_hit_pos
                                && pool_seed_pos > 0)
                                || best_sibling_seed
                                    .map(|(si, sp, _)| {
                                        sp > local_hit_pos
                                            || (si != idx && sp > 0)
                                            || (prefix_seed_count > 1 && local_hit_pos > 0)
                                    })
                                    .unwrap_or(false);
                            Self::eviction_victim_score(
                                conv_tokens,
                                age_secs,
                                local_hit_pos,
                                has_seed_elsewhere,
                            )
                        })
                        .map(|&(idx, _, _, _, local_hit_pos)| (idx, local_hit_pos))
                };
                if let Some((idx, hit_pos)) = pick_best(true).or_else(|| pick_best(false)) {
                    if let Some(dst) = self.slots[idx].try_lock() {
                        if let Some(ready) = resolve_with_seed(idx, dst, hit_pos, &mut pending_seed)
                        {
                            return ready;
                        }
                    }
                }
            }
            if pending_seed.is_some() {
                0
            } else {
                let start = bg_slot_start
                    + (self
                        .next_slot_rr
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        % search_len);
                for step in 0..search_len {
                    let idx = bg_slot_start + ((start - bg_slot_start + step) % search_len);
                    if let Some(dst) = self.slots[idx].try_lock() {
                        let local_hit = slot_exact_local_hit(&dst, prompt_ids, target_loop_fp);
                        if let Some(ready) =
                            resolve_with_seed(idx, dst, local_hit, &mut pending_seed)
                        {
                            return ready;
                        }
                        break;
                    }
                }
                start
            }
        };
        match pending_seed {
            Some(PendingSeed::Pool { idx, mut dst, cp }) => {
                let exec = self.exec.lock();
                match dst.seed_from_prefix_checkpoint(&cp, &exec.stream) {
                    Ok(true) => {
                        self.prefix_pool.record_hit(cp.pos);
                    }
                    Ok(false) => {
                        tracing::debug!(
                            slot = idx,
                            pos = cp.pos,
                            "skipped incompatible PrefixCheckpointPool seed"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            slot = idx,
                            pos = cp.pos,
                            "failed to seed slot from PrefixCheckpointPool: {e:#}"
                        );
                    }
                }
                drop(exec);
                return (idx, dst);
            }
            Some(PendingSeed::Sibling {
                idx,
                mut dst,
                mut src,
                use_conv,
            }) => {
                let exec = self.exec.lock();
                if let Err(e) = dst.clone_snap_from(&mut src, use_conv, &exec.stream) {
                    tracing::warn!(
                        slot = idx,
                        use_conv,
                        "failed to seed snap from sibling slot: {e:#}"
                    );
                }
                drop(exec);
                drop(src);
                return (idx, dst);
            }
            None => {}
        }
        let mut dst = self.slots[fallback_idx].lock();
        if let Some(cp) = pool_seed {
            let local_hit = slot_exact_local_hit(&dst, prompt_ids, target_loop_fp);
            if cp.pos > local_hit {
                let exec = self.exec.lock();
                match dst.seed_from_prefix_checkpoint(&cp, &exec.stream) {
                    Ok(true) => {
                        self.prefix_pool.record_hit(cp.pos);
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::warn!(
                            slot = fallback_idx,
                            pos = cp.pos,
                            "failed to seed fallback slot from PrefixCheckpointPool: {e:#}"
                        );
                    }
                }
                drop(exec);
            }
        }
        (fallback_idx, dst)
    }

    /// Wave D low-VRAM safeguard + proactive stateless idle KV hygiene:
    /// 1. When `BARBATOS_QWEN4_STATELESS_IDLE_SECS` (default 300s, 0 disables) is active,
    ///    non-blockingly unmap VMM KV pages from unlocked idle `session_id = None` slots
    ///    untouched for at least that TTL (cleans up one-shot vision, ping, and test turns).
    /// 2. When GPU free VRAM drops below `BARBATOS_QWEN4_VMM_MIN_FREE_MIB` (default 2,560 MiB
    ///    for <=32-slot pools, 1,536 MiB for >32-slot pools; 0 disables reclaim), proactively
    ///    unmap unlocked idle VMM slots ordered by `(!is_background, has_session_id, last_used)`
    ///    so background slots go first, stateless slots second, and named interactive sessions
    ///    are protected last, until free VRAM rises above `target + 1,024 MiB`.
    pub(super) fn maybe_reclaim_idle_vmm_slots(&self, pool: usize) {
        let rt_cfg = super::runtime_config::global();
        if !rt_cfg.paged_kv {
            return;
        }
        let stateless_ttl = rt_cfg.stateless_idle_secs;
        if stateless_ttl > 0 {
            let now_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let plenty_vram = super::graphs::has_free_vram_bytes(
                super::prefix_pool::prefix_pool_min_free_bytes(),
            );
            let mut stale_idxs: Vec<usize> = Vec::new();
            for i in 0..pool.min(self.slots.len()) {
                if let Some(g) = self.slots[i].try_lock() {
                    if g.vmm_paged
                        && g.kv_physical_bytes() > 0
                        && (g.stateless_vision
                            || is_stale_stateless_slot(
                                g.session_id.is_some(),
                                g.last_used_unix,
                                now_unix,
                                stateless_ttl,
                            ))
                    {
                        // When plenty of VRAM is free, don't wipe the sole surviving copy of a
                        // warm system-prompt `prefix_snap` if it isn't safely held in `prefix_pool`.
                        // Stateless vision turns are always reclaimed because their unique image KV
                        // never produces prefix hits.
                        let unpooled_sys_snap = !g.stateless_vision
                            && plenty_vram
                            && g.prefix_snap.as_ref().is_some_and(|ps| {
                                ps.pos > 0
                                    && ps.tokens.len() == ps.pos
                                    && !self.prefix_pool.contains_exact_and_touch(
                                        &ps.tokens, ps.loop_fp, g.kv_quant,
                                    )
                            });
                        if !unpooled_sys_snap {
                            stale_idxs.push(i);
                        }
                    }
                }
            }
            if !stale_idxs.is_empty() {
                let mut reclaimed_slots = 0usize;
                let mut reclaimed_bytes = 0usize;
                for idx in stale_idxs {
                    if let Some(mut slot) = self.slots[idx].try_lock() {
                        let phys = slot.kv_physical_bytes();
                        if phys == 0 || slot.session_id.is_some() {
                            continue;
                        }
                        if let Some(exec) = self.exec.try_lock() {
                            if slot.reset_for_reclaim(&exec.stream).is_ok() {
                                reclaimed_slots += 1;
                                reclaimed_bytes += phys;
                                if let Some(hint) = self.slot_pos_hints.get(idx) {
                                    hint.store(0, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        } else {
                            break;
                        }
                    }
                }
                if reclaimed_slots > 0 {
                    tracing::info!(
                        reclaimed_slots,
                        reclaimed_mib = reclaimed_bytes / (1024 * 1024),
                        ttl_secs = stateless_ttl,
                        "Wave D VMM reclaimed stale stateless idle KV pages"
                    );
                }
            }
        }
        let explicit_min_free = rt_cfg.vmm_min_free_bytes;
        let min_free = match explicit_min_free {
            Some(0) => return,
            Some(bytes) => bytes,
            None if pool > 32 => 1536u64 * 1024 * 1024,
            None => 2560u64 * 1024 * 1024,
        };
        let Some(free_before) = super::graphs::cuda_free_vram_bytes() else {
            return;
        };
        if free_before >= min_free {
            return;
        }
        let target_free = min_free.saturating_add(1024 * 1024 * 1024);
        let mut victims: Vec<(usize, bool, bool, u64, usize)> = Vec::new();
        for (i, slot_mutex) in self.slots.iter().enumerate().take(pool) {
            if let Some(g) = slot_mutex.try_lock() {
                let phys = g.kv_physical_bytes();
                if g.vmm_paged && phys > 0 {
                    victims.push((
                        i,
                        g.is_background,
                        g.session_id.is_some(),
                        g.last_used_unix,
                        phys,
                    ));
                }
            }
        }
        if victims.len() <= 1 {
            return;
        }
        // Reclaim oldest background slots first, then oldest stateless slots, protecting
        // named interactive sessions (`session_id = Some(...)`) last.
        victims.sort_by_key(|&(_, is_bg, has_session, last_used, _)| {
            vmm_eviction_order_key(is_bg, has_session, last_used)
        });
        let max_reclaim = victims.len().saturating_sub(1);
        let mut reclaimed_slots = 0usize;
        let mut reclaimed_bytes = 0usize;
        for &(idx, _, _, _, _) in victims.iter().take(max_reclaim) {
            if let Some(mut slot) = self.slots[idx].try_lock() {
                let phys = slot.kv_physical_bytes();
                if phys == 0 {
                    continue;
                }
                let exec = self.exec.lock();
                if slot.reset_for_reclaim(&exec.stream).is_ok() {
                    reclaimed_slots += 1;
                    reclaimed_bytes += phys;
                    if let Some(hint) = self.slot_pos_hints.get(idx) {
                        hint.store(0, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                drop(exec);
            }
            if super::graphs::cuda_free_vram_bytes().is_some_and(|f| f >= target_free) {
                break;
            }
        }
        if reclaimed_slots > 0 {
            let free_after = super::graphs::cuda_free_vram_bytes().unwrap_or(free_before);
            tracing::info!(
                reclaimed_slots,
                reclaimed_mib = reclaimed_bytes / (1024 * 1024),
                free_before_mib = free_before / (1024 * 1024),
                free_after_mib = free_after / (1024 * 1024),
                "Wave D VMM reclaimed idle slot KV pages under GPU VRAM pressure"
            );
        }
        // If VRAM is still below `target_free` after reclaiming idle slots, shed LRU checkpoints
        // from `PrefixCheckpointPool` so pooled snapshots never cause an OOM under extreme load.
        if self.prefix_pool.is_enabled()
            && super::graphs::cuda_free_vram_bytes().is_some_and(|f| f < target_free)
        {
            let mut pool_evicted = 0usize;
            while let Some(evicted) = self.prefix_pool.evict_lru() {
                drop(evicted);
                pool_evicted += 1;
                if super::graphs::cuda_free_vram_bytes().is_some_and(|f| f >= target_free) {
                    break;
                }
            }
            if pool_evicted > 0 {
                tracing::info!(
                    pool_evicted,
                    pool_remaining = self.prefix_pool.len(),
                    free_after_mib =
                        super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    "evicted PrefixCheckpointPool LRU entries under GPU VRAM pressure"
                );
            }
        }
    }
}

/// External seed choice returned by `choose_external_seed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExternalSeedChoice {
    None,
    Pool,
    Sibling { slot_idx: usize, use_conv: bool },
}

/// Decide whether destination slot `dst_idx` (already holding `dst_local_hit` exact prefix tokens)
/// should be seeded from `PrefixCheckpointPool` (`pool_seed_pos`) or an idle sibling slot
/// (`best_sibling_seed = Some((slot_idx, hit_pos, use_conv))`).
///
/// Prefers `Pool` whenever `pool_seed_pos >= sibling_pos` (lock-free, zero contention against
/// busy or idle slots, and zero extra per-slot recurrent VRAM).
#[inline]
pub(super) fn choose_external_seed(
    dst_idx: usize,
    dst_local_hit: usize,
    pool_seed_pos: usize,
    best_sibling_seed: Option<(usize, usize, bool)>,
) -> ExternalSeedChoice {
    let sib = best_sibling_seed.filter(|&(si, sp, _)| si != dst_idx && sp > dst_local_hit);
    let sib_pos = sib.map(|(_, sp, _)| sp).unwrap_or(0);
    let pool_ok = pool_seed_pos > dst_local_hit;
    if pool_ok && pool_seed_pos >= sib_pos {
        ExternalSeedChoice::Pool
    } else if let Some((slot_idx, _, use_conv)) = sib {
        ExternalSeedChoice::Sibling { slot_idx, use_conv }
    } else {
        ExternalSeedChoice::None
    }
}

/// Best idle-sibling seed for a slot: the longer of the effective prefix/conv hits,
/// where a slot's `pooled_seed_snap` counts toward its own kind (MOD-288). The
/// caller previously compared only raw `prefix_snap`/`conv_snap`, so a sibling
/// whose longest hit lived only in `pooled_seed_snap` was invisible as a seed.
#[inline]
pub(super) fn sibling_seed_hit(
    prefix_hit_pos: usize,
    conv_hit_pos: usize,
    pooled_sys_hit_pos: usize,
    pooled_conv_hit_pos: usize,
) -> (usize, bool) {
    let eff_prefix = prefix_hit_pos.max(pooled_sys_hit_pos);
    let eff_conv = conv_hit_pos.max(pooled_conv_hit_pos);
    if eff_conv > eff_prefix {
        (eff_conv, true)
    } else {
        (eff_prefix, false)
    }
}

/// Longest exact-token local snapshot match currently resident on `slot`.
fn slot_exact_local_hit(
    slot: &Qwen4SlotStateGpu,
    prompt_ids: &[u32],
    target_loop_fp: Qwen4LoopFingerprint,
) -> usize {
    if prompt_ids.is_empty() {
        return 0;
    }
    let prefix_hit = slot
        .prefix_snap
        .as_ref()
        .filter(|ps| {
            ps.pos > 0
                && ps.passes == target_loop_fp.passes
                && ps.loop_fp == target_loop_fp
                && prompt_ids.len() > ps.pos
                && ps.tokens.len() == ps.pos
                && prompt_ids[..ps.pos] == ps.tokens[..]
        })
        .map(|ps| ps.pos)
        .unwrap_or(0);
    let conv_hit = slot
        .conv_snap
        .as_ref()
        .filter(|cs| {
            cs.pos > 0
                && cs.passes == target_loop_fp.passes
                && cs.loop_fp == target_loop_fp
                && prompt_ids.len() > cs.pos
                && cs.tokens.len() == cs.pos
                && prompt_ids[..cs.pos] == cs.tokens[..]
        })
        .map(|cs| cs.pos)
        .unwrap_or(0);
    let pooled_hit = slot
        .pooled_seed_snap
        .as_ref()
        .filter(|cp| cp.matches_strict_prefix(prompt_ids, target_loop_fp, slot.kv_quant))
        .map(|cp| cp.pos)
        .unwrap_or(0);
    prefix_hit.max(conv_hit).max(pooled_hit)
}

/// Eviction sort key for Wave D VMM low-VRAM reclaim:
/// background slots first, then stateless (`session_id = None`) slots, then named interactive
/// sessions (`session_id = Some(...)`), oldest `last_used_unix` first within each tier.
#[inline]
pub(super) fn vmm_eviction_order_key(
    is_background: bool,
    has_session_id: bool,
    last_used_unix: u64,
) -> (bool, bool, u64) {
    (!is_background, has_session_id, last_used_unix)
}

/// Returns true when an idle stateless slot (`session_id = None`) has exceeded the idle TTL.
#[inline]
pub(super) fn is_stale_stateless_slot(
    has_session_id: bool,
    last_used_unix: u64,
    now_unix: u64,
    ttl_secs: u64,
) -> bool {
    ttl_secs > 0 && !has_session_id && now_unix.saturating_sub(last_used_unix) >= ttl_secs
}

/// Actual post-truncation draft count verified in a `B = 1` `Qwen4SpecStepResult`
/// (`verified_block` is `[anchor, draft_0, ..., draft_{k-1}]`, or `[anchor]` on fallback).
#[inline]
pub(super) fn effective_step_drafts(res: &crate::qwen4::Qwen4SpecStepResult) -> usize {
    res.verified_block.len().saturating_sub(1)
}

/// Non-mutating lookahead mirroring `pop_paced_piggyback_prefill`: returns `true` iff a
/// piggyback prefill chunk for `key_passes` will actually be popped on THIS step given the
/// current pacing cooldowns (`bg_cd`, `int_cd`) and whether the selected batch includes any
/// interactive decoder (`has_interactive_decode`).
pub(super) fn prefill_due_for_passes(
    prefill_queue: &std::collections::VecDeque<Qwen4PrefillChunkReq>,
    key_passes: usize,
    has_interactive_decode: bool,
    bg_cd: u32,
    int_cd: u32,
) -> bool {
    if !has_interactive_decode {
        return prefill_queue.iter().any(|p| p.passes == key_passes);
    }
    if prefill_queue
        .iter()
        .any(|p| p.passes == key_passes && !p.is_background)
    {
        return int_cd == 0;
    }
    if prefill_queue
        .iter()
        .any(|p| p.passes == key_passes && p.is_background)
    {
        return bg_cd == 0;
    }
    false
}

/// Advance pacing cooldowns on a paced pure-decode step (`b.len() > QWEN4_MAX_BATCH_DECODE`)
/// without popping a prefill chunk so the next due step clamps to 24 and pops without starvation.
fn tick_paced_piggyback_cooldowns(
    prefill_queue: &std::collections::VecDeque<Qwen4PrefillChunkReq>,
    key_passes: usize,
    has_interactive_decode: bool,
    bg_cd: &mut u32,
    int_cd: &mut u32,
) {
    if !has_interactive_decode {
        return;
    }
    if prefill_queue
        .iter()
        .any(|p| p.passes == key_passes && !p.is_background)
    {
        *int_cd = int_cd.saturating_sub(1);
        return;
    }
    *int_cd = 0;
    if prefill_queue
        .iter()
        .any(|p| p.passes == key_passes && p.is_background)
    {
        *bg_cd = bg_cd.saturating_sub(1);
        return;
    }
    *bg_cd = 0;
}

/// Pop at most one compatible prefill chunk to piggyback onto a decode batch, paced so
/// interactive decoders stay in CUDA-Graphed DFlash2 for `bg_stride` consecutive steps
/// between background prefill chunks (and `int_stride` steps between interactive prefill chunks).
pub(super) fn pop_paced_piggyback_prefill(
    prefill_queue: &mut std::collections::VecDeque<Qwen4PrefillChunkReq>,
    key_passes: usize,
    has_interactive_decode: bool,
    bg_cd: &mut u32,
    int_cd: &mut u32,
    bg_stride: u32,
    int_stride: u32,
) -> Option<Qwen4PrefillChunkReq> {
    if !has_interactive_decode {
        return prefill_queue
            .iter()
            .position(|p| p.passes == key_passes)
            .and_then(|idx| prefill_queue.remove(idx));
    }
    // 1. Interactive prefill takes priority over background prefill.
    if let Some(idx) = prefill_queue
        .iter()
        .position(|p| p.passes == key_passes && !p.is_background)
    {
        if *int_cd == 0 {
            *int_cd = int_stride;
            return prefill_queue.remove(idx);
        }
        *int_cd = int_cd.saturating_sub(1);
        return None;
    }
    *int_cd = 0;
    // 2. Background prefill is paced by `bg_stride` pure interactive DFlash2 decode steps.
    if let Some(idx) = prefill_queue
        .iter()
        .position(|p| p.passes == key_passes && p.is_background)
    {
        if *bg_cd == 0 {
            *bg_cd = bg_stride;
            return prefill_queue.remove(idx);
        }
        *bg_cd = bg_cd.saturating_sub(1);
        return None;
    }
    *bg_cd = 0;
    None
}

#[cfg(test)]
mod tests;

#[cfg(test)]
use super::runtime_config::{parse_bg_bypass_limit, DEFAULT_BG_DEFER_MAX_B};

fn due_background_index(mut rows: impl Iterator<Item = (bool, u32)>, limit: u32) -> Option<usize> {
    if limit == 0 {
        return None;
    }
    rows.position(|(background, bypasses)| background && bypasses >= limit)
}

/// Like `due_background_index`, but optionally restricted to one `passes` value.
fn due_background_index_for_passes(
    mut rows: impl Iterator<Item = (bool, u32, usize)>,
    limit: u32,
    passes: Option<usize>,
) -> Option<usize> {
    if limit == 0 {
        return None;
    }
    rows.position(|(background, bypasses, p)| {
        background && bypasses >= limit && passes.map_or(true, |want| p == want)
    })
}

/// Promote the oldest due background request to the head, preserving the
/// relative order of every other request. Prefer a due request whose
/// `passes` match the current head so it can join the head's batch; fall
/// back to the oldest due request of any `passes` so an incompatible-passes
/// background request still cannot starve behind recurring interactive work.
/// Returns whether a request was promoted.
fn promote_due_background(
    queue: &mut std::collections::VecDeque<Qwen4BatchReq>,
    limit: u32,
) -> bool {
    if limit == 0 {
        return false;
    }
    let head_passes = queue.front().map(|r| r.passes);
    let index = due_background_index_for_passes(
        queue.iter().map(|r| (r.is_background, r.bypasses, r.passes)),
        limit,
        head_passes,
    )
    .or_else(|| {
        due_background_index_for_passes(
            queue.iter().map(|r| (r.is_background, r.bypasses, r.passes)),
            limit,
            None,
        )
    });
    if let Some(index) = index {
        queue.make_contiguous()[..=index].rotate_right(1);
        true
    } else {
        false
    }
}

#[cfg(test)]
fn select_decode_batch(
    queue: &mut std::collections::VecDeque<Qwen4BatchReq>,
    has_matching_prefill_fn: impl Fn(usize) -> bool,
    max_b: usize,
    df2_max_batch: usize,
    bypass_limit: u32,
) -> Vec<Qwen4BatchReq> {
    select_decode_batch_with_isolation(
        queue,
        |passes, _| has_matching_prefill_fn(passes),
        max_b,
        df2_max_batch,
        bypass_limit,
        false,
    )
}

/// Select the next decode batch from `queue` under the queue lock.
///
/// Extends `select_decode_batch` with Wave A3 (`isolate_zero_draft`): when enabled
/// and no prefill piggyback is pending (prefill forces K=1 anyway), `max_drafts == 0`
/// lanes (e.g., an agent inside a tool-call boundary) are isolated from `max_drafts > 0`
/// speculative batches so a single non-speculative request never poisons DFlash2 for
/// the rest of the batch. A bounded aging limit (`ZERO_DRAFT_BYPASS_LIMIT = 2`) ensures
/// zero-draft lanes are never starved.
#[cfg(test)]
fn select_decode_batch_with_isolation(
    queue: &mut std::collections::VecDeque<Qwen4BatchReq>,
    has_matching_prefill_fn: impl Fn(usize, bool) -> bool,
    max_b: usize,
    df2_max_batch: usize,
    bypass_limit: u32,
    isolate_zero_draft: bool,
) -> Vec<Qwen4BatchReq> {
    select_decode_batch_with_policy(
        queue,
        has_matching_prefill_fn,
        max_b,
        df2_max_batch,
        DEFAULT_BG_DEFER_MAX_B,
        bypass_limit,
        isolate_zero_draft,
    )
}

fn select_decode_batch_with_policy(
    queue: &mut std::collections::VecDeque<Qwen4BatchReq>,
    has_matching_prefill_fn: impl Fn(usize, bool) -> bool,
    max_b: usize,
    df2_max_batch: usize,
    bg_defer_max_b: usize,
    bypass_limit: u32,
    isolate_zero_draft: bool,
) -> Vec<Qwen4BatchReq> {
    const ZERO_DRAFT_BYPASS_LIMIT: u32 = 2;

    let mut promoted_due_bg = false;
    if isolate_zero_draft {
        // Prevent starvation of isolated zero-draft requests first (max 2 speculative bypasses).
        if let Some(zd_idx) = queue
            .iter()
            .position(|r| r.max_drafts == 0 && r.zero_draft_bypasses >= ZERO_DRAFT_BYPASS_LIMIT)
        {
            queue.make_contiguous()[..=zd_idx].rotate_right(1);
        } else if promote_due_background(queue, bypass_limit) {
            promoted_due_bg = true;
        }
    } else if promote_due_background(queue, bypass_limit) {
        promoted_due_bg = true;
    }

    let Some(first) = queue.pop_front() else {
        return Vec::new();
    };
    let key_passes = first.passes;
    let interactive_head = !first.is_background;
    let head_wants_spec = first.max_drafts > 0;
    let interactive_compatible = queue
        .iter()
        .filter(|r| !r.is_background && r.passes == key_passes)
        .count();
    let interactive_joinable = if isolate_zero_draft {
        queue.iter().any(|r| {
            !r.is_background && r.passes == key_passes && (r.max_drafts > 0) == head_wants_spec
        })
    } else {
        interactive_compatible > 0
    };
    let batch_has_interactive = interactive_head || (max_b > 1 && interactive_joinable);
    let has_matching_prefill = has_matching_prefill_fn(key_passes, batch_has_interactive);
    let effective_max_b = if has_matching_prefill {
        max_b.min(crate::qwen4::QWEN4_MAX_BATCH_DECODE)
    } else {
        max_b
    };
    let bg_defer_cap = bg_defer_max_b.min(df2_max_batch);
    let defer_bg = if has_matching_prefill {
        false
    } else if interactive_head || (promoted_due_bg && interactive_compatible > 0) {
        (1 + interactive_compatible) <= bg_defer_cap
    } else {
        false
    };
    let total_compatible = 1 + queue
        .iter()
        .filter(|r| r.passes == key_passes && (!defer_bg || !r.is_background))
        .count();
    // Only isolate zero-draft lanes when this batch can actually run batched speculation
    // (no prefill AND total compatible batch fits within `df2_max_batch`). Above `df2_max_batch`,
    // the batch runs 1-token decode regardless, so splitting a zero-draft lane wastes a full step!
    let isolate_active =
        isolate_zero_draft && !has_matching_prefill && total_compatible <= df2_max_batch;
    let mut b = Vec::with_capacity(effective_max_b);
    b.push(first);
    let mut i = 0usize;
    while b.len() < effective_max_b && i < queue.len() {
        if queue[i].passes == key_passes {
            if defer_bg && queue[i].is_background {
                i += 1;
                continue;
            }
            if isolate_active {
                let item_wants_spec = queue[i].max_drafts > 0;
                // Keep speculative lanes separate from zero-draft lanes so neither poisons the other.
                if head_wants_spec != item_wants_spec {
                    i += 1;
                    continue;
                }
            }
            b.push(queue.remove(i).unwrap());
        } else {
            i += 1;
        }
    }
    // Canonical slot ordering collapses all B! arrival permutations into 1 cached CUDA Graph!
    b.sort_by_key(|r| r.slot_ptr as usize);
    if bypass_limit > 0
        && (interactive_head || defer_bg || b.iter().any(|r| !r.is_background))
    {
        for r in queue.iter_mut().filter(|r| r.is_background) {
            r.bypasses = r.bypasses.saturating_add(1);
        }
    }
    if isolate_active && head_wants_spec {
        for r in queue
            .iter_mut()
            .filter(|r| r.max_drafts == 0 && r.passes == key_passes)
        {
            r.zero_draft_bypasses = r.zero_draft_bypasses.saturating_add(1);
        }
    }
    b
}

#[cfg(test)]
mod bm_queue_tests {
    use super::*;
    use std::collections::VecDeque;

    fn mk_req(
        id: usize,
        is_background: bool,
        passes: usize,
        max_drafts: usize,
        bypasses: u32,
    ) -> Qwen4BatchReq {
        Qwen4BatchReq {
            slot_ptr: id as *mut Qwen4SlotStateGpu,
            history_ptr: std::ptr::null(),
            history_len: 0,
            token: id as u32,
            max_drafts,
            bypasses,
            zero_draft_bypasses: 0,
            sampling: Qwen4SamplingParams::greedy(),
            passes,
            is_background,
            reply: ReplySlot::new_for_current_thread(),
        }
    }

    #[test]
    fn bm_queue_aging_and_env_parsing() {
        assert_eq!(parse_bg_bypass_limit(None), 0);
        assert_eq!(parse_bg_bypass_limit(Some("")), 0);
        assert_eq!(parse_bg_bypass_limit(Some("0")), 0);
        assert_eq!(parse_bg_bypass_limit(Some(" 4 ")), 4);
        assert_eq!(parse_bg_bypass_limit(Some("-1")), 0);
        assert_eq!(parse_bg_bypass_limit(Some("abc")), 0);

        let rows = [
            (false, 0),
            (false, 0),
            (true, 0),
            (false, 0),
            (false, 0),
            (true, 1),
        ];
        assert_eq!(due_background_index(rows.into_iter(), 1), Some(5));
        assert_eq!(due_background_index(rows.into_iter(), 99), None);
        let burst = [(false, 90), (true, 3), (true, 7)];
        assert_eq!(due_background_index(burst.into_iter(), 3), Some(1));
        assert_eq!(due_background_index(burst.into_iter(), 0), None);
        assert_eq!(due_background_index(std::iter::empty(), 1), None);
        for age in 0..=3 {
            let queue = [(false, 0), (true, age)];
            assert_eq!(
                due_background_index(queue.into_iter(), 3),
                (age == 3).then_some(1)
            );
        }
    }

    #[test]
    fn bm_queue_default_limit_zero_matches_legacy_defer_and_prefill_merge() {
        let mut q = VecDeque::from([
            mk_req(10, false, 1, 3, 0),
            mk_req(20, true, 1, 3, 5),
            mk_req(30, false, 1, 0, 0),
            mk_req(40, false, 1, 3, 0),
        ]);
        // limit=0: background is deferred even with bypasses=5, and zero-budget control [3,0,3] is untouched.
        let b = select_decode_batch(&mut q, |_| false, 8, 6, 0);
        let ids: Vec<u32> = b.iter().map(|r| r.token).collect();
        let budgets: Vec<usize> = b.iter().map(|r| r.max_drafts).collect();
        assert_eq!(ids, vec![10, 30, 40]);
        assert_eq!(budgets, vec![3, 0, 3]);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 20);
        assert_eq!(q[0].bypasses, 5, "limit=0 must not mutate bypasses");

        // With matching prefill, all compatible decoders merge regardless of interactive_head.
        let mut q2 = VecDeque::from([mk_req(10, false, 1, 3, 0), mk_req(20, true, 1, 3, 0)]);
        let b2 = select_decode_batch(&mut q2, |p| p == 1, 8, 6, 0);
        assert_eq!(b2.iter().map(|r| r.token).collect::<Vec<_>>(), vec![10, 20]);
        assert!(q2.is_empty());
    }

    #[test]
    fn bm_queue_serve_due_only_does_not_pull_extra_background_into_interactive_batch() {
        // Queue has 2 interactive + 1 due bg (age=3) + 3 fresh bg (age=0).
        // With df2_max_batch=4 and limit=3, promoting the due bg must form [BG_due, I1, I2] (B=3 <= 4),
        // NOT pull all 3 fresh background lanes into B=6.
        let mut q = VecDeque::from([
            mk_req(1, false, 1, 3, 0),
            mk_req(2, false, 1, 3, 0),
            mk_req(100, true, 1, 3, 3),
            mk_req(101, true, 1, 3, 0),
            mk_req(102, true, 1, 3, 0),
            mk_req(103, true, 1, 3, 0),
        ]);
        let b = select_decode_batch(&mut q, |_| false, 8, 4, 3);
        let ids: Vec<u32> = b.iter().map(|r| r.token).collect();
        assert_eq!(
            ids,
            vec![1, 2, 100],
            "only the single due background request should join interactive batch"
        );
        // Remaining 3 fresh background requests preserve FIFO order and each aged 0 -> 1.
        let rem: Vec<(u32, u32)> = q.iter().map(|r| (r.token, r.bypasses)).collect();
        assert_eq!(rem, vec![(101, 1), (102, 1), (103, 1)]);
    }

    #[test]
    fn bm_queue_sustained_interactive_stream_bounds_background_deferral_and_preserves_passes() {
        let mut q = VecDeque::from([
            mk_req(1, false, 1, 3, 0),
            mk_req(50, true, 1, 3, 0),
            mk_req(60, true, 2, 3, 0), // incompatible passes=2
        ]);
        // Steps 1..=3: interactive runs, bg50 ages 0->1->2->3 (and bg60 ages 0->1->2->3).
        for step in 1..=3u32 {
            let b = select_decode_batch(&mut q, |_| false, 8, 4, 3);
            assert_eq!(b.iter().map(|r| r.token).collect::<Vec<_>>(), vec![step]);
            assert_eq!(q[0].token, 50);
            assert_eq!(q[0].bypasses, step);
            // Next interactive arrives before next step.
            q.push_front(mk_req((step + 1) as usize, false, 1, 3, 0));
        }
        // Step 4: bg50 has bypasses==3 >= limit, so it is promoted and joins interactive #4.
        // bg60 has passes=2, so it is NOT mixed into the passes=1 batch.
        let b4 = select_decode_batch(&mut q, |_| false, 8, 4, 3);
        assert_eq!(b4.iter().map(|r| r.token).collect::<Vec<_>>(), vec![4, 50]);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 60);

        // Next step with no interactive left: bg60 runs cleanly by itself.
        let b5 = select_decode_batch(&mut q, |_| false, 8, 4, 3);
        assert_eq!(b5.iter().map(|r| r.token).collect::<Vec<_>>(), vec![60]);
        assert!(q.is_empty());
    }

    #[test]
    fn bm_queue_background_only_merges_all_compatible_lanes() {
        let mut q = VecDeque::from([
            mk_req(10, true, 1, 3, 3),
            mk_req(20, true, 1, 3, 0),
            mk_req(30, true, 1, 3, 0),
        ]);
        let b = select_decode_batch(&mut q, |_| false, 8, 4, 3);
        assert_eq!(
            b.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
        assert!(q.is_empty());
    }

    #[test]
    fn bm_queue_isolate_zero_draft_protects_spec_batch_without_starvation() {
        // 3 speculative lanes + 1 zero-draft tool-call lane.
        let mut q = VecDeque::from([
            mk_req(1, false, 1, 7, 0),
            mk_req(2, false, 1, 0, 0), // tool-calling lane (zero budget)
            mk_req(3, false, 1, 7, 0),
            mk_req(4, false, 1, 7, 0),
        ]);
        // Step 1: speculative lanes batch together [1, 3, 4] with min_drafts=7 (NOT poisoned to 0!).
        let b1 = select_decode_batch_with_isolation(&mut q, |_, _| false, 8, 6, 0, true);
        assert_eq!(
            b1.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![1, 3, 4]
        );
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 2);
        assert_eq!(q[0].zero_draft_bypasses, 1);

        // Even under sustained speculative arrivals, after 2 bypasses lane 2 is promoted cleanly.
        q.push_front(mk_req(5, false, 1, 7, 0));
        let b2 = select_decode_batch_with_isolation(&mut q, |_, _| false, 8, 6, 0, true);
        assert_eq!(b2.iter().map(|r| r.token).collect::<Vec<_>>(), vec![5]);
        assert_eq!(q[0].zero_draft_bypasses, 2);

        q.push_front(mk_req(6, false, 1, 7, 0));
        let b3 = select_decode_batch_with_isolation(&mut q, |_, _| false, 8, 6, 0, true);
        assert_eq!(
            b3.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![2],
            "zero-draft lane must be served after 2 bypasses"
        );
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 6);

        // On a prefill-piggyback step (K=1 anyway), zero-draft and speculative lanes merge freely!
        let mut q_pf = VecDeque::from([mk_req(1, false, 1, 7, 0), mk_req(2, false, 1, 0, 0)]);
        let b_pf = select_decode_batch_with_isolation(&mut q_pf, |p, _| p == 1, 8, 6, 0, true);
        assert_eq!(b_pf.iter().map(|r| r.token).collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn paced_cooldown_lookahead_preserves_defer_bg_isolate_active_and_batch64_cap() {
        let mk_pf = |is_background: bool, passes: usize| Qwen4PrefillChunkReq {
            slot_ptr: std::ptr::null_mut(),
            tokens_ptr: std::ptr::null(),
            tokens_len: 256,
            passes,
            is_background,
            reply: ReplySlot::new_for_current_thread(),
        };

        // Background prefill queued, but bg_cd = 2 (paced pure-DFlash2 step!):
        // lookahead must return false for interactive decode, true for bg-only decode.
        let pq_bg = VecDeque::from([mk_pf(true, 1)]);
        assert!(!prefill_due_for_passes(&pq_bg, 1, true, 2, 0));
        assert!(prefill_due_for_passes(&pq_bg, 1, true, 0, 0));
        assert!(prefill_due_for_passes(&pq_bg, 1, false, 2, 0));
        assert!(!prefill_due_for_passes(&pq_bg, 2, true, 0, 0));

        // Interactive prefill takes priority over bg prefill and checks int_cd.
        let pq_both = VecDeque::from([mk_pf(true, 1), mk_pf(false, 1)]);
        assert!(!prefill_due_for_passes(&pq_both, 1, true, 0, 1));
        assert!(prefill_due_for_passes(&pq_both, 1, true, 3, 0));

        // On a paced step (bg_cd = 2), select_decode_batch_with_isolation MUST preserve BOTH
        // `defer_bg` (background lane 20 stays queued) AND `isolate_active` (zero-draft lane 30
        // stays queued so interactive spec lanes [10, 40] keep full DFlash2).
        let mut q = VecDeque::from([
            mk_req(10, false, 1, 7, 0),
            mk_req(20, true, 1, 7, 0),
            mk_req(30, false, 1, 0, 0),
            mk_req(40, false, 1, 7, 0),
        ]);
        let b_paced = select_decode_batch_with_isolation(
            &mut q,
            |passes, has_int| prefill_due_for_passes(&pq_bg, passes, has_int, 2, 0),
            64,
            6,
            0,
            true,
        );
        assert_eq!(
            b_paced.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![10, 40],
            "paced pure-DFlash2 step must preserve defer_bg and isolate_active"
        );
        assert_eq!(q.iter().map(|r| r.token).collect::<Vec<_>>(), vec![20, 30]);

        // On a due step (bg_cd = 0), all compatible lanes merge (up to 24-lane piggyback cap).
        let mut q_due = VecDeque::from([
            mk_req(10, false, 1, 7, 0),
            mk_req(20, true, 1, 7, 0),
            mk_req(30, false, 1, 0, 0),
            mk_req(40, false, 1, 7, 0),
        ]);
        let b_due = select_decode_batch_with_isolation(
            &mut q_due,
            |passes, has_int| prefill_due_for_passes(&pq_bg, passes, has_int, 0, 0),
            64,
            6,
            0,
            true,
        );
        assert_eq!(
            b_due.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![10, 20, 30, 40]
        );

        // BATCH64 cap: paced step allows >24 lanes (30), whereas due step clamps to 24.
        let mut q_big_paced: VecDeque<Qwen4BatchReq> =
            (1..=30).map(|i| mk_req(i, false, 1, 0, 0)).collect();
        let b_big_paced = select_decode_batch_with_isolation(
            &mut q_big_paced,
            |passes, has_int| prefill_due_for_passes(&pq_bg, passes, has_int, 2, 0),
            64,
            6,
            0,
            false,
        );
        assert_eq!(b_big_paced.len(), 30);

        let mut q_big_due: VecDeque<Qwen4BatchReq> =
            (1..=30).map(|i| mk_req(i, false, 1, 0, 0)).collect();
        let b_big_due = select_decode_batch_with_isolation(
            &mut q_big_due,
            |passes, has_int| prefill_due_for_passes(&pq_bg, passes, has_int, 0, 0),
            64,
            6,
            0,
            false,
        );
        assert_eq!(b_big_due.len(), crate::qwen4::QWEN4_MAX_BATCH_DECODE);
    }

    #[test]
    fn effective_step_drafts_tracks_post_truncation_b1_drafts_for_controller() {
        let truncated = crate::qwen4::Qwen4SpecStepResult {
            tokens: vec![10, 11, 12, 13],
            pos0: 100,
            prev_ple_ctx: [1, 2],
            verified_block: vec![9, 10, 11, 12], // 1 anchor + 3 post-truncation drafts
            n_committed: 4,
        };
        assert_eq!(effective_step_drafts(&truncated), 3);

        let fallback = crate::qwen4::Qwen4SpecStepResult {
            tokens: vec![10],
            pos0: 100,
            prev_ple_ctx: [1, 2],
            verified_block: vec![9], // 1-tok fallback (!can_spec)
            n_committed: 1,
        };
        assert_eq!(effective_step_drafts(&fallback), 0);

        // Feeding post-truncation n_drafts=3 with n_committed=4 must NOT record a false rejection
        // at draft pos 3, and must update latency bucket k_steps=4 (not k_steps=8).
        let mut ctrl = crate::qwen4::draft_controller::Qwen4DraftController::new();
        let before_pos3 = ctrl.acc_probs()[3];
        let before_lat8 = ctrl.latency_ms(1, 8);
        let before_lat4 = ctrl.latency_ms(1, 4);
        ctrl.observe_step(
            1,
            effective_step_drafts(&truncated),
            &[truncated.n_committed],
            9.0,
            false,
            None,
        );
        assert_eq!(ctrl.acc_probs()[3], before_pos3);
        assert_eq!(ctrl.latency_ms(1, 8), before_lat8);
        assert_ne!(ctrl.latency_ms(1, 4), before_lat4);
    }

    #[test]
    fn paced_piggyback_gives_interactive_decode_stride_pure_dflash2_steps() {
        let mk_pf = |is_background: bool, tokens_len: usize| Qwen4PrefillChunkReq {
            slot_ptr: std::ptr::null_mut(),
            tokens_ptr: std::ptr::null(),
            tokens_len,
            passes: 1,
            is_background,
            reply: ReplySlot::new_for_current_thread(),
        };
        let mut pq = VecDeque::from([mk_pf(true, 256), mk_pf(true, 256), mk_pf(true, 256)]);
        let (mut bg_cd, mut int_cd) = (0u32, 0u32);
        // With bg_stride=3: step 0 pops chunk 1, steps 1..=3 run pure DFlash2, step 4 pops chunk 2.
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_some()
        );
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none()
        );
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none()
        );
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none()
        );
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_some()
        );
        // Background-only decode pops immediately with zero cooldown.
        assert!(
            pop_paced_piggyback_prefill(&mut pq, 1, false, &mut bg_cd, &mut int_cd, 3, 1).is_some()
        );
        assert!(pq.is_empty());
    }

    #[test]
    fn vmm_eviction_order_protects_named_sessions_over_stateless_and_bg() {
        let mut items = vec![
            ("named_old", vmm_eviction_order_key(false, true, 100)),
            ("stateless_new", vmm_eviction_order_key(false, false, 500)),
            ("stateless_old", vmm_eviction_order_key(false, false, 200)),
            ("bg_new", vmm_eviction_order_key(true, true, 900)),
            ("bg_stateless", vmm_eviction_order_key(true, false, 800)),
        ];
        items.sort_by_key(|x| x.1);
        let order: Vec<&str> = items.into_iter().map(|x| x.0).collect();
        assert_eq!(
            order,
            vec![
                "bg_stateless",
                "bg_new",
                "stateless_old",
                "stateless_new",
                "named_old"
            ]
        );
    }

    #[test]
    fn stale_stateless_slot_ttl_respects_session_id_and_zero_disable() {
        assert!(is_stale_stateless_slot(false, 100, 400, 300));
        assert!(is_stale_stateless_slot(false, 0, 500, 300));
        assert!(!is_stale_stateless_slot(false, 200, 400, 300));
        assert!(!is_stale_stateless_slot(true, 100, 1000, 300));
        assert!(!is_stale_stateless_slot(false, 100, 1000, 0));
    }

    #[test]
    fn high_batch_interactive_batches_with_bg_instead_of_splitting_steps() {
        // 16 interactive + 4 background with df2_max_batch=16, default bg_defer_max_b=8:
        // Must batch all 20 together into ONE step instead of deferring the 4 background lanes!
        let mut q = VecDeque::new();
        for id in 1..=16 {
            q.push_back(mk_req(id, false, 1, 3, 0));
        }
        for id in 17..=20 {
            q.push_back(mk_req(id, true, 1, 3, 0));
        }
        let b = select_decode_batch_with_isolation(&mut q, |_, _| false, 64, 16, 3, true);
        assert_eq!(
            b.len(),
            20,
            "C=16 interactive + 4 bg must batch together as B=20"
        );
        assert!(q.is_empty());

        // Low-B (4 interactive + 4 background) MUST still defer background to protect K=4 latency!
        let mut q_low = VecDeque::new();
        for id in 1..=4 {
            q_low.push_back(mk_req(id, false, 1, 3, 0));
        }
        for id in 5..=8 {
            q_low.push_back(mk_req(id, true, 1, 3, 0));
        }
        let b_low = select_decode_batch_with_isolation(&mut q_low, |_, _| false, 64, 16, 3, true);
        assert_eq!(
            b_low.len(),
            4,
            "B=4 interactive must still defer background lanes"
        );
        assert_eq!(q_low.len(), 4);
    }

    #[test]
    fn isolate_zero_draft_skipped_above_df2_max_batch() {
        // 16 spec lanes + 1 zero-draft lane (total=17 > df2_max_batch=16):
        // Batch runs 1-token decode regardless, so zero-draft must NOT be split into a solo step!
        let mut q = VecDeque::new();
        for id in 1..=16 {
            q.push_back(mk_req(id, false, 1, 3, 0));
        }
        q.push_back(mk_req(17, false, 1, 0, 0));
        let b = select_decode_batch_with_isolation(&mut q, |_, _| false, 64, 16, 3, true);
        assert_eq!(
            b.len(),
            17,
            "B=17 > df2_max_batch must keep zero-draft lane in the same batch"
        );
        assert!(q.is_empty());
    }

    #[test]
    fn bm_queue_promotes_compatible_due_bg_before_incompatible_due_bg() {
        // Head is interactive passes=1. Both background lanes are due, but the
        // first due lane is passes=2 (cannot join the head's batch) while a
        // later due lane is passes=1. Promotion must prefer the compatible
        // due lane so it joins the head's batch; the incompatible lane stays
        // queued (aged by the interactive batch) and runs next.
        let mut q = VecDeque::from([
            mk_req(1, false, 1, 3, 0),
            mk_req(100, true, 2, 3, 3),
            mk_req(101, true, 1, 3, 3),
        ]);
        let b = select_decode_batch(&mut q, |_| false, 8, 4, 3);
        assert_eq!(
            b.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![1, 101],
            "compatible due background must join the head's batch"
        );
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 100);
        assert_eq!(q[0].bypasses, 4, "remaining bg aged by interactive batch");
    }

    #[test]
    fn bm_queue_bg_head_interactive_join_ages_remaining_bg() {
        // Background head joins an interactive request, but max_b=2 truncates
        // the batch before the trailing background lane. That lane was
        // bypassed by an interactive request in this selection, so it ages.
        let mut q = VecDeque::from([
            mk_req(10, true, 1, 3, 0),
            mk_req(1, false, 1, 3, 0),
            mk_req(20, true, 1, 3, 0),
        ]);
        let b = select_decode_batch(&mut q, |_| false, 2, 4, 3);
        assert_eq!(b.iter().map(|r| r.token).collect::<Vec<_>>(), vec![1, 10]);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 20);
        assert_eq!(q[0].bypasses, 1);
    }

    #[test]
    fn bm_queue_empty_prefill_only_and_incompatible_due_bg() {
        // Empty queue: no panic, empty batch.
        let mut empty: VecDeque<Qwen4BatchReq> = VecDeque::new();
        assert!(select_decode_batch(&mut empty, |_| false, 8, 6, 3).is_empty());

        // Prefill-only (background only): all compatible lanes merge.
        let mut q = VecDeque::from([
            mk_req(10, true, 1, 3, 0),
            mk_req(20, true, 1, 3, 0),
        ]);
        let b = select_decode_batch(&mut q, |p| p == 1, 8, 6, 3);
        assert_eq!(b.iter().map(|r| r.token).collect::<Vec<_>>(), vec![10, 20]);
        assert!(q.is_empty());

        // Incompatible due bg (passes=2) with no compatible due bg: oldest
        // due lane is promoted as fallback and runs alone; the interactive
        // head and fresh compatible bg keep FIFO order and do not age.
        let mut q2 = VecDeque::from([
            mk_req(1, false, 1, 3, 0),
            mk_req(100, true, 2, 3, 3),
            mk_req(101, true, 1, 3, 0),
        ]);
        let b2 = select_decode_batch(&mut q2, |_| false, 8, 4, 3);
        assert_eq!(b2.iter().map(|r| r.token).collect::<Vec<_>>(), vec![100]);
        assert_eq!(
            q2.iter().map(|r| r.token).collect::<Vec<_>>(),
            vec![1, 101]
        );
        assert_eq!(q2[1].bypasses, 0);
        let b3 = select_decode_batch(&mut q2, |_| false, 8, 4, 3);
        assert_eq!(b3.iter().map(|r| r.token).collect::<Vec<_>>(), vec![1]);
        // Fresh background is deferred behind the interactive head, then runs.
        let b4 = select_decode_batch(&mut q2, |_| false, 8, 4, 3);
        assert_eq!(b4.iter().map(|r| r.token).collect::<Vec<_>>(), vec![101]);
        assert!(q2.is_empty());
    }

    #[test]
    fn external_seed_policy_prefers_pool_when_busy_and_supports_sibling_conv_snap() {
        // 1) Busy-slot case: no idle sibling (slot 0 is locked), pool holds 40K conv_snap -> Pool!
        assert_eq!(
            choose_external_seed(1, 0, 40_000, None),
            ExternalSeedChoice::Pool
        );

        // 2) Equal length between pool and idle sibling -> Pool preferred (lock-free, 0 extra recurrent VRAM).
        assert_eq!(
            choose_external_seed(2, 0, 40_000, Some((0, 40_000, true))),
            ExternalSeedChoice::Pool
        );

        // 3) Pool disabled (0) or shorter (12K sys), idle sibling holds 40K conv_snap -> Sibling conv_snap!
        assert_eq!(
            choose_external_seed(3, 0, 12_000, Some((0, 40_000, true))),
            ExternalSeedChoice::Sibling {
                slot_idx: 0,
                use_conv: true
            }
        );
        assert_eq!(
            choose_external_seed(3, 0, 0, Some((0, 40_000, true))),
            ExternalSeedChoice::Sibling {
                slot_idx: 0,
                use_conv: true
            }
        );

        // 4) Destination slot already owns >= external match (40K local) -> None (zero copy!).
        assert_eq!(
            choose_external_seed(1, 40_000, 40_000, Some((0, 40_000, true))),
            ExternalSeedChoice::None
        );

        // 5) Destination slot has 12K sys locally, pool has 40K parent conv_snap -> upgrades from Pool!
        assert_eq!(
            choose_external_seed(1, 12_000, 40_000, Some((1, 12_000, false))),
            ExternalSeedChoice::Pool
        );

        // 6) Sibling cannot seed itself (`si == dst_idx`), falls back to None when pool is empty.
        assert_eq!(
            choose_external_seed(0, 0, 0, Some((0, 12_000, false))),
            ExternalSeedChoice::None
        );
    }

    #[test]
    fn bm_prefix_sibling_seed_counts_pooled_hits() {
        // Pooled-only sibling (no raw conv/prefix snap) must still count as a seed.
        assert_eq!(sibling_seed_hit(0, 0, 12, 0), (12, false));
        assert_eq!(sibling_seed_hit(0, 0, 0, 40), (40, true));
        // Raw hits still win when longer; pooled only extends its own kind.
        assert_eq!(sibling_seed_hit(8, 4, 0, 0), (8, false));
        assert_eq!(sibling_seed_hit(4, 8, 0, 0), (8, true));
        assert_eq!(sibling_seed_hit(4, 0, 12, 0), (12, false));
        assert_eq!(sibling_seed_hit(0, 0, 0, 0), (0, false));
    }
}
