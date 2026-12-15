//! Continuous batching queue, speculative batch draft policy, turn priority accounting, and slot picking.

use std::sync::Arc;

use anyhow::Result;

use super::runtime::Qwen4PeerRuntime;
use super::spec_trait::{Qwen4Drafter, SpecMethod};
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu};


pub(super) struct Qwen4BatchReq {
    // Safety: Submitting thread holds exclusive lock on `self.slots[slot_idx]` and blocks
    // synchronously on `reply` until the leader releases `&mut Qwen4SlotStateGpu` and signals.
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
    reply: Arc<(
        std::sync::atomic::AtomicBool,
        std::sync::Mutex<Option<Result<crate::qwen4::Qwen4SpecStepResult, String>>>,
    )>,
}

unsafe impl Send for Qwen4BatchReq {}

/// RAII guard for a popped batch of `Qwen4BatchReq`: if the leader unwinds/panics before
/// delivering replies, every remaining follower is immediately woken with an error instead
/// of deadlocking indefinitely on its condvar.
pub(super) struct BatchReplyGuard(Vec<Qwen4BatchReq>);

impl Drop for BatchReplyGuard {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
            if r.is_none() {
                *r = Some(Err("qwen4 batch leader panicked".to_string()));
            }
            drop(r);
            req.reply.0.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(super) struct Qwen4PrefillChunkReq {
    // Safety: Submitting thread holds exclusive lock on `self.slots[slot_idx]` and blocks
    // synchronously on `reply` until the leader finishes and signals.
    slot_ptr: *mut Qwen4SlotStateGpu,
    tokens_ptr: *const u32,
    tokens_len: usize,
    passes: usize,
    is_background: bool,
    reply: Arc<(
        std::sync::atomic::AtomicBool,
        std::sync::Mutex<Option<Result<(), String>>>,
    )>,
}

unsafe impl Send for Qwen4PrefillChunkReq {}

struct PrefillReplyGuard(Option<Qwen4PrefillChunkReq>);

impl Drop for PrefillReplyGuard {
    fn drop(&mut self) {
        if let Some(req) = self.0.take() {
            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
            if r.is_none() {
                *r = Some(Err("qwen4 batch leader panicked".to_string()));
            }
            drop(r);
            req.reply.0.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(super) struct Qwen4BatchQueue {
    pub(super) leader_active: bool,
    pub(super) queue: std::collections::VecDeque<Qwen4BatchReq>,
    pub(super) prefill_queue: std::collections::VecDeque<Qwen4PrefillChunkReq>,
    /// Cooldown steps remaining before piggybacking another background prefill onto interactive decode.
    pub(super) bg_piggy_cd: u32,
    /// Cooldown steps remaining before piggybacking another interactive prefill onto interactive decode.
    pub(super) int_piggy_cd: u32,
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
            self.piggyback_steps.load(std::sync::atomic::Ordering::Relaxed),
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

    /// Submit one decode step from a concurrently decoding Qwen4 lane into the
    /// leader-follower continuous batching coordinator (`B = 1..=24` lanes share 1 weight pass,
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
        let passes = passes_override
            .unwrap_or_else(|| self.default_loop_passes())
            .clamp(1, self.max_passes);
        let reply = Arc::new((
            std::sync::atomic::AtomicBool::new(false),
            std::sync::Mutex::new(None),
        ));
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
        self.batch_cv.notify_all();
        loop {
            if reply.0.load(std::sync::atomic::Ordering::Acquire) {
                drop(st);
                let mut r = reply.1.lock().unwrap_or_else(|e| e.into_inner());
                return r.take().unwrap().map_err(|e| anyhow::anyhow!(e));
            }
            if !st.leader_active {
                st.leader_active = true;
                drop(st);
                self.execute_one_batch_step();
                st = self.batch_q.lock().unwrap();
            } else {
                st = self.batch_cv.wait(st).unwrap();
            }
        }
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
        let reply = Arc::new((
            std::sync::atomic::AtomicBool::new(false),
            std::sync::Mutex::new(None),
        ));
        let req = Qwen4PrefillChunkReq {
            slot_ptr: slot as *mut Qwen4SlotStateGpu,
            tokens_ptr: tokens.as_ptr(),
            tokens_len: tokens.len(),
            passes,
            is_background,
            reply: Arc::clone(&reply),
        };
        let mut st = self.batch_q.lock().unwrap();
        if is_background {
            st.prefill_queue.push_back(req);
        } else {
            let pos = st
                .prefill_queue
                .iter()
                .position(|r| r.is_background)
                .unwrap_or(st.prefill_queue.len());
            st.prefill_queue.insert(pos, req);
        }
        self.batch_cv.notify_all();
        loop {
            if reply.0.load(std::sync::atomic::Ordering::Acquire) {
                drop(st);
                let mut r = reply.1.lock().unwrap_or_else(|e| e.into_inner());
                return r.take().unwrap().map_err(|e| anyhow::anyhow!(e));
            }
            if !st.leader_active {
                st.leader_active = true;
                drop(st);
                self.execute_one_batch_step();
                st = self.batch_q.lock().unwrap();
            } else {
                st = self.batch_cv.wait(st).unwrap();
            }
        }
    }

    /// Execute EXACTLY ONE coalesced step (Mixed piggyback, Pure decode, or Pure prefill)
    /// and then release leadership + wake all waiting threads so no caller thread can ever
    /// be trapped serving other threads' work after its own request has completed.
    fn execute_one_batch_step(&self) {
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

        static DISABLE_BATCH_SPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_batch_spec = !*DISABLE_BATCH_SPEC.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_DISABLE_BATCH_SPEC").is_ok()
        });
        let max_b = self
            .num_chat_lanes()
            .clamp(1, crate::qwen4::qwen4_max_batch_decode());

        let (batch, prefill_req) = {
            let mut st = self.batch_q.lock().unwrap();
            if st.queue.is_empty() && st.prefill_queue.is_empty() {
                return;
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
            // Brief burst coalescing: wake immediately once all active decoders are queued;
            // allow up to 1-2ms when sibling prompts are finishing prefill or >=4 lanes are active
            // so Linux CFS wake jitter never splits C=12 into B=11+B=1, and so a prefill chunk
            // always catches all active decoders for piggyback execution!
            let dec_now = self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed);
            let wait_cap = if dec_now >= 8 {
                std::time::Duration::from_millis(2)
            } else if self.prefilling_turns.load(std::sync::atomic::Ordering::Relaxed) > 0
                || dec_now >= 4
            {
                std::time::Duration::from_millis(1)
            } else {
                std::time::Duration::from_micros(250)
            };
            let deadline = std::time::Instant::now() + wait_cap;
            loop {
                let dec_cur = self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed);
                let target = if dec_cur == 0 && !st.prefill_queue.is_empty() {
                    0
                } else {
                    dec_cur.clamp(1, batch_cap)
                };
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
            // Optional fairness at selection only. Never detach a waiting caller.
            // Note: read once on first batch step via OnceLock.
            static BYPASS_LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let limit = *BYPASS_LIMIT.get_or_init(|| {
                parse_bg_bypass_limit(std::env::var("BARBATOS_QWEN4_BG_BYPASS_LIMIT").ok().as_deref())
            });
            static ISOLATE_ZERO_DRAFT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let isolate_zero_draft = *ISOLATE_ZERO_DRAFT.get_or_init(|| {
                std::env::var("BARBATOS_QWEN4_ISOLATE_ZERO_DRAFT").as_deref() == Ok("1")
            });
            static BG_DEFER_MAX_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let bg_defer_max_b = *BG_DEFER_MAX_B.get_or_init(|| {
                parse_bg_defer_max_b(std::env::var("BARBATOS_QWEN4_BG_DEFER_MAX_B").ok().as_deref())
            });
            if !st.queue.is_empty() {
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
                static BG_PIGGY_STRIDE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                let bg_stride = *BG_PIGGY_STRIDE.get_or_init(|| {
                    std::env::var("BARBATOS_QWEN4_BG_PIGGYBACK_STRIDE")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(3)
                        .min(32)
                });
                static INT_PIGGY_STRIDE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                let int_stride = *INT_PIGGY_STRIDE.get_or_init(|| {
                    std::env::var("BARBATOS_QWEN4_INT_PIGGYBACK_STRIDE")
                        .ok()
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .unwrap_or(1)
                        .min(16)
                });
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
                return;
            }
        };

        // Declared AFTER `_leader_guard` so on any panic, replies are populated and `done=true`
        // BEFORE `_leader_guard` drops to clear `leader_active` and notify `batch_cv`!
        let mut batch_guard = BatchReplyGuard(batch);
        let mut prefill_guard = PrefillReplyGuard(prefill_req);

        if batch_guard.0.is_empty() {
            // Case C: pure prefill chunk (no active decoders queued).
            let Some(pr) = prefill_guard.0.take() else {
                return;
            };
            let prefill_res: Result<()> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = pr.passes.clamp(1, self.max_passes);
                let slot_ref = unsafe { &mut *pr.slot_ptr };
                let toks_slice =
                    unsafe { std::slice::from_raw_parts(pr.tokens_ptr, pr.tokens_len) };
                let r = exec.forward_chunk_with_taps_and_overlay(
                    slot_ref,
                    toks_slice,
                    false,
                    false,
                    None,
                );
                if r.is_ok() {
                    let _ = exec.stream.sync();
                }
                exec.loop_cfg.passes = orig_passes;
                r
            };
            {
                let mut r = pr.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                *r = Some(prefill_res.map_err(|e| format!("{e:#}")));
            }
            pr.reply.0.store(true, std::sync::atomic::Ordering::Release);
        } else if let Some(pr) = prefill_guard.0.take() {
            // Case A: PIGGYBACK MIXED PREFILL + DECODE in ONE shared forward pass!
            // When opt-in `BARBATOS_QWEN4_MIXED_SPEC=1` is enabled and all decode lanes are
            // DFlash2-ready, fuses `P` prefill + `B*K` speculative verify into the same pass.
            let key_passes = batch_guard.0[0].passes;
            let b_len = batch_guard.0.len();
            let toks: Vec<u32> = batch_guard.0.iter().map(|r| r.token).collect();
            let samplings: Vec<Qwen4SamplingParams> =
                batch_guard.0.iter().map(|r| r.sampling).collect();
            let p_len = pr.tokens_len;
            static MIXED_BATCH_DRAFTS_OVERRIDE: std::sync::OnceLock<Option<usize>> =
                std::sync::OnceLock::new();
            let env_d_override = *MIXED_BATCH_DRAFTS_OVERRIDE.get_or_init(|| {
                std::env::var("BARBATOS_QWEN4_BATCH_DRAFTS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|d| d.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_K - 1))
            });
            let min_req_drafts = batch_guard
                .0
                .iter()
                .map(|r| r.max_drafts)
                .min()
                .unwrap_or(0);
            let mixed_res: Result<Vec<crate::qwen4::Qwen4SpecStepResult>> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = key_passes.clamp(1, self.max_passes);
                let prefill_slot = unsafe { &mut *pr.slot_ptr };
                let prefill_toks =
                    unsafe { std::slice::from_raw_parts(pr.tokens_ptr, pr.tokens_len) };
                let mut slot_refs: Vec<&mut Qwen4SlotStateGpu> = batch_guard
                    .0
                    .iter()
                    .map(|r| unsafe { &mut *r.slot_ptr })
                    .collect();
                let has_dflash2 =
                    exec.spec_method == SpecMethod::Dflash2 && exec.dflash2.is_some();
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
                    let histories: Vec<&[u32]> = batch_guard
                        .0
                        .iter()
                        .map(|r| unsafe {
                            std::slice::from_raw_parts(r.history_ptr, r.history_len)
                        })
                        .collect();
                    exec.forward_mixed_prefill_spec_sampled(
                        prefill_slot,
                        prefill_toks,
                        &mut slot_refs,
                        &toks,
                        &histories,
                        &samplings,
                        mixed_drafts,
                        None,
                    )
                } else {
                    exec.forward_mixed_prefill_decode_sampled(
                        prefill_slot,
                        prefill_toks,
                        &mut slot_refs,
                        &toks,
                        &samplings,
                        None,
                    )
                    .map(|out_toks| {
                        out_toks
                            .into_iter()
                            .enumerate()
                            .map(|(bi, tok)| crate::qwen4::Qwen4SpecStepResult {
                                tokens: vec![tok],
                                pos0: slot_refs[bi].pos.saturating_sub(1),
                                prev_ple_ctx: slot_refs[bi].ple_prev_tokens,
                                verified_block: vec![toks[bi]],
                                n_committed: 1,
                            })
                            .collect()
                    })
                };
                if r.is_ok() {
                    self.maybe_sample_neural_pulse(&slot_refs, &exec.stream);
                }
                drop(slot_refs);
                exec.loop_cfg.passes = orig_passes;
                self.publish_exec_telemetry(&exec);
                r
            };
            match mixed_res {
                Ok(out_res) => {
                    self.piggyback_steps
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.piggyback_prefill_tokens
                        .fetch_add(p_len as u64, std::sync::atomic::Ordering::Relaxed);
                    if b_len >= 2 {
                        let tot_toks: u64 =
                            out_res.iter().map(|r| r.tokens.len() as u64).sum();
                        self.batch_steps
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.batch_tokens
                            .fetch_add(tot_toks, std::sync::atomic::Ordering::Relaxed);
                    }
                    {
                        let mut rp = pr.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                        *rp = Some(Ok(()));
                    }
                    pr.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    let mut out_iter = out_res.into_iter();
                    for req in batch_guard.0.drain(..) {
                        {
                            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(match out_iter.next() {
                                Some(res) => Ok(res),
                                None => Err("qwen4 mixed executor returned fewer results than requests".to_string()),
                            });
                        }
                        req.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    {
                        let mut rp = pr.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                        *rp = Some(Err(msg.clone()));
                    }
                    pr.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    for req in batch_guard.0.drain(..) {
                        {
                            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(Err(msg.clone()));
                        }
                        req.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
            }
        } else {
            // Case B: Pure decode batch (CUDA-Graphed continuous batch or DFlash2 speculative).
            let key_passes = batch_guard.0[0].passes;
            let b_len = batch_guard.0.len();
            let toks: Vec<u32> = batch_guard.0.iter().map(|r| r.token).collect();
            let samplings: Vec<Qwen4SamplingParams> =
                batch_guard.0.iter().map(|r| r.sampling).collect();
            static BATCH_DRAFTS_OVERRIDE: std::sync::OnceLock<Option<usize>> =
                std::sync::OnceLock::new();
            let env_d_override = *BATCH_DRAFTS_OVERRIDE.get_or_init(|| {
                std::env::var("BARBATOS_QWEN4_BATCH_DRAFTS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .map(|d| d.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_K - 1))
            });
            static LEARNED_DRAFT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_learned_draft = *LEARNED_DRAFT.get_or_init(|| {
                std::env::var("BARBATOS_QWEN4_LEARNED_DRAFT").as_deref() == Ok("1")
            });
            let policy_cap =
                Self::adaptive_batch_draft_cap(b_len, self.df2_max_batch, env_d_override);
            let min_drafts = batch_guard
                .0
                .iter()
                .map(|r| r.max_drafts)
                .min()
                .unwrap_or(0)
                .min(policy_cap);
            let step_res: Result<Vec<crate::qwen4::Qwen4SpecStepResult>> = {
                let mut exec = self.exec.lock();
                let orig_passes = exec.loop_cfg.passes;
                exec.loop_cfg.passes = key_passes.clamp(1, self.max_passes);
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
                let t_ctrl = std::time::Instant::now();
                let mut ctrl_was_probe = false;
                let mut ctrl_ran_drafts = 0usize;
                let mut ctrl_gpu_mask: Option<[bool; crate::qwen4::QWEN4_BATCH_SPEC_MAX_B_SPEC24]> = None;

                let r = if b_len >= 2
                    && b_len <= exec.df2_max_batch.min(crate::qwen4::qwen4_batch_spec_max_b())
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
                        let out = exec.speculative_batch_step_sampled(
                            &mut slot_refs,
                            &toks,
                            &histories,
                            &samplings,
                            chosen_drafts,
                        );
                        ctrl_ran_drafts = exec.last_batch_eff_drafts;
                        ctrl_gpu_mask = Some(exec.last_batch_gpu_mask);
                        out
                    } else {
                        exec.forward_batch_1tok_sampled(&mut slot_refs, &toks, &samplings)
                            .map(|out_toks| {
                                out_toks
                                    .into_iter()
                                    .enumerate()
                                    .map(|(bi, tok)| crate::qwen4::Qwen4SpecStepResult {
                                        tokens: vec![tok],
                                        pos0: slot_refs[bi].pos.saturating_sub(1),
                                        prev_ple_ctx: slot_refs[bi].ple_prev_tokens,
                                        verified_block: vec![toks[bi]],
                                        n_committed: 1,
                                    })
                                    .collect()
                            })
                    }
                } else if b_len == 1
                    && batch_guard.0[0].max_drafts >= 1
                    && exec.has_active_drafter()
                    && (!batch_guard.0[0].is_background
                        || (self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed) <= 1
                            && self.prefilling_turns.load(std::sync::atomic::Ordering::Relaxed) == 0))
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
                        let out = exec.speculative_step_sampled(
                            slot_refs[0],
                            toks[0],
                            chosen_d,
                            samplings[0],
                            histories[0],
                        );
                        if let Ok(ref res) = out {
                            ctrl_ran_drafts = effective_step_drafts(res);
                        }
                        out.map(|res| vec![res])
                    } else {
                        exec.forward_batch_1tok_sampled(&mut slot_refs, &toks, &samplings)
                            .map(|out_toks| {
                                vec![crate::qwen4::Qwen4SpecStepResult {
                                    tokens: vec![out_toks[0]],
                                    pos0: slot_refs[0].pos.saturating_sub(1),
                                    prev_ple_ctx: slot_refs[0].ple_prev_tokens,
                                    verified_block: vec![toks[0]],
                                    n_committed: 1,
                                }]
                            })
                    }
                } else {
                    exec.forward_batch_1tok_sampled(&mut slot_refs, &toks, &samplings)
                        .map(|out_toks| {
                            out_toks
                                .into_iter()
                                .enumerate()
                                .map(|(bi, tok)| crate::qwen4::Qwen4SpecStepResult {
                                    tokens: vec![tok],
                                    pos0: slot_refs[bi].pos.saturating_sub(1),
                                    prev_ple_ctx: slot_refs[bi].ple_prev_tokens,
                                    verified_block: vec![toks[bi]],
                                    n_committed: 1,
                                })
                                .collect()
                        })
                };
                if use_learned_draft && b_len <= crate::qwen4::qwen4_batch_spec_max_b() {
                    if let Ok(ref step_vec) = r {
                        let elapsed_ms = t_ctrl.elapsed().as_secs_f64() * 1000.0;
                        let keep_lens: Vec<usize> = step_vec.iter().map(|s| s.n_committed).collect();
                        let mask_slice = ctrl_gpu_mask.as_ref().map(|m| &m[..b_len]);
                        exec.draft_controller.observe_step(
                            b_len,
                            ctrl_ran_drafts,
                            &keep_lens,
                            elapsed_ms,
                            ctrl_was_probe,
                            mask_slice,
                        );
                    }
                }
                if r.is_ok() {
                    self.maybe_sample_neural_pulse(&slot_refs, &exec.stream);
                }
                drop(slot_refs);
                exec.loop_cfg.passes = orig_passes;
                self.publish_exec_telemetry(&exec);
                r
            };
            if let Ok(ref res_vec) = step_res {
                if b_len >= 2 {
                    let tot_toks: u64 = res_vec.iter().map(|r| r.tokens.len() as u64).sum();
                    self.batch_steps
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.batch_tokens
                        .fetch_add(tot_toks, std::sync::atomic::Ordering::Relaxed);
                }
            }
            match step_res {
                Ok(out_res) => {
                    let mut out_iter = out_res.into_iter();
                    for req in batch_guard.0.drain(..) {
                        {
                            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(match out_iter.next() {
                                Some(res) => Ok(res),
                                None => Err("qwen4 batch executor returned fewer results than requests".to_string()),
                            });
                        }
                        req.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    for req in batch_guard.0.drain(..) {
                        {
                            let mut r = req.reply.1.lock().unwrap_or_else(|e| e.into_inner());
                            *r = Some(Err(msg.clone()));
                        }
                        req.reply.0.store(true, std::sync::atomic::Ordering::Release);
                    }
                }
            }
        }
    }

    /// Return `(total_steps, total_accepted_tokens, graph_captures, graph_replays)` if DFlash2 is attached.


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
        let cost = (effective_tokens as u64)
            .saturating_mul(1000)
            / age_secs.saturating_add(30);
        (1, cost)
    }

    /// Pick and exclusively lock the best Qwen4 KV/GDN slot for an incoming turn.
    /// Interactive-first slot reservation ensures background bursts cannot monopolize all slots
    /// ahead of an incoming interactive chat turn.
    pub(super) fn pick_and_lock_slot(
        &self,
        prompt_ids: &[u32],
        target_passes: usize,
        forced_slot: Option<usize>,
        is_background: bool,
        session_id: Option<&str>,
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
        // True multi-turn conversation affinity with cost-aware eviction and prefix-cache preservation:
        // 1) Exact `conv_snap` continuation (longest match) -> ~99% cache hit.
        // 2) Same-conversation fallback when a chat's history was edited/compacted (matches
        //    `prefix_snap` AND shares >=64 tokens beyond `prefix_snap` with `conv_snap`) ->
        //    reuses the chat's own slot so it hits `prefix_snap` without leaking slots.
        // 2.5) Same `session_id` idle slot (e.g., after aggressive compaction/rewrite where
        //    history diverged before +64 tokens) -> reuses its own slot instead of leaking a
        //    stale zombie slot and evicting another active conversation.
        // 3) Empty slot (never evicting unrelated active chats), seeded from any warm sibling's
        //    matching `prefix_snap` via ~0.2 ms D2D memcpy so new chats skip cold system-prompt prefill.
        // 4) Background victim (lowest eviction score), D2D-seeded from `best_prefix_seed` if needed.
        // 5) Lowest-cost idle victim (tiny/stale slots first, then lowest `tokens / (age + 30)`),
        //    D2D-seeded from `best_prefix_seed` if another idle slot holds the matching system prompt.
        //    This protects hot 100K-150K conversations from blind round-robin clobbering.
        // 6) Only if ALL slots are currently locked/busy: round-robin blocking fallback.
        const SAME_CONV_MIN_EXTRA_TOKENS: usize = 64;
        let mut seed_pair: Option<(
            usize,
            parking_lot::MutexGuard<'_, Qwen4SlotStateGpu>,
            parking_lot::MutexGuard<'_, Qwen4SlotStateGpu>,
        )> = None;
        let fallback_idx = {
            let _pick_guard = self.slot_pick_mu.lock();
            let mut best_conv_match: Option<(usize, usize)> = None;
            let mut best_same_conv_fallback: Option<(usize, usize)> = None;
            let mut best_session_match: Option<(usize, usize, usize)> = None;
            let mut best_prefix_seed: Option<(usize, usize)> = None;
            let mut prefix_seed_count: usize = 0;
            let mut first_empty: Option<usize> = None;
            // Candidate list for cost-aware victim selection: (idx, is_bg, conv_tokens, age_secs, prefix_hit_pos)
            let mut idle_candidates: Vec<(usize, bool, usize, u64, usize)> =
                Vec::with_capacity(pool);

            for i in 0..pool {
                let eligible = i >= bg_slot_start;
                if let Some(g) = self.slots[i].try_lock() {
                    if g.prefix_tokens.is_empty() {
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
                                    && prompt_ids.len() > ps.pos
                                    && prompt_ids[..ps.pos] == ps.tokens[..]
                            })
                            .map(|ps| ps.pos)
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    if prefix_hit_pos > 0 {
                        prefix_seed_count += 1;
                        if best_prefix_seed.map(|(_, p)| prefix_hit_pos > p).unwrap_or(true) {
                            best_prefix_seed = Some((i, prefix_hit_pos));
                        }
                    }
                    if !eligible {
                        continue;
                    }
                    let conv_tokens = g
                        .conv_snap
                        .as_ref()
                        .map(|cs| cs.pos)
                        .unwrap_or(0)
                        .max(g.pos);
                    let age_secs = if g.last_used_unix > 0 {
                        now_unix.saturating_sub(g.last_used_unix)
                    } else {
                        3600
                    };
                    idle_candidates.push((i, g.is_background, conv_tokens, age_secs, prefix_hit_pos));

                    if let Some(sid) = session_id {
                        if g.session_id.as_deref() == Some(sid) {
                            let cand = (i, prefix_hit_pos, conv_tokens);
                            if best_session_match
                                .map(|(_, hp, ct)| (prefix_hit_pos, conv_tokens) > (hp, ct))
                                .unwrap_or(true)
                            {
                                best_session_match = Some(cand);
                            }
                        }
                    }
                    if !pass_compatible {
                        continue;
                    }
                    if let Some(ref cs) = g.conv_snap {
                        if cs.pos > 0 && cs.passes == target_passes {
                            if prompt_ids.len() > cs.pos && prompt_ids[..cs.pos] == cs.tokens[..] {
                                if best_conv_match.map(|(_, c)| cs.pos > c).unwrap_or(true) {
                                    best_conv_match = Some((i, cs.pos));
                                }
                            } else if prefix_hit_pos > 0
                                && cs.pos >= prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS
                                && prompt_ids.len() >= prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS
                                && prompt_ids[prefix_hit_pos..prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS]
                                    == cs.tokens[prefix_hit_pos..prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS]
                            {
                                let common = prefix_hit_pos
                                    + SAME_CONV_MIN_EXTRA_TOKENS
                                    + prompt_ids[prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS..]
                                        .iter()
                                        .zip(&cs.tokens[prefix_hit_pos + SAME_CONV_MIN_EXTRA_TOKENS..])
                                        .take_while(|(a, b)| a == b)
                                        .count();
                                if best_same_conv_fallback
                                    .map(|(_, c)| common > c)
                                    .unwrap_or(true)
                                {
                                    best_same_conv_fallback = Some((i, common));
                                }
                            }
                        }
                    }
                }
            }
            if let Some((idx, _)) = best_conv_match {
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            if let Some((idx, _)) = best_same_conv_fallback {
                if let Some(g) = self.slots[idx].try_lock() {
                    return (idx, g);
                }
            }
            if let Some((idx, hit_pos, _)) = best_session_match {
                if let Some(dst) = self.slots[idx].try_lock() {
                    if let Some((seed_idx, _seed_pos)) =
                        best_prefix_seed.filter(|&(si, sp)| si != idx && sp > hit_pos)
                    {
                        if let Some(src) = self.slots[seed_idx].try_lock() {
                            seed_pair = Some((idx, dst, src));
                        } else {
                            return (idx, dst);
                        }
                    } else {
                        return (idx, dst);
                    }
                }
            }
            if seed_pair.is_some() {
                0
            } else {
                if let Some(idx) = first_empty {
                    if let Some(dst) = self.slots[idx].try_lock() {
                        if let Some((seed_idx, _)) = best_prefix_seed.filter(|&(si, _)| si != idx) {
                            if let Some(src) = self.slots[seed_idx].try_lock() {
                                seed_pair = Some((idx, dst, src));
                            } else {
                                return (idx, dst);
                            }
                        } else {
                            return (idx, dst);
                        }
                    }
                }
                if seed_pair.is_some() {
                    0
                } else {
                    // Pick best background victim first (if any), else best interactive idle victim,
                    // using cost-aware LRU/size scoring instead of blind round-robin.
                    let pick_best = |bg_only: bool| -> Option<(usize, usize)> {
                        idle_candidates
                            .iter()
                            .filter(|c| !bg_only || c.1)
                            .min_by_key(|&&(idx, _, conv_tokens, age_secs, prefix_hit_pos)| {
                                let has_seed_elsewhere = best_prefix_seed
                                    .map(|(si, sp)| {
                                        sp > prefix_hit_pos
                                            || (si != idx && sp > 0)
                                            || (prefix_seed_count > 1 && prefix_hit_pos > 0)
                                    })
                                    .unwrap_or(false);
                                Self::eviction_victim_score(
                                    conv_tokens,
                                    age_secs,
                                    prefix_hit_pos,
                                    has_seed_elsewhere,
                                )
                            })
                            .map(|&(idx, _, _, _, prefix_hit_pos)| (idx, prefix_hit_pos))
                    };
                    if let Some((idx, hit_pos)) = pick_best(true).or_else(|| pick_best(false)) {
                        if let Some(dst) = self.slots[idx].try_lock() {
                            if let Some((seed_idx, _seed_pos)) =
                                best_prefix_seed.filter(|&(si, sp)| si != idx && sp > hit_pos)
                            {
                                if let Some(src) = self.slots[seed_idx].try_lock() {
                                    seed_pair = Some((idx, dst, src));
                                } else {
                                    return (idx, dst);
                                }
                            } else {
                                return (idx, dst);
                            }
                        }
                    }
                    if seed_pair.is_some() {
                        0
                    } else {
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
                    }
                }
            }
        };
        if let Some((idx, mut dst, mut src)) = seed_pair {
            let exec = self.exec.lock();
            if let Err(e) = dst.clone_prefix_snap_from(&mut src, &exec.stream) {
                tracing::warn!(slot = idx, "failed to seed prefix_snap from sibling slot: {e:#}");
            }
            drop(exec);
            drop(src);
            return (idx, dst);
        }
        (fallback_idx, self.slots[fallback_idx].lock())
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
        static VMM_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*VMM_ENABLED
            .get_or_init(|| std::env::var("BARBATOS_QWEN4_PAGED_KV").as_deref() == Ok("1"))
        {
            return;
        }
        static STATELESS_IDLE_SECS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let stateless_ttl = *STATELESS_IDLE_SECS.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_STATELESS_IDLE_SECS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(300)
        });
        if stateless_ttl > 0 {
            let now_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut stale_idxs: Vec<usize> = Vec::new();
            for i in 0..pool.min(self.slots.len()) {
                if let Some(g) = self.slots[i].try_lock() {
                    if g.vmm_paged
                        && g.kv_physical_bytes() > 0
                        && is_stale_stateless_slot(
                            g.session_id.is_some(),
                            g.last_used_unix,
                            now_unix,
                            stateless_ttl,
                        )
                    {
                        stale_idxs.push(i);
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
                            if slot.reset(&exec.stream).is_ok() {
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
        static EXPLICIT_MIN_FREE_BYTES: std::sync::OnceLock<Option<u64>> =
            std::sync::OnceLock::new();
        let explicit_min_free = *EXPLICIT_MIN_FREE_BYTES.get_or_init(|| {
            std::env::var("BARBATOS_QWEN4_VMM_MIN_FREE_MIB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|mib| mib.saturating_mul(1024 * 1024))
        });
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
        for i in 0..pool.min(self.slots.len()) {
            if let Some(g) = self.slots[i].try_lock() {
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
                if slot.reset(&exec.stream).is_ok() {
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
    }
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
mod tests {
    use super::*;

    #[test]
    fn batch_reply_guard_wakes_follower_with_error_on_leader_panic() {
        let reply = Arc::new((
            std::sync::atomic::AtomicBool::new(false),
            std::sync::Mutex::new(None),
        ));
        let req = Qwen4BatchReq {
            slot_ptr: std::ptr::null_mut(),
            history_ptr: std::ptr::null(),
            history_len: 0,
            token: 0,
            max_drafts: 0,
            bypasses: 0,
            zero_draft_bypasses: 0,
            sampling: Qwen4SamplingParams::greedy(),
            passes: 1,
            is_background: false,
            reply: Arc::clone(&reply),
        };
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = BatchReplyGuard(vec![req]);
            panic!("simulated leader panic");
        }));
        assert!(panic_res.is_err());

        assert!(reply.0.load(std::sync::atomic::Ordering::Acquire));
        let guard = reply.1.lock().unwrap();
        let res = guard.as_ref().expect("guard Drop must populate reply");
        assert!(res.is_err());
        assert!(res.as_ref().unwrap_err().contains("panicked"));
    }

    #[test]
    fn adaptive_batch_draft_cap_respects_df2_max_batch_and_override() {
        // B=1 always gets full single-lane QDF2_MAX_DRAFTS regardless of df2_max_batch.
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 3, None), crate::QDF2_MAX_DRAFTS);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(1, 5, Some(1)), crate::QDF2_MAX_DRAFTS);

        // Default Blackwell df2_max_batch=6: B=2..=6 -> 3 drafts (K=4), B>=7 -> 0.
        for b in 2..=6 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 6, None), 3);
        }
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap_for(7, 12, None, 6), 0);

        // Lower df2_max_batch=4 disables speculation at B=5..6.
        for b in 2..=4 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 4, None), 3);
        }
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(5, 4, None), 0);

        // Lower df2_max_batch=3 disables speculation at B=4..6.
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 3, None), 3);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 3, None), 0);

        // Explicit env override can further reduce the effective draft limit.
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(4, 5, Some(1)), 1);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(6, 5, Some(1)), 0);
        assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(3, 5, Some(0)), 0);
    }

    #[test]
    fn wide_spec_caps_and_scratch_bounds() {
        use crate::qwen4::{verify_row_capacity, verify_snap_capacity};
        for max_b in [6, 12, 16, 24] {
            for b in 0..=32 {
                for configured in 1..=32 {
                    for requested in [None, Some(0), Some(1), Some(2), Some(3), Some(usize::MAX)] {
                        let n = Qwen4PeerRuntime::adaptive_batch_draft_cap_for(b, configured, requested, max_b);
                        let expected = match b {
                            1 => 7,
                            2..=6 if b <= configured => requested.unwrap_or(3).min(3),
                            7..=8 if max_b >= b && b <= configured => requested.unwrap_or(2).min(2),
                            9..=24 if max_b >= b && b <= configured => requested.unwrap_or(1).min(1),
                            _ => 0,
                        };
                        assert_eq!(n, expected, "B={b} cap={configured} override={requested:?} max_b={max_b}");
                        if b < 2 || n == 0 { continue; }
                        assert!(b * (1 + n) <= verify_row_capacity(max_b));
                        assert!(b * (1 + n) <= crate::qwen4::scratch::staged_rows(max_b));
                        if b <= 12 { assert!(b * (1 + n) <= 24); }
                        if b <= 16 { assert!(b * (1 + n) <= 32); }
                        assert!(b * n <= verify_snap_capacity(max_b));
                        assert!(b <= crate::qwen4::draft_controller::MAX_CTRL_B);
                        for gpu_lanes in 1..=b {
                            assert!(crate::qwen4_dflash2::draft_fits_one_launch(gpu_lanes, n, max_b));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_spec_runtime_gate() {
        let wide = cfg!(target_os = "linux")
            && std::env::var("BARBATOS_QWEN4_WIDE_SPEC_BATCH").as_deref() == Ok("1");
        let extended = wide && std::env::var("BARBATOS_QWEN4_SPEC16").as_deref() == Ok("1");
        let spec24 = extended && std::env::var("BARBATOS_QWEN4_SPEC24").as_deref() == Ok("1");
        let max_b = if spec24 { 24 } else if extended { 16 } else if wide { 12 } else { 6 };
        assert_eq!(crate::qwen4::qwen4_batch_spec_max_b(), max_b);
        for b in [7, 8] {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 8, Some(3)), if wide { 2 } else { 0 });
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 6, None), 0);
            assert_eq!(crate::qwen4_dflash2::draft_fits_one_launch(b, 2, max_b), wide);
        }
        for b in 9..=12 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 12, Some(3)), usize::from(wide));
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 8, None), 0);
            assert_eq!(crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b), wide);
        }
        for b in 13..=16 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 16, Some(3)), usize::from(extended));
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 12, None), 0);
            assert_eq!(crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b), extended);
        }
        for b in 17..=24 {
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 24, Some(3)), usize::from(spec24));
            assert_eq!(Qwen4PeerRuntime::adaptive_batch_draft_cap(b, 16, None), 0);
            assert_eq!(crate::qwen4_dflash2::draft_fits_one_launch(b, 1, max_b), spec24);
        }
        assert!(!crate::qwen4_dflash2::draft_fits_one_launch(17, 1, 16));
        assert!(crate::qwen4_dflash2::draft_fits_one_launch(17, 1, 24));
        assert!(crate::qwen4_dflash2::draft_fits_one_launch(24, 1, 24));
        assert!(!crate::qwen4_dflash2::draft_fits_one_launch(25, 1, 24));
        assert!(!crate::qwen4_dflash2::draft_fits_one_launch(17, 2, 24));
        assert!(!crate::qwen4_dflash2::draft_fits_one_launch(12, 3, 16));
        assert!(!crate::qwen4_dflash2::draft_fits_one_launch(8, 4, 16));
    }

    #[test]
    fn spec16_and_spec24_preserve_smaller_shapes_and_row_storage() {
        use crate::qwen4::{batch_draft_limit, spec_lane_cap, verify_row_capacity, verify_snap_capacity};
        for (wide, extended, spec24, expected, exp_rows, exp_snaps) in [
            (false, false, false, 6, 24, 18),
            (false, true, false, 6, 24, 18),
            (false, false, true, 6, 24, 18),
            (false, true, true, 6, 24, 18),
            (true, false, false, 12, 24, 18),
            (true, false, true, 12, 24, 18),
            (true, true, false, 16, 32, 18),
            (true, true, true, 24, 48, 24),
        ] {
            let max_b = spec_lane_cap(wide, extended, spec24);
            assert_eq!(max_b, expected);
            assert_eq!(verify_row_capacity(max_b), exp_rows);
            assert_eq!(verify_snap_capacity(max_b), exp_snaps);
        }
        for b in 2..=12 {
            assert_eq!(batch_draft_limit(b, 16), batch_draft_limit(b, 12));
            assert_eq!(batch_draft_limit(b, 24), batch_draft_limit(b, 12));
        }
        for b in 13..=16 {
            assert_eq!(batch_draft_limit(b, 24), batch_draft_limit(b, 16));
            assert_eq!(batch_draft_limit(b, 24), 1);
        }
        for b in 17..=24 {
            assert_eq!(batch_draft_limit(b, 16), 0);
            assert_eq!(batch_draft_limit(b, 24), 1);
        }
        assert_eq!(batch_draft_limit(usize::MAX, usize::MAX), 0);
        assert_eq!(batch_draft_limit(25, usize::MAX), 0);
    }

    #[test]
    fn mixed_spec_eligibility_and_fallback() {
        use crate::qwen4::speculative::mixed_spec_draft_count;

        // Opt-in flag OFF always falls back to K=1 mixed path.
        assert_eq!(mixed_spec_draft_count(false, 4, 256, 16, 16, 2048, 3, None, true, true), 0);
        // Precondition failures cleanly fall back to 0.
        assert_eq!(mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 3, None, false, true), 0);
        assert_eq!(mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 3, None, true, false), 0);
        assert_eq!(mixed_spec_draft_count(true, 4, 256, 16, 16, 2048, 0, None, true, true), 0);
        assert_eq!(mixed_spec_draft_count(true, 0, 256, 16, 16, 2048, 3, None, true, true), 0);
        assert_eq!(mixed_spec_draft_count(true, 4, 0, 16, 16, 2048, 3, None, true, true), 0);
        assert_eq!(mixed_spec_draft_count(true, 17, 256, 16, 16, 2048, 3, None, true, true), 0);
        assert_eq!(mixed_spec_draft_count(true, 13, 256, 12, 16, 2048, 3, None, true, true), 0);

        // Eligible B=1..=24 tiers match policy caps.
        assert_eq!(mixed_spec_draft_count(true, 1, 512, 6, 6, 2048, 7, None, true, true), 3);
        assert_eq!(mixed_spec_draft_count(true, 1, 512, 6, 6, 2048, 2, None, true, true), 2);
        for b in 2..=6 {
            assert_eq!(mixed_spec_draft_count(true, b, 512, 6, 6, 2048, 3, None, true, true), 3);
        }
        for b in 7..=8 {
            assert_eq!(mixed_spec_draft_count(true, b, 512, 12, 12, 2048, 3, None, true, true), 2);
        }
        for b in 9..=12 {
            assert_eq!(mixed_spec_draft_count(true, b, 512, 12, 12, 2048, 3, None, true, true), 1);
        }
        for b in 13..=16 {
            assert_eq!(mixed_spec_draft_count(true, b, 512, 16, 16, 2048, 3, None, true, true), 1);
        }
        for b in 17..=24 {
            assert_eq!(mixed_spec_draft_count(true, b, 512, 24, 24, 2048, 3, None, true, true), 1);
        }
        // Env override further caps drafts.
        assert_eq!(mixed_spec_draft_count(true, 4, 512, 6, 6, 2048, 3, Some(1), true, true), 1);
        assert_eq!(mixed_spec_draft_count(true, 4, 512, 6, 6, 2048, 3, Some(0), true, true), 0);

        // Row ceiling gracefully steps down drafts, then falls back to 0 when P + B*2 > max_exec_rows.
        // B=4, max_exec_rows=2048: n=3 -> 16 rows, n=2 -> 12 rows, n=1 -> 8 rows.
        assert_eq!(mixed_spec_draft_count(true, 4, 2032, 6, 6, 2048, 3, None, true, true), 3);
        assert_eq!(mixed_spec_draft_count(true, 4, 2036, 6, 6, 2048, 3, None, true, true), 2);
        assert_eq!(mixed_spec_draft_count(true, 4, 2040, 6, 6, 2048, 3, None, true, true), 1);
        assert_eq!(mixed_spec_draft_count(true, 4, 2041, 6, 6, 2048, 3, None, true, true), 0);
    }

    #[test]
    fn eviction_victim_score_protects_hot_large_conversations() {
        let tiny_old = Qwen4PeerRuntime::eviction_victim_score(796, 1200, 0, true);
        let tiny_new = Qwen4PeerRuntime::eviction_victim_score(1247, 30, 0, true);
        let stale_mid = Qwen4PeerRuntime::eviction_victim_score(30_000, 900, 0, true);
        let warm_small = Qwen4PeerRuntime::eviction_victim_score(16_000, 240, 0, true);
        let hot_huge = Qwen4PeerRuntime::eviction_victim_score(150_000, 5, 0, true);
        // Oldest tiny slot evicted first, then newer tiny, then stale large, then older small active,
        // and hot 150K conversation protected last.
        assert!(tiny_old < tiny_new);
        assert!(tiny_new < stale_mid);
        assert!(stale_mid < warm_small);
        assert!(warm_small < hot_huge);
    }

    #[test]
    fn prefill_reply_guard_wakes_submitter_on_leader_panic() {
        let reply = Arc::new((
            std::sync::atomic::AtomicBool::new(false),
            std::sync::Mutex::new(None),
        ));
        let req = Qwen4PrefillChunkReq {
            slot_ptr: std::ptr::null_mut(),
            tokens_ptr: std::ptr::null(),
            tokens_len: 0,
            passes: 1,
            is_background: false,
            reply: Arc::clone(&reply),
        };
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = PrefillReplyGuard(Some(req));
            panic!("simulated leader panic during piggyback");
        }));
        assert!(panic_res.is_err());

        assert!(reply.0.load(std::sync::atomic::Ordering::Acquire));
        let guard = reply.1.lock().unwrap();
        let res = guard.as_ref().expect("guard Drop must populate prefill reply");
        assert!(res.is_err());
        assert!(res.as_ref().unwrap_err().contains("panicked"));
    }

}

fn parse_bg_bypass_limit(raw: Option<&str>) -> u32 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    match s.parse::<u32>() {
        Ok(v) => v,
        Err(_) => {
            tracing::warn!(
                raw = %s,
                "invalid BARBATOS_QWEN4_BG_BYPASS_LIMIT; keeping disabled (0)"
            );
            0
        }
    }
}

fn due_background_index(mut rows: impl Iterator<Item = (bool, u32)>, limit: u32) -> Option<usize> {
    if limit == 0 {
        return None;
    }
    rows.position(|(background, bypasses)| background && bypasses >= limit)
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

/// Default max interactive batch width at which background lanes are deferred (`K=3..4` low-B
/// regime). Above 8 interactive lanes (`K=2` or non-spec), deferring background lanes wastes extra
/// forward passes without improving per-user interactive throughput.
const DEFAULT_BG_DEFER_MAX_B: usize = 8;

fn parse_bg_defer_max_b(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.min(crate::qwen4::QWEN4_MAX_BATCH_DECODE_64))
        .unwrap_or(DEFAULT_BG_DEFER_MAX_B)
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
        } else if let Some(index) = due_background_index(
            queue.iter().map(|r| (r.is_background, r.bypasses)),
            bypass_limit,
        ) {
            queue.make_contiguous()[..=index].rotate_right(1);
            promoted_due_bg = true;
        }
    } else if let Some(index) = due_background_index(
        queue.iter().map(|r| (r.is_background, r.bypasses)),
        bypass_limit,
    ) {
        // Preserve relative order of every other request.
        queue.make_contiguous()[..=index].rotate_right(1);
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
    } else if interactive_head {
        (1 + interactive_compatible) <= bg_defer_cap
    } else if promoted_due_bg && interactive_compatible > 0 {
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
    if bypass_limit > 0 && (interactive_head || defer_bg) {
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

    fn mk_req(id: usize, is_background: bool, passes: usize, max_drafts: usize, bypasses: u32) -> Qwen4BatchReq {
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
            reply: Arc::new((
                std::sync::atomic::AtomicBool::new(false),
                std::sync::Mutex::new(None),
            )),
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

        let rows = [(false, 0), (false, 0), (true, 0), (false, 0), (false, 0), (true, 1)];
        assert_eq!(due_background_index(rows.into_iter(), 1), Some(5));
        assert_eq!(due_background_index(rows.into_iter(), 99), None);
        let burst = [(false, 90), (true, 3), (true, 7)];
        assert_eq!(due_background_index(burst.into_iter(), 3), Some(1));
        assert_eq!(due_background_index(burst.into_iter(), 0), None);
        assert_eq!(due_background_index(std::iter::empty(), 1), None);
        for age in 0..=3 {
            let queue = [(false, 0), (true, age)];
            assert_eq!(due_background_index(queue.into_iter(), 3), (age == 3).then_some(1));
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
        let mut q2 = VecDeque::from([
            mk_req(10, false, 1, 3, 0),
            mk_req(20, true, 1, 3, 0),
        ]);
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
        assert_eq!(ids, vec![1, 2, 100], "only the single due background request should join interactive batch");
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
        assert_eq!(b.iter().map(|r| r.token).collect::<Vec<_>>(), vec![10, 20, 30]);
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
        assert_eq!(b1.iter().map(|r| r.token).collect::<Vec<_>>(), vec![1, 3, 4]);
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
        assert_eq!(b3.iter().map(|r| r.token).collect::<Vec<_>>(), vec![2], "zero-draft lane must be served after 2 bypasses");
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].token, 6);

        // On a prefill-piggyback step (K=1 anyway), zero-draft and speculative lanes merge freely!
        let mut q_pf = VecDeque::from([
            mk_req(1, false, 1, 7, 0),
            mk_req(2, false, 1, 0, 0),
        ]);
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
            reply: Arc::new((
                std::sync::atomic::AtomicBool::new(false),
                std::sync::Mutex::new(None),
            )),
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
        ctrl.observe_step(1, effective_step_drafts(&truncated), &[truncated.n_committed], 9.0, false, None);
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
            reply: Arc::new((
                std::sync::atomic::AtomicBool::new(false),
                std::sync::Mutex::new(None),
            )),
        };
        let mut pq = VecDeque::from([mk_pf(true, 256), mk_pf(true, 256), mk_pf(true, 256)]);
        let (mut bg_cd, mut int_cd) = (0u32, 0u32);
        // With bg_stride=3: step 0 pops chunk 1, steps 1..=3 run pure DFlash2, step 4 pops chunk 2.
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_some());
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none());
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none());
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_none());
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, true, &mut bg_cd, &mut int_cd, 3, 1).is_some());
        // Background-only decode pops immediately with zero cooldown.
        assert!(pop_paced_piggyback_prefill(&mut pq, 1, false, &mut bg_cd, &mut int_cd, 3, 1).is_some());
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
            vec!["bg_stateless", "bg_new", "stateless_old", "stateless_new", "named_old"]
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
        assert_eq!(b.len(), 20, "C=16 interactive + 4 bg must batch together as B=20");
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
        assert_eq!(b_low.len(), 4, "B=4 interactive must still defer background lanes");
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
        assert_eq!(b.len(), 17, "B=17 > df2_max_batch must keep zero-draft lane in the same batch");
        assert!(q.is_empty());
    }
}
