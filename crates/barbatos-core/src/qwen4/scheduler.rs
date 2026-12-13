//! Continuous batching queue, speculative batch draft policy, turn priority accounting, and slot picking.

use std::sync::Arc;

use anyhow::Result;

use super::runtime::Qwen4PeerRuntime;
use super::spec_trait::SpecMethod;
use super::{Qwen4SamplingParams, Qwen4SlotStateGpu};


pub(super) struct Qwen4BatchReq {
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
        std::sync::Mutex<Option<Result<crate::qwen4::Qwen4SpecStepResult, String>>>,
        std::sync::Condvar,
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

pub(super) struct Qwen4BatchQueue {
    pub(super) leader_active: bool,
    pub(super) queue: std::collections::VecDeque<Qwen4BatchReq>,
}


impl Qwen4PeerRuntime {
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
        let spec_cap = df2_max_batch.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_B);
        if b_len > spec_cap {
            return 0;
        }
        if let Some(d) = env_override {
            return d.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_K - 1);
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
                    .clamp(1, self.num_chat_lanes().clamp(1, crate::qwen4::QWEN4_MAX_BATCH_DECODE));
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
                .clamp(1, crate::qwen4::QWEN4_MAX_BATCH_DECODE);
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
                    // When an interactive turn is at the head of the queue AND interactive count
                    // is within `df2_max_batch` (speculative regime), keep background turns out so
                    // interactive keeps small-batch DFlash2 speed. Once interactive turns already
                    // exceed `df2_max_batch` (K=1 non-speculative regime), merge background turns
                    // into the SAME batch to avoid splitting into two full weight passes!
                    let interactive_head = !first.is_background;
                    let interactive_queued = if interactive_head {
                        1 + st
                            .queue
                            .iter()
                            .filter(|r| !r.is_background && r.passes_override == key_passes)
                            .count()
                    } else {
                        0
                    };
                    let defer_bg = interactive_head && interactive_queued <= self.df2_max_batch;
                    let mut b = Vec::with_capacity(max_b);
                    b.push(first);
                    let mut i = 0usize;
                    while b.len() < max_b && i < st.queue.len() {
                        if st.queue[i].passes_override == key_passes {
                            if defer_bg && st.queue[i].is_background {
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
                        .map(|d| d.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_K - 1))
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
                let step_res: Result<Vec<crate::qwen4::Qwen4SpecStepResult>> = {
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
                        && b_len <= exec.df2_max_batch.min(crate::qwen4::QWEN4_BATCH_SPEC_MAX_B)
                        && allow_batch_spec
                        && min_drafts >= 1
                        && exec.spec_method == SpecMethod::Dflash2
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
                        && exec.has_active_drafter()
                        && (!batch_guard.0[0].is_background
                            || (self.decoding_turns.load(std::sync::atomic::Ordering::Relaxed) <= 1
                                && self.prefilling_turns.load(std::sync::atomic::Ordering::Relaxed) == 0))
                    {
                        let max_d = batch_guard.0[0]
                            .max_drafts
                            .min(exec.active_max_drafts())
                            .min(crate::QDF2_MAX_DRAFTS);
                        exec.speculative_step_sampled(
                            slot_refs[0],
                            toks[0],
                            max_d,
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

    /// bursts cannot monopolize all slots ahead of an incoming interactive chat turn.
    pub(super) fn pick_and_lock_slot(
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
        // True multi-turn conversation affinity with prefix-cache preservation:
        // 1) Exact `conv_snap` continuation (longest match) -> ~99% cache hit.
        // 2) Same-conversation fallback when a chat's history was edited/compacted (matches
        //    `prefix_snap` AND shares >=64 tokens beyond `prefix_snap` with `conv_snap`) ->
        //    reuses the chat's own slot so it hits `prefix_snap` without leaking slots.
        // 3) Empty slot (never evicting unrelated active chats), seeded from any warm sibling's
        //    matching `prefix_snap` via ~0.2 ms D2D memcpy so new chats skip cold system-prompt prefill.
        // 4) Background victim (preferring one with a matching `prefix_snap`).
        // 5) Smallest-context warm slot with a matching `prefix_snap`, else round-robin.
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
            let mut best_prefix_seed: Option<(usize, usize)> = None;
            let mut first_empty: Option<usize> = None;
            let mut first_bg_victim: Option<usize> = None;
            let mut best_bg_prefix_victim: Option<(usize, usize)> = None;
            let mut best_idle_prefix_victim: Option<(usize, usize)> = None;
            for i in 0..pool {
                let eligible = i >= bg_slot_start;
                if let Some(g) = self.slots[i].try_lock() {
                    if g.prefix_tokens.is_empty() {
                        if eligible && first_empty.is_none() {
                            first_empty = Some(i);
                        }
                        continue;
                    }
                    if eligible && g.is_background && first_bg_victim.is_none() {
                        first_bg_victim = Some(i);
                    }
                    if g.prefix_passes != 0 && g.prefix_passes != target_passes {
                        continue;
                    }
                    let prefix_hit_pos = g
                        .prefix_snap
                        .as_ref()
                        .filter(|ps| {
                            ps.pos > 0
                                && ps.passes == target_passes
                                && prompt_ids.len() > ps.pos
                                && prompt_ids[..ps.pos] == ps.tokens[..]
                        })
                        .map(|ps| ps.pos)
                        .unwrap_or(0);
                    if prefix_hit_pos > 0
                        && best_prefix_seed.map(|(_, p)| prefix_hit_pos > p).unwrap_or(true)
                    {
                        best_prefix_seed = Some((i, prefix_hit_pos));
                    }
                    if !eligible {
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
                    if prefix_hit_pos > 0 {
                        let conv_size = g.conv_snap.as_ref().map(|cs| cs.pos).unwrap_or(0);
                        if g.is_background {
                            if best_bg_prefix_victim
                                .map(|(_, sz)| conv_size < sz)
                                .unwrap_or(true)
                            {
                                best_bg_prefix_victim = Some((i, conv_size));
                            }
                        } else if best_idle_prefix_victim
                            .map(|(_, sz)| conv_size < sz)
                            .unwrap_or(true)
                        {
                            best_idle_prefix_victim = Some((i, conv_size));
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
                if let Some((idx, _)) = best_bg_prefix_victim {
                    if let Some(g) = self.slots[idx].try_lock() {
                        return (idx, g);
                    }
                }
                if let Some(idx) = first_bg_victim {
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
                    if let Some((idx, _)) = best_idle_prefix_victim {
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
                }
            }
        };
        if let Some((idx, mut dst, src)) = seed_pair {
            let exec = self.exec.lock();
            if let Err(e) = dst.clone_prefix_snap_from(&src, &exec.stream) {
                tracing::warn!(slot = idx, "failed to seed prefix_snap from sibling slot: {e:#}");
            }
            drop(exec);
            drop(src);
            return (idx, dst);
        }
        (fallback_idx, self.slots[fallback_idx].lock())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

}
