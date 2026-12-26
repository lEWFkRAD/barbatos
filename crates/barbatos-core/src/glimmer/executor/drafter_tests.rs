//! Which rows the drafter rings hold, and when chats draft. No GPU: numbers stand for the rows.

use super::*;

const SLOTS: usize = 9;
/// Slots with a drafter ring. The last two have none.
const RINGS: usize = 7;
/// More running chats than this do not draft.
const MAX_B: usize = 3;
const WINDOW: usize = 64;
const RING: usize = 128;
const SWA_CAP: usize = 192;
const MAX_CTX: usize = 4096;

const STOP: GlimmerStopConfig = GlimmerStopConfig {
    eos: 200_001,
    eom: 200_007,
    extra_stops: Vec::new(),
};

/// Plays chats on the real planner, with the drafter rings of `GlimmerDflash2Runtime`.
struct Drafter {
    pool: GlimmerSlotPool,
    /// The text of each slot. Each number stands for a token and all the text before it.
    text: Vec<Vec<u64>>,
    /// The same numbers in the drafter rings, or 0 for a cleared row.
    rings: Vec<[u64; RING]>,
    committed: Vec<usize>,
    synced: Vec<bool>,
    interleave: Interleave,
    random: u64,
    /// How often each thing came up.
    seen: std::collections::BTreeMap<&'static str, usize>,
}

impl Drafter {
    fn new(random: u64) -> Self {
        Self {
            pool: GlimmerSlotPool::new(SLOTS, MAX_CTX),
            text: vec![Vec::new(); SLOTS],
            rings: vec![[0; RING]; RINGS],
            committed: vec![0; RINGS],
            synced: vec![true; SLOTS],
            interleave: Interleave {
                steps: 2,
                chunk: 48,
                ..Default::default()
            },
            random,
            seen: Default::default(),
        }
    }

    fn below(&mut self, n: usize) -> usize {
        self.random = self.random.wrapping_mul(0x5851_f42d_4c95_7f2d) + 1;
        (self.random >> 33) as usize % n
    }

    fn token(&mut self) -> i32 {
        self.below(150_000) as i32
    }

    fn tokens(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| self.token()).collect()
    }

    fn saw(&mut self, what: &'static str) {
        *self.seen.entry(what).or_default() += 1;
    }

    /// The same steps as in `GlimmerExecutor::admit_with_vision_and_overlay`.
    fn admit(&mut self, prompt: &[i32], max_new: usize, overlay: u64) -> usize {
        let state = Some((&self.committed[..], RING, WINDOW));
        let (rings, min) = (Some(RINGS), GLIMMER_MIN_PREFIX_REUSE);
        let plan = plan_prefix_admit_vision_df2_overlay(
            &self.pool, prompt, None, true, rings, state, WINDOW, SWA_CAP, min, overlay,
        )
        .unwrap();
        let (slot, mut start) = (plan.slot, plan.start_pos);
        let drafts = slot < RINGS && overlay == 0;
        let mut synced = false;
        let mut window_from = 0;
        let mut text = Vec::new();
        if let Some(m) = plan.donor {
            let donor_ring_start = self.pool.slots[m.slot].ring_start(SWA_CAP);
            if drafts {
                if m.slot < RINGS
                    && df2_ring_intact(self.committed[m.slot], m.matched_len, RING, WINDOW)
                {
                    self.rings[slot] = self.rings[m.slot];
                    self.committed[slot] = m.matched_len;
                    synced = true;
                    self.saw("took over a ring");
                } else {
                    let back = df2_tail_recovery_start(
                        prompt.len(),
                        m.matched_len,
                        donor_ring_start,
                        WINDOW,
                        WINDOW,
                    );
                    start = back.unwrap_or(start);
                    self.rings[slot] = [0; RING];
                    self.committed[slot] = start;
                    synced = true;
                    self.saw(match back {
                        Some(_) => "moved back for the drafter",
                        None => "started with an empty ring",
                    });
                }
            }
            window_from = self.pool.window_from(m.slot, slot, start, WINDOW, SWA_CAP);
            text = self.text[m.slot][..start].to_vec();
        } else if drafts {
            self.rings[slot] = [0; RING];
            self.committed[slot] = 0;
            synced = true;
        }
        self.text[slot] = text;
        let greedy = GlimmerSamplingParams::greedy();
        self.pool
            .admit_at_with_vision_and_overlay(
                slot, prompt, greedy, max_new, start, None, overlay, None,
            )
            .unwrap();
        self.pool.slots[slot].window_from = window_from;
        self.synced[slot] = synced;
        slot
    }

    /// The same steps as in `GlimmerExecutor::cancel`.
    fn cancel(&mut self, slot: usize) {
        let reading = self.pool.slots[slot].needs_prefill();
        self.pool.finish(slot, GlimmerStopReason::Cancelled);
        if reading && slot < RINGS {
            self.committed[slot] = 0;
        }
        self.saw(if reading {
            "cancelled reading"
        } else {
            "cancelled writing"
        });
    }

    /// What the server does after a step that failed.
    fn release_all(&mut self) {
        for slot in 0..SLOTS {
            if self.pool.slots[slot].is_active() {
                self.pool.release(slot);
                self.synced[slot] = true;
                if slot < RINGS {
                    self.committed[slot] = 0;
                }
            }
        }
        self.saw("failed step");
    }

    fn read(&mut self, slot: usize, pos: usize, token: i32) {
        let text = &mut self.text[slot];
        text.truncate(pos);
        assert_eq!(text.len(), pos, "slot {slot} skips a position");
        let before = text.last().copied().unwrap_or(0);
        text.push((before ^ token as u64).wrapping_mul(0x0100_0000_01b3) + 1);
    }

    fn write_rings(&mut self, slot: usize, from: usize, to: usize) {
        for pos in from..to {
            self.rings[slot][pos % RING] = self.text[slot][pos];
        }
        self.committed[slot] = to;
    }

    /// Every row that a draft at the slot's position would read is the slot's own or cleared.
    fn check(&mut self, slot: usize) {
        let end = self.pool.slots[slot].pos as usize;
        assert_eq!(self.committed[slot], end, "slot {slot}: wrong position");
        for pos in (end + 1).saturating_sub(WINDOW)..end {
            let row = self.rings[slot][pos % RING];
            let own = row == 0 || row == self.text[slot][pos];
            assert!(own, "slot {slot} at {end} reads row {pos} of another text");
        }
    }

    fn lens(&self) -> Vec<usize> {
        (0..SLOTS)
            .map(|s| {
                if self.synced[s] {
                    self.committed.get(s).map_or(0, |&n| n)
                } else {
                    usize::MAX
                }
            })
            .collect()
    }

    /// One engine step. Returns whether it drafted.
    fn step(&mut self, fails: bool) -> bool {
        let (rows, lens) = (256, self.lens());
        let plan = self
            .interleave
            .speculate(
                &self.pool.slots,
                &lens,
                MAX_CTX,
                rows,
                MAX_B,
                15,
                1.0,
                RINGS,
            )
            .or_else(|| {
                let slots = &self.pool.slots;
                can_speculate_batch(true, slots, &lens, MAX_CTX, rows, MAX_B, 15, 1.0, RINGS)
            });
        let active = self.pool.slots.iter().filter(|s| s.is_active());
        let must_draft = plan.is_none()
            && (1..=MAX_B).contains(&self.pool.stats().active)
            && active.into_iter().all(|s| {
                s.state == GlimmerSlotState::Decode
                    && s.overlay_id == 0
                    && s.slot_id < RINGS
                    && s.max_new_tokens - s.generated.len() >= 2
            });
        assert!(!must_draft, "chats that could draft do not");
        if let Some(plan) = plan {
            for (&slot, &pos) in plan.slots.iter().zip(&plan.positions) {
                self.check(slot);
                let drafts = self.tokens(plan.draft_k);
                let mut verified = self.tokens(plan.draft_k + 1);
                let good = self.below(plan.draft_k + 1);
                verified[..good].copy_from_slice(&drafts[..good]);
                let anchor = self.pool.slots[slot].next_token;
                let state = &mut self.pool.slots[slot];
                let done =
                    apply_speculative_verdict(state, pos, &drafts, &verified, &STOP, MAX_CTX)
                        .unwrap();
                for (i, &token) in [&[anchor], &drafts[..]].concat()[..done.n_commit]
                    .iter()
                    .enumerate()
                {
                    self.read(slot, pos as usize + i, token);
                }
                self.write_rings(slot, pos as usize, pos as usize + done.n_commit);
            }
            self.saw("drafted");
            return true;
        }
        let headroom = SWA_CAP - WINDOW;
        let batch = self
            .interleave
            .normal(&self.pool.slots, rows, 128, MAX_CTX, headroom)
            .unwrap_or_else(|| self.pool.plan_with_max_chunk(rows, 128, headroom));
        if batch.is_empty() {
            return false;
        }
        for row in &batch.rows {
            self.read(row.slot, row.pos as usize, row.token);
        }
        let any_ring = batch.rows.iter().any(|r| r.slot < RINGS);
        if should_commit_dflash2_taps_for_batch(true, any_ring, batch.overlay_id) {
            let commits = plan_tap_commits(
                &batch,
                &self.pool.slots,
                &self.committed,
                RING,
                &mut self.synced,
            );
            for c in commits {
                assert_eq!(batch.rows[c.row0].slot, c.slot);
                assert_eq!(batch.rows[c.row0].pos as usize, c.pos);
                self.write_rings(c.slot, c.pos + c.skip, c.pos + c.skip + c.rows);
            }
        } else {
            for row in &batch.rows {
                self.synced[row.slot] = false;
            }
        }
        if fails {
            self.release_all();
            return false;
        }
        let sampled = self.tokens(batch.n_sample());
        commit_step(&mut self.pool.slots, &batch, &sampled, &STOP, MAX_CTX).unwrap();
        for slot in 0..RINGS {
            if self.synced[slot] && self.pool.slots[slot].state == GlimmerSlotState::Decode {
                self.check(slot);
            }
        }
        if self.pool.stats().active > MAX_B {
            self.saw("plain step above the cap");
        }
        false
    }
}

#[test]
fn drafting_resumes_when_the_extra_chats_are_gone() {
    let mut e = Drafter::new(1);
    let prompt = e.tokens(100);
    let long = e.admit(&prompt, 2000, 0);
    e.step(false);
    assert!(e.step(false), "one chat drafts");
    let visitors: Vec<usize> = (0..MAX_B)
        .map(|_| {
            let prompt = e.tokens(20);
            e.admit(&prompt, 500, 0)
        })
        .collect();
    while e.pool.stats().prefill > 0 {
        e.step(false);
    }
    for _ in 0..5 {
        assert!(!e.step(false), "one chat too many");
    }
    e.cancel(visitors[0]);
    assert!(
        e.step(false),
        "the first step at the cap drafts, with every chat left"
    );
    let drafted =
        |e: &Drafter, slot: usize| e.synced[slot] && e.pool.slots[slot].generated.len() > 6;
    assert!(drafted(&e, long) && visitors[1..].iter().all(|&v| drafted(&e, v)));
}

#[test]
fn chats_that_start_together_above_the_cap_draft_later() {
    let mut e = Drafter::new(2);
    let slots: Vec<usize> = (0..MAX_B + 2)
        .map(|_| {
            let prompt = e.tokens(20);
            e.admit(&prompt, 500, 0)
        })
        .collect();
    assert!(!e.step(false), "one step reads all the prompts");
    assert_eq!(e.pool.stats().prefill, 0);
    e.cancel(slots[0]);
    e.cancel(slots[1]);
    assert!(e.step(false));
}

#[test]
fn a_chat_without_a_ring_never_drafts() {
    let mut e = Drafter::new(3);
    let slots: Vec<usize> = (0..SLOTS)
        .map(|_| {
            let prompt = e.tokens(20);
            e.admit(&prompt, 500, 0)
        })
        .collect();
    assert_eq!(slots[RINGS], RINGS);
    for _ in 0..5 {
        assert!(!e.step(false));
    }
    assert_eq!(e.synced, (0..SLOTS).map(|s| s < RINGS).collect::<Vec<_>>());
    for &slot in &slots[..SLOTS - 1] {
        e.cancel(slot);
    }
    for _ in 0..5 {
        assert!(!e.step(false), "only the chat without a ring is left");
    }
}

#[test]
fn a_turn_that_drops_the_end_of_the_old_chat_still_drafts() {
    // The drafter ring needs the last 64 rows before the shared part, the target 64 of its 192.
    // Dropping 80 tokens is too much for the first and not for the second.
    let mut e = Drafter::new(4);
    let old = e.tokens(2300);
    let slot = e.admit(&old, 1, 0);
    while e.pool.stats().active > 0 {
        e.step(false);
    }
    let prompt = [&old[..2220], &e.tokens(10)[..]].concat();
    assert_eq!(e.admit(&prompt, 100, 0), slot);
    assert_eq!(
        e.pool.slots[slot].pos, 2220,
        "the shared part is not read again"
    );
    assert_eq!(e.seen["started with an empty ring"], 1);
    assert!(!e.step(false), "reads the prompt");
    assert!(e.step(false), "and then drafts");
}

#[test]
fn a_ring_that_lost_its_place_is_left_alone() {
    let mut pool = GlimmerSlotPool::new(4, MAX_CTX);
    for slot in 0..4 {
        pool.admit_at(slot, &[7; 10], GlimmerSamplingParams::greedy(), 8, 0)
            .unwrap();
        pool.slots[slot].pos = 10;
        pool.slots[slot].prompt_cursor = 10;
        pool.slots[slot].state = GlimmerSlotState::Decode;
    }
    let batch = pool.plan_with_max_chunk(16, 16, 16);
    let mut synced = [true; 4];
    // In step, ahead after a step that was given up, behind, and without a ring.
    let commits = plan_tap_commits(&batch, &pool.slots, &[10, 14, 9], RING, &mut synced);
    let slots: Vec<_> = commits
        .iter()
        .map(|c| (c.slot, c.pos, c.rows, c.row0))
        .collect();
    assert_eq!(slots, [(0, 10, 1, 0), (1, 10, 1, 1)]);
    assert_eq!(synced, [true, true, false, false]);
}

#[test]
fn drafter_rings_only_hold_rows_of_their_own_chat() {
    for seed in 1..=4 {
        let mut e = Drafter::new(seed);
        let shared = e.tokens(2200);
        for _ in 0..6_000 {
            if e.below(12) == 0 && e.pool.free_slot().is_some() {
                // Continue an earlier chat from some point near its end, or start another one.
                let slot = e.below(SLOTS);
                let s = &e.pool.slots[slot];
                let mut prompt = [&s.prompt[..], &s.generated].concat();
                if prompt.is_empty() || e.below(3) == 0 {
                    prompt = shared[..[20, 2100, 2200][e.below(3)]].to_vec();
                }
                let drop = e.below(160).min(prompt.len());
                prompt.truncate((prompt.len() - drop).min(2600));
                let new = 1 + e.below(120);
                prompt.extend(e.tokens(new));
                let max_new = 1 + e.below(120);
                let overlay = u64::from(e.below(15) == 0);
                if overlay != 0 {
                    e.saw("LoRA turn");
                }
                e.admit(&prompt, max_new, overlay);
            }
            let slot = e.below(SLOTS);
            if e.below(60) == 0 && e.pool.slots[slot].is_active() {
                e.cancel(slot);
            }
            let fails = e.below(200) == 0;
            e.step(fails);
        }
        let seen = &e.seen;
        assert_eq!(seen.len(), 9, "{seen:?}");
    }
}
