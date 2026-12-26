//! What a turn may take over from another one's cache. No GPU: numbers stand for the KV.

use super::*;

#[test]
fn a_slot_does_not_lend_rows_it_never_wrote() {
    // The live engine answered wrongly here: a long chat, a second one that takes over its slot
    // after 6,100 shared tokens, and a third that shares only 3,900 with both.
    let text: Vec<i32> = (0..10_000).collect();
    let mut pool = GlimmerSlotPool::new(2, 32_768);
    let mut read = |shared: usize| {
        let prompt = [&text[..shared], &[-(shared as i32)]].concat();
        let min = GLIMMER_MIN_PREFIX_REUSE;
        let plan = plan_prefix_admit(&pool, &prompt, false, true, None, 2048, 6144, min).unwrap();
        let start = plan.start_pos;
        let from = plan
            .donor
            .map_or(0, |m| pool.window_from(m.slot, 0, start, 2048, 6144));
        let greedy = GlimmerSamplingParams::greedy();
        pool.admit_at(0, &prompt, greedy, 1, start).unwrap();
        pool.slots[0].window_from = from;
        pool.slots[0].pos = prompt.len() as i32;
        pool.finish(0, GlimmerStopReason::StopToken);
        start
    };
    assert_eq!(read(10_000), 0);
    assert_eq!(read(6_100), 6_100);
    assert_eq!(read(5_950), 5_950, "still in the ring");
    assert_eq!(read(3_900), 0, "overwritten by the long chat");
}

#[test]
fn a_turn_waits_only_for_a_prompt_it_can_then_copy() {
    let text: Vec<i32> = (0..20_000).collect();
    let prompt = |shared: usize, tail: i32| [&text[..shared], &[-tail]].concat();
    let greedy = GlimmerSamplingParams::greedy;
    let (window, cap, gain) = (2048, 6144, 2048);
    let mut pool = GlimmerSlotPool::new(4, 32_768);
    let waits = |pool: &GlimmerSlotPool, p: &[i32]| {
        pool.should_wait_for_shared_prefill(p, gain, window, cap)
    };

    // Nothing is being read: nothing to wait for.
    assert!(!waits(&pool, &prompt(10_000, 1)));

    // Slot 0 reads 10,000 shared tokens and a short tail of its own.
    pool.admit_at(0, &prompt(10_000, 1), greedy(), 8, 0)
        .unwrap();
    assert!(waits(&pool, &prompt(10_000, 2)), "same start, other ending");
    assert!(!waits(&pool, &prompt(1_000, 2)), "too little in common");
    assert!(!waits(&pool, &[7; 10_000]), "another prompt");

    // A slot that reads far past the shared part overwrites the window before it.
    let other: Vec<i32> = (100_000..120_000).collect();
    let longer = |shared: usize, tail: i32| [&other[..shared], &[-tail]].concat();
    pool.admit_at(1, &longer(18_000, 3), greedy(), 8, 0)
        .unwrap();
    assert!(
        !waits(&pool, &longer(12_000, 4)),
        "slot 1 will not hold 12,000"
    );
    assert!(
        waits(&pool, &longer(17_000, 4)),
        "slot 1 will still hold 17,000"
    );

    // Once slot 0 has read its prompt it lends the rows, so the turn starts.
    pool.slots[0].prompt_cursor = 10_001;
    pool.slots[0].pos = 10_001;
    pool.slots[0].state = GlimmerSlotState::Decode;
    let p = prompt(10_000, 2);
    assert!(!waits(&pool, &p));
    let min = GLIMMER_MIN_PREFIX_REUSE;
    let plan = plan_prefix_admit(&pool, &p, false, true, None, window, cap, min).unwrap();
    assert_eq!(
        (plan.donor.map(|m| m.slot), plan.start_pos),
        (Some(0), 10_000)
    );

    // A slot that stopped reading is not waited for.
    pool.finish(1, GlimmerStopReason::Cancelled);
    assert!(!waits(&pool, &longer(17_000, 4)));
}

const SLOTS: usize = 6;
const WINDOW: usize = 64;
const CAP: usize = 192;

/// Plays random chats on the real planner and checks every row that a turn reads.
struct Engine {
    pool: GlimmerSlotPool,
    caches: Vec<Cache>,
    random: u64,
    /// How often each way to reuse a cache came up.
    seen: std::collections::BTreeMap<&'static str, usize>,
}

/// One slot's KV. Each number stands for a token and all the text before it.
#[derive(Clone)]
struct Cache {
    /// The layers that keep every position.
    global: Vec<u64>,
    /// The sliding-window layers, which keep `CAP` rows.
    ring: [u64; CAP],
    /// The ring when the checkpoint was saved.
    saved: [u64; CAP],
}

impl Engine {
    fn below(&mut self, n: usize) -> usize {
        self.random = self.random.wrapping_mul(0x5851_f42d_4c95_7f2d) + 1;
        (self.random >> 33) as usize % n
    }

    fn token(&mut self) -> i32 {
        self.below(150_000) as i32
    }

    fn saw(&mut self, what: &'static str) {
        *self.seen.entry(what).or_default() += 1;
    }

    /// Continue an earlier chat from some point, or branch off from it.
    fn next_prompt(&mut self) -> Vec<i32> {
        let slot = self.below(SLOTS);
        let s = &self.pool.slots[slot];
        let (read, mut prompt) = (s.prompt.len(), [&s.prompt[..], &s.generated].concat());
        let keep = [read, prompt.len(), self.below(prompt.len() + 1)][self.below(3)];
        prompt.truncate(keep.min(700));
        for _ in 0..=self.below(120) {
            prompt.push(self.token());
        }
        prompt
    }

    /// The same steps as in `GlimmerExecutor::admit_with_vision`.
    fn admit(&mut self, prompt: &[i32], max_new: usize) {
        let min = GLIMMER_MIN_PREFIX_REUSE;
        let plan = plan_prefix_admit(&self.pool, prompt, false, true, None, WINDOW, CAP, min);
        let plan = plan.unwrap();
        let (slot, mut start) = (plan.slot, plan.start_pos);
        let mut window_from = 0;
        let mut cache = self.caches[slot].clone();
        cache.global.clear();
        if let Some(m) = plan.donor {
            let ring_start = self.pool.slots[m.slot].ring_start(CAP);
            let restore = checkpoint::needs_restore(&self.pool.slots[m.slot], start, WINDOW, CAP);
            if !restore && self.below(3) == 0 {
                let len = prompt.len();
                if let Some(back) = df2_tail_recovery_start(len, start, ring_start, WINDOW, WINDOW)
                {
                    start = back;
                    self.saw("moved back for the drafter");
                }
            }
            window_from = self.pool.window_from(m.slot, slot, start, WINDOW, CAP);
            let donor = &self.caches[m.slot];
            let rows = if restore { &donor.saved } else { &donor.ring };
            for pos in start.saturating_sub(WINDOW)..start {
                cache.ring[pos % CAP] = rows[pos % CAP];
            }
            cache.global.extend(&donor.global[..start]);
            self.saw(match (restore, m.slot == slot) {
                (true, _) => "restored",
                (false, true) => "stayed in its slot",
                (false, false) => "copied",
            });
        }
        self.caches[slot] = cache;
        let greedy = GlimmerSamplingParams::greedy();
        self.pool
            .admit_at(slot, prompt, greedy, max_new, start)
            .unwrap();
        self.pool.slots[slot].window_from = window_from;
    }

    fn check(&self, slot: usize, end: usize) {
        let cache = &self.caches[slot];
        for pos in end.saturating_sub(WINDOW)..end {
            let own = cache.ring[pos % CAP] == cache.global[pos];
            assert!(own, "slot {slot} at {end} reads row {pos} of another text");
        }
    }

    fn step(&mut self) {
        let batch = self.pool.plan_with_max_chunk(256, 48, CAP - WINDOW);
        let mut sampled = Vec::new();
        for row in &batch.rows {
            let (cache, pos) = (&mut self.caches[row.slot], row.pos as usize);
            cache.global.truncate(pos);
            let before = cache.global.last().copied().unwrap_or(0);
            let kv = (before ^ row.token as u64).wrapping_mul(0x0100_0000_01b3) + 1;
            cache.global.push(kv);
            cache.ring[pos % CAP] = kv;
            if row.sample {
                sampled.push(self.token());
            }
        }
        for (slot, s) in self
            .pool
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_active())
        {
            self.check(slot, s.pos as usize);
        }
        for slot in batch.rows.iter().filter(|r| r.sample).map(|r| r.slot) {
            let s = &mut self.pool.slots[slot];
            if s.needs_prefill() {
                s.checkpoint = checkpoint::save_pos(s, WINDOW, WINDOW, CAP);
                self.caches[slot].saved = self.caches[slot].ring;
                if let Some(end) = s.checkpoint {
                    self.check(slot, end);
                    self.saw("saved");
                }
            }
        }
        let stop = GlimmerStopConfig {
            eos: 200_001,
            eom: 200_007,
            extra_stops: Vec::new(),
        };
        commit_step(&mut self.pool.slots, &batch, &sampled, &stop, 4096).unwrap();
        // Draft tokens that the model rejected leave their rows behind.
        for slot in batch.rows.iter().filter(|r| r.sample).map(|r| r.slot) {
            if self.below(4) == 0 {
                let pos = self.pool.slots[slot].pos as usize;
                for row in pos..pos + DF2_MAX_DRAFT_K {
                    self.caches[slot].ring[row % CAP] = 0;
                }
            }
        }
    }
}

#[test]
fn turns_only_read_rows_that_hold_their_own_text() {
    for seed in 1..=4 {
        let empty = Cache {
            global: Vec::new(),
            ring: [0; CAP],
            saved: [0; CAP],
        };
        let mut engine = Engine {
            pool: GlimmerSlotPool::new(SLOTS, 4096),
            caches: vec![empty; SLOTS],
            random: seed,
            seen: Default::default(),
        };
        for _ in 0..12_000 {
            if engine.below(8) == 0 && engine.pool.free_slot().is_some() {
                let prompt = engine.next_prompt();
                let long = engine.below(5) == 0;
                let max_new = 1 + engine.below(if long { 400 } else { 30 });
                engine.admit(&prompt, max_new);
            }
            let slot = engine.below(SLOTS);
            if engine.below(20) == 0 && engine.pool.slots[slot].is_active() {
                let reading = engine.pool.slots[slot].needs_prefill();
                engine.pool.finish(slot, GlimmerStopReason::Cancelled);
                engine.saw(if reading {
                    "cancelled reading"
                } else {
                    "cancelled writing"
                });
            }
            engine.step();
        }
        let seen = &engine.seen;
        assert!(
            seen.len() == 7 && seen.values().all(|&n| n > 20),
            "{seen:?}"
        );
    }
}
