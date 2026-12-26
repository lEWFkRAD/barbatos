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
    /// The checkpoints, each with the ring it was saved from.
    saved: checkpoint::Store<std::cell::RefCell<[u64; CAP]>>,
    random: u64,
    /// Also do what only happens now and then: memory runs short, the drafter needs more rows.
    chaos: bool,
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
}

impl Engine {
    fn new(random: u64, per_slot: usize, chaos: bool) -> Self {
        let empty = Cache {
            global: Vec::new(),
            ring: [0; CAP],
        };
        Self {
            pool: GlimmerSlotPool::new(SLOTS, 8192),
            caches: vec![empty; SLOTS],
            saved: checkpoint::Store::new(per_slot * SLOTS, 1, SLOTS),
            random,
            chaos,
            seen: Default::default(),
        }
    }

    fn rarely(&mut self, n: usize) -> bool {
        self.chaos && self.below(n) == 0
    }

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
        // A user message, so that the turn has a place to save for the next one.
        if self.below(3) == 0 {
            prompt.extend([200_022, 1, 200_023, 5, 200_008]);
        }
        for _ in 0..=self.below(120) {
            prompt.push(self.token());
        }
        prompt
    }

    /// The same steps as in `GlimmerExecutor::admit_with_vision`.
    fn admit(&mut self, prompt: &[i32], max_new: usize) -> (usize, usize) {
        let min = GLIMMER_MIN_PREFIX_REUSE;
        let plan = plan_prefix_admit(&self.pool, prompt, false, true, None, WINDOW, CAP, min);
        let mut plan = plan.unwrap();
        if !self.rarely(4) {
            plan = checkpoint::spare_donor(&self.pool, prompt, plan, 0, WINDOW, CAP);
        }
        let snapshot = plan.donor.and_then(|m| {
            checkpoint::needed(&self.pool.slots[m.slot], plan.start_pos, WINDOW, CAP).cloned()
        });
        // Memory may run short at any time, also between the plan and the copy.
        if self.rarely(40) {
            self.shed();
        }
        let (slot, mut start) = (plan.slot, plan.start_pos);
        let mut window_from = 0;
        let mut kept = Vec::new();
        let mut cache = self.caches[slot].clone();
        cache.global.clear();
        if let Some(m) = plan.donor {
            let ring_start = self.pool.slots[m.slot].ring_start(CAP);
            let restore = snapshot.is_some();
            if !restore && self.rarely(3) {
                let len = prompt.len();
                if let Some(back) = df2_tail_recovery_start(len, start, ring_start, WINDOW, WINDOW)
                {
                    start = back;
                    self.saw("moved back for the drafter");
                }
            }
            window_from = self.pool.window_from(m.slot, slot, start, WINDOW, CAP);
            kept = checkpoint::inherit(&self.pool.slots[m.slot], start);
            let donor = &self.caches[m.slot];
            let rows = match &snapshot {
                Some(s) => *self.saved.get(s).expect("a buffer").borrow(),
                None => donor.ring,
            };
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
        self.pool.slots[slot].checkpoints = kept;
        (slot, start)
    }

    /// One whole turn. Returns its slot and how many prompt tokens it had to read.
    fn turn(&mut self, prompt: &[i32], answer: usize) -> (usize, usize) {
        let (slot, start) = self.admit(prompt, answer);
        while self.pool.slots[slot].is_active() {
            self.step();
        }
        (slot, prompt.len() - start)
    }

    fn text(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| self.token()).collect()
    }

    /// A long chat whose last user message is followed by `hops` tool calls that return `result`
    /// tokens each. Returns the chat up to the end of that message, and all of it.
    fn chat_with_tools(&mut self, hops: usize, result: usize) -> (Vec<i32>, Vec<i32>) {
        let mut chat = self.text(600);
        chat.extend([200_022, 1, 200_023, 5, 200_008]);
        let asked = chat.clone();
        for _ in 0..hops {
            let (slot, _) = self.turn(&chat, 20);
            chat.extend(&self.pool.slots[slot].generated);
            chat.extend(self.text(result));
        }
        self.turn(&chat, 20);
        (asked, chat)
    }

    fn shed(&mut self) {
        let spare = self.saved.spare_bytes(&self.pool.slots);
        let freed = self.saved.shed(&mut self.pool.slots, || Ok(())).unwrap();
        assert!(freed || spare == 0);
        assert!(self.pool.slots.iter().all(|s| s.checkpoints.len() <= 1));
        self.saw("made room");
    }

    /// The same steps as in `GlimmerExecutor::save_checkpoints`.
    fn save(&mut self, slot: usize, end: usize) {
        let max = self.saved.per_slot();
        for _ in 0..2 {
            let s = &mut self.pool.slots[slot];
            let Some(p) = checkpoint::make_room(s, end, max, WINDOW, WINDOW, CAP) else {
                break;
            };
            let empty = |_| Some(std::cell::RefCell::new([0; CAP]));
            let (id, buf) = self.saved.claim(empty).expect("within the budget");
            *buf.borrow_mut() = self.caches[slot].ring;
            checkpoint::add(s, p, id);
            assert!(s.checkpoints.len() <= max);
            self.check(slot, p);
            self.saw(if end < self.pool.slots[slot].prompt.len() {
                "saved for the next turn"
            } else {
                "saved"
            });
        }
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
        for (i, row) in batch.rows.iter().enumerate() {
            let last = batch.rows.get(i + 1).is_none_or(|r| r.slot != row.slot);
            if last && self.pool.slots[row.slot].needs_prefill() {
                self.save(row.slot, row.pos as usize + 1);
            }
        }
        let stop = GlimmerStopConfig {
            eos: 200_001,
            eom: 200_007,
            extra_stops: Vec::new(),
        };
        commit_step(&mut self.pool.slots, &batch, &sampled, &stop, 8192).unwrap();
        // Draft tokens that the model rejected leave their rows behind.
        for slot in batch.rows.iter().filter(|r| r.sample).map(|r| r.slot) {
            if self.rarely(4) {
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
        // Room for one to four checkpoints per slot.
        let mut engine = Engine::new(seed, seed as usize, true);
        for _ in 0..16_000 {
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
            seen.len() == 9 && seen.values().all(|&n| n > 20),
            "{seen:?}"
        );
    }
}

#[test]
fn a_turn_after_tool_calls_starts_near_the_last_user_message() {
    for (hops, result) in (1..=6).flat_map(|h| [(h, 10), (h, 60), (h, 900)]) {
        // The client may keep the reasoning before the first call, or not. It never sees the
        // calls that ran inside the engine, nor their results.
        for (reasoning, short) in [(0, false), (12, false), (0, true), (12, true)] {
            let mut engine = Engine::new(1, 3, false);
            let (asked, chat) = engine.chat_with_tools(hops, result);
            if short {
                engine.shed();
            }
            let same = asked.len() + reasoning;
            let next = [chat[..same].to_vec(), engine.text(40)].concat();
            let (_, read) = engine.turn(&next, 5);
            // The new text, and at most one window that the drafter needs before the message.
            let most = reasoning + 40 + WINDOW + 1;
            let case = format!("{hops} calls, {result} tokens, {reasoning} kept, {short}");
            assert!(read <= most, "{case}: read {read} of {}", next.len());
        }
    }
}

#[test]
fn with_room_for_one_checkpoint_the_next_turn_gets_it() {
    let mut engine = Engine::new(4, 1, false);
    let (asked, _) = engine.chat_with_tools(4, 300);
    let next = [asked, engine.text(40)].concat();
    assert_eq!(engine.turn(&next, 5).1, 40 + WINDOW + 1);
}

#[test]
fn the_same_request_again_keeps_what_followed_it() {
    let mut engine = Engine::new(2, 3, false);
    // Other chats, used longer ago.
    for _ in 1..SLOTS {
        let other = engine.text(300);
        engine.turn(&other, 5);
    }
    let (asked, chat) = engine.chat_with_tools(5, 60);
    let slot = engine.turn(&chat, 5).0;
    let (copy, read) = engine.turn(&asked, 20);
    assert_ne!(copy, slot, "took over the only copy of the chat");
    assert_eq!(read, WINDOW + 1);
    assert_eq!(engine.turn(&chat, 5), (slot, 1));

    // The same goes for a chat that only starts like a much longer one.
    let side = [chat[..300].to_vec(), engine.text(200)].concat();
    let _ = engine.turn(&side, 5);
    assert_eq!(engine.turn(&chat, 5), (slot, 1));
}

#[test]
fn old_checkpoints_go_first_when_memory_runs_short() {
    let mut engine = Engine::new(3, 3, false);
    let (asked, _) = engine.chat_with_tools(5, 60);
    let held = |e: &Engine| -> usize { e.pool.slots.iter().map(|s| s.checkpoints.len()).sum() };
    assert!(held(&engine) > 1);
    engine.shed();
    // What stays is the one for the next turn.
    assert_eq!(held(&engine), 1);
    assert_eq!(engine.saved.spare_bytes(&engine.pool.slots), 0);
    let slot = engine.pool.slots.iter().find(|s| !s.checkpoints.is_empty());
    let kept = checkpoint::latest(slot.unwrap(), usize::MAX);
    assert_eq!(kept, Some(asked.len() - 1 - WINDOW));
    // Later there is room again.
    engine.chat_with_tools(5, 60);
    assert!(held(&engine) > 2);
}
