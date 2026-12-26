use super::*;
use barbatos_cuda_sys::DeviceBuf;
use barbatos_loader::glimmer_tokenizer::{
    GLIMMER_EOT_TOKEN_ID, GLIMMER_MESSAGE_TOKEN_ID, GLIMMER_START_TOKEN_ID,
};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static SAVED: AtomicU64 = AtomicU64::new(0);
static RESTORED: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);
pub fn prompt_checkpoint_counts() -> (u64, u64, u64) {
    (
        SAVED.load(Relaxed),
        RESTORED.load(Relaxed),
        TOKENS.load(Relaxed),
    )
}

/// One saved sliding window. Its buffer is written once and then only read, so all slots whose
/// text is the same up to `pos` share it. The buffer is free again once no slot holds it.
#[derive(Clone, Debug)]
pub(super) struct Snapshot {
    pub(super) pos: usize,
    /// Names the buffer in the [`Store`]. Every copy of this counts as one holder.
    buf: Arc<u64>,
}

/// The snapshot a turn needs to continue the first `p` tokens of `s`, because the ring no longer
/// holds the window before them.
pub(super) fn needed(s: &GlimmerSlotRuntime, p: usize, w: usize, cap: usize) -> Option<&Snapshot> {
    let overwritten = cap > 0 && s.ring_start(cap) > p.saturating_sub(w);
    s.checkpoints.iter().find(|c| overwritten && c.pos == p)
}

pub(super) fn needs_restore(s: &GlimmerSlotRuntime, p: usize, w: usize, cap: usize) -> bool {
    needed(s, p, w, cap).is_some()
}

/// The last snapshot that a prompt with the first `shared` tokens of `s` can start from.
pub(super) fn latest(s: &GlimmerSlotRuntime, shared: usize) -> Option<usize> {
    s.checkpoints
        .iter()
        .map(|c| c.pos)
        .filter(|&p| p <= shared)
        .max()
}

/// The snapshots of `s` that also hold for a turn that continues its first `start` tokens.
pub(super) fn inherit(s: &GlimmerSlotRuntime, start: usize) -> Vec<Snapshot> {
    s.checkpoints
        .iter()
        .filter(|c| c.pos <= start)
        .cloned()
        .collect()
}

/// Copy from a finished chat instead of taking over its slot, when the turn would throw away
/// cache that may still be needed: the rest of a much longer chat that only starts the same, or
/// what followed this very prompt, when the same request comes again. The copy goes where a chat
/// without any match would go. Turns that continue from the ring are left alone.
pub(super) fn spare_donor(
    pool: &GlimmerSlotPool,
    prompt: &[i32],
    plan: GlimmerPrefixDecision,
    ring_slots: usize,
    w: usize,
    cap: usize,
) -> GlimmerPrefixDecision {
    let donor = &pool.slots[plan.slot];
    if !plan.zero_copy() || !needs_restore(donor, plan.start_pos, w, cap) {
        return plan;
    }
    let much_longer = donor.kv_len() / 2 > plan.start_pos;
    if !much_longer && common_prefix_len(&donor.kv_tokens(), prompt) < prompt.len() {
        return plan;
    }
    let slot = pool.slot_to_fill(ring_slots.min(pool.slots.len()));
    GlimmerPrefixDecision {
        slot: slot.unwrap_or(plan.slot),
        ..plan
    }
}

/// Checkpoint position for a prompt. Leaves the last token for fresh logits and,
/// when the ring still holds it, `tail` more tokens so a restored turn re-prefills
/// the whole drafter window. An unsynced slot would stop speculation for every chat.
pub(super) fn checkpoint_pos(len: usize, tail: usize, w: usize, cap: usize) -> usize {
    let tail = if tail + w + 1 <= cap { tail } else { 0 };
    len.saturating_sub(1 + tail)
}

/// Where to save a slot whose prompt was just read, if its ring holds the window before it.
pub(super) fn save_pos(s: &GlimmerSlotRuntime, tail: usize, w: usize, cap: usize) -> Option<usize> {
    let p = checkpoint_pos(s.prompt.len(), tail, w, cap);
    (p >= w && s.window_from <= p - w).then_some(p)
}

/// Where the last message ends that did not come from the model or a tool. Only those have a
/// header of one word: `<|start|>user<|message|>...<|eot|>`. The next turn of the chat repeats the
/// prompt up to here, but a client may leave out the reasoning and tool output that came after.
pub(super) fn turn_end(prompt: &[i32]) -> usize {
    const START: i32 = GLIMMER_START_TOKEN_ID as i32;
    const MESSAGE: i32 = GLIMMER_MESSAGE_TOKEN_ID as i32;
    const EOT: i32 = GLIMMER_EOT_TOKEN_ID as i32;
    let header = |t: &[i32]| t[0] == START && t[2] == MESSAGE;
    let Some(at) = prompt.windows(3).rposition(header) else {
        return 0;
    };
    let len = prompt[at..].iter().position(|&t| t == EOT);
    len.map_or(prompt.len(), |n| at + n + 1)
}

/// Where to save for the next turn of the chat, once the prompt is read up to `end`. `None` when
/// that is not reached yet, no longer in the ring, or covered by another checkpoint.
pub(super) fn turn_pos(
    s: &GlimmerSlotRuntime,
    end: usize,
    tail: usize,
    w: usize,
    cap: usize,
) -> Option<usize> {
    let p = checkpoint_pos(s.turn_at, tail, w, cap);
    let covered = checkpoint_pos(s.prompt.len(), tail, w, cap) <= s.turn_at
        || s.checkpoints
            .iter()
            .any(|c| c.pos >= p && c.pos <= s.turn_at);
    let held_from = s.window_from.max(end.saturating_sub(cap));
    (!covered && p >= w && p <= end && held_from <= p - w).then_some(p)
}

/// The checkpoint to keep when a slot can have only one: the one for the next turn. At the end of
/// a prompt the ring mostly does the same job, until a long answer follows.
fn best(s: &GlimmerSlotRuntime) -> Option<&Snapshot> {
    let mut for_turn = s.checkpoints.iter().rev().filter(|c| c.pos <= s.turn_at);
    for_turn.next().or(s.checkpoints.last())
}

/// The next position to save now that the prompt is read up to `end`, if any. Gives up other
/// checkpoints so that the slot has at most `max` with the new one.
pub(super) fn make_room(
    s: &mut GlimmerSlotRuntime,
    end: usize,
    max: usize,
    tail: usize,
    w: usize,
    cap: usize,
) -> Option<usize> {
    let p = match turn_pos(s, end, tail, w, cap) {
        Some(p) => p,
        None => {
            let p = save_pos(s, tail, w, cap).filter(|_| end == s.prompt.len())?;
            s.checkpoints.retain(|c| c.pos <= p);
            p
        }
    };
    let turn = checkpoint_pos(s.turn_at, tail, w, cap);
    let has_turn = best(s).is_some_and(|c| c.pos >= turn && c.pos <= s.turn_at);
    if s.checkpoints.iter().any(|c| c.pos == p) || (max <= 1 && has_turn && p > s.turn_at) {
        return None;
    }
    while s.checkpoints.len() >= max.max(1) {
        let i = least_useful(s, p, cap.saturating_sub(w));
        s.checkpoints.remove(i);
    }
    Some(p)
}

/// Which checkpoint to give up for one at `p`. Not the last one, nor the one for the next turn,
/// as long as there is another. Of the rest, the one worth least: the tokens it saves, times how
/// likely the next prompt first differs between it and the checkpoint after it. Chats change less
/// often further back, and the ring already covers the last `reach` tokens.
fn least_useful(s: &GlimmerSlotRuntime, p: usize, reach: usize) -> usize {
    let at = || s.checkpoints.iter().map(|c| c.pos).chain([p]);
    let last = at().max().unwrap_or(p);
    let turn = at().filter(|&q| q <= s.turn_at).max();
    let worth = |i: &usize| {
        let q = s.checkpoints[*i].pos;
        let before = at().filter(|&o| o < q).max().unwrap_or(0);
        let after = at().filter(|&o| o > q).min().unwrap_or(q);
        let saves = (q - before) as u64 * (after - q) as u64;
        let needed = q == last || Some(q) == turn;
        (needed, saves / (last - q + reach + 1) as u64)
    };
    (0..s.checkpoints.len()).min_by_key(worth).unwrap_or(0)
}

/// Let `s` hold the buffer `buf` as its checkpoint at `p`.
pub(super) fn add(s: &mut GlimmerSlotRuntime, p: usize, buf: Arc<u64>) {
    let i = s.checkpoints.partition_point(|c| c.pos < p);
    s.checkpoints.insert(i, Snapshot { pos: p, buf });
}

/// True when prefilling `start..len` rebuilds the full drafter window.
pub(super) fn drafter_recovers(len: usize, start: usize, tail: usize) -> bool {
    len.saturating_sub(start) >= tail
}

/// One window of K and V rows of every sliding-window layer.
pub(super) fn buffer_bytes(l: &GlimmerKvLayout) -> usize {
    l.n_swa * 2 * l.sliding_window * l.swa_tok_bytes as usize
}

/// Checkpoints per slot, as far as `BARBATOS_GLIMMER_PROMPT_CKPT_MIB` allows: one for the next
/// turn, one at the end of the prompt, and an older one for a chat that is edited further back.
const PER_SLOT: usize = 3;

/// Owns the snapshot buffers. A slot can only reach one through a [`Snapshot`] it holds. All
/// copies run on the executor stream, in order.
pub(super) struct Store<B = DeviceBuf> {
    /// Bytes that may still be allocated.
    remaining: usize,
    /// Size of one buffer.
    window_bytes: usize,
    max_slots: usize,
    buffers: Vec<(Arc<u64>, B)>,
    next_id: u64,
}

impl Store {
    pub(super) fn from_env(max_slots: usize, layout: &GlimmerKvLayout) -> Self {
        let mib: usize = if std::env::var("BARBATOS_GLIMMER_PROMPT_CKPT").as_deref() == Ok("1") {
            std::env::var("BARBATOS_GLIMMER_PROMPT_CKPT_MIB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2560)
        } else {
            0
        };
        let window_bytes = buffer_bytes(layout);
        Self::new(
            mib.checked_mul(1 << 20).unwrap_or(0),
            window_bytes,
            max_slots,
        )
    }

    /// A buffer for rows that come from elsewhere, and its address.
    pub(super) fn claim_addr(&mut self) -> Option<(Arc<u64>, u64)> {
        let (id, buf) = self.claim(|bytes| DeviceBuf::alloc(bytes).ok())?;
        Some((id, buf.device_addr()))
    }

    /// Address of the buffer of each checkpoint of `s`, in their order.
    pub(super) fn addrs(&self, s: &GlimmerSlotRuntime) -> Option<Vec<u64>> {
        let addr = |c| self.get(c).map(DeviceBuf::device_addr);
        s.checkpoints.iter().map(addr).collect()
    }

    /// Give `dst` the first `snapshot.pos` tokens of `src`, with the saved window.
    pub(super) fn restore(
        &self,
        kv: &GlimmerKvPoolGpu,
        snapshot: &Snapshot,
        src: usize,
        dst: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let p = snapshot.pos;
        let buf = self.get(snapshot);
        let buf = buf.ok_or_else(|| anyhow!("the checkpoint at {p} has no buffer"))?;
        if src != dst {
            kv.copy_prefix_from_slot(src, dst, p, stream)?;
        }
        transfer(kv, buf, dst, p, true, stream)?;
        stream.sync()?;
        RESTORED.fetch_add(1, Relaxed);
        TOKENS.fetch_add(p as u64, Relaxed);
        Ok(())
    }
}

impl<B> Store<B> {
    pub(super) fn new(bytes: usize, window_bytes: usize, max_slots: usize) -> Self {
        Self {
            remaining: bytes,
            window_bytes,
            max_slots,
            buffers: Vec::new(),
            next_id: 0,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.remaining > 0 || !self.buffers.is_empty()
    }

    /// Checkpoints per slot that fit in the memory for them when every slot is in use.
    pub(super) fn per_slot(&self) -> usize {
        let all = self.remaining / self.window_bytes.max(1) + self.buffers.len();
        (all / self.max_slots.max(1)).clamp(1, PER_SLOT)
    }

    /// A buffer that no slot holds, new if need be. `None` when the memory for them is used up.
    pub(super) fn claim(
        &mut self,
        alloc: impl FnOnce(usize) -> Option<B>,
    ) -> Option<(Arc<u64>, &B)> {
        let unused = |(id, _): &(Arc<u64>, B)| Arc::strong_count(id) == 1;
        let i = match self.buffers.iter().position(unused) {
            Some(i) => i,
            None => {
                self.remaining.checked_sub(self.window_bytes)?;
                let Some(buf) = alloc(self.window_bytes) else {
                    self.remaining = 0;
                    return None;
                };
                self.remaining -= self.window_bytes;
                self.next_id += 1;
                self.buffers.push((Arc::new(self.next_id), buf));
                self.buffers.len() - 1
            }
        };
        let (id, buf) = &self.buffers[i];
        Some((Arc::clone(id), buf))
    }

    pub(super) fn get(&self, snapshot: &Snapshot) -> Option<&B> {
        let mut all = self.buffers.iter();
        all.find(|(id, _)| Arc::ptr_eq(id, &snapshot.buf))
            .map(|(_, buf)| buf)
    }

    /// GPU memory that [`shed`](Self::shed) would give back.
    pub(super) fn spare_bytes(&self, slots: &[GlimmerSlotRuntime]) -> u64 {
        let stays = |id: &Arc<u64>| {
            let mut kept = slots.iter().filter_map(best);
            kept.any(|c| Arc::ptr_eq(&c.buf, id))
        };
        let spare = self.buffers.iter().filter(|(id, _)| !stays(id)).count();
        (spare * self.window_bytes) as u64
    }

    /// Memory is short: keep only the [`best`] checkpoint of each slot and free the other
    /// buffers, after `wait` for copies that still run. False when there was nothing to free.
    pub(super) fn shed(
        &mut self,
        slots: &mut [GlimmerSlotRuntime],
        wait: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        for s in slots {
            let keep = best(s).map(|c| c.pos);
            s.checkpoints.retain(|c| Some(c.pos) == keep);
        }
        let before = self.buffers.len();
        if self
            .buffers
            .iter()
            .any(|(id, _)| Arc::strong_count(id) == 1)
        {
            wait()?;
            self.buffers.retain(|(id, _)| Arc::strong_count(id) > 1);
        }
        let freed = before - self.buffers.len();
        self.remaining += freed * self.window_bytes;
        Ok(freed > 0)
    }
}

impl GlimmerExecutor {
    /// Save what is due now that the prompt in `slot` is read up to `end`.
    pub(super) fn save_checkpoints(&mut self, slot: usize, end: usize) -> Result<()> {
        let tail = self.dflash2.as_ref().map_or(0, |d| d.sliding_window());
        let (w, cap) = (self.kv_pool.layout.sliding_window, self.kv_pool.swa_cap);
        let s = &self.pool.slots[slot];
        if end < s.prompt.len() && turn_pos(s, end, tail, w, cap).is_none() {
            return Ok(());
        }
        // More than one per slot only from memory that no chat needs.
        let max = if self.has_spare(self.checkpoints.window_bytes as u64) {
            self.checkpoints.per_slot()
        } else {
            self.shed_checkpoints()?;
            1
        };
        // At most two are due: for the next turn, and at the end of the prompt.
        for _ in 0..2 {
            let s = &mut self.pool.slots[slot];
            let Some(p) = make_room(s, end, max, tail, w, cap) else {
                break;
            };
            let alloc = |bytes| DeviceBuf::alloc(bytes).ok();
            let Some((id, buf)) = self.checkpoints.claim(alloc) else {
                break;
            };
            transfer(&self.kv_pool, buf, slot, p, false, &self.stream)?;
            add(s, p, id);
            SAVED.fetch_add(1, Relaxed);
        }
        Ok(())
    }

    /// See [`Store::shed`].
    pub(super) fn shed_checkpoints(&mut self) -> Result<bool> {
        let wait = || Ok(self.stream.sync()?);
        self.checkpoints.shed(&mut self.pool.slots, wait)
    }
}

fn transfer(
    kv: &GlimmerKvPoolGpu,
    buf: &DeviceBuf,
    slot: usize,
    p: usize,
    restore: bool,
    stream: &CudaStream,
) -> Result<()> {
    let l = &kv.layout;
    let ranges = l.ring_ranges(p - l.sliding_window, l.sliding_window);
    let mut offset = 0;
    for side in [&kv.swa_k, &kv.swa_v] {
        for layer in 0..l.n_swa {
            for &(row, count) in &ranges {
                let base = layer as u64 * l.swa_layer_bytes
                    + slot as u64 * l.swa_slot_layer_bytes
                    + row as u64 * l.swa_tok_bytes;
                let bytes = count as u64 * l.swa_tok_bytes;
                anyhow::ensure!(
                    base + bytes <= side.bytes() as u64 && offset + bytes <= buf.bytes() as u64,
                    "checkpoint copy bounds"
                );
                let ring = side.device_addr() + base;
                let snapshot = buf.device_addr() + offset;
                let (dst, src) = if restore {
                    (ring, snapshot)
                } else {
                    (snapshot, ring)
                };
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        dst as *mut _,
                        src as *const _,
                        bytes as usize,
                        stream.raw(),
                    )
                })?;
                offset += bytes;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (GlimmerSlotPool, Vec<i32>) {
        let mut pool = GlimmerSlotPool::new(2, 32768);
        let q = vec![7; 12000];
        pool.admit_at(0, &q, GlimmerSamplingParams::greedy(), 8192, 0)
            .unwrap();
        let s = &mut pool.slots[0];
        s.pos = 20192;
        s.generated = vec![8; 8192];
        s.state = GlimmerSlotState::Finished;
        add(s, 11999, Arc::new(1));
        (pool, q)
    }
    fn plan(pool: &GlimmerSlotPool, q: &[i32]) -> GlimmerPrefixDecision {
        plan_prefix_admit_vision_df2(pool, q, None, true, None, None, 2048, 6144, 16).unwrap()
    }
    #[test]
    fn checkpoint_leaves_the_drafter_window() {
        let p = checkpoint_pos(12000, 2048, 2048, 6144);
        assert_eq!(p, 9951);
        // Still in the ring when prefill ends, and enough left to resync the drafter.
        assert!(12000 - 6144 <= p - 2048);
        assert!(drafter_recovers(12000, p, 2048));
        assert!(!drafter_recovers(p + 100, p, 2048));
        // A ring too small for the extra tail falls back to the prompt end.
        assert_eq!(checkpoint_pos(12000, 2048, 2048, 4096), 11999);
        assert_eq!(checkpoint_pos(100, 2048, 2048, 6144), 0);
    }
    #[test]
    fn the_turn_ends_with_the_last_message_that_is_not_the_models() {
        let (start, message, eot) = (200_022, 200_023, 200_008);
        let user = [start, 1, message, 50, 51, eot];
        // The header of the model and of a tool has more than one word.
        let model = [start, 2, 3, 4, message, 60, eot];
        assert_eq!(turn_end(&[]), 0);
        assert_eq!(turn_end(&model), 0);
        let mut chat = [&user[..], &model, &user].concat();
        let end = chat.len();
        assert_eq!(turn_end(&chat), end);
        chat.extend(model.iter().chain(&model));
        assert_eq!(turn_end(&chat), end);
        // Cut off inside the message.
        assert_eq!(turn_end(&chat[..end - 2]), end - 2);
    }
    #[test]
    fn a_full_slot_gives_up_what_saves_least() {
        let mut s = GlimmerSlotRuntime::new(0);
        s.turn_at = 50_000;
        for p in [40_000, 48_000, 60_000] {
            add(&mut s, p, Arc::new(1));
        }
        let left = |s: &GlimmerSlotRuntime, p| {
            let gone = least_useful(s, p, 4_096);
            let kept = s.checkpoints.iter().enumerate().filter(|(i, _)| *i != gone);
            kept.map(|(_, c)| c.pos).collect::<Vec<_>>()
        };
        // Tool rounds follow each other closely. The next turn needs 48,000.
        assert_eq!(left(&s, 61_000), [40_000, 48_000]);
        // Next user message: now 48,000 is only an older one, close to the one before it.
        s.turn_at = 70_000;
        assert_eq!(left(&s, 68_000), [40_000, 60_000]);
        // With room for one, nothing is too good to go.
        s.checkpoints.truncate(1);
        assert_eq!(left(&s, 68_000), [0; 0]);
    }
    #[test]
    fn a_buffer_is_free_again_when_no_slot_holds_it() {
        let mut store: Store<usize> = Store::new(25, 10, 1);
        assert_eq!(store.per_slot(), 2);
        let mut slots = [GlimmerSlotRuntime::new(0), GlimmerSlotRuntime::new(1)];
        for (slot, p) in [(0, 100), (0, 200)] {
            let (id, _) = store.claim(Some).expect("room");
            add(&mut slots[slot], p, id);
        }
        slots[1].checkpoints = inherit(&slots[0], 150);
        assert!(store.claim(Some).is_none(), "over the budget");
        slots[0].reset();
        // Slot 1 still holds the one at 100, so a new checkpoint gets the other buffer.
        let first = slots[1].checkpoints[0].clone();
        let (id, _) = store.claim(Some).expect("free again");
        assert!(!Arc::ptr_eq(&id, &first.buf));
        drop((id, first));
        assert_eq!(store.spare_bytes(&slots), 10);
        assert!(store.shed(&mut slots, || Ok(())).unwrap());
        assert_eq!((store.buffers.len(), store.remaining), (1, 15));
        assert!(!store.shed(&mut slots, || Ok(())).unwrap());
    }
    #[test]
    fn exact_retry_8192() {
        let (pool, q) = fixture();
        let d = plan(&pool, &q);
        assert!(d.zero_copy());
        assert_eq!(d.start_pos, 11999);
    }
    #[test]
    fn divergence() {
        let (pool, mut q) = fixture();
        q.extend([8, 9]);
        assert_eq!(plan(&pool, &q).start_pos, 11999);
        q[11998] = 4;
        assert_eq!(plan(&pool, &q).start_pos, 0);
    }
    #[test]
    fn eviction() {
        let (mut pool, q) = fixture();
        pool.slots[0].reset();
        assert!(pool.slots[0].checkpoints.is_empty());
        assert_eq!(plan(&pool, &q).start_pos, 0);
    }
    #[test]
    fn cross_slot() {
        let (mut pool, q) = fixture();
        pool.slots[0].state = GlimmerSlotState::Decode;
        let d = plan(&pool, &q);
        assert_eq!((d.slot, d.donor.unwrap().slot, d.start_pos), (1, 0, 11999));
    }
    #[test]
    fn off_without_snapshot() {
        let (mut pool, q) = fixture();
        pool.slots[0].checkpoints.clear();
        assert_eq!(plan(&pool, &q).start_pos, 0);
    }
    #[test]
    #[ignore = "requires idle CUDA GPU"]
    fn checkpoint_gpu_wrap() -> Result<()> {
        let stream = CudaStream::new()?;
        let mut geom = crate::glimmer::GlimmerGeometry::stock();
        geom.sliding_window = 8;
        let mut l = GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(1, 8192, 8))?;
        l.swa_cap = 16;
        l.swa_slot_layer_bytes = 16 * l.swa_tok_bytes;
        l.swa_layer_bytes = l.swa_slot_layer_bytes;
        l.swa_side_bytes = l.swa_layer_bytes * l.n_swa as u64;
        let mut kv = GlimmerKvPoolGpu::new(l, &stream)?;
        let n = kv.swa_k.bytes();
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let other: Vec<u8> = data.iter().map(|x| !x).collect();
        let zero = vec![0; n];
        kv.swa_k.copy_from_host_async(&data, &stream)?;
        kv.swa_v.copy_from_host_async(&other, &stream)?;
        let b = DeviceBuf::alloc(n)?;
        transfer(&kv, &b, 0, 19, false, &stream)?;
        kv.swa_k.copy_from_host_async(&zero, &stream)?;
        kv.swa_v.copy_from_host_async(&zero, &stream)?;
        transfer(&kv, &b, 0, 19, true, &stream)?;
        for (side, expected) in [(&kv.swa_k, data), (&kv.swa_v, other)] {
            let mut got = vec![0; n];
            side.copy_to_host_async(&mut got, &stream)?;
            stream.sync()?;
            for i in 0..n {
                let row = i / kv.layout.swa_tok_bytes as usize % 16;
                assert_eq!(got[i], if row < 3 || row >= 11 { expected[i] } else { 0 });
            }
        }
        Ok(())
    }
}
