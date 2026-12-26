use super::*;
use barbatos_cuda_sys::DeviceBuf;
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

pub(super) fn needs_restore(s: &GlimmerSlotRuntime, p: usize, w: usize, cap: usize) -> bool {
    s.checkpoint == Some(p) && cap > 0 && s.ring_start(cap) > p.saturating_sub(w)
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

/// True when prefilling `start..len` rebuilds the full drafter window.
pub(super) fn drafter_recovers(len: usize, start: usize, tail: usize) -> bool {
    len.saturating_sub(start) >= tail
}

/// One window of K and V rows of every sliding-window layer.
pub(super) fn buffer_bytes(l: &GlimmerKvLayout) -> usize {
    l.n_swa * 2 * l.sliding_window * l.swa_tok_bytes as usize
}

// Buffers stay allocated until executor teardown. Only the slot's resettable
// position grants access. All reuse and writes run on the executor stream.
pub(super) struct Store {
    remaining: usize,
    buffers: std::collections::HashMap<usize, DeviceBuf>,
}
impl Store {
    pub(super) fn new() -> Self {
        let mib: usize = if std::env::var("BARBATOS_GLIMMER_PROMPT_CKPT").as_deref() == Ok("1") {
            std::env::var("BARBATOS_GLIMMER_PROMPT_CKPT_MIB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2560)
        } else {
            0
        };
        Self {
            remaining: mib.checked_mul(1 << 20).unwrap_or(0),
            buffers: Default::default(),
        }
    }
    pub(super) fn enabled(&self) -> bool {
        self.remaining > 0 || !self.buffers.is_empty()
    }
    /// Whether `slot` has a buffer now.
    pub(super) fn reserve(&mut self, slot: usize, l: &GlimmerKvLayout) -> bool {
        let n = buffer_bytes(l);
        if let std::collections::hash_map::Entry::Vacant(x) = self.buffers.entry(slot) {
            if n > self.remaining {
                return false;
            }
            let Ok(b) = DeviceBuf::alloc(n) else {
                self.remaining = 0;
                return false;
            };
            self.remaining -= n;
            x.insert(b);
        }
        true
    }
    /// Address of each slot's buffer.
    pub(super) fn addrs(&self) -> std::collections::HashMap<usize, u64> {
        let addr = |(slot, b): (&usize, &DeviceBuf)| (*slot, b.device_addr());
        self.buffers.iter().map(addr).collect()
    }
    pub(super) fn save(
        &mut self,
        kv: &GlimmerKvPoolGpu,
        s: &mut GlimmerSlotRuntime,
        tail: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let l = &kv.layout;
        let Some(p) = save_pos(s, tail, l.sliding_window, l.swa_cap) else {
            return Ok(());
        };
        if !self.reserve(s.slot_id, l) {
            return Ok(());
        }
        transfer(kv, &self.buffers[&s.slot_id], s.slot_id, p, false, stream)?;
        s.checkpoint = Some(p);
        SAVED.fetch_add(1, Relaxed);
        Ok(())
    }
    pub(super) fn restore(
        &self,
        kv: &GlimmerKvPoolGpu,
        src: usize,
        dst: usize,
        p: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if src != dst {
            kv.copy_prefix_from_slot(src, dst, p, stream)?;
        }
        transfer(kv, &self.buffers[&src], dst, p, true, stream)?;
        stream.sync()?;
        RESTORED.fetch_add(1, Relaxed);
        TOKENS.fetch_add(p as u64, Relaxed);
        Ok(())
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
        s.checkpoint = Some(11999);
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
        assert_eq!(pool.slots[0].checkpoint, None);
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
        pool.slots[0].checkpoint = None;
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
                let row = i / 512 % 16;
                assert_eq!(got[i], if row < 3 || row >= 11 { expected[i] } else { 0 });
            }
        }
        Ok(())
    }
}
