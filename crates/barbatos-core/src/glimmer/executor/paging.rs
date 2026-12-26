//! Global KV on demand (`BARBATOS_GLIMMER_PAGED_KV=1`).
//!
//! Every slot keeps its full address range, but memory is only mapped behind the tokens a chat
//! really has. Three rules keep a kernel from ever touching an address without memory:
//!
//! * A chat gets the pages for its whole prompt before it starts, so prefill never grows.
//! * Before each step, every running chat gets pages for the most tokens one step can write.
//! * Each step checks its rows against the mapped pages before anything is launched.
//!
//! Finished chats stay cached until memory runs short. Then all but one checkpoint of each slot
//! go first, and after that the chat used longest ago.

use super::*;
use barbatos_cuda_sys::CudaError;

/// GPU memory (MiB) that starting another chat must leave free. Running chats may use it to grow.
pub const GLIMMER_KV_MIN_FREE_ENV: &str = "BARBATOS_GLIMMER_KV_MIN_FREE_MIB";
const DEFAULT_MIN_FREE_MIB: u64 = 4096;

/// GPU memory that no chat may take, not even a running one that grows. Kernel launches and graph
/// captures need some themselves; with none left the whole step fails and every running chat is
/// lost, not only the one that could not grow.
const LAUNCH_RESERVE: u64 = 256 << 20;

/// What a reservation must leave free: the reserve for running chats when `hold_floor`, and
/// always the memory the kernels need.
pub(super) fn floor_for(hold_floor: bool, min_free: u64) -> u64 {
    if hold_floor {
        min_free.max(LAUNCH_RESERVE)
    } else {
        LAUNCH_RESERVE
    }
}

/// Most tokens one step writes per running chat: the next token and the drafts after it.
const STEP_TOKENS: usize = 1 + DF2_MAX_DRAFT_K;

/// `cudaErrorMemoryAllocation` / `CUDA_ERROR_OUT_OF_MEMORY`.
const CUDA_OUT_OF_MEMORY: i32 = 2;

pub(super) fn min_free_from_env() -> u64 {
    std::env::var(GLIMMER_KV_MIN_FREE_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIN_FREE_MIB)
        << 20
}

/// Free GPU memory. Unknown counts as plenty: mapping then finds out.
fn free_vram() -> u64 {
    barbatos_cuda_sys::mem_info(barbatos_cuda_sys::active_device_id()).map_or(u64::MAX, |m| m.0)
}

fn is_out_of_memory(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        matches!(
            c.downcast_ref::<CudaError>(),
            Some(CudaError::Runtime {
                code: CUDA_OUT_OF_MEMORY,
                ..
            })
        )
    })
}

/// Idle slots that hold memory, in the order to give it up: slots without a chat first, then the
/// finished chats by last use. Never a running chat or a slot in `keep`.
pub(super) fn reclaim_order(
    slots: &[GlimmerSlotRuntime],
    slot_bytes: impl Fn(usize) -> u64,
    keep: &[usize],
) -> Vec<usize> {
    let mut idle: Vec<&GlimmerSlotRuntime> = slots
        .iter()
        .filter(|s| !s.is_active() && !keep.contains(&s.slot_id) && slot_bytes(s.slot_id) > 0)
        .collect();
    idle.sort_by_key(|s| {
        (
            s.state != GlimmerSlotState::Free,
            s.last_used_seq,
            s.slot_id,
        )
    });
    idle.iter().map(|s| s.slot_id).collect()
}

/// Whether `need` bytes fit once every idle chat is given up and `floor` stays free.
pub(super) fn fits(free: u64, idle: u64, need: u64, floor: u64) -> bool {
    free.saturating_add(idle) >= need.saturating_add(floor)
}

impl GlimmerExecutor {
    /// Whether a chat with this many prompt tokens can start beside the running ones. It may
    /// cost idle chats their cache.
    pub fn has_room(&self, prompt_tokens: usize) -> bool {
        let Some(pages) = self.kv_pool.pages.as_ref() else {
            return true;
        };
        let idle = self.pool.slots.iter().filter(|s| !s.is_active());
        let idle: u64 = idle.map(|s| pages.slot_bytes(s.slot_id)).sum();
        let idle = idle + self.checkpoints.spare_bytes(&self.pool.slots);
        let need = pages.bytes_for(prompt_tokens);
        fits(free_vram(), idle, need, self.kv_min_free)
    }

    /// Whether `bytes` more fit without touching the reserve or any idle chat.
    pub(super) fn has_spare(&self, bytes: u64) -> bool {
        fits(free_vram(), 0, bytes, floor_for(true, self.kv_min_free))
    }

    /// Mapped global KV bytes, and how many cached chats were given up. `None` when not paged.
    pub fn kv_page_stats(&self) -> Option<(u64, u64)> {
        let pages = self.kv_pool.pages.as_ref()?;
        Some((pages.total_bytes(), self.kv_reclaimed_chats))
    }

    /// Forget an idle chat and give its memory back.
    pub(super) fn drop_idle_chat(&mut self, slot: usize) -> Result<()> {
        if self.pool.slots[slot].state == GlimmerSlotState::Finished {
            self.kv_reclaimed_chats += 1;
        }
        // Before the pages go, so that nothing can copy from this slot any more.
        self.release(slot);
        self.kv_pool.trim_slot(slot, 0, &self.stream)?;
        Ok(())
    }

    /// Back tokens `0..end` of `slot` with memory, giving up idle chats other than `keep` when it
    /// runs short. `false` means there is not enough. The slot then still has what it had.
    fn reserve(&mut self, slot: usize, end: usize, keep: usize, hold_floor: bool) -> Result<bool> {
        let Some(pages) = self.kv_pool.pages.as_ref() else {
            return Ok(true);
        };
        if pages.covers(slot, end) {
            return Ok(true);
        }
        let need = pages.bytes_for(end) - pages.slot_bytes(slot);
        let mut idle =
            reclaim_order(&self.pool.slots, |s| pages.slot_bytes(s), &[slot, keep]).into_iter();
        loop {
            let free = free_vram();
            // Extra checkpoints go first, then idle chats, before anything is taken from the
            // reserve.
            if !fits(free, 0, need, floor_for(true, self.kv_min_free)) {
                if self.shed_checkpoints()? {
                    continue;
                }
                if let Some(victim) = idle.next() {
                    self.drop_idle_chat(victim)?;
                    continue;
                }
                if !fits(free, 0, need, floor_for(hold_floor, self.kv_min_free)) {
                    return Ok(false);
                }
            }
            match self.kv_pool.map_slot(slot, end, &self.stream) {
                Ok(()) => return Ok(true),
                Err(e) if is_out_of_memory(&e) => {
                    if self.shed_checkpoints()? {
                        continue;
                    }
                    match idle.next() {
                        Some(victim) => self.drop_idle_chat(victim)?,
                        None => return Ok(false),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Back tokens `0..end` of an empty slot with memory, but only from what is free beyond the
    /// reserve for running chats.
    pub(super) fn map_if_room(&mut self, slot: usize, end: usize) -> Result<bool> {
        let Some(pages) = self.kv_pool.pages.as_ref() else {
            return Ok(true);
        };
        let floor = floor_for(true, self.kv_min_free);
        if !fits(free_vram(), 0, pages.bytes_for(end), floor) {
            return Ok(false);
        }
        match self.kv_pool.map_slot(slot, end, &self.stream) {
            Ok(()) => Ok(true),
            Err(e) if is_out_of_memory(&e) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Memory for a whole prompt in `slot`. Beside running chats it leaves the reserve alone.
    pub(super) fn reserve_prompt(&mut self, slot: usize, len: usize, donor: usize) -> Result<bool> {
        let beside_others = self.pool.slots.iter().any(|s| s.is_active());
        self.reserve(slot, len, donor, beside_others)
    }

    /// Memory for the next step of every chat that is generating. Returns the chats that had to
    /// end because there is none left.
    pub(super) fn grow_running_chats(&mut self) -> Result<Vec<usize>> {
        let mut starved = Vec::new();
        if self.kv_pool.pages.is_none() {
            return Ok(starved);
        }
        for slot in 0..self.pool.slots.len() {
            let s = &self.pool.slots[slot];
            if s.state != GlimmerSlotState::Decode {
                continue;
            }
            let end = (s.pos.max(0) as usize + STEP_TOKENS).min(self.config.max_ctx);
            if !self.reserve(slot, end, slot, false)? {
                tracing::warn!(slot, tokens = end, "no GPU memory left for a chat to grow");
                self.cancel(slot);
                starved.push(slot);
            }
        }
        Ok(starved)
    }

    /// Refuse to launch a step that would touch an address without memory. That would stop the
    /// whole engine, not only one chat.
    pub(super) fn check_mapped(&self, rows: impl Iterator<Item = (usize, i32)>) -> Result<()> {
        for (slot, pos) in rows {
            if !self.kv_pool.covers(slot, pos.max(0) as usize + 1) {
                bail!("glimmer paged KV: slot {slot} has no memory at token {pos}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(id: usize, state: GlimmerSlotState, used: u64) -> GlimmerSlotRuntime {
        let mut s = GlimmerSlotRuntime::new(id);
        s.state = state;
        s.last_used_seq = used;
        s
    }

    #[test]
    fn idle_chats_go_in_order_of_last_use_and_running_ones_never() {
        use GlimmerSlotState::*;
        let slots = [
            slot(0, Finished, 9),
            slot(1, Decode, 1),
            slot(2, Finished, 4),
            slot(3, Prefill, 2),
            slot(4, Free, 0),
            slot(5, Finished, 6),
            slot(6, Finished, 3), // holds no memory
        ];
        let bytes = |s: usize| if s == 6 { 0 } else { 1 };
        assert_eq!(reclaim_order(&slots, bytes, &[]), [4, 2, 5, 0]);
        // The slot being filled and the chat it copies from stay.
        assert_eq!(reclaim_order(&slots, bytes, &[2, 0]), [4, 5]);
        assert!(reclaim_order(&slots, |_| 0, &[]).is_empty());
    }

    #[test]
    fn the_reserve_counts_and_nothing_overflows() {
        assert!(fits(10, 0, 6, 4));
        assert!(!fits(10, 0, 7, 4));
        assert!(fits(10, 1, 7, 4));
        assert!(fits(u64::MAX, 5, 7, 4));
        assert!(!fits(10, 0, u64::MAX, 4));
    }

    #[test]
    fn a_growing_chat_leaves_the_kernels_their_memory() {
        let mib = |n: u64| n << 20;
        // A new chat keeps the whole reserve free, or the kernels' share if that is larger.
        assert_eq!(floor_for(true, mib(4096)), mib(4096));
        assert_eq!(floor_for(true, 0), LAUNCH_RESERVE);
        // A running chat may grow into the reserve, but not into the kernels' share.
        assert_eq!(floor_for(false, mib(4096)), LAUNCH_RESERVE);
        let need = mib(52);
        let floor = floor_for(false, 0);
        assert!(fits(LAUNCH_RESERVE + need, 0, need, floor));
        assert!(!fits(LAUNCH_RESERVE + need - 1, 0, need, floor));
    }

    #[test]
    fn only_running_out_of_memory_counts_as_that() {
        let err = |code| {
            let e = CudaError::Runtime {
                code,
                message: String::new(),
            };
            anyhow::Error::from(e).context("mapping")
        };
        assert!(is_out_of_memory(&err(2)));
        assert!(!is_out_of_memory(&err(700)));
        assert!(!is_out_of_memory(&anyhow!("CUDA error (2)")));
    }
}
