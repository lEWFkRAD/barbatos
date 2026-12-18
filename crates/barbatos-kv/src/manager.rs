//! Split-State Paged CoW KV Cache Manager (`KvManager`), `MicroStatePool`, `PageMeta`,
//! `SlotKvHandle`, `KvSnapshot`, and `KvConfig`.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;

use barbatos_loader::LoopModelGeometry;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tracing::{debug, trace};

use crate::radix::{compute_block_hash, RadixInsertOutcome, RadixNodeId, RadixPrefixTree};
use crate::tier_store::{
    page_checksum, CompactionLayout, GpuTierBackend, NvmeSlabId, NvmeSlabStore, RamSlotId,
    RamTierPool,
};
use crate::{
    KvError, KvTelemetry, MicroStateId, PageEncoding, PageId, PageTier, Result, SlotId,
    DEFAULT_MICRO_STATE_BYTES, DEFAULT_PAGE_TOKENS,
};

/// Configuration for [`KvManager`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvConfig {
    /// Tokens per full-attention KV page (default: 16).
    pub page_tokens: usize,
    /// Maximum number of full-attention pages resident in GPU VRAM.
    pub max_gpu_pages: usize,
    /// Maximum number of pages resident in Host RAM (`RamTierPool`).
    pub max_ram_pages: usize,
    /// Maximum number of 4 KiB-aligned slabs in NVMe tier (`NvmeSlabStore`).
    pub max_nvme_pages: usize,
    /// Optional path to the 4 KiB-aligned NVMe slab file. When `None`, NVMe tier is disabled.
    pub nvme_slab_path: Option<PathBuf>,
    /// If true, remove the NVMe slab file when `KvManager` is dropped (useful for tests/ephemeral swap).
    pub nvme_remove_on_drop: bool,
    /// Total fixed-size micro-state slots (~100 MiB each: 40 SWA rings + 4 conv rings + cross-pass bank).
    pub micro_state_capacity: usize,
    /// Minimum free micro-state slots reserved for primary requests & TIR snapshots;
    /// `fork_slot` refuses to consume into this reserve.
    pub reserve_slots: usize,
    /// Logical per-slot micro-state size in bytes (reported for budgeting/telemetry; ~100 MiB for Inkling 2 Mini).
    pub micro_state_logical_bytes: usize,
    /// Backing byte size per simulated micro-state slot (compact for CPU tests).
    pub micro_state_sim_bytes: usize,
    /// Allocate real CUDA VRAM (`DeviceBuf`) for Tier 1 instead of simulated host buffers.
    pub use_cuda: bool,
    /// When `true` (and `use_cuda == false`), GPU page payloads live in an external CUDA arena
    /// (`PagedKvArenaGpu`), so Tier 1 tracks only slot IDs/metadata with zero CPU payload copies/checksums!
    pub external_gpu_arena: bool,
    /// Prefer CUDA pinned host memory (`PinnedBuf`) for Tier 2 (falls back to heap `Vec<u8>` if unavailable).
    pub use_pinned_ram: bool,
    /// Cross-loop compaction geometry (anchor visits + residual pairs + Hadamard group size).
    pub compaction_layout: CompactionLayout,
}

impl KvConfig {
    /// Default configuration tuned for Inkling 2 Mini (16 tokens/page, 256/164/128 KiB pages, ~100 MiB micro-states).
    pub fn inkling2_mini_default() -> Self {
        Self {
            page_tokens: DEFAULT_PAGE_TOKENS,
            max_gpu_pages: 1024,
            max_ram_pages: 2048,
            max_nvme_pages: 4096,
            nvme_slab_path: None,
            nvme_remove_on_drop: true,
            micro_state_capacity: 32,
            reserve_slots: 4,
            micro_state_logical_bytes: DEFAULT_MICRO_STATE_BYTES,
            micro_state_sim_bytes: 64,
            use_cuda: false,
            external_gpu_arena: false,
            use_pinned_ram: false,
            compaction_layout: CompactionLayout::inkling2_mini(),
        }
    }

    /// Derives a [`KvConfig`] directly from a loaded [`LoopModelGeometry`].
    pub fn from_geometry(
        geom: &LoopModelGeometry,
        max_gpu_pages: usize,
        max_ram_pages: usize,
        max_nvme_pages: usize,
        micro_state_capacity: usize,
        reserve_slots: usize,
    ) -> Result<Self> {
        let page_tokens = DEFAULT_PAGE_TOKENS;
        let compaction_layout = CompactionLayout::from_geometry(geom, page_tokens)?;
        let micro_state_logical_bytes = geom.micro_state_bytes_per_slot_fp8(page_tokens);
        Ok(Self {
            page_tokens,
            max_gpu_pages,
            max_ram_pages,
            max_nvme_pages,
            nvme_slab_path: None,
            nvme_remove_on_drop: true,
            micro_state_capacity,
            reserve_slots,
            micro_state_logical_bytes,
            micro_state_sim_bytes: 64,
            use_cuda: false,
            external_gpu_arena: false,
            use_pinned_ram: false,
            compaction_layout,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.page_tokens == 0 || self.page_tokens > u16::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "page_tokens ({}) must be in 1..={}",
                self.page_tokens,
                u16::MAX
            )));
        }
        if self.max_gpu_pages == 0 || self.max_gpu_pages > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "max_gpu_pages ({}) must be in 1..={}",
                self.max_gpu_pages,
                u32::MAX
            )));
        }
        if self.max_ram_pages > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "max_ram_pages ({}) exceeds u32::MAX",
                self.max_ram_pages
            )));
        }
        if self.max_nvme_pages > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "max_nvme_pages ({}) exceeds u32::MAX",
                self.max_nvme_pages
            )));
        }
        if self.micro_state_capacity == 0 || self.micro_state_capacity > u32::MAX as usize {
            return Err(KvError::InvalidConfig(format!(
                "micro_state_capacity ({}) must be in 1..={}",
                self.micro_state_capacity,
                u32::MAX
            )));
        }
        if self.reserve_slots >= self.micro_state_capacity {
            return Err(KvError::InvalidConfig(format!(
                "reserve_slots ({}) must be < micro_state_capacity ({})",
                self.reserve_slots, self.micro_state_capacity
            )));
        }
        if self.compaction_layout.fp8_page_bytes() == 0 {
            return Err(KvError::InvalidConfig(
                "compaction_layout fp8_page_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Metadata for a single logical KV page tracked by [`KvManager`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageMeta {
    pub page_id: PageId,
    /// Number of active logical references (active slots + active snapshots).
    pub refcount: u32,
    pub tier: PageTier,
    pub encoding: PageEncoding,
    /// Valid tokens currently populated in this page (`0..=page_tokens`).
    pub token_count: u16,
    /// 128-bit chained content hash (populated once `token_count == page_tokens`).
    pub content_hash: Option<u128>,
    pub overlay_id: u64,
    pub last_access: u64,
    /// Number of hot-pinned active slots currently referencing this page.
    pub slot_pin_count: u32,
    /// Explicit per-page hot pin set via [`KvManager::set_page_pinned_hot`].
    pub explicit_pin: bool,
    pub byte_len: usize,
    pub checksum: u64,
    pub gpu_slot: Option<u32>,
    pub ram_slot: Option<RamSlotId>,
    pub nvme_slab: Option<NvmeSlabId>,
    pub radix_node: Option<RadixNodeId>,
}

impl PageMeta {
    /// Returns `true` if this page is pinned hot on GPU by either an active pinned slot
    /// or an explicit per-page pin.
    #[inline]
    pub const fn is_pinned_hot(&self) -> bool {
        self.slot_pin_count > 0 || self.explicit_pin
    }
}

/// Public handle representing an allocated inference slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SlotKvHandle {
    pub slot_id: SlotId,
    pub micro_state_id: MicroStateId,
    pub overlay_id: u64,
}

impl SlotKvHandle {
    pub fn id(&self) -> SlotId {
        self.slot_id
    }
}

/// Snapshot handle captured by [`KvManager::snapshot_slot`] for O(1) TIR/tool-call rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvSnapshot {
    pub snapshot_id: u64,
    pub slot_id: SlotId,
    pub seq_len: usize,
    pub page_count: usize,
    pub micro_state_id: MicroStateId,
}

/// Outcome returned by [`KvManager::append_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendResult {
    pub new_seq_len: usize,
    pub allocated_pages: usize,
    pub cow_splits: usize,
    pub completed_blocks_indexed: usize,
}

/// Fixed-capacity pool of per-slot micro-state buffers (40 SWA rings + 4 short-conv rings + cross-pass bank).
#[derive(Debug)]
pub struct MicroStatePool {
    capacity: usize,
    reserve_slots: usize,
    logical_bytes_per_slot: usize,
    sim_bytes_per_slot: usize,
    free_ids: Vec<u32>,
    states: Vec<Option<Vec<u8>>>,
}

impl MicroStatePool {
    pub fn new(
        capacity: usize,
        reserve_slots: usize,
        logical_bytes_per_slot: usize,
        sim_bytes_per_slot: usize,
    ) -> Result<Self> {
        if capacity == 0 || reserve_slots >= capacity {
            return Err(KvError::InvalidConfig(format!(
                "invalid MicroStatePool params: capacity={capacity}, reserve_slots={reserve_slots}"
            )));
        }
        let free_ids = (0..capacity as u32).rev().collect();
        Ok(Self {
            capacity,
            reserve_slots,
            logical_bytes_per_slot,
            sim_bytes_per_slot: sim_bytes_per_slot.max(8),
            free_ids,
            states: vec![None; capacity],
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn reserve_slots(&self) -> usize {
        self.reserve_slots
    }

    pub fn logical_bytes_per_slot(&self) -> usize {
        self.logical_bytes_per_slot
    }

    pub fn available(&self) -> usize {
        self.free_ids.len()
    }

    pub fn used(&self) -> usize {
        self.capacity - self.free_ids.len()
    }

    /// Allocates a micro-state slot (allowed to dip into `reserve_slots` for primary slots & TIR snapshots).
    pub fn alloc(&mut self) -> Result<MicroStateId> {
        let Some(raw) = self.free_ids.pop() else {
            return Err(KvError::OutOfMicroStates {
                active: self.used(),
                capacity: self.capacity,
                reserve: self.reserve_slots,
            });
        };
        self.states[raw as usize] = Some(vec![0u8; self.sim_bytes_per_slot]);
        Ok(MicroStateId(raw))
    }

    /// Allocates a micro-state slot for a speculative `fork_slot`, strictly enforcing `reserve_slots`.
    pub fn alloc_for_fork(&mut self) -> Result<MicroStateId> {
        if self.free_ids.len() <= self.reserve_slots {
            return Err(KvError::ForkDeniedByReserve {
                available: self.free_ids.len(),
                reserve: self.reserve_slots,
            });
        }
        self.alloc()
    }

    /// Clones `src` micro-state into a freshly allocated micro-state slot.
    pub fn clone_state(
        &mut self,
        src: MicroStateId,
        enforce_reserve: bool,
    ) -> Result<MicroStateId> {
        let src_bytes = self
            .states
            .get(src.0 as usize)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", src)))?
            .clone();
        let dst = if enforce_reserve {
            self.alloc_for_fork()?
        } else {
            self.alloc()?
        };
        self.states[dst.0 as usize] = Some(src_bytes);
        Ok(dst)
    }

    /// Restores micro-state bytes from `src` into existing `dst` (used by `rollback_slot`).
    pub fn copy_into(&mut self, dst: MicroStateId, src: MicroStateId) -> Result<()> {
        let src_bytes = self
            .states
            .get(src.0 as usize)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", src)))?
            .clone();
        let dst_slot = self
            .states
            .get_mut(dst.0 as usize)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", dst)))?;
        dst_slot.copy_from_slice(&src_bytes);
        Ok(())
    }

    /// Writes custom state bytes into a micro-state slot (truncated/zero-padded to slot size).
    pub fn write_state(&mut self, id: MicroStateId, data: &[u8]) -> Result<()> {
        let buf = self
            .states
            .get_mut(id.0 as usize)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", id)))?;
        buf.fill(0);
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok(())
    }

    /// Reads the micro-state bytes for `id`.
    pub fn read_state(&self, id: MicroStateId) -> Result<&[u8]> {
        self.states
            .get(id.0 as usize)
            .and_then(|s| s.as_ref())
            .map(|v| v.as_slice())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", id)))
    }

    /// Deterministically advances the simulated SWA/conv micro-state digest as a token is appended.
    fn advance_token(&mut self, id: MicroStateId, seq_pos: usize, token: u32) -> Result<()> {
        let buf = self
            .states
            .get_mut(id.0 as usize)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} not allocated", id)))?;
        let idx = seq_pos % buf.len();
        buf[idx] = buf[idx].wrapping_add((token ^ (seq_pos as u32)) as u8);
        if buf.len() >= 8 {
            let pos_bytes = (seq_pos as u64).to_le_bytes();
            for i in 0..8 {
                buf[i] ^= pos_bytes[i].wrapping_add((token >> ((i % 4) * 8)) as u8);
            }
        }
        Ok(())
    }

    pub fn free(&mut self, id: MicroStateId) -> Result<()> {
        let entry = self
            .states
            .get_mut(id.0 as usize)
            .ok_or_else(|| KvError::Internal(format!("micro-state {:?} out of range", id)))?;
        if entry.take().is_none() {
            return Err(KvError::Internal(format!(
                "double-free of micro-state {:?}",
                id
            )));
        }
        self.free_ids.push(id.0);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct SlotState {
    slot_id: SlotId,
    micro_state_id: MicroStateId,
    overlay_id: u64,
    pages: Vec<PageId>,
    seq_len: usize,
    tail_tokens: Vec<u32>,
    last_full_block_hash: u128,
    last_full_radix_node: Option<RadixNodeId>,
    pinned_hot: bool,
}

#[derive(Debug, Clone)]
struct SnapshotRecord {
    handle: KvSnapshot,
    pages: Vec<PageId>,
    tail_tokens: Vec<u32>,
    last_full_block_hash: u128,
    last_full_radix_node: Option<RadixNodeId>,
}

struct KvState {
    config: KvConfig,
    tick: u64,
    next_page_id: u32,
    next_slot_id: SlotId,
    next_snapshot_id: u64,
    pages: HashMap<PageId, PageMeta>,
    slots: HashMap<SlotId, SlotState>,
    snapshots: HashMap<u64, SnapshotRecord>,
    radix: RadixPrefixTree,
    micro_states: MicroStatePool,
    gpu: GpuTierBackend,
    ram: RamTierPool,
    nvme: Option<NvmeSlabStore>,
    telemetry: KvTelemetry,
}

impl KvState {
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn alloc_logical_page_id(&mut self) -> PageId {
        // Monotonic non-zero PageId with wrap-safe collision check.
        loop {
            self.next_page_id = self.next_page_id.wrapping_add(1);
            if self.next_page_id == 0 {
                self.next_page_id = 1;
            }
            let pid = PageId(self.next_page_id);
            if !self.pages.contains_key(&pid) {
                return pid;
            }
        }
    }

    fn sync_gauge_telemetry(&mut self) {
        self.telemetry.total_allocated_pages = self.pages.len();
        self.telemetry.free_gpu_pages = self.gpu.free_slots();
        self.telemetry.radix_cached_pages = self.radix.len();
        self.telemetry.active_slots = self.slots.len();
        self.telemetry.active_micro_states = self.micro_states.used();
        self.telemetry.active_snapshots = self.snapshots.len();
        self.telemetry.ram_bytes_used = self.ram.used_bytes();
        self.telemetry.nvme_bytes_used = self.nvme.as_ref().map_or(0, |s| s.used_bytes());
    }

    fn add_tier_metrics(&mut self, tier: PageTier, encoding: PageEncoding, byte_len: usize) {
        match tier {
            PageTier::GpuVram => {
                match encoding {
                    PageEncoding::Fp8Exact => self.telemetry.gpu_fp8_pages += 1,
                    PageEncoding::LoopResidualInt2 => self.telemetry.gpu_res2_pages += 1,
                    PageEncoding::LoopAnchorShared => self.telemetry.gpu_shared_pages += 1,
                }
                self.telemetry.gpu_bytes_used += byte_len as u64;
            }
            PageTier::HostRam => {
                self.telemetry.ram_pages += 1;
            }
            PageTier::NvmeSlab => {
                self.telemetry.nvme_pages += 1;
            }
        }
    }

    fn sub_tier_metrics(&mut self, tier: PageTier, encoding: PageEncoding, byte_len: usize) {
        match tier {
            PageTier::GpuVram => {
                match encoding {
                    PageEncoding::Fp8Exact => self.telemetry.gpu_fp8_pages -= 1,
                    PageEncoding::LoopResidualInt2 => self.telemetry.gpu_res2_pages -= 1,
                    PageEncoding::LoopAnchorShared => self.telemetry.gpu_shared_pages -= 1,
                }
                self.telemetry.gpu_bytes_used -= byte_len as u64;
            }
            PageTier::HostRam => {
                self.telemetry.ram_pages -= 1;
            }
            PageTier::NvmeSlab => {
                self.telemetry.nvme_pages -= 1;
            }
        }
    }

    fn inc_page_ref(&mut self, page_id: PageId, tick: u64) -> Result<()> {
        let radix_node = {
            let meta = self
                .pages
                .get_mut(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            meta.refcount += 1;
            meta.last_access = tick;
            meta.radix_node
        };
        if let Some(nid) = radix_node {
            self.radix.pin_node(nid, tick);
        }
        Ok(())
    }

    fn inc_slot_pin(&mut self, page_id: PageId) {
        if let Some(meta) = self.pages.get_mut(&page_id) {
            meta.slot_pin_count = meta.slot_pin_count.saturating_add(1);
        }
    }

    fn dec_slot_pin(&mut self, page_id: PageId) {
        if let Some(meta) = self.pages.get_mut(&page_id) {
            debug_assert!(
                meta.slot_pin_count > 0,
                "dec_slot_pin underflow on {:?}",
                page_id
            );
            meta.slot_pin_count = meta.slot_pin_count.saturating_sub(1);
        }
    }

    fn dec_page_ref(&mut self, page_id: PageId, tick: u64) -> Result<()> {
        let (should_free, radix_node) = {
            let meta = self
                .pages
                .get_mut(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            meta.refcount = meta.refcount.checked_sub(1).ok_or_else(|| {
                KvError::Internal(format!("dec_page_ref underflow on {:?}", page_id))
            })?;
            meta.last_access = tick;
            (
                meta.refcount == 0 && meta.radix_node.is_none(),
                meta.radix_node,
            )
        };
        if let Some(nid) = radix_node {
            self.radix.unpin_node(nid, tick);
        }
        if should_free {
            self.destroy_unreferenced_page(page_id)?;
        }
        Ok(())
    }

    fn destroy_unreferenced_page(&mut self, page_id: PageId) -> Result<()> {
        let meta = self
            .pages
            .remove(&page_id)
            .ok_or(KvError::PageNotFound(page_id))?;
        debug_assert_eq!(meta.refcount, 0);
        debug_assert!(meta.radix_node.is_none());

        self.sub_tier_metrics(meta.tier, meta.encoding, meta.byte_len);
        match meta.tier {
            PageTier::GpuVram => {
                let slot = meta.gpu_slot.expect("GpuVram page missing gpu_slot");
                self.gpu.free_slot(slot)?;
            }
            PageTier::HostRam => {
                let slot = meta.ram_slot.expect("HostRam page missing ram_slot");
                self.ram.free_slot(slot)?;
            }
            PageTier::NvmeSlab => {
                let slab = meta.nvme_slab.expect("NvmeSlab page missing nvme_slab");
                if let Some(nvme) = self.nvme.as_mut() {
                    nvme.free_slab(slab)?;
                }
            }
        }
        self.sync_gauge_telemetry();
        Ok(())
    }

    fn read_page_bytes(&self, page_id: PageId) -> Result<Vec<u8>> {
        let meta = self
            .pages
            .get(&page_id)
            .ok_or(KvError::PageNotFound(page_id))?;
        let data = match meta.tier {
            PageTier::GpuVram => {
                let slot = meta.gpu_slot.expect("GpuVram page missing gpu_slot");
                self.gpu.read_slot(slot)?
            }
            PageTier::HostRam => {
                let slot = meta.ram_slot.expect("HostRam page missing ram_slot");
                self.ram.read_page(slot)?
            }
            PageTier::NvmeSlab => {
                let slab = meta.nvme_slab.expect("NvmeSlab page missing nvme_slab");
                let nvme = self.nvme.as_ref().ok_or(KvError::OutOfNvmeSlabs)?;
                nvme.read_page(slab)?
            }
        };
        if !(self.gpu.is_cuda() || self.gpu.is_external_meta()) || meta.tier != PageTier::GpuVram {
            let actual = page_checksum(&data);
            if actual != meta.checksum {
                return Err(KvError::ChecksumMismatch {
                    page_id,
                    expected: meta.checksum,
                    actual,
                });
            }
        }
        Ok(data)
    }

    fn evict_radix_lru_on_tier(
        &mut self,
        max_count: usize,
        tier_filter: Option<PageTier>,
        exclude: &HashSet<PageId>,
        respect_pins: bool,
    ) -> Result<usize> {
        let pages_ref = &self.pages;
        let evicted = self.radix.evict_lru_matching(max_count, |pid| {
            !exclude.contains(&pid)
                && pages_ref.get(&pid).is_some_and(|m| {
                    (!respect_pins || !m.is_pinned_hot()) && tier_filter.is_none_or(|t| m.tier == t)
                })
        });

        let count = evicted.len();
        for (_nid, pid) in evicted {
            if let Some(meta) = self.pages.get_mut(&pid) {
                meta.radix_node = None;
                debug_assert_eq!(meta.refcount, 0);
            }
            self.destroy_unreferenced_page(pid)?;
            self.telemetry.radix_evictions += 1;
        }
        self.sync_gauge_telemetry();
        Ok(count)
    }

    fn evict_radix_lru_internal(
        &mut self,
        max_count: usize,
        gpu_only: bool,
        exclude: &HashSet<PageId>,
    ) -> Result<usize> {
        let filter = gpu_only.then_some(PageTier::GpuVram);
        self.evict_radix_lru_on_tier(max_count, filter, exclude, true)
    }

    fn coldest_page_on_tier(&self, tier: PageTier, exclude: &HashSet<PageId>) -> Option<PageId> {
        self.pages
            .values()
            .filter(|m| m.tier == tier && !m.is_pinned_hot() && !exclude.contains(&m.page_id))
            .min_by_key(|m| (m.last_access, m.page_id))
            .map(|m| m.page_id)
    }

    fn spill_ram_to_nvme_internal(&mut self, page_id: PageId) -> Result<()> {
        let (encoding, byte_len, ram_slot, pinned_hot) = {
            let meta = self
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            if meta.tier != PageTier::HostRam {
                return Err(KvError::Internal(format!(
                    "page {:?} is on {:?}, expected HostRam",
                    page_id, meta.tier
                )));
            }
            (
                meta.encoding,
                meta.byte_len,
                meta.ram_slot.expect("HostRam page missing ram_slot"),
                meta.is_pinned_hot(),
            )
        };
        if pinned_hot {
            return Err(KvError::PagePinned(page_id));
        }

        let payload = self.ram.read_page(ram_slot)?;
        let nvme = self.nvme.as_mut().ok_or(KvError::OutOfNvmeSlabs)?;
        let (slab_id, checksum) = nvme.write_page(page_id, encoding, &payload)?;
        self.ram.free_slot(ram_slot)?;

        self.sub_tier_metrics(PageTier::HostRam, encoding, byte_len);
        self.add_tier_metrics(PageTier::NvmeSlab, encoding, byte_len);

        let meta = self.pages.get_mut(&page_id).expect("validated page");
        meta.tier = PageTier::NvmeSlab;
        meta.ram_slot = None;
        meta.nvme_slab = Some(slab_id);
        meta.checksum = checksum;

        self.telemetry.spills_ram_to_nvme += 1;
        self.sync_gauge_telemetry();
        trace!(
            ?page_id,
            ?slab_id,
            bytes = byte_len,
            "spilled KV page RAM -> NVMe"
        );
        Ok(())
    }

    fn spill_gpu_to_ram_internal(
        &mut self,
        page_id: PageId,
        exclude_ram_evict: &HashSet<PageId>,
    ) -> Result<()> {
        if self.gpu.is_external_meta() {
            return Err(KvError::OutOfGpuPages {
                requested: 1,
                available: self.gpu.free_slots(),
            });
        }

        let (encoding, byte_len, gpu_slot, pinned_hot) = {
            let meta = self
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            if meta.tier != PageTier::GpuVram {
                return Err(KvError::Internal(format!(
                    "page {:?} is on {:?}, expected GpuVram",
                    page_id, meta.tier
                )));
            }
            (
                meta.encoding,
                meta.byte_len,
                meta.gpu_slot.expect("GpuVram page missing gpu_slot"),
                meta.is_pinned_hot(),
            )
        };
        if pinned_hot {
            return Err(KvError::PagePinned(page_id));
        }

        // Ensure RAM tier has a free slot: first reclaim unreferenced radix leaves on RAM
        // (zero I/O), evict NVMe leaves ONLY if an unreferenced RAM radix node is blocked behind
        // them, then cascade the coldest non-pinned RAM page to NVMe if still full.
        while self.ram.free_slots() == 0 {
            if self.evict_radix_lru_on_tier(1, Some(PageTier::HostRam), exclude_ram_evict, true)?
                > 0
            {
                continue;
            }
            let has_unreferenced_ram_radix = self.pages.values().any(|m| {
                m.tier == PageTier::HostRam
                    && m.refcount == 0
                    && m.radix_node.is_some()
                    && !m.is_pinned_hot()
                    && !exclude_ram_evict.contains(&m.page_id)
            });
            if has_unreferenced_ram_radix
                && self.evict_radix_lru_on_tier(
                    1,
                    Some(PageTier::NvmeSlab),
                    exclude_ram_evict,
                    true,
                )? > 0
            {
                continue;
            }
            let Some(cold_ram_page) =
                self.coldest_page_on_tier(PageTier::HostRam, exclude_ram_evict)
            else {
                return Err(KvError::OutOfRamPages);
            };
            self.spill_ram_to_nvme_internal(cold_ram_page)?;
        }

        let payload = self.gpu.read_slot(gpu_slot)?;
        let (ram_slot, checksum) = self.ram.write_page(page_id, encoding, &payload)?;
        self.gpu.free_slot(gpu_slot)?;

        self.sub_tier_metrics(PageTier::GpuVram, encoding, byte_len);
        self.add_tier_metrics(PageTier::HostRam, encoding, byte_len);

        let meta = self.pages.get_mut(&page_id).expect("validated page");
        meta.tier = PageTier::HostRam;
        meta.gpu_slot = None;
        meta.ram_slot = Some(ram_slot);
        meta.checksum = checksum;

        self.telemetry.spills_gpu_to_ram += 1;
        self.sync_gauge_telemetry();
        trace!(
            ?page_id,
            ?ram_slot,
            bytes = byte_len,
            "spilled KV page GPU -> RAM"
        );
        Ok(())
    }

    fn ensure_gpu_slots(&mut self, needed: usize, exclude: &HashSet<PageId>) -> Result<()> {
        while self.gpu.free_slots() < needed {
            // 1. Prefer reclaiming an unreferenced radix-cached GPU leaf (zero I/O).
            let reclaimed = self.evict_radix_lru_internal(1, true, exclude)?;
            if reclaimed > 0 {
                continue;
            }
            // 2. If unreferenced GPU radix pages are blocked behind non-GPU radix leaves,
            // evict an unreferenced non-GPU leaf to expose the GPU parent.
            let has_unreferenced_gpu_radix = self.pages.values().any(|m| {
                m.tier == PageTier::GpuVram
                    && m.refcount == 0
                    && m.radix_node.is_some()
                    && !m.is_pinned_hot()
                    && !exclude.contains(&m.page_id)
            });
            if has_unreferenced_gpu_radix
                && self.evict_radix_lru_on_tier(1, None, exclude, true)? > 0
            {
                continue;
            }
            // 3. ExternalMetaOnly arenas cannot spill fake zeros to RAM/NVMe.
            if self.gpu.is_external_meta() {
                return Err(KvError::OutOfGpuPages {
                    requested: needed,
                    available: self.gpu.free_slots(),
                });
            }
            // 4. Spill the coldest non-pinned GPU page to RAM (reclaiming RAM leaves or cascading RAM -> NVMe).
            let Some(cold_gpu_page) = self.coldest_page_on_tier(PageTier::GpuVram, exclude) else {
                return Err(KvError::OutOfGpuPages {
                    requested: needed,
                    available: self.gpu.free_slots(),
                });
            };
            self.spill_gpu_to_ram_internal(cold_gpu_page, exclude)?;
        }
        Ok(())
    }

    fn alloc_gpu_page(
        &mut self,
        overlay_id: u64,
        pinned_hot: bool,
        encoding: PageEncoding,
        initial_payload: Option<&[u8]>,
        exclude: &HashSet<PageId>,
    ) -> Result<PageId> {
        self.ensure_gpu_slots(1, exclude)?;
        let byte_len = self.config.compaction_layout.page_bytes(encoding);

        let (gpu_slot, checksum) = match initial_payload {
            Some(bytes) => {
                if bytes.len() != byte_len {
                    return Err(KvError::PayloadSizeMismatch {
                        expected: byte_len,
                        actual: bytes.len(),
                    });
                }
                let slot = self.gpu.alloc_with_payload(bytes)?;
                (slot, page_checksum(bytes))
            }
            None => {
                let slot = self.gpu.alloc_zeroed(byte_len)?;
                let zero_crc = if self.gpu.is_cuda() || self.gpu.is_external_meta() {
                    0
                } else {
                    page_checksum(&vec![0u8; byte_len])
                };
                (slot, zero_crc)
            }
        };

        let page_id = self.alloc_logical_page_id();
        let tick = self.next_tick();
        let meta = PageMeta {
            page_id,
            refcount: 1,
            tier: PageTier::GpuVram,
            encoding,
            token_count: 0,
            content_hash: None,
            overlay_id,
            last_access: tick,
            slot_pin_count: u32::from(pinned_hot),
            explicit_pin: false,
            byte_len,
            checksum,
            gpu_slot: Some(gpu_slot),
            ram_slot: None,
            nvme_slab: None,
            radix_node: None,
        };
        self.pages.insert(page_id, meta);
        self.add_tier_metrics(PageTier::GpuVram, encoding, byte_len);
        self.sync_gauge_telemetry();
        Ok(page_id)
    }

    fn restore_page_to_gpu_internal(
        &mut self,
        page_id: PageId,
        extra_exclude: &HashSet<PageId>,
    ) -> Result<()> {
        let tier = self
            .pages
            .get(&page_id)
            .ok_or(KvError::PageNotFound(page_id))?
            .tier;

        let tick = self.next_tick();
        if tier == PageTier::GpuVram {
            if let Some(meta) = self.pages.get_mut(&page_id) {
                meta.last_access = tick;
            }
            return Ok(());
        }

        let mut exclude = extra_exclude.clone();
        exclude.insert(page_id);

        // Stage 1: NVMe -> RAM
        if tier == PageTier::NvmeSlab {
            let (nvme_slab, encoding, byte_len, expected_crc) = {
                let meta = &self.pages[&page_id];
                (
                    meta.nvme_slab.expect("NvmeSlab page missing nvme_slab"),
                    meta.encoding,
                    meta.byte_len,
                    meta.checksum,
                )
            };

            let payload = {
                let nvme = self.nvme.as_ref().ok_or(KvError::OutOfNvmeSlabs)?;
                nvme.read_page(nvme_slab)?
            };
            let actual_crc = page_checksum(&payload);
            if actual_crc != expected_crc {
                return Err(KvError::ChecksumMismatch {
                    page_id,
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }

            if payload.len() > self.ram.slot_stride() {
                return Err(KvError::PayloadSizeMismatch {
                    expected: self.ram.slot_stride(),
                    actual: payload.len(),
                });
            }

            // Reclaim unreferenced radix leaves on RAM (or NVMe leaves only when an unreferenced
            // RAM radix node is blocked behind them) before spilling live RAM pages.
            while self.ram.free_slots() == 0 {
                if self.evict_radix_lru_on_tier(1, Some(PageTier::HostRam), &exclude, true)? > 0 {
                    continue;
                }
                let has_unreferenced_ram_radix = self.pages.values().any(|m| {
                    m.tier == PageTier::HostRam
                        && m.refcount == 0
                        && m.radix_node.is_some()
                        && !m.is_pinned_hot()
                        && !exclude.contains(&m.page_id)
                });
                if has_unreferenced_ram_radix
                    && self.evict_radix_lru_on_tier(1, Some(PageTier::NvmeSlab), &exclude, true)?
                        > 0
                {
                    continue;
                }
                break;
            }

            let mut nvme_slab_freed = false;
            if self.ram.free_slots() == 0 {
                let nvme_has_free = self.nvme.as_ref().is_some_and(|n| n.free_slabs() > 0);
                let Some(cold_ram) = self.coldest_page_on_tier(PageTier::HostRam, &exclude) else {
                    return Err(KvError::OutOfRamPages);
                };
                if nvme_has_free {
                    // Normal path: keep `nvme_slab` allocated until spill + RAM write both succeed.
                    self.spill_ram_to_nvme_internal(cold_ram)?;
                } else {
                    // Full-NVMe swap path: read cold RAM page first, then swap into `nvme_slab`
                    // without ever leaving two pages aliasing the same slab on error.
                    let (cold_enc, cold_len, cold_ram_slot) = {
                        let m = &self.pages[&cold_ram];
                        (
                            m.encoding,
                            m.byte_len,
                            m.ram_slot.expect("HostRam page missing ram_slot"),
                        )
                    };
                    let cold_payload = self.ram.read_page(cold_ram_slot)?;
                    let nvme = self.nvme.as_mut().ok_or(KvError::OutOfNvmeSlabs)?;
                    nvme.free_slab(nvme_slab)?;
                    let (new_cold_slab, cold_crc) =
                        match nvme.write_page(cold_ram, cold_enc, &cold_payload) {
                            Ok(v) => v,
                            Err(err) => {
                                if let Ok((re_slab, _)) =
                                    nvme.write_page(page_id, encoding, &payload)
                                {
                                    if let Some(m) = self.pages.get_mut(&page_id) {
                                        m.nvme_slab = Some(re_slab);
                                    }
                                }
                                return Err(err);
                            }
                        };
                    nvme_slab_freed = true;
                    self.ram.free_slot(cold_ram_slot)?;
                    self.sub_tier_metrics(PageTier::HostRam, cold_enc, cold_len);
                    self.add_tier_metrics(PageTier::NvmeSlab, cold_enc, cold_len);
                    let cm = self.pages.get_mut(&cold_ram).expect("validated cold page");
                    cm.tier = PageTier::NvmeSlab;
                    cm.ram_slot = None;
                    cm.nvme_slab = Some(new_cold_slab);
                    cm.checksum = cold_crc;
                    self.telemetry.spills_ram_to_nvme += 1;
                }
            }

            let (ram_slot, ram_crc) = self.ram.write_page(page_id, encoding, &payload)?;
            if !nvme_slab_freed {
                self.nvme.as_mut().unwrap().free_slab(nvme_slab)?;
            }
            self.sub_tier_metrics(PageTier::NvmeSlab, encoding, byte_len);
            self.add_tier_metrics(PageTier::HostRam, encoding, byte_len);

            let meta = self.pages.get_mut(&page_id).unwrap();
            meta.tier = PageTier::HostRam;
            meta.nvme_slab = None;
            meta.ram_slot = Some(ram_slot);
            meta.checksum = ram_crc;
            meta.last_access = tick;

            self.telemetry.restores_nvme_to_ram += 1;
            self.sync_gauge_telemetry();
            trace!(?page_id, ?ram_slot, "restored KV page NVMe -> RAM");
        }

        // Stage 2: RAM -> GPU
        self.ensure_gpu_slots(1, &exclude)?;
        let (ram_slot, encoding, byte_len) = {
            let meta = &self.pages[&page_id];
            (
                meta.ram_slot.expect("HostRam page missing ram_slot"),
                meta.encoding,
                meta.byte_len,
            )
        };
        let gpu_slot = {
            let slice = self.ram.verified_slice(ram_slot)?;
            self.gpu.alloc_with_payload(slice)?
        };
        self.ram.free_slot(ram_slot)?;

        self.sub_tier_metrics(PageTier::HostRam, encoding, byte_len);
        self.add_tier_metrics(PageTier::GpuVram, encoding, byte_len);

        let meta = self.pages.get_mut(&page_id).unwrap();
        meta.tier = PageTier::GpuVram;
        meta.ram_slot = None;
        meta.gpu_slot = Some(gpu_slot);
        meta.last_access = tick;

        self.telemetry.restores_ram_to_gpu += 1;
        self.sync_gauge_telemetry();
        trace!(?page_id, gpu_slot, "restored KV page RAM -> GPU");
        Ok(())
    }

    fn compact_page_internal(
        &mut self,
        page_id: PageId,
        target_encoding: PageEncoding,
    ) -> Result<usize> {
        let (cur_encoding, tier, old_len, token_count, gpu_slot, ram_slot, nvme_slab) = {
            let meta = self
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            (
                meta.encoding,
                meta.tier,
                meta.byte_len,
                meta.token_count,
                meta.gpu_slot,
                meta.ram_slot,
                meta.nvme_slab,
            )
        };

        if (token_count as usize) < self.config.page_tokens {
            return Err(KvError::InvalidOperation(format!(
                "cannot compact partial page {:?} ({}/{} tokens)",
                page_id, token_count, self.config.page_tokens
            )));
        }

        if cur_encoding == target_encoding {
            return Ok(0);
        }
        if !cur_encoding.can_compact_to(target_encoding) {
            return Err(KvError::InvalidCompaction {
                from: cur_encoding,
                to: target_encoding,
            });
        }

        let src_bytes = self.read_page_bytes(page_id)?;
        let compacted = self.config.compaction_layout.compact_payload(
            &src_bytes,
            cur_encoding,
            target_encoding,
        )?;
        let new_len = compacted.len();
        let new_crc = match tier {
            PageTier::GpuVram => {
                let slot = gpu_slot.expect("GpuVram page missing gpu_slot");
                self.gpu.write_slot(slot, &compacted)?;
                page_checksum(&compacted)
            }
            PageTier::HostRam => {
                let slot = ram_slot.expect("HostRam page missing ram_slot");
                self.ram.overwrite_slot(slot, target_encoding, &compacted)?
            }
            PageTier::NvmeSlab => {
                let slab = nvme_slab.expect("NvmeSlab page missing nvme_slab");
                let nvme = self.nvme.as_mut().ok_or(KvError::OutOfNvmeSlabs)?;
                nvme.overwrite_slab(slab, target_encoding, &compacted)?
            }
        };

        self.sub_tier_metrics(tier, cur_encoding, old_len);
        self.add_tier_metrics(tier, target_encoding, new_len);

        let tick = self.next_tick();
        let meta = self.pages.get_mut(&page_id).unwrap();
        meta.encoding = target_encoding;
        meta.byte_len = new_len;
        meta.checksum = new_crc;
        meta.last_access = tick;

        let saved = old_len.saturating_sub(new_len);
        self.telemetry.compactions += 1;
        self.telemetry.bytes_saved_by_compaction += saved as u64;
        self.sync_gauge_telemetry();
        debug!(
            ?page_id,
            from = ?cur_encoding,
            to = ?target_encoding,
            saved_bytes = saved,
            "compacted KV page"
        );
        Ok(saved)
    }

    fn release_snapshot_internal(&mut self, snapshot_id: u64) -> Result<()> {
        let record = self
            .snapshots
            .remove(&snapshot_id)
            .ok_or(KvError::SnapshotNotFound(snapshot_id))?;
        let tick = self.next_tick();
        for pid in record.pages {
            self.dec_page_ref(pid, tick)?;
        }
        self.micro_states.free(record.handle.micro_state_id)?;
        self.sync_gauge_telemetry();
        Ok(())
    }
}

/// Thread-safe Split-State Paged CoW KV Cache + Cross-Loop Compaction + 3-Tier Manager.
pub struct KvManager {
    inner: RwLock<KvState>,
}

impl KvManager {
    /// Creates a new [`KvManager`] from `config`.
    pub fn new(config: KvConfig) -> Result<Self> {
        config.validate()?;
        let max_page_bytes = config.compaction_layout.fp8_page_bytes();

        let gpu = if config.use_cuda {
            GpuTierBackend::new_cuda(config.max_gpu_pages, max_page_bytes)?
        } else if config.external_gpu_arena {
            GpuTierBackend::new_external_meta(config.max_gpu_pages, max_page_bytes)
        } else {
            GpuTierBackend::new_simulated(config.max_gpu_pages, max_page_bytes)
        };
        let ram = RamTierPool::new(config.max_ram_pages, max_page_bytes, config.use_pinned_ram)?;
        let nvme = match (&config.nvme_slab_path, config.max_nvme_pages) {
            (Some(path), cap) if cap > 0 => Some(NvmeSlabStore::open(
                path,
                cap,
                max_page_bytes,
                config.nvme_remove_on_drop,
            )?),
            _ => None,
        };
        let micro_states = MicroStatePool::new(
            config.micro_state_capacity,
            config.reserve_slots,
            config.micro_state_logical_bytes,
            config.micro_state_sim_bytes,
        )?;

        let mut state = KvState {
            config,
            tick: 0,
            next_page_id: 0,
            next_slot_id: 0,
            next_snapshot_id: 0,
            pages: HashMap::new(),
            slots: HashMap::new(),
            snapshots: HashMap::new(),
            radix: RadixPrefixTree::new(),
            micro_states,
            gpu,
            ram,
            nvme,
            telemetry: KvTelemetry::default(),
        };
        state.sync_gauge_telemetry();
        Ok(Self {
            inner: RwLock::new(state),
        })
    }

    pub fn config(&self) -> KvConfig {
        self.inner.read().config.clone()
    }

    pub fn telemetry(&self) -> KvTelemetry {
        self.inner.read().telemetry.clone()
    }

    /// Returns true if Tier 1 is a metadata-only external GPU arena (`ExternalMetaOnly`).
    pub fn is_external_meta(&self) -> bool {
        self.inner.read().gpu.is_external_meta()
    }

    /// Drains any pending `(src_gpu_slot, dst_gpu_slot)` page copies created by CoW splits on
    /// `ExternalMetaOnly` GPU arenas so the caller can mirror them onto the real CUDA KV pool.
    pub fn drain_pending_gpu_copies(&self) -> Vec<(u32, u32)> {
        let mut s = self.inner.write();
        s.gpu
            .drain_pending_d2d_clones()
            .into_iter()
            .map(|(src, dst, _len)| (src, dst))
            .collect()
    }

    /// Returns the base CUDA VRAM address of the GPU KV page pool (or `None` in simulated mode).
    pub fn gpu_device_base_addr(&self) -> Option<u64> {
        self.inner.read().gpu.device_base_addr()
    }

    /// Returns true if the RAM tier is backed by real CUDA pinned host memory (`PinnedBuf`).
    pub fn ram_is_pinned(&self) -> bool {
        self.inner.read().ram.is_pinned()
    }

    /// Allocates a new inference slot with its own micro-state allocation (40 SWA + 4 conv rings).
    pub fn alloc_slot(&self, overlay_id: u64) -> Result<SlotKvHandle> {
        let mut s = self.inner.write();
        let micro_state_id = s.micro_states.alloc()?;
        s.next_slot_id += 1;
        let slot_id = s.next_slot_id;
        s.slots.insert(
            slot_id,
            SlotState {
                slot_id,
                micro_state_id,
                overlay_id,
                pages: Vec::new(),
                seq_len: 0,
                tail_tokens: Vec::new(),
                last_full_block_hash: 0,
                last_full_radix_node: None,
                pinned_hot: false,
            },
        );
        s.sync_gauge_telemetry();
        debug!(slot_id, ?micro_state_id, overlay_id, "allocated KV slot");
        Ok(SlotKvHandle {
            slot_id,
            micro_state_id,
            overlay_id,
        })
    }

    /// Frees a slot, decrementing page refcounts, releasing any outstanding snapshots of that slot,
    /// and returning its micro-state back to the pool.
    pub fn free_slot(&self, slot_id: SlotId) -> Result<()> {
        let mut s = self.inner.write();
        let slot = s
            .slots
            .remove(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?;

        // Clean up any snapshots attached to this slot so no pages or micro-states leak.
        let snap_ids: Vec<u64> = s
            .snapshots
            .iter()
            .filter_map(|(&sid, rec)| (rec.handle.slot_id == slot_id).then_some(sid))
            .collect();
        for sid in snap_ids {
            s.release_snapshot_internal(sid)?;
        }

        let tick = s.next_tick();
        for pid in slot.pages {
            if slot.pinned_hot {
                s.dec_slot_pin(pid);
            }
            s.dec_page_ref(pid, tick)?;
        }
        s.micro_states.free(slot.micro_state_id)?;
        s.sync_gauge_telemetry();
        debug!(slot_id, "freed KV slot");
        Ok(())
    }

    /// Matches the longest cached 16-token block prefix in [`RadixPrefixTree`] for an empty slot
    /// and attaches those shared pages with O(1) refcount bumps.
    ///
    /// Returns the exact number of tokens matched (a multiple of `page_tokens`).
    pub fn match_prefix(&self, slot_id: SlotId, tokens: &[u32]) -> Result<usize> {
        let mut s = self.inner.write();
        let page_tokens = s.config.page_tokens;
        let (overlay_id, seq_len, pinned_hot) = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            (slot.overlay_id, slot.seq_len, slot.pinned_hot)
        };
        if seq_len != 0 {
            return Err(KvError::InvalidOperation(format!(
                "match_prefix requires an empty slot (slot {slot_id} already has seq_len={seq_len})"
            )));
        }

        let full_chunks: Vec<&[u32]> = tokens.chunks_exact(page_tokens).collect();
        if full_chunks.is_empty() {
            return Ok(0);
        }

        let mut block_hashes = Vec::with_capacity(full_chunks.len());
        let mut running_hash = 0u128;
        for chunk in &full_chunks {
            running_hash = compute_block_hash(running_hash, overlay_id, chunk);
            block_hashes.push(running_hash);
        }

        let tick = s.next_tick();
        let matched = s.radix.match_prefix(overlay_id, &block_hashes, tick);
        let matched_blocks = matched.len();
        let missed_blocks = full_chunks.len() - matched_blocks;
        s.telemetry.radix_hits += matched_blocks as u64;
        s.telemetry.radix_misses += missed_blocks as u64;

        if matched_blocks == 0 {
            return Ok(0);
        }

        for &(_node_id, pid) in &matched {
            s.inc_page_ref(pid, tick)?;
            if pinned_hot {
                s.inc_slot_pin(pid);
            }
        }

        let matched_tokens = matched_blocks * page_tokens;
        let last_node = matched.last().map(|&(nid, _)| nid);
        let last_hash = block_hashes[matched_blocks - 1];

        let slot = s.slots.get_mut(&slot_id).expect("validated slot");
        for &(_nid, pid) in &matched {
            slot.pages.push(pid);
        }
        slot.seq_len = matched_tokens;
        slot.last_full_block_hash = last_hash;
        slot.last_full_radix_node = last_node;

        // Advance micro-state deterministically over the matched prefix tokens.
        let micro_id = slot.micro_state_id;
        for (pos, &tok) in tokens[..matched_tokens].iter().enumerate() {
            s.micro_states.advance_token(micro_id, pos, tok)?;
        }

        s.sync_gauge_telemetry();
        debug!(
            slot_id,
            matched_blocks, matched_tokens, "radix prefix match"
        );
        Ok(matched_tokens)
    }

    /// Appends `tokens` to `slot_id`, allocating 16-token GPU pages as needed and performing
    /// Copy-on-Write (CoW) page splitting whenever the partial tail page has `refcount > 1`.
    pub fn append_tokens(&self, slot_id: SlotId, tokens: &[u32]) -> Result<AppendResult> {
        let mut s = self.inner.write();
        let page_tokens = s.config.page_tokens;

        let (orig_seq_len, overlay_id, pinned_hot, micro_id, tail_page_opt) = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            (
                slot.seq_len,
                slot.overlay_id,
                slot.pinned_hot,
                slot.micro_state_id,
                slot.pages.last().copied(),
            )
        };

        if tokens.is_empty() {
            return Ok(AppendResult {
                new_seq_len: orig_seq_len,
                allocated_pages: 0,
                cow_splits: 0,
                completed_blocks_indexed: 0,
            });
        }

        // Pre-flight capacity check when total needed pages fit in VRAM (atomic OOM safety).
        let tail_offset = orig_seq_len % page_tokens;
        let needs_cow_split =
            tail_offset != 0 && tail_page_opt.is_some_and(|pid| s.pages[&pid].refcount > 1);
        let needs_tail_restore = tail_offset != 0
            && !needs_cow_split
            && tail_page_opt.is_some_and(|pid| s.pages[&pid].tier != PageTier::GpuVram);
        let rem_in_tail = if tail_offset == 0 {
            0
        } else {
            page_tokens - tail_offset
        };
        let extra_pages = tokens
            .len()
            .saturating_sub(rem_in_tail)
            .div_ceil(page_tokens);
        let upfront_needed =
            extra_pages + usize::from(needs_cow_split) + usize::from(needs_tail_restore);

        let mut exclude = HashSet::new();
        if let Some(tp) = tail_page_opt {
            exclude.insert(tp);
        }
        if upfront_needed > 0 && upfront_needed <= s.gpu.capacity() {
            s.ensure_gpu_slots(upfront_needed, &exclude)?;
        }

        let mut allocated_pages = 0usize;
        let mut cow_splits = 0usize;
        let mut completed_blocks_indexed = 0usize;

        for &tok in tokens {
            let cur_seq_len = s.slots[&slot_id].seq_len;
            let pos_in_page = cur_seq_len % page_tokens;

            let active_page_id = if pos_in_page == 0 {
                // Start a fresh 16-token FP8 page on GPU.
                let new_pid = s.alloc_gpu_page(
                    overlay_id,
                    pinned_hot,
                    PageEncoding::Fp8Exact,
                    None,
                    &HashSet::new(),
                )?;
                s.slots.get_mut(&slot_id).unwrap().pages.push(new_pid);
                allocated_pages += 1;
                new_pid
            } else {
                let tail_pid = *s.slots[&slot_id].pages.last().unwrap();
                let (tail_refcount, tail_tier, tail_encoding, tail_token_count, tail_gpu_slot) = {
                    let m = &s.pages[&tail_pid];
                    (m.refcount, m.tier, m.encoding, m.token_count, m.gpu_slot)
                };

                if tail_refcount > 1 {
                    // Copy-on-Write split of shared partial tail page!
                    let mut ex = HashSet::new();
                    ex.insert(tail_pid);
                    let new_tail_pid = if tail_tier == PageTier::GpuVram {
                        s.ensure_gpu_slots(1, &ex)?;
                        let src_gpu_slot = tail_gpu_slot.expect("GpuVram tail missing gpu_slot");
                        let dst_gpu_slot = s.gpu.clone_slot_d2d(src_gpu_slot)?;
                        let tail_meta = s.pages[&tail_pid].clone();
                        let pid = s.alloc_logical_page_id();
                        let tick = s.next_tick();
                        s.pages.insert(
                            pid,
                            PageMeta {
                                page_id: pid,
                                refcount: 1,
                                tier: PageTier::GpuVram,
                                encoding: tail_meta.encoding,
                                token_count: tail_meta.token_count,
                                content_hash: None,
                                overlay_id,
                                last_access: tick,
                                slot_pin_count: u32::from(pinned_hot),
                                explicit_pin: false,
                                byte_len: tail_meta.byte_len,
                                checksum: tail_meta.checksum,
                                gpu_slot: Some(dst_gpu_slot),
                                ram_slot: None,
                                nvme_slab: None,
                                radix_node: None,
                            },
                        );
                        s.add_tier_metrics(
                            PageTier::GpuVram,
                            tail_meta.encoding,
                            tail_meta.byte_len,
                        );
                        pid
                    } else {
                        let tail_bytes = s.read_page_bytes(tail_pid)?;
                        let pid = s.alloc_gpu_page(
                            overlay_id,
                            pinned_hot,
                            tail_encoding,
                            Some(&tail_bytes),
                            &ex,
                        )?;
                        s.pages.get_mut(&pid).unwrap().token_count = tail_token_count;
                        pid
                    };

                    let tick = s.next_tick();
                    if pinned_hot {
                        s.dec_slot_pin(tail_pid);
                    }
                    s.dec_page_ref(tail_pid, tick)?;
                    *s.slots.get_mut(&slot_id).unwrap().pages.last_mut().unwrap() = new_tail_pid;
                    s.telemetry.cow_splits += 1;
                    cow_splits += 1;
                    allocated_pages += 1;
                    new_tail_pid
                } else {
                    if tail_tier != PageTier::GpuVram {
                        s.restore_page_to_gpu_internal(tail_pid, &HashSet::new())?;
                    }
                    tail_pid
                }
            };

            // Stamp simulated token payload and update page & slot metadata.
            let tick = s.next_tick();
            let gpu_slot = s.pages[&active_page_id]
                .gpu_slot
                .expect("active tail page must be on GPU");
            let new_crc_opt =
                s.gpu
                    .stamp_simulated_token(gpu_slot, pos_in_page, page_tokens, tok, overlay_id)?;

            {
                let meta = s.pages.get_mut(&active_page_id).unwrap();
                meta.token_count += 1;
                meta.last_access = tick;
                if let Some(crc) = new_crc_opt {
                    meta.checksum = crc;
                }
            }

            s.micro_states.advance_token(micro_id, cur_seq_len, tok)?;

            let block_completed = {
                let slot = s.slots.get_mut(&slot_id).unwrap();
                slot.seq_len += 1;
                slot.tail_tokens.push(tok);
                slot.tail_tokens.len() == page_tokens
            };

            if block_completed {
                let (parent_hash, parent_radix, block_tokens) = {
                    let slot = s.slots.get_mut(&slot_id).unwrap();
                    let toks = std::mem::take(&mut slot.tail_tokens);
                    (slot.last_full_block_hash, slot.last_full_radix_node, toks)
                };
                let block_hash = compute_block_hash(parent_hash, overlay_id, &block_tokens);
                s.pages.get_mut(&active_page_id).unwrap().content_hash = Some(block_hash);

                let new_radix_node = if s.config.external_gpu_arena {
                    // External GPU arena (`BarbatosEngine`) owns real VRAM pages and manages prefix
                    // sharing via CoW `warm_sessions`; skipping dead CPU radix retention allows O(1)
                    // page reclamation on `free_slot` and avoids dummy-zero RAM/NVMe spills!
                    None
                } else {
                    let active_refs = s.pages[&active_page_id].refcount;
                    match s.radix.insert_block(
                        parent_radix,
                        overlay_id,
                        block_hash,
                        active_page_id,
                        active_refs,
                        tick,
                    ) {
                        RadixInsertOutcome::Inserted(nid) => {
                            s.pages.get_mut(&active_page_id).unwrap().radix_node = Some(nid);
                            completed_blocks_indexed += 1;
                            Some(nid)
                        }
                        RadixInsertOutcome::AlreadyPresent { node_id, .. } => {
                            // Existing prefix node already caches this block; chain future blocks off it
                            // without clobbering the existing PageId binding.
                            Some(node_id)
                        }
                    }
                };

                let slot = s.slots.get_mut(&slot_id).unwrap();
                slot.last_full_block_hash = block_hash;
                slot.last_full_radix_node = new_radix_node;
            }
        }

        s.sync_gauge_telemetry();
        let new_seq_len = s.slots[&slot_id].seq_len;
        Ok(AppendResult {
            new_seq_len,
            allocated_pages,
            cow_splits,
            completed_blocks_indexed,
        })
    }

    /// Prepares GPU pages for speculative multi-token verification (`extra_tokens`, e.g. 8)
    /// without mutating `slot.seq_len` or indexing unverified draft tokens into the Radix tree.
    ///
    /// CoW-splits any shared partial tail page, allocates any extra GPU pages needed so the CUDA
    /// verify pass can write KV directly to physical GPU slots, and returns
    /// `(reserved_pages, gpu_page_ids, page_encodings)`.
    /// Always pair with [`KvManager::commit_spec_verify`] or [`KvManager::abort_spec_verify`]
    /// to adopt used pages and release leftovers.
    pub fn begin_spec_verify(
        &self,
        slot_id: SlotId,
        extra_tokens: usize,
    ) -> Result<(Vec<PageId>, Vec<u32>, Vec<u8>)> {
        let mut s = self.inner.write();
        let page_tokens = s.config.page_tokens;

        let (seq_len, overlay_id, pinned_hot, slot_pages_snapshot) = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            (
                slot.seq_len,
                slot.overlay_id,
                slot.pinned_hot,
                slot.pages.clone(),
            )
        };
        let mut exclude: HashSet<PageId> = slot_pages_snapshot.iter().copied().collect();
        let tail_page_opt = slot_pages_snapshot.last().copied();

        // Ensure any partial tail page is private (refcount == 1) and resident on GPU before speculative writes!
        let tail_offset = seq_len % page_tokens;
        if tail_offset != 0 {
            if let Some(tail_pid) = tail_page_opt {
                let (tail_refcount, tail_tier, tail_encoding, tail_token_count, tail_gpu_slot) = {
                    let m = s
                        .pages
                        .get(&tail_pid)
                        .ok_or(KvError::PageNotFound(tail_pid))?;
                    (m.refcount, m.tier, m.encoding, m.token_count, m.gpu_slot)
                };
                if tail_refcount > 1 {
                    let new_tail_pid = if tail_tier == PageTier::GpuVram {
                        s.ensure_gpu_slots(1, &exclude)?;
                        let src_gpu_slot = tail_gpu_slot.ok_or_else(|| {
                            KvError::Internal(format!(
                                "GpuVram tail {:?} missing gpu_slot",
                                tail_pid
                            ))
                        })?;
                        let dst_gpu_slot = s.gpu.clone_slot_d2d(src_gpu_slot)?;
                        let tail_meta = s.pages[&tail_pid].clone();
                        let pid = s.alloc_logical_page_id();
                        let tick = s.next_tick();
                        s.pages.insert(
                            pid,
                            PageMeta {
                                page_id: pid,
                                refcount: 1,
                                tier: PageTier::GpuVram,
                                encoding: tail_meta.encoding,
                                token_count: tail_meta.token_count,
                                content_hash: None,
                                overlay_id,
                                last_access: tick,
                                slot_pin_count: u32::from(pinned_hot),
                                explicit_pin: false,
                                byte_len: tail_meta.byte_len,
                                checksum: tail_meta.checksum,
                                gpu_slot: Some(dst_gpu_slot),
                                ram_slot: None,
                                nvme_slab: None,
                                radix_node: None,
                            },
                        );
                        s.add_tier_metrics(
                            PageTier::GpuVram,
                            tail_meta.encoding,
                            tail_meta.byte_len,
                        );
                        pid
                    } else {
                        let tail_bytes = s.read_page_bytes(tail_pid)?;
                        let pid = s.alloc_gpu_page(
                            overlay_id,
                            pinned_hot,
                            tail_encoding,
                            Some(&tail_bytes),
                            &exclude,
                        )?;
                        s.pages.get_mut(&pid).unwrap().token_count = tail_token_count;
                        pid
                    };
                    let tick = s.next_tick();
                    if pinned_hot {
                        s.dec_slot_pin(tail_pid);
                    }
                    s.dec_page_ref(tail_pid, tick)?;
                    *s.slots.get_mut(&slot_id).unwrap().pages.last_mut().unwrap() = new_tail_pid;
                    exclude.remove(&tail_pid);
                    exclude.insert(new_tail_pid);
                    s.telemetry.cow_splits += 1;
                } else if tail_tier != PageTier::GpuVram {
                    s.restore_page_to_gpu_internal(tail_pid, &exclude)?;
                }
            }
        }

        let current_pages = s.slots[&slot_id].pages.len();
        let needed_pages = (seq_len + extra_tokens).div_ceil(page_tokens);
        let extra_needed = needed_pages.saturating_sub(current_pages);
        let mut reserved = Vec::with_capacity(extra_needed);
        for _ in 0..extra_needed {
            match s.alloc_gpu_page(overlay_id, false, PageEncoding::Fp8Exact, None, &exclude) {
                Ok(pid) => {
                    exclude.insert(pid);
                    reserved.push(pid);
                }
                Err(err) => {
                    for rpid in reserved {
                        let tick = s.next_tick();
                        let _ = s.dec_page_ref(rpid, tick);
                    }
                    s.sync_gauge_telemetry();
                    return Err(err);
                }
            }
        }

        let build_table = (|| -> Result<(Vec<u32>, Vec<u8>)> {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            let mut gpu_page_ids = Vec::with_capacity(slot.pages.len() + reserved.len());
            let mut encodings = Vec::with_capacity(slot.pages.len() + reserved.len());
            for &pid in slot.pages.iter().chain(reserved.iter()) {
                let meta = s.pages.get(&pid).ok_or(KvError::PageNotFound(pid))?;
                if meta.tier != PageTier::GpuVram {
                    return Err(KvError::PageNotResidentOnGpu {
                        page_id: pid,
                        tier: meta.tier,
                    });
                }
                let gslot = meta.gpu_slot.ok_or_else(|| {
                    KvError::Internal(format!("GpuVram page {:?} missing gpu_slot", pid))
                })?;
                gpu_page_ids.push(gslot);
                encodings.push(meta.encoding.to_cuda() as u8);
            }
            Ok((gpu_page_ids, encodings))
        })();

        match build_table {
            Ok((gpu_page_ids, encodings)) => {
                s.sync_gauge_telemetry();
                Ok((reserved, gpu_page_ids, encodings))
            }
            Err(err) => {
                for rpid in reserved {
                    let tick = s.next_tick();
                    let _ = s.dec_page_ref(rpid, tick);
                }
                s.sync_gauge_telemetry();
                Err(err)
            }
        }
    }

    /// Releases all pages previously reserved by [`KvManager::begin_spec_verify`] when
    /// GPU speculative verification fails or is aborted before commit.
    pub fn abort_spec_verify(&self, reserved_pages: &[PageId]) {
        let mut s = self.inner.write();
        for &pid in reserved_pages {
            let tick = s.next_tick();
            let _ = s.dec_page_ref(pid, tick);
        }
        s.sync_gauge_telemetry();
    }

    /// Commits `accepted_tokens` after speculative verification, adopting the physical GPU pages
    /// from `reserved_pages` in order (zero-copy!) and releasing any unused tail pages.
    pub fn commit_spec_verify(
        &self,
        slot_id: SlotId,
        accepted_tokens: &[u32],
        reserved_pages: Vec<PageId>,
    ) -> Result<AppendResult> {
        let mut s = self.inner.write();
        let mut res_iter = reserved_pages.into_iter().peekable();

        let outcome: Result<AppendResult> = (|| {
            let page_tokens = s.config.page_tokens;
            let (overlay_id, pinned_hot, micro_id) = {
                let slot = s
                    .slots
                    .get(&slot_id)
                    .ok_or(KvError::SlotNotFound(slot_id))?;
                (slot.overlay_id, slot.pinned_hot, slot.micro_state_id)
            };

            let mut allocated_pages = 0usize;
            let mut completed_blocks_indexed = 0usize;

            for &tok in accepted_tokens {
                let cur_seq_len = s.slots[&slot_id].seq_len;
                let pos_in_page = cur_seq_len % page_tokens;

                let active_page_id = if pos_in_page == 0 {
                    let new_pid = if let Some(&rpid) = res_iter.peek() {
                        let meta = s.pages.get(&rpid).ok_or(KvError::PageNotFound(rpid))?;
                        if meta.tier != PageTier::GpuVram {
                            return Err(KvError::PageNotResidentOnGpu {
                                page_id: rpid,
                                tier: meta.tier,
                            });
                        }
                        if meta.refcount != 1 || meta.radix_node.is_some() || meta.token_count != 0
                        {
                            return Err(KvError::InvalidOperation(format!(
                                "reserved page {:?} is not an exclusive empty page (refcount={}, radix={}, tokens={})",
                                rpid,
                                meta.refcount,
                                meta.radix_node.is_some(),
                                meta.token_count
                            )));
                        }
                        let adopted = res_iter.next().unwrap();
                        if pinned_hot {
                            s.inc_slot_pin(adopted);
                        }
                        adopted
                    } else {
                        let exclude: HashSet<PageId> =
                            s.slots[&slot_id].pages.iter().copied().collect();
                        s.alloc_gpu_page(
                            overlay_id,
                            pinned_hot,
                            PageEncoding::Fp8Exact,
                            None,
                            &exclude,
                        )?
                    };
                    s.slots.get_mut(&slot_id).unwrap().pages.push(new_pid);
                    allocated_pages += 1;
                    new_pid
                } else {
                    let tail_pid = *s.slots[&slot_id].pages.last().ok_or_else(|| {
                        KvError::Internal(format!(
                            "slot {slot_id} missing tail page at seq_len={cur_seq_len}"
                        ))
                    })?;
                    let meta = s
                        .pages
                        .get(&tail_pid)
                        .ok_or(KvError::PageNotFound(tail_pid))?;
                    if meta.refcount > 1 || meta.radix_node.is_some() {
                        return Err(KvError::InvalidOperation(format!(
                            "cannot commit speculative tokens into shared/indexed tail page {:?} (refcount={})",
                            tail_pid, meta.refcount
                        )));
                    }
                    if meta.tier != PageTier::GpuVram {
                        return Err(KvError::PageNotResidentOnGpu {
                            page_id: tail_pid,
                            tier: meta.tier,
                        });
                    }
                    tail_pid
                };

                let tick = s.next_tick();
                let gpu_slot = {
                    let meta = s
                        .pages
                        .get(&active_page_id)
                        .ok_or(KvError::PageNotFound(active_page_id))?;
                    if meta.tier != PageTier::GpuVram {
                        return Err(KvError::PageNotResidentOnGpu {
                            page_id: active_page_id,
                            tier: meta.tier,
                        });
                    }
                    meta.gpu_slot.ok_or_else(|| {
                        KvError::Internal(format!(
                            "active tail page {:?} missing gpu_slot",
                            active_page_id
                        ))
                    })?
                };
                let new_crc_opt = s.gpu.stamp_simulated_token(
                    gpu_slot,
                    pos_in_page,
                    page_tokens,
                    tok,
                    overlay_id,
                )?;

                {
                    let meta = s.pages.get_mut(&active_page_id).unwrap();
                    meta.token_count += 1;
                    meta.last_access = tick;
                    if let Some(crc) = new_crc_opt {
                        meta.checksum = crc;
                    }
                }

                s.micro_states.advance_token(micro_id, cur_seq_len, tok)?;

                let block_completed = {
                    let slot = s.slots.get_mut(&slot_id).unwrap();
                    slot.seq_len += 1;
                    slot.tail_tokens.push(tok);
                    slot.tail_tokens.len() == page_tokens
                };

                if block_completed {
                    let (parent_hash, parent_radix, block_tokens) = {
                        let slot = s.slots.get_mut(&slot_id).unwrap();
                        let toks = std::mem::take(&mut slot.tail_tokens);
                        (slot.last_full_block_hash, slot.last_full_radix_node, toks)
                    };
                    let block_hash = compute_block_hash(parent_hash, overlay_id, &block_tokens);
                    s.pages.get_mut(&active_page_id).unwrap().content_hash = Some(block_hash);

                    let new_radix_node = if s.config.external_gpu_arena {
                        None
                    } else {
                        let active_refs = s.pages[&active_page_id].refcount;
                        match s.radix.insert_block(
                            parent_radix,
                            overlay_id,
                            block_hash,
                            active_page_id,
                            active_refs,
                            tick,
                        ) {
                            RadixInsertOutcome::Inserted(nid) => {
                                s.pages.get_mut(&active_page_id).unwrap().radix_node = Some(nid);
                                completed_blocks_indexed += 1;
                                Some(nid)
                            }
                            RadixInsertOutcome::AlreadyPresent { node_id, .. } => Some(node_id),
                        }
                    };

                    let slot = s.slots.get_mut(&slot_id).unwrap();
                    slot.last_full_block_hash = block_hash;
                    slot.last_full_radix_node = new_radix_node;
                }
            }

            let new_seq_len = s.slots[&slot_id].seq_len;
            Ok(AppendResult {
                new_seq_len,
                allocated_pages,
                cow_splits: 0,
                completed_blocks_indexed,
            })
        })();

        // Always release any leftover reserved pages (whether commit succeeded or errored).
        let mut cleanup_err = None;
        for unused_pid in res_iter {
            let tick = s.next_tick();
            if let Err(err) = s.dec_page_ref(unused_pid, tick) {
                if cleanup_err.is_none() {
                    cleanup_err = Some(err);
                }
            }
        }
        s.sync_gauge_telemetry();

        match outcome {
            Ok(res) => {
                if let Some(err) = cleanup_err {
                    return Err(err);
                }
                Ok(res)
            }
            Err(err) => Err(err),
        }
    }

    /// Captures an O(1) CoW snapshot of `slot_id` (refcount bump + micro-state clone).
    pub fn snapshot_slot(&self, slot_id: SlotId) -> Result<KvSnapshot> {
        let mut s = self.inner.write();
        let (micro_src, pages, seq_len, tail_tokens, last_hash, last_radix) = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            (
                slot.micro_state_id,
                slot.pages.clone(),
                slot.seq_len,
                slot.tail_tokens.clone(),
                slot.last_full_block_hash,
                slot.last_full_radix_node,
            )
        };

        // TIR snapshots are allowed to draw from `reserve_slots`.
        let snap_micro_id = s.micro_states.clone_state(micro_src, false)?;
        let tick = s.next_tick();
        for &pid in &pages {
            s.inc_page_ref(pid, tick)?;
        }

        s.next_snapshot_id += 1;
        let snapshot_id = s.next_snapshot_id;
        let handle = KvSnapshot {
            snapshot_id,
            slot_id,
            seq_len,
            page_count: pages.len(),
            micro_state_id: snap_micro_id,
        };
        s.snapshots.insert(
            snapshot_id,
            SnapshotRecord {
                handle,
                pages,
                tail_tokens,
                last_full_block_hash: last_hash,
                last_full_radix_node: last_radix,
            },
        );
        s.sync_gauge_telemetry();
        debug!(slot_id, snapshot_id, seq_len, "captured KV snapshot");
        Ok(handle)
    }

    /// Rolls back `slot_id` to `snapshot` in O(1) per page (refcount rewind + micro-state restore).
    ///
    /// Returns the exact number of tokens reclaimed (`old_seq_len - snapshot.seq_len`).
    /// The snapshot itself remains valid for retry until [`KvManager::release_snapshot`] or
    /// [`KvManager::free_slot`] is called.
    pub fn rollback_slot(&self, slot_id: SlotId, snapshot: &KvSnapshot) -> Result<usize> {
        let mut s = self.inner.write();
        if snapshot.slot_id != slot_id {
            return Err(KvError::SnapshotSlotMismatch {
                expected: snapshot.slot_id,
                actual: slot_id,
            });
        }
        let rec = s
            .snapshots
            .get(&snapshot.snapshot_id)
            .ok_or(KvError::SnapshotNotFound(snapshot.snapshot_id))?
            .clone();

        let (old_pages, old_seq_len, slot_micro_id, pinned_hot) = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            (
                slot.pages.clone(),
                slot.seq_len,
                slot.micro_state_id,
                slot.pinned_hot,
            )
        };

        let tick = s.next_tick();

        // Increment snapshot page refs BEFORE decrementing current slot page refs so shared
        // prefix pages never momentarily drop to refcount 0.
        for &pid in &rec.pages {
            s.inc_page_ref(pid, tick)?;
            if pinned_hot {
                s.inc_slot_pin(pid);
            }
        }
        for pid in old_pages {
            if pinned_hot {
                s.dec_slot_pin(pid);
            }
            s.dec_page_ref(pid, tick)?;
        }

        s.micro_states
            .copy_into(slot_micro_id, rec.handle.micro_state_id)?;

        let slot = s.slots.get_mut(&slot_id).expect("validated slot");
        slot.pages = rec.pages;
        slot.seq_len = rec.handle.seq_len;
        slot.tail_tokens = rec.tail_tokens;
        slot.last_full_block_hash = rec.last_full_block_hash;
        slot.last_full_radix_node = rec.last_full_radix_node;

        let reclaimed = old_seq_len.saturating_sub(rec.handle.seq_len);
        s.telemetry.rollbacks += 1;
        s.telemetry.tokens_reclaimed_by_rollback += reclaimed as u64;
        s.sync_gauge_telemetry();
        debug!(
            slot_id,
            snapshot_id = snapshot.snapshot_id,
            reclaimed_tokens = reclaimed,
            "rolled back KV slot"
        );
        Ok(reclaimed)
    }

    /// Explicitly releases a previously captured [`KvSnapshot`], reclaiming its micro-state and page refs.
    pub fn release_snapshot(&self, snapshot: KvSnapshot) -> Result<()> {
        let mut s = self.inner.write();
        s.release_snapshot_internal(snapshot.snapshot_id)
    }

    /// Forks `parent_slot_id` in O(1) via CoW page-table refcount bump + micro-state clone.
    ///
    /// Strictly enforces `config.reserve_slots` so speculative forks cannot starve TIR snapshots.
    pub fn fork_slot(&self, parent_slot_id: SlotId) -> Result<SlotKvHandle> {
        let mut s = self.inner.write();
        let parent = s
            .slots
            .get(&parent_slot_id)
            .ok_or(KvError::SlotNotFound(parent_slot_id))?
            .clone();

        // Enforce reserve_slots guard BEFORE bumping any refcounts.
        let child_micro_id = s.micro_states.clone_state(parent.micro_state_id, true)?;
        let tick = s.next_tick();
        for &pid in &parent.pages {
            s.inc_page_ref(pid, tick)?;
            if parent.pinned_hot {
                s.inc_slot_pin(pid);
            }
        }

        s.next_slot_id += 1;
        let child_slot_id = s.next_slot_id;
        s.slots.insert(
            child_slot_id,
            SlotState {
                slot_id: child_slot_id,
                micro_state_id: child_micro_id,
                overlay_id: parent.overlay_id,
                pages: parent.pages,
                seq_len: parent.seq_len,
                tail_tokens: parent.tail_tokens,
                last_full_block_hash: parent.last_full_block_hash,
                last_full_radix_node: parent.last_full_radix_node,
                pinned_hot: parent.pinned_hot,
            },
        );
        s.telemetry.cow_forks += 1;
        s.sync_gauge_telemetry();
        debug!(
            parent_slot_id,
            child_slot_id,
            seq_len = parent.seq_len,
            "forked KV slot via CoW"
        );
        Ok(SlotKvHandle {
            slot_id: child_slot_id,
            micro_state_id: child_micro_id,
            overlay_id: parent.overlay_id,
        })
    }

    /// Compacts a single page (`Fp8Exact -> LoopResidualInt2 -> LoopAnchorShared`) in its current tier.
    ///
    /// Returns bytes saved by the compaction.
    pub fn compact_page(&self, page_id: PageId, target_encoding: PageEncoding) -> Result<usize> {
        let mut s = self.inner.write();
        s.compact_page_internal(page_id, target_encoding)
    }

    /// Folds (compacts) a contiguous range of logical pages in `slot_id` to `target_encoding`.
    ///
    /// Pages already at or beyond `target_encoding` are skipped cleanly.
    /// Returns total bytes saved across the range.
    pub fn fold_slot_range(
        &self,
        slot_id: SlotId,
        page_range: Range<usize>,
        target_encoding: PageEncoding,
    ) -> Result<usize> {
        let mut s = self.inner.write();
        let page_ids = {
            let slot = s
                .slots
                .get(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            if page_range.start > page_range.end || page_range.end > slot.pages.len() {
                return Err(KvError::InvalidPageRange {
                    start: page_range.start,
                    end: page_range.end,
                    len: slot.pages.len(),
                });
            }
            slot.pages[page_range].to_vec()
        };

        let mut total_saved = 0usize;
        for pid in page_ids {
            let cur = s.pages[&pid].encoding;
            if cur.can_compact_to(target_encoding) {
                total_saved += s.compact_page_internal(pid, target_encoding)?;
            }
        }
        Ok(total_saved)
    }

    /// Evicts up to `max_pages` coldest non-pinned GPU pages down the hierarchy (`GPU -> RAM -> NVMe`).
    ///
    /// Returns the number of pages migrated off GPU.
    pub fn evict_cold_pages(&self, max_pages: usize) -> Result<usize> {
        let mut s = self.inner.write();
        let empty = HashSet::new();
        let mut moved = 0usize;
        while moved < max_pages {
            let Some(cold_gpu) = s.coldest_page_on_tier(PageTier::GpuVram, &empty) else {
                break;
            };
            s.spill_gpu_to_ram_internal(cold_gpu, &empty)?;
            moved += 1;
        }
        Ok(moved)
    }

    /// Evicts up to `max_pages` coldest non-pinned Host RAM pages down to the NVMe slab store (`RAM -> NVMe`).
    pub fn evict_cold_ram_pages(&self, max_pages: usize) -> Result<usize> {
        let mut s = self.inner.write();
        let empty = HashSet::new();
        let mut moved = 0usize;
        while moved < max_pages {
            let Some(cold_ram) = s.coldest_page_on_tier(PageTier::HostRam, &empty) else {
                break;
            };
            s.spill_ram_to_nvme_internal(cold_ram)?;
            moved += 1;
        }
        Ok(moved)
    }

    /// Evicts up to `max_pages` unreferenced cached pages from [`RadixPrefixTree`] in LRU order.
    pub fn evict_radix_lru(&self, max_pages: usize) -> Result<usize> {
        let mut s = self.inner.write();
        s.evict_radix_lru_internal(max_pages, false, &HashSet::new())
    }

    /// Drops all unreferenced cached pages from [`RadixPrefixTree`] immediately.
    pub fn clear_unreferenced_radix(&self) -> Result<usize> {
        let mut s = self.inner.write();
        let count = s.radix.unreferenced_len();
        s.evict_radix_lru_on_tier(count, None, &HashSet::new(), false)
    }

    /// Promotes `page_id` back to `PageTier::GpuVram` (`NVMe -> RAM -> GPU` or `RAM -> GPU`).
    pub fn restore_page_to_gpu(&self, page_id: PageId) -> Result<()> {
        let mut s = self.inner.write();
        s.restore_page_to_gpu_internal(page_id, &HashSet::new())
    }

    /// Restores every spilled page of `slot_id` back to `PageTier::GpuVram` so CUDA kernels can run.
    pub fn ensure_slot_resident_on_gpu(&self, slot_id: SlotId) -> Result<usize> {
        let mut s = self.inner.write();
        let pages = s
            .slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?
            .pages
            .clone();
        let pin_set: HashSet<PageId> = pages.iter().copied().collect();
        let mut restored = 0usize;
        for pid in pages {
            if s.pages[&pid].tier != PageTier::GpuVram {
                s.restore_page_to_gpu_internal(pid, &pin_set)?;
                restored += 1;
            }
        }
        Ok(restored)
    }

    /// Returns `(page_ids, page_encodings)` ready for CUDA paged full-attention kernels
    /// (`barbatos_paged_full_attn_f32` / `BarbatosPagedKvView`).
    ///
    /// Each `u32` in `page_ids` is the physical GPU VRAM slot index (`0..max_gpu_pages`), and
    /// each `u8` in `page_encodings` matches [`barbatos_cuda_sys::BarbatosKvEncoding`]
    /// (`0=Fp8Exact, 1=LoopResidualInt2, 2=LoopAnchorShared`).
    pub fn page_table_for_cuda(&self, slot_id: SlotId) -> Result<(Vec<u32>, Vec<u8>)> {
        let s = self.inner.read();
        let slot = s
            .slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?;
        let mut gpu_page_ids = Vec::with_capacity(slot.pages.len());
        let mut encodings = Vec::with_capacity(slot.pages.len());
        for &pid in &slot.pages {
            let meta = s.pages.get(&pid).ok_or(KvError::PageNotFound(pid))?;
            if meta.tier != PageTier::GpuVram {
                return Err(KvError::PageNotResidentOnGpu {
                    page_id: pid,
                    tier: meta.tier,
                });
            }
            gpu_page_ids.push(meta.gpu_slot.expect("GpuVram page missing gpu_slot"));
            encodings.push(meta.encoding.to_cuda() as u8);
        }
        Ok((gpu_page_ids, encodings))
    }

    // ---- Introspection, Pinning, and Direct Payload I/O Helpers ----

    pub fn slot_seq_len(&self, slot_id: SlotId) -> Result<usize> {
        let s = self.inner.read();
        Ok(s.slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?
            .seq_len)
    }

    pub fn slot_pages(&self, slot_id: SlotId) -> Result<Vec<PageId>> {
        let s = self.inner.read();
        Ok(s.slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?
            .pages
            .clone())
    }

    pub fn page_meta(&self, page_id: PageId) -> Option<PageMeta> {
        self.inner.read().pages.get(&page_id).cloned()
    }

    pub fn set_page_pinned_hot(&self, page_id: PageId, pinned: bool) -> Result<()> {
        let mut s = self.inner.write();
        let meta = s
            .pages
            .get_mut(&page_id)
            .ok_or(KvError::PageNotFound(page_id))?;
        meta.explicit_pin = pinned;
        Ok(())
    }

    pub fn set_slot_pinned_hot(&self, slot_id: SlotId, pinned: bool) -> Result<()> {
        let mut s = self.inner.write();
        let (changed, pages) = {
            let slot = s
                .slots
                .get_mut(&slot_id)
                .ok_or(KvError::SlotNotFound(slot_id))?;
            let changed = slot.pinned_hot != pinned;
            slot.pinned_hot = pinned;
            (changed, slot.pages.clone())
        };
        if changed {
            for pid in pages {
                if pinned {
                    s.inc_slot_pin(pid);
                } else {
                    s.dec_slot_pin(pid);
                }
            }
        }
        Ok(())
    }

    /// Reads the verified byte payload of `page_id` from whichever tier it currently resides on.
    pub fn read_page_payload(&self, page_id: PageId) -> Result<Vec<u8>> {
        self.inner.read().read_page_bytes(page_id)
    }

    /// Writes a byte payload directly into `page_id` (must match current encoding byte length
    /// and belong exclusively to a single unindexed page).
    pub fn write_page_payload(&self, page_id: PageId, data: &[u8]) -> Result<()> {
        let mut s = self.inner.write();
        let (expected_len, tier, encoding, gpu_slot, ram_slot, nvme_slab) = {
            let meta = s
                .pages
                .get(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            if meta.refcount > 1 || meta.radix_node.is_some() {
                return Err(KvError::InvalidOperation(format!(
                    "cannot mutate shared or radix-indexed page {:?} in place (refcount={}, radix={})",
                    page_id,
                    meta.refcount,
                    meta.radix_node.is_some()
                )));
            }
            (
                meta.byte_len,
                meta.tier,
                meta.encoding,
                meta.gpu_slot,
                meta.ram_slot,
                meta.nvme_slab,
            )
        };
        if data.len() != expected_len {
            return Err(KvError::PayloadSizeMismatch {
                expected: expected_len,
                actual: data.len(),
            });
        }
        let crc = match tier {
            PageTier::GpuVram => {
                s.gpu
                    .write_slot(gpu_slot.expect("GpuVram page missing gpu_slot"), data)?;
                page_checksum(data)
            }
            PageTier::HostRam => s.ram.overwrite_slot(
                ram_slot.expect("HostRam page missing ram_slot"),
                encoding,
                data,
            )?,
            PageTier::NvmeSlab => {
                let nvme = s.nvme.as_mut().ok_or(KvError::OutOfNvmeSlabs)?;
                nvme.overwrite_slab(
                    nvme_slab.expect("NvmeSlab page missing nvme_slab"),
                    encoding,
                    data,
                )?
            }
        };
        let tick = s.next_tick();
        let meta = s.pages.get_mut(&page_id).unwrap();
        meta.checksum = crc;
        meta.last_access = tick;
        Ok(())
    }

    pub fn read_slot_micro_state(&self, slot_id: SlotId) -> Result<Vec<u8>> {
        let s = self.inner.read();
        let micro_id = s
            .slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?
            .micro_state_id;
        Ok(s.micro_states.read_state(micro_id)?.to_vec())
    }

    pub fn write_slot_micro_state(&self, slot_id: SlotId, data: &[u8]) -> Result<()> {
        let mut s = self.inner.write();
        let micro_id = s
            .slots
            .get(&slot_id)
            .ok_or(KvError::SlotNotFound(slot_id))?
            .micro_state_id;
        s.micro_states.write_state(micro_id, data)
    }

    /// Exhaustively audits every internal invariant (refcounts, radix tree, tier residency,
    /// micro-state pool, and telemetry accuracy).
    pub fn verify_invariants(&self) -> std::result::Result<(), String> {
        let s = self.inner.read();
        s.radix.verify_invariants()?;

        // 1. Recompute exact page refcounts and slot pin counts across all slots and snapshots.
        let mut expected_refs: HashMap<PageId, u32> = HashMap::new();
        let mut expected_slot_pins: HashMap<PageId, u32> = HashMap::new();
        for (&sid, slot) in &s.slots {
            if slot.slot_id != sid {
                return Err(format!("slot id mismatch: {sid} vs {}", slot.slot_id));
            }
            let expected_pages = slot.seq_len.div_ceil(s.config.page_tokens);
            if slot.pages.len() != expected_pages {
                return Err(format!(
                    "slot {sid} page count mismatch: seq_len={} pages={} expected={}",
                    slot.seq_len,
                    slot.pages.len(),
                    expected_pages
                ));
            }
            if slot.tail_tokens.len() != slot.seq_len % s.config.page_tokens {
                return Err(format!(
                    "slot {sid} tail_tokens len mismatch: {} vs {}",
                    slot.tail_tokens.len(),
                    slot.seq_len % s.config.page_tokens
                ));
            }
            for &pid in &slot.pages {
                *expected_refs.entry(pid).or_insert(0) += 1;
                if slot.pinned_hot {
                    *expected_slot_pins.entry(pid).or_insert(0) += 1;
                }
            }
        }
        for (&snap_id, rec) in &s.snapshots {
            if rec.handle.snapshot_id != snap_id {
                return Err(format!("snapshot id mismatch: {snap_id}"));
            }
            for &pid in &rec.pages {
                *expected_refs.entry(pid).or_insert(0) += 1;
            }
        }

        // 2. Verify every page's refcount, radix link, tier exclusivity, and byte counts.
        let mut gpu_fp8 = 0usize;
        let mut gpu_res2 = 0usize;
        let mut gpu_shared = 0usize;
        let mut gpu_bytes = 0u64;
        let mut ram_pages = 0usize;
        let mut nvme_pages = 0usize;

        for (&pid, meta) in &s.pages {
            if meta.page_id != pid {
                return Err(format!("page_id mismatch: {:?} vs {:?}", pid, meta.page_id));
            }
            let exp_ref = expected_refs.get(&pid).copied().unwrap_or(0);
            if meta.refcount != exp_ref {
                return Err(format!(
                    "refcount drift on {:?}: stored={}, expected={}",
                    pid, meta.refcount, exp_ref
                ));
            }
            let exp_pins = expected_slot_pins.get(&pid).copied().unwrap_or(0);
            if meta.slot_pin_count != exp_pins {
                return Err(format!(
                    "slot_pin_count drift on {:?}: stored={}, expected={}",
                    pid, meta.slot_pin_count, exp_pins
                ));
            }
            if meta.refcount == 0 && meta.radix_node.is_none() {
                return Err(format!("leaked unreferenced page {:?}", pid));
            }
            if let Some(nid) = meta.radix_node {
                if s.radix.node_page(nid) != Some(pid) {
                    return Err(format!(
                        "radix node {:?} does not point back to {:?}",
                        nid, pid
                    ));
                }
                if s.radix.node_active_refs(nid) != Some(meta.refcount) {
                    return Err(format!(
                        "radix active_refs mismatch for {:?}: radix={:?}, page={}",
                        pid,
                        s.radix.node_active_refs(nid),
                        meta.refcount
                    ));
                }
            }
            let expected_len = s.config.compaction_layout.page_bytes(meta.encoding);
            if meta.byte_len != expected_len {
                return Err(format!(
                    "byte_len mismatch on {:?}: {} vs {}",
                    pid, meta.byte_len, expected_len
                ));
            }
            match meta.tier {
                PageTier::GpuVram => {
                    if meta.gpu_slot.is_none()
                        || meta.ram_slot.is_some()
                        || meta.nvme_slab.is_some()
                    {
                        return Err(format!("invalid tier slots for GpuVram page {:?}", pid));
                    }
                    match meta.encoding {
                        PageEncoding::Fp8Exact => gpu_fp8 += 1,
                        PageEncoding::LoopResidualInt2 => gpu_res2 += 1,
                        PageEncoding::LoopAnchorShared => gpu_shared += 1,
                    }
                    gpu_bytes += meta.byte_len as u64;
                }
                PageTier::HostRam => {
                    if meta.gpu_slot.is_some()
                        || meta.ram_slot.is_none()
                        || meta.nvme_slab.is_some()
                    {
                        return Err(format!("invalid tier slots for HostRam page {:?}", pid));
                    }
                    ram_pages += 1;
                }
                PageTier::NvmeSlab => {
                    if meta.gpu_slot.is_some()
                        || meta.ram_slot.is_some()
                        || meta.nvme_slab.is_none()
                    {
                        return Err(format!("invalid tier slots for NvmeSlab page {:?}", pid));
                    }
                    nvme_pages += 1;
                }
            }
        }

        for &pid in expected_refs.keys() {
            if !s.pages.contains_key(&pid) {
                return Err(format!("dangling reference to freed page {:?}", pid));
            }
        }

        // 3. Verify pool & telemetry accounting.
        let gpu_used = gpu_fp8 + gpu_res2 + gpu_shared;
        if gpu_used + s.gpu.free_slots() != s.gpu.capacity() {
            return Err(format!(
                "GPU slot leak: used={}, free={}, cap={}",
                gpu_used,
                s.gpu.free_slots(),
                s.gpu.capacity()
            ));
        }
        if ram_pages != s.ram.used_slots() {
            return Err(format!(
                "RAM slot leak: tracked={}, pool={}",
                ram_pages,
                s.ram.used_slots()
            ));
        }
        let nvme_used = s.nvme.as_ref().map_or(0, |n| n.used_slabs());
        if nvme_pages != nvme_used {
            return Err(format!(
                "NVMe slab leak: tracked={}, store={}",
                nvme_pages, nvme_used
            ));
        }
        if s.slots.len() + s.snapshots.len() != s.micro_states.used() {
            return Err(format!(
                "micro-state leak: slots={} + snaps={} != used={}",
                s.slots.len(),
                s.snapshots.len(),
                s.micro_states.used()
            ));
        }

        let t = &s.telemetry;
        if t.gpu_fp8_pages != gpu_fp8
            || t.gpu_res2_pages != gpu_res2
            || t.gpu_shared_pages != gpu_shared
            || t.ram_pages != ram_pages
            || t.nvme_pages != nvme_pages
            || t.gpu_bytes_used != gpu_bytes
            || t.total_allocated_pages != s.pages.len()
            || t.free_gpu_pages != s.gpu.free_slots()
            || t.radix_cached_pages != s.radix.len()
            || t.active_slots != s.slots.len()
            || t.active_micro_states != s.micro_states.used()
            || t.active_snapshots != s.snapshots.len()
        {
            return Err(format!("telemetry gauge mismatch: {:?}", t));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_slab_path(name: &str) -> PathBuf {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "barbatos_kv_mgr_{}_{}_{}.slab",
            std::process::id(),
            name,
            n
        ))
    }

    fn compact_test_config(
        max_gpu: usize,
        max_ram: usize,
        max_nvme: usize,
        micro_cap: usize,
        reserve: usize,
        tag: &str,
    ) -> KvConfig {
        KvConfig {
            page_tokens: 16,
            max_gpu_pages: max_gpu,
            max_ram_pages: max_ram,
            max_nvme_pages: max_nvme,
            nvme_slab_path: (max_nvme > 0).then(|| test_slab_path(tag)),
            nvme_remove_on_drop: true,
            micro_state_capacity: micro_cap,
            reserve_slots: reserve,
            micro_state_logical_bytes: DEFAULT_MICRO_STATE_BYTES,
            micro_state_sim_bytes: 32,
            use_cuda: false,
            external_gpu_arena: false,
            use_pinned_ram: false,
            // 8 visits * 256 B = 2048 B FP8, 1344 B LoopResidualInt2, 1024 B LoopAnchorShared
            compaction_layout: CompactionLayout::custom_inkling_scaled(256, 64).unwrap(),
        }
    }

    #[test]
    fn from_inkling_geometry_computes_exact_budget() {
        let mut swa_pattern = vec![true; 24];
        for l in [5, 11, 17, 23] {
            swa_pattern[l] = false;
        }
        let (visits, num_full, num_swa) =
            LoopModelGeometry::build_visits(24, 6, 18, 3, &swa_pattern);
        assert_eq!(visits.len(), 48);
        assert_eq!(num_full, 8);
        assert_eq!(num_swa, 40);

        let geom = LoopModelGeometry {
            arch: barbatos_loader::ModelArch::Inkling2Loop,
            model_name: "inkling2-mini".into(),
            n_layers: 24,
            n_embd: 2048,
            n_vocab: 65536,
            unpadded_vocab: 65536,
            n_head: 16,
            n_head_kv: 8,
            head_dim: 128,
            sliding_window: 1024,
            swa_pattern,
            rel_len: 0,
            rel_extent: 0,
            conv_len: 4,
            attn_res_block_size: 0,
            qk_clip: 0.0,
            rel_clip: 0.0,
            log_floor: 0.0,
            log_alpha: 0.0,
            rms_eps: 1e-6,
            n_expert: 128,
            n_expert_used: 8,
            n_ff_exp: 1024,
            expert_scale: 1.0,
            gate_softcap: 0.0,
            up_softcap: 0.0,
            logit_softcap: 0.0,
            loop_start: 6,
            loop_end: 18,
            loop_passes: 3,
            gate_rank: 0,
            context_length: 131072,
            image_token_id: None,
            visits,
            num_full_visits: num_full,
            num_swa_visits: num_swa,
        };

        let cfg = KvConfig::from_geometry(&geom, 128, 256, 512, 16, 4).unwrap();
        assert_eq!(cfg.compaction_layout.fp8_page_bytes(), 256 * 1024);
        assert_eq!(cfg.compaction_layout.residual_int2_page_bytes(), 164 * 1024);
        assert_eq!(cfg.compaction_layout.anchor_shared_page_bytes(), 128 * 1024);
        assert!(cfg.micro_state_logical_bytes > 80 * 1024 * 1024);
    }

    #[test]
    fn cow_fork_tail_split_and_reserve_guard() {
        let cfg = compact_test_config(32, 32, 32, 4, 2, "cow_fork");
        let kv = KvManager::new(cfg).unwrap();

        let s1 = kv.alloc_slot(1).unwrap();
        // Append 20 tokens: 1 full page (16 tok) + 1 partial tail page (4 tok).
        let toks: Vec<u32> = (100..120).collect();
        let res = kv.append_tokens(s1.slot_id, &toks).unwrap();
        assert_eq!(res.new_seq_len, 20);
        assert_eq!(res.allocated_pages, 2);
        assert_eq!(res.completed_blocks_indexed, 1);

        let orig_pages = kv.slot_pages(s1.slot_id).unwrap();
        let orig_tail_payload = kv.read_page_payload(orig_pages[1]).unwrap();

        // Fork s1 -> s2 (uses 2/4 micro-states; 2 remain == reserve_slots).
        let s2 = kv.fork_slot(s1.slot_id).unwrap();
        assert_eq!(kv.slot_pages(s2.slot_id).unwrap(), orig_pages);
        assert_eq!(kv.page_meta(orig_pages[0]).unwrap().refcount, 2);
        assert_eq!(kv.page_meta(orig_pages[1]).unwrap().refcount, 2);

        // Next fork MUST be denied by reserve_slots=2 (only 2 slots free).
        assert!(matches!(
            kv.fork_slot(s1.slot_id),
            Err(KvError::ForkDeniedByReserve {
                available: 2,
                reserve: 2
            })
        ));

        // Appending to s2 triggers a CoW split of the shared tail page!
        let app2 = kv.append_tokens(s2.slot_id, &[999, 998, 997]).unwrap();
        assert_eq!(app2.cow_splits, 1);
        assert_eq!(app2.new_seq_len, 23);

        let s1_pages = kv.slot_pages(s1.slot_id).unwrap();
        let s2_pages = kv.slot_pages(s2.slot_id).unwrap();
        assert_eq!(s1_pages[0], s2_pages[0], "full prefix page stays shared");
        assert_ne!(s1_pages[1], s2_pages[1], "tail page must split on CoW");
        assert_eq!(
            kv.read_page_payload(s1_pages[1]).unwrap(),
            orig_tail_payload,
            "parent tail page bytes must remain uncorrupted"
        );
        assert_eq!(kv.telemetry().cow_splits, 1);
        assert_eq!(kv.telemetry().cow_forks, 1);

        kv.verify_invariants().unwrap();
        kv.free_slot(s2.slot_id).unwrap();
        kv.free_slot(s1.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn snapshot_and_rollback_exact_reclaim_and_micro_state_restore() {
        let cfg = compact_test_config(32, 32, 32, 6, 2, "snap_rb");
        let kv = KvManager::new(cfg).unwrap();

        let slot = kv.alloc_slot(42).unwrap();
        let prefix: Vec<u32> = (1..=22).collect();
        kv.append_tokens(slot.slot_id, &prefix).unwrap();
        let micro_at_snap = kv.read_slot_micro_state(slot.slot_id).unwrap();
        let pages_at_snap = kv.slot_pages(slot.slot_id).unwrap();
        let tail_payload_at_snap = kv.read_page_payload(pages_at_snap[1]).unwrap();

        let snap = kv.snapshot_slot(slot.slot_id).unwrap();
        assert_eq!(snap.seq_len, 22);

        // Append 35 speculative TIR tokens (splits tail page + adds 2 more pages).
        let spec_tokens: Vec<u32> = (500..535).collect();
        let app = kv.append_tokens(slot.slot_id, &spec_tokens).unwrap();
        assert_eq!(app.cow_splits, 1);
        assert_eq!(app.new_seq_len, 57);
        assert_ne!(
            kv.read_slot_micro_state(slot.slot_id).unwrap(),
            micro_at_snap
        );

        // Rollback must reclaim exact 35 tokens and restore micro-state + page table.
        let reclaimed = kv.rollback_slot(slot.slot_id, &snap).unwrap();
        assert_eq!(reclaimed, 35);
        assert_eq!(kv.slot_seq_len(slot.slot_id).unwrap(), 22);
        assert_eq!(kv.slot_pages(slot.slot_id).unwrap(), pages_at_snap);
        assert_eq!(
            kv.read_slot_micro_state(slot.slot_id).unwrap(),
            micro_at_snap
        );
        assert_eq!(
            kv.read_page_payload(pages_at_snap[1]).unwrap(),
            tail_payload_at_snap
        );

        kv.release_snapshot(snap).unwrap();
        kv.verify_invariants().unwrap();
        kv.free_slot(slot.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn prefix_matching_and_three_tier_roundtrip_and_cuda_table() {
        let cfg = compact_test_config(6, 3, 16, 8, 2, "three_tier");
        let kv = KvManager::new(cfg).unwrap();

        // Populate a 4-page (64-token) conversation on overlay 5.
        let s1 = kv.alloc_slot(5).unwrap();
        let prompt: Vec<u32> = (10..74).collect();
        kv.append_tokens(s1.slot_id, &prompt).unwrap();
        let p_ids = kv.slot_pages(s1.slot_id).unwrap();
        assert_eq!(p_ids.len(), 4);

        // Snapshot exact payloads of all 4 pages before compaction and tier spilling.
        let orig_p0 = kv.read_page_payload(p_ids[0]).unwrap();
        let orig_p1 = kv.read_page_payload(p_ids[1]).unwrap();

        // Compact page 0 -> LoopResidualInt2, page 1 -> LoopAnchorShared.
        let saved_0 = kv
            .compact_page(p_ids[0], PageEncoding::LoopResidualInt2)
            .unwrap();
        assert_eq!(saved_0, 2048 - 1344);
        let saved_1 = kv
            .fold_slot_range(s1.slot_id, 1..2, PageEncoding::LoopAnchorShared)
            .unwrap();
        assert_eq!(saved_1, 2048 - 1024);

        let compacted_p0 = kv.read_page_payload(p_ids[0]).unwrap();
        let compacted_p1 = kv.read_page_payload(p_ids[1]).unwrap();
        assert_ne!(compacted_p0.len(), orig_p0.len());
        assert_ne!(compacted_p1.len(), orig_p1.len());

        // Check CUDA page table while resident on GPU.
        let (cuda_ids, cuda_encs) = kv.page_table_for_cuda(s1.slot_id).unwrap();
        assert_eq!(cuda_ids.len(), 4);
        assert_eq!(cuda_encs, vec![1, 2, 0, 0]);

        // Pin page 3 hot; spill 4 cold pages -> only 3 non-pinned spill (GPU->RAM),
        // then push 2 RAM pages to NVMe.
        kv.set_page_pinned_hot(p_ids[3], true).unwrap();
        let spilled = kv.evict_cold_pages(4).unwrap();
        assert_eq!(spilled, 3);
        assert_eq!(kv.page_meta(p_ids[3]).unwrap().tier, PageTier::GpuVram);

        let to_nvme = kv.evict_cold_ram_pages(2).unwrap();
        assert_eq!(to_nvme, 2);
        assert_eq!(kv.telemetry().nvme_pages, 2);

        // `page_table_for_cuda` must reject while pages are spilled.
        assert!(matches!(
            kv.page_table_for_cuda(s1.slot_id),
            Err(KvError::PageNotResidentOnGpu { .. })
        ));

        // Free s1 — pages stay cached in radix tree across RAM/NVMe/GPU!
        kv.free_slot(s1.slot_id).unwrap();
        kv.verify_invariants().unwrap();

        // Turn 2: new slot matches the full 64-token prefix from radix!
        let s2 = kv.alloc_slot(5).unwrap();
        let matched = kv.match_prefix(s2.slot_id, &prompt).unwrap();
        assert_eq!(matched, 64);
        assert_eq!(kv.slot_pages(s2.slot_id).unwrap(), p_ids);

        // Restore all spilled pages back to GPU (NVMe -> RAM -> GPU) and verify byte-exact equality!
        let restored = kv.ensure_slot_resident_on_gpu(s2.slot_id).unwrap();
        assert_eq!(restored, 3);
        assert_eq!(kv.read_page_payload(p_ids[0]).unwrap(), compacted_p0);
        assert_eq!(kv.read_page_payload(p_ids[1]).unwrap(), compacted_p1);

        let (cuda_ids2, cuda_encs2) = kv.page_table_for_cuda(s2.slot_id).unwrap();
        assert_eq!(cuda_ids2.len(), 4);
        assert_eq!(cuda_encs2, vec![1, 2, 0, 0]);

        kv.free_slot(s2.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
        assert_eq!(kv.telemetry().ram_pages, 0);
        assert_eq!(kv.telemetry().nvme_pages, 0);
    }

    #[test]
    fn randomized_state_machine_fuzz_1500_ops_zero_leaks_and_byte_integrity() {
        // Deterministic PRNG (xorshift64*) for 100% reproducible fuzzing.
        let mut seed: u64 = 0x51a7_c0de_f00d_beef;
        let mut next_u64 = || -> u64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        // Tight GPU & RAM capacities force constant radix eviction, GPU->RAM->NVMe spills, and restores.
        let cfg = compact_test_config(16, 12, 256, 20, 4, "fuzz1500");
        let kv = KvManager::new(cfg).unwrap();

        let mut active_slots: Vec<(SlotId, u64, Vec<u32>)> = Vec::new();
        let mut active_snaps: Vec<(KvSnapshot, Vec<u32>, Vec<u8>)> = Vec::new();
        // Ground-truth checksum/payload mirror for pages we explicitly track across spills/restores.
        let mut payload_oracle: HashMap<PageId, Vec<u8>> = HashMap::new();
        // Small corpus of prefix blocks to trigger frequent radix prefix hits.
        let prefix_bank: Vec<Vec<u32>> = (0..6)
            .map(|k| (0..48).map(|i| k * 1000 + i).collect())
            .collect();

        for step in 0..1500usize {
            let op = next_u64() % 100;

            match op {
                // 0..15: alloc_slot (+ optional match_prefix)
                0..=14 => {
                    let overlay = next_u64() % 3;
                    if let Ok(handle) = kv.alloc_slot(overlay) {
                        let mut toks = Vec::new();
                        if next_u64() % 2 == 0 {
                            let bank_idx = (next_u64() as usize) % prefix_bank.len();
                            let candidate = &prefix_bank[bank_idx];
                            let matched = kv.match_prefix(handle.slot_id, candidate).unwrap();
                            toks.extend_from_slice(&candidate[..matched]);
                        }
                        active_slots.push((handle.slot_id, overlay, toks));
                    }
                }
                // 15..38: append_tokens (1..=25 tokens, sometimes from prefix_bank)
                15..=37 => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (sid, _ov, ref mut toks) = active_slots[idx];
                        let len = ((next_u64() % 25) + 1) as usize;
                        let new_toks: Vec<u32> = if toks.is_empty() && next_u64() % 2 == 0 {
                            let bank_idx = (next_u64() as usize) % prefix_bank.len();
                            prefix_bank[bank_idx][..len.min(48)].to_vec()
                        } else {
                            (0..len).map(|_| (next_u64() % 5000) as u32).collect()
                        };
                        if let Ok(app) = kv.append_tokens(sid, &new_toks) {
                            toks.extend_from_slice(&new_toks);
                            assert_eq!(app.new_seq_len, toks.len());
                            // Record completed pages into payload oracle.
                            for pid in kv.slot_pages(sid).unwrap() {
                                if let Some(meta) = kv.page_meta(pid) {
                                    if meta.token_count == 16 && !payload_oracle.contains_key(&pid)
                                    {
                                        payload_oracle
                                            .insert(pid, kv.read_page_payload(pid).unwrap());
                                    }
                                }
                            }
                        }
                    }
                }
                // 38..48: fork_slot (checks reserve_slots guard)
                38..=47 => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (parent_id, ov, ref toks) = active_slots[idx];
                        let toks_clone = toks.clone();
                        match kv.fork_slot(parent_id) {
                            Ok(child) => {
                                assert_eq!(
                                    kv.slot_seq_len(child.slot_id).unwrap(),
                                    toks_clone.len()
                                );
                                active_slots.push((child.slot_id, ov, toks_clone));
                            }
                            Err(KvError::ForkDeniedByReserve { available, reserve }) => {
                                assert!(available <= reserve);
                            }
                            Err(e) => panic!("unexpected fork error at step {step}: {e}"),
                        }
                    }
                }
                // 48..58: snapshot_slot
                48..=57 => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (sid, _, ref toks) = active_slots[idx];
                        if let Ok(snap) = kv.snapshot_slot(sid) {
                            let micro = kv.read_slot_micro_state(sid).unwrap();
                            active_snaps.push((snap, toks.clone(), micro));
                        }
                    }
                }
                // 58..68: rollback_slot
                58..=67 => {
                    if !active_snaps.is_empty() {
                        let sidx = (next_u64() as usize) % active_snaps.len();
                        let (snap, ref snap_toks, ref snap_micro) = active_snaps[sidx];
                        if let Some((_, _, ref mut slot_toks)) = active_slots
                            .iter_mut()
                            .find(|(id, _, _)| *id == snap.slot_id)
                        {
                            let expected_reclaimed =
                                slot_toks.len().saturating_sub(snap_toks.len());
                            let reclaimed = kv.rollback_slot(snap.slot_id, &snap).unwrap();
                            assert_eq!(reclaimed, expected_reclaimed);
                            *slot_toks = snap_toks.clone();
                            assert_eq!(
                                kv.read_slot_micro_state(snap.slot_id).unwrap(),
                                *snap_micro
                            );
                        }
                    }
                }
                // 68..74: release_snapshot
                68..=73 => {
                    if !active_snaps.is_empty() {
                        let sidx = (next_u64() as usize) % active_snaps.len();
                        let (snap, _, _) = active_snaps.swap_remove(sidx);
                        kv.release_snapshot(snap).unwrap();
                    }
                }
                // 74..82: compact_page / fold_slot_range
                74..=81 => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (sid, _, _) = active_slots[idx];
                        let pages = kv.slot_pages(sid).unwrap();
                        if !pages.is_empty() {
                            // Compact only completed pages so partial tail mutations don't collide with oracle.
                            let full_pages = kv.slot_seq_len(sid).unwrap() / 16;
                            if full_pages > 0 {
                                let start = (next_u64() as usize) % full_pages;
                                let end =
                                    start + 1 + ((next_u64() as usize) % (full_pages - start));
                                let target = if next_u64() % 2 == 0 {
                                    PageEncoding::LoopResidualInt2
                                } else {
                                    PageEncoding::LoopAnchorShared
                                };
                                kv.fold_slot_range(sid, start..end, target).unwrap();
                                for &pid in &pages[start..end] {
                                    payload_oracle.insert(pid, kv.read_page_payload(pid).unwrap());
                                }
                            }
                        }
                    }
                }
                // 82..89: evict_cold_pages (GPU -> RAM -> NVMe) + evict_cold_ram_pages
                82..=88 => {
                    let n = ((next_u64() % 4) + 1) as usize;
                    let _ = kv.evict_cold_pages(n);
                    if next_u64() % 2 == 0 {
                        let _ = kv.evict_cold_ram_pages(2);
                    }
                }
                // 89..95: restore_page_to_gpu + byte-exact oracle check
                89..=94 => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (sid, _, _) = active_slots[idx];
                        let pages = kv.slot_pages(sid).unwrap();
                        if !pages.is_empty() {
                            let pid = pages[(next_u64() as usize) % pages.len()];
                            if kv.restore_page_to_gpu(pid).is_ok() {
                                if let Some(expected) = payload_oracle.get(&pid) {
                                    let actual = kv.read_page_payload(pid).unwrap();
                                    assert_eq!(
                                        &actual, expected,
                                        "byte integrity mismatch on {:?} after tier restore at step {step}",
                                        pid
                                    );
                                }
                            }
                        }
                    }
                }
                // 95..100: free_slot (and prune oracle/snapshots)
                _ => {
                    if !active_slots.is_empty() {
                        let idx = (next_u64() as usize) % active_slots.len();
                        let (sid, _, _) = active_slots.swap_remove(idx);
                        kv.free_slot(sid).unwrap();
                        active_snaps.retain(|(snap, _, _)| snap.slot_id != sid);
                        // Prune evicted pages from oracle.
                        payload_oracle.retain(|pid, _| kv.page_meta(*pid).is_some());
                    }
                }
            }

            if step % 15 == 0 {
                kv.verify_invariants()
                    .unwrap_or_else(|e| panic!("invariant failed at step {step}: {e}"));
            }
        }

        // Verify byte integrity of ALL still-live oracle pages before teardown.
        for (pid, expected) in &payload_oracle {
            if kv.page_meta(*pid).is_some() {
                let actual = kv.read_page_payload(*pid).unwrap();
                assert_eq!(&actual, expected, "final byte mismatch on {:?}", pid);
            }
        }

        // Teardown: free every active slot and clear unreferenced radix cache -> assert ZERO leaks.
        for (sid, _, _) in active_slots.drain(..) {
            kv.free_slot(sid).unwrap();
        }
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();

        let t = kv.telemetry();
        assert_eq!(t.total_allocated_pages, 0, "leaked pages after teardown");
        assert_eq!(t.gpu_fp8_pages, 0);
        assert_eq!(t.gpu_res2_pages, 0);
        assert_eq!(t.gpu_shared_pages, 0);
        assert_eq!(t.ram_pages, 0);
        assert_eq!(t.nvme_pages, 0);
        assert_eq!(t.active_slots, 0);
        assert_eq!(t.active_snapshots, 0);
        assert_eq!(t.active_micro_states, 0);
        assert_eq!(t.free_gpu_pages, 16);
        assert_eq!(t.gpu_bytes_used, 0);
        assert_eq!(t.ram_bytes_used, 0);
        assert_eq!(t.nvme_bytes_used, 0);

        // Confirm the fuzz run actually exercised all major subsystems!
        assert!(t.cow_forks > 0, "fuzz should exercise cow_forks");
        assert!(t.rollbacks > 0, "fuzz should exercise rollbacks");
        assert!(t.compactions > 0, "fuzz should exercise compactions");
        assert!(
            t.spills_gpu_to_ram > 0,
            "fuzz should exercise GPU->RAM spills"
        );
        assert!(
            t.spills_ram_to_nvme > 0,
            "fuzz should exercise RAM->NVMe spills"
        );
        assert!(
            t.restores_ram_to_gpu > 0,
            "fuzz should exercise RAM->GPU restores"
        );
        assert!(t.radix_hits > 0, "fuzz should exercise radix prefix hits");
    }

    #[test]
    fn cow_split_from_spilled_nvme_tail_and_overlay_isolation() {
        let cfg = compact_test_config(4, 2, 16, 8, 2, "spilled_cow");
        let kv = KvManager::new(cfg).unwrap();

        let parent = kv.alloc_slot(10).unwrap();
        let toks: Vec<u32> = (1..=20).collect(); // 1 full page + 4-tok partial tail
        kv.append_tokens(parent.slot_id, &toks).unwrap();
        let child = kv.fork_slot(parent.slot_id).unwrap();

        let shared_pages = kv.slot_pages(parent.slot_id).unwrap();
        let orig_tail_bytes = kv.read_page_payload(shared_pages[1]).unwrap();

        // Force BOTH pages all the way down to NVMe.
        assert_eq!(kv.evict_cold_pages(2).unwrap(), 2);
        assert_eq!(kv.evict_cold_ram_pages(2).unwrap(), 2);
        assert_eq!(
            kv.page_meta(shared_pages[1]).unwrap().tier,
            PageTier::NvmeSlab
        );

        // Appending to child must seamlessly CoW-split the shared tail page directly from NVMe!
        let app = kv.append_tokens(child.slot_id, &[777, 778]).unwrap();
        assert_eq!(app.cow_splits, 1);
        assert_eq!(app.new_seq_len, 22);
        let child_pages = kv.slot_pages(child.slot_id).unwrap();
        assert_ne!(child_pages[1], shared_pages[1]);
        assert_eq!(
            kv.read_page_payload(shared_pages[1]).unwrap(),
            orig_tail_bytes
        );

        // Overlay isolation: slot on overlay 99 must NOT match prefix cached under overlay 10.
        let other = kv.alloc_slot(99).unwrap();
        assert_eq!(kv.match_prefix(other.slot_id, &toks).unwrap(), 0);
        // Same overlay 10 MUST match the first 16 tokens (1 full block).
        let same = kv.alloc_slot(10).unwrap();
        assert_eq!(kv.match_prefix(same.slot_id, &toks).unwrap(), 16);

        kv.verify_invariants().unwrap();
        kv.free_slot(same.slot_id).unwrap();
        kv.free_slot(other.slot_id).unwrap();
        kv.free_slot(child.slot_id).unwrap();
        kv.free_slot(parent.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn pinned_hot_oom_strong_exception_safety_and_multi_retry_rollback() {
        let cfg = compact_test_config(2, 2, 4, 6, 1, "pinned_oom");
        let kv = KvManager::new(cfg).unwrap();

        let s = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s.slot_id, &(0..32).collect::<Vec<_>>())
            .unwrap();
        kv.set_slot_pinned_hot(s.slot_id, true).unwrap();

        // Both GPU pages are pinned hot -> eviction moves 0, and appending 1 more token fails cleanly.
        assert_eq!(kv.evict_cold_pages(2).unwrap(), 0);
        let err = kv.append_tokens(s.slot_id, &[999]).unwrap_err();
        assert!(matches!(err, KvError::OutOfGpuPages { .. }));
        assert_eq!(kv.slot_seq_len(s.slot_id).unwrap(), 32);

        // Unpin -> capture snapshot -> retry rollback twice.
        kv.set_slot_pinned_hot(s.slot_id, false).unwrap();
        let snap = kv.snapshot_slot(s.slot_id).unwrap();

        kv.append_tokens(s.slot_id, &[101, 102, 103]).unwrap();
        assert_eq!(kv.rollback_slot(s.slot_id, &snap).unwrap(), 3);
        kv.append_tokens(s.slot_id, &[201, 202, 203, 204, 205])
            .unwrap();
        assert_eq!(kv.rollback_slot(s.slot_id, &snap).unwrap(), 5);
        assert_eq!(kv.telemetry().rollbacks, 2);
        assert_eq!(kv.telemetry().tokens_reclaimed_by_rollback, 8);

        // Non-monotonic compaction must be rejected.
        let p0 = kv.slot_pages(s.slot_id).unwrap()[0];
        kv.compact_page(p0, PageEncoding::LoopAnchorShared).unwrap();
        assert!(matches!(
            kv.compact_page(p0, PageEncoding::LoopResidualInt2),
            Err(KvError::InvalidCompaction { .. })
        ));
        assert!(matches!(
            kv.compact_page(p0, PageEncoding::Fp8Exact),
            Err(KvError::InvalidCompaction { .. })
        ));

        kv.free_slot(s.slot_id).unwrap(); // also cleans up `snap` automatically
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
        assert_eq!(kv.telemetry().active_snapshots, 0);
    }

    #[test]
    fn full_scale_inkling2_mini_256k_164k_128k_three_tier_roundtrip() {
        let mut cfg = KvConfig::inkling2_mini_default();
        cfg.max_gpu_pages = 4;
        cfg.max_ram_pages = 2;
        cfg.max_nvme_pages = 8;
        cfg.nvme_slab_path = Some(test_slab_path("full_scale_256k"));
        cfg.nvme_remove_on_drop = true;
        cfg.micro_state_capacity = 4;
        cfg.reserve_slots = 1;

        let kv = KvManager::new(cfg).unwrap();
        let s = kv.alloc_slot(0).unwrap();
        let prompt: Vec<u32> = (0..48).collect(); // 3 full 256 KiB pages
        kv.append_tokens(s.slot_id, &prompt).unwrap();
        let pages = kv.slot_pages(s.slot_id).unwrap();
        assert_eq!(kv.telemetry().gpu_bytes_used, 3 * 256 * 1024);

        // Compact page 0 -> LoopResidualInt2 (164 KiB), page 1 -> LoopAnchorShared (128 KiB).
        assert_eq!(
            kv.compact_page(pages[0], PageEncoding::LoopResidualInt2)
                .unwrap(),
            92 * 1024
        );
        assert_eq!(
            kv.compact_page(pages[1], PageEncoding::LoopAnchorShared)
                .unwrap(),
            128 * 1024
        );
        assert_eq!(kv.telemetry().gpu_bytes_used, (164 + 128 + 256) * 1024);

        let expected: Vec<Vec<u8>> = pages
            .iter()
            .map(|&pid| kv.read_page_payload(pid).unwrap())
            .collect();
        assert_eq!(expected[0].len(), 164 * 1024);
        assert_eq!(expected[1].len(), 128 * 1024);
        assert_eq!(expected[2].len(), 256 * 1024);

        // Spill all 3 pages (RAM holds 2, so 1 cascades straight to 4 KiB-aligned NVMe slab!).
        assert_eq!(kv.evict_cold_pages(3).unwrap(), 3);
        assert_eq!(kv.telemetry().ram_pages, 2);
        assert_eq!(kv.telemetry().nvme_pages, 1);

        // Restore all back to GPU and verify bit-exact 256/164/128 KiB payloads.
        assert_eq!(kv.ensure_slot_resident_on_gpu(s.slot_id).unwrap(), 3);
        for (idx, &pid) in pages.iter().enumerate() {
            assert_eq!(kv.read_page_payload(pid).unwrap(), expected[idx]);
        }

        kv.free_slot(s.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn cuda_hardware_pool_roundtrip_if_available() {
        let has_gpu = barbatos_cuda_sys::device_count().is_ok_and(|n| n > 0)
            && barbatos_cuda_sys::init_device(0).is_ok();
        if !has_gpu {
            return;
        }
        let mut cfg = compact_test_config(4, 2, 4, 4, 1, "cuda_hw");
        cfg.use_cuda = true;
        cfg.use_pinned_ram = true;

        let kv = KvManager::new(cfg).unwrap();
        assert!(kv.gpu_device_base_addr().is_some());
        assert!(kv.ram_is_pinned());

        let s = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s.slot_id, &(0..15).collect::<Vec<_>>())
            .unwrap();
        let pid = kv.slot_pages(s.slot_id).unwrap()[0];

        let payload: Vec<u8> = (0..2048).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        kv.write_page_payload(pid, &payload).unwrap();
        assert_eq!(kv.read_page_payload(pid).unwrap(), payload);

        // GPU (DeviceBuf) -> RAM (PinnedBuf) -> NVMe (4K slab) -> RAM -> GPU
        assert_eq!(kv.evict_cold_pages(1).unwrap(), 1);
        assert_eq!(kv.evict_cold_ram_pages(1).unwrap(), 1);
        kv.restore_page_to_gpu(pid).unwrap();
        assert_eq!(kv.read_page_payload(pid).unwrap(), payload);

        kv.free_slot(s.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
    }

    #[test]
    fn spec_verify_begin_commit_and_reclaim() {
        let cfg = compact_test_config(16, 8, 0, 4, 1, "spec_verify");
        let kv = KvManager::new(cfg).unwrap();
        let s = kv.alloc_slot(0).unwrap();

        // Append 14 tokens (page 0 has 2 free slots left)
        let init: Vec<u32> = (100..114).collect();
        kv.append_tokens(s.slot_id, &init).unwrap();
        assert_eq!(kv.slot_pages(s.slot_id).unwrap().len(), 1);

        // Speculative verify window of 8 tokens crosses the 16-token page boundary -> reserves 1 extra page!
        let (reserved, pids, pencs) = kv.begin_spec_verify(s.slot_id, 8).unwrap();
        assert_eq!(reserved.len(), 1);
        assert_eq!(pids.len(), 2);
        assert_eq!(pencs.len(), 2);

        // Suppose only 1 token (the anchor) is accepted -> extra reserved page is reclaimed cleanly!
        kv.commit_spec_verify(s.slot_id, &[200], reserved).unwrap();
        assert_eq!(kv.slot_pages(s.slot_id).unwrap().len(), 1);
        kv.verify_invariants().unwrap();

        // Now verify another 8-token window where 6 tokens ARE accepted (crosses boundary onto page 1)
        let (reserved2, pids2, _) = kv.begin_spec_verify(s.slot_id, 8).unwrap();
        assert_eq!(reserved2.len(), 1);
        assert_eq!(pids2.len(), 2);
        let accepted = [201, 202, 203, 204, 205, 206];
        kv.commit_spec_verify(s.slot_id, &accepted, reserved2)
            .unwrap();
        assert_eq!(kv.slot_pages(s.slot_id).unwrap().len(), 2);

        kv.free_slot(s.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn external_gpu_arena_meta_only_lifecycle() {
        let mut cfg = compact_test_config(32, 16, 0, 20, 4, "ext_meta");
        cfg.external_gpu_arena = true;
        let kv = KvManager::new(cfg).unwrap();

        // Allocate all 16 active slots concurrently (leaving 4 reserve slots intact)
        let mut slots = Vec::new();
        for i in 0..16u32 {
            let s = kv.alloc_slot(0).unwrap();
            let toks: Vec<u32> = (0..20).map(|t| i * 100 + t).collect();
            kv.append_tokens(s.slot_id, &toks).unwrap();
            let (pids, pencs) = kv.page_table_for_cuda(s.slot_id).unwrap();
            assert_eq!(pids.len(), 2);
            assert_eq!(pencs.len(), 2);
            slots.push(s.slot_id);
        }
        assert_eq!(kv.telemetry().active_slots, 16);
        assert_eq!(kv.telemetry().total_allocated_pages, 32);

        for sid in slots {
            kv.free_slot(sid).unwrap();
        }
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().active_slots, 0);
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn ram_radix_leaf_eviction_avoids_deadlock_without_nvme() {
        // 2 GPU pages, 2 RAM pages, NO NVMe tier.
        let cfg = compact_test_config(2, 2, 0, 6, 1, "ram_leaf_no_nvme");
        let kv = KvManager::new(cfg).unwrap();

        // Fill 2 full pages on GPU, spill both to RAM, then free slot -> 2 unreferenced radix pages on RAM.
        let s1 = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s1.slot_id, &(1..=32).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(kv.evict_cold_pages(2).unwrap(), 2);
        assert_eq!(kv.telemetry().ram_pages, 2);
        kv.free_slot(s1.slot_id).unwrap();

        // Allocate a new active slot needing 3 pages (exceeds GPU=2, must spill to RAM).
        // Previously deadlocked with OutOfNvmeSlabs because RAM was full of unreferenced radix leaves!
        let s2 = kv.alloc_slot(1).unwrap();
        kv.append_tokens(s2.slot_id, &(100..148).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(kv.slot_seq_len(s2.slot_id).unwrap(), 48);
        kv.verify_invariants().unwrap();

        kv.free_slot(s2.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }

    #[test]
    fn external_meta_rejects_spilling_and_drains_cow_copies_once() {
        let mut cfg = compact_test_config(3, 4, 0, 6, 1, "ext_no_spill");
        cfg.external_gpu_arena = true;
        let kv = KvManager::new(cfg).unwrap();
        assert!(kv.is_external_meta());

        let s1 = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s1.slot_id, &(0..20).collect::<Vec<_>>())
            .unwrap(); // 2 pages
        let s2 = kv.fork_slot(s1.slot_id).unwrap();

        // CoW split consumes the 3rd GPU page and queues exactly one D2D copy.
        kv.append_tokens(s2.slot_id, &[999]).unwrap();
        let copies = kv.drain_pending_gpu_copies();
        assert_eq!(copies.len(), 1);
        assert!(kv.drain_pending_gpu_copies().is_empty());

        // Attempting to spill or allocate a 4th page must fail with OutOfGpuPages, NOT spill zeros to RAM.
        assert!(matches!(
            kv.evict_cold_pages(1),
            Err(KvError::OutOfGpuPages { .. })
        ));
        assert_eq!(kv.telemetry().ram_pages, 0);

        kv.free_slot(s2.slot_id).unwrap();
        kv.free_slot(s1.slot_id).unwrap();
        kv.verify_invariants().unwrap();
    }

    #[test]
    fn shared_page_slot_pin_refcounting_and_partial_compact_rejected() {
        let cfg = compact_test_config(4, 4, 0, 6, 1, "pin_refcount");
        let kv = KvManager::new(cfg).unwrap();

        let s1 = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s1.slot_id, &(0..20).collect::<Vec<_>>())
            .unwrap();
        let pages = kv.slot_pages(s1.slot_id).unwrap();

        // Compacting partial tail page (4/16 tokens) must be rejected.
        assert!(matches!(
            kv.compact_page(pages[1], PageEncoding::LoopResidualInt2),
            Err(KvError::InvalidOperation(_))
        ));
        // Overwriting radix-indexed full page must be rejected.
        let zeros = vec![0u8; 2048];
        assert!(matches!(
            kv.write_page_payload(pages[0], &zeros),
            Err(KvError::InvalidOperation(_))
        ));

        // Pin s1, fork s2 (both pinned -> slot_pin_count == 2), then unpin s1 -> still pinned by s2!
        kv.set_slot_pinned_hot(s1.slot_id, true).unwrap();
        let s2 = kv.fork_slot(s1.slot_id).unwrap();
        assert_eq!(kv.page_meta(pages[0]).unwrap().slot_pin_count, 2);

        kv.set_slot_pinned_hot(s1.slot_id, false).unwrap();
        assert_eq!(kv.page_meta(pages[0]).unwrap().slot_pin_count, 1);
        assert!(kv.page_meta(pages[0]).unwrap().is_pinned_hot());
        assert_eq!(kv.evict_cold_pages(4).unwrap(), 0);

        // Unpin s2 -> now slot_pin_count == 0 and pages can spill!
        kv.set_slot_pinned_hot(s2.slot_id, false).unwrap();
        assert_eq!(kv.page_meta(pages[0]).unwrap().slot_pin_count, 0);
        assert!(kv.evict_cold_pages(1).unwrap() == 1);

        kv.free_slot(s2.slot_id).unwrap();
        kv.free_slot(s1.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
    }

    #[test]
    fn spec_verify_abort_and_error_paths_release_reserved_pages() {
        let cfg = compact_test_config(4, 2, 0, 6, 1, "spec_abort");
        let kv = KvManager::new(cfg).unwrap();

        let s = kv.alloc_slot(0).unwrap();
        kv.append_tokens(s.slot_id, &(0..14).collect::<Vec<_>>())
            .unwrap();

        // Reserve 1 extra page and abort -> zero leaked pages.
        let (reserved, _, _) = kv.begin_spec_verify(s.slot_id, 8).unwrap();
        assert_eq!(reserved.len(), 1);
        kv.abort_spec_verify(&reserved);
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 1);

        // Commit against a bad slot ID must still release reserved pages!
        let (reserved2, _, _) = kv.begin_spec_verify(s.slot_id, 8).unwrap();
        assert!(kv.commit_spec_verify(999999, &[1, 2], reserved2).is_err());
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 1);

        kv.free_slot(s.slot_id).unwrap();
        kv.clear_unreferenced_radix().unwrap();
        kv.verify_invariants().unwrap();
        assert_eq!(kv.telemetry().total_allocated_pages, 0);
    }
}
