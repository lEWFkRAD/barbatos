//! Split-State Paged CoW KV Cache + Cross-Loop ResidualQuant Compactor + 3-Tier (GPU/RAM/NVMe) Manager.
//!
//! Designed for Inkling 2 Mini's 48-visit hybrid looped architecture (40 SWA visits with
//! window=1024 + 8 full-attention visits across prelude L5, 3-pass core loop L11/L17, and coda L23):
//! - **Paged CoW Full-Attention KV**: 16 tokens/page (256 KiB FP8 -> 164 KiB `LoopResidualInt2` -> 128 KiB `LoopAnchorShared`).
//! - **Split Fixed Micro-State Pool**: ~100 MiB/slot holding 40 SWA rings + 4 short-conv rings + cross-pass bank.
//! - **Radix Prefix Tree**: O(1)-per-block prefix sharing across turns and `fork_think` branches with leaf-first LRU eviction.
//! - **3-Tier Storage**: GPU VRAM (`DeviceBuf`) <-> Pinned Host RAM (`PinnedBuf`) <-> 4 KiB-aligned NVMe Slab (`FileExt`).

pub mod manager;
pub mod radix;
pub mod tier_store;

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use manager::{
    AppendResult, KvConfig, KvManager, KvSnapshot, MicroStatePool, PageMeta, SlotKvHandle,
};
pub use radix::{
    compute_block_hash, RadixBlockKey, RadixInsertOutcome, RadixNodeId, RadixPrefixTree,
};
pub use tier_store::{
    align_up, f32_to_fp8_e4m3, fp8_e4m3_to_f32, fwht_inplace, page_checksum, rht_sign,
    CompactionLayout, GpuTierBackend, NvmeSlabId, NvmeSlabStore, RamSlotId, RamTierPool,
};

/// Default tokens per full-attention KV page.
pub const DEFAULT_PAGE_TOKENS: usize = 16;

/// Inkling 2 Mini FP8 exact page size: 8 full visits * 16 tokens * 2 KiB/token/visit = 256 KiB.
pub const FP8_EXACT_PAGE_BYTES: usize = 256 * 1024;

/// Inkling 2 Mini `LoopResidualInt2` page size: 128 KiB anchors + 32 KiB INT2 residuals + 4 KiB scales = 164 KiB.
pub const LOOP_RESIDUAL_INT2_PAGE_BYTES: usize = 164 * 1024;

/// Inkling 2 Mini `LoopAnchorShared` page size: 4 anchor visits * 16 tokens * 2 KiB/token/visit = 128 KiB.
pub const LOOP_ANCHOR_SHARED_PAGE_BYTES: usize = 128 * 1024;

/// Approximate per-slot micro-state footprint for Inkling 2 Mini (40 SWA rings + 4 conv rings + cross-pass bank).
pub const DEFAULT_MICRO_STATE_BYTES: usize = 100 * 1024 * 1024;

/// Required byte alignment for NVMe slab file I/O (4 KiB).
pub const NVME_ALIGNMENT: usize = 4096;

/// Unique monotonic identifier for an active inference slot.
pub type SlotId = u64;

/// Stable logical identifier for a 16-token full-attention KV page across tier migrations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PageId(pub u32);

impl PageId {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl From<u32> for PageId {
    fn from(v: u32) -> Self {
        Self(v)
    }
}

impl fmt::Display for PageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Page({})", self.0)
    }
}

/// Pooled physical micro-state buffer index (`0..micro_state_capacity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MicroStateId(pub u32);

impl MicroStateId {
    #[inline]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// Storage tier where a KV page currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageTier {
    GpuVram,
    HostRam,
    NvmeSlab,
}

/// Cross-loop KV page encoding (matches `BarbatosVisitDesc.kv_encoding` in `barbatos_cuda.h`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PageEncoding {
    /// All 8 full-attention visits in FP8 (256 KiB/page).
    Fp8Exact = 0,
    /// 4 anchor visits (L5, L23, L11-p2, L17-p2) in FP8 + 4 looped visits as Hadamard-rotated INT2 residuals with per-head scales (164 KiB/page).
    LoopResidualInt2 = 1,
    /// 4 anchor visits in FP8 only (128 KiB/page); passes 0 & 1 share pass-2 anchor.
    LoopAnchorShared = 2,
}

impl PageEncoding {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Fp8Exact),
            1 => Some(Self::LoopResidualInt2),
            2 => Some(Self::LoopAnchorShared),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_cuda(self) -> barbatos_cuda_sys::BarbatosKvEncoding {
        match self {
            Self::Fp8Exact => barbatos_cuda_sys::BarbatosKvEncoding::Fp8Exact,
            Self::LoopResidualInt2 => barbatos_cuda_sys::BarbatosKvEncoding::LoopResidualInt2,
            Self::LoopAnchorShared => barbatos_cuda_sys::BarbatosKvEncoding::LoopAnchorShared,
        }
    }

    #[inline]
    pub const fn default_page_bytes(self) -> usize {
        match self {
            Self::Fp8Exact => FP8_EXACT_PAGE_BYTES,
            Self::LoopResidualInt2 => LOOP_RESIDUAL_INT2_PAGE_BYTES,
            Self::LoopAnchorShared => LOOP_ANCHOR_SHARED_PAGE_BYTES,
        }
    }

    /// Returns true if `self` can monotonically compact into `target`.
    #[inline]
    pub const fn can_compact_to(self, target: Self) -> bool {
        (self as u8) < (target as u8)
    }
}

impl From<PageEncoding> for barbatos_cuda_sys::BarbatosKvEncoding {
    fn from(enc: PageEncoding) -> Self {
        enc.to_cuda()
    }
}

impl From<barbatos_cuda_sys::BarbatosKvEncoding> for PageEncoding {
    fn from(enc: barbatos_cuda_sys::BarbatosKvEncoding) -> Self {
        match enc {
            barbatos_cuda_sys::BarbatosKvEncoding::Fp8Exact => Self::Fp8Exact,
            barbatos_cuda_sys::BarbatosKvEncoding::LoopResidualInt2 => Self::LoopResidualInt2,
            barbatos_cuda_sys::BarbatosKvEncoding::LoopAnchorShared => Self::LoopAnchorShared,
        }
    }
}

/// Live telemetry gauges and cumulative counters exposed by [`KvManager`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvTelemetry {
    pub gpu_fp8_pages: usize,
    pub gpu_res2_pages: usize,
    pub gpu_shared_pages: usize,
    pub ram_pages: usize,
    pub nvme_pages: usize,
    pub rollbacks: u64,
    pub cow_forks: u64,
    pub compactions: u64,

    pub total_allocated_pages: usize,
    pub free_gpu_pages: usize,
    pub radix_cached_pages: usize,
    pub active_slots: usize,
    pub active_micro_states: usize,
    pub active_snapshots: usize,
    pub radix_hits: u64,
    pub radix_misses: u64,
    pub radix_evictions: u64,
    pub cow_splits: u64,
    pub spills_gpu_to_ram: u64,
    pub spills_ram_to_nvme: u64,
    pub restores_nvme_to_ram: u64,
    pub restores_ram_to_gpu: u64,
    pub bytes_saved_by_compaction: u64,
    pub gpu_bytes_used: u64,
    pub ram_bytes_used: u64,
    pub nvme_bytes_used: u64,
    pub tokens_reclaimed_by_rollback: u64,
}

/// Errors returned by [`KvManager`] and tier stores.
#[derive(Debug, Error)]
pub enum KvError {
    #[error("invalid KV configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid KV operation: {0}")]
    InvalidOperation(String),
    #[error("slot {0} not found")]
    SlotNotFound(SlotId),
    #[error("page {0} not found")]
    PageNotFound(PageId),
    #[error("snapshot {0} not found")]
    SnapshotNotFound(u64),
    #[error("snapshot belongs to slot {expected}, not slot {actual}")]
    SnapshotSlotMismatch { expected: SlotId, actual: SlotId },
    #[error("out of GPU VRAM pages: requested {requested}, available {available}")]
    OutOfGpuPages { requested: usize, available: usize },
    #[error("out of Host RAM tier pages")]
    OutOfRamPages,
    #[error("out of NVMe slab store capacity")]
    OutOfNvmeSlabs,
    #[error("out of micro-state slots (active={active}, capacity={capacity}, reserve={reserve})")]
    OutOfMicroStates {
        active: usize,
        capacity: usize,
        reserve: usize,
    },
    #[error("fork denied by reserve_slots guard (available={available}, reserve={reserve})")]
    ForkDeniedByReserve { available: usize, reserve: usize },
    #[error("invalid non-monotonic compaction transition from {from:?} to {to:?}")]
    InvalidCompaction {
        from: PageEncoding,
        to: PageEncoding,
    },
    #[error("page {0} is pinned hot on GPU and cannot be evicted")]
    PagePinned(PageId),
    #[error("page {page_id} is on tier {tier:?}, not resident on GpuVram")]
    PageNotResidentOnGpu { page_id: PageId, tier: PageTier },
    #[error("invalid page range {start}..{end} for slot with {len} pages")]
    InvalidPageRange {
        start: usize,
        end: usize,
        len: usize,
    },
    #[error("integrity checksum mismatch for {page_id}: expected {expected:#018x}, actual {actual:#018x}")]
    ChecksumMismatch {
        page_id: PageId,
        expected: u64,
        actual: u64,
    },
    #[error("payload size mismatch: expected {expected} bytes, got {actual}")]
    PayloadSizeMismatch { expected: usize, actual: usize },
    #[error("CUDA runtime error: {0}")]
    Cuda(#[from] barbatos_cuda_sys::CudaError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("internal KV manager error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, KvError>;
