//! Per-slot GPU state, recurrent snapshots, loop configuration, and slot cloning/restoration.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use barbatos_cuda_sys::{
    check, ffi, CudaGraphExec, CudaStream, DeviceBuf, VmmBuf, VmmPhysicalChunk,
};

/// Alignment of each visit inside the pooled GDN SSM slab. 256-byte alignment keeps every
/// FP32/FP16/scale access vectorized while avoiding CUDA's 2 MiB `cudaMalloc` rounding waste.
pub(super) const GDN_SSM_VISIT_ALIGN: usize = 256;

/// Aligned per-visit stride used inside the single contiguous GDN SSM slab.
pub(super) fn gdn_ssm_visit_stride(ssm_bytes: usize) -> usize {
    let align = GDN_SSM_VISIT_ALIGN;
    ssm_bytes.saturating_add(align - 1) / align * align
}

/// Total bytes for one contiguous GDN SSM slab holding `n_lin` visits.
pub(super) fn gdn_ssm_total_slab_bytes(n_lin: usize, visit_bytes: usize) -> usize {
    n_lin.saturating_mul(visit_bytes)
}

/// Dual-mode GPU buffer backing Qwen4 QSA KV & compressed indexer storage (MOD-302 Wave D).
///
/// - `Contiguous(DeviceBuf)`: legacy upfront `cudaMalloc` (default).
/// - `Vmm(VmmBuf)`: CUDA Virtual Memory Management (`BARBATOS_QWEN4_PAGED_KV=1`): reserves full
///   virtual address space at 0 physical VRAM, maps 2 MiB physical chunks on demand, unmaps on
///   slot reset, and shares full prefix chunks zero-copy with hardware Copy-on-Write across slots!
pub enum KvSlotBuf {
    Contiguous(DeviceBuf),
    Vmm(VmmBuf),
}

impl KvSlotBuf {
    pub fn alloc_contiguous(bytes: usize, stream: &CudaStream) -> Result<Self> {
        let mut buf = DeviceBuf::alloc(bytes)?;
        buf.zero_async(stream)?;
        Ok(Self::Contiguous(buf))
    }

    pub fn alloc_vmm(bytes: usize) -> Result<Self> {
        Ok(Self::Vmm(VmmBuf::reserve(bytes)?))
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        match self {
            Self::Contiguous(b) => b.as_ptr(),
            Self::Vmm(v) => v.as_ptr(),
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Contiguous(b) => b.as_mut_ptr(),
            Self::Vmm(v) => v.as_mut_ptr(),
        }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Contiguous(b) => b.bytes(),
            Self::Vmm(v) => v.bytes(),
        }
    }

    #[inline]
    pub fn physical_bytes(&self) -> usize {
        match self {
            Self::Contiguous(b) => b.bytes(),
            Self::Vmm(v) => v.mapped_physical_bytes(),
        }
    }

    #[inline]
    pub fn shared_chunks(&self) -> usize {
        match self {
            Self::Contiguous(_) => 0,
            Self::Vmm(v) => v.shared_chunk_count(),
        }
    }

    #[inline]
    pub fn cow_splits(&self) -> u64 {
        match self {
            Self::Contiguous(_) => 0,
            Self::Vmm(v) => v.cow_splits(),
        }
    }

    #[inline]
    pub fn chunk_bytes(&self) -> usize {
        match self {
            Self::Contiguous(b) => b.bytes(),
            Self::Vmm(v) => v.chunk_bytes(),
        }
    }

    #[inline]
    pub fn is_range_mapped(&self, byte_offset: usize, len: usize) -> bool {
        match self {
            Self::Contiguous(b) => byte_offset.saturating_add(len) <= b.bytes(),
            Self::Vmm(v) => v.is_range_mapped(byte_offset, len),
        }
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: &CudaStream) -> Result<()> {
        match self {
            Self::Contiguous(b) => Ok(b.copy_to_host_async(dst, stream)?),
            Self::Vmm(v) => Ok(v.copy_to_host_async(dst, stream)?),
        }
    }

    pub fn copy_range_to_host_async(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::Contiguous(b) => Ok(b.copy_range_to_host_async(byte_offset, dst, stream)?),
            Self::Vmm(v) => Ok(v.copy_range_to_host_async(byte_offset, dst, stream)?),
        }
    }

    pub fn ensure_writable_bytes(
        &mut self,
        start: usize,
        end: usize,
        preserve_prefix: bool,
        stream: &CudaStream,
    ) -> Result<usize> {
        match self {
            Self::Contiguous(_) => Ok(0),
            Self::Vmm(v) => Ok(v.ensure_writable_range(start, end, preserve_prefix, stream)?),
        }
    }

    pub fn unmap_all(&mut self) -> usize {
        match self {
            Self::Contiguous(_) => 0,
            Self::Vmm(v) => v.unmap_from_chunk(0),
        }
    }

    /// Export all complete 2 MiB VMM physical chunks strictly inside `[0..copy_bytes)` as
    /// read-only CoW `Arc<VmmPhysicalChunk>` handles, returning `(shared_chunks, shared_prefix_bytes)`.
    ///
    /// - For `Vmm`: marks every exported chunk `PROT_READ` on `self`; returns `Ok(None)` if any
    ///   expected full chunk is unmapped (never produces a partial/corrupt checkpoint).
    /// - For `Contiguous`: returns `Ok(Some((Vec::new(), 0)))` so the full range is stored in the
    ///   checkpoint's `tail_slab`.
    ///
    /// Caller MUST synchronize `stream` before calling when `self` is VMM-backed.
    pub fn export_vmm_chunks_ro(
        &mut self,
        copy_bytes: usize,
    ) -> Result<Option<(Vec<Arc<VmmPhysicalChunk>>, usize)>> {
        let total = copy_bytes.min(self.bytes());
        match self {
            Self::Vmm(v) => {
                let chunk = v.chunk_bytes();
                if chunk == 0 {
                    return Ok(None);
                }
                let full_chunks = total / chunk;
                let mut out = Vec::with_capacity(full_chunks);
                for ci in 0..full_chunks {
                    let Some(handle) = v.export_chunk_ro(ci)? else {
                        return Ok(None);
                    };
                    out.push(handle);
                }
                Ok(Some((out, full_chunks * chunk)))
            }
            Self::Contiguous(_) => Ok(Some((Vec::new(), 0))),
        }
    }

    /// Restore `[0..tail_dst_off + tail_bytes)` from an immutable pooled checkpoint slice:
    /// maps all complete 2 MiB `shared_chunks` zero-copy RO via hardware CoW, copies any trailing
    /// partial slice (`< 2 MiB`) from `tail_src_ptr` into a private writable chunk, and unmaps
    /// stale VMM chunks strictly beyond the restored prefix.
    ///
    /// Caller MUST synchronize `stream` before calling when `self` is VMM-backed.
    /// Restore KV buffer from a pooled checkpoint.
    ///
    /// # Safety
    /// If `tail_bytes > 0`, `tail_src_ptr` must be a valid CUDA device pointer to at least
    /// `tail_bytes` readable bytes that remain valid until `stream` completes the copy.
    pub unsafe fn restore_from_pooled(
        &mut self,
        shared_chunks: &[Arc<VmmPhysicalChunk>],
        tail_src_ptr: *const c_void,
        tail_dst_off: usize,
        tail_bytes: usize,
        stream: &CudaStream,
    ) -> Result<bool> {
        let total = tail_dst_off.saturating_add(tail_bytes);
        if total > self.bytes() {
            return Ok(false);
        }
        match self {
            Self::Vmm(dst_v) => {
                let chunk = dst_v.chunk_bytes();
                if chunk == 0 || tail_dst_off != shared_chunks.len().saturating_mul(chunk) {
                    return Ok(false);
                }
                for (ci, ch) in shared_chunks.iter().enumerate() {
                    if !dst_v.map_shared_chunk_ro(ci, Arc::clone(ch))? {
                        return Ok(false);
                    }
                }
                if tail_bytes > 0 {
                    dst_v.ensure_writable_range(
                        tail_dst_off,
                        tail_dst_off + tail_bytes,
                        false,
                        stream,
                    )?;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            (dst_v.as_mut_ptr() as *mut u8).add(tail_dst_off) as *mut c_void,
                            tail_src_ptr,
                            tail_bytes,
                            stream.raw(),
                        )
                    })?;
                }
                let used_chunks = shared_chunks.len() + tail_bytes.div_ceil(chunk);
                dst_v.unmap_from_chunk(used_chunks);
                Ok(true)
            }
            Self::Contiguous(dst_c) => {
                if !shared_chunks.is_empty() || tail_dst_off != 0 {
                    return Ok(false);
                }
                if tail_bytes > 0 {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            dst_c.as_mut_ptr(),
                            tail_src_ptr,
                            tail_bytes,
                            stream.raw(),
                        )
                    })?;
                }
                Ok(true)
            }
        }
    }

    /// Copy `[0..copy_bytes)` from `src` into `self`.
    /// When both buffers are VMM-backed, all complete 2 MiB chunks strictly inside `copy_bytes`
    /// are shared ZERO-COPY via `VmmBuf::share_chunk_from` (hardware CoW), and only the
    /// trailing partial chunk (`< 2 MiB`) is copied D2D into a private writable chunk!
    /// Returns `(shared_bytes, copied_bytes)`.
    pub fn share_prefix_and_copy_tail(
        &mut self,
        src: &mut KvSlotBuf,
        copy_bytes: usize,
        stream: &CudaStream,
    ) -> Result<(usize, usize)> {
        let total = copy_bytes.min(self.bytes()).min(src.bytes());
        if total == 0 {
            return Ok((0, 0));
        }
        match (self, src) {
            (Self::Vmm(dst_v), Self::Vmm(src_v)) => {
                let chunk = dst_v.chunk_bytes();
                let full_chunks = total / chunk;
                let mut shared_bytes = 0usize;
                for ci in 0..full_chunks {
                    if dst_v.share_chunk_from(ci, src_v)? {
                        shared_bytes += chunk;
                    } else {
                        let off = ci * chunk;
                        if !src_v.is_range_mapped(off, chunk) {
                            anyhow::bail!(
                                "share_prefix_and_copy_tail: source VMM chunk {ci} (off={off}, len={chunk}) is unmapped"
                            );
                        }
                        dst_v.ensure_writable_range(off, off + chunk, false, stream)?;
                        check(unsafe {
                            ffi::barbatos_cuda_memcpy_d2d_async(
                                (dst_v.as_mut_ptr() as *mut u8).add(off) as *mut c_void,
                                (src_v.as_ptr() as *const u8).add(off) as *const c_void,
                                chunk,
                                stream.raw(),
                            )
                        })?;
                    }
                }
                let rem = total - full_chunks * chunk;
                if rem > 0 {
                    let tail_off = full_chunks * chunk;
                    if !src_v.is_range_mapped(tail_off, rem) {
                        anyhow::bail!(
                            "share_prefix_and_copy_tail: source VMM tail (off={tail_off}, len={rem}) is unmapped"
                        );
                    }
                    dst_v.ensure_writable_range(tail_off, tail_off + rem, false, stream)?;
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            (dst_v.as_mut_ptr() as *mut u8).add(tail_off) as *mut c_void,
                            (src_v.as_ptr() as *const u8).add(tail_off) as *const c_void,
                            rem,
                            stream.raw(),
                        )
                    })?;
                }
                Ok((shared_bytes, total.saturating_sub(shared_bytes)))
            }
            (dst, src) => {
                dst.ensure_writable_bytes(0, total, false, stream)?;
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        dst.as_mut_ptr(),
                        src.as_ptr(),
                        total,
                        stream.raw(),
                    )
                })?;
                Ok((0, total))
            }
        }
    }
}

use crate::qwen4_dflash2::Qwen4Dflash2SlotState;
use crate::qwen4_weights::Qwen4Weights;

use super::graphs::Qwen4GraphConfigKey;
use super::lookup_index::PromptLookupIndex;
use super::prefix_pool::PrefixCheckpoint;
use super::sampling::QWEN4_PENALTY_WINDOW;
use super::QWEN4_QSA_MAX_IDX_BLOCKS;

/// KV cache storage format for the QSA full-attention layers.
/// `Fp8` is the production format (e4m3, 1 byte/elem, unscaled).
/// `Nvfp4` packs asymmetric 4-bit codes (`0..=15`, 2-per-byte) with per-16-dim
/// FP8 e4m3 `[min, scale]` pairs in the companion `qsa_k_scl`/`qsa_v_scl`
/// buffers (160 bytes per token-head vs 256 for FP8 at head_dim 256 = 1.60x smaller).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvQuant {
    Fp8,
    Nvfp4,
}

impl KvQuant {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fp8" | "none" => Some(Self::Fp8),
            "nvfp4" => Some(Self::Nvfp4),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Data bytes per token per KV head (head_dim elements).
    pub fn data_bytes_per_token_head(&self, head_dim: usize) -> usize {
        match self {
            Self::Fp8 => head_dim,
            Self::Nvfp4 => head_dim / 2,
        }
    }

    /// Scale/metadata bytes per token per KV head (zero for FP8;
    /// 2 bytes `[min_fp8, scale_fp8]` per 16-dim block for 4-bit KV).
    pub fn scale_bytes_per_token_head(&self, head_dim: usize) -> usize {
        match self {
            Self::Fp8 => 0,
            Self::Nvfp4 => (head_dim / 16) * 2,
        }
    }
}

pub(super) static NEXT_QWEN4_SLOT_UID: AtomicU64 = AtomicU64::new(1);
pub(super) static ACTIVE_QWEN4_LOOP_FP: parking_lot::Mutex<Option<Qwen4LoopFingerprint>> =
    parking_lot::Mutex::new(None);

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct QsaBatchSlotGpu {
    pub(super) k_cache: u64,
    pub(super) v_cache: u64,
    pub(super) idx_k_raw_cache: u64,
    pub(super) idx_k_blk_cache: u64,
    pub(super) max_ctx: i32,
    pub(super) pad: i32,
    /// NVFP4 block-scale buffers (0 when the slot is FP8). Appended at the
    /// end so the FP8 field offsets are unchanged; the CUDA `QsaBatchSlot`
    /// struct matches this layout exactly.
    pub(super) k_scl: u64,
    pub(super) v_scl: u64,
}

pub(super) enum Qwen4SlotTarget<'a, 'b> {
    Single(&'a mut Qwen4SlotStateGpu),
    /// DDTree + Twig hybrid tree speculative verify for a single slot (`T <= 24`, up to 4 branches, depth <= 8).
    #[allow(dead_code)]
    SingleTree {
        slot: &'a mut Qwen4SlotStateGpu,
        tree_nodes: usize,
    },
    Batch(&'a mut [&'b mut Qwen4SlotStateGpu]),
    BatchSpec {
        slots: &'a mut [&'b mut Qwen4SlotStateGpu],
        k_steps: usize,
    },
    /// Packed adaptive verification: variable per-lane row blocks
    /// (anchor + 0..=3 drafts) laid out contiguously across `total_rows`,
    /// with `total_snaps = total_rows - slots.len()` packed GDN/PLE snapshots.
    PackedSpec {
        slots: &'a mut [&'b mut Qwen4SlotStateGpu],
        total_rows: usize,
        total_snaps: usize,
    },
    /// Piggyback mixed prefill + decode in ONE shared 40-layer forward pass:
    /// rows `[0..prefill_rows]` advance `prefill`, while rows `[prefill_rows..prefill_rows+B]`
    /// advance `decode_slots` by 1 token each and compute logits/sampling ONLY for the `B` decode rows.
    Mixed {
        prefill: &'a mut Qwen4SlotStateGpu,
        prefill_rows: usize,
        decode_slots: &'a mut [&'b mut Qwen4SlotStateGpu],
    },
    /// Piggyback mixed prefill + batched DFlash2 speculative verify in ONE shared 40-layer forward pass:
    /// rows `[0..prefill_rows]` advance `prefill`, while rows `[prefill_rows..prefill_rows + B*k_steps]`
    /// run batched speculative verify on `decode_slots` (capturing GDN/PLE snapshots & DFlash2 taps and
    /// computing verify logits/sampling ONLY for the `B*k_steps` decode rows).
    MixedSpec {
        prefill: &'a mut Qwen4SlotStateGpu,
        prefill_rows: usize,
        decode_slots: &'a mut [&'b mut Qwen4SlotStateGpu],
        k_steps: usize,
    },
}

/// Runtime loop schedule override for Qwen4-35B-A3B (defaults to Gen-5 adaptive HC exit `[16,24) x 2, alpha=0.35`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LoopConfig {
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub alpha: f32,
    /// When true (default), uses Gen-5 per-stream norm-preserving contraction-gated adaptive exit blend
    /// (`barbatos_qwen4_loop_adaptive_blend_f32`) + live `loop_drift` telemetry; set `BARBATOS_QWEN4_LOOP_BLEND=static`
    /// for legacy static `(1-alpha)*h0 + alpha*h1`.
    pub adaptive_blend: bool,
}

impl Qwen4LoopConfig {
    pub fn from_weights(w: &Qwen4Weights) -> Self {
        let adaptive_blend = super::runtime_config::loop_adaptive_blend_from_env();
        Self {
            loop_start: w.geometry.loop_start,
            loop_end: w.geometry.loop_end,
            passes: w.geometry.loop_passes,
            alpha: w.geometry.loop_alpha,
            adaptive_blend,
        }
    }
}

/// Top-K summary returned by `forward_tokens_topk` for EVOI & Byte-Trie KL-Barycenter.
#[derive(Debug, Clone)]
pub struct TopKLogitSummary {
    pub token_ids: Vec<u32>,
    pub probs: Vec<f32>,
    pub entropy: f32,
    pub margin: f32,
    /// Mean pass-0 -> pass-1 relative L2 drift across the 4 Hyper-Connection streams (feeds Level-2 probe & EVOI).
    pub loop_drift: f32,
    /// Optional final pre-lm_head hidden state (`[H]`) for Level 2/3 coupling & paired journals.
    pub hidden_state: Option<Vec<f32>>,
}

/// Full loop-configuration fingerprint used to validate recurrent prefix/conv snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Qwen4LoopFingerprint {
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub alpha_bits: u32,
    pub adaptive_blend: bool,
    pub v4_uid: u64,
}

impl Qwen4LoopFingerprint {
    pub fn from_cfg(cfg: &Qwen4LoopConfig, passes: usize, v4_uid: u64) -> Self {
        Self {
            loop_start: cfg.loop_start,
            loop_end: cfg.loop_end,
            passes,
            alpha_bits: cfg.alpha.to_bits(),
            adaptive_blend: cfg.adaptive_blend,
            v4_uid,
        }
    }
}

/// Lightweight GPU recurrent snapshot (`gdn_ssm_slab` + `gdn_conv` + `ple_conv_hist`, ~88 MiB)
/// at a 4-token-aligned prefix boundary (e.g. end of system prompt). QSA KV caches (`qsa_k/v/idx_k_blk`)
/// are append-only in place inside the same slot, so restoring this snapshot + rewinding `slot.pos`
/// gives instant ~0.05 ms prefix-cache hits without re-prefilling!
pub struct Qwen4RecurrentSnap {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub passes: usize,
    pub loop_fp: Qwen4LoopFingerprint,
    pub ple_prev_tokens: [u32; 2],
    /// Single contiguous pooled GDN SSM snapshot (`gdn_ssm_n_lin * gdn_ssm_visit_bytes`).
    pub gdn_ssm_slab: DeviceBuf,
    pub gdn_ssm_n_lin: usize,
    pub gdn_ssm_visit_bytes: usize,
    pub gdn_conv: Vec<DeviceBuf>,
    pub ple_conv_hist: DeviceBuf,
}

impl Qwen4RecurrentSnap {
    pub fn gdn_ssm_len(&self) -> usize {
        self.gdn_ssm_n_lin
    }

    pub fn gdn_ssm_visit_ptr(&self, lin_idx: usize) -> *const c_void {
        debug_assert!(lin_idx < self.gdn_ssm_n_lin);
        unsafe {
            (self.gdn_ssm_slab.as_ptr() as *const u8).add(lin_idx * self.gdn_ssm_visit_bytes)
                as *const c_void
        }
    }

    pub fn gdn_ssm_total_bytes(&self) -> usize {
        self.gdn_ssm_slab.bytes()
    }
}

/// Grouped per-slot speculative decoding state (DFlash2 KV ring).
#[derive(Default)]
pub struct Qwen4SpecSlotState {
    /// Lazily allocated 5-layer FP16 sliding-window KV ring (~20 MiB) for Qwen4 DFlash2 drafter.
    pub dflash2: Option<Qwen4Dflash2SlotState>,
}

impl Qwen4SpecSlotState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_and_invalidate(&mut self) {
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset();
            df2.invalidate_snaps();
        }
    }

    pub fn invalidate_conv_snap(&mut self) {
        if let Some(ref mut df2) = self.dflash2 {
            df2.invalidate_conv_snap();
        }
    }

    pub fn restore_snap(
        &mut self,
        use_conv: bool,
        chosen_pos: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if let Some(ref mut df2) = self.dflash2 {
            let ok = if use_conv {
                df2.restore_conv_snap(chosen_pos, stream)?
            } else {
                df2.restore_prefix_snap(chosen_pos, stream)?
            };
            if !ok {
                df2.reset();
            }
        }
        Ok(())
    }
}

/// Per-slot persistent recurrent + QSA KV state for Qwen4-35B-A3B.
pub struct Qwen4SlotStateGpu {
    pub slot_uid: u64,
    pub max_ctx: usize,
    pub pos: usize,
    /// Maximum loop passes (`1..=3`) this slot's GDN & QSA buffers were allocated for.
    pub max_passes: usize,
    /// Last loop-config fingerprint executed on this slot (for exact recurrent snapshot validation).
    pub last_loop_fp: Qwen4LoopFingerprint,
    /// Single contiguous pooled GDN SSM slab spanning all linear visits
    /// (`gdn_ssm_n_lin * gdn_ssm_visit_bytes`, 256-byte aligned visits). One `cudaMalloc`
    /// per slot instead of one per visit avoids 2 MiB allocation rounding for 1.125 MiB
    /// scaled-FP16 states (reclaiming ~1.68 GiB across 64 slots).
    pub gdn_ssm_slab: DeviceBuf,
    pub gdn_ssm_n_lin: usize,
    pub gdn_ssm_visit_bytes: usize,
    /// 54 linear visits: `conv_state[8192 * 3]` F32 (96 KiB/visit)
    pub gdn_conv: Vec<DeviceBuf>,
    /// Device pointer tables `[n_lin]` u64 for 1-launch GPU commit/rollback of all GDN SSM & conv states!
    pub gdn_ssm_ptrs: DeviceBuf,
    pub gdn_conv_ptrs: DeviceBuf,
    /// 18 QSA full visits (10 base + 8 looped): K/V `[max_ctx, 2 * 256]` + indexer raw/compressed keys.
    /// Storage format is `kv_quant`: FP8 (1 B/elem) by default; NVFP4 packs the
    /// same logical layout at half the data bytes plus per-block scales below.
    pub kv_quant: KvQuant,
    pub qsa_k: Vec<KvSlotBuf>,
    pub qsa_v: Vec<KvSlotBuf>,
    /// 4-bit KV per-block metadata buffers (empty unless `kv_quant == Nvfp4`):
    /// `[max_ctx, n_head_kv, (head_dim / 16) * 2]` packed FP8 e4m3 `[min, scale]` pairs.
    pub qsa_k_scl: Vec<KvSlotBuf>,
    pub qsa_v_scl: Vec<KvSlotBuf>,
    pub qsa_idx_k_raw: Vec<DeviceBuf>,
    pub qsa_idx_k_blk: Vec<KvSlotBuf>,
    /// True when QSA KV/indexer buffers use CUDA VMM on-demand paging + CoW sharing (`BARBATOS_QWEN4_PAGED_KV=1`).
    pub vmm_paged: bool,
    pub kv_row_bytes: usize,
    pub scl_row_bytes: usize,
    pub idx_blk_row_bytes: usize,
    /// Fast-path VMM watermark: token positions `[priv_writable_lo..priv_writable_hi)` are
    /// guaranteed already mapped and privately writable across all 5 QSA KV/indexer buffer sets.
    pub priv_writable_lo: usize,
    pub priv_writable_hi: usize,
    /// PLE dilated conv1d history `[8192 * 9]` F32
    pub ple_conv_hist: DeviceBuf,
    /// Previous 2 tokens for exact PLE n-gram hashing (initialized to `[eos_id, eos_id]`)
    pub ple_prev_tokens: [u32; 2],
    pub eos_token_id: u32,
    /// Prefix tokens currently resident in this slot (for zero-recompute prefix cache hits!)
    pub prefix_tokens: Vec<u32>,
    /// Active loop passes (`1..=3`) used to populate `prefix_tokens` (prevents `passes=1` & `passes=3` from evicting each other!)
    pub prefix_passes: usize,
    /// Lazily allocated recurrent-state snapshot at the latest shared system-prompt prefix
    pub prefix_snap: Option<Qwen4RecurrentSnap>,
    /// Lazily allocated rolling full-conversation prefix snapshot (4-aligned end of last prompt)
    pub conv_snap: Option<Qwen4RecurrentSnap>,
    /// Immutable pooled checkpoint currently seeded into this slot's QSA KV buffers (zero extra
    /// per-slot recurrent VRAM allocation; restored directly on `try_restore_prefix_snap`).
    pub pooled_seed_snap: Option<Arc<PrefixCheckpoint>>,
    /// Cached Blackwell CUDA Graphs for single-token decode: keyed by `(cfg_key, slot_uid, topk_k)`
    pub decode_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64, usize), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for single-token sampled/penalized/overlay decode: keyed by `(cfg_key, slot_uid)`
    pub sampled_decode_graphs: std::collections::HashMap<(Qwen4GraphConfigKey, u64), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for multi-row speculative verify (`rows = 2..=8`):
    /// keyed by `(cfg_key, slot_uid, rows, verify_mode)`.
    pub verify_graphs:
        std::collections::HashMap<(Qwen4GraphConfigKey, u64, usize, u8), CudaGraphExec>,
    /// Cached Blackwell CUDA Graphs for DDTree + Twig hybrid tree verify (`T in 8..=24`):
    /// keyed by `(cfg_key, slot_uid, tree_nodes, tree_mode)`.
    pub(crate) tree_verify_graphs:
        super::graphs::LruGraphCache<(Qwen4GraphConfigKey, u64, usize, u8), CudaGraphExec>,
    pub graph_captures: u64,
    pub graph_replays: u64,
    /// Grouped per-slot speculative drafter state (DFlash2 KV ring).
    pub spec: Qwen4SpecSlotState,
    /// Rolling window of recent generated tokens in the active turn for GPU presence/frequency/repetition penalties.
    pub gen_penalty_ring: std::collections::VecDeque<u32>,
    pub gen_penalty_counts: std::collections::HashMap<u32, u16>,
    /// Incremental O(1) 4-gram / 6-gram suffix index over full 262K prompt+output history.
    pub prompt_lookup_index: PromptLookupIndex,
    /// True when this slot's cached conversation belongs to a `TurnPriority::Background` turn
    /// (preferred eviction victim over warm interactive chats).
    pub is_background: bool,
    /// Optional client session ID (`X-Basalt-Session`) that last populated this slot.
    pub session_id: Option<String>,
    /// Unix timestamp (seconds) when this slot was last updated.
    pub last_used_unix: u64,
    /// True when this slot holds a stateless one-shot vision turn whose VMM pages should
    /// always be reclaimed promptly once the turn finishes, cancels, or errors.
    pub stateless_vision: bool,
}

impl Qwen4SlotStateGpu {
    pub fn gdn_ssm_len(&self) -> usize {
        self.gdn_ssm_n_lin
    }

    pub fn gdn_ssm_visit_ptr(&self, lin_idx: usize) -> *const c_void {
        debug_assert!(lin_idx < self.gdn_ssm_n_lin);
        unsafe {
            (self.gdn_ssm_slab.as_ptr() as *const u8).add(lin_idx * self.gdn_ssm_visit_bytes)
                as *const c_void
        }
    }

    pub fn gdn_ssm_visit_mut_ptr(&mut self, lin_idx: usize) -> *mut c_void {
        debug_assert!(lin_idx < self.gdn_ssm_n_lin);
        let offset = lin_idx * self.gdn_ssm_visit_bytes;
        unsafe { (self.gdn_ssm_slab.as_mut_ptr() as *mut u8).add(offset) as *mut c_void }
    }

    pub fn gdn_ssm_total_bytes(&self) -> usize {
        self.gdn_ssm_slab.bytes()
    }

    pub fn alloc(w: &Qwen4Weights, max_ctx: usize, stream: &CudaStream) -> Result<Self> {
        Self::alloc_for_passes(w, max_ctx, 3, stream)
    }

    /// Allocate Qwen4 slot state sized for at most `max_passes` (`1..=3`).
    /// Passing `max_passes = 1` allocates only the 40 base layers (30 GDN + 10 QSA KV caches),
    /// reclaiming ~2.6 GiB per 327K chat lane (~11.8 GiB across 5 slots) vs `max_passes = 3`!
    pub fn alloc_for_passes(
        w: &Qwen4Weights,
        max_ctx: usize,
        max_passes: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        Self::alloc_for_passes_kv(w, max_ctx, max_passes, stream, KvQuant::Fp8)
    }

    /// Allocate with an explicit KV storage format. NVFP4 slots allocate
    /// packed data buffers plus per-block scale buffers; kernels must be
    /// launched with the matching format (see `kv_quant`).
    pub fn alloc_for_passes_kv(
        w: &Qwen4Weights,
        max_ctx: usize,
        max_passes: usize,
        stream: &CudaStream,
        kv_quant: KvQuant,
    ) -> Result<Self> {
        let g = &w.geometry;
        let max_passes = max_passes.clamp(1, 3);
        if max_ctx == 0 {
            bail!("Qwen4SlotStateGpu max_ctx must be > 0");
        }
        let max_ctx_aligned = max_ctx
            .checked_add(3)
            .ok_or_else(|| anyhow::anyhow!("Qwen4SlotStateGpu max_ctx={max_ctx} overflow"))?
            / 4
            * 4;
        let max_supported_ctx = QWEN4_QSA_MAX_IDX_BLOCKS * 4;
        if max_ctx_aligned > max_supported_ctx {
            bail!(
                "Qwen4SlotStateGpu max_ctx={max_ctx} (aligned {max_ctx_aligned}) exceeds QSA_MAX_IDX_BLOCKS limit ({max_supported_ctx})"
            );
        }
        let (_, base_lin, base_full) = barbatos_loader::Qwen4ModelGeometry::build_visits(
            g.n_layers,
            g.loop_start,
            g.loop_end,
            max_passes,
            &g.full_pattern,
        );
        // When max_passes > 1, ensure room for Open-Channel v4 T=3 on [12,28) (54 linear + 18 full).
        let (n_lin, n_full) = if max_passes <= 1 {
            (base_lin, base_full)
        } else {
            (
                base_lin.max(g.num_linear_visits).max(54),
                base_full.max(g.num_full_visits).max(18),
            )
        };
        let ssm_elem_bytes = if super::qwen4_gdn_state_fp16() { 2 } else { 4 };
        // Scaled FP16 appends one FP32 scale per (v_head, k_row, 16-v_col block):
        // 1 MiB FP16 data + 128 KiB scales = 1.125 MiB/visit (vs 2 MiB FP32).
        let ssm_bytes = if super::qwen4_gdn_state_fp16() {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
                + g.ssm_val_heads * g.ssm_head_dim * (g.ssm_head_dim / 16) * 4
        } else {
            g.ssm_val_heads * g.ssm_head_dim * g.ssm_head_dim * ssm_elem_bytes
        };
        let conv_dim = (g.ssm_key_heads * 2 + g.ssm_val_heads) * g.ssm_head_dim; // 8192
        let conv_bytes = conv_dim * (g.ssm_conv_kernel - 1) * 4; // 96 KiB

        let ssm_visit_bytes = gdn_ssm_visit_stride(ssm_bytes);
        let mut gdn_ssm_slab = DeviceBuf::alloc(gdn_ssm_total_slab_bytes(n_lin, ssm_visit_bytes))?;
        gdn_ssm_slab.zero_async(stream)?;
        let mut gdn_conv = Vec::with_capacity(n_lin);
        let mut ssm_ptrs_h = Vec::with_capacity(n_lin);
        let mut conv_ptrs_h = Vec::with_capacity(n_lin);
        for lin_idx in 0..n_lin {
            let mut c = DeviceBuf::alloc(conv_bytes)?;
            c.zero_async(stream)?;
            let ssm_ptr = unsafe {
                (gdn_ssm_slab.as_ptr() as *const u8).add(lin_idx * ssm_visit_bytes) as u64
            };
            ssm_ptrs_h.push(ssm_ptr);
            conv_ptrs_h.push(c.as_ptr() as u64);
            gdn_conv.push(c);
        }
        let mut gdn_ssm_ptrs = DeviceBuf::alloc(n_lin * 8)?;
        let mut gdn_conv_ptrs = DeviceBuf::alloc(n_lin * 8)?;
        unsafe {
            gdn_ssm_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(ssm_ptrs_h.as_ptr() as *const u8, n_lin * 8),
                stream,
            )?;
            gdn_conv_ptrs.copy_from_host_async(
                std::slice::from_raw_parts(conv_ptrs_h.as_ptr() as *const u8, n_lin * 8),
                stream,
            )?;
        }

        let kv_row_bytes = g.n_head_kv * kv_quant.data_bytes_per_token_head(g.head_dim);
        let scl_row_bytes = g.n_head_kv * kv_quant.scale_bytes_per_token_head(g.head_dim);
        let idx_blk_row_bytes = g.indexer_head_dim;
        let kv_bytes = max_ctx_aligned * kv_row_bytes;
        let kv_scl_bytes = max_ctx_aligned * scl_row_bytes;
        let idx_raw_bytes = 32 * g.indexer_head_dim * 4; // F32 32-token ring (16 KiB/visit vs >128 MiB!)
        let idx_blk_bytes = (max_ctx_aligned / 4) * idx_blk_row_bytes; // FP8
        let want_vmm = super::runtime_config::paged_kv_from_env();
        let vmm_ok = want_vmm && VmmBuf::granularity(barbatos_cuda_sys::active_device_id()).is_ok();
        if want_vmm && !vmm_ok {
            tracing::warn!("BARBATOS_QWEN4_PAGED_KV=1 requested, but CUDA VMM is unavailable; falling back to contiguous cudaMalloc");
        }
        let mut qsa_k = Vec::with_capacity(n_full);
        let mut qsa_v = Vec::with_capacity(n_full);
        let mut qsa_k_scl = Vec::with_capacity(n_full);
        let mut qsa_v_scl = Vec::with_capacity(n_full);
        let mut qsa_idx_k_raw = Vec::with_capacity(n_full);
        let mut qsa_idx_k_blk = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let (k, v, ib) = if vmm_ok {
                (
                    KvSlotBuf::alloc_vmm(kv_bytes)?,
                    KvSlotBuf::alloc_vmm(kv_bytes)?,
                    KvSlotBuf::alloc_vmm(idx_blk_bytes)?,
                )
            } else {
                (
                    KvSlotBuf::alloc_contiguous(kv_bytes, stream)?,
                    KvSlotBuf::alloc_contiguous(kv_bytes, stream)?,
                    KvSlotBuf::alloc_contiguous(idx_blk_bytes, stream)?,
                )
            };
            let mut ir = DeviceBuf::alloc(idx_raw_bytes)?;
            ir.zero_async(stream)?;
            qsa_k.push(k);
            qsa_v.push(v);
            if kv_scl_bytes > 0 {
                let (ks, vs) = if vmm_ok {
                    (
                        KvSlotBuf::alloc_vmm(kv_scl_bytes)?,
                        KvSlotBuf::alloc_vmm(kv_scl_bytes)?,
                    )
                } else {
                    (
                        KvSlotBuf::alloc_contiguous(kv_scl_bytes, stream)?,
                        KvSlotBuf::alloc_contiguous(kv_scl_bytes, stream)?,
                    )
                };
                qsa_k_scl.push(ks);
                qsa_v_scl.push(vs);
            }
            qsa_idx_k_raw.push(ir);
            qsa_idx_k_blk.push(ib);
        }

        let mut ple_conv_hist = DeviceBuf::alloc(g.hc_count * g.n_embd * 9 * 4)?;
        ple_conv_hist.zero_async(stream)?;
        stream.sync()?;

        let default_loop_cfg = Qwen4LoopConfig::from_weights(w);
        let init_fp = Qwen4LoopFingerprint::from_cfg(
            &default_loop_cfg,
            default_loop_cfg.passes.clamp(1, max_passes),
            0,
        );
        Ok(Self {
            slot_uid: NEXT_QWEN4_SLOT_UID.fetch_add(1, Ordering::Relaxed),
            max_ctx: max_ctx_aligned,
            pos: 0,
            max_passes,
            last_loop_fp: init_fp,
            gdn_ssm_slab,
            gdn_ssm_n_lin: n_lin,
            gdn_ssm_visit_bytes: ssm_visit_bytes,
            gdn_conv,
            gdn_ssm_ptrs,
            gdn_conv_ptrs,
            kv_quant,
            qsa_k,
            qsa_v,
            qsa_k_scl,
            qsa_v_scl,
            qsa_idx_k_raw,
            qsa_idx_k_blk,
            vmm_paged: vmm_ok,
            kv_row_bytes,
            scl_row_bytes,
            idx_blk_row_bytes,
            priv_writable_lo: 0,
            priv_writable_hi: if vmm_ok { 0 } else { max_ctx_aligned },
            ple_conv_hist,
            ple_prev_tokens: [g.eos_token_id, g.eos_token_id],
            eos_token_id: g.eos_token_id,
            prefix_tokens: Vec::new(),
            prefix_passes: 0,
            prefix_snap: None,
            conv_snap: None,
            pooled_seed_snap: None,
            decode_graphs: std::collections::HashMap::new(),
            sampled_decode_graphs: std::collections::HashMap::new(),
            verify_graphs: std::collections::HashMap::new(),
            tree_verify_graphs: super::graphs::LruGraphCache::new(),
            graph_captures: 0,
            graph_replays: 0,
            spec: Qwen4SpecSlotState::new(),
            gen_penalty_ring: std::collections::VecDeque::with_capacity(QWEN4_PENALTY_WINDOW),
            gen_penalty_counts: std::collections::HashMap::with_capacity(256),
            prompt_lookup_index: PromptLookupIndex::new(),
            is_background: false,
            session_id: None,
            last_used_unix: 0,
            stateless_vision: false,
        })
    }

    pub fn reset_gen_penalty_window(&mut self) {
        self.gen_penalty_ring.clear();
        self.gen_penalty_counts.clear();
    }

    pub fn record_gen_token(&mut self, tok: u32) {
        if self.gen_penalty_ring.len() >= QWEN4_PENALTY_WINDOW {
            if let Some(old) = self.gen_penalty_ring.pop_front() {
                if let Some(c) = self.gen_penalty_counts.get_mut(&old) {
                    if *c <= 1 {
                        self.gen_penalty_counts.remove(&old);
                    } else {
                        *c -= 1;
                    }
                }
            }
        }
        self.gen_penalty_ring.push_back(tok);
        let entry = self.gen_penalty_counts.entry(tok).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    pub fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        self.pos = 0;
        self.ple_prev_tokens = [self.eos_token_id, self.eos_token_id];
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        self.prompt_lookup_index.clear();
        // Invalidate snapshot metadata whenever KV positions [0..) will be overwritten
        // (keep allocated DeviceBufs for zero-alloc reuse).
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        self.pooled_seed_snap = None;
        self.spec.reset_and_invalidate();
        self.gdn_ssm_slab.zero_async(stream)?;
        for b in &mut self.gdn_conv {
            b.zero_async(stream)?;
        }
        self.ple_conv_hist.zero_async(stream)?;
        stream.sync()?;
        if self.vmm_paged {
            for b in &mut self.qsa_k {
                b.unmap_all();
            }
            for b in &mut self.qsa_v {
                b.unmap_all();
            }
            for b in &mut self.qsa_k_scl {
                b.unmap_all();
            }
            for b in &mut self.qsa_v_scl {
                b.unmap_all();
            }
            for b in &mut self.qsa_idx_k_blk {
                b.unmap_all();
            }
            self.priv_writable_lo = 0;
            self.priv_writable_hi = 0;
        }
        Ok(())
    }

    /// Full slot reset for idle/low-VRAM reclaim, `fork_think` sibling teardown, or cancelled
    /// cold-prefill cleanup: resets GPU state + unmaps VMM pages AND clears session/background/TTL
    /// metadata so subsequent slot selection never misclassifies an emptied slot.
    pub fn reset_for_reclaim(&mut self, stream: &CudaStream) -> Result<()> {
        self.reset(stream)?;
        self.session_id = None;
        self.is_background = false;
        self.last_used_unix = 0;
        self.stateless_vision = false;
        Ok(())
    }

    fn unmap_all_vmm_buffers(&mut self) {
        if self.vmm_paged {
            for b in &mut self.qsa_k {
                b.unmap_all();
            }
            for b in &mut self.qsa_v {
                b.unmap_all();
            }
            for b in &mut self.qsa_k_scl {
                b.unmap_all();
            }
            for b in &mut self.qsa_v_scl {
                b.unmap_all();
            }
            for b in &mut self.qsa_idx_k_blk {
                b.unmap_all();
            }
            self.priv_writable_lo = 0;
            self.priv_writable_hi = 0;
        }
    }

    /// Ensure QSA KV + scale + indexer pages covering token range `[start_tok, end_tok)` are
    /// mapped AND privately writable (on-demand VMM mapping + hardware Copy-on-Write split).
    ///
    /// Fast path when `!vmm_paged` or already privately mapped: single integer comparison (~1 ns).
    pub fn ensure_kv_writable_range(
        &mut self,
        start_tok: usize,
        end_tok: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if !self.vmm_paged {
            return Ok(());
        }
        let end_clamped = end_tok.min(self.max_ctx);
        if end_clamped <= start_tok {
            return Ok(());
        }
        if start_tok >= self.priv_writable_lo && end_clamped <= self.priv_writable_hi {
            return Ok(());
        }
        let preserve_prefix = start_tok > 0;
        let kv_start = start_tok * self.kv_row_bytes;
        let kv_end = end_clamped * self.kv_row_bytes;
        let scl_start = start_tok * self.scl_row_bytes;
        let scl_end = end_clamped * self.scl_row_bytes;
        let idx_start = (start_tok / 4) * self.idx_blk_row_bytes;
        let idx_end = end_clamped.div_ceil(4) * self.idx_blk_row_bytes;

        for b in &mut self.qsa_k {
            b.ensure_writable_bytes(kv_start, kv_end, preserve_prefix, stream)?;
        }
        for b in &mut self.qsa_v {
            b.ensure_writable_bytes(kv_start, kv_end, preserve_prefix, stream)?;
        }
        if self.scl_row_bytes > 0 {
            for b in &mut self.qsa_k_scl {
                b.ensure_writable_bytes(scl_start, scl_end, preserve_prefix, stream)?;
            }
            for b in &mut self.qsa_v_scl {
                b.ensure_writable_bytes(scl_start, scl_end, preserve_prefix, stream)?;
            }
        }
        for b in &mut self.qsa_idx_k_blk {
            b.ensure_writable_bytes(idx_start, idx_end, preserve_prefix, stream)?;
        }

        // Compute the intersection of fully privately-writable chunks across all 5 buffer sets
        // so subsequent decode steps inside the same 2 MiB page hit the 1-ns integer fast path.
        let mut safe_hi = self.max_ctx;
        if let Some(b) = self.qsa_k.first() {
            let c = b.chunk_bytes().max(1);
            let last_chunk = (kv_end.saturating_sub(1)) / c;
            safe_hi = safe_hi.min(((last_chunk + 1) * c) / self.kv_row_bytes.max(1));
        }
        if let Some(b) = self.qsa_k_scl.first() {
            let c = b.chunk_bytes().max(1);
            let last_chunk = (scl_end.saturating_sub(1)) / c;
            if let Some(hi) = ((last_chunk + 1) * c).checked_div(self.scl_row_bytes) {
                safe_hi = safe_hi.min(hi);
            }
        }
        if let Some(b) = self.qsa_idx_k_blk.first() {
            let c = b.chunk_bytes().max(1);
            let last_chunk = (idx_end.saturating_sub(1)) / c;
            let blks = ((last_chunk + 1) * c) / self.idx_blk_row_bytes.max(1);
            safe_hi = safe_hi.min(blks.saturating_mul(4));
        }
        let new_lo = start_tok;
        let new_hi = safe_hi.max(end_clamped);
        if self.priv_writable_lo == self.priv_writable_hi {
            self.priv_writable_lo = new_lo;
            self.priv_writable_hi = new_hi;
        } else if new_lo <= self.priv_writable_hi && new_hi >= self.priv_writable_lo {
            self.priv_writable_lo = self.priv_writable_lo.min(new_lo);
            self.priv_writable_hi = self.priv_writable_hi.max(new_hi);
        } else {
            self.priv_writable_lo = new_lo;
            self.priv_writable_hi = new_hi;
        }
        Ok(())
    }

    /// Physical VRAM currently backed by this slot's QSA KV + indexer buffers.
    pub fn kv_physical_bytes(&self) -> usize {
        self.qsa_k.iter().map(|b| b.physical_bytes()).sum::<usize>()
            + self.qsa_v.iter().map(|b| b.physical_bytes()).sum::<usize>()
            + self
                .qsa_k_scl
                .iter()
                .map(|b| b.physical_bytes())
                .sum::<usize>()
            + self
                .qsa_v_scl
                .iter()
                .map(|b| b.physical_bytes())
                .sum::<usize>()
            + self
                .qsa_idx_k_blk
                .iter()
                .map(|b| b.physical_bytes())
                .sum::<usize>()
    }

    /// Total reserved virtual QSA KV + indexer bytes for this slot.
    pub fn kv_reserved_bytes(&self) -> usize {
        self.qsa_k.iter().map(|b| b.bytes()).sum::<usize>()
            + self.qsa_v.iter().map(|b| b.bytes()).sum::<usize>()
            + self.qsa_k_scl.iter().map(|b| b.bytes()).sum::<usize>()
            + self.qsa_v_scl.iter().map(|b| b.bytes()).sum::<usize>()
            + self.qsa_idx_k_blk.iter().map(|b| b.bytes()).sum::<usize>()
    }

    /// Number of 2 MiB VMM chunks currently shared zero-copy with sibling slots.
    pub fn kv_shared_chunks(&self) -> usize {
        self.qsa_k.iter().map(|b| b.shared_chunks()).sum::<usize>()
            + self.qsa_v.iter().map(|b| b.shared_chunks()).sum::<usize>()
            + self
                .qsa_k_scl
                .iter()
                .map(|b| b.shared_chunks())
                .sum::<usize>()
            + self
                .qsa_v_scl
                .iter()
                .map(|b| b.shared_chunks())
                .sum::<usize>()
            + self
                .qsa_idx_k_blk
                .iter()
                .map(|b| b.shared_chunks())
                .sum::<usize>()
    }

    /// Deep-clone the live GPU KV + GDN SSM + PLE recurrent state from `src` into `self`
    /// (with zero-copy CoW 2 MiB VMM page sharing when `BARBATOS_QWEN4_PAGED_KV=1`!).
    /// Used by `fork_think` to launch simultaneous parallel thought branches across sibling GPU slots.
    pub fn clone_state_from(
        &mut self,
        src: &mut Qwen4SlotStateGpu,
        stream: &CudaStream,
    ) -> Result<()> {
        if src.pos > self.max_ctx {
            bail!(
                "cannot clone slot state: src.pos={} exceeds dst.max_ctx={}",
                src.pos,
                self.max_ctx
            );
        }
        if src.gdn_ssm_len() > self.gdn_ssm_len() || src.qsa_k.len() > self.qsa_k.len() {
            bail!(
                "cannot clone slot state: layer visit count mismatch (src lin={} full={}, dst lin={} full={})",
                src.gdn_ssm_len(),
                src.qsa_k.len(),
                self.gdn_ssm_len(),
                self.qsa_k.len()
            );
        }
        if src.gdn_ssm_visit_bytes != self.gdn_ssm_visit_bytes {
            bail!(
                "cannot clone slot state: GDN SSM visit stride mismatch (src={}, dst={})",
                src.gdn_ssm_visit_bytes,
                self.gdn_ssm_visit_bytes
            );
        }
        if src.kv_quant != self.kv_quant {
            bail!(
                "cannot clone slot state: kv_quant mismatch (src={}, dst={})",
                src.kv_quant.as_str(),
                self.kv_quant.as_str()
            );
        }
        // Invalidate child's prefix/conv cache affinity so temporary forked branches never falsely
        // match a future unrelated chat turn, while keeping allocated snapshot buffers reusable.
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        self.prompt_lookup_index.clear();
        if let Some(ref mut s) = self.prefix_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        if let Some(ref mut s) = self.conv_snap {
            s.pos = 0;
            s.tokens.clear();
        }
        self.pooled_seed_snap = None;
        self.spec.reset_and_invalidate();

        let st = stream.raw();
        let ssm_copy_bytes = src.gdn_ssm_total_bytes().min(self.gdn_ssm_total_bytes());
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.gdn_ssm_slab.as_mut_ptr(),
                src.gdn_ssm_slab.as_ptr(),
                ssm_copy_bytes,
                st,
            )
        })?;
        for (dst, s) in self.gdn_conv.iter_mut().zip(src.gdn_conv.iter()) {
            let n = s.bytes().min(dst.bytes());
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), s.as_ptr(), n, st)
            })?;
        }
        let ple_n = src.ple_conv_hist.bytes().min(self.ple_conv_hist.bytes());
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                self.ple_conv_hist.as_mut_ptr(),
                src.ple_conv_hist.as_ptr(),
                ple_n,
                st,
            )
        })?;

        if src.pos > 0 {
            if self.vmm_paged || src.vmm_paged {
                // Ensure no in-flight GPU kernel is still touching `src` or `self` before VMM MMU updates.
                stream.sync()?;
            }
            let kv_copy_bytes = src.pos * src.kv_row_bytes;
            let blk_count = src.pos.div_ceil(4);
            let idx_blk_copy_bytes = blk_count * src.idx_blk_row_bytes;
            let scl_copy_bytes = src.pos * src.scl_row_bytes;

            // Invalidate private-writable watermarks BEFORE exporting CoW chunks so a mid-loop
            // error can never leave either slot believing a now-PROT_READ chunk is still writable.
            if self.vmm_paged {
                self.priv_writable_lo = 0;
                self.priv_writable_hi = 0;
                src.priv_writable_lo = 0;
                src.priv_writable_hi = 0;
            }
            let copy_res: Result<()> = (|| {
                for i in 0..src.qsa_k.len() {
                    self.qsa_k[i].share_prefix_and_copy_tail(
                        &mut src.qsa_k[i],
                        kv_copy_bytes,
                        stream,
                    )?;
                    self.qsa_v[i].share_prefix_and_copy_tail(
                        &mut src.qsa_v[i],
                        kv_copy_bytes,
                        stream,
                    )?;
                    if !src.qsa_k_scl.is_empty() {
                        self.qsa_k_scl[i].share_prefix_and_copy_tail(
                            &mut src.qsa_k_scl[i],
                            scl_copy_bytes,
                            stream,
                        )?;
                        self.qsa_v_scl[i].share_prefix_and_copy_tail(
                            &mut src.qsa_v_scl[i],
                            scl_copy_bytes,
                            stream,
                        )?;
                    }
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.qsa_idx_k_raw[i].as_mut_ptr(),
                            src.qsa_idx_k_raw[i].as_ptr(),
                            src.qsa_idx_k_raw[i]
                                .bytes()
                                .min(self.qsa_idx_k_raw[i].bytes()),
                            st,
                        )
                    })?;
                    if idx_blk_copy_bytes > 0 {
                        self.qsa_idx_k_blk[i].share_prefix_and_copy_tail(
                            &mut src.qsa_idx_k_blk[i],
                            idx_blk_copy_bytes,
                            stream,
                        )?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = copy_res {
                let _ = stream.sync();
                self.unmap_all_vmm_buffers();
                return Err(e);
            }
        }

        self.pos = src.pos;
        self.ple_prev_tokens = src.ple_prev_tokens;
        self.last_loop_fp = src.last_loop_fp;
        self.eos_token_id = src.eos_token_id;
        Ok(())
    }

    /// Seed this slot's QSA KV prefix `[0..cp.pos)` and immutable recurrent anchor directly from
    /// a shared `PrefixCheckpoint` in `PrefixCheckpointPool` (zero contention on any busy slot!).
    ///
    /// - Full 2 MiB VMM chunks are mapped zero-copy Read-Only CoW (`Arc<VmmPhysicalChunk>`).
    /// - Trailing partial slices (`< 2 MiB`) and the 16 KiB/visit indexer raw ring are D2D-copied
    ///   from the checkpoint's immutable `tail_slab` into private writable chunks.
    /// - Recurrent state (`gdn_ssm`, `gdn_conv`, `ple_conv`) is referenced via `self.pooled_seed_snap`
    ///   with ZERO extra per-slot recurrent VRAM allocation and restored directly on `try_restore_prefix_snap`.
    pub fn seed_from_prefix_checkpoint(
        &mut self,
        cp: &Arc<PrefixCheckpoint>,
        stream: &CudaStream,
    ) -> Result<bool> {
        let p = &cp.payload;
        let sp = cp.pos;
        let n_full = p.qsa_k.len();
        let has_scl = !p.qsa_k_scl.is_empty();
        if sp == 0
            || (sp & 3) != 0
            || cp.tokens.len() != sp
            || sp > self.max_ctx
            || n_full == 0
            || p.gdn_ssm_n_lin > self.gdn_ssm_len()
            || p.gdn_ssm_visit_bytes != self.gdn_ssm_visit_bytes
            || n_full > self.qsa_k.len()
            || cp.kv_quant != self.kv_quant
            || p.kv_row_bytes != self.kv_row_bytes
            || p.scl_row_bytes != self.scl_row_bytes
            || p.idx_blk_row_bytes != self.idx_blk_row_bytes
            || self.vmm_paged != (p.vmm_chunk_bytes > 0)
            || has_scl != !self.qsa_k_scl.is_empty()
        {
            return Ok(false);
        }

        self.pos = 0;
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        self.prompt_lookup_index.clear();
        if let Some(ref mut ps) = self.prefix_snap {
            ps.pos = 0;
            ps.tokens.clear();
        }
        if let Some(ref mut cs) = self.conv_snap {
            cs.pos = 0;
            cs.tokens.clear();
        }
        self.pooled_seed_snap = None;
        self.spec.reset_and_invalidate();

        if self.vmm_paged {
            // Ensure no in-flight GPU work touches `self`'s VA range before VMM MMU updates.
            stream.sync()?;
            self.priv_writable_lo = 0;
            self.priv_writable_hi = 0;
        }

        let st = stream.raw();
        let slice_ptr = |tail_bytes: usize, slab_off: usize| -> *const c_void {
            if tail_bytes > 0 {
                p.tail_ptr(slab_off)
            } else {
                std::ptr::null()
            }
        };

        let restore_res: Result<bool> = (|| {
            for i in 0..n_full {
                let ks = &p.qsa_k[i];
                if !unsafe {
                    self.qsa_k[i].restore_from_pooled(
                        &ks.shared_chunks,
                        slice_ptr(ks.tail_bytes, ks.tail_slab_off),
                        ks.tail_dst_off,
                        ks.tail_bytes,
                        stream,
                    )
                }? {
                    return Ok(false);
                }
                let vs = &p.qsa_v[i];
                if !unsafe {
                    self.qsa_v[i].restore_from_pooled(
                        &vs.shared_chunks,
                        slice_ptr(vs.tail_bytes, vs.tail_slab_off),
                        vs.tail_dst_off,
                        vs.tail_bytes,
                        stream,
                    )
                }? {
                    return Ok(false);
                }
                if has_scl {
                    let kss = &p.qsa_k_scl[i];
                    if !unsafe {
                        self.qsa_k_scl[i].restore_from_pooled(
                            &kss.shared_chunks,
                            slice_ptr(kss.tail_bytes, kss.tail_slab_off),
                            kss.tail_dst_off,
                            kss.tail_bytes,
                            stream,
                        )
                    }? {
                        return Ok(false);
                    }
                    let vss = &p.qsa_v_scl[i];
                    if !unsafe {
                        self.qsa_v_scl[i].restore_from_pooled(
                            &vss.shared_chunks,
                            slice_ptr(vss.tail_bytes, vss.tail_slab_off),
                            vss.tail_dst_off,
                            vss.tail_bytes,
                            stream,
                        )
                    }? {
                        return Ok(false);
                    }
                }
                let ibs = &p.qsa_idx_k_blk[i];
                if !unsafe {
                    self.qsa_idx_k_blk[i].restore_from_pooled(
                        &ibs.shared_chunks,
                        slice_ptr(ibs.tail_bytes, ibs.tail_slab_off),
                        ibs.tail_dst_off,
                        ibs.tail_bytes,
                        stream,
                    )
                }? {
                    return Ok(false);
                }
                if p.idx_raw_bytes > 0 {
                    let raw_n = p.idx_raw_bytes.min(self.qsa_idx_k_raw[i].bytes());
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            self.qsa_idx_k_raw[i].as_mut_ptr(),
                            p.tail_ptr(p.qsa_idx_k_raw_offsets[i]),
                            raw_n,
                            st,
                        )
                    })?;
                }
            }
            Ok(true)
        })();
        match restore_res {
            Ok(true) => {}
            Ok(false) => {
                let _ = stream.sync();
                self.unmap_all_vmm_buffers();
                return Ok(false);
            }
            Err(e) => {
                let _ = stream.sync();
                self.unmap_all_vmm_buffers();
                return Err(e);
            }
        }

        self.pooled_seed_snap = Some(Arc::clone(cp));
        self.last_loop_fp = cp.loop_fp;
        self.eos_token_id = cp.eos_token_id;
        stream.sync()?;
        Ok(true)
    }

    /// Seed this slot's system-prompt `prefix_snap` and QSA KV prefix `[0..snap.pos)` from a
    /// sibling slot via async D2D memcpys (~0.2 ms for a 21K system prompt vs ~3.5 s cold prefill).
    /// Synchronizes `stream` before returning so `src` may be unlocked safely immediately after.
    pub fn clone_prefix_snap_from(
        &mut self,
        src: &mut Qwen4SlotStateGpu,
        stream: &CudaStream,
    ) -> Result<bool> {
        self.clone_snap_from(src, false, stream)
    }

    /// Seed this slot's `prefix_snap` (`use_conv = false`) OR `conv_snap` (`use_conv = true`) and
    /// QSA KV prefix `[0..snap.pos)` from an idle sibling slot via zero-copy VMM CoW sharing +
    /// async tail D2D memcpy. Synchronizes `stream` before returning so `src` may be unlocked safely.
    pub fn clone_snap_from(
        &mut self,
        src: &mut Qwen4SlotStateGpu,
        use_conv: bool,
        stream: &CudaStream,
    ) -> Result<bool> {
        let src_snap_meta = if use_conv {
            src.conv_snap.as_ref().map(|p| (p.pos, p.tokens.len()))
        } else {
            src.prefix_snap.as_ref().map(|p| (p.pos, p.tokens.len()))
        };
        let Some(ps) = src_snap_meta else {
            return Ok(false);
        };
        let sp = ps.0;
        if sp == 0
            || (sp & 3) != 0
            || ps.1 != sp
            || sp > self.max_ctx
            || src.gdn_ssm_len() > self.gdn_ssm_len()
            || src.gdn_ssm_visit_bytes != self.gdn_ssm_visit_bytes
            || src.qsa_k.len() > self.qsa_k.len()
            || src.kv_quant != self.kv_quant
        {
            return Ok(false);
        }

        let target_missing = if use_conv {
            self.conv_snap.is_none()
        } else {
            self.prefix_snap.is_none()
        };
        if target_missing {
            let ps_ref = if use_conv {
                src.conv_snap.as_ref().unwrap()
            } else {
                src.prefix_snap.as_ref().unwrap()
            };
            let needed = Self::snap_alloc_bytes(
                &ps_ref.gdn_ssm_slab,
                &ps_ref.gdn_conv,
                &ps_ref.ple_conv_hist,
            );
            let min_free = super::graphs::snap_alloc_min_free_bytes();
            if !super::graphs::has_free_vram_for_alloc(needed, min_free) {
                tracing::warn!(
                    slot_uid = self.slot_uid,
                    use_conv,
                    needed_mib = needed / (1024 * 1024),
                    free_mib = super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    min_free_mib = min_free / (1024 * 1024),
                    "skipping sibling snap seed to preserve GPU VRAM reserve"
                );
                return Ok(false);
            }
        }

        self.pos = 0;
        self.prefix_tokens.clear();
        self.prefix_passes = 0;
        self.reset_gen_penalty_window();
        self.prompt_lookup_index.clear();
        if use_conv {
            if let Some(ref mut ps) = self.prefix_snap {
                ps.pos = 0;
                ps.tokens.clear();
            }
        } else if let Some(ref mut cs) = self.conv_snap {
            cs.pos = 0;
            cs.tokens.clear();
        }
        self.pooled_seed_snap = None;
        self.spec.reset_and_invalidate();

        if self.vmm_paged || src.vmm_paged {
            stream.sync()?;
        }
        let st = stream.raw();
        let kv_copy_bytes = sp * src.kv_row_bytes;
        let idx_blk_copy_bytes = (sp / 4) * src.idx_blk_row_bytes;
        let scl_copy_bytes = sp * src.scl_row_bytes;

        // Invalidate private-writable watermarks BEFORE exporting CoW chunks so a mid-loop
        // error can never leave either slot believing a now-PROT_READ chunk is still writable.
        if self.vmm_paged {
            self.priv_writable_lo = 0;
            self.priv_writable_hi = 0;
            src.priv_writable_lo = 0;
            src.priv_writable_hi = 0;
        }
        for i in 0..src.qsa_k.len() {
            self.qsa_k[i].share_prefix_and_copy_tail(&mut src.qsa_k[i], kv_copy_bytes, stream)?;
            self.qsa_v[i].share_prefix_and_copy_tail(&mut src.qsa_v[i], kv_copy_bytes, stream)?;
            if !src.qsa_k_scl.is_empty() {
                self.qsa_k_scl[i].share_prefix_and_copy_tail(
                    &mut src.qsa_k_scl[i],
                    scl_copy_bytes,
                    stream,
                )?;
                self.qsa_v_scl[i].share_prefix_and_copy_tail(
                    &mut src.qsa_v_scl[i],
                    scl_copy_bytes,
                    stream,
                )?;
            }
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    self.qsa_idx_k_raw[i].as_mut_ptr(),
                    src.qsa_idx_k_raw[i].as_ptr(),
                    src.qsa_idx_k_raw[i]
                        .bytes()
                        .min(self.qsa_idx_k_raw[i].bytes()),
                    st,
                )
            })?;
            if idx_blk_copy_bytes > 0 {
                self.qsa_idx_k_blk[i].share_prefix_and_copy_tail(
                    &mut src.qsa_idx_k_blk[i],
                    idx_blk_copy_bytes,
                    stream,
                )?;
            }
        }

        let ps = if use_conv {
            src.conv_snap.as_ref().unwrap()
        } else {
            src.prefix_snap.as_ref().unwrap()
        };
        let target_slot = if use_conv {
            &mut self.conv_snap
        } else {
            &mut self.prefix_snap
        };
        let saved = Self::save_snap_into(
            target_slot,
            sp,
            ps.ple_prev_tokens,
            &ps.gdn_ssm_slab,
            ps.gdn_ssm_n_lin,
            ps.gdn_ssm_visit_bytes,
            &ps.gdn_conv,
            &ps.ple_conv_hist,
            &mut self.spec.dflash2,
            &ps.tokens,
            ps.loop_fp,
            use_conv,
            stream,
        )?;
        self.last_loop_fp = ps.loop_fp;
        self.eos_token_id = src.eos_token_id;
        stream.sync()?;
        Ok(saved)
    }

    /// Clears all cached CUDA Graphs owned by this slot to reclaim driver memory under VRAM pressure.
    pub fn clear_cached_graphs(&mut self) -> usize {
        let n = self.decode_graphs.len()
            + self.sampled_decode_graphs.len()
            + self.verify_graphs.len()
            + self.tree_verify_graphs.len();
        self.decode_graphs.clear();
        self.sampled_decode_graphs.clear();
        self.verify_graphs.clear();
        self.tree_verify_graphs.clear();
        n
    }

    fn snap_alloc_bytes(
        gdn_ssm_slab: &DeviceBuf,
        gdn_conv: &[DeviceBuf],
        ple_conv_hist: &DeviceBuf,
    ) -> u64 {
        let ssm = gdn_ssm_slab.bytes() as u64;
        let conv: u64 = gdn_conv.iter().map(|b| b.bytes() as u64).sum();
        ssm.saturating_add(conv)
            .saturating_add(ple_conv_hist.bytes() as u64)
    }

    #[allow(clippy::too_many_arguments)]
    fn save_snap_into(
        target: &mut Option<Qwen4RecurrentSnap>,
        pos: usize,
        ple_prev_tokens: [u32; 2],
        gdn_ssm_slab: &DeviceBuf,
        gdn_ssm_n_lin: usize,
        gdn_ssm_visit_bytes: usize,
        gdn_conv: &[DeviceBuf],
        ple_conv_hist: &DeviceBuf,
        dflash2: &mut Option<Qwen4Dflash2SlotState>,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        is_conv: bool,
        stream: &CudaStream,
    ) -> Result<bool> {
        if pos == 0 || (pos & 3) != 0 || tokens.len() != pos {
            return Ok(false);
        }
        if target.is_none() {
            let needed = Self::snap_alloc_bytes(gdn_ssm_slab, gdn_conv, ple_conv_hist);
            let min_free = super::graphs::snap_alloc_min_free_bytes();
            if !super::graphs::has_free_vram_for_alloc(needed, min_free) {
                tracing::warn!(
                    is_conv,
                    needed_mib = needed / (1024 * 1024),
                    free_mib = super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                    min_free_mib = min_free / (1024 * 1024),
                    "skipping optional recurrent snapshot allocation to preserve GPU VRAM reserve"
                );
                return Ok(false);
            }
            let alloc_res: barbatos_cuda_sys::Result<(DeviceBuf, Vec<DeviceBuf>, DeviceBuf)> =
                (|| {
                    let dst_ssm = DeviceBuf::alloc(gdn_ssm_slab.bytes())?;
                    let mut dst_conv = Vec::with_capacity(gdn_conv.len());
                    for b in gdn_conv {
                        dst_conv.push(DeviceBuf::alloc(b.bytes())?);
                    }
                    let dst_ple = DeviceBuf::alloc(ple_conv_hist.bytes())?;
                    Ok((dst_ssm, dst_conv, dst_ple))
                })();
            let (dst_ssm, dst_conv, dst_ple) = match alloc_res {
                Ok(bufs) => bufs,
                Err(e) => {
                    tracing::warn!(
                        is_conv,
                        needed_mib = needed / (1024 * 1024),
                        error = %e,
                        "skipping optional recurrent snapshot allocation after GPU allocation failure"
                    );
                    return Ok(false);
                }
            };
            *target = Some(Qwen4RecurrentSnap {
                tokens: Vec::new(),
                pos: 0,
                passes: loop_fp.passes,
                loop_fp,
                ple_prev_tokens,
                gdn_ssm_slab: dst_ssm,
                gdn_ssm_n_lin,
                gdn_ssm_visit_bytes,
                gdn_conv: dst_conv,
                ple_conv_hist: dst_ple,
            });
        }
        let st = stream.raw();
        let snap = target.as_mut().unwrap();
        if snap.gdn_ssm_slab.bytes() < gdn_ssm_slab.bytes() {
            snap.gdn_ssm_slab = DeviceBuf::alloc(gdn_ssm_slab.bytes())?;
        }
        snap.gdn_ssm_n_lin = gdn_ssm_n_lin;
        snap.gdn_ssm_visit_bytes = gdn_ssm_visit_bytes;
        let ssm_copy_bytes = gdn_ssm_slab.bytes().min(snap.gdn_ssm_slab.bytes());
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                snap.gdn_ssm_slab.as_mut_ptr(),
                gdn_ssm_slab.as_ptr(),
                ssm_copy_bytes,
                st,
            )
        })?;
        for (dst, src) in snap.gdn_conv.iter_mut().zip(gdn_conv.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                snap.ple_conv_hist.as_mut_ptr(),
                ple_conv_hist.as_ptr(),
                ple_conv_hist.bytes(),
                st,
            )
        })?;
        snap.tokens = tokens.to_vec();
        snap.pos = pos;
        snap.passes = loop_fp.passes;
        snap.loop_fp = loop_fp;
        snap.ple_prev_tokens = ple_prev_tokens;
        if let Some(ref mut df2) = dflash2 {
            if is_conv {
                df2.save_conv_snap(pos, stream)?;
            } else {
                df2.save_prefix_snap(pos, stream)?;
            }
        }
        Ok(true)
    }

    fn resolved_restore_loop_fp(&self, passes: usize) -> Qwen4LoopFingerprint {
        let mut fp = ACTIVE_QWEN4_LOOP_FP.lock().unwrap_or(self.last_loop_fp);
        fp.passes = passes;
        fp
    }

    /// Snapshot current GDN + PLE recurrent state at `self.pos` into the system-prompt anchor
    /// (must be a multiple of 4 so QSA 4-token compressed indexer blocks `[0..pos/4)` are complete).
    pub fn save_prefix_snap(
        &mut self,
        tokens: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut fp = self.last_loop_fp;
        fp.passes = passes;
        self.save_prefix_snap_with_fp(tokens, fp, stream)
    }

    /// Snapshot current GDN + PLE recurrent state into the system-prompt anchor with an explicit loop fingerprint.
    pub fn save_prefix_snap_with_fp(
        &mut self,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<()> {
        let _ = Self::save_snap_into(
            &mut self.prefix_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm_slab,
            self.gdn_ssm_n_lin,
            self.gdn_ssm_visit_bytes,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.spec.dflash2,
            tokens,
            loop_fp,
            false,
            stream,
        )?;
        Ok(())
    }

    /// Snapshot current GDN + PLE recurrent state at `self.pos` into the rolling multi-turn
    /// conversation prefix checkpoint (must be a multiple of 4).
    pub fn save_conv_snap(
        &mut self,
        tokens: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let mut fp = self.last_loop_fp;
        fp.passes = passes;
        self.save_conv_snap_with_fp(tokens, fp, stream)
    }

    /// Snapshot current GDN + PLE recurrent state into the rolling conversation checkpoint with an explicit loop fingerprint.
    pub fn save_conv_snap_with_fp(
        &mut self,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<()> {
        let _ = Self::save_snap_into(
            &mut self.conv_snap,
            self.pos,
            self.ple_prev_tokens,
            &self.gdn_ssm_slab,
            self.gdn_ssm_n_lin,
            self.gdn_ssm_visit_bytes,
            &self.gdn_conv,
            &self.ple_conv_hist,
            &mut self.spec.dflash2,
            tokens,
            loop_fp,
            true,
            stream,
        )?;
        Ok(())
    }

    /// Restore recurrent state from the longest matching 4-aligned snapshot (`conv_snap` or `prefix_snap`)
    /// that `prompt_ids` strictly extends. Returns `Some(snap_pos)` on hit (so caller only prefills
    /// `&prompt_ids[snap_pos..]`), else `None`.
    pub fn try_restore_prefix_snap(
        &mut self,
        prompt_ids: &[u32],
        passes: usize,
        stream: &CudaStream,
    ) -> Result<Option<usize>> {
        let fp = self.resolved_restore_loop_fp(passes);
        self.try_restore_prefix_snap_with_fp(prompt_ids, fp, stream)
    }

    /// Restore recurrent state using an explicit full loop-configuration fingerprint.
    pub fn try_restore_prefix_snap_with_fp(
        &mut self,
        prompt_ids: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        stream: &CudaStream,
    ) -> Result<Option<usize>> {
        let conv_meta = self
            .conv_snap
            .as_ref()
            .map(|s| (s.pos, s.passes, s.loop_fp, s.tokens.as_slice()));
        let prefix_meta = self
            .prefix_snap
            .as_ref()
            .map(|s| (s.pos, s.passes, s.loop_fp, s.tokens.as_slice()));
        let pooled_meta = self
            .pooled_seed_snap
            .as_ref()
            .filter(|cp| cp.kv_quant == self.kv_quant)
            .map(|cp| (cp.pos, cp.loop_fp.passes, cp.loop_fp, &*cp.tokens));
        let Some((hit_src, chosen_pos)) = select_recurrent_snap_hit_with_pooled(
            conv_meta,
            prefix_meta,
            pooled_meta,
            prompt_ids,
            loop_fp,
        ) else {
            return Ok(None);
        };
        // Invalidate any local/pooled snapshot strictly beyond `chosen_pos`, since KV positions
        // `>= chosen_pos` will be overwritten as prefill/decode continues.
        if self
            .conv_snap
            .as_ref()
            .is_some_and(|cs| cs.pos > chosen_pos)
        {
            if let Some(ref mut cs) = self.conv_snap {
                cs.pos = 0;
                cs.tokens.clear();
            }
            self.spec.invalidate_conv_snap();
        }
        if self
            .prefix_snap
            .as_ref()
            .is_some_and(|ps| ps.pos > chosen_pos)
        {
            if let Some(ref mut ps) = self.prefix_snap {
                ps.pos = 0;
                ps.tokens.clear();
            }
        }
        if self
            .pooled_seed_snap
            .as_ref()
            .is_some_and(|cp| cp.pos > chosen_pos)
        {
            self.pooled_seed_snap = None;
        }
        let st = stream.raw();
        let (restored_ple_prev, restored_tokens, restored_passes, restored_fp) = match hit_src {
            SnapHitSource::Conv | SnapHitSource::Prefix => {
                let snap = if hit_src == SnapHitSource::Conv {
                    self.conv_snap.as_ref().unwrap()
                } else {
                    self.prefix_snap.as_ref().unwrap()
                };
                if snap.gdn_ssm_visit_bytes != self.gdn_ssm_visit_bytes {
                    bail!(
                        "cannot restore recurrent snapshot: GDN SSM visit stride mismatch (snap={}, slot={})",
                        snap.gdn_ssm_visit_bytes,
                        self.gdn_ssm_visit_bytes
                    );
                }
                let ssm_copy_bytes = snap.gdn_ssm_total_bytes().min(self.gdn_ssm_total_bytes());
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.gdn_ssm_slab.as_mut_ptr(),
                        snap.gdn_ssm_slab.as_ptr(),
                        ssm_copy_bytes,
                        st,
                    )
                })?;
                for (dst, src) in self.gdn_conv.iter_mut().zip(snap.gdn_conv.iter()) {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            dst.as_mut_ptr(),
                            src.as_ptr(),
                            src.bytes(),
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.ple_conv_hist.as_mut_ptr(),
                        snap.ple_conv_hist.as_ptr(),
                        snap.ple_conv_hist.bytes(),
                        st,
                    )
                })?;
                (
                    snap.ple_prev_tokens,
                    snap.tokens.clone(),
                    snap.passes,
                    snap.loop_fp,
                )
            }
            SnapHitSource::Pooled => {
                let cp = self.pooled_seed_snap.as_ref().unwrap();
                let p = &cp.payload;
                if p.gdn_ssm_visit_bytes != self.gdn_ssm_visit_bytes {
                    bail!(
                        "cannot restore pooled checkpoint: GDN SSM visit stride mismatch (snap={}, slot={})",
                        p.gdn_ssm_visit_bytes,
                        self.gdn_ssm_visit_bytes
                    );
                }
                let ssm_copy_bytes = p.gdn_ssm_total_bytes().min(self.gdn_ssm_total_bytes());
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.gdn_ssm_slab.as_mut_ptr(),
                        p.gdn_ssm_slab.as_ptr(),
                        ssm_copy_bytes,
                        st,
                    )
                })?;
                for (dst, src) in self.gdn_conv.iter_mut().zip(p.gdn_conv.iter()) {
                    check(unsafe {
                        ffi::barbatos_cuda_memcpy_d2d_async(
                            dst.as_mut_ptr(),
                            src.as_ptr(),
                            src.bytes(),
                            st,
                        )
                    })?;
                }
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_d2d_async(
                        self.ple_conv_hist.as_mut_ptr(),
                        p.ple_conv_hist.as_ptr(),
                        p.ple_conv_hist.bytes(),
                        st,
                    )
                })?;
                (
                    cp.ple_prev_tokens,
                    cp.tokens.to_vec(),
                    cp.loop_fp.passes,
                    cp.loop_fp,
                )
            }
        };
        self.pos = chosen_pos;
        self.ple_prev_tokens = restored_ple_prev;
        self.prefix_tokens = restored_tokens;
        self.prefix_passes = restored_passes;
        self.last_loop_fp = restored_fp;
        self.prompt_lookup_index.truncate(chosen_pos);
        match hit_src {
            SnapHitSource::Conv => self.spec.restore_snap(true, chosen_pos, stream)?,
            SnapHitSource::Prefix => self.spec.restore_snap(false, chosen_pos, stream)?,
            SnapHitSource::Pooled => self.spec.reset_and_invalidate(),
        }
        Ok(Some(chosen_pos))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapHitSource {
    Conv,
    Prefix,
    Pooled,
}

/// Pure prefix-snapshot selection helper across `conv_snap`, `prefix_snap`, and `pooled_seed_snap`.
///
/// Picks the strictly longest exact-token match (`prompt_ids.len() > pos`), breaking ties in
/// favor of `Conv > Prefix > Pooled` so local snapshots with warm DFlash2 rings win ties.
fn select_recurrent_snap_hit_with_pooled(
    conv_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prefix_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    pooled_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prompt_ids: &[u32],
    loop_fp: Qwen4LoopFingerprint,
) -> Option<(SnapHitSource, usize)> {
    let matches = |opt: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>| -> usize {
        match opt {
            Some((pos, passes, fp, tokens))
                if pos > 0
                    && passes == loop_fp.passes
                    && fp == loop_fp
                    && prompt_ids.len() > pos
                    && tokens.len() == pos
                    && prompt_ids[..pos] == tokens[..] =>
            {
                pos
            }
            _ => 0,
        }
    };
    let conv_hit = matches(conv_snap);
    let sys_hit = matches(prefix_snap);
    let pooled_hit = matches(pooled_snap);
    let best = conv_hit.max(sys_hit).max(pooled_hit);
    if best == 0 {
        return None;
    }
    if conv_hit == best {
        Some((SnapHitSource::Conv, conv_hit))
    } else if sys_hit == best {
        Some((SnapHitSource::Prefix, sys_hit))
    } else {
        Some((SnapHitSource::Pooled, pooled_hit))
    }
}

/// Pure prefix-snapshot selection helper shared by offline boundary tests (MOD-288).
#[cfg(test)]
fn select_recurrent_snap_hit(
    conv_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prefix_snap: Option<(usize, usize, Qwen4LoopFingerprint, &[u32])>,
    prompt_ids: &[u32],
    loop_fp: Qwen4LoopFingerprint,
) -> Option<(bool, usize)> {
    select_recurrent_snap_hit_with_pooled(conv_snap, prefix_snap, None, prompt_ids, loop_fp)
        .map(|(src, pos)| (src == SnapHitSource::Conv, pos))
}

#[cfg(test)]
mod bm_prefix_snap_tests {
    use super::*;

    fn fp(passes: usize, v4_uid: u64) -> Qwen4LoopFingerprint {
        Qwen4LoopFingerprint {
            loop_start: 0,
            loop_end: 0,
            passes,
            alpha_bits: 0,
            adaptive_blend: false,
            v4_uid,
        }
    }

    #[test]
    fn bm_prefix_snap_requires_strict_prefix_exact_tokens_and_matching_fingerprint() {
        let sys_toks = [10u32, 20, 30, 40];
        let conv_toks = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let fp1 = fp(1, 0);
        let fp_overlay = fp(1, 7);
        let fp_passes2 = fp(2, 0);

        let sys = Some((4, 1, fp1, sys_toks.as_slice()));
        let conv = Some((8, 1, fp1, conv_toks.as_slice()));

        // Warm continuation extending conv_snap chooses conv_snap (pos 8).
        let warm = [10u32, 20, 30, 40, 50, 60, 70, 80, 90];
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &warm, fp1),
            Some((true, 8))
        );

        // Exact equal length (no suffix token to prefill) must NOT match conv_snap; falls back to sys (pos 4).
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &conv_toks, fp1),
            Some((false, 4))
        );
        assert_eq!(select_recurrent_snap_hit(None, sys, &sys_toks, fp1), None);

        // Single-token edit inside system prefix (e.g., memory replacement / one space / delimiter)
        // must force full cold recomputation (None).
        let edited_sys = [10u32, 20, 999, 40, 50, 60, 70, 80, 90];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &edited_sys, fp1), None);
        let edited_delim = [10u32, 20, 30, 41, 50];
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &edited_delim, fp1),
            None
        );

        // Branching after system prefix (e.g., fork / compaction / retry) hits prefix_snap (use_conv=false),
        // signaling caller to invalidate stale conv_snap.
        let branched = [10u32, 20, 30, 40, 99, 100];
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &branched, fp1),
            Some((false, 4))
        );

        // Overlay or loop-pass mismatch cannot spuriously match even with identical tokens.
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &warm, fp_overlay),
            None
        );
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &warm, fp_passes2),
            None
        );
    }

    #[test]
    fn pooled_seed_snap_selection_prefers_longest_and_breaks_ties_to_local_snaps() {
        let sys_toks = [10u32, 20, 30, 40];
        let conv_toks = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let deep_pooled = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let fp1 = fp(1, 0);

        let sys = Some((4, 1, fp1, sys_toks.as_slice()));
        let conv = Some((8, 1, fp1, conv_toks.as_slice()));
        let pooled_4 = Some((4, 1, fp1, sys_toks.as_slice()));
        let pooled_8 = Some((8, 1, fp1, conv_toks.as_slice()));
        let pooled_12 = Some((12, 1, fp1, deep_pooled.as_slice()));

        let prompt = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130];

        // Strictly longer pooled seed wins over local snaps.
        assert_eq!(
            select_recurrent_snap_hit_with_pooled(conv, sys, pooled_12, &prompt, fp1),
            Some((SnapHitSource::Pooled, 12))
        );
        // Equal-length tie prefers local Conv over Pooled.
        assert_eq!(
            select_recurrent_snap_hit_with_pooled(conv, sys, pooled_8, &prompt, fp1),
            Some((SnapHitSource::Conv, 8))
        );
        // Equal-length tie prefers local Prefix over Pooled.
        assert_eq!(
            select_recurrent_snap_hit_with_pooled(None, sys, pooled_4, &prompt, fp1),
            Some((SnapHitSource::Prefix, 4))
        );
        // Pooled-only slot restores cleanly from Pooled.
        assert_eq!(
            select_recurrent_snap_hit_with_pooled(None, None, pooled_12, &prompt, fp1),
            Some((SnapHitSource::Pooled, 12))
        );
    }

    #[test]
    fn bm_prefix_snap_one_space_final_delimiter_evicted_and_cancelled_branch() {
        let sys_toks = [10u32, 20, 30, 40];
        let conv_toks = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let fp1 = fp(1, 0);
        let sys = Some((4, 1, fp1, sys_toks.as_slice()));
        let conv = Some((8, 1, fp1, conv_toks.as_slice()));
        // Change by one space: token 20 -> 21 breaks the prefix at pos 1.
        let one_space = [10u32, 21, 30, 40, 50, 60, 70, 80, 90];
        assert_eq!(select_recurrent_snap_hit(conv, sys, &one_space, fp1), None);
        // Changed final delimiter of the conv snap: conv (8) is invalidated,
        // but the shorter system snap (4) still matches exactly.
        let bad_delim = [10u32, 20, 30, 40, 50, 60, 70, 81, 90];
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &bad_delim, fp1),
            Some((false, 4))
        );
        // Changed final delimiter of the system snap itself -> no hit at all.
        let bad_sys_delim = [10u32, 20, 30, 41, 50, 60, 70, 80, 90];
        assert_eq!(
            select_recurrent_snap_hit(conv, sys, &bad_sys_delim, fp1),
            None
        );
        // Evicted slot: no snaps resident -> cold replay, never a phantom hit.
        let warm = [10u32, 20, 30, 40, 50, 60, 70, 80, 90];
        assert_eq!(select_recurrent_snap_hit(None, None, &warm, fp1), None);
        // Cancelled branch: conv snap under passes=2 must not serve a passes=1 prompt;
        // only the system-prompt snap (pos 4) may be reused.
        let conv_cancelled = Some((8, 2, fp(2, 0), conv_toks.as_slice()));
        assert_eq!(
            select_recurrent_snap_hit(conv_cancelled, sys, &warm, fp1),
            Some((false, 4))
        );
    }
}

#[cfg(test)]
mod gdn_ssm_slab_tests {
    use super::*;

    #[test]
    fn gdn_ssm_slab_stride_alignment_and_total_bytes_fp32_and_scaled_fp16() {
        // Pure CPU layout math for the pooled GDN SSM slab.
        assert_eq!(gdn_ssm_visit_stride(1), 256);
        assert_eq!(gdn_ssm_visit_stride(257), 512);
        assert_eq!(gdn_ssm_visit_stride(256), 256);

        // FP32 state: 32 val heads * 128 * 128 * 4 B = 2 MiB/visit, already 256-byte aligned.
        let fp32_ssm_bytes = 32 * 128 * 128 * 4;
        let fp32_stride = gdn_ssm_visit_stride(fp32_ssm_bytes);
        assert_eq!(fp32_ssm_bytes, 2_097_152);
        assert_eq!(fp32_stride, 2_097_152);
        assert_eq!(fp32_stride % GDN_SSM_VISIT_ALIGN, 0);
        let fp32_total = gdn_ssm_total_slab_bytes(30, fp32_stride);
        assert_eq!(fp32_total, 60 * 1024 * 1024); // 60 MiB for 30 visits

        // Scaled FP16 state: 1 MiB FP16 data + 128 KiB FP32 scales = 1.125 MiB/visit.
        let fp16_ssm_bytes = 32 * 128 * 128 * 2 + 32 * 128 * (128 / 16) * 4;
        let fp16_stride = gdn_ssm_visit_stride(fp16_ssm_bytes);
        assert_eq!(fp16_ssm_bytes, 1_179_648);
        assert_eq!(fp16_stride, 1_179_648);
        assert_eq!(fp16_stride % GDN_SSM_VISIT_ALIGN, 0);
        let fp16_total = gdn_ssm_total_slab_bytes(30, fp16_stride);
        assert_eq!(fp16_total, 35_389_440); // 33.75 MiB for 30 visits

        // Previously each 1.125 MiB visit occupied a rounded 2 MiB cudaMalloc allocation
        // (60 MiB/slot). The slab saves 26.25 MiB/slot = 1,680 MiB across 64 slots.
        let padded_per_slot = 30 * 2_097_152;
        let saving_per_slot = padded_per_slot - fp16_total;
        assert_eq!(saving_per_slot, 27_525_120); // 26.25 MiB
        assert_eq!(saving_per_slot * 64, 1_761_607_680); // 1,680 MiB
    }
}
