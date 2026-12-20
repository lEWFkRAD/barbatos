//! Immutable lock-free-readable global prefix checkpoint pool with zero-copy 2 MiB CUDA VMM CoW sharing.
//!
//! Eliminates busy-slot thundering-herd cold prefills and enables cross-slot `conv_snap` seeding
//! for subagents and parallel conversation branches:
//! - Checkpoints are published at 4-token-aligned msg-0 (`prefix_snap`) and turn-end (`conv_snap`)
//!   boundaries once all GPU D2D copies and VMM page-permission transitions have been synchronized.
//! - Complete 2 MiB VMM physical chunks (`Arc<VmmPhysicalChunk>`) are shared zero-copy with
//!   hardware Copy-on-Write (`PROT_READ`), while partial tails (`< 2 MiB`) and the 16 KiB/visit
//!   indexer raw ring are packed into a single 256-byte-aligned GPU `tail_slab`.
//! - Concurrent incoming requests query `PrefixCheckpointPool::lookup_longest` under a shared
//!   read lock with zero contention against busy/locked generation slots, verifying matches via
//!   exact token-slice equality (100% collision-proof).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, VmmPhysicalChunk};
use parking_lot::RwLock;

use super::slot::{KvQuant, Qwen4LoopFingerprint, Qwen4SlotStateGpu};

/// Default maximum number of immutable checkpoints retained in `PrefixCheckpointPool`.
/// Override with `BARBATOS_QWEN4_PREFIX_POOL_MAX` (`0` disables pooling cleanly).
pub const QWEN4_PREFIX_POOL_MAX_DEFAULT: usize = 32;

/// Minimum free GPU VRAM preserved before allocating a new pooled checkpoint (4 GiB default).
/// Override with `BARBATOS_QWEN4_PREFIX_POOL_MIN_FREE_MIB`.
pub const QWEN4_PREFIX_POOL_MIN_FREE_MIB_DEFAULT: u64 = 4096;

/// Alignment of each sub-slice inside `GpuPrefixPayload::tail_slab`.
const TAIL_SLAB_ALIGN: usize = 256;

#[inline]
fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    n.saturating_add(align - 1) & !(align - 1)
}

/// Parse `BARBATOS_QWEN4_PREFIX_POOL_MAX` (`0` disables pooling; invalid/missing uses default `32`).
pub fn parse_prefix_pool_max(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(QWEN4_PREFIX_POOL_MAX_DEFAULT)
}

/// Configured `PrefixCheckpointPool` capacity from `BARBATOS_QWEN4_PREFIX_POOL_MAX`.
pub fn prefix_pool_max_from_env() -> usize {
    super::runtime_config::prefix_pool_max_env()
}

/// Minimum free GPU VRAM (in bytes) required before allocating a new pooled checkpoint.
#[inline]
pub(crate) fn prefix_pool_min_free_bytes() -> u64 {
    super::runtime_config::global().prefix_pool_min_free_bytes
}

/// Fast deterministic 64-bit hash over `(tokens, loop_fp, kv_quant)` used for duplicate screening.
/// Never trusted alone: all deduplication and lookup hits verify exact token-slice equality.
pub fn prefix_tokens_hash(tokens: &[u32], loop_fp: Qwen4LoopFingerprint, kv_quant: KvQuant) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |acc: &mut u64, v: u64| {
        *acc ^= v;
        *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, tokens.len() as u64);
    mix(&mut h, loop_fp.loop_start as u64);
    mix(&mut h, loop_fp.loop_end as u64);
    mix(&mut h, loop_fp.passes as u64);
    mix(&mut h, loop_fp.alpha_bits as u64);
    mix(&mut h, u64::from(loop_fp.adaptive_blend));
    mix(&mut h, loop_fp.v4_uid);
    mix(
        &mut h,
        match kv_quant {
            KvQuant::Fp8 => 1,
            KvQuant::Nvfp4 => 2,
        },
    );
    for &t in tokens {
        mix(&mut h, t as u64);
    }
    // SplitMix64 avalanche finalizer
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Immutable per-visit QSA KV/scale/indexer backing for a pooled checkpoint:
/// full 2 MiB VMM chunks are held as refcounted read-only `Arc<VmmPhysicalChunk>` handles
/// (zero extra VRAM), and any trailing partial bytes (`< 2 MiB`) live inside `tail_slab`.
pub struct PooledKvSlice {
    pub shared_chunks: Vec<Arc<VmmPhysicalChunk>>,
    pub tail_dst_off: usize,
    pub tail_slab_off: usize,
    pub tail_bytes: usize,
}

/// Immutable GPU payload owned by a `PrefixCheckpoint`.
/// Once published into `PrefixCheckpointPool`, no GPU buffer or VMM chunk inside this payload
/// is ever mutated, so arbitrary concurrent readers may map chunks RO and D2D-copy tails safely.
pub struct GpuPrefixPayload {
    pub gdn_ssm_slab: DeviceBuf,
    pub gdn_ssm_n_lin: usize,
    pub gdn_ssm_visit_bytes: usize,
    pub gdn_conv: Vec<DeviceBuf>,
    pub ple_conv_hist: DeviceBuf,
    pub kv_row_bytes: usize,
    pub scl_row_bytes: usize,
    pub idx_blk_row_bytes: usize,
    pub idx_raw_bytes: usize,
    pub vmm_chunk_bytes: usize,
    pub qsa_k: Vec<PooledKvSlice>,
    pub qsa_v: Vec<PooledKvSlice>,
    pub qsa_k_scl: Vec<PooledKvSlice>,
    pub qsa_v_scl: Vec<PooledKvSlice>,
    pub qsa_idx_k_blk: Vec<PooledKvSlice>,
    pub qsa_idx_k_raw_offsets: Vec<usize>,
    pub tail_slab: Option<DeviceBuf>,
    pub private_vram_bytes: u64,
    pub shared_vmm_chunks_total: usize,
}

impl GpuPrefixPayload {
    #[inline]
    pub fn tail_ptr(&self, offset: usize) -> *const c_void {
        let slab = self
            .tail_slab
            .as_ref()
            .expect("tail_slab must exist when reading non-zero tail slice");
        debug_assert!(offset <= slab.bytes());
        unsafe { (slab.as_ptr() as *const u8).add(offset) as *const c_void }
    }

    #[inline]
    pub fn gdn_ssm_total_bytes(&self) -> usize {
        self.gdn_ssm_slab.bytes()
    }
}

/// Immutable prefix checkpoint stored in `PrefixCheckpointPool`.
pub struct PrefixCheckpoint<P = GpuPrefixPayload> {
    pub hash: u64,
    pub tokens: Arc<[u32]>,
    pub pos: usize,
    pub is_conv: bool,
    pub loop_fp: Qwen4LoopFingerprint,
    pub kv_quant: KvQuant,
    pub ple_prev_tokens: [u32; 2],
    pub eos_token_id: u32,
    pub payload: P,
}

impl<P> PrefixCheckpoint<P> {
    /// Construct a checkpoint with computed token hash (usable with custom test payloads).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: Arc<[u32]>,
        is_conv: bool,
        loop_fp: Qwen4LoopFingerprint,
        kv_quant: KvQuant,
        ple_prev_tokens: [u32; 2],
        eos_token_id: u32,
        payload: P,
    ) -> Self {
        let pos = tokens.len();
        let hash = prefix_tokens_hash(&tokens, loop_fp, kv_quant);
        Self {
            hash,
            tokens,
            pos,
            is_conv,
            loop_fp,
            kv_quant,
            ple_prev_tokens,
            eos_token_id,
            payload,
        }
    }

    /// Returns true iff `prompt_ids` is a strict extension (`prompt_ids.len() > self.pos`)
    /// with byte/token-identical prefix and matching `loop_fp` & `kv_quant`.
    #[inline]
    pub fn matches_strict_prefix(
        &self,
        prompt_ids: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        kv_quant: KvQuant,
    ) -> bool {
        self.pos > 0
            && self.pos < prompt_ids.len()
            && self.tokens.len() == self.pos
            && self.loop_fp == loop_fp
            && self.kv_quant == kv_quant
            && prompt_ids[0] == self.tokens[0]
            && prompt_ids[self.pos - 1] == self.tokens[self.pos - 1]
            && prompt_ids[self.pos / 2] == self.tokens[self.pos / 2]
            && prompt_ids[..self.pos] == *self.tokens
    }
}

impl PrefixCheckpoint<GpuPrefixPayload> {
    /// Capture an immutable GPU checkpoint from `slot` at its current 4-aligned position `slot.pos`.
    ///
    /// Safety invariants:
    /// 1. Enforces `BARBATOS_QWEN4_PREFIX_POOL_MIN_FREE_MIB` (default 4 GiB) free VRAM guard
    ///    BEFORE allocating recurrent or tail buffers.
    /// 2. Synchronizes `stream` BEFORE marking any VMM chunk `PROT_READ` (`export_vmm_chunks_ro`)
    ///    so no in-flight prefill kernel can fault on a permission transition.
    /// 3. Resets `slot.priv_writable_lo/hi = 0` whenever any VMM chunk is exported read-only so
    ///    subsequent writes on `slot` are guaranteed to trigger CoW rather than mutating the pool.
    /// 4. Synchronizes `stream` AFTER all D2D copies complete so the returned `Arc<PrefixCheckpoint>`
    ///    is immediately safe for concurrent reads on any stream.
    pub fn capture_from_slot(
        slot: &mut Qwen4SlotStateGpu,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        is_conv: bool,
        stream: &CudaStream,
    ) -> Result<Option<Arc<Self>>> {
        let pos = tokens.len();
        if pos == 0 || (pos & 3) != 0 || slot.pos != pos || pos > slot.max_ctx {
            return Ok(None);
        }
        let n_full = slot.qsa_k.len();
        if n_full == 0 || slot.qsa_v.len() < n_full || slot.qsa_idx_k_blk.len() < n_full {
            return Ok(None);
        }
        let has_scl = slot.scl_row_bytes > 0 && !slot.qsa_k_scl.is_empty();
        if has_scl && (slot.qsa_k_scl.len() < n_full || slot.qsa_v_scl.len() < n_full) {
            return Ok(None);
        }
        let vmm_chunk_bytes = if slot.vmm_paged {
            slot.qsa_k[0].chunk_bytes()
        } else {
            0
        };
        if slot.vmm_paged && vmm_chunk_bytes == 0 {
            return Ok(None);
        }

        let kv_copy_bytes = pos.saturating_mul(slot.kv_row_bytes);
        let scl_copy_bytes = if has_scl {
            pos.saturating_mul(slot.scl_row_bytes)
        } else {
            0
        };
        let idx_blk_copy_bytes = (pos / 4).saturating_mul(slot.idx_blk_row_bytes);
        let idx_raw_bytes = slot.qsa_idx_k_raw.first().map(|b| b.bytes()).unwrap_or(0);

        let tail_len_for = |total: usize| -> usize {
            if vmm_chunk_bytes > 0 {
                total % vmm_chunk_bytes
            } else {
                total
            }
        };
        let kv_tail_bytes = tail_len_for(kv_copy_bytes);
        let scl_tail_bytes = tail_len_for(scl_copy_bytes);
        let idx_blk_tail_bytes = tail_len_for(idx_blk_copy_bytes);

        let mut tail_slab_bytes = 0usize;
        let mut alloc_slice = |len: usize| -> usize {
            if len == 0 {
                return 0;
            }
            let off = align_up(tail_slab_bytes, TAIL_SLAB_ALIGN);
            tail_slab_bytes = off.saturating_add(len);
            off
        };

        let mut k_tail_offs = Vec::with_capacity(n_full);
        let mut v_tail_offs = Vec::with_capacity(n_full);
        let mut ks_tail_offs = Vec::with_capacity(if has_scl { n_full } else { 0 });
        let mut vs_tail_offs = Vec::with_capacity(if has_scl { n_full } else { 0 });
        let mut ib_tail_offs = Vec::with_capacity(n_full);
        let mut ir_offs = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            k_tail_offs.push(alloc_slice(kv_tail_bytes));
            v_tail_offs.push(alloc_slice(kv_tail_bytes));
            if has_scl {
                ks_tail_offs.push(alloc_slice(scl_tail_bytes));
                vs_tail_offs.push(alloc_slice(scl_tail_bytes));
            }
            ib_tail_offs.push(alloc_slice(idx_blk_tail_bytes));
            ir_offs.push(alloc_slice(idx_raw_bytes));
        }

        let ssm_bytes = slot.gdn_ssm_slab.bytes();
        let conv_bytes: usize = slot.gdn_conv.iter().map(|b| b.bytes()).sum();
        let ple_bytes = slot.ple_conv_hist.bytes();
        let needed_bytes = (ssm_bytes as u64)
            .saturating_add(conv_bytes as u64)
            .saturating_add(ple_bytes as u64)
            .saturating_add(tail_slab_bytes as u64);

        let min_free = prefix_pool_min_free_bytes();
        if !super::graphs::has_free_vram_for_alloc(needed_bytes, min_free) {
            tracing::debug!(
                slot_uid = slot.slot_uid,
                pos,
                is_conv,
                needed_mib = needed_bytes / (1024 * 1024),
                free_mib = super::graphs::cuda_free_vram_bytes().unwrap_or(0) / (1024 * 1024),
                min_free_mib = min_free / (1024 * 1024),
                "skipping PrefixCheckpointPool publish to preserve GPU VRAM reserve"
            );
            return Ok(None);
        }

        // Sync before mutating VMM page access bits (RW -> RO) so no in-flight prefill kernel
        // can still be writing into the full 2 MiB chunks being frozen read-only.
        if slot.vmm_paged {
            stream.sync()?;
        }

        let alloc_res: barbatos_cuda_sys::Result<(
            DeviceBuf,
            Vec<DeviceBuf>,
            DeviceBuf,
            Option<DeviceBuf>,
        )> = (|| {
            let dst_ssm = DeviceBuf::alloc(ssm_bytes)?;
            let mut dst_conv = Vec::with_capacity(slot.gdn_conv.len());
            for b in &slot.gdn_conv {
                dst_conv.push(DeviceBuf::alloc(b.bytes())?);
            }
            let dst_ple = DeviceBuf::alloc(ple_bytes)?;
            let tail_slab = if tail_slab_bytes > 0 {
                Some(DeviceBuf::alloc(tail_slab_bytes)?)
            } else {
                None
            };
            Ok((dst_ssm, dst_conv, dst_ple, tail_slab))
        })();

        let (mut dst_ssm, mut dst_conv, mut dst_ple, mut tail_slab) = match alloc_res {
            Ok(bufs) => bufs,
            Err(e) => {
                tracing::warn!(
                    slot_uid = slot.slot_uid,
                    pos,
                    is_conv,
                    needed_mib = needed_bytes / (1024 * 1024),
                    error = %e,
                    "skipping PrefixCheckpointPool publish after GPU allocation failure"
                );
                return Ok(None);
            }
        };

        let st = stream.raw();
        let copy_tail = |slab: &mut Option<DeviceBuf>,
                         slab_off: usize,
                         src_base: *const c_void,
                         src_off: usize,
                         len: usize|
         -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            let slab_buf = slab
                .as_mut()
                .expect("tail_slab allocated for non-zero tail");
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    (slab_buf.as_mut_ptr() as *mut u8).add(slab_off) as *mut c_void,
                    (src_base as *const u8).add(src_off) as *const c_void,
                    len,
                    st,
                )
            })?;
            Ok(())
        };

        // Invalidate slot's writable watermark before exporting any RO chunks so even an early
        // bail cannot leave a stale writable fast-path over a PROT_READ chunk.
        if slot.vmm_paged {
            slot.priv_writable_lo = 0;
            slot.priv_writable_hi = 0;
        }

        let mut qsa_k = Vec::with_capacity(n_full);
        let mut qsa_v = Vec::with_capacity(n_full);
        let mut qsa_k_scl = Vec::with_capacity(if has_scl { n_full } else { 0 });
        let mut qsa_v_scl = Vec::with_capacity(if has_scl { n_full } else { 0 });
        let mut qsa_idx_k_blk = Vec::with_capacity(n_full);
        let mut shared_vmm_chunks_total = 0usize;

        let capture_layers_res: Result<bool> = (|| {
            for i in 0..n_full {
                let Some((k_chunks, k_shared_bytes)) =
                    slot.qsa_k[i].export_vmm_chunks_ro(kv_copy_bytes)?
                else {
                    return Ok(false);
                };
                let k_tail = kv_copy_bytes.saturating_sub(k_shared_bytes);
                debug_assert_eq!(k_tail, kv_tail_bytes);
                if k_tail > 0 && !slot.qsa_k[i].is_range_mapped(k_shared_bytes, k_tail) {
                    return Ok(false);
                }
                copy_tail(
                    &mut tail_slab,
                    k_tail_offs[i],
                    slot.qsa_k[i].as_ptr(),
                    k_shared_bytes,
                    k_tail,
                )?;
                shared_vmm_chunks_total += k_chunks.len();
                qsa_k.push(PooledKvSlice {
                    shared_chunks: k_chunks,
                    tail_dst_off: k_shared_bytes,
                    tail_slab_off: k_tail_offs[i],
                    tail_bytes: k_tail,
                });

                let Some((v_chunks, v_shared_bytes)) =
                    slot.qsa_v[i].export_vmm_chunks_ro(kv_copy_bytes)?
                else {
                    return Ok(false);
                };
                let v_tail = kv_copy_bytes.saturating_sub(v_shared_bytes);
                debug_assert_eq!(v_tail, kv_tail_bytes);
                if v_tail > 0 && !slot.qsa_v[i].is_range_mapped(v_shared_bytes, v_tail) {
                    return Ok(false);
                }
                copy_tail(
                    &mut tail_slab,
                    v_tail_offs[i],
                    slot.qsa_v[i].as_ptr(),
                    v_shared_bytes,
                    v_tail,
                )?;
                shared_vmm_chunks_total += v_chunks.len();
                qsa_v.push(PooledKvSlice {
                    shared_chunks: v_chunks,
                    tail_dst_off: v_shared_bytes,
                    tail_slab_off: v_tail_offs[i],
                    tail_bytes: v_tail,
                });

                if has_scl {
                    let Some((ks_chunks, ks_shared_bytes)) =
                        slot.qsa_k_scl[i].export_vmm_chunks_ro(scl_copy_bytes)?
                    else {
                        return Ok(false);
                    };
                    let ks_tail = scl_copy_bytes.saturating_sub(ks_shared_bytes);
                    debug_assert_eq!(ks_tail, scl_tail_bytes);
                    if ks_tail > 0 && !slot.qsa_k_scl[i].is_range_mapped(ks_shared_bytes, ks_tail) {
                        return Ok(false);
                    }
                    copy_tail(
                        &mut tail_slab,
                        ks_tail_offs[i],
                        slot.qsa_k_scl[i].as_ptr(),
                        ks_shared_bytes,
                        ks_tail,
                    )?;
                    shared_vmm_chunks_total += ks_chunks.len();
                    qsa_k_scl.push(PooledKvSlice {
                        shared_chunks: ks_chunks,
                        tail_dst_off: ks_shared_bytes,
                        tail_slab_off: ks_tail_offs[i],
                        tail_bytes: ks_tail,
                    });

                    let Some((vs_chunks, vs_shared_bytes)) =
                        slot.qsa_v_scl[i].export_vmm_chunks_ro(scl_copy_bytes)?
                    else {
                        return Ok(false);
                    };
                    let vs_tail = scl_copy_bytes.saturating_sub(vs_shared_bytes);
                    debug_assert_eq!(vs_tail, scl_tail_bytes);
                    if vs_tail > 0 && !slot.qsa_v_scl[i].is_range_mapped(vs_shared_bytes, vs_tail) {
                        return Ok(false);
                    }
                    copy_tail(
                        &mut tail_slab,
                        vs_tail_offs[i],
                        slot.qsa_v_scl[i].as_ptr(),
                        vs_shared_bytes,
                        vs_tail,
                    )?;
                    shared_vmm_chunks_total += vs_chunks.len();
                    qsa_v_scl.push(PooledKvSlice {
                        shared_chunks: vs_chunks,
                        tail_dst_off: vs_shared_bytes,
                        tail_slab_off: vs_tail_offs[i],
                        tail_bytes: vs_tail,
                    });
                }

                let Some((ib_chunks, ib_shared_bytes)) =
                    slot.qsa_idx_k_blk[i].export_vmm_chunks_ro(idx_blk_copy_bytes)?
                else {
                    return Ok(false);
                };
                let ib_tail = idx_blk_copy_bytes.saturating_sub(ib_shared_bytes);
                debug_assert_eq!(ib_tail, idx_blk_tail_bytes);
                if ib_tail > 0 && !slot.qsa_idx_k_blk[i].is_range_mapped(ib_shared_bytes, ib_tail) {
                    return Ok(false);
                }
                copy_tail(
                    &mut tail_slab,
                    ib_tail_offs[i],
                    slot.qsa_idx_k_blk[i].as_ptr(),
                    ib_shared_bytes,
                    ib_tail,
                )?;
                shared_vmm_chunks_total += ib_chunks.len();
                qsa_idx_k_blk.push(PooledKvSlice {
                    shared_chunks: ib_chunks,
                    tail_dst_off: ib_shared_bytes,
                    tail_slab_off: ib_tail_offs[i],
                    tail_bytes: ib_tail,
                });

                if idx_raw_bytes > 0 {
                    copy_tail(
                        &mut tail_slab,
                        ir_offs[i],
                        slot.qsa_idx_k_raw[i].as_ptr(),
                        0,
                        idx_raw_bytes,
                    )?;
                }
            }
            Ok(true)
        })();
        match capture_layers_res {
            Ok(true) => {}
            Ok(false) => {
                // Drain any async D2D tail copies before dropping `tail_slab`.
                let _ = stream.sync();
                return Ok(None);
            }
            Err(e) => {
                let _ = stream.sync();
                return Err(e);
            }
        }

        // Copy recurrent state (GDN SSM slab + GDN conv + PLE conv history).
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                dst_ssm.as_mut_ptr(),
                slot.gdn_ssm_slab.as_ptr(),
                ssm_bytes,
                st,
            )
        })?;
        for (dst, src) in dst_conv.iter_mut().zip(slot.gdn_conv.iter()) {
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), src.bytes(), st)
            })?;
        }
        check(unsafe {
            ffi::barbatos_cuda_memcpy_d2d_async(
                dst_ple.as_mut_ptr(),
                slot.ple_conv_hist.as_ptr(),
                ple_bytes,
                st,
            )
        })?;

        // CRITICAL: synchronize stream BEFORE returning the immutable checkpoint for publication
        // so every D2D copy is visible in GPU memory to concurrent reader streams.
        stream.sync()?;

        let payload = GpuPrefixPayload {
            gdn_ssm_slab: dst_ssm,
            gdn_ssm_n_lin: slot.gdn_ssm_n_lin,
            gdn_ssm_visit_bytes: slot.gdn_ssm_visit_bytes,
            gdn_conv: dst_conv,
            ple_conv_hist: dst_ple,
            kv_row_bytes: slot.kv_row_bytes,
            scl_row_bytes: slot.scl_row_bytes,
            idx_blk_row_bytes: slot.idx_blk_row_bytes,
            idx_raw_bytes,
            vmm_chunk_bytes,
            qsa_k,
            qsa_v,
            qsa_k_scl,
            qsa_v_scl,
            qsa_idx_k_blk,
            qsa_idx_k_raw_offsets: ir_offs,
            tail_slab,
            private_vram_bytes: needed_bytes,
            shared_vmm_chunks_total,
        };

        Ok(Some(Arc::new(PrefixCheckpoint::new(
            Arc::from(tokens),
            is_conv,
            loop_fp,
            slot.kv_quant,
            slot.ple_prev_tokens,
            slot.eos_token_id,
            payload,
        ))))
    }
}

struct PoolEntry<P> {
    checkpoint: Arc<PrefixCheckpoint<P>>,
    last_used: AtomicU64,
}

/// Lock-safe global registry of immutable `Arc<PrefixCheckpoint<P>>` snapshots with LRU eviction
/// and lock-free atomic telemetry for `/v1/status`.
pub struct PrefixCheckpointPool<P = GpuPrefixPayload> {
    max_entries: usize,
    entries: RwLock<Vec<PoolEntry<P>>>,
    clock: AtomicU64,
    entries_count: AtomicUsize,
    hits: AtomicU64,
    saved_tokens: AtomicU64,
    publishes: AtomicU64,
    evictions: AtomicU64,
}

impl<P> PrefixCheckpointPool<P> {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: RwLock::new(Vec::with_capacity(max_entries.min(64))),
            clock: AtomicU64::new(1),
            entries_count: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            saved_tokens: AtomicU64::new(0),
            publishes: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn from_env() -> Self {
        Self::with_capacity(prefix_pool_max_from_env())
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_entries > 0
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns true if an exact-token checkpoint for `(tokens, loop_fp, kv_quant)` is already
    /// pooled, refreshing its LRU timestamp without acquiring a write lock.
    pub fn contains_exact_and_touch(
        &self,
        tokens: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        kv_quant: KvQuant,
    ) -> bool {
        if !self.is_enabled() || tokens.is_empty() {
            return false;
        }
        let hash = prefix_tokens_hash(tokens, loop_fp, kv_quant);
        let guard = self.entries.read();
        for entry in guard.iter() {
            let cp = &entry.checkpoint;
            if cp.hash == hash
                && cp.pos == tokens.len()
                && cp.loop_fp == loop_fp
                && cp.kv_quant == kv_quant
                && *cp.tokens == *tokens
            {
                entry.last_used.store(self.tick(), Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Find the **longest exact-token matching checkpoint** (`cp.pos < prompt_ids.len()`) across
    /// both msg-0 `prefix_snap` and multi-turn `conv_snap` entries.
    ///
    /// Runs under a shared read lock (zero contention with busy/locked GPU slots and zero
    /// contention among concurrent readers), updating LRU timestamp atomically on hit.
    pub fn lookup_longest(
        &self,
        prompt_ids: &[u32],
        loop_fp: Qwen4LoopFingerprint,
        kv_quant: KvQuant,
    ) -> Option<Arc<PrefixCheckpoint<P>>> {
        if !self.is_enabled() || prompt_ids.len() < 5 {
            return None;
        }
        let guard = self.entries.read();
        let mut best_idx: Option<usize> = None;
        let mut best_pos: usize = 0;
        for (i, entry) in guard.iter().enumerate() {
            let cp = &entry.checkpoint;
            if cp.pos <= best_pos {
                continue;
            }
            if cp.matches_strict_prefix(prompt_ids, loop_fp, kv_quant) {
                best_pos = cp.pos;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            let entry = &guard[i];
            entry.last_used.store(self.tick(), Ordering::Relaxed);
            return Some(Arc::clone(&entry.checkpoint));
        }
        None
    }

    /// Insert an immutable checkpoint into the pool, evicting the LRU entry when at capacity.
    ///
    /// Deduplicates by exact `(tokens, loop_fp, kv_quant)` (collision-proof even if hashes match).
    /// When a `conv_snap` insertion triggers eviction and `conv_snap` entries already occupy more
    /// than 75% of the pool, evicts the LRU `conv_snap` entry so rapid multi-turn chatter cannot
    /// flush shared msg-0 system prompts out of the pool.
    ///
    /// Evicted `Arc<PrefixCheckpoint<P>>` values are dropped strictly OUTSIDE the pool lock so
    /// CUDA deallocations (`cudaFree` / `cuMemRelease`) never stall concurrent lookups.
    pub fn insert(&self, cp: Arc<PrefixCheckpoint<P>>) -> bool {
        if !self.is_enabled() || cp.pos == 0 || cp.tokens.len() != cp.pos {
            return false;
        }
        let mut dropped: Vec<Arc<PrefixCheckpoint<P>>> = Vec::new();
        let inserted = {
            let mut guard = self.entries.write();
            for entry in guard.iter() {
                let existing = &entry.checkpoint;
                if existing.pos == cp.pos
                    && existing.loop_fp == cp.loop_fp
                    && existing.kv_quant == cp.kv_quant
                    && *existing.tokens == *cp.tokens
                {
                    entry.last_used.store(self.tick(), Ordering::Relaxed);
                    return false;
                }
            }
            let seq = self.tick();
            guard.push(PoolEntry {
                checkpoint: Arc::clone(&cp),
                last_used: AtomicU64::new(seq),
            });
            while guard.len() > self.max_entries {
                let evict_idx = pick_lru_eviction_idx(&guard, cp.is_conv, self.max_entries);
                let removed = guard.swap_remove(evict_idx);
                dropped.push(removed.checkpoint);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
            self.entries_count.store(guard.len(), Ordering::Relaxed);
            self.publishes.fetch_add(1, Ordering::Relaxed);
            true
        };
        drop(dropped);
        inserted
    }

    /// Evict the single least-recently-used entry (for low-VRAM pressure reclamation).
    /// Returns the evicted `Arc` so it drops strictly outside the pool lock.
    pub fn evict_lru(&self) -> Option<Arc<PrefixCheckpoint<P>>> {
        if !self.is_enabled() {
            return None;
        }
        let removed = {
            let mut guard = self.entries.write();
            if guard.is_empty() {
                return None;
            }
            let evict_idx = guard
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let entry = guard.swap_remove(evict_idx);
            self.entries_count.store(guard.len(), Ordering::Relaxed);
            self.evictions.fetch_add(1, Ordering::Relaxed);
            entry.checkpoint
        };
        Some(removed)
    }

    /// Record a successful slot seed from `PrefixCheckpointPool`.
    #[inline]
    pub fn record_hit(&self, saved_tokens: usize) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.saved_tokens
            .fetch_add(saved_tokens as u64, Ordering::Relaxed);
    }

    /// Lock-free telemetry snapshot `(entries, hits, saved_tokens)` for `/v1/status`.
    #[inline]
    pub fn stats_snapshot(&self) -> (usize, u64, u64) {
        (
            self.entries_count.load(Ordering::Relaxed),
            self.hits.load(Ordering::Relaxed),
            self.saved_tokens.load(Ordering::Relaxed),
        )
    }

    #[inline]
    pub fn publishes_count(&self) -> u64 {
        self.publishes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn evictions_count(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }
}

fn pick_lru_eviction_idx<P>(
    entries: &[PoolEntry<P>],
    inserting_conv: bool,
    max_entries: usize,
) -> usize {
    // When inserting a rolling `conv_snap` into a pool where `conv_snap`s already exceed 75%
    // of capacity, evict the oldest `conv_snap` so at least 25% of slots remain protected for
    // shared msg-0 system prompts.
    if inserting_conv && max_entries >= 4 {
        let conv_count = entries.iter().filter(|e| e.checkpoint.is_conv).count();
        let sys_count = entries.len().saturating_sub(conv_count);
        if sys_count > 0 && conv_count > (max_entries * 3) / 4 {
            if let Some((i, _)) = entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.checkpoint.is_conv)
                .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
            {
                return i;
            }
        }
    }
    entries
        .iter()
        .enumerate()
        .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn test_fp(passes: usize, v4_uid: u64) -> Qwen4LoopFingerprint {
        Qwen4LoopFingerprint {
            loop_start: 16,
            loop_end: 24,
            passes,
            alpha_bits: 0.35f32.to_bits(),
            adaptive_blend: true,
            v4_uid,
        }
    }

    /// Mock CoW physical chunk that tracks live drop counts for refcount lifetime tests.
    struct MockCowChunk {
        live_counter: Arc<AtomicUsize>,
    }

    impl MockCowChunk {
        fn new(live_counter: Arc<AtomicUsize>) -> Arc<Self> {
            live_counter.fetch_add(1, Ordering::SeqCst);
            Arc::new(Self { live_counter })
        }
    }

    impl Drop for MockCowChunk {
        fn drop(&mut self) {
            self.live_counter.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct MockPayload {
        label: &'static str,
        chunks: Vec<Arc<MockCowChunk>>,
    }

    fn mk_cp(
        tokens: &[u32],
        is_conv: bool,
        fp: Qwen4LoopFingerprint,
        kv_quant: KvQuant,
        label: &'static str,
    ) -> Arc<PrefixCheckpoint<MockPayload>> {
        Arc::new(PrefixCheckpoint::new(
            Arc::from(tokens),
            is_conv,
            fp,
            kv_quant,
            [1, 2],
            0,
            MockPayload {
                label,
                chunks: Vec::new(),
            },
        ))
    }

    #[test]
    fn longest_prefix_matching_across_sys_and_conv_and_hash_collision_resistance() {
        let pool: PrefixCheckpointPool<MockPayload> = PrefixCheckpointPool::with_capacity(8);
        let fp = test_fp(1, 0);
        let fp2 = test_fp(2, 0);

        let sys_toks: Vec<u32> = (100..112).collect(); // 12 tokens
        let mut conv_40k_sim: Vec<u32> = sys_toks.clone();
        conv_40k_sim.extend(1000..1040); // 52 tokens total (4-aligned)

        assert!(pool.insert(mk_cp(&sys_toks, false, fp, KvQuant::Nvfp4, "sys_12")));
        assert!(pool.insert(mk_cp(&conv_40k_sim, true, fp, KvQuant::Nvfp4, "conv_52")));
        // Duplicate insert must be ignored (no double-count).
        assert!(!pool.insert(mk_cp(&sys_toks, false, fp, KvQuant::Nvfp4, "sys_12_dup")));
        assert_eq!(pool.len(), 2);

        // Prompt extending parent conversation hits conv_52 (longest exact match).
        let mut child_prompt = conv_40k_sim.clone();
        child_prompt.extend([9001, 9002, 9003, 9004]);
        let hit = pool
            .lookup_longest(&child_prompt, fp, KvQuant::Nvfp4)
            .expect("must hit conv_52");
        assert_eq!(hit.pos, 52);
        assert_eq!(hit.payload.label, "conv_52");
        assert!(hit.is_conv);

        // Exact equal-length prompt cannot match conv_52 (must be strict prefix); falls back to sys_12!
        let exact_hit = pool
            .lookup_longest(&conv_40k_sim, fp, KvQuant::Nvfp4)
            .expect("must fall back to sys_12");
        assert_eq!(exact_hit.pos, 12);
        assert_eq!(exact_hit.payload.label, "sys_12");
        assert!(!exact_hit.is_conv);

        // Prompt branching right after msg-0 hits sys_12.
        let mut new_chat = sys_toks.clone();
        new_chat.extend([5555, 6666, 7777, 8888]);
        let hit_sys = pool
            .lookup_longest(&new_chat, fp, KvQuant::Nvfp4)
            .expect("must hit sys_12");
        assert_eq!(hit_sys.pos, 12);
        assert_eq!(hit_sys.payload.label, "sys_12");

        // Mismatched loop_fp or kv_quant never matches.
        assert!(pool
            .lookup_longest(&child_prompt, fp2, KvQuant::Nvfp4)
            .is_none());
        assert!(pool
            .lookup_longest(&child_prompt, fp, KvQuant::Fp8)
            .is_none());

        // Forced hash collision test: two distinct 16-token prefixes assigned the EXACT SAME hash.
        let collided_a: Vec<u32> = (200..216).collect();
        let mut collided_b = collided_a.clone();
        collided_b[7] = 999_999; // interior token difference
        let forced_hash = 0xdead_beef_cafe_babe_u64;
        let cp_a = Arc::new(PrefixCheckpoint {
            hash: forced_hash,
            tokens: Arc::from(collided_a.as_slice()),
            pos: collided_a.len(),
            is_conv: false,
            loop_fp: fp,
            kv_quant: KvQuant::Nvfp4,
            ple_prev_tokens: [1, 2],
            eos_token_id: 0,
            payload: MockPayload {
                label: "collided_a",
                chunks: Vec::new(),
            },
        });
        let cp_b = Arc::new(PrefixCheckpoint {
            hash: forced_hash,
            tokens: Arc::from(collided_b.as_slice()),
            pos: collided_b.len(),
            is_conv: false,
            loop_fp: fp,
            kv_quant: KvQuant::Nvfp4,
            ple_prev_tokens: [1, 2],
            eos_token_id: 0,
            payload: MockPayload {
                label: "collided_b",
                chunks: Vec::new(),
            },
        });
        assert!(pool.insert(cp_a));
        assert!(pool.insert(cp_b));

        let mut query_a = collided_a.clone();
        query_a.push(42);
        let mut query_b = collided_b.clone();
        query_b.push(42);
        let mut query_miss = collided_a.clone();
        query_miss[5] = 777_777;
        query_miss.push(42);

        assert_eq!(
            pool.lookup_longest(&query_a, fp, KvQuant::Nvfp4)
                .unwrap()
                .payload
                .label,
            "collided_a"
        );
        assert_eq!(
            pool.lookup_longest(&query_b, fp, KvQuant::Nvfp4)
                .unwrap()
                .payload
                .label,
            "collided_b"
        );
        assert!(pool
            .lookup_longest(&query_miss, fp, KvQuant::Nvfp4)
            .is_none());
    }

    #[test]
    fn busy_slot_concurrency_seeds_all_parallel_waiters_without_slot0_mutex() {
        // Simulate Slot 0 locked/actively generating while Slots 1..4 arrive concurrently with
        // either the shared system prompt or a forked 40K parent conversation prefix!
        let pool: Arc<PrefixCheckpointPool<MockPayload>> =
            Arc::new(PrefixCheckpointPool::with_capacity(32));
        let fp = test_fp(1, 0);

        let sys_toks: Vec<u32> = (1..=1024).collect();
        let mut parent_conv: Vec<u32> = sys_toks.clone();
        parent_conv.extend(10_000..50_000); // 41,024 tokens (4-aligned)

        assert!(pool.insert(mk_cp(&sys_toks, false, fp, KvQuant::Nvfp4, "sys_1k")));
        assert!(pool.insert(mk_cp(&parent_conv, true, fp, KvQuant::Nvfp4, "conv_41k")));

        // Hold Slot 0's mutex exclusively for the entire duration of the parallel arrival wave.
        let slot0_mutex = Arc::new(parking_lot::Mutex::new("slot0_generating"));
        let _slot0_busy_guard = slot0_mutex.lock();
        let slot0_never_unlocked = Arc::new(AtomicBool::new(true));

        let mut handles = Vec::new();
        for worker_id in 1..=4usize {
            let pool_c = Arc::clone(&pool);
            let slot0_c = Arc::clone(&slot0_mutex);
            let flag_c = Arc::clone(&slot0_never_unlocked);
            let prompt = if worker_id <= 2 {
                // Workers 1..2: new chats sharing the system prompt
                let mut p = sys_toks.clone();
                p.extend([80_000 + worker_id as u32, 80_010, 80_020, 80_030]);
                p
            } else {
                // Workers 3..4: subagents forking the 41K parent conversation
                let mut p = parent_conv.clone();
                p.extend([90_000 + worker_id as u32, 90_010, 90_020, 90_030]);
                p
            };
            handles.push(thread::spawn(move || {
                // Confirm Slot 0 is indeed locked/busy!
                assert!(slot0_c.try_lock().is_none(), "slot 0 must be busy");
                assert!(flag_c.load(Ordering::Acquire));
                let hit = pool_c.lookup_longest(&prompt, fp, KvQuant::Nvfp4).expect(
                    "parallel worker must seed from PrefixCheckpointPool while slot 0 is busy",
                );
                pool_c.record_hit(hit.pos);
                (worker_id, hit.pos, hit.payload.label)
            }));
        }

        let mut results: Vec<(usize, usize, &'static str)> = handles
            .into_iter()
            .map(|h| h.join().expect("worker joined"))
            .collect();
        results.sort_by_key(|r| r.0);

        assert_eq!(results[0], (1, 1024, "sys_1k"));
        assert_eq!(results[1], (2, 1024, "sys_1k"));
        assert_eq!(results[2], (3, 41_024, "conv_41k"));
        assert_eq!(results[3], (4, 41_024, "conv_41k"));

        let (entries, hits, saved_tokens) = pool.stats_snapshot();
        assert_eq!(entries, 2);
        assert_eq!(hits, 4);
        assert_eq!(saved_tokens, 2 * 1024 + 2 * 41_024);
    }

    #[test]
    fn lru_eviction_opt_out_and_sys_prompt_protection() {
        // 1) Opt-out with capacity=0 (`BARBATOS_QWEN4_PREFIX_POOL_MAX=0`)
        assert_eq!(parse_prefix_pool_max(Some("0")), 0);
        assert_eq!(parse_prefix_pool_max(Some("64")), 64);
        assert_eq!(parse_prefix_pool_max(None), QWEN4_PREFIX_POOL_MAX_DEFAULT);
        assert_eq!(
            parse_prefix_pool_max(Some("invalid")),
            QWEN4_PREFIX_POOL_MAX_DEFAULT
        );

        let disabled: PrefixCheckpointPool<MockPayload> = PrefixCheckpointPool::with_capacity(0);
        let fp = test_fp(1, 0);
        assert!(!disabled.is_enabled());
        assert!(!disabled.insert(mk_cp(&[1, 2, 3, 4], false, fp, KvQuant::Nvfp4, "a")));
        assert!(disabled
            .lookup_longest(&[1, 2, 3, 4, 5], fp, KvQuant::Nvfp4)
            .is_none());
        assert_eq!(disabled.stats_snapshot(), (0, 0, 0));

        // 2) Pure LRU eviction across 3 system prompts in a cap=2 pool
        let lru_pool: PrefixCheckpointPool<MockPayload> = PrefixCheckpointPool::with_capacity(2);
        let a = [10u32, 11, 12, 13];
        let b = [20u32, 21, 22, 23];
        let c = [30u32, 31, 32, 33];
        assert!(lru_pool.insert(mk_cp(&a, false, fp, KvQuant::Nvfp4, "a")));
        assert!(lru_pool.insert(mk_cp(&b, false, fp, KvQuant::Nvfp4, "b")));
        // Touch `a` so `b` becomes LRU
        assert!(lru_pool
            .lookup_longest(&[10, 11, 12, 13, 99], fp, KvQuant::Nvfp4)
            .is_some());
        // Inserting `c` must evict `b`, keeping `a` and `c`
        assert!(lru_pool.insert(mk_cp(&c, false, fp, KvQuant::Nvfp4, "c")));
        assert_eq!(lru_pool.len(), 2);
        assert_eq!(lru_pool.evictions_count(), 1);
        assert!(lru_pool
            .lookup_longest(&[10, 11, 12, 13, 99], fp, KvQuant::Nvfp4)
            .is_some());
        assert!(lru_pool
            .lookup_longest(&[20, 21, 22, 23, 99], fp, KvQuant::Nvfp4)
            .is_none());
        assert!(lru_pool
            .lookup_longest(&[30, 31, 32, 33, 99], fp, KvQuant::Nvfp4)
            .is_some());

        // 3) Conv-snap churn cannot flush protected msg-0 system prompt (25% floor at max>=4)
        let cap4: PrefixCheckpointPool<MockPayload> = PrefixCheckpointPool::with_capacity(4);
        let sys = [1u32, 2, 3, 4];
        assert!(cap4.insert(mk_cp(&sys, false, fp, KvQuant::Nvfp4, "sys")));
        for turn in 1..=8u32 {
            let conv = [1u32, 2, 3, 4, 100 + turn, 200, 300, 400];
            assert!(cap4.insert(mk_cp(&conv, true, fp, KvQuant::Nvfp4, "conv")));
        }
        assert_eq!(cap4.len(), 4);
        assert!(
            cap4.lookup_longest(&[1, 2, 3, 4, 999], fp, KvQuant::Nvfp4)
                .is_some(),
            "msg-0 system prompt must survive conv_snap churn"
        );
    }

    #[test]
    fn cow_chunk_refcount_lifetime_survives_source_drop_and_pool_drop() {
        let live_chunks = Arc::new(AtomicUsize::new(0));
        let fp = test_fp(1, 0);
        let toks = [7u32, 8, 9, 10];

        // Source slot creates 2 physical chunks and exports them read-only to the pool.
        let mut src_slot_chunks = vec![
            MockCowChunk::new(Arc::clone(&live_chunks)),
            MockCowChunk::new(Arc::clone(&live_chunks)),
        ];
        assert_eq!(live_chunks.load(Ordering::SeqCst), 2);
        assert_eq!(Arc::strong_count(&src_slot_chunks[0]), 1);

        let pool: PrefixCheckpointPool<MockPayload> = PrefixCheckpointPool::with_capacity(4);
        let cp = Arc::new(PrefixCheckpoint::new(
            Arc::from(toks.as_slice()),
            false,
            fp,
            KvQuant::Nvfp4,
            [1, 2],
            0,
            MockPayload {
                label: "cow_test",
                chunks: src_slot_chunks.clone(),
            },
        ));
        assert!(pool.insert(cp));
        assert_eq!(Arc::strong_count(&src_slot_chunks[0]), 2);

        // Drop source slot completely: pooled checkpoint MUST keep both physical chunks alive!
        src_slot_chunks.clear();
        drop(src_slot_chunks);
        assert_eq!(live_chunks.load(Ordering::SeqCst), 2);

        // Seed a new destination slot from the pool while source slot is gone.
        let hit = pool
            .lookup_longest(&[7, 8, 9, 10, 11], fp, KvQuant::Nvfp4)
            .expect("pooled checkpoint must survive source slot drop");
        let seeded_slot_chunks = hit.payload.chunks.clone();
        drop(hit);
        assert_eq!(Arc::strong_count(&seeded_slot_chunks[0]), 2);
        assert_eq!(live_chunks.load(Ordering::SeqCst), 2);

        // Evict / drop the entire pool: seeded slot MUST keep both physical chunks alive!
        drop(pool);
        assert_eq!(Arc::strong_count(&seeded_slot_chunks[0]), 1);
        assert_eq!(live_chunks.load(Ordering::SeqCst), 2);

        // Dropping the seeded slot releases the last ref -> 0 live physical chunks!
        drop(seeded_slot_chunks);
        assert_eq!(live_chunks.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn real_cuda_vmm_cow_export_map_and_lifetime_parity() {
        // Lightweight (<12 MiB VRAM) standalone hardware VMM test verifying export_chunk_ro,
        // map_shared_chunk_ro, CoW split isolation, source-drop survival, and pool-drop survival.
        let dev = barbatos_cuda_sys::active_device_id();
        let Ok(gran) = barbatos_cuda_sys::VmmBuf::granularity(dev) else {
            return;
        };
        if !crate::qwen4::graphs::has_free_vram_for_alloc((gran * 4) as u64, 4096u64 * 1024 * 1024)
        {
            return;
        }
        let stream = CudaStream::new().expect("cuda stream");
        let mut src = barbatos_cuda_sys::VmmBuf::reserve(gran * 2).expect("reserve src");
        src.ensure_writable_range(0, gran * 2, false, &stream)
            .expect("map src");

        // Write distinct sentinel patterns to chunk 0 and chunk 1.
        let pat0 = vec![0x5Au8; 4096];
        let pat1 = vec![0xA5u8; 4096];
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                src.as_mut_ptr(),
                pat0.as_ptr() as *const c_void,
                pat0.len(),
                stream.raw(),
            )
        })
        .unwrap();
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                (src.as_mut_ptr() as *mut u8).add(gran) as *mut c_void,
                pat1.as_ptr() as *const c_void,
                pat1.len(),
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        // Export chunk 0 RO into an immutable Arc handle (as PrefixCheckpointPool does).
        let pooled_c0 = src
            .export_chunk_ro(0)
            .expect("export_chunk_ro")
            .expect("chunk 0 mapped");
        assert_eq!(Arc::strong_count(&pooled_c0), 2);

        // Mutating chunk 0 on `src` MUST trigger hardware CoW split and leave `pooled_c0` intact!
        let splits_before = src.cow_splits();
        src.ensure_writable_range(0, 4096, false, &stream)
            .expect("CoW split on src");
        assert_eq!(src.cow_splits(), splits_before + 1);
        assert_eq!(Arc::strong_count(&pooled_c0), 1);

        let overwrite = vec![0xFFu8; 4096];
        check(unsafe {
            ffi::barbatos_cuda_memcpy_h2d_async(
                src.as_mut_ptr(),
                overwrite.as_ptr() as *const c_void,
                overwrite.len(),
                stream.raw(),
            )
        })
        .unwrap();
        stream.sync().unwrap();

        // Drop `src` completely before mapping `pooled_c0` into `dst`.
        drop(src);

        let mut dst = barbatos_cuda_sys::VmmBuf::reserve(gran * 2).expect("reserve dst");
        assert!(dst
            .map_shared_chunk_ro(0, Arc::clone(&pooled_c0))
            .expect("map_shared_chunk_ro"));
        assert_eq!(Arc::strong_count(&pooled_c0), 2);
        // Re-mapping the exact same chunk must be a fast idempotent no-op.
        assert!(dst
            .map_shared_chunk_ro(0, Arc::clone(&pooled_c0))
            .expect("idempotent remap"));
        assert_eq!(Arc::strong_count(&pooled_c0), 2);

        // Drop the pool's handle; `dst` must still read original 0x5A bytes cleanly!
        drop(pooled_c0);
        let mut readback = vec![0u8; 4096];
        dst.copy_range_to_host_async(0, &mut readback, &stream)
            .unwrap();
        stream.sync().unwrap();
        assert_eq!(
            readback, pat0,
            "pooled VMM chunk must remain untouched after source CoW & drop"
        );
    }
}
