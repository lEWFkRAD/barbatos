//! GPU + pinned-RAM + NVMe weight and multi-session KV cache loader for
//! DeepSeek-V4.1-Flash-1214 on Barbatos.
//!
//! This module is the bridge between a `.basalt` DeepSeek-V4.1 pack and the
//! runtime kernel ABI in `crates/barbatos-cuda-sys/src/ffi/dsv41.rs` and
//! `src/cuda/include/barbatos_dsv41_{moe,ops}.h`:
//!
//! 1. [`Dsv41LayerWeights`] holds every dense tensor for one of the 40 layers
//!    (mHC, attention, optional compressor / indexer / Engram, shared expert,
//!    router) plus the routed-expert placement: a hot VRAM slab, an optional
//!    cold pinned-RAM slab, the host + device [`ffi::Dsv41ExpertDesc`] table,
//!    and a per-layer [`Dsv41StagingRing`].
//! 2. [`Dsv41KvPoolGpu`] allocates the multi-session FP8 KV pool: 40 SWA-128
//!    rings per slot, the four compressed KV caches owned by layers
//!    `[2, 8, 14, 20]`, index-key caches for the eight indexer passes, the
//!    compressor partial-group state, the decode indexer workspace, and the
//!    device `uint64` pointer tables the kernels consume.
//! 3. [`Dsv41Weights::load`] orchestrates dense upload, [`TierManager`]
//!    hot/cold placement (uniform IQ1_M / IQ2_XXS packs and v8 hybrid packs),
//!    per-layer staging-ring creation, the KV pool, and opening the
//!    [`EngramPrefetcher`] on the pack's `O_DIRECT` Engram section.
//! 4. Pure-Rust layout / descriptor / pointer-table builders with CPU-only unit
//!    tests (no CUDA calls are made by the tests).
//!
//! Tensor names match MIT Basalt 0.6 `src/models/deepseek41/{model,pack,session,
//! ops_kernels,attn_batch}.cpp` and `tools/pack_deepseek41_basalt.py` 1:1.

#![allow(dead_code)]

use std::mem::size_of;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, PinnedBuf};
use barbatos_loader::{
    BasaltContainer, DeepSeek41ModelGeometry, EngramTableSpec, ExpertBlobDesc, IndexMode, ModelPack,
};
use serde_json::Value;

use super::dspark::{dspark_env_path, Dsv41DsparkGpu, DSPARK_RESERVE_BYTES};
use super::engram::{fp16_to_f32, EngramPrefetcher, EngramPrefetcherConfig};
use super::slots::{default_max_slots_for_context, MAX_SLOTS_LIMIT};
use super::tier_manager::{
    expected_hit_rate, ExpertPlacementPlan, ExpertProfile, ExpertQuant, TierBudget, TierManager,
    ZipfParams, HIDDEN, INTERMEDIATE, N_EXPERTS, N_LAYERS,
};

// ---------------------------------------------------------------------------
// Model / KV constants (mirror barbatos_dsv41_ops.h and slots.rs)
// ---------------------------------------------------------------------------

pub const DSV41_LATENT: usize = 512;
pub const DSV41_WINDOW_SLOTS: usize = 136;
pub const DSV41_MAX_DECODE_ROWS: usize = 8;
pub const DSV41_KV_LAYERS: usize = 40;

pub const WIN_ROW_BYTES_FP8: usize = 528;
pub const WIN_ROW_BYTES_FP16: usize = 1024;
pub const COMP_ROW_BYTES_FP8: usize = 288;
pub const COMP_ROW_BYTES_FP16: usize = 1024;
pub const IDX_ROW_BYTES_FP8: usize = 80;
pub const IDX_ROW_BYTES_FP16: usize = 256;

pub const DEFAULT_RING_BYTES: u64 = ffi::BARBATOS_DSV41_DEFAULT_RING_BYTES;
/// Auto context length when the config leaves `context_len = 0`: the default
/// multi-session configuration of the RTX PRO 6000 box (16 slots @ 128K default;
/// up to 64 slots at 64K or 32 slots at 128K within ~4 GiB compressed FP8 KV).
pub const DEFAULT_AUTO_CONTEXT_LEN: usize = 131_072;

pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB_BYTES: u64 = 1024 * 1024;
/// Conservative scratch budget for the executor's preallocated device buffers
/// (<=64-row flat batch, indexer workspace, Engram staging, sampling params).
pub const DSV41_SCRATCH_RESERVE_BYTES: u64 = 1536 * MIB_BYTES;
/// Default VRAM headroom kept free beyond the model's own allocations.
pub const DSV41_DEFAULT_VRAM_RESERVE_BYTES: u64 = 4 * 1024 * MIB_BYTES;

// ---------------------------------------------------------------------------
// KV pool layout (pure, CPU-testable)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dsv41KvFormat {
    /// Production packed rows: SWA 528 B, compressed 288 B, index key 80 B.
    Fp8,
    /// Parity / debug rows: SWA 1024 B, compressed 1024 B, index key 256 B.
    Fp16,
}

impl Default for Dsv41KvFormat {
    fn default() -> Self {
        Self::Fp8
    }
}

impl Dsv41KvFormat {
    #[inline]
    pub fn win_row_bytes(self) -> usize {
        match self {
            Self::Fp8 => WIN_ROW_BYTES_FP8,
            Self::Fp16 => WIN_ROW_BYTES_FP16,
        }
    }

    #[inline]
    pub fn comp_row_bytes(self) -> usize {
        match self {
            Self::Fp8 => COMP_ROW_BYTES_FP8,
            Self::Fp16 => COMP_ROW_BYTES_FP16,
        }
    }

    #[inline]
    pub fn idx_row_bytes(self) -> usize {
        match self {
            Self::Fp8 => IDX_ROW_BYTES_FP8,
            Self::Fp16 => IDX_ROW_BYTES_FP16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41KvPoolConfig {
    pub max_slots: usize,
    pub context_len: usize,
    pub format: Dsv41KvFormat,
}

impl Dsv41KvPoolConfig {
    pub fn for_context(context_len: usize) -> Self {
        Self {
            max_slots: default_max_slots_for_context(context_len),
            context_len,
            format: Dsv41KvFormat::Fp8,
        }
    }

    pub fn with_max_slots(mut self, max_slots: usize) -> Self {
        self.max_slots = max_slots;
        self
    }

    pub fn with_format(mut self, format: Dsv41KvFormat) -> Self {
        self.format = format;
        self
    }
}

/// Per-compressed-source geometry (one entry for each of `[2, 8, 14, 20]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41KvSourceLayout {
    pub layer: usize,
    pub ratio: usize,
    /// `cache_rows(context_len, ratio) = context_len / ratio + 1`.
    pub rows: u64,
    pub kv_slot_stride: u64,
    pub ik_slot_stride: u64,
    pub state_slot_stride: u64,
}

/// Complete byte layout of the multi-session KV pool. Every offset is relative
/// to the base of its own device buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41KvLayout {
    pub format: Dsv41KvFormat,
    pub max_slots: usize,
    pub context_len: usize,
    pub n_layers: usize,
    pub window_slots: usize,
    pub win_row_bytes: usize,
    pub comp_row_bytes: usize,
    pub idx_row_bytes: usize,
    pub comp_sources: Vec<Dsv41KvSourceLayout>,
    /// The eight indexer source layers (`[2, 8, 14, 20, 24, 28, 32, 36]`).
    pub index_source_layers: Vec<usize>,
    /// For each index source layer, the index into `comp_sources` whose
    /// compressed KV / index-key cache it scores against.
    pub index_source_cache_idx: Vec<usize>,
    pub swa_layer_bytes: u64,
    pub swa_total_bytes: u64,
    pub comp_kv_offsets: Vec<u64>,
    pub comp_kv_total_bytes: u64,
    pub ik_offsets: Vec<u64>,
    pub index_keys_total_bytes: u64,
    pub state_kv_offsets: Vec<u64>,
    pub state_kv_total_bytes: u64,
    pub state_score_offsets: Vec<u64>,
    pub state_score_total_bytes: u64,
    pub state_total_bytes: u64,
    pub workspace_per_slot_bytes: u64,
    pub workspace_total_bytes: u64,
    pub per_slot_bytes: u64,
    pub total_bytes: u64,
    pub swa_ptr_table_len: usize,
    pub kv_ptr_table_len: usize,
    pub ik_ptr_table_len: usize,
    pub state_ptr_table_len: usize,
}

#[inline]
fn cache_rows(positions: u64, ratio: u64) -> u64 {
    positions / ratio + 1
}

#[inline]
fn mul_u64(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow!("KV layout overflow: {what} ({a} * {b})"))
}

#[inline]
fn add_u64(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| anyhow!("KV layout overflow: {what} ({a} + {b})"))
}

impl Dsv41KvLayout {
    pub fn compute(
        geom: &DeepSeek41ModelGeometry,
        max_slots: usize,
        context_len: usize,
        format: Dsv41KvFormat,
    ) -> Result<Self> {
        if max_slots == 0 || max_slots > MAX_SLOTS_LIMIT {
            bail!("KV pool max_slots {max_slots} out of 1..={MAX_SLOTS_LIMIT}");
        }
        if context_len == 0 {
            bail!("KV pool context_len must be > 0");
        }
        let n_layers = geom.n_layers;
        if n_layers == 0 {
            bail!("KV pool geometry has n_layers = 0");
        }
        let slots = max_slots as u64;
        let ctx = context_len as u64;

        let win_row_bytes = format.win_row_bytes();
        let comp_row_bytes = format.comp_row_bytes();
        let idx_row_bytes = format.idx_row_bytes();

        let swa_layer_bytes = mul_u64(
            DSV41_WINDOW_SLOTS as u64,
            win_row_bytes as u64,
            "SWA ring layer bytes",
        )?;
        let swa_total_bytes = mul_u64(
            mul_u64(n_layers as u64, slots, "SWA layer x slot")?,
            swa_layer_bytes,
            "SWA total bytes",
        )?;

        let mut comp_sources = Vec::new();
        let mut comp_kv_offsets = Vec::new();
        let mut ik_offsets = Vec::new();
        let mut state_kv_offsets = Vec::new();
        let mut state_score_offsets = Vec::new();
        let mut comp_kv_cursor = 0u64;
        let mut ik_cursor = 0u64;
        let mut state_kv_cursor = 0u64;
        let mut state_score_cursor = 0u64;

        for (i, &layer) in geom.kv_source_layer_ids.iter().enumerate() {
            if layer >= n_layers {
                bail!("KV source layer {layer} out of range for n_layers {n_layers}");
            }
            if geom.kv_source_layer_ids[..i].contains(&layer) {
                bail!("duplicate KV source layer {layer}");
            }
            let ratio = geom.compress_ratio(layer) as usize;
            if ratio == 0 {
                bail!("KV source layer {layer} has compress ratio 0");
            }
            let rows = cache_rows(ctx, ratio as u64);
            let kv_slot_stride = mul_u64(rows, comp_row_bytes as u64, "compressed KV slot stride")?;
            let ik_slot_stride = mul_u64(rows, idx_row_bytes as u64, "index key slot stride")?;
            let state_slot_stride = mul_u64(
                ratio as u64,
                (DSV41_LATENT as u64) * 4,
                "compressor state slot stride",
            )?;

            comp_kv_offsets.push(comp_kv_cursor);
            comp_kv_cursor = add_u64(
                comp_kv_cursor,
                mul_u64(kv_slot_stride, slots, "compressed KV source bytes")?,
                "compressed KV cursor",
            )?;
            ik_offsets.push(ik_cursor);
            ik_cursor = add_u64(
                ik_cursor,
                mul_u64(ik_slot_stride, slots, "index key source bytes")?,
                "index key cursor",
            )?;
            state_kv_offsets.push(state_kv_cursor);
            state_kv_cursor = add_u64(
                state_kv_cursor,
                mul_u64(state_slot_stride, slots, "state kv source bytes")?,
                "state kv cursor",
            )?;
            state_score_offsets.push(state_score_cursor);
            state_score_cursor = add_u64(
                state_score_cursor,
                mul_u64(state_slot_stride, slots, "state score source bytes")?,
                "state score cursor",
            )?;

            comp_sources.push(Dsv41KvSourceLayout {
                layer,
                ratio,
                rows,
                kv_slot_stride,
                ik_slot_stride,
                state_slot_stride,
            });
        }

        let index_source_layers = geom.index_source_layer_ids.clone();
        let mut index_source_cache_idx = Vec::with_capacity(index_source_layers.len());
        for &layer in &index_source_layers {
            if layer >= n_layers {
                bail!("index source layer {layer} out of range for n_layers {n_layers}");
            }
            let kv_src = geom.kv_source(layer).ok_or_else(|| {
                anyhow!("index source layer {layer} has no KV source at or below it")
            })?;
            let idx = comp_sources
                .iter()
                .position(|s| s.layer == kv_src)
                .ok_or_else(|| {
                    anyhow!(
                        "index source layer {layer} maps to KV source {kv_src}, which does not own a compressed cache"
                    )
                })?;
            index_source_cache_idx.push(idx);
        }

        let state_total_bytes = add_u64(
            state_kv_cursor,
            state_score_cursor,
            "compressor state total bytes",
        )?;
        let workspace_per_slot_bytes = mul_u64(
            mul_u64(
                DSV41_MAX_DECODE_ROWS as u64,
                add_u64(ctx, 1, "workspace rows")?,
                "workspace rows x decode rows",
            )?,
            9,
            "indexer workspace per slot",
        )?;
        let workspace_total_bytes =
            mul_u64(workspace_per_slot_bytes, slots, "indexer workspace total")?;

        let total_bytes = add_u64(
            add_u64(
                add_u64(swa_total_bytes, comp_kv_cursor, "KV total")?,
                add_u64(ik_cursor, state_total_bytes, "KV total")?,
                "KV total",
            )?,
            workspace_total_bytes,
            "KV total",
        )?;

        let per_slot_bytes = mul_u64(swa_layer_bytes, n_layers as u64, "window per slot")?;
        let per_slot_bytes = add_u64(
            per_slot_bytes,
            comp_kv_cursor / slots,
            "per-slot compressed KV",
        )?;
        let per_slot_bytes = add_u64(per_slot_bytes, ik_cursor / slots, "per-slot index keys")?;
        let per_slot_bytes = add_u64(
            per_slot_bytes,
            state_total_bytes / slots,
            "per-slot compressor state",
        )?;
        let per_slot_bytes = add_u64(
            per_slot_bytes,
            workspace_per_slot_bytes,
            "per-slot workspace",
        )?;

        let n_comp = comp_sources.len();
        Ok(Self {
            format,
            max_slots,
            context_len,
            n_layers,
            window_slots: DSV41_WINDOW_SLOTS,
            win_row_bytes,
            comp_row_bytes,
            idx_row_bytes,
            comp_sources,
            index_source_layers,
            index_source_cache_idx,
            swa_layer_bytes,
            swa_total_bytes,
            comp_kv_offsets,
            comp_kv_total_bytes: comp_kv_cursor,
            ik_offsets,
            index_keys_total_bytes: ik_cursor,
            state_kv_offsets,
            state_kv_total_bytes: state_kv_cursor,
            state_score_offsets,
            state_score_total_bytes: state_score_cursor,
            state_total_bytes,
            workspace_per_slot_bytes,
            workspace_total_bytes,
            per_slot_bytes,
            total_bytes,
            swa_ptr_table_len: n_layers
                .checked_mul(max_slots)
                .ok_or_else(|| anyhow!("swa pointer table length overflow"))?,
            kv_ptr_table_len: n_comp
                .checked_mul(max_slots)
                .ok_or_else(|| anyhow!("kv pointer table length overflow"))?,
            ik_ptr_table_len: n_comp
                .checked_mul(max_slots)
                .ok_or_else(|| anyhow!("ik pointer table length overflow"))?,
            state_ptr_table_len: n_comp
                .checked_mul(max_slots)
                .ok_or_else(|| anyhow!("state pointer table length overflow"))?,
        })
    }

    pub fn compute_for(geom: &DeepSeek41ModelGeometry, cfg: &Dsv41KvPoolConfig) -> Result<Self> {
        Self::compute(geom, cfg.max_slots, cfg.context_len, cfg.format)
    }

    /// Index into `comp_sources` for a layer that owns a compressed cache.
    pub fn source_index_for_layer(&self, layer: usize) -> Option<usize> {
        self.comp_sources.iter().position(|s| s.layer == layer)
    }

    /// Number of KV bytes reserved per session slot.
    pub fn bytes_per_slot(&self) -> u64 {
        self.per_slot_bytes
    }

    /// Total KV bytes reserved for all slots.
    pub fn bytes_total(&self) -> u64 {
        self.total_bytes
    }
}

/// Device base addresses of the six KV pool buffers, used to build the pointer
/// tables. Pure so it can be tested with synthetic addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dsv41KvBaseAddrs {
    pub swa: u64,
    pub comp_kv: u64,
    pub index_keys: u64,
    pub state_kv: u64,
    pub state_score: u64,
}

/// Host mirror of the five device `uint64` pointer tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dsv41KvPointerTables {
    /// `[n_layers][max_slots]`: per-layer, per-slot SWA-128 ring base.
    pub slot_swa_ptrs: Vec<u64>,
    /// `[comp_sources][max_slots]`: per-source, per-slot compressed KV base.
    pub slot_kv_ptrs: Vec<u64>,
    /// `[comp_sources][max_slots]`: per-source, per-slot index-key base.
    pub slot_ik_ptrs: Vec<u64>,
    /// `[comp_sources][max_slots]`: per-source, per-slot compressor state KV base.
    pub slot_state_kv_ptrs: Vec<u64>,
    /// `[comp_sources][max_slots]`: per-source, per-slot compressor state score base.
    pub slot_state_score_ptrs: Vec<u64>,
}

/// Build the device pointer tables from a layout and the allocated buffer base
/// addresses. Layout `[layer][slot]` / `[source][slot]` is chosen so the
/// executor can pass `table_addr + layer * max_slots * 8` to the kernels.
pub fn build_kv_pointer_tables(
    layout: &Dsv41KvLayout,
    bases: &Dsv41KvBaseAddrs,
) -> Result<Dsv41KvPointerTables> {
    let max_slots = layout.max_slots;
    let mut slot_swa_ptrs = Vec::with_capacity(layout.swa_ptr_table_len);
    for layer in 0..layout.n_layers {
        for slot in 0..max_slots {
            let off = (layer as u64 * max_slots as u64 + slot as u64)
                .checked_mul(layout.swa_layer_bytes)
                .ok_or_else(|| anyhow!("SWA pointer offset overflow"))?;
            slot_swa_ptrs.push(
                bases
                    .swa
                    .checked_add(off)
                    .ok_or_else(|| anyhow!("SWA pointer address overflow"))?,
            );
        }
    }

    let n_comp = layout.comp_sources.len();
    let mut slot_kv_ptrs = Vec::with_capacity(layout.kv_ptr_table_len);
    let mut slot_ik_ptrs = Vec::with_capacity(layout.ik_ptr_table_len);
    let mut slot_state_kv_ptrs = Vec::with_capacity(layout.state_ptr_table_len);
    let mut slot_state_score_ptrs = Vec::with_capacity(layout.state_ptr_table_len);
    for s in 0..n_comp {
        let src = &layout.comp_sources[s];
        let kv_base = bases
            .comp_kv
            .checked_add(layout.comp_kv_offsets[s])
            .ok_or_else(|| anyhow!("compressed KV base overflow"))?;
        let ik_base = bases
            .index_keys
            .checked_add(layout.ik_offsets[s])
            .ok_or_else(|| anyhow!("index key base overflow"))?;
        let sk_base = bases
            .state_kv
            .checked_add(layout.state_kv_offsets[s])
            .ok_or_else(|| anyhow!("state KV base overflow"))?;
        let ss_base = bases
            .state_score
            .checked_add(layout.state_score_offsets[s])
            .ok_or_else(|| anyhow!("state score base overflow"))?;
        for slot in 0..max_slots {
            let sl = slot as u64;
            slot_kv_ptrs.push(
                kv_base
                    .checked_add(
                        sl.checked_mul(src.kv_slot_stride)
                            .ok_or_else(|| anyhow!("compressed KV pointer offset overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("compressed KV pointer address overflow"))?,
            );
            slot_ik_ptrs.push(
                ik_base
                    .checked_add(
                        sl.checked_mul(src.ik_slot_stride)
                            .ok_or_else(|| anyhow!("index key pointer offset overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("index key pointer address overflow"))?,
            );
            slot_state_kv_ptrs.push(
                sk_base
                    .checked_add(
                        sl.checked_mul(src.state_slot_stride)
                            .ok_or_else(|| anyhow!("state KV pointer offset overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("state KV pointer address overflow"))?,
            );
            slot_state_score_ptrs.push(
                ss_base
                    .checked_add(
                        sl.checked_mul(src.state_slot_stride)
                            .ok_or_else(|| anyhow!("state score pointer offset overflow"))?,
                    )
                    .ok_or_else(|| anyhow!("state score pointer address overflow"))?,
            );
        }
    }

    Ok(Dsv41KvPointerTables {
        slot_swa_ptrs,
        slot_kv_ptrs,
        slot_ik_ptrs,
        slot_state_kv_ptrs,
        slot_state_score_ptrs,
    })
}

// ---------------------------------------------------------------------------
// GPU KV pool
// ---------------------------------------------------------------------------

fn alloc_zeroed_device(bytes: u64, stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    let len =
        usize::try_from(bytes).map_err(|_| anyhow!("{what}: byte size {bytes} exceeds usize"))?;
    let mut buf = DeviceBuf::alloc(len).with_context(|| format!("allocating {what} ({len} B)"))?;
    buf.zero_async(stream)
        .with_context(|| format!("zeroing {what}"))?;
    stream.sync().with_context(|| format!("syncing {what}"))?;
    Ok(buf)
}

fn upload_bytes(bytes: &[u8], stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    let mut dev = DeviceBuf::alloc(bytes.len()).with_context(|| format!("allocating {what}"))?;
    if !bytes.is_empty() {
        dev.copy_from_host_async(bytes, stream)
            .with_context(|| format!("uploading {what}"))?;
        stream.sync().with_context(|| format!("syncing {what}"))?;
    }
    Ok(dev)
}

fn upload_u64_table(values: &[u64], stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    // SAFETY: u64 has no padding and the slice is valid for the duration of
    // the synchronous upload inside upload_bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            values.as_ptr() as *const u8,
            values.len() * size_of::<u64>(),
        )
    };
    upload_bytes(bytes, stream, what)
}

/// Multi-session KV pool on the GPU.
pub struct Dsv41KvPoolGpu {
    pub layout: Dsv41KvLayout,
    /// Concurrent session slots (mirrors `layout.max_slots`).
    pub max_slots: usize,
    /// Per-session context length (mirrors `layout.context_len`).
    pub max_ctx: usize,
    /// True for packed FP8/FP4 rows; false for FP16 parity rows.
    pub fp8: bool,
    pub swa: DeviceBuf,
    pub comp_kv: DeviceBuf,
    pub index_keys: DeviceBuf,
    pub state_kv: DeviceBuf,
    pub state_score: DeviceBuf,
    pub indexer_workspace: DeviceBuf,
    pub slot_swa_ptrs: DeviceBuf,
    pub slot_kv_ptrs: DeviceBuf,
    pub slot_ik_ptrs: DeviceBuf,
    pub slot_state_kv_ptrs: DeviceBuf,
    pub slot_state_score_ptrs: DeviceBuf,
    pub slot_swa_ptrs_host: Vec<u64>,
    pub slot_kv_ptrs_host: Vec<u64>,
    pub slot_ik_ptrs_host: Vec<u64>,
    pub slot_state_kv_ptrs_host: Vec<u64>,
    pub slot_state_score_ptrs_host: Vec<u64>,
}

impl Dsv41KvLayout {
    // Buffer index, source offset, destination offset, bytes.
    fn prefix_plan(
        &self,
        src: usize,
        dst: usize,
        p: usize,
        geom: &DeepSeek41ModelGeometry,
    ) -> Result<Vec<(usize, u64, u64, u64)>> {
        if src >= self.max_slots || dst >= self.max_slots || p > self.context_len {
            bail!("prefix slot or length out of bounds");
        }
        if self != &Self::compute(geom, self.max_slots, self.context_len, Dsv41KvFormat::Fp8)? {
            bail!("unsupported prefix KV layout");
        }
        let mut plan = Vec::new();
        if src == dst {
            return Ok(plan);
        }
        let mut add = |buf, base: u64, stride: u64, bytes: u64| -> Result<()> {
            if bytes > stride {
                bail!("prefix exceeds slot stride");
            }
            if bytes != 0 {
                plan.push((
                    buf,
                    base + src as u64 * stride,
                    base + dst as u64 * stride,
                    bytes,
                ));
            }
            Ok(())
        };
        // Preserve all physical ring rows, including wrap and staging rows.
        let stride = self.swa_layer_bytes;
        for layer in 0..self.n_layers {
            add(0, (layer * self.max_slots) as u64 * stride, stride, stride)?;
        }
        for (i, c) in self.comp_sources.iter().enumerate() {
            let rows = (p / c.ratio) as u64;
            add(
                1,
                self.comp_kv_offsets[i],
                c.kv_slot_stride,
                rows * self.comp_row_bytes as u64,
            )?;
            add(
                2,
                self.ik_offsets[i],
                c.ik_slot_stride,
                rows * self.idx_row_bytes as u64,
            )?;
            add(
                3,
                self.state_kv_offsets[i],
                c.state_slot_stride,
                c.state_slot_stride,
            )?;
            add(
                4,
                self.state_score_offsets[i],
                c.state_slot_stride,
                c.state_slot_stride,
            )?;
        }
        Ok(plan)
    }
}

impl Dsv41KvPoolGpu {
    /// Caller pins an exact checkpoint and fences both slots through completion.
    pub fn copy_prefix_from_slot(
        &self,
        src: usize,
        dst: usize,
        prefix_len: usize,
        geom: &DeepSeek41ModelGeometry,
        stream: &CudaStream,
    ) -> Result<()> {
        let buffers = [
            &self.swa,
            &self.comp_kv,
            &self.index_keys,
            &self.state_kv,
            &self.state_score,
        ];
        let plan = self.layout.prefix_plan(src, dst, prefix_len, geom)?;
        for &(i, from, to, n) in &plan {
            let end = from
                .max(to)
                .checked_add(n)
                .context("prefix offset overflow")?;
            if end > buffers[i].bytes() as u64
                || buffers[i].device_addr().checked_add(end).is_none()
            {
                bail!("prefix exceeds device buffer {i}");
            }
        }
        for (i, from, to, n) in plan {
            let base = buffers[i].device_addr();
            // SAFETY: validated disjoint slots and all allocation bounds above.
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    (base + to) as *mut _,
                    (base + from) as *const _,
                    n as usize,
                    stream.raw(),
                )
            })
            .context("copying prefix KV")?;
        }
        Ok(())
    }

    pub fn new(layout: &Dsv41KvLayout, stream: &CudaStream) -> Result<Self> {
        let swa = alloc_zeroed_device(layout.swa_total_bytes, stream, "KV SWA rings")?;
        let comp_kv =
            alloc_zeroed_device(layout.comp_kv_total_bytes, stream, "KV compressed caches")?;
        let index_keys =
            alloc_zeroed_device(layout.index_keys_total_bytes, stream, "KV index-key caches")?;
        let state_kv = alloc_zeroed_device(
            layout.state_kv_total_bytes,
            stream,
            "KV compressor state (kv)",
        )?;
        let state_score = alloc_zeroed_device(
            layout.state_score_total_bytes,
            stream,
            "KV compressor state (score)",
        )?;
        let indexer_workspace =
            alloc_zeroed_device(layout.workspace_total_bytes, stream, "KV indexer workspace")?;

        let bases = Dsv41KvBaseAddrs {
            swa: swa.device_addr(),
            comp_kv: comp_kv.device_addr(),
            index_keys: index_keys.device_addr(),
            state_kv: state_kv.device_addr(),
            state_score: state_score.device_addr(),
        };
        let tables = build_kv_pointer_tables(layout, &bases)?;
        let slot_swa_ptrs =
            upload_u64_table(&tables.slot_swa_ptrs, stream, "KV slot_swa_ptrs table")?;
        let slot_kv_ptrs = upload_u64_table(&tables.slot_kv_ptrs, stream, "KV slot_kv_ptrs table")?;
        let slot_ik_ptrs = upload_u64_table(&tables.slot_ik_ptrs, stream, "KV slot_ik_ptrs table")?;
        let slot_state_kv_ptrs = upload_u64_table(
            &tables.slot_state_kv_ptrs,
            stream,
            "KV slot_state_kv_ptrs table",
        )?;
        let slot_state_score_ptrs = upload_u64_table(
            &tables.slot_state_score_ptrs,
            stream,
            "KV slot_state_score_ptrs table",
        )?;

        Ok(Self {
            layout: layout.clone(),
            max_slots: layout.max_slots,
            max_ctx: layout.context_len,
            fp8: layout.format == Dsv41KvFormat::Fp8,
            swa,
            comp_kv,
            index_keys,
            state_kv,
            state_score,
            indexer_workspace,
            slot_swa_ptrs,
            slot_kv_ptrs,
            slot_ik_ptrs,
            slot_state_kv_ptrs,
            slot_state_score_ptrs,
            slot_swa_ptrs_host: tables.slot_swa_ptrs,
            slot_kv_ptrs_host: tables.slot_kv_ptrs,
            slot_ik_ptrs_host: tables.slot_ik_ptrs,
            slot_state_kv_ptrs_host: tables.slot_state_kv_ptrs,
            slot_state_score_ptrs_host: tables.slot_state_score_ptrs,
        })
    }

    pub fn max_slots(&self) -> usize {
        self.layout.max_slots
    }

    pub fn bytes_total(&self) -> u64 {
        self.layout.total_bytes
    }

    pub fn bytes_per_slot(&self) -> u64 {
        self.layout.per_slot_bytes
    }

    /// Device address of the SWA pointer table for `layer` (pass as
    /// `slot_swa_ptrs` to `dsv41_kv_window_write_f32` / `dsv41_sparse_mqa_f32`).
    pub fn swa_ptrs_dev_addr(&self, layer: usize) -> Option<u64> {
        if layer >= self.layout.n_layers {
            return None;
        }
        Some(self.slot_swa_ptrs.device_addr() + (layer * self.layout.max_slots * 8) as u64)
    }

    pub fn swa_ptrs_host(&self, layer: usize) -> Option<&[u64]> {
        if layer >= self.layout.n_layers {
            return None;
        }
        let s = layer * self.layout.max_slots;
        Some(&self.slot_swa_ptrs_host[s..s + self.layout.max_slots])
    }

    pub fn kv_ptrs_dev_addr(&self, source_idx: usize) -> Option<u64> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        Some(self.slot_kv_ptrs.device_addr() + (source_idx * self.layout.max_slots * 8) as u64)
    }

    pub fn ik_ptrs_dev_addr(&self, source_idx: usize) -> Option<u64> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        Some(self.slot_ik_ptrs.device_addr() + (source_idx * self.layout.max_slots * 8) as u64)
    }

    pub fn state_kv_ptrs_dev_addr(&self, source_idx: usize) -> Option<u64> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        Some(
            self.slot_state_kv_ptrs.device_addr() + (source_idx * self.layout.max_slots * 8) as u64,
        )
    }

    pub fn state_score_ptrs_dev_addr(&self, source_idx: usize) -> Option<u64> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        Some(
            self.slot_state_score_ptrs.device_addr()
                + (source_idx * self.layout.max_slots * 8) as u64,
        )
    }

    pub fn kv_ptrs_host(&self, source_idx: usize) -> Option<&[u64]> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        let s = source_idx * self.layout.max_slots;
        Some(&self.slot_kv_ptrs_host[s..s + self.layout.max_slots])
    }

    pub fn ik_ptrs_host(&self, source_idx: usize) -> Option<&[u64]> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        let s = source_idx * self.layout.max_slots;
        Some(&self.slot_ik_ptrs_host[s..s + self.layout.max_slots])
    }

    pub fn state_kv_ptrs_host(&self, source_idx: usize) -> Option<&[u64]> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        let s = source_idx * self.layout.max_slots;
        Some(&self.slot_state_kv_ptrs_host[s..s + self.layout.max_slots])
    }

    pub fn state_score_ptrs_host(&self, source_idx: usize) -> Option<&[u64]> {
        if source_idx >= self.layout.comp_sources.len() {
            return None;
        }
        let s = source_idx * self.layout.max_slots;
        Some(&self.slot_state_score_ptrs_host[s..s + self.layout.max_slots])
    }

    /// Raw device pointer to the SWA pointer table for `layer`.
    pub fn slot_swa_ptrs(&self, layer: usize) -> *const u64 {
        self.swa_ptrs_dev_addr(layer)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Raw device pointer to the compressed-KV pointer table for `source_idx`.
    pub fn slot_kv_ptrs(&self, source_idx: usize) -> *const u64 {
        self.kv_ptrs_dev_addr(source_idx)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Raw device pointer to the index-key pointer table for `source_idx`.
    pub fn slot_ik_ptrs(&self, source_idx: usize) -> *const u64 {
        self.ik_ptrs_dev_addr(source_idx)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Raw device pointer to the compressor state (kv) pointer table.
    pub fn slot_state_kv_ptrs(&self, source_idx: usize) -> *const u64 {
        self.state_kv_ptrs_dev_addr(source_idx)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Raw device pointer to the compressor state (score) pointer table.
    pub fn slot_state_score_ptrs(&self, source_idx: usize) -> *const u64 {
        self.state_score_ptrs_dev_addr(source_idx)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Device address of one slot's decode indexer workspace.
    pub fn workspace_slot_addr(&self, slot: usize) -> Option<u64> {
        if slot >= self.layout.max_slots {
            return None;
        }
        Some(
            self.indexer_workspace.device_addr()
                + slot as u64 * self.layout.workspace_per_slot_bytes,
        )
    }

    /// Resolve a layer's KV source index (for layers that read a compressed
    /// cache; layers 0..1 are window-only and return `None`).
    pub fn source_index_for_layer(&self, layer: usize) -> Option<usize> {
        self.layout.source_index_for_layer(layer)
    }
}

// ---------------------------------------------------------------------------
// Expert descriptor splitting (pure, CPU-testable)
// ---------------------------------------------------------------------------

/// Byte offset assignment of a layer's 384 experts into a hot VRAM slab and a
/// cold pinned-RAM slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41ExpertSplitPlan {
    pub hot_count: usize,
    pub cold_count: usize,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    /// Per-expert byte offset inside the VRAM slab, `None` for cold experts.
    pub hot_offset: Vec<Option<u64>>,
    /// Per-expert byte offset inside the pinned-RAM slab, `None` for hot experts.
    pub cold_offset: Vec<Option<u64>>,
}

/// Partition one layer's expert descriptors into hot (tier 0, VRAM) and cold
/// (tier 1, pinned host RAM) slabs. Handles uniform v5/v7 layers and v8 hybrid
/// layers with per-expert types and blob sizes.
pub fn plan_expert_split(descs: &[ExpertBlobDesc], hot: &[bool]) -> Result<Dsv41ExpertSplitPlan> {
    if descs.len() != hot.len() {
        bail!(
            "expert split: descs len {} != hot mask len {}",
            descs.len(),
            hot.len()
        );
    }
    if descs.is_empty() {
        bail!("expert split: empty expert descriptor list");
    }
    let mut hot_offset = vec![None; descs.len()];
    let mut cold_offset = vec![None; descs.len()];
    let mut vram_bytes = 0u64;
    let mut ram_bytes = 0u64;
    let mut hot_count = 0usize;
    let mut cold_count = 0usize;
    for (e, (d, &is_hot)) in descs.iter().zip(hot.iter()).enumerate() {
        let role_sum = d
            .gate_bytes
            .checked_add(d.up_bytes)
            .and_then(|x| x.checked_add(d.down_bytes))
            .ok_or_else(|| anyhow!("expert ({}, {e}) role byte sum overflow", d.layer))?;
        if d.blob_bytes == 0 || role_sum != d.blob_bytes {
            bail!(
                "expert ({}, {e}) blob_bytes {} != gate {} + up {} + down {}",
                d.layer,
                d.blob_bytes,
                d.gate_bytes,
                d.up_bytes,
                d.down_bytes
            );
        }
        if is_hot {
            hot_offset[e] = Some(vram_bytes);
            vram_bytes = vram_bytes
                .checked_add(d.blob_bytes)
                .ok_or_else(|| anyhow!("expert ({}, {e}) VRAM slab overflow", d.layer))?;
            hot_count += 1;
        } else {
            cold_offset[e] = Some(ram_bytes);
            ram_bytes = ram_bytes
                .checked_add(d.blob_bytes)
                .ok_or_else(|| anyhow!("expert ({}, {e}) RAM slab overflow", d.layer))?;
            cold_count += 1;
        }
    }
    Ok(Dsv41ExpertSplitPlan {
        hot_count,
        cold_count,
        vram_bytes,
        ram_bytes,
        hot_offset,
        cold_offset,
    })
}

/// Materialize the C ABI [`ffi::Dsv41ExpertDesc`] table from a split plan and
/// the allocated slab base addresses.
pub fn materialize_expert_descriptors(
    plan: &Dsv41ExpertSplitPlan,
    descs: &[ExpertBlobDesc],
    vram_base: u64,
    ram_base: u64,
) -> Result<Vec<ffi::Dsv41ExpertDesc>> {
    if plan.hot_offset.len() != descs.len() || plan.cold_offset.len() != descs.len() {
        bail!(
            "expert descriptors: plan len ({}, {}) != descs len {}",
            plan.hot_offset.len(),
            plan.cold_offset.len(),
            descs.len()
        );
    }
    let mut out = Vec::with_capacity(descs.len());
    for (e, d) in descs.iter().enumerate() {
        let (tier, base, off) = if let Some(off) = plan.hot_offset[e] {
            if plan.cold_offset[e].is_some() {
                bail!("expert ({}, {e}) assigned to both tiers", d.layer);
            }
            (0i32, vram_base, off)
        } else if let Some(off) = plan.cold_offset[e] {
            (1i32, ram_base, off)
        } else {
            bail!("expert ({}, {e}) assigned to neither tier", d.layer);
        };
        let ptr_gate = base
            .checked_add(off)
            .ok_or_else(|| anyhow!("expert ({}, {e}) gate pointer overflow", d.layer))?;
        let ptr_up = ptr_gate
            .checked_add(d.gate_bytes)
            .ok_or_else(|| anyhow!("expert ({}, {e}) up pointer overflow", d.layer))?;
        let ptr_down = ptr_up
            .checked_add(d.up_bytes)
            .ok_or_else(|| anyhow!("expert ({}, {e}) down pointer overflow", d.layer))?;
        out.push(ffi::Dsv41ExpertDesc {
            ptr_gate,
            ptr_up,
            ptr_down,
            type_gate: d.gate_type,
            type_up: d.up_type,
            type_down: d.down_type,
            tier,
        });
    }
    Ok(out)
}

/// Per-layer staging-ring sizing matching `dsv41_staging_create`:
/// `slot_bytes = round_up_256(max expert blob)`, `n_slots = ring_bytes / slot_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41StagingSizing {
    pub slot_bytes: u64,
    pub num_slots: usize,
    pub ring_bytes: u64,
}

pub fn staging_ring_sizing(
    descs: &[ExpertBlobDesc],
    ring_bytes: u64,
) -> Result<Dsv41StagingSizing> {
    if descs.is_empty() {
        bail!("staging ring sizing: empty expert descriptor list");
    }
    let mut max_blob = 0u64;
    for d in descs {
        if d.blob_bytes == 0 {
            bail!(
                "staging ring sizing: expert ({}, {}) has zero blob_bytes",
                d.layer,
                d.expert
            );
        }
        max_blob = max_blob.max(d.blob_bytes);
    }
    let slot_bytes = (max_blob + 255) & !255u64;
    let ring_bytes = if ring_bytes == 0 {
        DEFAULT_RING_BYTES
    } else {
        ring_bytes
    };
    let n_slots = ring_bytes / slot_bytes;
    if n_slots < 1 {
        bail!("staging ring {ring_bytes} B cannot hold one expert slot of {slot_bytes} B");
    }
    let num_slots = usize::try_from(n_slots)
        .map_err(|_| anyhow!("staging ring slot count {n_slots} exceeds usize"))?;
    Ok(Dsv41StagingSizing {
        slot_bytes,
        num_slots,
        ring_bytes,
    })
}

// ---------------------------------------------------------------------------
// RAII staging ring around ffi::Dsv41StagingCtx
// ---------------------------------------------------------------------------

/// RAII owner of a `Dsv41StagingCtx` (one per layer with cold experts).
pub struct Dsv41StagingRing {
    ptr: std::ptr::NonNull<ffi::Dsv41StagingCtx>,
}

unsafe impl Send for Dsv41StagingRing {}
unsafe impl Sync for Dsv41StagingRing {}

impl Dsv41StagingRing {
    pub fn create(
        descs_host: &[ffi::Dsv41ExpertDesc],
        n_embd: i32,
        n_ff: i32,
        ring_bytes: u64,
    ) -> Result<Self> {
        if descs_host.is_empty() {
            bail!("dsv41_staging_create: empty descriptor table");
        }
        let n_expert = i32::try_from(descs_host.len())
            .map_err(|_| anyhow!("dsv41_staging_create: n_expert overflow"))?;
        let mut out: *mut ffi::Dsv41StagingCtx = std::ptr::null_mut();
        let rc = unsafe {
            ffi::dsv41_staging_create(
                &mut out,
                descs_host.as_ptr(),
                n_expert,
                n_embd,
                n_ff,
                ring_bytes,
            )
        };
        check(rc).with_context(|| {
            format!(
                "dsv41_staging_create failed (n_expert={n_expert}, n_embd={n_embd}, n_ff={n_ff}, ring_bytes={ring_bytes})"
            )
        })?;
        let ptr = std::ptr::NonNull::new(out)
            .ok_or_else(|| anyhow!("dsv41_staging_create returned a null context"))?;
        Ok(Self { ptr })
    }

    pub fn raw(&self) -> *mut ffi::Dsv41StagingCtx {
        self.ptr.as_ptr()
    }

    pub fn slot_bytes(&self) -> u64 {
        unsafe { ffi::dsv41_staging_slot_bytes(self.ptr.as_ptr()) }
    }

    pub fn num_slots(&self) -> usize {
        let n = unsafe { ffi::dsv41_staging_num_slots(self.ptr.as_ptr()) };
        if n < 0 {
            0
        } else {
            n as usize
        }
    }

    pub fn stats(&self) -> ffi::Dsv41StagingStats {
        let mut stats = ffi::Dsv41StagingStats::default();
        let _ = unsafe { ffi::dsv41_staging_stats_ex(self.ptr.as_ptr(), &mut stats) };
        stats
    }

    pub fn reset_lru(&self) {
        let _ = unsafe { ffi::dsv41_staging_reset_lru(self.ptr.as_ptr()) };
    }
}

impl Drop for Dsv41StagingRing {
    fn drop(&mut self) {
        let _ = unsafe { ffi::dsv41_staging_destroy(self.ptr.as_ptr()) };
    }
}

/// Shared single Copy-Engine staging ring reused across all 40 layers (saves
/// ~1.8 GiB VRAM over 40 per-layer rings and maintains a cross-layer LRU).
pub struct Dsv41SharedRingHandle {
    ptr: std::ptr::NonNull<ffi::Dsv41SharedRing>,
    bytes: u64,
}

unsafe impl Send for Dsv41SharedRingHandle {}
unsafe impl Sync for Dsv41SharedRingHandle {}

impl Dsv41SharedRingHandle {
    pub fn create(ring_bytes: u64) -> Result<Self> {
        let mut raw: *mut ffi::Dsv41SharedRing = std::ptr::null_mut();
        let rc = unsafe { ffi::dsv41_shared_ring_create(&mut raw, ring_bytes) };
        if rc != 0 {
            bail!("dsv41_shared_ring_create failed (ring_bytes={ring_bytes}): rc={rc}");
        }
        let ptr = std::ptr::NonNull::new(raw)
            .ok_or_else(|| anyhow!("dsv41_shared_ring_create returned null"))?;
        Ok(Self {
            ptr,
            bytes: ring_bytes,
        })
    }

    pub fn raw(&self) -> *mut ffi::Dsv41SharedRing {
        self.ptr.as_ptr()
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Dsv41SharedRingHandle {
    fn drop(&mut self) {
        let _ = unsafe { ffi::dsv41_shared_ring_destroy(self.ptr.as_ptr()) };
    }
}

impl Dsv41StagingRing {
    pub fn create_shared(
        descs: &[ffi::Dsv41ExpertDesc],
        n_embd: i32,
        n_ff: i32,
        shared: &Dsv41SharedRingHandle,
        layer_id: u32,
    ) -> Result<Self> {
        if descs.is_empty() {
            bail!("dsv41_staging_create_shared: empty descriptor table");
        }
        let n_expert = i32::try_from(descs.len())
            .map_err(|_| anyhow!("dsv41_staging_create_shared: n_expert overflow"))?;
        let mut raw: *mut ffi::Dsv41StagingCtx = std::ptr::null_mut();
        let rc = unsafe {
            ffi::dsv41_staging_create_shared(
                &mut raw,
                descs.as_ptr(),
                n_expert,
                n_embd,
                n_ff,
                shared.raw(),
                layer_id,
            )
        };
        if rc != 0 {
            bail!(
                "dsv41_staging_create_shared failed (layer={layer_id}, n_expert={n_expert}): rc={rc}"
            );
        }
        let ptr = std::ptr::NonNull::new(raw)
            .ok_or_else(|| anyhow!("dsv41_staging_create_shared returned null"))?;
        Ok(Self { ptr })
    }
}

/// Pinned host memory allocated with `cudaHostAllocMapped` so Blackwell SMs can
/// read cold Tier-1 experts directly over PCIe 5.0 via UVA without staging
/// rings or per-layer host syncs.
pub struct MappedPinnedBuf {
    host_ptr: *mut u8,
    dev_addr: u64,
    bytes: usize,
}

unsafe impl Send for MappedPinnedBuf {}
unsafe impl Sync for MappedPinnedBuf {}

impl MappedPinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                host_ptr: std::ptr::null_mut(),
                dev_addr: 0,
                bytes: 0,
            });
        }
        let mut host_raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut dev_raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::dsv41_malloc_mapped_pinned(&mut host_raw, &mut dev_raw, bytes) };
        if rc != 0 || host_raw.is_null() || dev_raw.is_null() {
            bail!("dsv41_malloc_mapped_pinned failed (rc={rc}, bytes={bytes})");
        }
        Ok(Self {
            host_ptr: host_raw as *mut u8,
            dev_addr: dev_raw as u64,
            bytes,
        })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.bytes) }
        }
    }

    pub fn device_addr(&self) -> u64 {
        self.dev_addr
    }
}

impl Drop for MappedPinnedBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe { ffi::dsv41_free_pinned(self.host_ptr as *mut std::ffi::c_void) };
        }
    }
}

// ---------------------------------------------------------------------------
// Layer tensor-name resolution (pure, 1:1 with Basalt / packer names)
// ---------------------------------------------------------------------------

/// Every dense tensor name for one layer, derived from geometry ownership.
/// Names match Basalt `src/models/deepseek41/*.cpp` and the packer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dsv41LayerTensorNames {
    pub layer: usize,
    pub attn_norm: String,
    pub ffn_norm: String,
    pub hc_attn_fn: String,
    pub hc_attn_scale: String,
    pub hc_attn_base: String,
    pub hc_ffn_fn: String,
    pub hc_ffn_scale: String,
    pub hc_ffn_base: String,
    pub attn_q_a: String,
    pub attn_q_a_norm: String,
    pub attn_q_b: String,
    pub attn_kv: String,
    /// Basalt / GGUF name: `attn_kv_a_norm.weight`.
    pub attn_kv_norm: String,
    pub attn_sinks: String,
    pub attn_output_a: String,
    pub attn_output_b: String,
    pub compressor_kv: Option<String>,
    pub compressor_gate: Option<String>,
    pub compressor_norm: Option<String>,
    pub indexer_attn_q_b: Option<String>,
    pub indexer_attn_k: Option<String>,
    pub indexer_k_norm: Option<String>,
    pub indexer_proj: Option<String>,
    pub engram_kv: Option<String>,
    pub engram_gate: Option<String>,
    pub ffn_gate_shexp: String,
    pub ffn_up_shexp: String,
    pub ffn_down_shexp: String,
    pub ffn_gate_inp: String,
    /// Basalt / GGUF name: `exp_probs_b.bias`.
    pub exp_probs_b: String,
}

impl Dsv41LayerTensorNames {
    pub fn for_layer(geom: &DeepSeek41ModelGeometry, layer: usize) -> Result<Self> {
        if layer >= geom.n_layers {
            bail!("layer {layer} out of range for n_layers {}", geom.n_layers);
        }
        let p = format!("blk.{layer}.");
        let owns_cache = geom.owns_cache(layer);
        let ratio = geom.compress_ratio(layer);
        let index_mode = geom.index_mode(layer);
        let has_indexer_query = index_mode != IndexMode::None;
        let has_engram = geom.engram_slot(layer).is_some();

        Ok(Self {
            layer,
            attn_norm: format!("{p}attn_norm.weight"),
            ffn_norm: format!("{p}ffn_norm.weight"),
            hc_attn_fn: format!("{p}hc_attn_fn.weight"),
            hc_attn_scale: format!("{p}hc_attn_scale.weight"),
            hc_attn_base: format!("{p}hc_attn_base.weight"),
            hc_ffn_fn: format!("{p}hc_ffn_fn.weight"),
            hc_ffn_scale: format!("{p}hc_ffn_scale.weight"),
            hc_ffn_base: format!("{p}hc_ffn_base.weight"),
            attn_q_a: format!("{p}attn_q_a.weight"),
            attn_q_a_norm: format!("{p}attn_q_a_norm.weight"),
            attn_q_b: format!("{p}attn_q_b.weight"),
            attn_kv: format!("{p}attn_kv.weight"),
            attn_kv_norm: format!("{p}attn_kv_a_norm.weight"),
            attn_sinks: format!("{p}attn_sinks.weight"),
            attn_output_a: format!("{p}attn_output_a.weight"),
            attn_output_b: format!("{p}attn_output_b.weight"),
            compressor_kv: owns_cache.then(|| format!("{p}attn_compressor_kv.weight")),
            compressor_gate: (owns_cache && ratio == 2)
                .then(|| format!("{p}attn_compressor_gate.weight")),
            compressor_norm: owns_cache.then(|| format!("{p}attn_compressor_norm.weight")),
            indexer_attn_q_b: has_indexer_query.then(|| format!("{p}indexer.attn_q_b.weight")),
            // Index keys are produced by the four KV-source layers only; the
            // later indexer passes (24/28/32/36) score layer 20's key cache.
            indexer_attn_k: owns_cache.then(|| format!("{p}indexer.attn_k.weight")),
            indexer_k_norm: owns_cache.then(|| format!("{p}indexer.k_norm.weight")),
            indexer_proj: has_indexer_query.then(|| format!("{p}indexer.proj.weight")),
            engram_kv: has_engram.then(|| format!("{p}engram_kv.weight")),
            engram_gate: has_engram.then(|| format!("{p}engram_gate.weight")),
            ffn_gate_shexp: format!("{p}ffn_gate_shexp.weight"),
            ffn_up_shexp: format!("{p}ffn_up_shexp.weight"),
            ffn_down_shexp: format!("{p}ffn_down_shexp.weight"),
            ffn_gate_inp: format!("{p}ffn_gate_inp.weight"),
            exp_probs_b: format!("{p}exp_probs_b.bias"),
        })
    }
}

// ---------------------------------------------------------------------------
// Hybrid pack detection and expert pack summary (pure helpers)
// ---------------------------------------------------------------------------

/// Parse `meta.hybrid.hot_experts` (list of per-layer hot expert id lists)
/// into dense `[layer][expert]` membership masks. Returns `Ok(None)` when the
/// meta has no hybrid section or no `hot_experts` field.
pub fn hybrid_hot_mask_from_meta(
    meta: &Value,
    n_layers: usize,
    n_expert: usize,
) -> Result<Option<Vec<Vec<bool>>>> {
    let Some(hybrid) = meta.get("hybrid") else {
        return Ok(None);
    };
    if !hybrid.is_object() {
        bail!("meta.hybrid is not an object");
    }
    if let Some(enabled) = hybrid.get("enabled").and_then(|v| v.as_bool()) {
        if !enabled {
            return Ok(None);
        }
    }
    let Some(raw) = hybrid.get("hot_experts") else {
        return Ok(None);
    };
    let mut masks = vec![vec![false; n_expert]; n_layers];
    if let Some(arr) = raw.as_array() {
        if arr.len() != n_layers {
            bail!(
                "meta.hybrid.hot_experts has {} layers, expected {n_layers}",
                arr.len()
            );
        }
        for (l, layer_val) in arr.iter().enumerate() {
            let ids = layer_val
                .as_array()
                .ok_or_else(|| anyhow!("meta.hybrid.hot_experts[{l}] is not an array"))?;
            for id_val in ids {
                let id = id_val.as_u64().ok_or_else(|| {
                    anyhow!("meta.hybrid.hot_experts[{l}] contains a non-integer id")
                })? as usize;
                if id >= n_expert {
                    bail!("meta.hybrid.hot_experts[{l}] expert id {id} >= n_expert {n_expert}");
                }
                if masks[l][id] {
                    bail!("meta.hybrid.hot_experts[{l}] repeats expert id {id}");
                }
                masks[l][id] = true;
            }
        }
    } else if let Some(obj) = raw.as_object() {
        for (k, layer_val) in obj {
            let l: usize = k
                .parse()
                .map_err(|_| anyhow!("meta.hybrid.hot_experts key '{k}' is not a layer index"))?;
            if l >= n_layers {
                bail!("meta.hybrid.hot_experts layer {l} out of range");
            }
            let ids = layer_val
                .as_array()
                .ok_or_else(|| anyhow!("meta.hybrid.hot_experts[{l}] is not an array"))?;
            for id_val in ids {
                let id = id_val.as_u64().ok_or_else(|| {
                    anyhow!("meta.hybrid.hot_experts[{l}] contains a non-integer id")
                })? as usize;
                if id >= n_expert {
                    bail!("meta.hybrid.hot_experts[{l}] expert id {id} >= n_expert {n_expert}");
                }
                masks[l][id] = true;
            }
        }
    } else {
        bail!("meta.hybrid.hot_experts is neither an array nor an object");
    }
    Ok(Some(masks))
}

/// Infer a per-layer hot mask for a hybrid layer without meta: the largest
/// blob (highest precision) experts are hot, the rest are cold.
pub fn infer_hybrid_hot_mask(descs: &[ExpertBlobDesc]) -> Vec<bool> {
    let max_blob = descs.iter().map(|d| d.blob_bytes).max().unwrap_or(0);
    descs.iter().map(|d| d.blob_bytes == max_blob).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dsv41ExpertPackSummary {
    pub hybrid: bool,
    pub hot_quant: ExpertQuant,
    pub cold_quant: ExpertQuant,
    pub hot_type_experts: usize,
    pub cold_type_experts: usize,
    /// Present iff `hybrid` is true.
    pub hybrid_hot_masks: Option<Vec<Vec<bool>>>,
}

fn expert_quant_from_type_id(type_id: i32) -> Option<ExpertQuant> {
    Some(match type_id {
        19 => ExpertQuant::Iq1S,
        29 => ExpertQuant::Iq1M,
        16 => ExpertQuant::Iq2Xxs,
        17 => ExpertQuant::Iq2Xs,
        22 => ExpertQuant::Iq2S,
        10 => ExpertQuant::Q2K,
        11 => ExpertQuant::Q3K,
        _ => return None,
    })
}

fn dominant_quant(
    counts: &std::collections::BTreeMap<i32, usize>,
    what: &str,
) -> Result<ExpertQuant> {
    let (&type_id, &count) = counts
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .ok_or_else(|| anyhow!("{what}: no expert role types found"))?;
    let q = expert_quant_from_type_id(type_id).ok_or_else(|| {
        anyhow!(
            "{what}: dominant expert quant type id {type_id} is not supported by the DSv4.1 MoE kernels"
        )
    })?;
    let _ = count;
    Ok(q)
}

/// Detect whether the pack's experts are per-expert hybrid (v8) by comparing
/// each expert descriptor against expert 0 of its layer.
pub fn detect_hybrid_pack(pack: &BasaltContainer, geom: &DeepSeek41ModelGeometry) -> Result<bool> {
    for l in 0..geom.n_layers {
        let first = pack
            .expert_descriptor(l, 0)
            .ok_or_else(|| anyhow!("missing expert descriptor ({l}, 0)"))?;
        for e in 1..geom.n_expert {
            let d = pack
                .expert_descriptor(l, e)
                .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))?;
            if d.blob_bytes != first.blob_bytes
                || d.gate_type != first.gate_type
                || d.up_type != first.up_type
                || d.down_type != first.down_type
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Summarize the pack's expert quant types for tier planning. `hybrid_masks`
/// (from `meta.hybrid.hot_experts`) overrides per-layer membership when given;
/// otherwise hybrid layers are inferred from blob sizes.
pub fn summarize_expert_pack(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
    hybrid_masks: Option<&[Vec<bool>]>,
) -> Result<Dsv41ExpertPackSummary> {
    let hybrid = detect_hybrid_pack(pack, geom)?;
    if let Some(masks) = hybrid_masks {
        if masks.len() != geom.n_layers {
            bail!(
                "hybrid hot masks have {} layers, expected {}",
                masks.len(),
                geom.n_layers
            );
        }
        for (l, m) in masks.iter().enumerate() {
            if m.len() != geom.n_expert {
                bail!(
                    "hybrid hot mask layer {l} has {} entries, expected {}",
                    m.len(),
                    geom.n_expert
                );
            }
        }
    }

    if !hybrid {
        let mut counts = std::collections::BTreeMap::<i32, usize>::new();
        let mut total = 0usize;
        for l in 0..geom.n_layers {
            for e in 0..geom.n_expert {
                let d = pack
                    .expert_descriptor(l, e)
                    .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))?;
                for ty in [d.gate_type, d.up_type, d.down_type] {
                    if expert_quant_from_type_id(ty).is_none() {
                        bail!(
                            "expert ({l}, {e}) uses quant type id {ty}, unsupported by the DSv4.1 MoE kernels"
                        );
                    }
                    *counts.entry(ty).or_insert(0) += 1;
                }
                total += 1;
            }
        }
        let q = dominant_quant(&counts, "uniform expert pack")?;
        return Ok(Dsv41ExpertPackSummary {
            hybrid: false,
            hot_quant: q,
            cold_quant: q,
            hot_type_experts: total,
            cold_type_experts: total,
            hybrid_hot_masks: None,
        });
    }

    // Hybrid v8 pack: resolve per-layer hot membership.
    let mut masks = vec![vec![false; geom.n_expert]; geom.n_layers];
    for l in 0..geom.n_layers {
        let descs: Vec<ExpertBlobDesc> = (0..geom.n_expert)
            .map(|e| {
                pack.expert_descriptor(l, e)
                    .copied()
                    .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))
            })
            .collect::<Result<Vec<_>>>()?;
        let layer_mask = match hybrid_masks {
            Some(m) => m[l].clone(),
            None => infer_hybrid_hot_mask(&descs),
        };
        masks[l] = layer_mask;
    }

    let mut hot_counts = std::collections::BTreeMap::<i32, usize>::new();
    let mut cold_counts = std::collections::BTreeMap::<i32, usize>::new();
    let mut hot_experts = 0usize;
    let mut cold_experts = 0usize;
    for l in 0..geom.n_layers {
        for e in 0..geom.n_expert {
            let d = pack
                .expert_descriptor(l, e)
                .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))?;
            let bucket = if masks[l][e] {
                hot_experts += 1;
                &mut hot_counts
            } else {
                cold_experts += 1;
                &mut cold_counts
            };
            for ty in [d.gate_type, d.up_type, d.down_type] {
                if expert_quant_from_type_id(ty).is_none() {
                    bail!(
                        "expert ({l}, {e}) uses quant type id {ty}, unsupported by the DSv4.1 MoE kernels"
                    );
                }
                *bucket.entry(ty).or_insert(0) += 1;
            }
        }
    }
    if hot_experts == 0 {
        bail!("hybrid pack has no hot experts; refusing to place all experts in pinned RAM");
    }
    let hot_quant = dominant_quant(&hot_counts, "hybrid hot experts")?;
    let cold_quant = if cold_experts == 0 {
        hot_quant
    } else {
        dominant_quant(&cold_counts, "hybrid cold experts")?
    };
    Ok(Dsv41ExpertPackSummary {
        hybrid: true,
        hot_quant,
        cold_quant,
        hot_type_experts: hot_experts,
        cold_type_experts: cold_experts,
        hybrid_hot_masks: Some(masks),
    })
}

fn read_hybrid_masks_from_pack(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
) -> Result<Option<Vec<Vec<bool>>>> {
    let raw = pack
        .read_section("meta")
        .context("reading meta section for hybrid hot_experts")?;
    let meta: Value = serde_json::from_slice(&raw).context("parsing meta JSON")?;
    hybrid_hot_mask_from_meta(&meta, geom.n_layers, geom.n_expert)
}

// ---------------------------------------------------------------------------
// Weight config
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Dsv41WeightsConfig {
    /// Per-session context length in tokens. `0` selects
    /// `min(geometry.context_length, 131072)` (the 16-slot @ 128K default).
    pub context_len: usize,
    /// Concurrent session slots. `0` selects the context-based default
    /// (16 at <=128K, 8 at <=256K, 4 at <=512K, 2 above).
    pub max_slots: usize,
    /// Per-layer expert staging ring bytes (default 64 MiB; 32 MiB still holds
    /// 3-4 slots and saves 1.25 GiB of VRAM).
    pub ring_bytes_per_layer: u64,
    /// Live-VRAM headroom kept free beyond measured fixed weights, staging
    /// rings and the scratch budget (default 4 GiB; the server maps
    /// `BARBATOS_DSV41_VRAM_RESERVE_MIB` into this field).
    pub vram_reserve_bytes: u64,
    /// Optional hard cap on hot experts per layer (`BARBATOS_DSV41_MAX_HOT_PER_LAYER`).
    pub max_hot_per_layer: Option<usize>,
    pub kv_format: Dsv41KvFormat,
    /// Optional routing-frequency profile for hot-expert ranking.
    pub profile: Option<ExpertProfile>,
    /// Upload `token_embd.weight` to VRAM instead of keeping it file-backed.
    pub embed_token_in_vram: bool,
    pub engram_sector_bytes: usize,
    pub engram_prefer_direct: bool,
    pub engram_workers_per_layer: usize,
    pub engram_bounce_slots: usize,
    /// Require the Engram prefetcher when the pack has Engram layers.
    pub require_engram: bool,
    pub zipf_exponent: f64,
    /// Rung-1 zero-sync expert-grouped MoE with UVA mapped pinned cold experts
    /// (zero staging rings, zero per-layer host syncs).
    pub zero_copy_grouped: bool,
    /// Optional path to the Top-32 NVFP4 DSpark sidecar (`BARBATOS_DSV41_DSPARK`).
    /// `None` = DSpark off.
    pub dspark_sidecar_path: Option<PathBuf>,
    /// Rung-6 native Blackwell NVFP4 dense layers (opt-in via
    /// `BARBATOS_DSV41_NVFP4_DENSE=1`). Converts the large dense families
    /// to 64-value / 36-byte NVFP4 blocks, freeing ~3.3 GiB VRAM and halving
    /// dense weight reads per solo token. Default OFF until live A/B.
    pub nvfp4_dense: bool,
}

impl Default for Dsv41WeightsConfig {
    fn default() -> Self {
        Self {
            context_len: 0,
            max_slots: 0,
            ring_bytes_per_layer: DEFAULT_RING_BYTES,
            vram_reserve_bytes: DSV41_DEFAULT_VRAM_RESERVE_BYTES,
            max_hot_per_layer: None,
            kv_format: Dsv41KvFormat::Fp8,
            profile: None,
            embed_token_in_vram: false,
            engram_sector_bytes: 512,
            engram_prefer_direct: true,
            engram_workers_per_layer: 2,
            engram_bounce_slots: 4,
            require_engram: true,
            zipf_exponent: 1.0,
            zero_copy_grouped: false,
            dspark_sidecar_path: None,
            nvfp4_dense: false,
        }
    }
}

impl Dsv41WeightsConfig {
    /// Configure for `context_len` with the default slot count for that context.
    pub fn for_context(context_len: usize) -> Self {
        Self {
            context_len,
            ..Self::default()
        }
    }

    pub fn with_max_slots(mut self, max_slots: usize) -> Self {
        self.max_slots = max_slots;
        self
    }

    pub fn with_ring_bytes(mut self, ring_bytes_per_layer: u64) -> Self {
        self.ring_bytes_per_layer = ring_bytes_per_layer;
        self
    }

    pub fn with_vram_reserve_bytes(mut self, vram_reserve_bytes: u64) -> Self {
        self.vram_reserve_bytes = vram_reserve_bytes;
        self
    }

    pub fn with_max_hot_per_layer(mut self, max_hot_per_layer: Option<usize>) -> Self {
        self.max_hot_per_layer = max_hot_per_layer;
        self
    }

    pub fn with_profile(mut self, profile: ExpertProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    pub fn with_dspark_path(mut self, path: Option<PathBuf>) -> Self {
        self.dspark_sidecar_path = path;
        self
    }

    /// Resolve auto fields and validate against the model geometry.
    pub fn resolve(&self, geom: &DeepSeek41ModelGeometry) -> Result<Self> {
        let mut c = self.clone();
        if c.context_len == 0 {
            c.context_len = geom.context_length.min(DEFAULT_AUTO_CONTEXT_LEN);
        }
        if c.context_len == 0 {
            bail!("DeepSeek-V4.1 weights config: context_len resolved to 0");
        }
        if c.context_len > geom.context_length {
            bail!(
                "DeepSeek-V4.1 weights config: context_len {} exceeds geometry.context_length {}",
                c.context_len,
                geom.context_length
            );
        }
        if c.max_slots == 0 {
            c.max_slots = default_max_slots_for_context(c.context_len);
        }
        if c.max_slots == 0 || c.max_slots > MAX_SLOTS_LIMIT {
            bail!(
                "DeepSeek-V4.1 weights config: max_slots {} out of 1..={MAX_SLOTS_LIMIT}",
                c.max_slots
            );
        }
        if c.ring_bytes_per_layer == 0 {
            c.ring_bytes_per_layer = DEFAULT_RING_BYTES;
        }
        if !(c.zipf_exponent.is_finite() && c.zipf_exponent > 0.0) {
            bail!(
                "DeepSeek-V4.1 weights config: zipf_exponent {} must be finite and > 0",
                c.zipf_exponent
            );
        }
        if c.engram_sector_bytes != 512 && c.engram_sector_bytes != 4096 {
            bail!(
                "DeepSeek-V4.1 weights config: engram_sector_bytes {} must be 512 or 4096",
                c.engram_sector_bytes
            );
        }
        if c.engram_workers_per_layer == 0 || c.engram_workers_per_layer > 8 {
            bail!(
                "DeepSeek-V4.1 weights config: engram_workers_per_layer {} out of 1..=8",
                c.engram_workers_per_layer
            );
        }
        if c.engram_bounce_slots == 0 || c.engram_bounce_slots > 64 {
            bail!(
                "DeepSeek-V4.1 weights config: engram_bounce_slots {} out of 1..=64",
                c.engram_bounce_slots
            );
        }
        Ok(c)
    }
}

// ---------------------------------------------------------------------------
// Dense tensor upload helpers
// ---------------------------------------------------------------------------

fn read_tensor_raw(pack: &BasaltContainer, name: &str) -> Result<(Vec<u8>, i32)> {
    let spec = pack
        .tensor_meta(name)
        .ok_or_else(|| anyhow!("missing DeepSeek-V4.1 tensor '{name}'"))?;
    let bytes = usize::try_from(spec.bytes)
        .map_err(|_| anyhow!("tensor '{name}' byte size {} exceeds usize", spec.bytes))?;
    let mut raw = vec![0u8; bytes];
    pack.read_tensor_into(name, &mut raw)
        .with_context(|| format!("reading tensor '{name}'"))?;
    Ok((raw, spec.type_id))
}

/// Exact BF16 -> F32 widening (bit shift, no rounding).
pub fn widen_bf16_to_f32_bytes(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() % 2 != 0 {
        bail!("BF16 byte length {} is not even", raw.len());
    }
    let mut out = Vec::with_capacity(raw.len() * 2);
    for c in raw.chunks_exact(2) {
        let u = u16::from_le_bytes([c[0], c[1]]);
        let f = f32::from_bits((u as u32) << 16);
        out.extend_from_slice(&f.to_le_bytes());
    }
    Ok(out)
}

/// GGML Q5_K block geometry (256 values in 176 bytes).
pub const Q5_K_BLOCK_VALUES: usize = 256;
pub const Q5_K_BLOCK_BYTES: usize = 176;

/// IEEE-754 binary32 -> binary16 conversion with exact round-to-nearest-even.
pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let sig = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let q = sig >> shift;
        let rounded = q + u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | (rounded as u16);
    }
    let q = mant >> 13;
    let rem = mant & 0x1fff;
    let m = q + u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    if m >= 0x0400 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (m as u16)
}

/// Unpack the 6-bit scale and min for Q5_K sub-block `j` from the 12-byte
/// `scales` array (ggml `get_scale_min_k4`).
#[inline]
pub fn q5_k_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    debug_assert!(j < 8 && q.len() >= 12);
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize one 176-byte Q5_K super-block into 256 f32 values, matching
/// ggml `dequantize_row_q5_K` bit-for-bit.
pub fn dequantize_q5_k_block(block: &[u8], out: &mut [f32; Q5_K_BLOCK_VALUES]) -> Result<()> {
    if block.len() != Q5_K_BLOCK_BYTES {
        bail!("Q5_K block length {} != {Q5_K_BLOCK_BYTES}", block.len());
    }
    let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qh = &block[16..48];
    let ql = &block[48..176];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    let mut o = 0usize;
    for j in 0..4usize {
        let ql_j = &ql[j * 32..(j + 1) * 32];
        let (sc, m) = q5_k_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * m as f32;
        let (sc, m) = q5_k_scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = dmin * m as f32;
        for l in 0..32 {
            let q = (ql_j[l] & 0xF) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            out[o] = d1 * q - m1;
            o += 1;
        }
        for l in 0..32 {
            let q = (ql_j[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            out[o] = d2 * q - m2;
            o += 1;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    Ok(())
}

/// Dequantize a contiguous Q5_K tensor into f32 values.
pub fn dequantize_q5_k(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % Q5_K_BLOCK_BYTES != 0 {
        bail!(
            "Q5_K byte length {} is not a multiple of {Q5_K_BLOCK_BYTES}",
            raw.len()
        );
    }
    let nb = raw.len() / Q5_K_BLOCK_BYTES;
    let mut out = vec![0.0f32; nb * Q5_K_BLOCK_VALUES];
    for i in 0..nb {
        let block = &raw[i * Q5_K_BLOCK_BYTES..(i + 1) * Q5_K_BLOCK_BYTES];
        let dst: &mut [f32; Q5_K_BLOCK_VALUES] = (&mut out
            [i * Q5_K_BLOCK_VALUES..(i + 1) * Q5_K_BLOCK_VALUES])
            .try_into()
            .expect("Q5_K block slice length");
        dequantize_q5_k_block(block, dst)?;
    }
    Ok(out)
}

/// Dequantize a contiguous Q8_0 tensor (34-byte blocks of 32 values) to f32.
pub fn dequantize_q8_0(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % 34 != 0 {
        bail!("Q8_0 byte length {} is not a multiple of 34", raw.len());
    }
    let nb = raw.len() / 34;
    let mut out = Vec::with_capacity(nb * 32);
    for i in 0..nb {
        let b = &raw[i * 34..(i + 1) * 34];
        let d = fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for &q in &b[2..34] {
            out.push(d * (q as i8) as f32);
        }
    }
    Ok(out)
}

/// Decode a dense GGUF tensor of type F32 (0), F16 (1), Q8_0 (8), Q5_K (13),
/// or BF16 (30) into flat row-major f32 values.
pub fn dequantize_dense_to_f32(raw: &[u8], type_id: i32) -> Result<Vec<f32>> {
    match type_id {
        0 => {
            if raw.len() % 4 != 0 {
                bail!("F32 byte length {} is not a multiple of 4", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            Ok(out)
        }
        1 => {
            if raw.len() % 2 != 0 {
                bail!("F16 byte length {} is not even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                out.push(fp16_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
            Ok(out)
        }
        8 => dequantize_q8_0(raw),
        13 => dequantize_q5_k(raw),
        30 => {
            if raw.len() % 2 != 0 {
                bail!("BF16 byte length {} is not even", raw.len());
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let u = u16::from_le_bytes([c[0], c[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        other => bail!(
            "unsupported dense GGUF type_id {other}; expected F32 (0), F16 (1), Q8_0 (8), Q5_K (13), or BF16 (30)"
        ),
    }
}

/// Round-to-nearest-even f32 -> BF16 little-endian bytes.
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = v.to_bits();
        let u = if bits & 0x7fff_ffff > 0x7f80_0000 {
            // Preserve NaN payload as a quiet BF16 NaN.
            ((bits >> 16) as u16) | 0x0040
        } else {
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff + lsb);
            (rounded >> 16) as u16
        };
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

/// Quantize a row-major `[rows, cols]` f32 matrix into the Q8_0 SoA layout
/// consumed by Barbatos dense GEMM kernels: `[out_dim * in_dim]` int8 codes
/// followed by `[out_dim * (in_dim / 32)]` fp16 block scales.
pub fn f32_to_q8_0_soa(vals: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>> {
    if cols == 0 || cols % 32 != 0 {
        bail!("Q8_0 SoA cols={cols} must be a positive multiple of 32");
    }
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("Q8_0 SoA element count overflow ({rows}x{cols})"))?;
    if vals.len() != elems {
        bail!(
            "Q8_0 SoA input len {} != rows*cols {elems} ({rows}x{cols})",
            vals.len()
        );
    }
    let blocks_per_row = cols / 32;
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| anyhow!("Q8_0 SoA block count overflow ({rows}x{blocks_per_row})"))?;
    let qs_total = total_blocks
        .checked_mul(32)
        .ok_or_else(|| anyhow!("Q8_0 SoA qs size overflow"))?;
    let ds_total = total_blocks
        .checked_mul(2)
        .ok_or_else(|| anyhow!("Q8_0 SoA ds size overflow"))?;
    let mut soa = vec![0u8; qs_total + ds_total];
    let (qs_all, ds_all) = soa.split_at_mut(qs_total);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let blk = &row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in blk {
                if !v.is_finite() {
                    bail!("Q8_0 SoA input contains NaN/Inf at row {r} block {b}");
                }
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let d16 = f32_to_f16_bits(d).to_le_bytes();
            let bi = r * blocks_per_row + b;
            ds_all[bi * 2] = d16[0];
            ds_all[bi * 2 + 1] = d16[1];
            let qout = &mut qs_all[bi * 32..(bi + 1) * 32];
            for j in 0..32 {
                let q = (blk[j] * inv).round().clamp(-127.0, 127.0) as i8;
                qout[j] = q as u8;
            }
        }
    }
    Ok(soa)
}

fn read_dense_f32(
    pack: &BasaltContainer,
    name: &str,
    expected_elems: usize,
    what: &str,
) -> Result<Vec<f32>> {
    let (raw, type_id) = read_tensor_raw(pack, name)?;
    let vals = dequantize_dense_to_f32(&raw, type_id)
        .with_context(|| format!("dequantizing {what} tensor '{name}' (type_id {type_id})"))?;
    if vals.len() != expected_elems {
        bail!(
            "{what} tensor '{name}' has {} values, expected {expected_elems} (type_id {type_id})",
            vals.len()
        );
    }
    Ok(vals)
}

fn upload_dense_f32(
    pack: &BasaltContainer,
    name: &str,
    expected_elems: usize,
    stream: &CudaStream,
    what: &str,
) -> Result<(DeviceBuf, usize)> {
    let vals = read_dense_f32(pack, name, expected_elems, what)?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in &vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let len = bytes.len();
    let dev = upload_bytes(&bytes, stream, &format!("{what} tensor '{name}'"))?;
    Ok((dev, len))
}

fn upload_dense_bf16(
    pack: &BasaltContainer,
    name: &str,
    expected_elems: usize,
    stream: &CudaStream,
    what: &str,
) -> Result<(DeviceBuf, usize)> {
    let vals = read_dense_f32(pack, name, expected_elems, what)?;
    let bytes = f32_to_bf16_bytes(&vals);
    let len = bytes.len();
    let dev = upload_bytes(&bytes, stream, &format!("{what} tensor '{name}'"))?;
    Ok((dev, len))
}

fn upload_dense_q8_0_soa(
    pack: &BasaltContainer,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
    what: &str,
) -> Result<(DeviceBuf, usize)> {
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("{what} tensor '{name}' element count overflow ({rows}x{cols})"))?;
    let vals = read_dense_f32(pack, name, elems, what)?;
    let soa = f32_to_q8_0_soa(&vals, rows, cols).with_context(|| {
        format!("quantizing {what} tensor '{name}' to Q8_0 SoA ({rows}x{cols})")
    })?;
    let len = soa.len();
    let dev = upload_bytes(&soa, stream, &format!("{what} tensor '{name}'"))?;
    Ok((dev, len))
}

/// DSpark drafts through the LM head with the Q8_0 SoA GEMM
/// (`barbatos_q8_0_soa_gemm_preq_f32`), so `output.weight` may only be uploaded
/// as NVFP4 when no DSpark sidecar is loaded. The other seven dense families
/// stay NVFP4 regardless, returning ~3.25 GiB to hot experts.
#[inline]
pub(crate) fn output_head_nvfp4_enabled(nvfp4_dense: bool, dspark_loaded: bool) -> bool {
    nvfp4_dense && !dspark_loaded
}

fn upload_dense_nvfp4(
    pack: &BasaltContainer,
    name: &str,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
    what: &str,
) -> Result<(DeviceBuf, usize, f32)> {
    let elems = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("{what} tensor '{name}' element count overflow ({rows}x{cols})"))?;
    let vals = read_dense_f32(pack, name, elems, what)?;
    let (packed, gscale) = super::nvfp4_dense::f32_to_nvfp4_blocks(&vals, rows, cols)
        .with_context(|| format!("quantizing {what} tensor '{name}' to NVFP4 ({rows}x{cols})"))?;
    let len = packed.len();
    let dev = upload_bytes(&packed, stream, &format!("{what} tensor '{name}'"))?;
    Ok((dev, len, gscale))
}

fn upload_descriptors_dev(
    descs: &[ffi::Dsv41ExpertDesc],
    stream: &CudaStream,
    layer: usize,
) -> Result<DeviceBuf> {
    // SAFETY: Dsv41ExpertDesc is repr(C) and has no padding beyond its 40-byte
    // size; the slice is live across the synchronous upload.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            descs.as_ptr() as *const u8,
            descs.len() * size_of::<ffi::Dsv41ExpertDesc>(),
        )
    };
    upload_bytes(bytes, stream, &format!("layer {layer} expert descriptors"))
}

// ---------------------------------------------------------------------------
// Layer weights
// ---------------------------------------------------------------------------

/// All weights for one DeepSeek-V4.1 layer, including its routed-expert
/// placement and per-layer staging ring.
pub struct Dsv41LayerWeights {
    pub layer: usize,

    // ---- mHC (F32, widened from BF16 if needed) ----
    pub hc_attn_fn: DeviceBuf,
    pub hc_attn_scale: DeviceBuf,
    pub hc_attn_base: DeviceBuf,
    pub hc_ffn_fn: DeviceBuf,
    pub hc_ffn_scale: DeviceBuf,
    pub hc_ffn_base: DeviceBuf,

    // ---- norms ----
    pub attn_norm: DeviceBuf,
    pub ffn_norm: DeviceBuf,

    // ---- attention ----
    pub attn_q_a: DeviceBuf,
    pub attn_q_a_norm: DeviceBuf,
    pub attn_q_b: DeviceBuf,
    pub attn_kv: DeviceBuf,
    /// `blk.{l}.attn_kv_a_norm.weight`.
    pub kv_norm: DeviceBuf,
    pub attn_sinks: DeviceBuf,
    pub attn_output_a: DeviceBuf,
    pub attn_output_b: DeviceBuf,
    pub attn_q_a_type: i32,
    pub attn_q_b_type: i32,
    pub attn_kv_type: i32,
    pub attn_output_a_type: i32,
    pub attn_output_b_type: i32,
    /// NVFP4 global scales when `*_type == 40` (0.0 for other layouts).
    pub attn_q_b_gscale: f32,
    pub attn_output_a_gscale: f32,
    pub attn_output_b_gscale: f32,

    // ---- optional KV-source compressor (layers 2, 8, 14, 20) ----
    pub attn_compressor_kv: Option<DeviceBuf>,
    /// Ratio-2 layers only (2, 8, 14); layer 20 (ratio 1) has no gate.
    pub attn_compressor_gate: Option<DeviceBuf>,
    pub attn_compressor_norm: Option<DeviceBuf>,
    pub attn_compressor_kv_type: i32,
    pub attn_compressor_gate_type: i32,

    // ---- optional indexer (query on 8 layers, key on 4 KV-source layers) ----
    pub indexer_attn_q_b: Option<DeviceBuf>,
    pub indexer_attn_k: Option<DeviceBuf>,
    pub indexer_k_norm: Option<DeviceBuf>,
    pub indexer_proj: Option<DeviceBuf>,
    pub indexer_attn_q_b_type: i32,
    pub indexer_attn_k_type: i32,
    pub indexer_proj_type: i32,

    // ---- optional Engram (layers 1 and 14) ----
    pub engram_kv: Option<DeviceBuf>,
    pub engram_gate: Option<DeviceBuf>,
    pub engram_kv_type: i32,
    pub engram_kv_gscale: f32,

    // ---- shared expert ----
    pub ffn_gate_shexp: DeviceBuf,
    pub ffn_up_shexp: DeviceBuf,
    pub ffn_down_shexp: DeviceBuf,
    pub ffn_gate_shexp_type: i32,
    pub ffn_up_shexp_type: i32,
    pub ffn_down_shexp_type: i32,
    pub ffn_gate_shexp_gscale: f32,
    pub ffn_up_shexp_gscale: f32,
    pub ffn_down_shexp_gscale: f32,

    // ---- router (F32; gate widened from BF16 if needed) ----
    pub ffn_gate_inp: DeviceBuf,
    pub exp_probs_b: DeviceBuf,

    // ---- routed experts ----
    /// Contiguous hot (tier 0) expert blobs in VRAM.
    pub experts_vram: DeviceBuf,
    /// Contiguous cold (tier 1) expert blobs in pinned host RAM (staged mode).
    pub experts_ram: Option<PinnedBuf>,
    /// Contiguous cold (tier 1) expert blobs in UVA-mapped pinned host RAM (zero-copy grouped mode).
    pub experts_ram_mapped: Option<MappedPinnedBuf>,
    /// Host mirror of the 384 descriptors (tier/types/pointers).
    pub descs_host: Vec<ffi::Dsv41ExpertDesc>,
    /// Device copy of `descs_host`, passed to `dsv41_moe_forward_tiered`.
    pub descs_dev: DeviceBuf,
    pub hot_count: usize,
    pub cold_count: usize,
    pub experts_vram_bytes: u64,
    pub experts_ram_bytes: u64,
    /// Per-layer staging context for tier-1 misses; `None` when all experts are hot.
    pub staging: Option<Dsv41StagingRing>,
    /// Raw pointer mirror of `staging.raw()` for the FFI call in `forward.rs`.
    pub staging_ctx: *mut ffi::Dsv41StagingCtx,
}

impl Dsv41LayerWeights {
    pub fn has_cold_experts(&self) -> bool {
        self.cold_count > 0
    }

    pub fn staging_ptr(&self) -> Option<*mut ffi::Dsv41StagingCtx> {
        self.staging.as_ref().map(|s| s.raw())
    }

    pub fn staging_ctx_or_null(&self) -> *mut ffi::Dsv41StagingCtx {
        self.staging_ctx
    }

    pub fn descs_dev_ptr(&self) -> *const ffi::Dsv41ExpertDesc {
        self.descs_dev.as_ptr() as *const ffi::Dsv41ExpertDesc
    }
}

fn upload_layer_dense(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
    layer: usize,
    names: &Dsv41LayerTensorNames,
    nvfp4_dense: bool,
    stream: &CudaStream,
) -> Result<(Dsv41LayerWeights, usize)> {
    let mut vram = 0usize;
    let mut take = |bytes: usize| {
        vram += bytes;
    };
    let h = geom.n_embd;
    let n_head = geom.n_head;
    let head_dim = geom.head_dim;
    let q_lora = geom.q_lora_rank;
    let o_lora = geom.o_lora_rank;
    let o_groups = geom.o_groups;
    let n_ff = geom.n_ff_exp;
    let n_expert = geom.n_expert;
    let idx_heads = geom.index_n_heads;
    let idx_dim = geom.index_head_dim;
    let hc_mult = geom.hc_mult;
    let engram_cols = geom.engram_n_cols();
    let engram_head_dim = geom.engram_head_dim;
    let hc_fn_elems = 24 * hc_mult * h;

    let (hc_attn_fn, b) =
        upload_dense_f32(pack, &names.hc_attn_fn, hc_fn_elems, stream, "hc_attn_fn")?;
    take(b);
    let (hc_attn_scale, b) =
        upload_dense_f32(pack, &names.hc_attn_scale, 3, stream, "hc_attn_scale")?;
    take(b);
    let (hc_attn_base, b) =
        upload_dense_f32(pack, &names.hc_attn_base, 24, stream, "hc_attn_base")?;
    take(b);
    let (hc_ffn_fn, b) =
        upload_dense_f32(pack, &names.hc_ffn_fn, hc_fn_elems, stream, "hc_ffn_fn")?;
    take(b);
    let (hc_ffn_scale, b) = upload_dense_f32(pack, &names.hc_ffn_scale, 3, stream, "hc_ffn_scale")?;
    take(b);
    let (hc_ffn_base, b) = upload_dense_f32(pack, &names.hc_ffn_base, 24, stream, "hc_ffn_base")?;
    take(b);

    let (attn_norm, b) = upload_dense_f32(pack, &names.attn_norm, h, stream, "attn_norm")?;
    take(b);
    let (ffn_norm, b) = upload_dense_f32(pack, &names.ffn_norm, h, stream, "ffn_norm")?;
    take(b);

    let (attn_q_a, b) =
        upload_dense_q8_0_soa(pack, &names.attn_q_a, q_lora, h, stream, "attn_q_a")?;
    take(b);
    let (attn_q_a_norm, b) =
        upload_dense_f32(pack, &names.attn_q_a_norm, q_lora, stream, "attn_q_a_norm")?;
    take(b);
    let (attn_q_b, b, attn_q_b_gscale, attn_q_b_type) = if nvfp4_dense {
        let (d, b, g) = upload_dense_nvfp4(
            pack,
            &names.attn_q_b,
            n_head * head_dim,
            q_lora,
            stream,
            "attn_q_b",
        )?;
        (d, b, g, 40)
    } else {
        let (d, b) = upload_dense_q8_0_soa(
            pack,
            &names.attn_q_b,
            n_head * head_dim,
            q_lora,
            stream,
            "attn_q_b",
        )?;
        (d, b, 0.0, 8)
    };
    take(b);
    let (attn_kv, b) = upload_dense_q8_0_soa(pack, &names.attn_kv, head_dim, h, stream, "attn_kv")?;
    take(b);
    let (kv_norm, b) = upload_dense_f32(pack, &names.attn_kv_norm, head_dim, stream, "kv_norm")?;
    take(b);
    let (attn_sinks, b) = upload_dense_f32(pack, &names.attn_sinks, n_head, stream, "attn_sinks")?;
    take(b);
    let (attn_output_a, b, attn_output_a_gscale, attn_output_a_type) = if nvfp4_dense {
        let (d, b, g) = upload_dense_nvfp4(
            pack,
            &names.attn_output_a,
            o_groups * o_lora,
            (n_head * head_dim) / o_groups,
            stream,
            "attn_output_a",
        )?;
        (d, b, g, 40)
    } else {
        let (d, b) = upload_dense_q8_0_soa(
            pack,
            &names.attn_output_a,
            o_groups * o_lora,
            (n_head * head_dim) / o_groups,
            stream,
            "attn_output_a",
        )?;
        (d, b, 0.0, 30)
    };
    take(b);
    let (attn_output_b, b, attn_output_b_gscale, attn_output_b_type) = if nvfp4_dense {
        let (d, b, g) = upload_dense_nvfp4(
            pack,
            &names.attn_output_b,
            h,
            o_groups * o_lora,
            stream,
            "attn_output_b",
        )?;
        (d, b, g, 40)
    } else {
        let (d, b) = upload_dense_q8_0_soa(
            pack,
            &names.attn_output_b,
            h,
            o_groups * o_lora,
            stream,
            "attn_output_b",
        )?;
        (d, b, 0.0, 30)
    };
    take(b);

    let (attn_compressor_kv, attn_compressor_norm, attn_compressor_gate, ckv_ty, cgate_ty) =
        match (&names.compressor_kv, &names.compressor_norm) {
            (Some(kv_name), Some(norm_name)) => {
                let (kv, b) = upload_dense_q8_0_soa(
                    pack,
                    kv_name,
                    head_dim,
                    h,
                    stream,
                    "attn_compressor_kv",
                )?;
                take(b);
                let (norm, b) =
                    upload_dense_f32(pack, norm_name, head_dim, stream, "attn_compressor_norm")?;
                take(b);
                let (gate, gate_ty) = match &names.compressor_gate {
                    Some(gate_name) => {
                        let (g, b) = upload_dense_q8_0_soa(
                            pack,
                            gate_name,
                            head_dim,
                            h,
                            stream,
                            "attn_compressor_gate",
                        )?;
                        take(b);
                        (Some(g), 8)
                    }
                    None => (None, 0),
                };
                (Some(kv), Some(norm), gate, 8, gate_ty)
            }
            (None, None) => (None, None, None, 0, 0),
            _ => bail!("layer {layer}: geometry declares inconsistent compressor tensor names"),
        };

    let (indexer_attn_q_b, indexer_attn_k, indexer_k_norm, indexer_proj, iqb_ty, ik_ty, ipj_ty) = {
        let (iqb, iqb_ty) = match &names.indexer_attn_q_b {
            Some(n) => {
                let (d, b) = upload_dense_q8_0_soa(
                    pack,
                    n,
                    idx_heads * idx_dim,
                    q_lora,
                    stream,
                    "indexer_attn_q_b",
                )?;
                take(b);
                (Some(d), 8)
            }
            None => (None, 0),
        };
        let (ik, ik_ty) = match &names.indexer_attn_k {
            Some(n) => {
                let (d, b) =
                    upload_dense_bf16(pack, n, idx_dim * head_dim, stream, "indexer_attn_k")?;
                take(b);
                (Some(d), 30)
            }
            None => (None, 0),
        };
        let ik_norm = match &names.indexer_k_norm {
            Some(n) => {
                let (d, b) = upload_dense_f32(pack, n, idx_dim, stream, "indexer_k_norm")?;
                take(b);
                Some(d)
            }
            None => None,
        };
        let (ipj, ipj_ty) = match &names.indexer_proj {
            Some(n) => {
                let (d, b) = upload_dense_q8_0_soa(pack, n, idx_heads, h, stream, "indexer_proj")?;
                take(b);
                (Some(d), 8)
            }
            None => (None, 0),
        };
        (iqb, ik, ik_norm, ipj, iqb_ty, ik_ty, ipj_ty)
    };

    let (engram_kv, engram_gate, engram_kv_type, engram_kv_gscale) =
        match (&names.engram_kv, &names.engram_gate) {
            (Some(kv_name), Some(gate_name)) => {
                let (kv, b, gs, ty) = if nvfp4_dense {
                    let (d, b, g) = upload_dense_nvfp4(
                        pack,
                        kv_name,
                        (hc_mult + 1) * h,
                        engram_cols * engram_head_dim,
                        stream,
                        "engram_kv",
                    )?;
                    (d, b, g, 40)
                } else {
                    let (d, b) = upload_dense_q8_0_soa(
                        pack,
                        kv_name,
                        (hc_mult + 1) * h,
                        engram_cols * engram_head_dim,
                        stream,
                        "engram_kv",
                    )?;
                    (d, b, 0.0, 8)
                };
                take(b);
                let (gate, b) =
                    upload_dense_f32(pack, gate_name, hc_mult * h, stream, "engram_gate")?;
                take(b);
                (Some(kv), Some(gate), ty, gs)
            }
            (None, None) => (None, None, 0, 0.0),
            _ => bail!("layer {layer}: geometry declares inconsistent Engram tensor names"),
        };

    let (ffn_gate_shexp, b, ffn_gate_shexp_gscale, ffn_gate_shexp_type) = if nvfp4_dense {
        let (d, b, g) = upload_dense_nvfp4(
            pack,
            &names.ffn_gate_shexp,
            n_ff,
            h,
            stream,
            "ffn_gate_shexp",
        )?;
        (d, b, g, 40)
    } else {
        let (d, b) = upload_dense_q8_0_soa(
            pack,
            &names.ffn_gate_shexp,
            n_ff,
            h,
            stream,
            "ffn_gate_shexp",
        )?;
        (d, b, 0.0, 8)
    };
    take(b);
    let (ffn_up_shexp, b, ffn_up_shexp_gscale, ffn_up_shexp_type) = if nvfp4_dense {
        let (d, b, g) =
            upload_dense_nvfp4(pack, &names.ffn_up_shexp, n_ff, h, stream, "ffn_up_shexp")?;
        (d, b, g, 40)
    } else {
        let (d, b) =
            upload_dense_q8_0_soa(pack, &names.ffn_up_shexp, n_ff, h, stream, "ffn_up_shexp")?;
        (d, b, 0.0, 8)
    };
    take(b);
    let (ffn_down_shexp, b, ffn_down_shexp_gscale, ffn_down_shexp_type) = if nvfp4_dense {
        let (d, b, g) = upload_dense_nvfp4(
            pack,
            &names.ffn_down_shexp,
            h,
            n_ff,
            stream,
            "ffn_down_shexp",
        )?;
        (d, b, g, 40)
    } else {
        let (d, b) = upload_dense_q8_0_soa(
            pack,
            &names.ffn_down_shexp,
            h,
            n_ff,
            stream,
            "ffn_down_shexp",
        )?;
        (d, b, 0.0, 8)
    };
    take(b);

    let (ffn_gate_inp, b) = upload_dense_f32(
        pack,
        &names.ffn_gate_inp,
        n_expert * h,
        stream,
        "ffn_gate_inp",
    )?;
    take(b);
    let (exp_probs_b, b) =
        upload_dense_f32(pack, &names.exp_probs_b, n_expert, stream, "exp_probs_b")?;
    take(b);

    let lw = Dsv41LayerWeights {
        layer,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        attn_norm,
        ffn_norm,
        attn_q_a,
        attn_q_a_norm,
        attn_q_b,
        attn_kv,
        kv_norm,
        attn_sinks,
        attn_output_a,
        attn_output_b,
        attn_q_a_type: 8,
        attn_q_b_type,
        attn_kv_type: 8,
        attn_output_a_type,
        attn_output_b_type,
        attn_q_b_gscale,
        attn_output_a_gscale,
        attn_output_b_gscale,
        attn_compressor_kv,
        attn_compressor_gate,
        attn_compressor_norm,
        attn_compressor_kv_type: ckv_ty,
        attn_compressor_gate_type: cgate_ty,
        indexer_attn_q_b,
        indexer_attn_k,
        indexer_k_norm,
        indexer_proj,
        indexer_attn_q_b_type: iqb_ty,
        indexer_attn_k_type: ik_ty,
        indexer_proj_type: ipj_ty,
        engram_kv,
        engram_gate,
        engram_kv_type,
        engram_kv_gscale,
        ffn_gate_shexp,
        ffn_up_shexp,
        ffn_down_shexp,
        ffn_gate_shexp_type,
        ffn_up_shexp_type,
        ffn_down_shexp_type,
        ffn_gate_shexp_gscale,
        ffn_up_shexp_gscale,
        ffn_down_shexp_gscale,
        ffn_gate_inp,
        exp_probs_b,
        experts_vram: DeviceBuf::alloc(0)?,
        experts_ram: None,
        experts_ram_mapped: None,
        descs_host: Vec::new(),
        descs_dev: DeviceBuf::alloc(0)?,
        hot_count: 0,
        cold_count: 0,
        experts_vram_bytes: 0,
        experts_ram_bytes: 0,
        staging: None,
        staging_ctx: std::ptr::null_mut(),
    };
    Ok((lw, vram))
}

fn attach_layer_experts(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
    lw: &mut Dsv41LayerWeights,
    hot_mask: &[bool],
    ring_bytes: u64,
    zero_copy_grouped: bool,
    shared_ring: Option<&Dsv41SharedRingHandle>,
    stream: &CudaStream,
) -> Result<(u64, u64)> {
    let layer = lw.layer;
    if hot_mask.len() != geom.n_expert {
        bail!(
            "layer {layer}: hot mask len {} != n_expert {}",
            hot_mask.len(),
            geom.n_expert
        );
    }
    let descs: Vec<ExpertBlobDesc> = (0..geom.n_expert)
        .map(|e| {
            pack.expert_descriptor(layer, e)
                .copied()
                .ok_or_else(|| anyhow!("missing expert descriptor ({layer}, {e})"))
        })
        .collect::<Result<Vec<_>>>()?;

    let split = plan_expert_split(&descs, hot_mask)
        .with_context(|| format!("planning expert split for layer {layer}"))?;
    let vram_bytes = usize::try_from(split.vram_bytes)
        .map_err(|_| anyhow!("layer {layer}: VRAM expert slab exceeds usize"))?;
    let mut vram_host = vec![0u8; vram_bytes];
    for (e, d) in descs.iter().enumerate() {
        if let Some(off) = split.hot_offset[e] {
            let start = usize::try_from(off)
                .map_err(|_| anyhow!("layer {layer} expert {e}: offset overflow"))?;
            let end = start
                .checked_add(d.blob_bytes as usize)
                .ok_or_else(|| anyhow!("layer {layer} expert {e}: range overflow"))?;
            pack.read_expert_blob_into(layer, e, &mut vram_host[start..end])
                .with_context(|| format!("reading hot expert ({layer}, {e})"))?;
        }
    }
    let mut experts_vram = DeviceBuf::alloc(vram_bytes)
        .with_context(|| format!("allocating layer {layer} VRAM expert slab ({vram_bytes} B)"))?;
    if vram_bytes > 0 {
        experts_vram
            .copy_from_host_async(&vram_host, stream)
            .with_context(|| format!("uploading layer {layer} VRAM expert slab"))?;
        stream
            .sync()
            .with_context(|| format!("syncing layer {layer} VRAM expert slab"))?;
    }
    drop(vram_host);

    let (experts_ram, experts_ram_mapped, ram_base) = if split.ram_bytes > 0 {
        let ram_bytes = usize::try_from(split.ram_bytes)
            .map_err(|_| anyhow!("layer {layer}: pinned RAM expert slab exceeds usize"))?;
        if zero_copy_grouped {
            let mut mapped = MappedPinnedBuf::alloc(ram_bytes).with_context(|| {
                format!("allocating layer {layer} mapped pinned expert slab ({ram_bytes} B)")
            })?;
            for (e, d) in descs.iter().enumerate() {
                if let Some(off) = split.cold_offset[e] {
                    let start = usize::try_from(off)
                        .map_err(|_| anyhow!("layer {layer} expert {e}: offset overflow"))?;
                    let end = start
                        .checked_add(d.blob_bytes as usize)
                        .ok_or_else(|| anyhow!("layer {layer} expert {e}: range overflow"))?;
                    pack.read_expert_blob_into(layer, e, &mut mapped.as_mut_slice()[start..end])
                        .with_context(|| format!("reading cold expert ({layer}, {e})"))?;
                }
            }
            let base = mapped.device_addr();
            (None, Some(mapped), base)
        } else {
            let mut ram = PinnedBuf::alloc(ram_bytes).with_context(|| {
                format!("allocating layer {layer} pinned expert slab ({ram_bytes} B)")
            })?;
            for (e, d) in descs.iter().enumerate() {
                if let Some(off) = split.cold_offset[e] {
                    let start = usize::try_from(off)
                        .map_err(|_| anyhow!("layer {layer} expert {e}: offset overflow"))?;
                    let end = start
                        .checked_add(d.blob_bytes as usize)
                        .ok_or_else(|| anyhow!("layer {layer} expert {e}: range overflow"))?;
                    pack.read_expert_blob_into(layer, e, &mut ram.as_mut_slice()[start..end])
                        .with_context(|| format!("reading cold expert ({layer}, {e})"))?;
                }
            }
            let base = ram.as_ptr() as u64;
            (Some(ram), None, base)
        }
    } else {
        (None, None, 0)
    };

    let descs_host =
        materialize_expert_descriptors(&split, &descs, experts_vram.device_addr(), ram_base)
            .with_context(|| format!("building layer {layer} expert descriptors"))?;
    let descs_dev = upload_descriptors_dev(&descs_host, stream, layer)?;

    let staging = if !zero_copy_grouped && split.cold_count > 0 {
        if let Some(shared) = shared_ring {
            Some(Dsv41StagingRing::create_shared(
                &descs_host,
                geom.n_embd as i32,
                geom.n_ff_exp as i32,
                shared,
                layer as u32,
            )?)
        } else {
            Some(Dsv41StagingRing::create(
                &descs_host,
                geom.n_embd as i32,
                geom.n_ff_exp as i32,
                ring_bytes,
            )?)
        }
    } else {
        None
    };

    lw.experts_vram = experts_vram;
    lw.experts_ram = experts_ram;
    lw.experts_ram_mapped = experts_ram_mapped;
    lw.descs_host = descs_host;
    lw.descs_dev = descs_dev;
    lw.hot_count = split.hot_count;
    lw.cold_count = split.cold_count;
    lw.experts_vram_bytes = split.vram_bytes;
    lw.experts_ram_bytes = split.ram_bytes;
    lw.staging = staging;
    lw.staging_ctx = lw.staging_ptr().unwrap_or(std::ptr::null_mut());
    Ok((split.vram_bytes, split.ram_bytes))
}

// ---------------------------------------------------------------------------
// Tier manager construction
// ---------------------------------------------------------------------------

/// Result of fitting hot experts against ACTUAL per-expert blob sizes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotExpertFit {
    pub hot_experts_per_layer: Vec<usize>,
    pub hot_experts_total: usize,
    pub hot_bytes: u64,
    pub cold_experts_total: usize,
    pub cold_bytes: u64,
    pub avail_expert_vram_bytes: u64,
    pub vram_free_after: u64,
    pub feasible: bool,
}

/// Choose per-layer hot expert counts against the ACTUAL per-expert blob sizes
/// so the total hot VRAM never exceeds `avail_expert_vram_bytes`.
///
/// `layer_ranked_blobs[layer]` lists every expert of that layer in hot-ranking
/// order (most valuable first). Experts are admitted round-robin to the layer
/// with the lowest current hot count whose next expert still fits, so uniform
/// packs stay balanced (`base`/`base+1`) while mixed packs follow real blob
/// sizes and `max_hot_per_layer` imposes an optional hard per-layer cap.
pub fn fit_hot_experts_to_actual_vram_budget(
    layer_ranked_blobs: &[Vec<u64>],
    avail_expert_vram_bytes: u64,
    max_hot_per_layer: Option<usize>,
) -> Result<HotExpertFit> {
    if layer_ranked_blobs.is_empty() {
        bail!("fit_hot_experts_to_actual_vram_budget: no layers");
    }
    let mut total_all_bytes = 0u64;
    let mut total_experts = 0usize;
    for (l, blobs) in layer_ranked_blobs.iter().enumerate() {
        if blobs.is_empty() {
            bail!("fit_hot_experts_to_actual_vram_budget: layer {l} has no experts");
        }
        for (i, &b) in blobs.iter().enumerate() {
            if b == 0 {
                bail!(
                    "fit_hot_experts_to_actual_vram_budget: layer {l} expert {i} has zero blob bytes"
                );
            }
            total_all_bytes = total_all_bytes.checked_add(b).ok_or_else(|| {
                anyhow!("fit_hot_experts_to_actual_vram_budget: byte sum overflow")
            })?;
        }
        total_experts = total_experts.checked_add(blobs.len()).ok_or_else(|| {
            anyhow!("fit_hot_experts_to_actual_vram_budget: expert count overflow")
        })?;
    }

    let n_layers = layer_ranked_blobs.len();
    let mut counts = vec![0usize; n_layers];
    let mut hot_bytes = 0u64;
    loop {
        let mut best: Option<(usize, usize, u64)> = None; // (count, layer, blob)
        for (l, blobs) in layer_ranked_blobs.iter().enumerate() {
            let c = counts[l];
            if c >= blobs.len() || max_hot_per_layer.map_or(false, |cap| c >= cap) {
                continue;
            }
            let b = blobs[c];
            let Some(candidate_total) = hot_bytes.checked_add(b) else {
                continue;
            };
            if candidate_total > avail_expert_vram_bytes {
                continue;
            }
            let better = match best {
                None => true,
                Some((bc, _, bb)) => c < bc || (c == bc && b < bb),
            };
            if better {
                best = Some((c, l, b));
            }
        }
        let Some((_, l, b)) = best else {
            break;
        };
        counts[l] += 1;
        hot_bytes += b;
    }

    let hot_experts_total: usize = counts.iter().sum();
    let cold_experts_total = total_experts - hot_experts_total;
    let cold_bytes = total_all_bytes - hot_bytes;
    Ok(HotExpertFit {
        hot_experts_per_layer: counts,
        hot_experts_total,
        hot_bytes,
        cold_experts_total,
        cold_bytes,
        avail_expert_vram_bytes,
        vram_free_after: avail_expert_vram_bytes.saturating_sub(hot_bytes),
        feasible: hot_experts_total > 0,
    })
}

fn ranked_layer_expert_blobs(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
    profile: Option<&ExpertProfile>,
) -> Result<Vec<Vec<u64>>> {
    if let Some(p) = profile {
        if p.n_layers != geom.n_layers || p.n_experts != geom.n_expert {
            bail!(
                "expert profile dims {}x{} != {}x{}",
                p.n_layers,
                p.n_experts,
                geom.n_layers,
                geom.n_expert
            );
        }
    }
    let mut out = Vec::with_capacity(geom.n_layers);
    for l in 0..geom.n_layers {
        let ranking: Vec<usize> = match profile {
            Some(p) => p.ranking(l),
            None => (0..geom.n_expert).collect(),
        };
        let mut blobs = Vec::with_capacity(geom.n_expert);
        for e in ranking {
            let d = pack
                .expert_descriptor(l, e)
                .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))?;
            blobs.push(d.blob_bytes);
        }
        out.push(blobs);
    }
    Ok(out)
}

fn probe_live_vram() -> Option<(u64, u64)> {
    let device_id = barbatos_cuda_sys::active_device_id();
    let mut free = 0u64;
    let mut total = 0u64;
    let rc = unsafe { ffi::barbatos_cuda_mem_info(device_id, &mut free, &mut total) };
    if rc == 0 && total > 0 {
        Some((free, total))
    } else {
        None
    }
}

fn resolve_max_hot_per_layer(cfg: &Dsv41WeightsConfig, n_expert: usize) -> Option<usize> {
    let cap = cfg.max_hot_per_layer.or_else(|| {
        std::env::var("BARBATOS_DSV41_MAX_HOT_PER_LAYER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    });
    cap.map(|c| c.min(n_expert))
}

fn build_tier_manager(
    pack: &BasaltContainer,
    geom: &DeepSeek41ModelGeometry,
    cfg: &Dsv41WeightsConfig,
    summary: &Dsv41ExpertPackSummary,
    measured_fixed_vram_bytes: u64,
    rings_budget_bytes: u64,
    scratch_reserve_bytes: u64,
    avail_expert_vram_bytes: u64,
    effective_total_vram_bytes: u64,
) -> Result<TierManager> {
    let zipf = ZipfParams::new(geom.n_expert, cfg.zipf_exponent)
        .map_err(|e| anyhow!("invalid Zipf params: {e}"))?;
    let budget = TierBudget::rtx_pro_6000_multi_session(cfg.max_slots, cfg.context_len);
    let ram_usable = budget.usable_ram_bytes();
    let fixed_without_reserve = measured_fixed_vram_bytes
        .saturating_add(rings_budget_bytes)
        .saturating_add(scratch_reserve_bytes);
    let fixed_with_reserve = fixed_without_reserve.saturating_add(cfg.vram_reserve_bytes);

    if !summary.hybrid {
        let ranked_blobs = ranked_layer_expert_blobs(pack, geom, cfg.profile.as_ref())?;
        let cap = resolve_max_hot_per_layer(cfg, geom.n_expert);
        let fit =
            fit_hot_experts_to_actual_vram_budget(&ranked_blobs, avail_expert_vram_bytes, cap)?;
        if !fit.feasible {
            bail!(
                "DeepSeek-V4.1 VRAM budget: no room for hot experts after fixed {:.2} GiB, \
                 rings {:.2} GiB, scratch {:.2} GiB, reserve {:.2} GiB (available expert VRAM {:.2} GiB)",
                measured_fixed_vram_bytes as f64 / GIB,
                rings_budget_bytes as f64 / GIB,
                scratch_reserve_bytes as f64 / GIB,
                cfg.vram_reserve_bytes as f64 / GIB,
                avail_expert_vram_bytes as f64 / GIB
            );
        }
        let expected: f64 = fit
            .hot_experts_per_layer
            .iter()
            .map(|&h| expected_hit_rate(h, geom.n_expert, cfg.zipf_exponent))
            .sum::<f64>()
            / geom.n_layers as f64;
        let cold_ram_bytes = fit.cold_bytes.min(ram_usable);
        let mut notes = vec![
            format!(
                "measured fixed VRAM {:.2} GiB (dense+KV+descriptors) + rings {:.2} GiB + \
                 scratch {:.2} GiB + reserve {:.2} GiB; expert budget {:.2} GiB",
                measured_fixed_vram_bytes as f64 / GIB,
                rings_budget_bytes as f64 / GIB,
                scratch_reserve_bytes as f64 / GIB,
                cfg.vram_reserve_bytes as f64 / GIB,
                avail_expert_vram_bytes as f64 / GIB
            ),
            format!(
                "actual per-layer blob sizing: {} hot experts (avg {:.2}/layer), hot bytes {:.2} GiB; \
                 {} cold experts, cold bytes {:.2} GiB",
                fit.hot_experts_total,
                fit.hot_experts_total as f64 / geom.n_layers as f64,
                fit.hot_bytes as f64 / GIB,
                fit.cold_experts_total,
                fit.cold_bytes as f64 / GIB
            ),
        ];
        if let Some(c) = cap {
            notes.push(format!("hot experts per layer capped at {c}"));
        }
        let plan = ExpertPlacementPlan {
            hot_quant: summary.hot_quant,
            cold_quant: summary.cold_quant,
            hot_experts_per_layer: fit.hot_experts_per_layer,
            hot_experts_total: fit.hot_experts_total,
            hot_bytes: fit.hot_bytes,
            cold_experts_total: fit.cold_experts_total,
            cold_bytes: fit.cold_bytes,
            cold_ram_bytes,
            cold_ssd_bytes: fit.cold_bytes - cold_ram_bytes,
            kv_bytes_total: budget.kv_bytes_total(),
            vram_fixed_bytes: fixed_with_reserve,
            vram_free_after: fit.vram_free_after,
            ram_free_after: ram_usable - cold_ram_bytes,
            expected_hit_rate: expected,
            feasible: true,
            notes,
        };
        TierManager::new(plan, cfg.profile.as_ref(), zipf, cfg.ring_bytes_per_layer)
            .map_err(|e| anyhow!("building tier manager failed: {e}"))
    } else {
        let masks = summary
            .hybrid_hot_masks
            .as_ref()
            .ok_or_else(|| anyhow!("hybrid expert summary is missing hot masks"))?;
        let mut hot_counts = Vec::with_capacity(geom.n_layers);
        let mut hot_bytes = 0u64;
        let mut cold_bytes = 0u64;
        for l in 0..geom.n_layers {
            let mut hc = 0usize;
            for e in 0..geom.n_expert {
                let d = pack
                    .expert_descriptor(l, e)
                    .ok_or_else(|| anyhow!("missing expert descriptor ({l}, {e})"))?;
                if masks[l][e] {
                    hc += 1;
                    hot_bytes = hot_bytes
                        .checked_add(d.blob_bytes)
                        .ok_or_else(|| anyhow!("hybrid hot byte sum overflow"))?;
                } else {
                    cold_bytes = cold_bytes
                        .checked_add(d.blob_bytes)
                        .ok_or_else(|| anyhow!("hybrid cold byte sum overflow"))?;
                }
            }
            hot_counts.push(hc);
        }
        if hot_bytes > avail_expert_vram_bytes {
            bail!(
                "hybrid v8 pack hot set needs {:.2} GiB but only {:.2} GiB of expert VRAM fits \
                 after measured fixed {:.2} GiB, rings {:.2} GiB, scratch {:.2} GiB and reserve {:.2} GiB",
                hot_bytes as f64 / GIB,
                avail_expert_vram_bytes as f64 / GIB,
                measured_fixed_vram_bytes as f64 / GIB,
                rings_budget_bytes as f64 / GIB,
                scratch_reserve_bytes as f64 / GIB,
                cfg.vram_reserve_bytes as f64 / GIB
            );
        }
        let hot_total: usize = hot_counts.iter().sum();
        let cold_total = geom.n_layers * geom.n_expert - hot_total;
        let cold_ram_bytes = cold_bytes.min(ram_usable);
        let vram_free_after =
            effective_total_vram_bytes.saturating_sub(fixed_with_reserve.saturating_add(hot_bytes));
        let plan = ExpertPlacementPlan {
            hot_quant: summary.hot_quant,
            cold_quant: summary.cold_quant,
            hot_experts_per_layer: hot_counts,
            hot_experts_total: hot_total,
            hot_bytes,
            cold_experts_total: cold_total,
            cold_bytes,
            cold_ram_bytes,
            cold_ssd_bytes: cold_bytes - cold_ram_bytes,
            kv_bytes_total: budget.kv_bytes_total(),
            vram_fixed_bytes: fixed_with_reserve,
            vram_free_after,
            ram_free_after: ram_usable - cold_ram_bytes,
            expected_hit_rate: 0.0,
            feasible: hot_total > 0,
            notes: vec![format!(
                "hybrid v8: honoring pack per-expert hot set ({hot_total} hot, {cold_total} cold); \
                 exact hot bytes {:.2} GiB, cold bytes {:.2} GiB",
                hot_bytes as f64 / GIB,
                cold_bytes as f64 / GIB
            )],
        };

        // Encode the pack's hot membership as a profile so HotExpertSet keeps
        // exactly the experts the pack stored at the higher precision.
        let mut profile = ExpertProfile::new(geom.n_layers, geom.n_expert)
            .map_err(|e| anyhow!("creating hybrid hot profile: {e}"))?;
        for l in 0..geom.n_layers {
            for e in 0..geom.n_expert {
                if masks[l][e] {
                    profile.counts[l * geom.n_expert + e] = 1_000_000;
                }
            }
        }
        TierManager::new(plan, Some(&profile), zipf, cfg.ring_bytes_per_layer)
            .map_err(|e| anyhow!("building hybrid tier manager failed: {e}"))
    }
}

// ---------------------------------------------------------------------------
// Dsv41Weights
// ---------------------------------------------------------------------------

pub struct Dsv41Weights {
    pub pack: Arc<BasaltContainer>,
    pub geometry: DeepSeek41ModelGeometry,
    pub config: Dsv41WeightsConfig,
    /// Token embedding table on GPU, BF16 `[n_vocab, n_embd]`.
    pub token_embd: DeviceBuf,
    /// LM head (`output.weight`), Q8_0 SoA or NVFP4 `[n_vocab, n_embd]`.
    pub output_head: DeviceBuf,
    pub output_head_gscale: f32,
    /// True when the LM head itself was uploaded as NVFP4. Always false when a
    /// DSpark sidecar is loaded (it reuses the Q8_0 SoA LM head for drafting).
    pub output_head_nvfp4: bool,
    /// True when the eight large dense families were uploaded as NVFP4.
    pub nvfp4_dense: bool,
    pub output_norm: DeviceBuf,
    pub layers: Vec<Dsv41LayerWeights>,
    /// Shared single Copy-Engine staging ring (declared AFTER `layers` so every
    /// per-layer `Dsv41StagingRing` drops before the shared ring is freed).
    pub shared_ring: Option<Dsv41SharedRingHandle>,
    pub kv_pool: Dsv41KvPoolGpu,
    /// Async `O_DIRECT` Engram prefetcher (layers 1 and 14), when present.
    pub engram_prefetcher: Option<EngramPrefetcher>,
    /// Hot/cold placement plan, hot expert set, online hit counter and
    /// coalescing helpers.
    pub tier_manager: TierManager,
    pub dense_vram_bytes: usize,
    pub experts_vram_bytes: u64,
    pub experts_ram_bytes: u64,
    pub staging_ring_bytes: u64,
    pub kv_bytes: u64,
    pub total_vram_bytes: usize,
    /// Live Top-32 NVFP4 DSpark drafter (present when `BARBATOS_DSV41_DSPARK`
    /// is set). Weights + scratch are already accounted in the expert budget.
    pub dspark: Option<Dsv41DsparkGpu>,
}

impl Dsv41Weights {
    pub fn load(
        pack: Arc<BasaltContainer>,
        cfg: Dsv41WeightsConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        let geom = pack
            .deepseek41_geometry()
            .ok_or_else(|| anyhow!("pack is not arch = deepseek41"))?
            .clone();
        geom.validate()
            .map_err(|e| anyhow!("invalid DeepSeek-V4.1 geometry: {e}"))?;
        if geom.n_layers != N_LAYERS
            || geom.n_expert != N_EXPERTS
            || geom.n_embd != HIDDEN
            || geom.n_ff_exp != INTERMEDIATE
        {
            bail!(
                "unsupported DeepSeek-V4.1 geometry for Barbatos: n_layers={} n_expert={} n_embd={} n_ff_exp={} (expected {N_LAYERS}/{N_EXPERTS}/{HIDDEN}/{INTERMEDIATE})",
                geom.n_layers,
                geom.n_expert,
                geom.n_embd,
                geom.n_ff_exp
            );
        }
        let mut cfg = cfg.resolve(&geom)?;
        // DSpark sidecar: explicit config path wins, otherwise the env switch.
        let dspark_path = cfg.dspark_sidecar_path.clone().or_else(dspark_env_path);
        cfg.dspark_sidecar_path = dspark_path.clone();
        let dspark_reserve_bytes = if dspark_path.is_some() {
            DSPARK_RESERVE_BYTES
        } else {
            0
        };
        if let Ok(v) = std::env::var(super::nvfp4_dense::NVFP4_DENSE_ENV) {
            let v = v.trim();
            cfg.nvfp4_dense = v == "1" || v.eq_ignore_ascii_case("true");
        }
        if cfg.vram_reserve_bytes == DSV41_DEFAULT_VRAM_RESERVE_BYTES {
            if let Ok(v) = std::env::var("BARBATOS_DSV41_VRAM_RESERVE_MIB") {
                if let Ok(n) = v.trim().parse::<u64>() {
                    cfg.vram_reserve_bytes = n.saturating_mul(MIB_BYTES);
                }
            }
        }

        // ---- Expert pack summary (placement planned AFTER measured VRAM) ----
        let hybrid = detect_hybrid_pack(&pack, &geom)?;
        let hybrid_masks = if hybrid {
            read_hybrid_masks_from_pack(&pack, &geom)?
        } else {
            None
        };
        let summary = summarize_expert_pack(&pack, &geom, hybrid_masks.as_deref())?;

        // ---- Global dense tensors ----
        let mut dense_vram_bytes = 0usize;
        // DSpark drafts through `main_output_head` with the Q8_0 SoA GEMM
        // (`barbatos_q8_0_soa_gemm_preq_f32`), so the LM head must stay Q8_0
        // whenever a DSpark sidecar is loaded even if NVFP4 dense is on. The
        // other seven dense families still convert and return their ~3.25 GiB
        // to hot experts.
        let output_head_nvfp4 = output_head_nvfp4_enabled(cfg.nvfp4_dense, dspark_path.is_some());
        let (output_head, b, output_head_gscale) = if output_head_nvfp4 {
            let (d, b, g) = upload_dense_nvfp4(
                &pack,
                "output.weight",
                geom.n_vocab,
                geom.n_embd,
                stream,
                "output_head",
            )?;
            (d, b, g)
        } else {
            let (d, b) = upload_dense_q8_0_soa(
                &pack,
                "output.weight",
                geom.n_vocab,
                geom.n_embd,
                stream,
                "output_head",
            )?;
            (d, b, 0.0)
        };
        dense_vram_bytes += b;
        let (output_norm, b) = upload_dense_f32(
            &pack,
            "output_norm.weight",
            geom.n_embd,
            stream,
            "output_norm",
        )?;
        dense_vram_bytes += b;
        let emb_elems = geom
            .n_vocab
            .checked_mul(geom.n_embd)
            .ok_or_else(|| anyhow!("token_embd element count overflow"))?;
        let (token_embd, b) =
            upload_dense_bf16(&pack, "token_embd.weight", emb_elems, stream, "token_embd")?;
        dense_vram_bytes += b;

        // ---- Per-layer dense upload (experts attached once VRAM is measured) ----
        let mut layers = Vec::with_capacity(geom.n_layers);
        for l in 0..geom.n_layers {
            let names = Dsv41LayerTensorNames::for_layer(&geom, l)?;
            let (lw, layer_dense_bytes) =
                upload_layer_dense(&pack, &geom, l, &names, cfg.nvfp4_dense, stream)
                    .with_context(|| format!("loading dense weights for layer {l}"))?;
            dense_vram_bytes += layer_dense_bytes;
            layers.push(lw);
        }

        // ---- Multi-session KV pool ----
        let kv_layout =
            Dsv41KvLayout::compute(&geom, cfg.max_slots, cfg.context_len, cfg.kv_format)?;
        let kv_pool = Dsv41KvPoolGpu::new(&kv_layout, stream)?;
        let kv_bytes = kv_layout.total_bytes;
        let kv_ptr_table_bytes = (kv_layout.swa_ptr_table_len
            + 2 * kv_layout.kv_ptr_table_len
            + 2 * kv_layout.state_ptr_table_len)
            * size_of::<u64>();

        // ---- Measure exact fixed VRAM before placing experts ----
        let descs_dev_bytes = geom
            .n_layers
            .checked_mul(geom.n_expert)
            .and_then(|n| n.checked_mul(size_of::<ffi::Dsv41ExpertDesc>()))
            .ok_or_else(|| anyhow!("expert descriptor VRAM byte count overflow"))?;
        let measured_fixed_vram_bytes = (dense_vram_bytes as u64)
            .saturating_add(kv_bytes)
            .saturating_add(kv_ptr_table_bytes as u64)
            .saturating_add(descs_dev_bytes as u64);
        // Rung 2B: pool ONE shared 96 MiB Copy-Engine staging ring across all 40
        // layers (holds 8+ slots even for 11.3 MB IQ2_S experts while saving
        // ~1.8 GiB VRAM vs 40 separate rings!).
        let shared_ring_bytes = if cfg.zero_copy_grouped {
            0
        } else {
            cfg.ring_bytes_per_layer.max(96 * 1024 * 1024)
        };
        let rings_budget_bytes = shared_ring_bytes;
        let nominal_total =
            TierBudget::rtx_pro_6000_multi_session(cfg.max_slots, cfg.context_len).vram_bytes;
        let live_vram = probe_live_vram();
        let (effective_total_vram_bytes, avail_expert_vram_bytes) = match live_vram {
            Some((free_now, _total_now)) => {
                let avail_live = free_now
                    .saturating_sub(rings_budget_bytes)
                    .saturating_sub(DSV41_SCRATCH_RESERVE_BYTES)
                    .saturating_sub(cfg.vram_reserve_bytes)
                    .saturating_sub(dspark_reserve_bytes);
                let avail_budget = nominal_total
                    .saturating_sub(measured_fixed_vram_bytes)
                    .saturating_sub(rings_budget_bytes)
                    .saturating_sub(DSV41_SCRATCH_RESERVE_BYTES)
                    .saturating_sub(cfg.vram_reserve_bytes)
                    .saturating_sub(dspark_reserve_bytes);
                let effective = measured_fixed_vram_bytes
                    .saturating_add(free_now)
                    .min(nominal_total);
                (effective, avail_live.min(avail_budget))
            }
            None => {
                let avail_budget = nominal_total
                    .saturating_sub(measured_fixed_vram_bytes)
                    .saturating_sub(rings_budget_bytes)
                    .saturating_sub(DSV41_SCRATCH_RESERVE_BYTES)
                    .saturating_sub(cfg.vram_reserve_bytes)
                    .saturating_sub(dspark_reserve_bytes);
                (nominal_total, avail_budget)
            }
        };

        // ---- Expert placement against measured VRAM + actual blob sizes ----
        let tier = build_tier_manager(
            &pack,
            &geom,
            &cfg,
            &summary,
            measured_fixed_vram_bytes,
            rings_budget_bytes,
            DSV41_SCRATCH_RESERVE_BYTES,
            avail_expert_vram_bytes,
            effective_total_vram_bytes,
        )?;

        // ---- Shared single staging ring + per-layer expert slabs ----
        // Find the layer with the largest single expert blob so the shared ring
        // initializes its slot stride to the global max blob size on first attach!
        let shared_ring = if !cfg.zero_copy_grouped && shared_ring_bytes > 0 {
            Some(Dsv41SharedRingHandle::create(shared_ring_bytes)?)
        } else {
            None
        };
        let mut layer_order: Vec<usize> = (0..geom.n_layers).collect();
        layer_order.sort_by_key(|&l| {
            let max_b = (0..geom.n_expert)
                .filter_map(|e| pack.expert_descriptor(l, e).map(|d| d.blob_bytes))
                .max()
                .unwrap_or(0);
            std::cmp::Reverse(max_b)
        });
        let mut experts_vram_bytes = 0u64;
        let mut experts_ram_bytes = 0u64;
        let staging_ring_bytes = shared_ring.as_ref().map(|r| r.bytes()).unwrap_or(0);
        let mut actual_descs_dev_bytes = 0usize;
        for l in layer_order {
            let lw = &mut layers[l];
            let hot_mask: Vec<bool> = (0..geom.n_expert).map(|e| tier.hot.is_hot(l, e)).collect();
            let (vram_b, ram_b) = attach_layer_experts(
                &pack,
                &geom,
                lw,
                &hot_mask,
                cfg.ring_bytes_per_layer,
                cfg.zero_copy_grouped,
                shared_ring.as_ref(),
                stream,
            )
            .with_context(|| format!("loading routed experts for layer {l}"))?;
            experts_vram_bytes = experts_vram_bytes
                .checked_add(vram_b)
                .ok_or_else(|| anyhow!("total expert VRAM bytes overflow"))?;
            experts_ram_bytes = experts_ram_bytes
                .checked_add(ram_b)
                .ok_or_else(|| anyhow!("total expert RAM bytes overflow"))?;
            actual_descs_dev_bytes += lw.descs_dev.bytes();
        }

        // ---- Engram prefetcher on the pack's O_DIRECT Engram section ----
        let engram = match pack.engram_table() {
            Some(spec) => open_engram_prefetcher(&pack, spec, &cfg)?,
            None => {
                if cfg.require_engram && !geom.engram_layer_ids.is_empty() {
                    bail!(
                        "DeepSeek-V4.1 geometry declares Engram layers {:?} but the pack has no engram table",
                        geom.engram_layer_ids
                    );
                }
                None
            }
        };

        let dspark = match &cfg.dspark_sidecar_path {
            Some(path) => Some(
                Dsv41DsparkGpu::load(
                    path,
                    output_head.as_ptr(),
                    token_embd.as_ptr(),
                    &geom,
                    stream,
                )
                .with_context(|| format!("loading DSpark sidecar {}", path.display()))?,
            ),
            None => None,
        };

        let total_vram_bytes = dense_vram_bytes
            .saturating_add(usize::try_from(experts_vram_bytes).unwrap_or(usize::MAX))
            .saturating_add(usize::try_from(kv_bytes).unwrap_or(usize::MAX))
            .saturating_add(usize::try_from(staging_ring_bytes).unwrap_or(usize::MAX))
            .saturating_add(actual_descs_dev_bytes)
            .saturating_add(kv_ptr_table_bytes);

        let live_probe = match live_vram {
            Some((free_now, total_now)) => format!(
                "free={:.2}GiB,total={:.2}GiB",
                free_now as f64 / GIB,
                total_now as f64 / GIB
            ),
            None => "unavailable".to_string(),
        };
        tracing::info!(
            "Dsv41Weights loaded: dense_gib={:.3} kv_gib={:.3} rings_gib={:.3} hot_experts_gib={:.3} cold_ram_gib={:.3} total_vram_gib={:.3} hot_experts={} hot_per_layer_avg={:.2} vram_reserve_gib={:.3} live_probe={}",
            dense_vram_bytes as f64 / GIB,
            kv_bytes as f64 / GIB,
            staging_ring_bytes as f64 / GIB,
            experts_vram_bytes as f64 / GIB,
            experts_ram_bytes as f64 / GIB,
            total_vram_bytes as f64 / GIB,
            tier.plan.hot_experts_total,
            tier.plan.hot_experts_total as f64 / geom.n_layers as f64,
            cfg.vram_reserve_bytes as f64 / GIB,
            live_probe
        );

        let nvfp4_dense = cfg.nvfp4_dense;
        Ok(Self {
            pack,
            geometry: geom,
            config: cfg,
            token_embd,
            output_head,
            output_head_gscale,
            output_head_nvfp4,
            nvfp4_dense,
            output_norm,
            layers,
            shared_ring,
            kv_pool,
            engram_prefetcher: engram,
            tier_manager: tier,
            dense_vram_bytes,
            experts_vram_bytes,
            experts_ram_bytes,
            staging_ring_bytes,
            kv_bytes,
            total_vram_bytes,
            dspark,
        })
    }

    pub fn max_slots(&self) -> usize {
        self.kv_pool.max_slots()
    }

    pub fn context_len(&self) -> usize {
        self.config.context_len
    }

    pub fn layer(&self, layer: usize) -> Option<&Dsv41LayerWeights> {
        self.layers.get(layer)
    }

    pub fn staging_rings(&self) -> impl Iterator<Item = &Dsv41StagingRing> {
        self.layers.iter().filter_map(|l| l.staging.as_ref())
    }
}

fn open_engram_prefetcher(
    pack: &BasaltContainer,
    spec: &EngramTableSpec,
    cfg: &Dsv41WeightsConfig,
) -> Result<Option<EngramPrefetcher>> {
    let params = super::engram::EngramHashParams {
        n_gram: spec.n_gram,
        n_head: spec.n_heads,
        pad_token_id: spec.pad_token_id,
        token_map: spec.token_map.clone(),
        mult: spec.mult.clone(),
        primes: spec.primes.clone(),
        offsets: spec.offsets.clone(),
        rows_per_layer: spec.rows_per_layer.clone(),
        row_bytes: spec.row_bytes as usize,
    };
    params
        .validate()
        .map_err(|e| anyhow!("invalid Engram table spec: {e}"))?;
    let offsets = if params.uses_global_offsets() {
        // Real DeepSeek-V4.1 GGUF/BASALTMF stores global row offsets into the
        // concatenated `engram` section (e.g., Layer 14 starts at row
        // 384,006,168), so every Engram layer addresses from `spec.file_offset`.
        vec![spec.file_offset; spec.rows_per_layer.len()]
    } else {
        let mut layer_offs = Vec::with_capacity(spec.rows_per_layer.len());
        let mut off = spec.file_offset;
        for (e, &rows) in spec.rows_per_layer.iter().enumerate() {
            layer_offs.push(off);
            let layer_bytes = rows
                .checked_mul(spec.row_bytes as u64)
                .ok_or_else(|| anyhow!("Engram layer {e} byte size overflow"))?;
            off = off
                .checked_add(layer_bytes)
                .ok_or_else(|| anyhow!("Engram layer {e} file offset overflow"))?;
        }
        layer_offs
    };
    let mut ecfg = EngramPrefetcherConfig::new(pack.path().to_path_buf(), offsets);
    ecfg.sector_bytes = cfg.engram_sector_bytes;
    ecfg.l14_cache_mib = std::env::var("BARBATOS_DSV41_ENGRAM_L14_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    ecfg.prefer_direct = cfg.engram_prefer_direct;
    ecfg.workers_per_layer = cfg.engram_workers_per_layer;
    ecfg.bounce_slots = cfg.engram_bounce_slots;
    let pf = EngramPrefetcher::open(params, ecfg)
        .map_err(|e| anyhow!("opening Engram prefetcher: {e}"))?;
    Ok(Some(pf))
}

// ---------------------------------------------------------------------------
// CPU-only unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[test]
    fn prefix_copy_byte_bounds() {
        let g = flash_1214_geometry();
        let l = Dsv41KvLayout::compute(&g, 4, 8192, Dsv41KvFormat::Fp8).unwrap();
        let limits = [
            l.swa_total_bytes,
            l.comp_kv_total_bytes,
            l.index_keys_total_bytes,
            l.state_kv_total_bytes,
            l.state_score_total_bytes,
        ];
        for p in [0, 1, 2, 127, 128, 129, 135, 136, 137, 8191, 8192] {
            let mut totals = [0u64; 5];
            for (i, a, b, n) in l.prefix_plan(3, 0, p, &g).unwrap() {
                assert!(b + n <= a && a + n <= limits[i]);
                totals[i] += n;
            }
            let rows = (3 * (p / 2) + p) as u64;
            let state = l
                .comp_sources
                .iter()
                .map(|c| c.state_slot_stride)
                .sum::<u64>();
            assert_eq!(
                totals,
                [40 * 136 * 528, rows * 288, rows * 80, state, state]
            );
        }
        assert!(l.prefix_plan(0, 0, 1, &g).unwrap().is_empty());
        assert!(l.prefix_plan(4, 0, 1, &g).is_err());
        assert!(l.prefix_plan(0, 4, 1, &g).is_err());
        assert!(l.prefix_plan(0, 1, 8193, &g).is_err());
    }

    use super::*;
    use crate::dsv41::slots::fp8_kv_bytes_per_session;
    use crate::dsv41::tier_manager::{MIB, N_EXPERTS, N_LAYERS};

    fn flash_1214_geometry() -> DeepSeek41ModelGeometry {
        let mut compress_ratios = vec![0u8; 40];
        for l in 2..20 {
            compress_ratios[l] = 2;
        }
        for l in 20..40 {
            compress_ratios[l] = 1;
        }
        DeepSeek41ModelGeometry {
            model_name: "DeepSeek-V4.1-Flash-1214".to_string(),
            n_layers: 40,
            n_embd: 5120,
            n_vocab: 129_280,
            context_length: 1_048_576,
            n_head: 64,
            n_head_kv: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            kv_source_layer_ids: vec![2, 8, 14, 20],
            index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer_id: 20,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            compress_ratios,
            sliding_window: 128,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            engram_layer_ids: vec![1, 14],
            engram_num_embeddings: vec![384_006_168, 384_016_682],
            engram_max_ngram_size: 4,
            engram_n_heads: 8,
            engram_head_dim: 256,
            dspark_block_size: 5,
            dspark_target_layer_ids: vec![37, 38, 39],
            n_expert: 384,
            n_expert_used: 6,
            n_ff_exp: 2304,
            n_expert_shared: 1,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            rms_eps: 1e-20,
        }
    }

    fn role_bytes(type_id: i32) -> u64 {
        // H = 5120, I = 2304 -> 2304 * 5120 = 11,796,480 values; 256-value blocks.
        let (v, b): (u64, u64) = match type_id {
            19 => (256, 50),  // IQ1_S
            29 => (256, 56),  // IQ1_M
            16 => (256, 66),  // IQ2_XXS
            17 => (256, 74),  // IQ2_XS
            22 => (256, 82),  // IQ2_S
            10 => (256, 84),  // Q2_K
            11 => (256, 110), // Q3_K
            other => panic!("unexpected test quant type id {other}"),
        };
        (2304u64 * 5120u64) / v * b
    }

    fn blob_desc(
        layer: usize,
        expert: usize,
        gate_type: i32,
        up_type: i32,
        down_type: i32,
    ) -> ExpertBlobDesc {
        let gate_bytes = role_bytes(gate_type);
        let up_bytes = role_bytes(up_type);
        let down_bytes = role_bytes(down_type);
        ExpertBlobDesc {
            layer,
            expert,
            gate_type,
            up_type,
            down_type,
            gate_bytes,
            up_bytes,
            down_bytes,
            blob_bytes: gate_bytes + up_bytes + down_bytes,
            section_offset: 0,
            file_offset: 0,
        }
    }

    fn uniform_descs(type_id: i32) -> Vec<ExpertBlobDesc> {
        (0..384)
            .map(|e| blob_desc(0, e, type_id, type_id, type_id))
            .collect()
    }

    #[test]
    fn kv_layout_matches_slots_footprint_for_b1_b8_b16_b32() {
        let geom = flash_1214_geometry();
        for &(ctx, slots) in &[
            (131_072usize, 1usize),
            (131_072, 8),
            (131_072, 16),
            (131_072, 32),
            (262_144, 8),
        ] {
            let layout = Dsv41KvLayout::compute(&geom, slots, ctx, Dsv41KvFormat::Fp8).unwrap();
            let per_session = fp8_kv_bytes_per_session(ctx);
            assert_eq!(
                layout.per_slot_bytes, per_session,
                "per-slot KV mismatch at ctx={ctx}"
            );
            assert_eq!(
                layout.total_bytes,
                per_session * slots as u64,
                "total KV mismatch at ctx={ctx} slots={slots}"
            );
            assert_eq!(layout.bytes_total(), per_session * slots as u64);
            assert_eq!(layout.bytes_per_slot(), per_session);
        }

        // Default multi-session configurations pinned by the design:
        // 16 @ 128K = 1.98 GiB, 8 @ 256K = 1.95 GiB (1.959 GiB exact).
        let l128 = Dsv41KvLayout::compute(&geom, 16, 131_072, Dsv41KvFormat::Fp8).unwrap();
        assert_eq!(l128.total_bytes, 2_126_815_360);
        assert_eq!(l128.total_bytes, 16 * 132_925_960);
        let gib128 = l128.total_bytes as f64 / GIB;
        assert!((gib128 - 1.98).abs() < 0.005, "16@128K = {gib128} GiB");

        let l256 = Dsv41KvLayout::compute(&geom, 8, 262_144, Dsv41KvFormat::Fp8).unwrap();
        assert_eq!(l256.total_bytes, 2_103_595_072);
        assert_eq!(l256.total_bytes, 8 * 262_949_384);
        let gib256 = l256.total_bytes as f64 / GIB;
        assert!((gib256 - 1.95).abs() < 0.02, "8@256K = {gib256} GiB");

        // Component breakdown at 16 @ 128K.
        let slots = 16u64;
        let ctx = 131_072u64;
        assert_eq!(l128.swa_layer_bytes, 136 * 528);
        assert_eq!(l128.swa_total_bytes, 40 * slots * 136 * 528);
        assert_eq!(
            l128.comp_kv_total_bytes,
            slots * (3 * (ctx / 2 + 1) * 288 + (ctx + 1) * 288)
        );
        assert_eq!(
            l128.index_keys_total_bytes,
            slots * (3 * (ctx / 2 + 1) * 80 + (ctx + 1) * 80)
        );
        assert_eq!(l128.state_kv_total_bytes, slots * 14_336);
        assert_eq!(l128.state_score_total_bytes, slots * 14_336);
        assert_eq!(l128.state_total_bytes, slots * 28_672);
        assert_eq!(l128.workspace_per_slot_bytes, 8 * (ctx + 1) * 9);
        assert_eq!(l128.workspace_total_bytes, slots * 8 * (ctx + 1) * 9);
    }

    #[test]
    fn kv_layout_sources_and_index_mapping() {
        let geom = flash_1214_geometry();
        let layout = Dsv41KvLayout::compute(&geom, 4, 131_072, Dsv41KvFormat::Fp8).unwrap();
        assert_eq!(layout.comp_sources.len(), 4);
        let layers: Vec<usize> = layout.comp_sources.iter().map(|s| s.layer).collect();
        assert_eq!(layers, vec![2, 8, 14, 20]);
        let ratios: Vec<usize> = layout.comp_sources.iter().map(|s| s.ratio).collect();
        assert_eq!(ratios, vec![2, 2, 2, 1]);
        assert_eq!(layout.comp_sources[0].rows, 65_537);
        assert_eq!(layout.comp_sources[3].rows, 131_073);
        // The eight indexer passes alias the four physical key caches; the
        // post-20 passes score layer 20's cache.
        assert_eq!(
            layout.index_source_layers,
            vec![2, 8, 14, 20, 24, 28, 32, 36]
        );
        assert_eq!(layout.index_source_cache_idx, vec![0, 1, 2, 3, 3, 3, 3, 3]);
        assert_eq!(layout.source_index_for_layer(20), Some(3));
        assert_eq!(layout.source_index_for_layer(24), None);
    }

    #[test]
    fn kv_pointer_tables_are_consistent() {
        let geom = flash_1214_geometry();
        let layout = Dsv41KvLayout::compute(&geom, 4, 8_192, Dsv41KvFormat::Fp8).unwrap();
        let bases = Dsv41KvBaseAddrs {
            swa: 0x1000_0000,
            comp_kv: 0x2000_0000,
            index_keys: 0x3000_0000,
            state_kv: 0x4000_0000,
            state_score: 0x5000_0000,
        };
        let t = build_kv_pointer_tables(&layout, &bases).unwrap();
        assert_eq!(t.slot_swa_ptrs.len(), 40 * 4);
        assert_eq!(t.slot_kv_ptrs.len(), 4 * 4);
        assert_eq!(t.slot_ik_ptrs.len(), 4 * 4);
        assert_eq!(t.slot_state_kv_ptrs.len(), 4 * 4);
        assert_eq!(t.slot_state_score_ptrs.len(), 4 * 4);

        // SWA: layer-major, slot-minor.
        assert_eq!(t.slot_swa_ptrs[0], bases.swa);
        assert_eq!(t.slot_swa_ptrs[1], bases.swa + layout.swa_layer_bytes);
        assert_eq!(
            t.slot_swa_ptrs[4],
            bases.swa + 1 * 4 * layout.swa_layer_bytes
        );
        assert_eq!(
            t.slot_swa_ptrs[40 * 4 - 1],
            bases.swa + (40 * 4 - 1) * layout.swa_layer_bytes
        );

        // Compressed KV / index keys / state: source-major, slot-minor.
        for s in 0..4usize {
            let src = layout.comp_sources[s];
            let kv0 = bases.comp_kv + layout.comp_kv_offsets[s];
            let ik0 = bases.index_keys + layout.ik_offsets[s];
            let sk0 = bases.state_kv + layout.state_kv_offsets[s];
            let ss0 = bases.state_score + layout.state_score_offsets[s];
            assert_eq!(t.slot_kv_ptrs[s * 4], kv0);
            assert_eq!(t.slot_kv_ptrs[s * 4 + 3], kv0 + 3 * src.kv_slot_stride);
            assert_eq!(t.slot_ik_ptrs[s * 4], ik0);
            assert_eq!(t.slot_ik_ptrs[s * 4 + 2], ik0 + 2 * src.ik_slot_stride);
            assert_eq!(t.slot_state_kv_ptrs[s * 4], sk0);
            assert_eq!(t.slot_state_kv_ptrs[s * 4 + 1], sk0 + src.state_slot_stride);
            assert_eq!(t.slot_state_score_ptrs[s * 4], ss0);
            assert_eq!(
                t.slot_state_score_ptrs[s * 4 + 1],
                ss0 + src.state_slot_stride
            );
        }
    }

    #[test]
    fn kv_layout_fp16_and_bad_configs() {
        let geom = flash_1214_geometry();
        let l = Dsv41KvLayout::compute(&geom, 2, 8_192, Dsv41KvFormat::Fp16).unwrap();
        assert_eq!(l.win_row_bytes, 1024);
        assert_eq!(l.comp_row_bytes, 1024);
        assert_eq!(l.idx_row_bytes, 256);
        assert_eq!(l.swa_layer_bytes, 136 * 1024);
        assert_eq!(
            l.per_slot_bytes,
            fp8_kv_bytes_per_session(8_192)
                + (1024 - 528) * 136 * 40
                + (1024 - 288) * (3 * (8192 / 2 + 1) + 8193)
                + (256 - 80) * (3 * (8192 / 2 + 1) + 8193)
        );
        assert!(Dsv41KvLayout::compute(&geom, 0, 8_192, Dsv41KvFormat::Fp8).is_err());
        assert!(Dsv41KvLayout::compute(&geom, 33, 8_192, Dsv41KvFormat::Fp8).is_ok());
        assert!(Dsv41KvLayout::compute(&geom, 64, 8_192, Dsv41KvFormat::Fp8).is_ok());
        assert!(Dsv41KvLayout::compute(&geom, 65, 8_192, Dsv41KvFormat::Fp8).is_err());
        assert!(Dsv41KvLayout::compute(&geom, 1, 0, Dsv41KvFormat::Fp8).is_err());
    }

    #[test]
    fn expert_split_uniform_iq1_m_and_iq2_xxs() {
        for (ty, hot_n) in [(29i32, 294usize), (16, 250)] {
            let descs = uniform_descs(ty);
            let blob = descs[0].blob_bytes;
            assert_eq!(blob, role_bytes(ty) * 3);
            let hot: Vec<bool> = (0..384).map(|e| e < hot_n).collect();
            let plan = plan_expert_split(&descs, &hot).unwrap();
            assert_eq!(plan.hot_count, hot_n);
            assert_eq!(plan.cold_count, 384 - hot_n);
            assert_eq!(plan.vram_bytes, hot_n as u64 * blob);
            assert_eq!(plan.ram_bytes, (384 - hot_n) as u64 * blob);
            // Contiguous offsets in both slabs.
            for e in 0..hot_n {
                assert_eq!(plan.hot_offset[e], Some(e as u64 * blob));
                assert_eq!(plan.cold_offset[e], None);
            }
            for e in hot_n..384 {
                assert_eq!(plan.hot_offset[e], None);
                assert_eq!(plan.cold_offset[e], Some((e - hot_n) as u64 * blob));
            }
            let vram_base = 0x7f00_0000_0000u64;
            let ram_base = 0x7f80_0000_0000u64;
            let out = materialize_expert_descriptors(&plan, &descs, vram_base, ram_base).unwrap();
            assert_eq!(out.len(), 384);
            for (e, d) in out.iter().enumerate() {
                let (base, off, tier) = if e < hot_n {
                    (vram_base, e as u64 * blob, 0)
                } else {
                    (ram_base, (e - hot_n) as u64 * blob, 1)
                };
                assert_eq!(d.tier, tier);
                assert_eq!(d.ptr_gate, base + off);
                assert_eq!(d.ptr_up, d.ptr_gate + role_bytes(ty));
                assert_eq!(d.ptr_down, d.ptr_up + role_bytes(ty));
                assert_eq!(d.type_gate, ty);
                assert_eq!(d.type_up, ty);
                assert_eq!(d.type_down, ty);
            }
        }
    }

    #[test]
    fn expert_split_hybrid_v8_preserves_per_expert_types_and_sizes() {
        // 384 experts: first 250 hot IQ2_XXS (gate/up) + IQ2_XS (down),
        // remaining 134 cold IQ1_S; one expert also mixes IQ1_M up.
        let mut descs = Vec::with_capacity(384);
        for e in 0..384 {
            let (g, u, d) = if e < 250 {
                (16, 16, 17)
            } else {
                (19, if e == 383 { 29 } else { 19 }, 19)
            };
            descs.push(blob_desc(3, e, g, u, d));
        }
        let hot: Vec<bool> = (0..384).map(|e| e < 250).collect();
        let plan = plan_expert_split(&descs, &hot).unwrap();
        assert_eq!(plan.hot_count, 250);
        assert_eq!(plan.cold_count, 134);
        let hot_blob = role_bytes(16) * 2 + role_bytes(17);
        let cold_blob = role_bytes(19) * 3;
        assert_eq!(plan.vram_bytes, 250 * hot_blob);
        assert_eq!(
            plan.ram_bytes,
            133 * cold_blob + (role_bytes(19) * 2 + role_bytes(29))
        );
        assert_eq!(plan.hot_offset[249], Some(249 * hot_blob));
        assert_eq!(plan.cold_offset[250], Some(0));

        let out = materialize_expert_descriptors(&plan, &descs, 0x1000, 0x9000).unwrap();
        // Hot expert 0: gate/up IQ2_XXS, down IQ2_XS.
        assert_eq!(out[0].tier, 0);
        assert_eq!(out[0].type_gate, 16);
        assert_eq!(out[0].type_up, 16);
        assert_eq!(out[0].type_down, 17);
        assert_eq!(out[0].ptr_gate, 0x1000);
        assert_eq!(out[0].ptr_up, 0x1000 + role_bytes(16));
        assert_eq!(out[0].ptr_down, 0x1000 + 2 * role_bytes(16));
        // Cold expert 383 keeps its IQ1_M up type.
        let last = &out[383];
        assert_eq!(last.tier, 1);
        assert_eq!(last.type_gate, 19);
        assert_eq!(last.type_up, 29);
        assert_eq!(last.type_down, 19);
        assert_eq!(last.ptr_gate, 0x9000 + plan.cold_offset[383].unwrap());
        assert_eq!(last.ptr_up, last.ptr_gate + role_bytes(19));
        assert_eq!(last.ptr_down, last.ptr_up + role_bytes(29));
    }

    #[test]
    fn expert_split_rejects_mismatches() {
        let descs = uniform_descs(29);
        let mut bad = descs.clone();
        bad[0].blob_bytes += 256;
        assert!(plan_expert_split(&bad, &vec![true; 384]).is_err());
        assert!(plan_expert_split(&descs, &vec![true; 383]).is_err());
        assert!(plan_expert_split(&[], &[]).is_err());

        let plan = plan_expert_split(&descs, &vec![true; 384]).unwrap();
        let mut broken = plan.clone();
        broken.cold_offset[0] = Some(0);
        assert!(materialize_expert_descriptors(&broken, &descs, 1, 2).is_err());
        let mut empty = plan;
        empty.hot_offset[0] = None;
        assert!(materialize_expert_descriptors(&empty, &descs, 1, 2).is_err());
    }

    #[test]
    fn staging_ring_sizing_matches_kernel_rules() {
        let iq1s = uniform_descs(19);
        let iq1m = uniform_descs(29);
        let iq2xxs = uniform_descs(16);

        let s = staging_ring_sizing(&iq1s, 64 * MIB).unwrap();
        assert_eq!(s.slot_bytes, 6_912_000);
        assert_eq!(s.num_slots, 9);
        assert_eq!(s.ring_bytes, 64 * MIB);

        let m = staging_ring_sizing(&iq1m, 64 * MIB).unwrap();
        assert_eq!(m.slot_bytes, 7_741_440);
        assert_eq!(m.num_slots, 8);

        let x = staging_ring_sizing(&iq2xxs, 64 * MIB).unwrap();
        assert_eq!(x.slot_bytes, 9_123_840);
        assert_eq!(x.num_slots, 7);

        // ring_bytes = 0 selects the 64 MiB default.
        let d = staging_ring_sizing(&iq1m, 0).unwrap();
        assert_eq!(d.ring_bytes, DEFAULT_RING_BYTES);
        assert_eq!(d.num_slots, 8);

        // A hybrid layer sizes its slot from the largest expert blob.
        let mut mixed = iq1m.clone();
        mixed[7] = blob_desc(0, 7, 16, 16, 16);
        let h = staging_ring_sizing(&mixed, 64 * MIB).unwrap();
        assert_eq!(h.slot_bytes, (role_bytes(16) * 3 + 255) & !255);
        assert_eq!(h.num_slots, 7);

        // A ring smaller than one slot is rejected, as in dsv41_staging_create.
        assert!(staging_ring_sizing(&iq1m, 1024).is_err());
        assert!(staging_ring_sizing(&[], 64 * MIB).is_err());
    }

    #[test]
    fn layer_tensor_names_match_basalt_pack() {
        let geom = flash_1214_geometry();

        let l0 = Dsv41LayerTensorNames::for_layer(&geom, 0).unwrap();
        assert_eq!(l0.attn_norm, "blk.0.attn_norm.weight");
        assert_eq!(l0.ffn_norm, "blk.0.ffn_norm.weight");
        assert_eq!(l0.hc_attn_fn, "blk.0.hc_attn_fn.weight");
        assert_eq!(l0.hc_attn_scale, "blk.0.hc_attn_scale.weight");
        assert_eq!(l0.hc_attn_base, "blk.0.hc_attn_base.weight");
        assert_eq!(l0.hc_ffn_fn, "blk.0.hc_ffn_fn.weight");
        assert_eq!(l0.attn_q_a, "blk.0.attn_q_a.weight");
        assert_eq!(l0.attn_q_a_norm, "blk.0.attn_q_a_norm.weight");
        assert_eq!(l0.attn_q_b, "blk.0.attn_q_b.weight");
        assert_eq!(l0.attn_kv, "blk.0.attn_kv.weight");
        assert_eq!(l0.attn_kv_norm, "blk.0.attn_kv_a_norm.weight");
        assert_eq!(l0.attn_sinks, "blk.0.attn_sinks.weight");
        assert_eq!(l0.attn_output_a, "blk.0.attn_output_a.weight");
        assert_eq!(l0.attn_output_b, "blk.0.attn_output_b.weight");
        assert_eq!(l0.ffn_gate_shexp, "blk.0.ffn_gate_shexp.weight");
        assert_eq!(l0.ffn_up_shexp, "blk.0.ffn_up_shexp.weight");
        assert_eq!(l0.ffn_down_shexp, "blk.0.ffn_down_shexp.weight");
        assert_eq!(l0.ffn_gate_inp, "blk.0.ffn_gate_inp.weight");
        assert_eq!(l0.exp_probs_b, "blk.0.exp_probs_b.bias");
        assert!(l0.compressor_kv.is_none());
        assert!(l0.indexer_attn_q_b.is_none());
        assert!(l0.engram_kv.is_none());

        // Layer 1: Engram only.
        let l1 = Dsv41LayerTensorNames::for_layer(&geom, 1).unwrap();
        assert_eq!(l1.engram_kv.as_deref(), Some("blk.1.engram_kv.weight"));
        assert_eq!(l1.engram_gate.as_deref(), Some("blk.1.engram_gate.weight"));
        assert!(l1.compressor_kv.is_none());

        // Layer 2: ratio-2 compressor with gate + full indexer.
        let l2 = Dsv41LayerTensorNames::for_layer(&geom, 2).unwrap();
        assert_eq!(
            l2.compressor_kv.as_deref(),
            Some("blk.2.attn_compressor_kv.weight")
        );
        assert_eq!(
            l2.compressor_gate.as_deref(),
            Some("blk.2.attn_compressor_gate.weight")
        );
        assert_eq!(
            l2.compressor_norm.as_deref(),
            Some("blk.2.attn_compressor_norm.weight")
        );
        assert_eq!(
            l2.indexer_attn_q_b.as_deref(),
            Some("blk.2.indexer.attn_q_b.weight")
        );
        assert_eq!(
            l2.indexer_attn_k.as_deref(),
            Some("blk.2.indexer.attn_k.weight")
        );
        assert_eq!(
            l2.indexer_k_norm.as_deref(),
            Some("blk.2.indexer.k_norm.weight")
        );
        assert_eq!(
            l2.indexer_proj.as_deref(),
            Some("blk.2.indexer.proj.weight")
        );

        // Layer 14: Engram + ratio-2 compressor + indexer.
        let l14 = Dsv41LayerTensorNames::for_layer(&geom, 14).unwrap();
        assert_eq!(l14.engram_kv.as_deref(), Some("blk.14.engram_kv.weight"));
        assert!(l14.compressor_gate.is_some());
        assert!(l14.indexer_attn_k.is_some());

        // Layer 20: ratio-1 HCA compressor (no gate) + indexer.
        let l20 = Dsv41LayerTensorNames::for_layer(&geom, 20).unwrap();
        assert!(l20.compressor_kv.is_some());
        assert!(l20.compressor_gate.is_none());
        assert!(l20.indexer_attn_q_b.is_some());
        assert!(l20.indexer_attn_k.is_some());

        // Layer 24: Level-2 indexer only, no compressor / index-key weights.
        let l24 = Dsv41LayerTensorNames::for_layer(&geom, 24).unwrap();
        assert!(l24.compressor_kv.is_none());
        assert!(l24.compressor_gate.is_none());
        assert!(l24.compressor_norm.is_none());
        assert_eq!(
            l24.indexer_attn_q_b.as_deref(),
            Some("blk.24.indexer.attn_q_b.weight")
        );
        assert_eq!(
            l24.indexer_proj.as_deref(),
            Some("blk.24.indexer.proj.weight")
        );
        assert!(l24.indexer_attn_k.is_none());
        assert!(l24.indexer_k_norm.is_none());

        // Layer 36: last indexer source; layer 37+ has no indexer.
        let l36 = Dsv41LayerTensorNames::for_layer(&geom, 36).unwrap();
        assert!(l36.indexer_attn_q_b.is_some());
        let l37 = Dsv41LayerTensorNames::for_layer(&geom, 37).unwrap();
        assert!(l37.indexer_attn_q_b.is_none());
        assert!(l37.compressor_kv.is_none());
        assert!(Dsv41LayerTensorNames::for_layer(&geom, 40).is_err());
    }

    #[test]
    fn hybrid_meta_hot_experts_parsing() {
        let meta = serde_json::json!({
            "hybrid": {
                "enabled": true,
                "hot_experts": [
                    [0, 2, 383],
                    [1],
                ]
            }
        });
        let masks = hybrid_hot_mask_from_meta(&meta, 2, 384).unwrap().unwrap();
        assert_eq!(masks.len(), 2);
        assert!(masks[0][0] && masks[0][2] && masks[0][383]);
        assert!(!masks[0][1]);
        assert!(masks[1][1] && !masks[1][0]);
        assert_eq!(masks[0].iter().filter(|&&h| h).count(), 3);
        assert_eq!(masks[1].iter().filter(|&&h| h).count(), 1);

        // No hybrid section -> None.
        assert!(hybrid_hot_mask_from_meta(&serde_json::json!({}), 2, 384)
            .unwrap()
            .is_none());
        // Disabled hybrid -> None.
        assert!(hybrid_hot_mask_from_meta(
            &serde_json::json!({"hybrid": {"enabled": false, "hot_experts": [[0]]}}),
            1,
            384
        )
        .unwrap()
        .is_none());

        // Object keyed by layer is also accepted.
        let obj_meta = serde_json::json!({
            "hybrid": {"enabled": true, "hot_experts": {"0": [4, 5]}}
        });
        let m = hybrid_hot_mask_from_meta(&obj_meta, 2, 384)
            .unwrap()
            .unwrap();
        assert!(m[0][4] && m[0][5] && !m[0][0]);
        assert!(!m[1].iter().any(|&h| h));

        // Malformed cases rejected.
        assert!(hybrid_hot_mask_from_meta(
            &serde_json::json!({"hybrid": {"hot_experts": [[384]]}}),
            1,
            384
        )
        .is_err());
        assert!(hybrid_hot_mask_from_meta(
            &serde_json::json!({"hybrid": {"hot_experts": [[0], [1]]}}),
            1,
            384
        )
        .is_err());
        assert!(hybrid_hot_mask_from_meta(
            &serde_json::json!({"hybrid": {"hot_experts": [[0, 0]]}}),
            1,
            384
        )
        .is_err());
        assert!(hybrid_hot_mask_from_meta(
            &serde_json::json!({"hybrid": {"hot_experts": "nope"}}),
            1,
            384
        )
        .is_err());
    }

    #[test]
    fn infer_hybrid_hot_mask_prefers_largest_blob() {
        let mut descs = uniform_descs(19);
        // First 5 experts are IQ2_XXS (larger), rest IQ1_S.
        for e in 0..5 {
            descs[e] = blob_desc(0, e, 16, 16, 16);
        }
        let mask = infer_hybrid_hot_mask(&descs);
        assert_eq!(mask.len(), 384);
        assert!(mask[..5].iter().all(|&h| h));
        assert!(mask[5..].iter().all(|&h| !h));
    }

    #[test]
    fn config_resolve_defaults_and_validation() {
        let geom = flash_1214_geometry();

        let c = Dsv41WeightsConfig::default().resolve(&geom).unwrap();
        assert_eq!(c.context_len, 131_072);
        assert_eq!(c.max_slots, 16);
        assert_eq!(c.ring_bytes_per_layer, 64 * MIB);
        assert_eq!(c.vram_reserve_bytes, DSV41_DEFAULT_VRAM_RESERVE_BYTES);
        assert_eq!(c.max_hot_per_layer, None);
        assert_eq!(c.kv_format, Dsv41KvFormat::Fp8);

        let tuned = Dsv41WeightsConfig::default()
            .with_ring_bytes(32 * MIB)
            .with_vram_reserve_bytes(2 * 1024 * MIB)
            .with_max_hot_per_layer(Some(260))
            .resolve(&geom)
            .unwrap();
        assert_eq!(tuned.ring_bytes_per_layer, 32 * MIB);
        assert_eq!(tuned.vram_reserve_bytes, 2 * 1024 * MIB);
        assert_eq!(tuned.max_hot_per_layer, Some(260));

        let c256 = Dsv41WeightsConfig::for_context(262_144)
            .resolve(&geom)
            .unwrap();
        assert_eq!(c256.max_slots, 8);

        let c1m = Dsv41WeightsConfig::for_context(1_048_576)
            .resolve(&geom)
            .unwrap();
        assert_eq!(c1m.max_slots, 2);

        let explicit = Dsv41WeightsConfig::for_context(131_072)
            .with_max_slots(64)
            .resolve(&geom)
            .unwrap();
        assert_eq!(explicit.max_slots, 64);

        let zero_ring = Dsv41WeightsConfig {
            ring_bytes_per_layer: 0,
            ..Default::default()
        }
        .resolve(&geom)
        .unwrap();
        assert_eq!(zero_ring.ring_bytes_per_layer, DEFAULT_RING_BYTES);

        assert!(Dsv41WeightsConfig::for_context(131_072)
            .with_max_slots(65)
            .resolve(&geom)
            .is_err());
        assert!(Dsv41WeightsConfig::for_context(2_000_000)
            .resolve(&geom)
            .is_err());
        assert!(Dsv41WeightsConfig {
            zipf_exponent: 0.0,
            ..Default::default()
        }
        .resolve(&geom)
        .is_err());
        assert!(Dsv41WeightsConfig {
            engram_sector_bytes: 1024,
            ..Default::default()
        }
        .resolve(&geom)
        .is_err());

        // A pack with a small native context auto-selects that context.
        let mut small = geom.clone();
        small.context_length = 8_192;
        let cs = Dsv41WeightsConfig::default().resolve(&small).unwrap();
        assert_eq!(cs.context_len, 8_192);
        assert_eq!(cs.max_slots, 16);
    }

    #[test]
    fn bf16_widening_is_exact_and_rejects_odd_lengths() {
        let bf16: Vec<u8> = [0x3f80u16, 0xbf80, 0x0000, 0x4000]
            .into_iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
        let f32_bytes = widen_bf16_to_f32_bytes(&bf16).unwrap();
        assert_eq!(f32_bytes.len(), 16);
        let vals: Vec<f32> = f32_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![1.0, -1.0, 0.0, 2.0]);
        assert!(widen_bf16_to_f32_bytes(&[0u8; 3]).is_err());
    }

    #[test]
    fn expert_descriptor_abi_layout() {
        assert_eq!(size_of::<ffi::Dsv41ExpertDesc>(), 40);
        let d = ffi::Dsv41ExpertDesc::default();
        assert_eq!(d.tier, 0);
        assert_eq!(d.ptr_gate, 0);
        assert_eq!(d.type_gate, 0);
    }

    #[test]
    fn kv_pool_config_for_context_defaults() {
        let c = Dsv41KvPoolConfig::for_context(131_072);
        assert_eq!(c.max_slots, 16);
        assert_eq!(c.format, Dsv41KvFormat::Fp8);
        let c256 = Dsv41KvPoolConfig::for_context(262_144).with_max_slots(8);
        assert_eq!(c256.max_slots, 8);
        let c32 = c.with_max_slots(32).with_format(Dsv41KvFormat::Fp16);
        assert_eq!(c32.max_slots, 32);
        assert_eq!(c32.format, Dsv41KvFormat::Fp16);
        let _ = (N_LAYERS, N_EXPERTS);
    }

    #[test]
    fn q5_k_scale_min_k4_packs_six_bit_scales() {
        let q = [1u8, 2, 3, 4, 1, 2, 3, 4, 0x15, 0x26, 0x37, 0x48];
        for j in 0..4usize {
            assert_eq!(
                q5_k_scale_min_k4(j, &q),
                (j as u8 + 1, j as u8 + 1),
                "low-half scale/min at j={j}"
            );
        }
        for j in 4..8usize {
            assert_eq!(
                q5_k_scale_min_k4(j, &q),
                (j as u8 + 1, (j - 3) as u8),
                "high-half scale/min at j={j}"
            );
        }
        // Upper 2 bits of the low-half bytes feed bits 4..5 of the high-half scales/mins.
        let q2 = [
            0x41u8, 0x82, 0xc3, 0x04, 0x11, 0x22, 0x33, 0x44, 0x05, 0x06, 0x07, 0x08,
        ];
        assert_eq!(q5_k_scale_min_k4(4, &q2), (5 | 16, 0));
        assert_eq!(q5_k_scale_min_k4(5, &q2), (6 | 32, 0));
        assert_eq!(q5_k_scale_min_k4(6, &q2), (7 | 48, 0));
        assert_eq!(q5_k_scale_min_k4(7, &q2), (8, 16));
    }

    #[test]
    fn q5_k_dequant_matches_ggml_reference() {
        let mut block = vec![0u8; Q5_K_BLOCK_BYTES];
        // d = 0.5 (f16 0x3800), dmin = 0.25 (f16 0x3400).
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
        // Sub-blocks j=0..3: sc=1..4, m=1..4; j=4..7: sc=5..8, m=1..4.
        block[4..16].copy_from_slice(&[1, 2, 3, 4, 1, 2, 3, 4, 0x15, 0x26, 0x37, 0x48]);
        for l in 0..32usize {
            block[16 + l] = ((l * 37 + 5) & 0xff) as u8;
        }
        for l in 0..128usize {
            block[48 + l] = ((l * 13 + 7) & 0xff) as u8;
        }
        let mut got = [0.0f32; Q5_K_BLOCK_VALUES];
        dequantize_q5_k_block(&block, &mut got).unwrap();

        let sc = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mn = [1u8, 2, 3, 4, 1, 2, 3, 4];
        let d = 0.5f32;
        let dmin = 0.25f32;
        let qh = &block[16..48];
        for j in 0..4usize {
            let ql = &block[48 + j * 32..48 + (j + 1) * 32];
            let u1 = 1u8 << (2 * j);
            let u2 = 2u8 << (2 * j);
            for l in 0..32usize {
                let q_lo = (ql[l] & 0xF) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                let want_lo = d * sc[2 * j] as f32 * q_lo - dmin * mn[2 * j] as f32;
                let idx_lo = j * 64 + l;
                assert!(
                    (got[idx_lo] - want_lo).abs() < 1e-6,
                    "q5_k lo mismatch at {idx_lo}: got {} want {want_lo}",
                    got[idx_lo]
                );
                let q_hi = (ql[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                let want_hi = d * sc[2 * j + 1] as f32 * q_hi - dmin * mn[2 * j + 1] as f32;
                let idx_hi = j * 64 + 32 + l;
                assert!(
                    (got[idx_hi] - want_hi).abs() < 1e-6,
                    "q5_k hi mismatch at {idx_hi}: got {} want {want_hi}",
                    got[idx_hi]
                );
            }
        }

        // Multi-block dequantization preserves block order and length.
        let raw = [block.clone(), block.clone()].concat();
        let vals = dequantize_q5_k(&raw).unwrap();
        assert_eq!(vals.len(), 2 * Q5_K_BLOCK_VALUES);
        assert_eq!(&vals[..Q5_K_BLOCK_VALUES], &got[..]);
        assert_eq!(&vals[Q5_K_BLOCK_VALUES..], &got[..]);
        assert!(dequantize_q5_k(&block[..Q5_K_BLOCK_BYTES - 1]).is_err());

        // Zero scales/mins produce zeros (no NaN from unused bytes).
        let zero = [0u8; Q5_K_BLOCK_BYTES];
        let mut out = [0.0f32; Q5_K_BLOCK_VALUES];
        dequantize_q5_k_block(&zero, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q8_0_soa_layout_matches_dense_kernel_contract() {
        let rows = 2usize;
        let cols = 64usize;
        let mut vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                vals[r * cols + c] = ((r * cols + c) as f32 - 40.0) * 0.25;
            }
        }
        let soa = f32_to_q8_0_soa(&vals, rows, cols).unwrap();
        let blocks = rows * cols / 32;
        assert_eq!(soa.len(), blocks * 32 + blocks * 2);
        let (qs, ds) = soa.split_at(blocks * 32);
        for r in 0..rows {
            for b in 0..cols / 32 {
                let bi = r * (cols / 32) + b;
                let d = fp16_to_f32(u16::from_le_bytes([ds[bi * 2], ds[bi * 2 + 1]]));
                for j in 0..32 {
                    let got = d * (qs[bi * 32 + j] as i8) as f32;
                    let want = vals[r * cols + b * 32 + j];
                    assert!(
                        (got - want).abs() <= d.max(1e-3),
                        "q8_0 SoA mismatch at row {r} block {b} j {j}: got {got} want {want}"
                    );
                }
            }
        }
        assert!(f32_to_q8_0_soa(&vals, rows, 48).is_err());
        assert!(f32_to_q8_0_soa(&vals[..vals.len() - 1], rows, cols).is_err());
    }

    #[test]
    fn hot_fit_proves_zero_oom_on_real_11_81_gib_dense_iq1m_profile() {
        let total = (95.59 * GIB) as u64;
        let dense = (11.81 * GIB) as u64;
        let kv = 16 * 132_925_960u64;
        let rings = 40 * 64 * MIB;
        let scratch = DSV41_SCRATCH_RESERVE_BYTES;
        let reserve = DSV41_DEFAULT_VRAM_RESERVE_BYTES;
        let avail = total - dense - kv - rings - scratch - reserve;
        // Mixed IQ1_M-pack average from the audit: 7,458,048 B/expert.
        let blob = 7_458_048u64;
        let layers = vec![vec![blob; N_EXPERTS]; N_LAYERS];
        let fit = fit_hot_experts_to_actual_vram_budget(&layers, avail, None).unwrap();
        assert!(fit.feasible);
        assert_eq!(
            fit.hot_experts_total,
            fit.hot_experts_per_layer.iter().sum::<usize>()
        );
        assert!(fit.hot_bytes <= avail);
        assert!(avail - fit.hot_bytes < blob);
        let min = *fit.hot_experts_per_layer.iter().min().unwrap();
        let max = *fit.hot_experts_per_layer.iter().max().unwrap();
        assert!(max - min <= 1);
        assert!(
            min >= 255 && max <= 275,
            "IQ1_M hot/layer {min}..{max} outside 255..=275"
        );
        let cold_gib = fit.cold_bytes as f64 / GIB;
        assert!(
            cold_gib > 30.0 && cold_gib < 34.5,
            "cold pinned RAM {cold_gib:.2} GiB outside 30..=34.5"
        );
        let allocated = dense + kv + rings + scratch + fit.hot_bytes;
        assert!(
            allocated <= total - reserve,
            "allocated {allocated} B > total-reserve {} B",
            total - reserve
        );
        assert!((allocated as f64 / GIB) < 95.59);
        // The old 330 hot/layer plan would have needed ~108 GiB and OOMed.
        let legacy = dense + kv + rings + 40 * 330 * 7_741_440;
        assert!(legacy as f64 / GIB > 100.0);
    }

    #[test]
    fn hot_fit_uses_actual_mixed_per_layer_blob_sizes() {
        let blob_for = |type_id: i32| -> u64 {
            match type_id {
                19 => 6_912_000,  // IQ1_S
                29 => 7_741_440,  // IQ1_M
                16 => 9_123_840,  // IQ2_XXS
                22 => 11_335_680, // IQ2_S
                other => panic!("unexpected type {other}"),
            }
        };
        let mut layers = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            let mut blobs = Vec::with_capacity(N_EXPERTS);
            for e in 0..N_EXPERTS {
                let ty = match l {
                    0..=16 => 19,
                    17..=18 => {
                        if e % 4 == 0 {
                            22
                        } else {
                            19
                        }
                    }
                    19..=25 => {
                        if e % 2 == 0 {
                            16
                        } else {
                            19
                        }
                    }
                    26..=27 => {
                        if e % 2 == 0 {
                            29
                        } else {
                            19
                        }
                    }
                    28..=34 => {
                        if e % 2 == 0 {
                            16
                        } else {
                            29
                        }
                    }
                    35..=37 => {
                        if e % 2 == 0 {
                            29
                        } else {
                            19
                        }
                    }
                    _ => {
                        if e % 3 == 0 {
                            22
                        } else {
                            16
                        }
                    }
                };
                blobs.push(blob_for(ty));
            }
            layers.push(blobs);
        }
        let total = (95.59 * GIB) as u64;
        let dense = (11.81 * GIB) as u64;
        let kv = 16 * 132_925_960u64;
        let rings = 40 * 64 * MIB;
        let scratch = DSV41_SCRATCH_RESERVE_BYTES;
        let reserve = DSV41_DEFAULT_VRAM_RESERVE_BYTES;
        let avail = total - dense - kv - rings - scratch - reserve;
        let fit = fit_hot_experts_to_actual_vram_budget(&layers, avail, None).unwrap();
        assert!(fit.feasible);
        assert!(fit.hot_bytes <= avail);
        let recomputed: u64 = layers
            .iter()
            .zip(fit.hot_experts_per_layer.iter())
            .map(|(blobs, &count)| blobs[..count].iter().sum::<u64>())
            .sum();
        assert_eq!(fit.hot_bytes, recomputed);
        let min = *fit.hot_experts_per_layer.iter().min().unwrap();
        let max = *fit.hot_experts_per_layer.iter().max().unwrap();
        assert!(
            min < max,
            "mixed blob sizes must change per-layer hot counts"
        );
        let allocated = dense + kv + rings + scratch + fit.hot_bytes;
        assert!(allocated <= total - reserve);
        // Cold tier must fit the 62 GiB host with its 12 GiB reserve.
        let ram_usable = TierBudget::rtx_pro_6000_multi_session(16, 131_072).usable_ram_bytes();
        assert!(fit.cold_bytes <= ram_usable);
    }

    #[test]
    fn hot_fit_respects_cap_budget_and_rejects_bad_inputs() {
        let layers = vec![vec![10_000_000u64; 4], vec![1_000_000u64; 4]];
        let fit = fit_hot_experts_to_actual_vram_budget(&layers, 12_000_000, Some(2)).unwrap();
        assert_eq!(fit.hot_experts_per_layer, vec![1, 2]);
        assert_eq!(fit.hot_experts_total, 3);
        assert_eq!(fit.hot_bytes, 12_000_000);
        assert_eq!(fit.vram_free_after, 0);
        assert_eq!(fit.cold_experts_total, 5);
        assert_eq!(fit.cold_bytes, 44_000_000 - 12_000_000);

        // Per-layer cap applies even when budget is unlimited.
        let capped = fit_hot_experts_to_actual_vram_budget(&layers, u64::MAX, Some(1)).unwrap();
        assert_eq!(capped.hot_experts_per_layer, vec![1, 1]);
        assert_eq!(capped.hot_experts_total, 2);

        // Zero budget is feasible=false rather than an overflow/panic.
        let empty = fit_hot_experts_to_actual_vram_budget(&layers, 0, None).unwrap();
        assert!(!empty.feasible);
        assert_eq!(empty.hot_experts_total, 0);
        assert_eq!(empty.hot_bytes, 0);
        assert_eq!(empty.cold_bytes, 44_000_000);

        assert!(fit_hot_experts_to_actual_vram_budget(&[], 1, None).is_err());
        assert!(fit_hot_experts_to_actual_vram_budget(&[vec![]], 1, None).is_err());
        assert!(fit_hot_experts_to_actual_vram_budget(&[vec![0u64]], 1, None).is_err());
    }
}
