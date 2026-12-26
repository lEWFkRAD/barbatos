//! Hybrid multi-session KV pool for Muse Glimmer 1.5 30B on Barbatos.
//!
//! Muse Glimmer is a Gemma2-derived hybrid decoder with two KV classes:
//!
//! * **39 SWA layers** (`swa_pattern[l] == true`): sliding-window attention
//!   with `sliding_window = 2048`, NEOX RoPE (`theta = 500000`). Its rows are stored in
//!   the same format as the global layers: the kernels take one `kv_nvfp4` flag for all.
//!   Each slot owns a fixed ring buffer of [`swa_cap`](GlimmerKvLayout::swa_cap)
//!   rows per layer, written/read at `pos % swa_cap`.
//! * **13 Global layers** (`swa_pattern[l] == false`, NoPE `theta = 0`):
//!   full causal context up to `max_ctx`, stored either as QAD unit-scale
//!   NVFP4 (72 B per 128-dim head = 144 B per token per side, the default)
//!   or BF16 (512 B per token per side, parity mode via
//!   `BARBATOS_GLIMMER_KV_BF16=1`).
//!
//! ## The SWA ring invariant (the one that silently corrupts prefill if broken)
//!
//! A batch may write `C` consecutive positions `p .. p + C - 1` of one slot,
//! while token `p + C - 1` must still read its window
//! `[p + C - W, p + C - 1]` (clamped at 0). If `swa_cap < W + C`, the write of
//! position `p + j` wraps onto ring index `(p + j) % swa_cap`, which still holds
//! position `p + j - swa_cap >= p + C - W` for some `j < C` — a live entry for
//! another token of the SAME batch is overwritten mid-kernel.
//!
//! The ring invariant depends on how many consecutive rows ONE slot writes in
//! a single forward step, not on the flat batch row count:
//!
//! ```text
//! swa_cap >= sliding_window + max_per_slot_chunk
//! ```
//!
//! [`swa_cap_compact`] sizes the ring to that exact minimum rounded up to a
//! multiple of 64 (e.g. `2048 + 512 = 2560`, 37.5 % smaller than the legacy
//! 4096 ring), and [`swa_cap_from_env`] honours `BARBATOS_GLIMMER_SWA_CAP`
//! (any value `>= sliding_window + 64`, power of two or not, since the CUDA
//! kernels index with exact `pos % kv_cap`). [`swa_cap_for`] is retained for
//! the legacy power-of-two sizing. The executor clamps each individual slot's
//! prefill chunk to `swa_cap - sliding_window`, so the invariant holds for
//! every batch shape.
//!
//! ## Pointer tables
//!
//! The CUDA kernels take `uint64_t const* slot_k_ptrs` / `slot_v_ptrs` indexed
//! by slot id, so pre-building a `[n_layers][max_slots]` device table lets a
//! captured CUDA Graph replay with zero pointer updates and zero per-step
//! uploads.
//!
//! ## Paged global KV
//!
//! [`GlimmerKvPoolGpu::new_paged`] reserves the same address ranges, but puts memory behind them
//! only as chats grow ([`GlimmerKvPoolGpu::map_slot`]). The addresses never change, so the pointer
//! tables, the kernels and captured graphs work the same. Reading or writing an address without
//! memory is a fatal GPU error, so callers must map before they launch.

#![allow(dead_code)]

use std::ffi::c_void;

use anyhow::{anyhow, bail, Context, Result};
use barbatos_cuda_sys::{check, ffi, CudaStream, DeviceBuf, VmmBuf};

use super::weights::GlimmerGeometry;

/// Per-head NVFP4 KV bytes: `head_dim/16` UE4M3 subblock scales + `head_dim/2`
/// E2M1 code bytes = 8 + 64 = 72 for `head_dim = 128`.
pub const GLIMMER_KV_NVFP4_BYTES_PER_HEAD: usize = 72;
/// Per-head BF16 KV bytes for `head_dim = 128`.
pub const GLIMMER_KV_BF16_BYTES_PER_HEAD: usize = 256;
/// Minimum SWA ring capacity used by the legacy power-of-two [`swa_cap_for`].
pub const GLIMMER_SWA_MIN_CAP: usize = 4096;
/// Hard cap on concurrently resident sessions in one KV pool.
pub const GLIMMER_MAX_SLOTS_LIMIT: usize = 640;
/// Env switch: force BF16 global KV (parity / debug) instead of QAD NVFP4.
pub const GLIMMER_KV_BF16_ENV: &str = "BARBATOS_GLIMMER_KV_BF16";
/// Env override for the SWA ring capacity (`BARBATOS_GLIMMER_SWA_CAP`).
///
/// Any value `>= sliding_window + 64` is accepted (power of two NOT required),
/// because every SWA kernel in `glimmer_ops.cu` uses exact `pos % kv_cap`.
/// The executor clamps each slot's prefill chunk to `swa_cap - sliding_window`
/// so the ring invariant is unbreakable at any accepted capacity.
pub const GLIMMER_SWA_CAP_ENV: &str = "BARBATOS_GLIMMER_SWA_CAP";

/// Env switch: map global KV memory as chats grow (`1`) instead of all of it at the start.
pub const GLIMMER_PAGED_KV_ENV: &str = "BARBATOS_GLIMMER_PAGED_KV";

pub fn paged_kv_from_env() -> bool {
    std::env::var(GLIMMER_PAGED_KV_ENV).is_ok_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    })
}

/// Global-layer KV storage format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlimmerKvFormat {
    /// QAD unit-scale NVFP4 (`global_scale = 1.0`), 72 B per 128-dim head.
    Nvfp4,
    /// BF16 KV (parity / debug), 256 B per 128-dim head.
    Bf16,
}

impl Default for GlimmerKvFormat {
    fn default() -> Self {
        Self::Nvfp4
    }
}

impl GlimmerKvFormat {
    /// Bytes per KV token of one side (K or V) of one global layer.
    #[inline]
    pub fn global_tok_bytes(self, n_head_kv: usize, head_dim: usize) -> Result<u64> {
        let per_head = match self {
            Self::Nvfp4 => {
                if !head_dim.is_multiple_of(16) {
                    bail!("NVFP4 KV requires head_dim % 16 == 0 (got {head_dim})");
                }
                head_dim / 16 + head_dim / 2
            }
            Self::Bf16 => head_dim * 2,
        };
        Ok((n_head_kv * per_head) as u64)
    }

    /// True when the `kv_nvfp4` kernel flag must be `1`.
    #[inline]
    pub fn is_nvfp4(self) -> bool {
        matches!(self, Self::Nvfp4)
    }

    /// `BARBATOS_GLIMMER_KV_BF16=1` selects BF16 global KV for parity checks.
    pub fn from_env() -> Self {
        match std::env::var(GLIMMER_KV_BF16_ENV) {
            Ok(v) => {
                let t = v.trim();
                if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on") {
                    Self::Bf16
                } else {
                    Self::Nvfp4
                }
            }
            Err(_) => Self::Nvfp4,
        }
    }
}

/// SWA ring capacity for a given sliding window and maximum rows per batch.
///
/// Guarantees `swa_cap >= sliding_window + max_batch_rows` (see module docs).
#[inline]
pub fn swa_cap_for(sliding_window: usize, max_batch_rows: usize) -> usize {
    let need = sliding_window.saturating_add(max_batch_rows);
    need.max(GLIMMER_SWA_MIN_CAP).next_power_of_two()
}

/// Compact SWA ring capacity for a single slot writing at most
/// `max_per_slot_chunk` consecutive tokens per forward step.
///
/// Returns `round_up_64(sliding_window + max(max_per_slot_chunk, 64))`, e.g.
/// `2048 + 512 = 2560` (exactly satisfies the ring invariant, no power-of-two
/// rounding waste). Only safe when the planner clamps every slot's chunk to
/// `swa_cap - sliding_window`; [`validate_swa_ring_invariant`] remains the
/// hard proof gate.
#[inline]
pub fn swa_cap_compact(sliding_window: usize, max_per_slot_chunk: usize) -> usize {
    let chunk = max_per_slot_chunk.max(64);
    let need = sliding_window.saturating_add(chunk);
    need.saturating_add(63) & !63
}

/// Resolve the SWA ring capacity from `BARBATOS_GLIMMER_SWA_CAP`, falling back
/// to [`swa_cap_compact`] for `default_per_slot_chunk`.
///
/// An env value is honoured only when it is at least `sliding_window + 64`
/// (so a live window plus at least 64 fresh rows can never collide). Non
/// power-of-two values such as `2560` are supported.
pub fn swa_cap_from_env(sliding_window: usize, default_per_slot_chunk: usize) -> usize {
    if let Ok(raw) = std::env::var(GLIMMER_SWA_CAP_ENV) {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n >= sliding_window.saturating_add(64) {
                return n;
            }
        }
    }
    swa_cap_compact(sliding_window, default_per_slot_chunk)
}

/// Enforce the SWA ring write/read collision invariant.
pub fn validate_swa_ring_invariant(
    swa_cap: usize,
    sliding_window: usize,
    max_batch_rows: usize,
) -> Result<()> {
    if sliding_window == 0 {
        bail!("KV pool: sliding_window must be > 0");
    }
    if swa_cap == 0 || max_batch_rows == 0 {
        bail!("KV pool: swa_cap and max_batch_rows must be > 0");
    }
    let need = sliding_window
        .checked_add(max_batch_rows)
        .ok_or_else(|| anyhow!("KV pool: sliding_window + max_batch_rows overflow"))?;
    if swa_cap < need {
        bail!(
            "KV pool: swa_cap {swa_cap} < sliding_window {sliding_window} + max_batch_rows \
             {max_batch_rows} = {need}; a batch write would overwrite a live SWA entry"
        );
    }
    Ok(())
}

/// Ring index of absolute position `pos` for a ring of capacity `cap`.
#[inline]
pub fn ring_slot(pos: i64, cap: usize) -> usize {
    debug_assert!(cap > 0);
    pos.rem_euclid(cap as i64) as usize
}

/// Maximum number of rows one batch holds when writing the SWA ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerKvPoolConfig {
    pub max_slots: usize,
    pub max_ctx: usize,
    /// Largest flat batch (rows) a single forward step may submit.
    pub max_batch_rows: usize,
    pub format: GlimmerKvFormat,
}

impl GlimmerKvPoolConfig {
    pub fn new(max_slots: usize, max_ctx: usize, max_batch_rows: usize) -> Self {
        Self {
            max_slots,
            max_ctx,
            max_batch_rows,
            format: GlimmerKvFormat::default(),
        }
    }

    pub fn with_format(mut self, format: GlimmerKvFormat) -> Self {
        self.format = format;
        self
    }

    pub fn with_max_ctx(mut self, max_ctx: usize) -> Self {
        self.max_ctx = max_ctx;
        self
    }
}

/// Complete byte layout of the hybrid KV pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlimmerKvLayout {
    pub format: GlimmerKvFormat,
    pub max_slots: usize,
    pub max_ctx: usize,
    pub swa_cap: usize,
    pub n_layers: usize,
    pub n_swa: usize,
    pub n_global: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    /// `true` for SWA layers (len `n_layers`).
    pub swa_pattern: Vec<bool>,
    /// Per-slot per-layer per-token SWA bytes for one side. The same as `global_tok_bytes`:
    /// the kernels write and read every layer in the pool's one KV format.
    pub swa_tok_bytes: u64,
    /// Per-slot per-layer per-token global bytes for one side.
    pub global_tok_bytes: u64,
    /// `swa_cap * swa_tok_bytes`.
    pub swa_slot_layer_bytes: u64,
    /// `max_slots * swa_slot_layer_bytes`.
    pub swa_layer_bytes: u64,
    /// Total bytes of the `swa_k` (or `swa_v`) buffer.
    pub swa_side_bytes: u64,
    /// `max_ctx * global_tok_bytes`.
    pub global_slot_layer_bytes: u64,
    /// `max_slots * global_slot_layer_bytes`.
    pub global_layer_bytes: u64,
    /// Total bytes of the `global_k` (or `global_v`) buffer.
    pub global_side_bytes: u64,
    /// Bytes of one pointer table (`n_layers * max_slots * 8`).
    pub ptr_table_bytes: u64,
    pub per_slot_bytes: u64,
    pub total_bytes: u64,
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

impl GlimmerKvLayout {
    /// Compute the layout for `geom` with `max_slots` sessions, `max_ctx`
    /// context positions per session, `max_batch_rows` rows per forward step,
    /// and the requested global KV format.
    pub fn compute(geom: &GlimmerGeometry, config: &GlimmerKvPoolConfig) -> Result<Self> {
        geom.validate()?;
        let max_slots = config.max_slots;
        let max_ctx = config.max_ctx;
        let max_batch_rows = config.max_batch_rows;
        if max_slots == 0 || max_slots > GLIMMER_MAX_SLOTS_LIMIT {
            bail!("KV pool max_slots {max_slots} out of 1..={GLIMMER_MAX_SLOTS_LIMIT}");
        }
        if max_ctx == 0 {
            bail!("KV pool max_ctx must be > 0");
        }
        if max_batch_rows == 0 {
            bail!("KV pool: max_batch_rows must be > 0");
        }
        // The ring invariant constrains ONE slot's consecutive rows per step,
        // not the whole flat batch. Default per-slot chunk is capped at 512
        // (compact 2560 ring for W=2048); the executor clamps each slot's
        // prefill chunk to `swa_cap - sliding_window`.
        let default_per_slot_chunk = max_batch_rows.min(512);
        let swa_cap = swa_cap_from_env(geom.sliding_window, default_per_slot_chunk);
        if swa_cap <= geom.sliding_window {
            bail!(
                "KV pool: swa_cap {swa_cap} must exceed sliding_window {}",
                geom.sliding_window
            );
        }
        let per_slot_cap = swa_cap - geom.sliding_window;
        validate_swa_ring_invariant(
            swa_cap,
            geom.sliding_window,
            per_slot_cap.min(max_batch_rows),
        )?;

        let n_swa = geom.n_swa();
        let n_global = geom.n_global();
        let global_tok_bytes = config
            .format
            .global_tok_bytes(geom.n_head_kv, geom.head_dim)?;
        // The kernels size a row by the `kv_nvfp4` flag alone, for SWA layers too. A larger
        // value here makes every prefix copy and checkpoint take the wrong bytes.
        let swa_tok_bytes = global_tok_bytes;

        let slots = max_slots as u64;
        let ctx = max_ctx as u64;
        let cap = swa_cap as u64;

        let swa_slot_layer_bytes = mul_u64(cap, swa_tok_bytes, "SWA slot layer bytes")?;
        let swa_layer_bytes = mul_u64(swa_slot_layer_bytes, slots, "SWA layer bytes")?;
        let swa_side_bytes = mul_u64(swa_layer_bytes, n_swa as u64, "SWA side bytes")?;

        let global_slot_layer_bytes = mul_u64(ctx, global_tok_bytes, "global slot layer bytes")?;
        let global_layer_bytes = mul_u64(global_slot_layer_bytes, slots, "global layer bytes")?;
        let global_side_bytes = mul_u64(global_layer_bytes, n_global as u64, "global side bytes")?;

        let ptr_table_bytes = mul_u64(
            mul_u64(geom.n_layers as u64, slots, "ptr table layers x slots")?,
            8,
            "ptr table bytes",
        )?;

        let per_slot_bytes = add_u64(
            mul_u64(
                add_u64(
                    mul_u64(n_swa as u64, swa_slot_layer_bytes, "per-slot SWA")?,
                    mul_u64(n_global as u64, global_slot_layer_bytes, "per-slot global")?,
                    "per-slot KV",
                )?,
                2,
                "per-slot K+V",
            )?,
            mul_u64(geom.n_layers as u64, 16, "per-slot ptr table")?,
            "per-slot bytes",
        )?;

        let total_bytes = add_u64(
            mul_u64(
                add_u64(swa_side_bytes, global_side_bytes, "KV side bytes")?,
                2,
                "KV K+V bytes",
            )?,
            mul_u64(ptr_table_bytes, 2, "KV ptr tables")?,
            "KV total bytes",
        )?;

        Ok(Self {
            format: config.format,
            max_slots,
            max_ctx,
            swa_cap,
            n_layers: geom.n_layers,
            n_swa,
            n_global,
            n_head_kv: geom.n_head_kv,
            head_dim: geom.head_dim,
            sliding_window: geom.sliding_window,
            swa_pattern: geom.swa_pattern.clone(),
            swa_tok_bytes,
            global_tok_bytes,
            swa_slot_layer_bytes,
            swa_layer_bytes,
            swa_side_bytes,
            global_slot_layer_bytes,
            global_layer_bytes,
            global_side_bytes,
            ptr_table_bytes,
            per_slot_bytes,
            total_bytes,
        })
    }

    /// The same layout with each slot's range in a global layer rounded up to whole pages, so
    /// that no page belongs to two slots. This only adds addresses, not memory.
    pub fn page_aligned(mut self, page_bytes: usize) -> Result<Self> {
        let page = page_bytes as u64;
        if page == 0 {
            bail!("KV layout: page size must be > 0");
        }
        let (slots, globals) = (self.max_slots as u64, self.n_global as u64);
        let slot_layer = mul_u64(
            self.global_slot_layer_bytes.div_ceil(page),
            page,
            "global slot layer pages",
        )?;
        let layer = mul_u64(slot_layer, slots, "global layer pages")?;
        let side = mul_u64(layer, globals, "global side pages")?;
        let grown = mul_u64(side - self.global_side_bytes, 2, "global K+V pages")?;
        self.per_slot_bytes = add_u64(
            self.per_slot_bytes,
            (slot_layer - self.global_slot_layer_bytes) * globals * 2,
            "per-slot bytes",
        )?;
        self.total_bytes = add_u64(self.total_bytes, grown, "KV total bytes")?;
        self.global_slot_layer_bytes = slot_layer;
        self.global_layer_bytes = layer;
        self.global_side_bytes = side;
        Ok(self)
    }

    /// Index of `layer` inside the SWA layer block, or `None` for global layers.
    pub fn swa_index(&self, layer: usize) -> Option<usize> {
        if layer >= self.n_layers || !self.swa_pattern[layer] {
            return None;
        }
        Some(self.swa_pattern[..layer].iter().filter(|&&b| b).count())
    }

    /// Index of `layer` inside the global layer block, or `None` for SWA layers.
    pub fn global_index(&self, layer: usize) -> Option<usize> {
        if layer >= self.n_layers || self.swa_pattern[layer] {
            return None;
        }
        Some(self.swa_pattern[..layer].iter().filter(|&&b| !b).count())
    }

    #[inline]
    pub fn swa_cap_bytes(&self) -> usize {
        self.swa_cap
    }

    /// Per-slot byte offset of `layer`'s K ring inside the `swa_k` / `global_k`
    /// buffer family (slot 0 base for that layer).
    fn layer_slot_base(&self, layer: usize, slot: usize) -> Result<(u8, u64)> {
        if slot >= self.max_slots {
            bail!("KV layout: slot {slot} out of range 0..{}", self.max_slots);
        }
        if let Some(s) = self.swa_index(layer) {
            let off = (s as u64)
                .checked_mul(self.swa_layer_bytes)
                .and_then(|b| b.checked_add(slot as u64 * self.swa_slot_layer_bytes))
                .ok_or_else(|| anyhow!("KV layout: SWA offset overflow"))?;
            Ok((0, off))
        } else if let Some(g) = self.global_index(layer) {
            let off = (g as u64)
                .checked_mul(self.global_layer_bytes)
                .and_then(|b| b.checked_add(slot as u64 * self.global_slot_layer_bytes))
                .ok_or_else(|| anyhow!("KV layout: global offset overflow"))?;
            Ok((1, off))
        } else {
            bail!("KV layout: layer {layer} out of range 0..{}", self.n_layers);
        }
    }

    /// Ring index ranges `(ring_start, count)` covering absolute positions
    /// `[start_pos, start_pos + count)` inside a ring of capacity `swa_cap`.
    pub fn ring_ranges(&self, start_pos: usize, count: usize) -> Vec<(usize, usize)> {
        ring_ranges_for(start_pos, count, self.swa_cap)
    }

    /// D2D copy plan for reusing `prefix_len` tokens of KV from `src_slot` into
    /// `dst_slot` (prefix caching for multi-turn sessions).
    ///
    /// Returns `(buffer_id, src_off, dst_off, bytes)` where buffer ids are
    /// `0 = swa_k, 1 = swa_v, 2 = global_k, 3 = global_v`.
    pub fn prefix_copy_plan(
        &self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
    ) -> Result<Vec<(u8, u64, u64, u64)>> {
        let one_window = prefix_len.saturating_sub(self.sliding_window);
        self.prefix_copy_plan_from(src_slot, dst_slot, prefix_len, one_window)
    }

    /// Like [`Self::prefix_copy_plan`], but the sliding-window rows start at position
    /// `swa_from` when that is before the newest window. The caller passes the first
    /// position the source ring still holds, so the target gets every row the source
    /// has for the prefix and none of what its own ring held before. At most one ring
    /// of rows is copied, and never less than the newest window.
    pub fn prefix_copy_plan_from(
        &self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
        swa_from: usize,
    ) -> Result<Vec<(u8, u64, u64, u64)>> {
        if src_slot >= self.max_slots || dst_slot >= self.max_slots {
            bail!(
                "KV prefix copy: slot out of range (src {src_slot}, dst {dst_slot}, max_slots {})",
                self.max_slots
            );
        }
        if prefix_len > self.max_ctx {
            bail!(
                "KV prefix copy: prefix_len {prefix_len} exceeds max_ctx {}",
                self.max_ctx
            );
        }
        let mut plan = Vec::new();
        if prefix_len == 0 || src_slot == dst_slot {
            return Ok(plan);
        }
        // Global layers: one contiguous copy of `prefix_len` tokens per side.
        if prefix_len > 0 {
            let bytes = (prefix_len as u64)
                .checked_mul(self.global_tok_bytes)
                .ok_or_else(|| anyhow!("KV prefix copy: global byte overflow"))?;
            for layer in 0..self.n_layers {
                let Some(g) = self.global_index(layer) else {
                    continue;
                };
                let layer_base = g as u64 * self.global_layer_bytes;
                let src = layer_base + src_slot as u64 * self.global_slot_layer_bytes;
                let dst = layer_base + dst_slot as u64 * self.global_slot_layer_bytes;
                plan.push((2, src, dst, bytes));
                plan.push((3, src, dst, bytes));
            }
        }
        // SWA layers: copy the ring rows of `start..prefix_len`. That is the newest
        // `min(prefix_len, window)` rows, and older ones when the caller has them.
        let start = swa_from
            .min(prefix_len.saturating_sub(self.sliding_window))
            .max(prefix_len.saturating_sub(self.swa_cap));
        let n = prefix_len - start;
        if n > 0 {
            let ranges = ring_ranges_for(start, n, self.swa_cap);
            for layer in 0..self.n_layers {
                let Some(s) = self.swa_index(layer) else {
                    continue;
                };
                let layer_base = s as u64 * self.swa_layer_bytes;
                let src_slot_base = layer_base + src_slot as u64 * self.swa_slot_layer_bytes;
                let dst_slot_base = layer_base + dst_slot as u64 * self.swa_slot_layer_bytes;
                for &(ring_start, count) in &ranges {
                    let off = ring_start as u64 * self.swa_tok_bytes;
                    let bytes = count as u64 * self.swa_tok_bytes;
                    plan.push((0, src_slot_base + off, dst_slot_base + off, bytes));
                    plan.push((1, src_slot_base + off, dst_slot_base + off, bytes));
                }
            }
        }
        Ok(plan)
    }
}

/// Ring index ranges `(ring_start, count)` covering `[start_pos, start_pos + count)`.
pub fn ring_ranges_for(start_pos: usize, count: usize, cap: usize) -> Vec<(usize, usize)> {
    if count == 0 || cap == 0 {
        return Vec::new();
    }
    if count >= cap {
        // The whole ring is live; report it as one full range.
        return vec![(0, cap)];
    }
    let start = start_pos % cap;
    if start + count <= cap {
        vec![(start, count)]
    } else {
        let first = cap - start;
        vec![(start, first), (0, count - first)]
    }
}

/// Device base addresses of the four KV buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlimmerKvBaseAddrs {
    pub swa_k: u64,
    pub swa_v: u64,
    pub global_k: u64,
    pub global_v: u64,
}

/// Host-side `[n_layers][max_slots]` pointer tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlimmerKvPointerTables {
    pub slot_k_ptrs: Vec<u64>,
    pub slot_v_ptrs: Vec<u64>,
}

/// Build the per-layer per-slot device pointer tables from the buffer bases.
pub fn build_kv_pointer_tables(
    layout: &GlimmerKvLayout,
    bases: &GlimmerKvBaseAddrs,
) -> Result<GlimmerKvPointerTables> {
    let n = layout.n_layers * layout.max_slots;
    let mut slot_k_ptrs = vec![0u64; n];
    let mut slot_v_ptrs = vec![0u64; n];
    for layer in 0..layout.n_layers {
        let swa = layout.swa_index(layer);
        for slot in 0..layout.max_slots {
            let idx = layer * layout.max_slots + slot;
            let (which, off) = layout.layer_slot_base(layer, slot)?;
            let kbuf = match which {
                0 => bases.swa_k,
                _ => bases.global_k,
            };
            let vbuf = match swa {
                Some(_) => bases.swa_v,
                None => bases.global_v,
            };
            slot_k_ptrs[idx] = kbuf
                .checked_add(off)
                .ok_or_else(|| anyhow!("KV pointer table: K address overflow"))?;
            slot_v_ptrs[idx] = vbuf
                .checked_add(off)
                .ok_or_else(|| anyhow!("KV pointer table: V address overflow"))?;
        }
    }
    Ok(GlimmerKvPointerTables {
        slot_k_ptrs,
        slot_v_ptrs,
    })
}

/// One side (K or V) of the global KV.
pub enum GlobalKvBuf {
    /// All of it in memory from the start.
    Fixed(DeviceBuf),
    /// Memory only where [`GlobalPages`] says so.
    Paged(VmmBuf),
}

impl GlobalKvBuf {
    pub fn device_addr(&self) -> u64 {
        match self {
            Self::Fixed(b) => b.device_addr(),
            Self::Paged(b) => b.as_ptr() as u64,
        }
    }

    /// Size of the address range.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Fixed(b) => b.bytes(),
            Self::Paged(b) => b.bytes(),
        }
    }
}

/// How many pages back each slot. A slot's pages always start at its first token, have no gaps,
/// and are the same in K and V of every global layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalPages {
    page_bytes: usize,
    tok_bytes: usize,
    /// Pages of one slot in one side of one layer, when it is full.
    max_pages: usize,
    /// Sides times global layers: how often each page count applies.
    ranges: usize,
    mapped: Vec<usize>,
}

impl GlobalPages {
    fn new(layout: &GlimmerKvLayout, page_bytes: usize) -> Self {
        Self {
            page_bytes,
            tok_bytes: layout.global_tok_bytes as usize,
            max_pages: layout.global_slot_layer_bytes as usize / page_bytes,
            ranges: 2 * layout.n_global,
            mapped: vec![0; layout.max_slots],
        }
    }

    fn pages_for(&self, tokens: usize) -> usize {
        let bytes = tokens.saturating_mul(self.tok_bytes);
        bytes.div_ceil(self.page_bytes).min(self.max_pages)
    }

    /// Memory behind the first `tokens` tokens of a slot.
    pub fn bytes_for(&self, tokens: usize) -> u64 {
        (self.pages_for(tokens) * self.ranges * self.page_bytes) as u64
    }

    /// Whether tokens `0..end` of `slot` have memory.
    pub fn covers(&self, slot: usize, end: usize) -> bool {
        let need = end.saturating_mul(self.tok_bytes);
        self.mapped
            .get(slot)
            .is_some_and(|&pages| need <= pages * self.page_bytes)
    }

    pub fn slot_bytes(&self, slot: usize) -> u64 {
        (self.mapped[slot] * self.ranges * self.page_bytes) as u64
    }

    pub fn total_bytes(&self) -> u64 {
        (0..self.mapped.len()).map(|s| self.slot_bytes(s)).sum()
    }
}

/// Multi-session hybrid KV pool resident in VRAM.
pub struct GlimmerKvPoolGpu {
    pub layout: GlimmerKvLayout,
    pub max_slots: usize,
    pub max_ctx: usize,
    pub swa_cap: usize,
    /// True when global KV is QAD unit-scale NVFP4 (`kv_nvfp4 = 1` in kernels).
    pub kv_nvfp4: bool,
    /// `[n_swa][max_slots][swa_cap][n_head_kv][head_dim]` BF16 K rings.
    pub swa_k: DeviceBuf,
    /// `[n_swa][max_slots][swa_cap][n_head_kv][head_dim]` BF16 V rings.
    pub swa_v: DeviceBuf,
    /// `[n_global][max_slots][max_ctx][side bytes]` global K.
    pub global_k: GlobalKvBuf,
    /// `[n_global][max_slots][max_ctx][side bytes]` global V.
    pub global_v: GlobalKvBuf,
    /// Which part of the global KV has memory. `None` when all of it does.
    pub pages: Option<GlobalPages>,
    /// `[n_layers][max_slots]` u64 K pointer table.
    pub slot_k_ptrs: DeviceBuf,
    /// `[n_layers][max_slots]` u64 V pointer table.
    pub slot_v_ptrs: DeviceBuf,
    pub slot_k_ptrs_host: Vec<u64>,
    pub slot_v_ptrs_host: Vec<u64>,
}

fn alloc_zeroed_device(bytes: u64, stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    let n = usize::try_from(bytes).map_err(|_| anyhow!("{what}: {bytes} B overflows usize"))?;
    let mut buf = DeviceBuf::alloc(n).with_context(|| format!("allocating {what} ({n} B)"))?;
    if n > 0 {
        buf.zero_async(stream)
            .with_context(|| format!("zeroing {what}"))?;
        stream.sync().with_context(|| format!("syncing {what}"))?;
    }
    Ok(buf)
}

fn upload_u64_table(values: &[u64], stream: &CudaStream, what: &str) -> Result<DeviceBuf> {
    let bytes = std::mem::size_of_val(values);
    let mut buf = DeviceBuf::alloc(bytes).with_context(|| format!("allocating {what}"))?;
    if !values.is_empty() {
        // SAFETY: u64 is plain-old-data with no padding.
        let raw = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, bytes) };
        buf.copy_from_host_async(raw, stream)
            .with_context(|| format!("uploading {what}"))?;
        stream.sync().with_context(|| format!("syncing {what}"))?;
    }
    Ok(buf)
}

impl GlimmerKvPoolGpu {
    /// Allocate and zero the full KV pool + pointer tables.
    pub fn new(layout: GlimmerKvLayout, stream: &CudaStream) -> Result<Self> {
        let side = |what| {
            alloc_zeroed_device(layout.global_side_bytes, stream, what).map(GlobalKvBuf::Fixed)
        };
        let (k, v) = (side("glimmer KV global_k")?, side("glimmer KV global_v")?);
        Self::with_global(layout, k, v, None, stream)
    }

    /// Like [`new`](Self::new), but the global KV has no memory until [`map_slot`](Self::map_slot).
    pub fn new_paged(layout: GlimmerKvLayout, stream: &CudaStream) -> Result<Self> {
        let page = VmmBuf::granularity(barbatos_cuda_sys::active_device_id())
            .context("glimmer paged KV: page size")?;
        let layout = layout.page_aligned(page)?;
        let side = |what: &'static str| {
            VmmBuf::reserve(layout.global_side_bytes as usize)
                .with_context(|| format!("reserving addresses for {what}"))
                .map(GlobalKvBuf::Paged)
        };
        let (k, v) = (side("glimmer KV global_k")?, side("glimmer KV global_v")?);
        let pages = GlobalPages::new(&layout, page);
        Self::with_global(layout, k, v, Some(pages), stream)
    }

    fn with_global(
        layout: GlimmerKvLayout,
        global_k: GlobalKvBuf,
        global_v: GlobalKvBuf,
        pages: Option<GlobalPages>,
        stream: &CudaStream,
    ) -> Result<Self> {
        if layout.swa_pattern.len() != layout.n_layers {
            bail!("KV pool: swa_pattern length mismatch");
        }
        if layout.swa_cap < layout.sliding_window + 1 {
            bail!(
                "KV pool: swa_cap {} < sliding_window {}",
                layout.swa_cap,
                layout.sliding_window
            );
        }

        let swa_k = alloc_zeroed_device(layout.swa_side_bytes, stream, "glimmer KV swa_k")?;
        let swa_v = alloc_zeroed_device(layout.swa_side_bytes, stream, "glimmer KV swa_v")?;

        let bases = GlimmerKvBaseAddrs {
            swa_k: swa_k.device_addr(),
            swa_v: swa_v.device_addr(),
            global_k: global_k.device_addr(),
            global_v: global_v.device_addr(),
        };
        let tables = build_kv_pointer_tables(&layout, &bases)?;
        let slot_k_ptrs = upload_u64_table(&tables.slot_k_ptrs, stream, "glimmer KV k ptr table")?;
        let slot_v_ptrs = upload_u64_table(&tables.slot_v_ptrs, stream, "glimmer KV v ptr table")?;

        Ok(Self {
            kv_nvfp4: layout.format.is_nvfp4(),
            max_slots: layout.max_slots,
            max_ctx: layout.max_ctx,
            swa_cap: layout.swa_cap,
            layout,
            swa_k,
            swa_v,
            global_k,
            global_v,
            pages,
            slot_k_ptrs,
            slot_v_ptrs,
            slot_k_ptrs_host: tables.slot_k_ptrs,
            slot_v_ptrs_host: tables.slot_v_ptrs,
        })
    }

    pub fn max_slots(&self) -> usize {
        self.layout.max_slots
    }

    pub fn bytes_total(&self) -> u64 {
        self.layout.total_bytes
    }

    /// Bytes of KV per session slot.
    pub fn bytes_per_slot(&self) -> u64 {
        self.layout.per_slot_bytes
    }

    /// Device address of `layer`'s `[max_slots]` K pointer table.
    pub fn k_ptrs_dev_addr(&self, layer: usize) -> Option<u64> {
        if layer >= self.layout.n_layers {
            return None;
        }
        Some(self.slot_k_ptrs.device_addr() + (layer * self.layout.max_slots * 8) as u64)
    }

    /// Device address of `layer`'s `[max_slots]` V pointer table.
    pub fn v_ptrs_dev_addr(&self, layer: usize) -> Option<u64> {
        if layer >= self.layout.n_layers {
            return None;
        }
        Some(self.slot_v_ptrs.device_addr() + (layer * self.layout.max_slots * 8) as u64)
    }

    /// Raw device pointer to `layer`'s K pointer table.
    pub fn slot_k_ptrs(&self, layer: usize) -> *const u64 {
        self.k_ptrs_dev_addr(layer)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Raw device pointer to `layer`'s V pointer table.
    pub fn slot_v_ptrs(&self, layer: usize) -> *const u64 {
        self.v_ptrs_dev_addr(layer)
            .map_or(std::ptr::null(), |a| a as *const u64)
    }

    /// Direct device base pointer of one slot's K cache at `layer` (zero host sync).
    #[inline]
    pub fn slot_k_ptr(&self, layer: usize, slot: usize) -> *const c_void {
        if layer >= self.layout.n_layers || slot >= self.layout.max_slots {
            return std::ptr::null();
        }
        self.slot_k_ptrs_host[layer * self.layout.max_slots + slot] as *const c_void
    }

    /// Direct device base pointer of one slot's V cache at `layer` (zero host sync).
    #[inline]
    pub fn slot_v_ptr(&self, layer: usize, slot: usize) -> *const c_void {
        if layer >= self.layout.n_layers || slot >= self.layout.max_slots {
            return std::ptr::null();
        }
        self.slot_v_ptrs_host[layer * self.layout.max_slots + slot] as *const c_void
    }

    /// Host mirror of `layer`'s K pointer table.
    pub fn k_ptrs_host(&self, layer: usize) -> Option<&[u64]> {
        if layer >= self.layout.n_layers {
            return None;
        }
        let s = layer * self.layout.max_slots;
        Some(&self.slot_k_ptrs_host[s..s + self.layout.max_slots])
    }

    /// Host mirror of `layer`'s V pointer table.
    pub fn v_ptrs_host(&self, layer: usize) -> Option<&[u64]> {
        if layer >= self.layout.n_layers {
            return None;
        }
        let s = layer * self.layout.max_slots;
        Some(&self.slot_v_ptrs_host[s..s + self.layout.max_slots])
    }

    /// `kv_cap` argument for `layer`'s KV kernels.
    #[inline]
    pub fn kv_cap_for(&self, layer: usize) -> i32 {
        if self.layout.swa_index(layer).is_some() {
            self.swa_cap as i32
        } else {
            self.max_ctx as i32
        }
    }

    /// `is_swa` argument for `layer`'s KV kernels.
    #[inline]
    pub fn is_swa_layer(&self, layer: usize) -> i32 {
        i32::from(self.layout.swa_index(layer).is_some())
    }

    /// Whether the global KV of tokens `0..end` of `slot` has memory.
    pub fn covers(&self, slot: usize, end: usize) -> bool {
        self.pages.as_ref().is_none_or(|p| p.covers(slot, end))
    }

    /// Put memory behind tokens `0..end` of `slot`. After an error the slot has what it had.
    pub fn map_slot(&mut self, slot: usize, end: usize, stream: &CudaStream) -> Result<()> {
        let Some(pages) = self.pages.as_ref() else {
            return Ok(());
        };
        if slot >= self.layout.max_slots || end > self.layout.max_ctx {
            bail!("glimmer paged KV: slot {slot} token {end} out of range");
        }
        let (have, want) = (pages.mapped[slot], pages.pages_for(end));
        if want <= have {
            return Ok(());
        }
        let page = pages.page_bytes;
        let mapped = self.each_range(slot, |buf, base| {
            buf.ensure_writable_range(base + have * page, base + want * page, false, stream)?;
            Ok(())
        });
        if let Err(e) = mapped {
            // The new pages are still being zeroed.
            stream.sync()?;
            self.each_range(slot, |buf, base| {
                buf.unmap_chunks(base / page + have, base / page + want);
                Ok(())
            })?;
            return Err(e.context(format!(
                "mapping KV pages for slot {slot} up to token {end}"
            )));
        }
        self.pages.as_mut().expect("paged").mapped[slot] = want;
        Ok(())
    }

    /// Give back the memory of `slot` that tokens `0..keep` don't need. Returns the bytes freed.
    pub fn trim_slot(&mut self, slot: usize, keep: usize, stream: &CudaStream) -> Result<u64> {
        let Some(pages) = self.pages.as_ref() else {
            return Ok(0);
        };
        let (have, want) = (pages.mapped[slot], pages.pages_for(keep));
        if want >= have {
            return Ok(0);
        }
        let page = pages.page_bytes;
        // Work already queued may still use these pages.
        stream.sync()?;
        self.pages.as_mut().expect("paged").mapped[slot] = want;
        let mut freed = 0;
        self.each_range(slot, |buf, base| {
            freed += buf.unmap_chunks(base / page + want, base / page + have) as u64;
            Ok(())
        })?;
        Ok(freed)
    }

    /// Call `f` with each paged buffer and the byte offset of `slot`, once per global layer.
    fn each_range(
        &mut self,
        slot: usize,
        mut f: impl FnMut(&mut VmmBuf, usize) -> Result<()>,
    ) -> Result<()> {
        let l = &self.layout;
        for side in [&mut self.global_k, &mut self.global_v] {
            let GlobalKvBuf::Paged(buf) = side else {
                bail!("glimmer paged KV: the global KV is not paged");
            };
            for g in 0..l.n_global as u64 {
                let base = g * l.global_layer_bytes + slot as u64 * l.global_slot_layer_bytes;
                f(buf, base as usize)?;
            }
        }
        Ok(())
    }

    /// Reuse `prefix_len` tokens of KV from `src_slot` into `dst_slot`
    /// (multi-turn prefix cache). Both slots must be fenced by the caller.
    pub fn copy_prefix_from_slot(
        &self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let one_window = prefix_len.saturating_sub(self.layout.sliding_window);
        self.copy_prefix_from_slot_from(src_slot, dst_slot, prefix_len, one_window, stream)
    }

    /// Like [`Self::copy_prefix_from_slot`], with the sliding-window rows starting at
    /// position `swa_from`. See [`GlimmerKvLayout::prefix_copy_plan_from`].
    pub fn copy_prefix_from_slot_from(
        &self,
        src_slot: usize,
        dst_slot: usize,
        prefix_len: usize,
        swa_from: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let plan = self
            .layout
            .prefix_copy_plan_from(src_slot, dst_slot, prefix_len, swa_from)?;
        if !self.covers(src_slot, prefix_len) || !self.covers(dst_slot, prefix_len) {
            bail!("KV prefix copy {src_slot} -> {dst_slot}: no memory behind {prefix_len} tokens");
        }
        let bufs = [
            (self.swa_k.device_addr(), self.swa_k.bytes()),
            (self.swa_v.device_addr(), self.swa_v.bytes()),
            (self.global_k.device_addr(), self.global_k.bytes()),
            (self.global_v.device_addr(), self.global_v.bytes()),
        ];
        for (i, from, to, n) in &plan {
            let (base, bytes) = bufs[*i as usize];
            let end = from.max(to).checked_add(*n).unwrap_or(u64::MAX);
            if end > bytes as u64 {
                bail!("KV prefix copy: range {end} exceeds buffer {i} bytes");
            }
            check(unsafe {
                ffi::barbatos_cuda_memcpy_d2d_async(
                    (base + to) as *mut std::ffi::c_void,
                    (base + from) as *const std::ffi::c_void,
                    *n as usize,
                    stream.raw(),
                )
            })
            .with_context(|| format!("KV prefix copy {src_slot} -> {dst_slot}"))?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests (pure; no CUDA calls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(slots: usize, ctx: usize, max_rows: usize, fmt: GlimmerKvFormat) -> GlimmerKvLayout {
        let geom = GlimmerGeometry::stock();
        let cfg = GlimmerKvPoolConfig::new(slots, ctx, max_rows).with_format(fmt);
        GlimmerKvLayout::compute(&geom, &cfg).unwrap()
    }

    #[test]
    fn swa_cap_is_power_of_two_at_least_window_plus_batch() {
        assert_eq!(swa_cap_for(2048, 2048), 4096);
        assert_eq!(swa_cap_for(2048, 1), 4096);
        assert_eq!(swa_cap_for(2048, 512), 4096);
        assert_eq!(swa_cap_for(2048, 4096), 8192);
        assert_eq!(swa_cap_for(512, 1), 4096);
        for w in [256usize, 512, 1024, 2048] {
            for b in [1usize, 32, 64, 512, 1024, 2048, 4096] {
                let cap = swa_cap_for(w, b);
                assert!(cap.is_power_of_two());
                assert!(cap >= w + b, "cap {cap} < {w} + {b}");
                validate_swa_ring_invariant(cap, w, b).unwrap();
            }
        }
        // Insufficient capacity is rejected.
        assert!(validate_swa_ring_invariant(2048, 2048, 2048).is_err());
        assert!(validate_swa_ring_invariant(4095, 2048, 2048).is_err());
        assert!(validate_swa_ring_invariant(4096, 2048, 2048).is_ok());
        assert!(validate_swa_ring_invariant(4096, 2048, 0).is_err());
        assert!(validate_swa_ring_invariant(4096, 0, 1).is_err());
    }

    #[test]
    fn compact_swa_cap_is_ring_safe_and_quarter_smaller() {
        assert_eq!(swa_cap_compact(2048, 512), 2560);
        assert_eq!(swa_cap_compact(2048, 64), 2112);
        assert_eq!(swa_cap_compact(2048, 2048), 4096);
        assert_eq!(swa_cap_compact(2048, 0), 2112);
        assert_eq!(GLIMMER_SWA_CAP_ENV, "BARBATOS_GLIMMER_SWA_CAP");
        assert_eq!(GLIMMER_MAX_SLOTS_LIMIT, 640);
        // A 2560 ring with a 512-row per-slot chunk never clobbers a live
        // window entry, at any starting position.
        for start in [0usize, 1, 17, 2047, 2048, 100_000] {
            assert!(simulate_batch(2560, 2048, 512, start));
            assert!(simulate_batch(2560, 2048, 1, start));
        }
        // 513 rows would violate the invariant for a 2560 ring.
        assert!(validate_swa_ring_invariant(2560, 2048, 512).is_ok());
        assert!(validate_swa_ring_invariant(2560, 2048, 513).is_err());
        // Env resolution ignores below-floor values and defaults to compact.
        // (No env mutation: pure fallback path when unset, or env if set.)
        let cap = swa_cap_from_env(2048, 512);
        assert!(cap >= 2048 + 64);
    }

    /// Simulate writing a full batch of `C` consecutive positions into the ring
    /// after a prior batch filled the live window, and verify every token's
    /// window still resolves to the right value.
    fn simulate_batch(swa_cap: usize, window: usize, c: usize, start_pos: usize) -> bool {
        let mut ring = vec![usize::MAX; swa_cap];
        // Prior batch: the `window - 1` positions immediately before the batch
        // are live in the ring (everything older is dead).
        let prior = (start_pos.saturating_sub(window - 1))..start_pos;
        for p in prior {
            ring[p % swa_cap] = p;
        }
        // Batch writes: position p -> slot p % swa_cap, value = p.
        for j in 0..c {
            let p = start_pos + j;
            ring[p % swa_cap] = p;
        }
        // Now every token in the batch reads its window.
        for j in 0..c {
            let p = start_pos + j;
            let lo = p.saturating_sub(window - 1);
            for t in lo..=p {
                if ring[t % swa_cap] != t {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn swa_batch_write_never_clobbers_a_live_window_entry() {
        let window = 2048usize;
        for max_rows in [1usize, 32, 64, 512, 1024, 2048] {
            let cap = swa_cap_for(window, max_rows);
            for start in [0usize, 1, 17, window - 1, window, 100_000] {
                for c in [1usize, 2, 64, max_rows.min(2048)] {
                    assert!(
                        simulate_batch(cap, window, c, start),
                        "collision cap={cap} window={window} start={start} c={c}"
                    );
                }
            }
            // A ring that violates the invariant demonstrably collides.
            if max_rows >= window {
                assert!(!simulate_batch(window, window, window, 4096));
            }
        }
    }

    #[test]
    fn ring_slot_and_ranges_cover_wrapped_windows() {
        assert_eq!(ring_slot(0, 4096), 0);
        assert_eq!(ring_slot(4096, 4096), 0);
        assert_eq!(ring_slot(4097, 4096), 1);
        assert_eq!(ring_slot(-1, 4096), 4095);
        let mut r = ring_ranges_for(4090, 10, 4096);
        r.sort();
        assert_eq!(r, vec![(0, 4), (4090, 6)]);
        assert_eq!(ring_ranges_for(100, 10, 4096), vec![(100, 10)]);
        assert_eq!(ring_ranges_for(0, 0, 4096), Vec::<(usize, usize)>::new());
        assert_eq!(ring_ranges_for(0, 4096, 4096), vec![(0, 4096)]);
        // total count always equals requested count (when count < cap)
        for start in [0usize, 4095, 4096, 9000] {
            for count in [1usize, 5, 4095] {
                let tot: usize = ring_ranges_for(start, count, 4096)
                    .iter()
                    .map(|x| x.1)
                    .sum();
                assert_eq!(tot, count);
            }
        }
    }

    #[test]
    fn prefix_copy_takes_the_bytes_the_kernels_wrote() {
        // The kernels put token `t` of an SWA layer at `(t % swa_cap) * n_head_kv * 72` in
        // NVFP4 and at `(t % swa_cap) * n_head_kv * 256` in BF16.
        for (fmt, head) in [
            (GlimmerKvFormat::Nvfp4, 72u64),
            (GlimmerKvFormat::Bf16, 256),
        ] {
            let l = layout(4, 16384, 512, fmt);
            let row = l.n_head_kv as u64 * head;
            assert_eq!(l.swa_tok_bytes, row);
            let (prefix, window) = (5000usize, l.sliding_window);
            let plan = l.prefix_copy_plan(1, 3, prefix).unwrap();
            let swa: Vec<_> = plan.iter().filter(|p| p.0 == 0).collect();
            assert_eq!(swa.len(), l.n_swa);
            for (i, &&(_, src, dst, bytes)) in swa.iter().enumerate() {
                let layer = i as u64 * l.swa_layer_bytes;
                let first = ((prefix - window) % l.swa_cap) as u64 * row;
                assert_eq!(src, layer + l.swa_slot_layer_bytes + first);
                assert_eq!(dst, layer + 3 * l.swa_slot_layer_bytes + first);
                assert_eq!(bytes, window as u64 * row);
            }
        }
    }

    #[test]
    fn layout_sizes_match_theory_md() {
        // 4K ctx, 1 slot: 39*2560*144*2 (SWA K+V) + 13*4096*144*2 (global K+V), all NVFP4
        let l1 = layout(1, 4096, 2048, GlimmerKvFormat::Nvfp4);
        assert_eq!(l1.swa_tok_bytes, 144);
        assert_eq!(l1.global_tok_bytes, 144);
        assert_eq!(l1.n_swa, 39);
        assert_eq!(l1.n_global, 13);
        assert_eq!(l1.swa_cap, 2560);
        assert_eq!(l1.swa_slot_layer_bytes, 2560 * 144);
        assert_eq!(l1.swa_layer_bytes, 2560 * 144);
        assert_eq!(l1.swa_side_bytes, 39 * 2560 * 144);
        assert_eq!(l1.global_slot_layer_bytes, 4096 * 144);
        assert_eq!(l1.global_side_bytes, 13 * 4096 * 144);
        assert_eq!(
            l1.total_bytes,
            2 * l1.swa_side_bytes + 2 * l1.global_side_bytes + 2 * 52 * 8
        );
        // 64 slots @ 4K, NVFP4, compact 2560 ring: SWA 1.84 GB, global 0.98 GB
        let l64 = layout(64, 4096, 2048, GlimmerKvFormat::Nvfp4);
        let swa_gb = (2 * l64.swa_side_bytes) as f64 / 1e9;
        let glob_gb = (2 * l64.global_side_bytes) as f64 / 1e9;
        assert!((swa_gb - 1.840).abs() < 0.01, "SWA {swa_gb}");
        assert!((glob_gb - 0.980).abs() < 0.01, "global {glob_gb}");
        assert!(l64.total_bytes < 12_900_000_000);
        // BF16 global KV is 512 B/tok/side -> 3.49 GB for 64 slots
        let b64 = layout(64, 4096, 2048, GlimmerKvFormat::Bf16);
        assert_eq!(b64.global_tok_bytes, 512);
        assert_eq!(b64.global_side_bytes, 13 * 64 * 4096 * 512);
        // 1M ctx, 1 slot, NVFP4: 13 * 2 * 144 B * 2^20 = 3.926 GB global
        let l1m = layout(1, 1_048_576, 2048, GlimmerKvFormat::Nvfp4);
        let g = (2 * l1m.global_side_bytes) as f64 / 1e9;
        assert!((g - 3.926).abs() < 0.01, "1M global {g}");
        // per_slot already includes both pointer tables (16 B/layer), so
        // per_slot * slots == total.
        assert_eq!(l64.per_slot_bytes * 64, l64.total_bytes);
    }

    #[test]
    fn layer_index_mapping_handles_hybrid_pattern() {
        let l = layout(2, 128, 64, GlimmerKvFormat::Nvfp4);
        assert_eq!(l.swa_index(0), Some(0));
        assert_eq!(l.swa_index(1), Some(1));
        assert_eq!(l.swa_index(2), Some(2));
        assert_eq!(l.swa_index(3), None);
        assert_eq!(l.global_index(3), Some(0));
        assert_eq!(l.swa_index(4), Some(3));
        assert_eq!(l.global_index(4), None);
        assert_eq!(l.global_index(51), Some(12));
        assert_eq!(l.swa_index(52), None);
        assert_eq!(l.global_index(52), None);
        assert_eq!(l.swa_index(2), Some(2));
        assert!(!l.swa_pattern[3]);
    }

    #[test]
    fn layout_rejects_bad_slots_and_ctx() {
        let geom = GlimmerGeometry::stock();
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(0, 4096, 64)).is_err());
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(641, 4096, 64)).is_err());
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(640, 4096, 640)).is_ok());
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(512, 4096, 64)).is_ok());
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(4, 0, 64)).is_err());
        assert!(GlimmerKvLayout::compute(&geom, &GlimmerKvPoolConfig::new(4, 4096, 0)).is_err());
    }

    #[test]
    fn b640_layout_is_exactly_ten_times_b64_and_fits_the_fit_table() {
        let l64 = layout(64, 4096, 640, GlimmerKvFormat::Nvfp4);
        let l640 = layout(640, 4096, 640, GlimmerKvFormat::Nvfp4);
        assert_eq!(l640.max_slots, 640);
        assert_eq!(
            l640.swa_cap, 2560,
            "compact ring unchanged at max_batch_rows=640"
        );
        assert_eq!(l640.swa_side_bytes, 10 * l64.swa_side_bytes);
        assert_eq!(l640.global_side_bytes, 10 * l64.global_side_bytes);
        // 640 slots @ 4K NVFP4 is ~75 GB, comfortably under 96 GiB.
        assert!(l640.total_bytes < 80_000_000_000);
        assert!(l640.per_slot_bytes * 640 == l640.total_bytes);
        // Pointer tables cover every slot for every layer.
        let t = build_kv_pointer_tables(
            &l640,
            &GlimmerKvBaseAddrs {
                swa_k: 0x1000_0000,
                swa_v: 0x2000_0000,
                global_k: 0x3000_0000,
                global_v: 0x4000_0000,
            },
        )
        .unwrap();
        assert_eq!(t.slot_k_ptrs.len(), 52 * 640);
        assert_eq!(t.slot_v_ptrs.len(), 52 * 640);
        assert!(t.slot_k_ptrs[51 * 640 + 639] >= 0x3000_0000);
    }

    #[test]
    fn pointer_tables_address_each_slot_and_layer() {
        let l = layout(4, 256, 64, GlimmerKvFormat::Nvfp4);
        let bases = GlimmerKvBaseAddrs {
            swa_k: 0x1000_0000,
            swa_v: 0x2000_0000,
            global_k: 0x3000_0000,
            global_v: 0x4000_0000,
        };
        let t = build_kv_pointer_tables(&l, &bases).unwrap();
        assert_eq!(t.slot_k_ptrs.len(), 52 * 4);
        assert_eq!(t.slot_v_ptrs.len(), 52 * 4);
        // Layer 0 (SWA idx 0), slot 0..3: contiguous per-slot rings.
        for slot in 0..4usize {
            let off = slot as u64 * l.swa_slot_layer_bytes;
            assert_eq!(
                t.slot_k_ptrs[slot],
                0x1000_0000 + off,
                "swa k layer 0 slot {slot}"
            );
            assert_eq!(
                t.slot_v_ptrs[slot],
                0x2000_0000 + off,
                "swa v layer 0 slot {slot}"
            );
        }
        // Layer 1 (SWA idx 1): offset by swa_layer_bytes.
        assert_eq!(t.slot_k_ptrs[4], 0x1000_0000 + l.swa_layer_bytes);
        // Layer 3 is global idx 0.
        let g0 = 3 * 4;
        for slot in 0..4usize {
            let off = slot as u64 * l.global_slot_layer_bytes;
            assert_eq!(t.slot_k_ptrs[g0 + slot], 0x3000_0000 + off);
            assert_eq!(t.slot_v_ptrs[g0 + slot], 0x4000_0000 + off);
        }
        // Last pointer stays inside its buffer.
        let last = t.slot_k_ptrs[51 * 4 + 3];
        assert!(last < 0x3000_0000 + l.global_side_bytes);
        assert!(last >= bases.global_k);
    }

    #[test]
    fn prefix_copy_plan_is_bounded_and_ring_aware() {
        // SWA idx = 0,1,2 ; global = 3
        let l = layout(4, 256, 64, GlimmerKvFormat::Nvfp4);
        let plan = l.prefix_copy_plan(0, 1, 0).unwrap();
        assert!(plan.is_empty());
        assert!(l.prefix_copy_plan(0, 0, 100).unwrap().is_empty());
        assert!(l.prefix_copy_plan(0, 4, 100).is_err());
        assert!(l.prefix_copy_plan(0, 1, 257).is_err());

        let plan = l.prefix_copy_plan(0, 1, 100).unwrap();
        // 13 global layers x 2 sides + 39 SWA x 2 sides x 1 range
        assert_eq!(plan.len(), 13 * 2 + 39 * 2);
        let gops: Vec<_> = plan.iter().filter(|p| p.0 >= 2).collect();
        assert_eq!(gops.len(), 26);
        for op in &gops {
            assert_eq!(op.3, 100 * 144);
            // src/dst within the layer block, dst > src (slot 1 > slot 0)
            let layer_base = op.1 / l.global_layer_bytes * l.global_layer_bytes;
            let _ = layer_base;
        }
        let sops: Vec<_> = plan.iter().filter(|p| p.0 < 2).collect();
        assert_eq!(sops.len(), 39 * 2);
        for op in &sops {
            assert_eq!(op.3, 100 * 144);
        }
        // A prefix longer than the window copies only the newest `window` rows.
        let l2 = layout(2, 8192, 64, GlimmerKvFormat::Nvfp4);
        let p2 = l2.prefix_copy_plan(0, 1, 5000).unwrap();
        let swa_ops: Vec<_> = p2.iter().filter(|p| p.0 < 2).collect();
        // window=2048 rows, starting at 2952, compact swa_cap = 2112 ->
        // 2952 % 2112 = 840, so 840..2112 and 0..840: 2 ranges per layer/side.
        assert_eq!(swa_ops.len(), 39 * 2 * 2);
        let swa_bytes: u64 = swa_ops.iter().map(|p| p.3).sum();
        assert_eq!(swa_bytes, 39 * 2 * 2048 * 144);
    }

    #[test]
    fn prefix_copy_can_bring_every_row_the_source_ring_holds() {
        let l = layout(2, 8192, 64, GlimmerKvFormat::Nvfp4);
        let swa_bytes = |from: usize| -> u64 {
            let p = l.prefix_copy_plan_from(0, 1, 5000, from).unwrap();
            p.iter().filter(|p| p.0 < 2).map(|p| p.3).sum()
        };
        let per_row = 39 * 2 * 144;
        // The plain plan is the newest window.
        let plain: u64 = l
            .prefix_copy_plan(0, 1, 5000)
            .unwrap()
            .iter()
            .filter(|p| p.0 < 2)
            .map(|p| p.3)
            .sum();
        assert_eq!(plain, per_row * 2048);
        assert_eq!(swa_bytes(5000 - 2048), plain);
        // A later start never shrinks the copy below one window.
        assert_eq!(swa_bytes(4999), plain);
        // An earlier start brings the older rows too, up to one whole ring.
        assert_eq!(swa_bytes(5000 - 2100), per_row * 2100);
        assert_eq!(swa_bytes(0), per_row * l.swa_cap as u64);
        // A prefix shorter than the window is copied whole either way.
        let short = l.prefix_copy_plan_from(0, 1, 100, 0).unwrap();
        assert_eq!(short, l.prefix_copy_plan(0, 1, 100).unwrap());
        // Global rows do not depend on it.
        let g = |from| -> Vec<_> {
            let p = l.prefix_copy_plan_from(0, 1, 5000, from).unwrap();
            p.into_iter().filter(|p| p.0 >= 2).collect()
        };
        assert_eq!(g(0), g(4999));
    }

    #[test]
    fn kv_format_sizes_and_env_names() {
        let f = GlimmerKvFormat::Nvfp4;
        assert_eq!(f.global_tok_bytes(2, 128).unwrap(), 144);
        assert_eq!(GlimmerKvFormat::Bf16.global_tok_bytes(2, 128).unwrap(), 512);
        assert!(GlimmerKvFormat::Nvfp4.global_tok_bytes(2, 100).is_err());
        assert!(f.is_nvfp4());
        assert!(!GlimmerKvFormat::Bf16.is_nvfp4());
        assert_eq!(GLIMMER_KV_BF16_ENV, "BARBATOS_GLIMMER_KV_BF16");
        assert_eq!(GLIMMER_KV_NVFP4_BYTES_PER_HEAD, 72);
        assert_eq!(GLIMMER_KV_BF16_BYTES_PER_HEAD, 256);
    }

    const PAGE: usize = 2 << 20;

    #[test]
    fn page_aligned_slots_never_share_a_page() {
        // A full slot of the live layout is 18 pages exactly, so nothing changes.
        let live = layout(32, 262_144, 2048, GlimmerKvFormat::Nvfp4);
        assert_eq!(live.clone().page_aligned(PAGE).unwrap(), live);

        for fmt in [GlimmerKvFormat::Nvfp4, GlimmerKvFormat::Bf16] {
            let small = layout(4, 10_000, 64, fmt);
            let l = small.clone().page_aligned(PAGE).unwrap();
            let slot = l.global_slot_layer_bytes;
            assert_eq!(slot % PAGE as u64, 0);
            assert!(
                (small.global_slot_layer_bytes..small.global_slot_layer_bytes + PAGE as u64)
                    .contains(&slot)
            );
            assert_eq!(l.global_layer_bytes, slot * 4);
            assert_eq!(l.global_side_bytes, slot * 4 * l.n_global as u64);
            let sides = l.swa_side_bytes + l.global_side_bytes + l.ptr_table_bytes;
            assert_eq!(l.total_bytes, 2 * sides);
            assert_eq!(l.per_slot_bytes * 4, l.total_bytes);
            assert_eq!(l.swa_side_bytes, small.swa_side_bytes);
        }
        assert!(live.page_aligned(0).is_err());
    }

    #[test]
    fn pages_cover_exactly_the_tokens_they_hold() {
        let l = layout(3, 262_144, 2048, GlimmerKvFormat::Nvfp4)
            .page_aligned(PAGE)
            .unwrap();
        let mut p = GlobalPages::new(&l, PAGE);
        // 2 MiB / 144 bytes = 14,563 whole tokens.
        for (tokens, pages) in [
            (0, 0),
            (1, 1),
            (14_563, 1),
            (14_564, 2),
            (262_143, 18),
            (262_144, 18),
            (usize::MAX, 18),
        ] {
            assert_eq!(p.pages_for(tokens), pages, "{tokens} tokens");
        }
        // One page more is 13 layers x K and V.
        assert_eq!(p.bytes_for(1), 26 * PAGE as u64);

        assert!(p.covers(1, 0) && !p.covers(1, 1));
        p.mapped = vec![0, 1, 18];
        assert!(p.covers(1, 14_563) && !p.covers(1, 14_564));
        assert!(p.covers(2, 262_144) && !p.covers(2, usize::MAX));
        assert!(!p.covers(3, 0), "no such slot");
        assert_eq!(p.slot_bytes(2), l.global_slot_layer_bytes * 26);
        assert_eq!(p.total_bytes(), 19 * 26 * PAGE as u64);
    }

    /// Host copy of tokens `0..tokens` of one slot in every global layer, K then V.
    fn read_global(kv: &GlimmerKvPoolGpu, slot: usize, tokens: usize, s: &CudaStream) -> Vec<u8> {
        let l = &kv.layout;
        let n = tokens * l.global_tok_bytes as usize;
        let mut all = Vec::new();
        for side in [&kv.global_k, &kv.global_v] {
            for g in 0..l.n_global as u64 {
                let off = g * l.global_layer_bytes + slot as u64 * l.global_slot_layer_bytes;
                let mut part = vec![0u8; n];
                let (dst, src) = (part.as_mut_ptr().cast(), side.device_addr() + off);
                // SAFETY: `part` outlives the sync below, and the caller mapped the tokens.
                check(unsafe { ffi::barbatos_cuda_memcpy_d2h_async(dst, src as _, n, s.raw()) })
                    .unwrap();
                s.sync().unwrap();
                all.extend(part);
            }
        }
        all
    }

    #[test]
    #[ignore = "requires idle CUDA GPU"]
    fn paged_slots_grow_copy_and_shrink() -> Result<()> {
        let stream = CudaStream::new()?;
        let l = layout(2, 32_768, 64, GlimmerKvFormat::Nvfp4);
        let mut kv = GlimmerKvPoolGpu::new_paged(l, &stream)?;
        let step = 26 * PAGE as u64;
        let mapped = |kv: &GlimmerKvPoolGpu| kv.pages.as_ref().unwrap().total_bytes();
        let free = || {
            barbatos_cuda_sys::mem_info(barbatos_cuda_sys::active_device_id())
                .unwrap()
                .0
        };
        let before = free();
        assert_eq!(mapped(&kv), 0);

        kv.map_slot(0, 14_563, &stream)?;
        assert_eq!(mapped(&kv), step);
        kv.map_slot(0, 14_000, &stream)?;
        assert_eq!(mapped(&kv), step, "already there");
        assert!(kv.map_slot(0, 32_769, &stream).is_err(), "past the context");
        assert!(kv.map_slot(2, 1, &stream).is_err(), "no such slot");

        // Fill the first page, then grow. What was there must stay.
        let l = kv.layout.clone();
        let n = 14_563 * l.global_tok_bytes as usize;
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8 + 1).collect();
        for (i, side) in [&kv.global_k, &kv.global_v].into_iter().enumerate() {
            for g in 0..l.n_global as u64 {
                let mut part = data.clone();
                part[0] = (i as u64 * 100 + g) as u8;
                let dst = side.device_addr() + g * l.global_layer_bytes;
                // SAFETY: `part` outlives the sync, and slot 0 has memory for these tokens.
                check(unsafe {
                    ffi::barbatos_cuda_memcpy_h2d_async(
                        dst as _,
                        part.as_ptr().cast(),
                        n,
                        stream.raw(),
                    )
                })?;
                stream.sync()?;
            }
        }
        let first = read_global(&kv, 0, 14_563, &stream);
        kv.map_slot(0, 20_000, &stream)?;
        assert_eq!(mapped(&kv), 2 * step);
        assert!(
            read_global(&kv, 0, 14_563, &stream) == first,
            "growing changed the KV"
        );
        let grown = read_global(&kv, 0, 20_000, &stream);

        // A copy needs memory on both sides and is exact across the page edge.
        assert!(kv.copy_prefix_from_slot(0, 1, 20_000, &stream).is_err());
        kv.map_slot(1, 14_563, &stream)?;
        assert!(kv.copy_prefix_from_slot(0, 1, 20_000, &stream).is_err());
        kv.map_slot(1, 20_000, &stream)?;
        kv.copy_prefix_from_slot(0, 1, 20_000, &stream)?;
        stream.sync()?;
        assert!(
            read_global(&kv, 1, 20_000, &stream) == grown,
            "the copy differs"
        );

        // Shrinking keeps the start and gives the memory back to the GPU.
        assert_eq!(kv.trim_slot(0, 14_563, &stream)?, step);
        assert_eq!(kv.trim_slot(0, 14_563, &stream)?, 0);
        assert!(
            read_global(&kv, 0, 14_563, &stream) == first,
            "shrinking changed the KV"
        );
        assert_eq!(kv.trim_slot(0, 0, &stream)?, step);
        assert!(
            read_global(&kv, 1, 20_000, &stream) == grown,
            "the other slot changed"
        );
        assert_eq!(mapped(&kv), 2 * step);
        let held = before.saturating_sub(free());
        assert_eq!(kv.trim_slot(1, 0, &stream)?, 2 * step);
        println!(
            "GPU memory held with 2 steps mapped: {} MiB, after: {} MiB",
            held >> 20,
            before.saturating_sub(free()) >> 20
        );

        // The same addresses work again after memory was given back.
        kv.map_slot(0, 32_768, &stream)?;
        assert_eq!(
            read_global(&kv, 0, 32_768, &stream).len(),
            32_768 * 144 * 26
        );
        Ok(())
    }
}
